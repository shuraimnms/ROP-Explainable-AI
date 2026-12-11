"""Train the binary EfficientNet-B3 ROP classifier with patient-level splits.

Requires the dataset to be downloaded by YOU under its own licence (non-commercial use; cite
Timkovič et al., Sci Data 11, 814 (2024)). Nothing here downloads clinical data.

example:
  python -m training.train --images-dir /data/rop/images_stack_without_captions --out models/
Produces: models/rop_efficientnetb3.keras, models/splits.csv, models/train_config.json, models/history.json
Then run training/evaluate.py on the held-out test split.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.model import build_model  # noqa: E402
from app.preprocessing import enhance_fundus  # noqa: E402
from training.dataset import DEFAULT_NEGATIVE, DEFAULT_POSITIVE, index_images, patient_split, summarise  # noqa: E402


def make_ds(df, size, batch, training, cfg):
    import cv2
    import tensorflow as tf

    def load(path):
        img = cv2.imread(path.decode() if isinstance(path, bytes) else path)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return enhance_fundus(rgb, size, cfg["blur_kernel"], cfg["clahe_clip"], cfg["clahe_tiles"])

    def tf_load(path, label):
        img = tf.numpy_function(load, [path], tf.float32)
        img.set_shape((size, size, 3))
        return img, tf.cast(label, tf.float32)

    def augment(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.rot90(img, tf.random.uniform([], 0, 4, dtype=tf.int32))
        img = tf.image.random_brightness(img, 25.0)
        img = tf.image.random_contrast(img, 0.85, 1.15)
        return tf.clip_by_value(img, 0.0, 255.0), label

    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["label"].values))
    if training:
        ds = ds.shuffle(len(df), seed=cfg["seed"], reshuffle_each_iteration=True)
    ds = ds.map(tf_load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out", default="models")
    ap.add_argument("--image-size", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs-frozen", type=int, default=10)
    ap.add_argument("--epochs-finetune", type=int, default=15)
    ap.add_argument("--unfreeze-last", type=int, default=30)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--positive-codes", default=",".join(map(str, DEFAULT_POSITIVE)))
    ap.add_argument("--negative-codes", default=",".join(map(str, DEFAULT_NEGATIVE)))
    ap.add_argument("--blur-kernel", type=int, default=5)
    ap.add_argument("--clahe-clip", type=float, default=2.0)
    ap.add_argument("--clahe-tiles", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: use at most N images")
    a = ap.parse_args(argv)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    pos = tuple(int(x) for x in a.positive_codes.split(","))
    neg = tuple(int(x) for x in a.negative_codes.split(","))
    df = index_images(a.images_dir, pos, neg)
    if a.limit:
        df = df.sample(min(a.limit, len(df)), random_state=a.seed)
    df = patient_split(df, a.val_frac, a.test_frac, a.seed)
    df.to_csv(os.path.join(a.out, "splits.csv"), index=False)
    summary = summarise(df)
    print("Split summary (images):", json.dumps(summary.counts, indent=1))
    print("Patients per split:", summary.patients)

    cfg = {**vars(a), "positive_codes": pos, "negative_codes": neg, "split_summary": summary.counts,
           "patients_per_split": summary.patients}
    train_df, val_df = df[df.split == "train"], df[df.split == "val"]
    tr = make_ds(train_df, a.image_size, a.batch_size, True, cfg)
    va = make_ds(val_df, a.image_size, a.batch_size, False, cfg)

    n_pos, n_neg = int(train_df.label.sum()), int((1 - train_df.label).sum())
    class_weight = {0: len(train_df) / (2 * max(n_neg, 1)), 1: len(train_df) / (2 * max(n_pos, 1))}
    cfg["class_weight"] = class_weight
    print("Class weights:", class_weight)

    model, base = build_model(a.image_size, "imagenet")
    metrics = [tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.BinaryAccuracy(name="acc"),
               tf.keras.metrics.Recall(name="sensitivity"), tf.keras.metrics.Precision(name="precision")]
    ckpt = os.path.join(a.out, "rop_efficientnetb3.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]
    history = {}

    base.trainable = False
    model.compile(tf.keras.optimizers.Adam(1e-3), tf.keras.losses.BinaryCrossentropy(), metrics=metrics)
    h1 = model.fit(tr, validation_data=va, epochs=a.epochs_frozen, class_weight=class_weight, callbacks=callbacks)
    history["frozen"] = h1.history

    if a.epochs_finetune > 0:
        base.trainable = True
        for layer in base.layers[:-a.unfreeze_last]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False  # keep BN statistics frozen when fine-tuning on a small dataset
        model.compile(tf.keras.optimizers.Adam(1e-5), tf.keras.losses.BinaryCrossentropy(), metrics=metrics)
        h2 = model.fit(tr, validation_data=va, epochs=a.epochs_finetune, class_weight=class_weight, callbacks=callbacks)
        history["finetune"] = h2.history

    if not os.path.exists(ckpt):
        model.save(ckpt)
    with open(os.path.join(a.out, "history.json"), "w") as f:
        json.dump({k: {m: [float(x) for x in v] for m, v in h.items()} for k, h in history.items()}, f, indent=1)
    with open(os.path.join(a.out, "train_config.json"), "w") as f:
        json.dump(cfg, f, indent=1, default=str)
    print("Saved", ckpt)


if __name__ == "__main__":
    main()
