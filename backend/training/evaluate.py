"""Evaluate a checkpoint on the held-out PATIENT-LEVEL test split written by train.py.

Reports AUC, accuracy, sensitivity, specificity, precision and the confusion matrix at the
chosen threshold, plus a 95% patient-level bootstrap CI for AUC. Writes metrics.json.
Nothing is altered or "adjusted": the numbers are exactly what the model produced.

  python -m training.evaluate --model models/rop_efficientnetb3.keras --splits models/splits.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    import pandas as pd
    import tensorflow as tf
    from sklearn.metrics import confusion_matrix, roc_auc_score

    from training.train import make_ds

    df = pd.read_csv(a.splits)
    df = df[df.split == a.split].reset_index(drop=True)
    cfg_path = os.path.join(os.path.dirname(a.splits), "train_config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    cfg = {"blur_kernel": cfg.get("blur_kernel", 5), "clahe_clip": cfg.get("clahe_clip", 2.0),
           "clahe_tiles": cfg.get("clahe_tiles", 8), "seed": 0}
    model = tf.keras.models.load_model(a.model, compile=False)
    size = model.input_shape[1]
    probs = model.predict(make_ds(df, size, 16, False, cfg), verbose=0).ravel()
    y = df.label.values
    pred = (probs >= a.threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    rng = np.random.default_rng(0)
    pats = df.patient.unique()
    aucs = []
    for _ in range(a.bootstrap):
        sample = rng.choice(pats, len(pats), replace=True)
        idx = np.concatenate([np.where(df.patient.values == p)[0] for p in sample])
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], probs[idx]))

    metrics = {
        "split": a.split, "n_images": int(len(df)), "n_patients": int(len(pats)),
        "n_positive_images": int(y.sum()), "threshold": a.threshold,
        "auc": float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else None,
        "auc_95ci_patient_bootstrap": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))] if aucs else None,
        "accuracy": float((tp + tn) / len(y)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "precision": float(tp / (tp + fp)) if tp + fp else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "model": os.path.basename(a.model),
    }
    out = a.out or os.path.join(os.path.dirname(a.model), f"metrics_{a.split}.json")
    with open(out, "w") as f:
        json.dump(metrics, f, indent=1)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
