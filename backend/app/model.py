"""EfficientNet-B3 binary ROP classifier: architecture, loading and inference."""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("rop.model")

CLASS_NAMES = ("No ROP", "ROP")  # index 0 / 1, same order as the original flow_from_dataframe labels
ARCHITECTURE = "EfficientNet-B3 (ImageNet) -> GlobalAveragePooling2D -> Dense(256, relu) -> Dropout(0.7) -> Dense(1, sigmoid)"


def build_model(image_size: int = 300, backbone_weights: str | None = "imagenet"):
    """Re-implementation of the architecture described by the original project (binary sigmoid head)."""
    import tensorflow as tf
    from tensorflow.keras import layers

    base = tf.keras.applications.EfficientNetB3(
        weights=backbone_weights, include_top=False, input_shape=(image_size, image_size, 3)
    )
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dense(256, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.7, name="head_dropout")(x)
    out = layers.Dense(1, activation="sigmoid", name="rop_probability")(x)
    return tf.keras.Model(inputs=base.input, outputs=out, name="rop_efficientnetb3"), base


@dataclass
class ModelInfo:
    status: str  # "trained" | "untrained_demo"
    architecture: str
    source: str
    checkpoint_sha256: str | None
    input_shape: list
    output_shape: list
    class_names: tuple
    gradcam_layer: str
    threshold: float
    clinically_validated: bool = False

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "architecture": self.architecture,
            "source": self.source,
            "checkpoint_sha256": self.checkpoint_sha256,
            "input_shape": self.input_shape,
            "output_shape": self.output_shape,
            "class_names": list(self.class_names),
            "gradcam_layer": self.gradcam_layer,
            "threshold": self.threshold,
            "clinically_validated": self.clinically_validated,
        }


class ModelNotAvailableError(RuntimeError):
    pass


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ROPModel:
    """Thread-safe lazy holder for the Keras model."""

    def __init__(self, settings):
        self.settings = settings
        self._model = None
        self._info: ModelInfo | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> ModelInfo:
        with self._lock:
            if self._model is not None:
                return self._info
            import tensorflow as tf

            s = self.settings
            if s.model_path and os.path.isfile(s.model_path):
                log.info("Loading trained checkpoint %s", s.model_path)
                model = tf.keras.models.load_model(s.model_path, compile=False)
                status, source, digest = "trained", os.path.basename(s.model_path), _sha256(s.model_path)
            elif s.allow_untrained_demo:
                log.warning(
                    "No checkpoint at %r. Running UNTRAINED DEMO model (ImageNet backbone, random seeded head). "
                    "Outputs carry no diagnostic meaning.", s.model_path,
                )
                tf.keras.utils.set_random_seed(s.demo_seed)
                model, _ = build_model(s.image_size, "imagenet")
                status, source, digest = "untrained_demo", f"imagenet-backbone+random-head(seed={s.demo_seed})", None
            else:
                raise ModelNotAvailableError(
                    f"No trained checkpoint found at '{s.model_path}' and ROP_ALLOW_UNTRAINED_DEMO is false."
                )
            self._validate(model)
            self._model = model
            self._info = ModelInfo(
                status=status,
                architecture=ARCHITECTURE,
                source=source,
                checkpoint_sha256=digest,
                input_shape=list(model.input_shape),
                output_shape=list(model.output_shape),
                class_names=CLASS_NAMES,
                gradcam_layer=s.gradcam_layer,
                threshold=s.threshold,
            )
            return self._info

    def _validate(self, model) -> None:
        s = self.settings
        in_shape = tuple(model.input_shape)
        if in_shape[1:] != (s.image_size, s.image_size, 3):
            raise ModelNotAvailableError(f"Checkpoint input shape {in_shape} != (None, {s.image_size}, {s.image_size}, 3)")
        if tuple(model.output_shape) != (None, 1):
            raise ModelNotAvailableError(
                f"Checkpoint output shape {model.output_shape} is not a single sigmoid unit (None, 1). "
                "This app only supports the binary No ROP / ROP model."
            )
        try:
            model.get_layer(s.gradcam_layer)
        except ValueError as exc:
            raise ModelNotAvailableError(f"Grad-CAM layer '{s.gradcam_layer}' not found in checkpoint") from exc

    @property
    def keras_model(self):
        if self._model is None:
            self.load()
        return self._model

    @property
    def info(self) -> ModelInfo:
        if self._info is None:
            self.load()
        return self._info

    def predict_probability(self, batch: np.ndarray) -> float:
        out = self.keras_model(batch, training=False).numpy()
        if out.shape != (1, 1):
            raise RuntimeError(f"Unexpected model output shape {out.shape}")
        return float(out[0, 0])
