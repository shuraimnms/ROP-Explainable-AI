"""Grad-CAM (Selvaraju et al., 2017) for the single-unit sigmoid classifier."""
from __future__ import annotations

import cv2
import numpy as np

_COMPILED: dict = {}


def _compiled(model, layer_name: str):
    """One traced tf.function per (model, layer): a single forward+backward pass returning
    P(ROP), the conv activations and d P(ROP) / d activations."""
    import tensorflow as tf

    key = (id(model), layer_name)
    if key not in _COMPILED:
        grad_model = tf.keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])

        @tf.function(reduce_retracing=True)
        def run(x):
            with tf.GradientTape() as tape:
                conv_out, preds = grad_model(x, training=False)
                score = preds[:, 0]
            return preds, conv_out, tape.gradient(score, conv_out)

        _COMPILED[key] = run
    return _COMPILED[key]


def _cam(conv_out: np.ndarray, grads: np.ndarray) -> np.ndarray:
    weights = grads.mean(axis=(0, 1, 2))  # channel importance: global-average-pooled gradients
    cam = np.maximum((conv_out[0] * weights).sum(axis=-1), 0)
    peak = float(cam.max())
    return (cam / peak if peak > 0 else np.zeros_like(cam)).astype("float32")


def predict_with_gradcam(model, batch: np.ndarray, layer_name: str, threshold: float):
    """Return (P(ROP), heatmap for the predicted class, predicted class index).

    For the predicted class "ROP" the map uses gradients of P(ROP) (as in the original code).
    For "No ROP" it uses gradients of P(No ROP) = 1 - P(ROP), i.e. the negated gradients, so the
    map explains the class that was actually output.
    """
    import tensorflow as tf

    preds, conv_out, grads = _compiled(model, layer_name)(tf.convert_to_tensor(batch, tf.float32))
    if grads is None:
        raise RuntimeError("Gradient is None; Grad-CAM layer is not connected to the output.")
    p = float(preds.numpy()[0, 0])
    idx = 1 if p >= threshold else 0
    g = grads.numpy() if idx == 1 else -grads.numpy()
    return p, _cam(conv_out.numpy(), g), idx


def gradcam_heatmap(model, batch: np.ndarray, layer_name: str, target: str = "rop") -> np.ndarray:
    """Heatmap in [0, 1] at the conv layer's resolution for target "rop" or "no_rop"."""
    import tensorflow as tf

    _preds, conv_out, grads = _compiled(model, layer_name)(tf.convert_to_tensor(batch, tf.float32))
    g = grads.numpy() if target == "rop" else -grads.numpy()
    return _cam(conv_out.numpy(), g)


def render_overlay(base_rgb_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4):
    """Upsample the heatmap to the image size and blend a JET colour map over the image.

    Returns (heatmap_rgb, overlay_rgb), both uint8.
    """
    h, w = base_rgb_uint8.shape[:2]
    hm = cv2.resize(heatmap.astype("float32"), (w, h), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.uint8(np.clip(hm, 0, 1) * 255)
    colour = cv2.cvtColor(cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(base_rgb_uint8, 1 - alpha, colour, alpha, 0)
    return colour, overlay
