"""End-to-end analysis: validate -> enhance -> predict -> Grad-CAM."""
from __future__ import annotations

import base64
import hashlib
import time
import uuid
from dataclasses import dataclass

import cv2
import numpy as np

from .gradcam import predict_with_gradcam, render_overlay
from .model import CLASS_NAMES, ROPModel
from .preprocessing import NotFundusError, decode_image, enhance_fundus, fundus_check, to_model_batch


def _png_b64(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


@dataclass
class Analysis:
    payload: dict
    original: np.ndarray
    display: np.ndarray
    enhanced: np.ndarray
    heatmap_rgb: np.ndarray
    overlay: np.ndarray


def analyse(data: bytes, filename: str | None, model: ROPModel, settings) -> Analysis:
    t0 = time.perf_counter()
    rgb = decode_image(data, filename)
    check = fundus_check(rgb, settings.min_dark_fraction)
    if settings.enforce_fundus_check and not check.passed:
        raise NotFundusError(
            "This does not look like a retinal fundus photograph (no dark circular border detected). "
            f"Dark-pixel fraction {check.dark_fraction:.3f} < {check.min_dark_fraction:.3f}."
        )

    enhanced = enhance_fundus(rgb, settings.image_size, settings.blur_kernel, settings.clahe_clip, settings.clahe_tiles)
    batch = to_model_batch(enhanced)
    t1 = time.perf_counter()
    # One forward+backward pass gives both the prediction and the Grad-CAM map.
    p_rop, heat, idx = predict_with_gradcam(model.keras_model, batch, settings.gradcam_layer, settings.threshold)
    t2 = time.perf_counter()

    label = CLASS_NAMES[idx]
    # Same definition as the original code: probability mass of the predicted class.
    class_probability = p_rop if idx == 1 else 1.0 - p_rop

    display = cv2.resize(rgb, (settings.image_size, settings.image_size), interpolation=cv2.INTER_AREA)
    heat_rgb, overlay = render_overlay(display, heat)
    t3 = time.perf_counter()

    info = model.info
    payload = {
        "request_id": uuid.uuid4().hex[:12],
        # Content hash only (no filename) so history can de-duplicate without storing identifiers.
        "image_sha256": hashlib.sha256(data).hexdigest(),
        "prediction": {
            "label": label,
            "class_index": idx,
            "probability_rop": round(p_rop, 6),
            "probability_no_rop": round(1.0 - p_rop, 6),
            "predicted_class_probability": round(class_probability, 6),
            "threshold": settings.threshold,
            "task": "binary (No ROP vs ROP); not a stage / zone / plus-disease classifier",
        },
        "model": info.as_dict(),
        "fundus_check": {
            "passed": check.passed,
            "dark_fraction": check.dark_fraction,
            "min_dark_fraction": check.min_dark_fraction,
            "enforced": settings.enforce_fundus_check,
        },
        "gradcam": {
            "layer": settings.gradcam_layer,
            "target_class": label,
            "resolution": list(heat.shape),
        },
        "images": {
            "original_png": _png_b64(display),
            "enhanced_png": _png_b64(np.clip(enhanced, 0, 255).astype("uint8")),
            "heatmap_png": _png_b64(heat_rgb),
            "overlay_png": _png_b64(overlay),
        },
        "input": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
        "timing_ms": {
            "preprocess": round((t1 - t0) * 1000, 1),
            "inference_and_gradcam": round((t2 - t1) * 1000, 1),
            "render": round((t3 - t2) * 1000, 1),
            "total": round((t3 - t0) * 1000, 1),
        },
        "disclaimer": (
            "Research prototype. Not a medical device and not clinically validated. "
            "Do not use for diagnosis or treatment decisions."
        ),
    }
    if info.status != "trained":
        payload["warning"] = (
            "UNTRAINED DEMO MODEL: no trained ROP checkpoint is loaded. The classification head has random "
            "weights, so this output is meaningless and is shown only to exercise the pipeline."
        )
    return Analysis(payload, rgb, display, enhanced, heat_rgb, overlay)
