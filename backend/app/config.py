"""Runtime configuration, read from environment variables (see backend/.env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # Path to a trained Keras checkpoint (.keras or .h5) with the architecture in app/model.py.
    model_path: str = field(default_factory=lambda: os.getenv("ROP_MODEL_PATH", "models/rop_efficientnetb3.keras"))
    # When no checkpoint exists, run the real EfficientNet-B3 graph with ImageNet backbone and an
    # UNTRAINED, seeded classification head so the pipeline can be exercised end to end.
    # Every response is flagged as "untrained_demo" in that case.
    allow_untrained_demo: bool = field(default_factory=lambda: _env_bool("ROP_ALLOW_UNTRAINED_DEMO", True))
    # Decision threshold on the sigmoid output P(ROP). The original notebook used 0.5, the original
    # Flask app used 0.7. We default to 0.5 and expose it; no clinical threshold is implied.
    threshold: float = field(default_factory=lambda: float(os.getenv("ROP_THRESHOLD", "0.5")))
    image_size: int = field(default_factory=lambda: int(os.getenv("ROP_IMAGE_SIZE", "300")))
    gradcam_layer: str = field(default_factory=lambda: os.getenv("ROP_GRADCAM_LAYER", "top_conv"))
    # Fundus enhancement (Gaussian blur + CLAHE on the LAB L-channel). Defaults match the original
    # Flask inference code (5x5 blur, clipLimit 2.0, 8x8 tiles).
    blur_kernel: int = field(default_factory=lambda: int(os.getenv("ROP_BLUR_KERNEL", "5")))
    clahe_clip: float = field(default_factory=lambda: float(os.getenv("ROP_CLAHE_CLIP", "2.0")))
    clahe_tiles: int = field(default_factory=lambda: int(os.getenv("ROP_CLAHE_TILES", "8")))
    # Fundus sanity check carried over from the original app: fraction of near-black pixels
    # (fundus photos have a dark border). 5000 / (300*300) ~= 0.0556 in the original.
    min_dark_fraction: float = field(default_factory=lambda: float(os.getenv("ROP_MIN_DARK_FRACTION", "0.0556")))
    enforce_fundus_check: bool = field(default_factory=lambda: _env_bool("ROP_ENFORCE_FUNDUS_CHECK", True))
    max_upload_mb: float = field(default_factory=lambda: float(os.getenv("ROP_MAX_UPLOAD_MB", "10")))
    allowed_origins: list[str] = field(
        default_factory=lambda: _env_list("ROP_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    )
    demo_seed: int = field(default_factory=lambda: int(os.getenv("ROP_DEMO_SEED", "1234")))


settings = Settings()
