"""Image validation and fundus preprocessing."""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "TIFF", "WEBP"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_SIDE = 64


class InvalidImageError(ValueError):
    """Raised when an upload is not a decodable, supported image."""


class NotFundusError(ValueError):
    """Raised when an image fails the (heuristic) fundus photograph check."""


@dataclass
class FundusCheck:
    passed: bool
    dark_fraction: float
    min_dark_fraction: float


def decode_image(data: bytes, filename: str | None = None) -> np.ndarray:
    """Decode bytes into an RGB uint8 array, rejecting anything that is not a supported image."""
    if not data:
        raise InvalidImageError("The uploaded file is empty.")
    if filename:
        ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in ALLOWED_EXTENSIONS:
            raise InvalidImageError(
                f"Unsupported file extension '{ext or '(none)'}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
            )
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            rgb = np.array(im.convert("RGB"))
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidImageError("The file could not be decoded as an image.") from exc
    if fmt not in ALLOWED_FORMATS:
        raise InvalidImageError(f"Unsupported image format '{fmt}'.")
    h, w = rgb.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InvalidImageError(f"Image is too small ({w}x{h}); minimum side is {MIN_SIDE}px.")
    return rgb


def fundus_check(rgb: np.ndarray, min_dark_fraction: float) -> FundusCheck:
    """Heuristic from the original project: fundus photos have a large near-black border.

    This is NOT a validated retinal-image detector. It only rejects obviously unrelated
    pictures (documents, bright photos). See docs/LIMITATIONS.md.
    """
    small = cv2.resize(rgb, (300, 300), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    dark_fraction = float(np.mean(gray < 30))
    return FundusCheck(dark_fraction >= min_dark_fraction, round(dark_fraction, 4), min_dark_fraction)


def enhance_fundus(rgb: np.ndarray, size: int, blur_kernel: int, clahe_clip: float, clahe_tiles: int) -> np.ndarray:
    """Resize -> Gaussian blur -> CLAHE on LAB lightness. Returns float32 RGB in [0, 255]."""
    img = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    if blur_kernel and blur_kernel > 1:
        k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
        img = cv2.GaussianBlur(img, (k, k), 0)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_tiles, clahe_tiles))
    lab = cv2.merge((clahe.apply(l_chan), a_chan, b_chan))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype("float32")


def to_model_batch(enhanced: np.ndarray) -> np.ndarray:
    """Keras EfficientNet models rescale/normalise internally, so inputs stay in [0, 255].

    keras.applications.efficientnet.preprocess_input is an identity function; it is applied
    here only for parity with the original code path.
    """
    from tensorflow.keras.applications.efficientnet import preprocess_input

    return np.expand_dims(preprocess_input(enhanced.copy()), axis=0)
