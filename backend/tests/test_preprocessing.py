import numpy as np
import pytest

from app.preprocessing import (
    InvalidImageError, decode_image, enhance_fundus, fundus_check, to_model_batch,
)


def test_decode_valid_jpeg(fundus_jpg):
    rgb = decode_image(fundus_jpg, "eye.jpg")
    assert rgb.dtype == np.uint8 and rgb.shape == (640, 640, 3)


def test_decode_valid_png(fundus_png):
    assert decode_image(fundus_png, "eye.png").shape[2] == 3


@pytest.mark.parametrize("data,name", [
    (b"", "a.jpg"),
    (b"not an image at all", "a.jpg"),
    (b"%PDF-1.4 fake", "a.pdf"),
    (b"\x89PNG\r\n\x1a\n" + b"\x00" * 20, "truncated.png"),
])
def test_decode_rejects_invalid(data, name):
    with pytest.raises(InvalidImageError):
        decode_image(data, name)


def test_decode_rejects_bad_extension(fundus_jpg):
    with pytest.raises(InvalidImageError):
        decode_image(fundus_jpg, "eye.exe")


def test_decode_rejects_tiny_image():
    import cv2
    ok, buf = cv2.imencode(".png", np.zeros((10, 10, 3), np.uint8))
    with pytest.raises(InvalidImageError):
        decode_image(buf.tobytes(), "tiny.png")


def test_fundus_check(fundus_jpg, bright_photo_jpg):
    assert fundus_check(decode_image(fundus_jpg), 0.0556).passed
    assert not fundus_check(decode_image(bright_photo_jpg), 0.0556).passed


def test_enhance_shape_range_and_determinism(fundus_jpg):
    rgb = decode_image(fundus_jpg)
    a = enhance_fundus(rgb, 300, 5, 2.0, 8)
    b = enhance_fundus(rgb, 300, 5, 2.0, 8)
    assert a.shape == (300, 300, 3) and a.dtype == np.float32
    assert 0 <= a.min() and a.max() <= 255
    np.testing.assert_array_equal(a, b)
    batch = to_model_batch(a)
    assert batch.shape == (1, 300, 300, 3)
    np.testing.assert_array_equal(batch[0], a)  # EfficientNet preprocess_input is identity
