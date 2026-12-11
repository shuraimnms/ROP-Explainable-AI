import io
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from make_synthetic_fundus import synth_fundus  # noqa: E402


def _encode(rgb, ext=".jpg"):
    ok, buf = cv2.imencode(ext, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="session")
def fundus_jpg():
    return _encode(synth_fundus(seed=0))


@pytest.fixture(scope="session")
def fundus_png():
    return _encode(synth_fundus(seed=1), ".png")


@pytest.fixture(scope="session")
def bright_photo_jpg():
    """A bright image with no dark border (should fail the fundus heuristic)."""
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(180, 30, (400, 400, 3)), 0, 255).astype(np.uint8)
    return _encode(img)


@pytest.fixture(scope="session")
def client():
    os.environ.setdefault("ROP_MODEL_PATH", "/nonexistent/model.keras")  # force demo mode in tests
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c
