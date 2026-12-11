"""Backend API tests (FastAPI TestClient, real model graph in untrained-demo mode)."""
import base64

import cv2
import numpy as np


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_status"] == "untrained_demo"


def test_model_info(client):
    r = client.get("/api/model")
    assert r.status_code == 200
    j = r.json()
    assert j["input_shape"] == [None, 300, 300, 3] and j["output_shape"] == [None, 1]
    assert j["class_names"] == ["No ROP", "ROP"]
    assert j["clinically_validated"] is False


def test_predict_valid_image(client, fundus_jpg):
    r = client.post("/api/predict", files={"image": ("eye.jpg", fundus_jpg, "image/jpeg")})
    assert r.status_code == 200, r.text
    j = r.json()
    p = j["prediction"]
    assert p["label"] in ("No ROP", "ROP")
    assert abs(p["probability_rop"] + p["probability_no_rop"] - 1) < 1e-5
    assert (p["label"] == "ROP") == (p["probability_rop"] >= p["threshold"])
    assert "warning" in j  # demo mode must always be flagged
    assert "eye.jpg" not in r.text  # filename is never echoed or stored
    for key in ("original_png", "enhanced_png", "heatmap_png", "overlay_png"):
        img = cv2.imdecode(np.frombuffer(base64.b64decode(j["images"][key]), np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (300, 300, 3)
    assert j["gradcam"]["layer"] == "top_conv" and j["gradcam"]["resolution"] == [10, 10]


def test_predict_png(client, fundus_png):
    r = client.post("/api/predict", files={"image": ("eye.png", fundus_png, "image/png")})
    assert r.status_code == 200


def test_predict_is_reproducible(client, fundus_jpg):
    a = client.post("/api/predict", files={"image": ("a.jpg", fundus_jpg, "image/jpeg")}).json()
    b = client.post("/api/predict", files={"image": ("b.jpg", fundus_jpg, "image/jpeg")}).json()
    assert a["prediction"]["probability_rop"] == b["prediction"]["probability_rop"]
    assert a["images"]["heatmap_png"] == b["images"]["heatmap_png"]


def test_predict_rejects_text_file(client):
    r = client.post("/api/predict", files={"image": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_predict_rejects_corrupt_jpeg(client):
    r = client.post("/api/predict", files={"image": ("eye.jpg", b"\xff\xd8\xff\xe0garbage", "image/jpeg")})
    assert r.status_code == 415


def test_predict_rejects_non_fundus(client, bright_photo_jpg):
    r = client.post("/api/predict", files={"image": ("cat.jpg", bright_photo_jpg, "image/jpeg")})
    assert r.status_code == 422
    assert "fundus" in r.json()["detail"]


def test_predict_missing_field(client):
    assert client.post("/api/predict").status_code == 422


def test_predict_too_large(client, monkeypatch):
    import dataclasses

    from app import main
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, max_upload_mb=0.001))
    big = b"\xff\xd8" + b"0" * 5000
    r = client.post("/api/predict", files={"image": ("big.jpg", big, "image/jpeg")})
    assert r.status_code == 413


def test_report_pdf(client, fundus_jpg):
    r = client.post("/api/report", files={"image": ("eye.jpg", fundus_jpg, "image/jpeg")})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content[:5] == b"%PDF-" and len(r.content) > 5000


def test_cors_preflight(client):
    r = client.options("/api/predict", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
