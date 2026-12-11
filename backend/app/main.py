"""ROP Vision AI - FastAPI backend."""
from __future__ import annotations

import logging
import os
import platform
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from . import __version__
from .config import settings
from .inference import analyse
from .model import ModelNotAvailableError, ROPModel
from .preprocessing import ALLOWED_EXTENSIONS, InvalidImageError, NotFundusError
from .report import build_pdf

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rop.api")

@asynccontextmanager
async def lifespan(_app):
    if os.getenv("ROP_LAZY_LOAD", "false").lower() not in {"1", "true", "yes"}:
        try:
            info = rop_model.load()
            # Trace the combined predict+Grad-CAM graph once so the first user request is fast.
            import numpy as np

            from .gradcam import predict_with_gradcam
            dummy = np.zeros((1, settings.image_size, settings.image_size, 3), np.float32)
            predict_with_gradcam(rop_model.keras_model, dummy, settings.gradcam_layer, settings.threshold)
            log.info("Model ready: status=%s source=%s", info.status, info.source)
        except Exception:  # /api/health reports the failure
            log.exception("Model failed to load at startup")
    yield


app = FastAPI(
    lifespan=lifespan,
    title="ROP Vision AI API",
    version=__version__,
    description="Binary ROP / No ROP screening prototype (EfficientNet-B3) with Grad-CAM. Research use only.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
rop_model = ROPModel(settings)


async def _read_upload(file: UploadFile) -> bytes:
    limit = int(settings.max_upload_mb * 1024 * 1024)
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb:g} MB limit.")
    return data


def _run(data: bytes, filename: str | None):
    try:
        return analyse(data, filename, rop_model, settings)
    except InvalidImageError as exc:
        raise HTTPException(415, str(exc)) from exc
    except NotFundusError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ModelNotAvailableError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/api/health")
def health():
    body = {"status": "ok", "version": __version__, "model_loaded": rop_model.loaded}
    if rop_model.loaded:
        body["model_status"] = rop_model.info.status
    return body


@app.get("/api/model")
def model_info():
    try:
        info = rop_model.info.as_dict()
    except ModelNotAvailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {
        **info,
        "preprocessing": {
            "image_size": settings.image_size,
            "gaussian_blur_kernel": settings.blur_kernel,
            "clahe_clip_limit": settings.clahe_clip,
            "clahe_tile_grid": settings.clahe_tiles,
            "normalisation": "inputs in [0,255]; Keras EfficientNet applies its own Rescaling+Normalization layers",
        },
        "accepted_extensions": sorted(ALLOWED_EXTENSIONS),
        "max_upload_mb": settings.max_upload_mb,
        "runtime": {"python": platform.python_version()},
    }


@app.post("/api/predict")
async def predict(image: UploadFile = File(...)):
    data = await _read_upload(image)
    result = _run(data, image.filename)
    log.info("predict id=%s label=%s p=%.4f status=%s total_ms=%s",
             result.payload["request_id"], result.payload["prediction"]["label"],
             result.payload["prediction"]["probability_rop"], result.payload["model"]["status"],
             result.payload["timing_ms"]["total"])
    return result.payload


@app.post("/api/report")
async def report(image: UploadFile = File(...)):
    data = await _read_upload(image)
    result = _run(data, image.filename)
    pdf = build_pdf(result)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="rop-vision-report-{result.payload["request_id"]}.pdf"'})


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": "Internal server error"}, status_code=500)
