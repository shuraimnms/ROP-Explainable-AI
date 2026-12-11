FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 PIP_NO_CACHE_DIR=1
WORKDIR /srv

# opencv-python-headless needs no system GL libraries, so no apt packages are required.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Cache the public ImageNet EfficientNet-B3 backbone at build time (needed for demo mode and training).
RUN python -c "import tensorflow as tf; tf.keras.applications.EfficientNetB3(weights='imagenet', include_top=False, input_shape=(300,300,3))"

COPY app ./app
COPY models ./models

RUN useradd -m appuser && cp -r /root/.keras /home/appuser/.keras && chown -R appuser /home/appuser/.keras /srv
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.getenv('PORT','8000'), timeout=4)" || exit 1
# One worker: the model is held in memory per process (~0.6-0.9 GB RAM).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
