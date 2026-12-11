# Installation and local run

Requirements: Python **3.10-3.12** (TensorFlow 2.19 has no 3.13 wheels), Node.js **20+** (tested 22), ~3 GB disk, 2 GB RAM.

## 1. Backend

```bash
cd backend
python3.12 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                          # or requirements.txt without test tools
cp .env.example .env                                         # optional, defaults work locally
# optional: put a trained checkpoint at backend/models/rop_efficientnetb3.keras
uvicorn app.main:app --reload --port 8000
```

First start downloads the public ImageNet EfficientNet-B3 weights (44 MB) to `~/.keras/models`.
Check: http://localhost:8000/api/health and http://localhost:8000/docs.
Without a checkpoint you will see `"model_status": "untrained_demo"`.

## 2. Frontend

```bash
cd frontend
npm install
npm run dev            # http://localhost:5173 (proxies /api to :8000)
```

## 3. Try it

Open http://localhost:5173 → Analyze image → upload `samples/synthetic/synthetic_fundus_1.jpg`
(or your own fundus photo) → Analyze → Grad-CAM tabs → Export PDF.

## Docker (backend)

```bash
cd backend
docker build -t rop-vision-api .
docker run -p 8000:8000 -v "$PWD/models:/srv/models:ro" rop-vision-api
```

## Environment variables

See `backend/.env.example` and `frontend/.env.example`. Nothing secret is required.
