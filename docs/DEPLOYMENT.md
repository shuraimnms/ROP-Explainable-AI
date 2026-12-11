# Deployment (Phase 9)

Frontend → **Vercel** (static SPA). Backend → **Render** (Docker web service, CPU).
TensorFlow inference is not deployed to Vercel serverless functions: the TF wheel (~600 MB) exceeds
the function size limit and cold starts would reload the model on every invocation.

## Backend on Render

1. Push this repo to GitHub.
2. Render dashboard → New → Blueprint → select the repo (uses `render.yaml`), or New → Web Service →
   Docker, root directory `backend`.
3. Plan: the container uses ~460 MB RAM idle after loading (measured with `docker stats`), more under load.
   Use an instance with **at least 1 GB, ideally 2 GB** (`standard` in `render.yaml`). The 512 MB tiers will
   run out of memory. No GPU is needed: one prediction + Grad-CAM takes ~0.1 s on CPU after warm-up.
4. Environment:
   - `ROP_ALLOWED_ORIGINS=https://<your-app>.vercel.app`
   - `ROP_ALLOW_UNTRAINED_DEMO=false` once a trained checkpoint is available (recommended)
   - `ROP_MODEL_PATH=models/rop_efficientnetb3.keras`
5. Getting the checkpoint onto Render (weights are never committed): attach a Render Disk and upload
   the file to it (set `ROP_MODEL_PATH` to the disk path), or bake it into a private image built in CI.
6. Health check path: `/api/health` (also used by the Docker `HEALTHCHECK`).
7. Startup takes ~30-60 s (TensorFlow import, model load, graph trace).

## Frontend on Vercel

1. Vercel → Add New Project → import the repo → **Root Directory: `frontend`** (framework auto-detected as Vite).
2. Environment variable: `VITE_API_BASE_URL=https://<your-service>.onrender.com`
3. Deploy. `vercel.json` adds SPA rewrites and basic security headers.
4. Put the Vercel URL into the backend's `ROP_ALLOWED_ORIGINS` and redeploy the backend.

## Production checklist

- [ ] `ROP_ALLOW_UNTRAINED_DEMO=false` and a checkpoint with documented evaluation (`metrics_test.json`)
- [ ] `ROP_ALLOWED_ORIGINS` set to the exact frontend origin
- [ ] HTTPS only (default on both platforms)
- [ ] Single uvicorn worker per instance (model held in memory); scale horizontally
- [ ] Do not log images; logs contain only request id, label, P(ROP), timing
- [ ] Display the research-use disclaimer (built in)
