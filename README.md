<p align="center"><img src="frontend/public/logo.svg" width="72" alt="ROP Vision AI logo"></p>
<h1 align="center">ROP Vision AI</h1>
<p align="center">Explainable EfficientNet-B3 + Grad-CAM research prototype for retinopathy of prematurity (ROP) screening</p>

> **Research prototype. Not a medical device. No trained weights are included.**
> Out of the box the API runs the real EfficientNet-B3 graph and Grad-CAM with an *untrained* classification
> head, and every screen, API response and PDF says so. Train your own checkpoint (below) to get meaningful outputs.

![Results screen](docs/screenshots/desktop-results.png)

## What this is

An independent, re-implemented and redesigned version of
*“Explainable Deep Learning Framework for Early Risk Prediction of Retinopathy of Prematurity Using
EfficientNet-B3 and Grad-CAM”* (U. C. Pravallika, L. B. Vignesh, Sinchana Suresh G., N. Nanda Vardhan Reddy,
Alliance University, 2026; [original repository](https://github.com/BhupalaVignesh/explainable-deep-learning-framework-for-early-risk-prediction-of-retinopathy-of-prematurity-using-ef)).
The model design is theirs; this project does not claim a new model. The original repository has **no licence**,
so none of its files are copied: all code here was written from scratch. See [NOTICE.md](NOTICE.md).

| | |
|---|---|
| Task | binary: **No ROP** vs **ROP** (not stage/zone/plus disease) |
| Model | EfficientNet-B3 (ImageNet) → GAP → Dense 256 → Dropout 0.7 → sigmoid, input 300×300 |
| Preprocessing | resize, Gaussian blur 5×5, CLAHE on LAB lightness (clip 2.0, 8×8) |
| Explainability | Grad-CAM on `top_conv` (10×10) for the predicted class |
| Backend | FastAPI, TensorFlow 2.19 (CPU), ReportLab PDF · Docker → Render |
| Frontend | React 19 + Vite + TypeScript, navy/cyan/white dashboard · Vercel |
| Privacy | API stores nothing; history lives in the browser and holds only an image hash, the output and a time |

## Features

Upload with drag and drop · client and server validation (type, decode, size, fundus heuristic) · preview ·
real EfficientNet-B3 inference · Grad-CAM heatmap, overlay, enhanced view and a draggable before/after slider ·
probability gauge with threshold · PDF report export · anonymised history with CSV export · model and pipeline
page · responsive layout with mobile drawer · health endpoint · patient-level training and evaluation scripts.

## Quick start

```bash
# backend (Python 3.10-3.12)
cd backend && python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && uvicorn app.main:app --port 8000
# frontend (Node 20+)
cd frontend && npm install && npm run dev      # open http://localhost:5173
```

Upload `samples/synthetic/synthetic_fundus_1.jpg` (synthetic, no patient data) on the Analyze page.
Full guide: [docs/INSTALLATION.md](docs/INSTALLATION.md).

## Getting a real model

```bash
cd backend
python -m training.train --images-dir /data/rop/images_stack_without_captions --out models/
python -m training.evaluate --model models/rop_efficientnetb3.keras --splits models/splits.csv
```

Uses patient-level splits with a leakage check. Recommended data: Timkovič et al., Sci Data 2024
(non-commercial use, cite). See [docs/DATASET.md](docs/DATASET.md). Report only numbers from `metrics_test.json`.

## Documentation

| Doc | Contents |
|---|---|
| [docs/ORIGINAL_ANALYSIS.md](docs/ORIGINAL_ANALYSIS.md) | search, verification and audit of the original repo (incl. flipped predictions and leakage) |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | diagrams, how EfficientNet-B3 / preprocessing / Grad-CAM / confidence / loading work, API |
| [docs/CHANGES_FROM_ORIGINAL.md](docs/CHANGES_FROM_ORIGINAL.md) | every functional difference and why |
| [docs/DATASET.md](docs/DATASET.md) | dataset source, licence, label mapping, split rules |
| [docs/INSTALLATION.md](docs/INSTALLATION.md) | local and Docker setup, env vars |
| [docs/TESTING.md](docs/TESTING.md) / [docs/TEST_REPORT.md](docs/TEST_REPORT.md) | how to run tests / results |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Render (API) + Vercel (UI) |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | known limitations |

## Tests

Backend 34/34, frontend 15/15, Playwright end-to-end 5/5 (desktop + mobile, real backend). Details and caveats in
[docs/TEST_REPORT.md](docs/TEST_REPORT.md). No diagnostic accuracy has been measured.

## Screenshots

| Dashboard | Upload | Grad-CAM |
|---|---|---|
| ![](docs/screenshots/desktop-dashboard.png) | ![](docs/screenshots/desktop-upload.png) | ![](docs/screenshots/desktop-gradcam-overlay.png) |
| **History** | **Model** | **Mobile** |
| ![](docs/screenshots/desktop-history.png) | ![](docs/screenshots/desktop-model.png) | ![](docs/screenshots/mobile-results.png) |

## Licence

Code: MIT ([LICENSE](LICENSE)). Original research attribution and third-party notices: [NOTICE.md](NOTICE.md).
No dataset or weights are distributed.
