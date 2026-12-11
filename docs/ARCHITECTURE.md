# Architecture and how it works (Phase 4)

## System overview

```mermaid
flowchart LR
  U[Browser<br/>React + Vite SPA<br/>Vercel] -- "POST /api/predict (multipart image)" --> A
  U -- "POST /api/report" --> A
  U -- "GET /api/health, /api/model" --> A
  U <-. "history (hash, output, time)<br/>localStorage only" .-> LS[(Browser storage)]
  subgraph Render["Render web service (Docker, CPU)"]
    A[FastAPI app] --> V[Validate & decode<br/>Pillow]
    V --> F[Fundus heuristic<br/>dark-border check]
    F --> P[Enhance<br/>resize 300, blur, CLAHE]
    P --> M[EfficientNet-B3 classifier<br/>TensorFlow/Keras]
    M --> G[Grad-CAM<br/>top_conv 10x10]
    G --> R[Render PNGs / PDF<br/>OpenCV, ReportLab]
    CK[(Checkpoint<br/>ROP_MODEL_PATH)] -.-> M
  end
```

## Request workflow

```mermaid
sequenceDiagram
  participant B as Browser
  participant API as FastAPI
  participant M as Keras model
  B->>B: client check (extension, size <= 10 MB)
  B->>API: POST /api/predict (image)
  API->>API: decode with Pillow, reject non-images (415)
  API->>API: dark-border fundus check, reject (422)
  API->>API: resize 300x300, GaussianBlur 5x5, CLAHE(L, clip 2.0, 8x8)
  API->>M: one traced pass: P(ROP), top_conv activations, dP/dA
  M-->>API: p, A, grads
  API->>API: label = ROP if p >= threshold; Grad-CAM for predicted class
  API-->>B: JSON (label, probabilities, model status, 4 PNGs, timings)
  B->>B: show verdict, gauge, Grad-CAM viewer; save hash+output to localStorage
  B->>API: POST /api/report (same image) -> PDF download
```

## Model

```mermaid
flowchart TB
  I["Input 300x300x3 (RGB, 0-255)"] --> N["Rescaling + Normalization (inside Keras EfficientNet)"]
  N --> E["EfficientNet-B3 backbone (ImageNet), 7 MBConv stages"]
  E --> T["top_conv 10x10x1536  <- Grad-CAM layer"]
  T --> GAP[GlobalAveragePooling2D 1536]
  GAP --> D["Dense 256, ReLU"]
  D --> DO[Dropout 0.7]
  DO --> S["Dense 1, sigmoid = P(ROP)"]
```

## Answers to the Phase 4 questions

**1. How EfficientNet-B3 works.** EfficientNet scales depth, width and input resolution together with a
fixed compound coefficient. B3 uses 300×300 inputs, ~10.8 M backbone parameters, and is built from
MBConv blocks (inverted residual + depthwise convolution + squeeze-and-excitation). The Keras version
includes its own rescaling and ImageNet normalisation layers, so it takes raw 0-255 pixels.

**2. How the model is trained.** `backend/training/train.py`: ImageNet backbone, new head; phase 1 trains
only the head (backbone frozen, Adam 1e-3); phase 2 unfreezes the last 30 backbone layers with BatchNorm kept
frozen (Adam 1e-5). Binary cross-entropy, balanced class weights, flips/90° rotations/brightness/contrast
augmentation, early stopping and checkpointing on validation AUC. Splits are by patient.
(The original notebook used label smoothing 0.1 and image-level splits; see CHANGES_FROM_ORIGINAL.md.)

**3. Preprocessing.** `app/preprocessing.py`: decode with Pillow → RGB → resize to 300×300 (area
interpolation) → Gaussian blur 5×5 → convert to LAB → CLAHE on L (clip 2.0, 8×8 tiles) → back to RGB float32.
The same function is used in training and inference so they cannot drift apart.

**4. How predictions are generated.** The model outputs one sigmoid value `p = P(ROP)`. The label is
`ROP` if `p >= ROP_THRESHOLD` (default 0.5), else `No ROP`.

**5. How Grad-CAM generates heatmaps.** For the predicted class score `y` (p for ROP, 1-p for No ROP), take
the activations `A` of `top_conv` (10×10×1536) and their gradients `dy/dA`. Channel weights are the spatial
mean of the gradients; the map is `ReLU(Σ_k w_k A_k)`, normalised to [0,1], bilinearly upsampled to 300×300,
coloured with the JET map and blended at 40 % over the input. Prediction and gradients come from one
`tf.function` pass (~70-100 ms on CPU after warm-up). A test checks it against a plain textbook implementation.

**6. How confidence is calculated.** `predicted_class_probability` = `p` for ROP and `1-p` for No ROP,
the same definition as the original. It is an uncalibrated network output, not a clinical risk or a
measure of correctness. Both `P(ROP)` and `P(No ROP)` are always returned.

**7. Frontend ↔ backend.** The SPA calls `fetch` with `multipart/form-data` to `${VITE_API_BASE_URL}/api/*`.
In development Vite proxies `/api` to `localhost:8000`; in production CORS allows only `ROP_ALLOWED_ORIGINS`.
Images come back as base64 PNG data URLs. The API is stateless and stores nothing.

**8. How the model is loaded.** At startup (`lifespan`) `ROPModel.load()` reads `ROP_MODEL_PATH` with
`tf.keras.models.load_model`, checks input `(None,300,300,3)`, output `(None,1)` and that the Grad-CAM layer
exists, records the file's SHA-256, then runs one dummy pass to trace the graph. If no file exists and
`ROP_ALLOW_UNTRAINED_DEMO=true`, it builds the same architecture with ImageNet backbone and a seeded random
head and labels every response `untrained_demo`. With demo disabled it refuses to serve (HTTP 503).

## API

| Method | Path | Purpose | Errors |
|---|---|---|---|
| GET | `/api/health` | liveness + model status (Render health check) | |
| GET | `/api/model` | architecture, shapes, classes, threshold, preprocessing | 503 no model |
| POST | `/api/predict` | field `image`; returns JSON with label, probabilities, PNGs | 413 too large, 415 not an image, 422 not fundus / missing field, 503 |
| POST | `/api/report` | field `image`; returns PDF | as above |
| GET | `/docs` | OpenAPI UI | |

## Repository layout

```
backend/
  app/            config, preprocessing, model, gradcam, inference, report, main (FastAPI)
  training/       dataset indexing + patient split, train.py, evaluate.py
  scripts/        make_synthetic_fundus.py
  tests/          pytest: preprocessing, model, Grad-CAM, API, dataset split
  Dockerfile, requirements*.txt, .env.example, models/README.md
frontend/
  src/            pages (Dashboard, Analyze, History, Model, About), components, lib (api, history, validation)
  tests/          vitest + Testing Library
  e2e/            Playwright end-to-end (real backend), writes docs/screenshots
  vercel.json, .env.example
docs/             this file, analysis, changes, dataset, install, testing, report, deployment, limitations
samples/synthetic synthetic fundus-like images (no patient data)
render.yaml       Render blueprint for the API
```
