# Test report (Phase 8)

Run on 11 Dec 2026 in a Linux x86-64 container (4 vCPU, no GPU), Python 3.12, TensorFlow-CPU 2.19.1,
Keras 3.16.0, Node 22.23, Chrome (Playwright 1.66). Every result below was produced by an actual run;
commands are in `TESTING.md`.

**Important context:** no trained ROP checkpoint exists (see LIMITATIONS.md). All model tests use the real
EfficientNet-B3 architecture with ImageNet backbone and a seeded random head ("untrained demo"), plus a
saved-and-reloaded checkpoint to exercise the trained-model code path. These tests verify that the
software works correctly. **They say nothing about diagnostic accuracy**, and no accuracy was measured.
Test images are synthetic (`samples/synthetic/`); four real fundus images from the original repo were
used for one manual smoke check only and are not redistributed.

## Summary

| Suite | Tool | Result |
|---|---|---|
| A. Installation | uv/pip, npm, docker | pass |
| B. Backend API | pytest + FastAPI TestClient | 12 / 12 pass |
| D. Model, Grad-CAM, preprocessing, dataset split | pytest | 22 / 22 pass |
| C. Frontend components | Vitest + Testing Library | 15 / 15 pass |
| C/E. End-to-end, real backend, desktop 1440×1000 + Pixel 7 | Playwright | 5 / 5 pass (1 desktop skip: mobile-only test) |
| Production build | `tsc -b && vite build` | pass (JS 291 kB, 92 kB gzip) |
| Docker image | `docker build`, `docker run` | builds; container healthy; predict 200 |
| Training pipeline smoke test | `training.train` + `training.evaluate` on 37 synthetic images | runs end to end (numbers meaningless) |

## A. Installation

| Check | Result |
|---|---|
| `pip install -r requirements-dev.txt` on Python 3.12 | pass |
| Python 3.13 | **not supported** by TensorFlow 2.19 wheels; documented |
| ImageNet EfficientNet-B3 weights download (`storage.googleapis.com`) | pass, 43.9 MB |
| `npm install` (153 packages) | pass |
| Model loads at startup, `/api/health` → `model_loaded: true` | pass |
| Docker build (python:3.12-slim, 2.48 GB) and run; HEALTHCHECK → `healthy`; RAM after load 463 MiB | pass |

## B. Backend (tests/test_api.py)

| Test | Checks | Result |
|---|---|---|
| health | 200, status ok, model status reported | pass |
| model_info | input `[null,300,300,3]`, output `[null,1]`, classes `["No ROP","ROP"]`, not validated | pass |
| predict_valid_image | 200, probabilities sum to 1, label consistent with threshold, demo warning present, filename not echoed, 4 PNGs decode to 300×300, Grad-CAM 10×10 | pass |
| predict_png | PNG accepted | pass |
| predict_is_reproducible | same image twice → identical probability and identical heatmap bytes | pass |
| rejects_text_file | `.txt` → 415 | pass |
| rejects_corrupt_jpeg | broken JPEG → 415 | pass |
| rejects_non_fundus | bright photo → 422 with explanation | pass |
| missing_field | no file → 422 | pass |
| too_large | over limit → 413 | pass |
| report_pdf | 200, `application/pdf`, valid `%PDF-` | pass |
| cors_preflight | allowed origin echoed | pass |

## D. AI model (tests/test_model.py, test_preprocessing.py, test_dataset.py)

| Test | Result |
|---|---|
| Architecture: input (None,300,300,3), output (None,1), `top_conv` = 10×10×1536 | pass |
| Class mapping index 0 = No ROP, 1 = ROP | pass |
| Output in [0,1]; repeated inference identical (abs 1e-7) | pass |
| Grad-CAM for both targets: shape 10×10, finite, in [0,1]; overlay 300×300 | pass |
| Grad-CAM equals a plain textbook GradientTape implementation (atol 1e-4) | pass |
| Combined predict+Grad-CAM pass equals separate calls | pass |
| Checkpoint save → load through "trained" path: SHA-256 recorded, same output (1e-6) | pass |
| Incompatible checkpoint (5-unit output) rejected | pass |
| Missing checkpoint with demo disabled → error (API 503) | pass |
| Decoding valid JPEG/PNG; rejects empty, text, PDF, truncated PNG, `.exe`, 10×10 image | pass (8 cases) |
| Fundus heuristic: synthetic fundus passes, bright photo fails | pass |
| Enhancement deterministic, float32, [0,255], `preprocess_input` is identity | pass |
| Dataset filename parser (both documented variants) | pass |
| Patient-level split: no infant in two splits, reproducible with seed | pass |
| Leakage detector raises on overlap | pass |

Manual smoke check (not in the suite): the four sample fundus photos shipped in the original repository
were posted to `/api/predict`. All passed the fundus check (dark fraction 0.12-0.30) and returned 200; an empty
`d.jpg` returned 415. Demo-mode outputs were 0.51-0.56 for all four, as expected from a random head.

Latency (CPU, after warm-up, measured via `timing_ms`): preprocess ~10-15 ms, inference + Grad-CAM 64-104 ms,
total ~95-175 ms. First request without warm-up was 4.8 s, so a warm-up pass was added at startup.

## C. Frontend (Vitest)

validation (3), history (4: newest-first and no filenames, 200 cap + clear, corrupt storage, CSV), Analyze
workflow (upload → predict → verdict, gauge, Grad-CAM tabs, history stored without filename; client-side
rejection of `.txt` without API call; backend 422 message shown; Offline state), and render of Dashboard,
History, Model, About with trained status (no demo banner). **15 / 15 pass.**

## E. Integration (Playwright, real FastAPI + Vite dev server)

| Test | desktop | mobile (Pixel 7) |
|---|---|---|
| Dashboard → Analyze → upload synthetic fundus → `/api/predict` 200 → verdict matches API → Grad-CAM heatmap image loads at 300 px → overlay → PDF download → History row without filename → Model page → About; **zero browser console errors** | pass | pass |
| `.txt` rejected client-side; white PNG → backend 422 → message shown | pass | pass |
| Mobile drawer navigation | n/a | pass |

Backend log during the e2e run: no tracebacks; only the expected 415/422 responses from the negative tests.
Screenshots: `docs/screenshots/` (desktop-*, mobile-*).

## Fixed issues during testing

1. `test_predict_too_large` initially patched a frozen dataclass incorrectly → patched the module setting instead.
2. Grad-CAM took ~1.5-2 s per request (eager tape + new sub-model per call) → cached `tf.function`, one pass for
   prediction and gradients: ~70-100 ms.
3. First request after startup took 4.8 s (graph tracing) → warm-up pass at startup.
4. Probability gauge threshold marker overlapped the value → moved to a tick on the arc.
5. Sidebar background did not extend in full-page screenshots → shell background gradient.
6. PDF architecture string overflowed its table cell → wrapped paragraphs.
7. Docker build failed on `apt-get` (no network) → removed apt (headless OpenCV needs no system libs), Python healthcheck.
8. e2e non-fundus test used a malformed PNG (got 415, not 422) → generated a valid PNG; now asserts 422.

## Remaining issues / not tested

- **Diagnostic accuracy: not tested** (no trained weights, dataset unreachable from this environment).
- No deployed URL tested (Render/Vercel accounts not connected); configs validated locally only.
- Cross-browser: only Chromium/Chrome. Safari/Firefox not run.
- Accessibility: semantic roles/labels used and exercised by tests; no formal WCAG audit.
- Load testing not performed.
