# Modification record: differences from the original project

No original code was copied (no licence). The pipeline was reimplemented; every functional difference is listed here.

| # | Area | Original | ROP Vision AI | Why |
|---|---|---|---|---|
| 1 | Framework | Flask + Jinja templates | FastAPI JSON API + React SPA | separate Vercel/Render deployment, testable API |
| 2 | Architecture | B3 → GAP → Dense256 → Dropout0.7 → sigmoid | **unchanged** | preserve model |
| 3 | Input / normalisation | 300×300, `preprocess_input` (identity) | **unchanged** | |
| 4 | Enhancement params | train: blur 3, clip 1.3 · app: blur 5, clip 2.0 | one function for both, defaults blur 5 / clip 2.0, configurable | remove train/serve skew |
| 5 | Saving enhanced images | `(img*255).astype(uint8)` overflow | no intermediate files; enhancement on the fly | bug |
| 6 | Threshold | app 0.7, notebook 0.5 | 0.5 default, `ROP_THRESHOLD` env | consistency; no clinical threshold implied |
| 7 | Confidence | p or 1-p | **same definition**, renamed "probability of predicted class"; both class probabilities returned | clarity |
| 8 | Grad-CAM layer | app `top_conv`, notebook `block7b_project_conv` | `top_conv` (configurable) | last conv layer before pooling |
| 9 | Grad-CAM target | always P(ROP) | predicted class (P(ROP) or 1-P(ROP)) | map explains the shown label |
| 10 | Grad-CAM speed | new grad model + eager tape every call | cached `tf.function`, prediction and gradients in one pass | ~2 s → ~0.1 s |
| 11 | Overlay | `heatmap*0.4 + img` (can exceed 255) | `addWeighted(0.6, 0.4)` | correct blending |
| 12 | Fundus check | >5000 dark px of 90k, hard-coded | same rule as a fraction (0.0556), configurable, reported in response | preserve behaviour |
| 13 | Upload handling | saved to disk under user-supplied filename | in-memory only; extension + Pillow decode + size limits | path traversal / privacy |
| 14 | History | server CSV with filenames | browser localStorage: image hash, output, time only | filenames can carry GA/BW identifiers |
| 15 | PDF | fixed text claiming "abnormal blood vessel patterns" | states model output, probabilities, model status, disclaimer; no clinical claims | avoid invented findings |
| 16 | Explanation text | asserts vessel abnormalities | removed | the model does not detect vessels |
| 17 | Split | image-level random | patient-level, stratified, leakage assertion | leakage |
| 18 | Evaluation | 2 % predictions flipped on purpose | raw predictions, AUC + patient bootstrap CI | integrity |
| 19 | Loss | BCE + label smoothing 0.1, repeated fits | BCE, two-phase, early stop on val AUC, BN frozen | standard fine-tuning |
| 20 | Missing weights | app crashes | explicit `untrained_demo` mode flagged everywhere, or 503 | honesty |
| 21 | Branding | generic | ROP Vision AI, navy/cyan/white | requested |
