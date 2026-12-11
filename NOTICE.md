# Notice and attribution

## Research this project is based on

This repository is an independent implementation of the approach described in:

> **Explainable Deep Learning Framework for Early Risk Prediction of Retinopathy of Prematurity Using EfficientNet-B3 and Grad-CAM**
> U. C. Pravallika, L. B. Vignesh, Sinchana Suresh G., N. Nanda Vardhan Reddy; supervised by Dr. Ganga Holi.
> B.Tech project report, Alliance School of Advanced Computing, Alliance University, Bengaluru, May 2026.
> GitHub owner: Bhupala Vignesh (`BhupalaVignesh`).
> Original repository: https://github.com/BhupalaVignesh/explainable-deep-learning-framework-for-early-risk-prediction-of-retinopathy-of-prematurity-using-ef
> (inspected at commit `e132274`, 14 May 2026)

The model design (EfficientNet-B3 with a GAP → Dense(256) → Dropout → sigmoid head, 300×300 input,
Gaussian blur + CLAHE preprocessing, Grad-CAM explanations, PDF report, prediction history) comes from
that work. ROP Vision AI does not claim a new model.

**The original repository has no licence file.** Under default copyright, that means no permission
to copy or redistribute its code, notebook, report PDFs, architecture images or sample images.
For that reason **none of those files are included here**. Every file in this repository was written
from scratch for ROP Vision AI, following the publicly described pipeline. If you are the original
author and want different attribution, or want to license your code so it can be merged, please open an issue.

## Third-party components

| Component | Licence | Use |
|---|---|---|
| TensorFlow / Keras | Apache-2.0 | model runtime |
| EfficientNet-B3 ImageNet weights (`keras.applications`) | Apache-2.0 | backbone initialisation, downloaded at build time |
| FastAPI, Starlette, Uvicorn | MIT / BSD-3 | API |
| OpenCV (opencv-python-headless) | Apache-2.0 | preprocessing, colour maps |
| Pillow | MIT-CMU | image decoding/validation |
| NumPy | BSD-3 | arrays |
| ReportLab | BSD-3 | PDF reports |
| React, React Router, Vite | MIT | frontend |
| lucide-react | ISC | icons |
| Inter, Plus Jakarta Sans (Google Fonts) | SIL OFL 1.1 | typography |

Grad-CAM method: Selvaraju R. R. et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
EfficientNet: Tan M., Le Q. V., *EfficientNet: Rethinking Model Scaling for CNNs*, ICML 2019.

## Data

No clinical images or patient data are included. `samples/synthetic/` contains procedurally drawn
images made by `backend/scripts/make_synthetic_fundus.py`. See `docs/DATASET.md` for the recommended
public dataset (Timkovič et al., Sci Data 2024; non-commercial use, citation required).
