# Phase 1-2: locating and verifying the original implementation

Searched 11 Dec 2026: GitHub repository search (exact title, "retinopathy of prematurity efficientnet",
"retinopathy of prematurity grad-cam", "ROP explainable efficientnet-b3") and web search for the exact title.

## Result

| Candidate | Matches the paper? | Licence | Notes |
|---|---|---|---|
| **BhupalaVignesh/explainable-deep-learning-framework-for-early-risk-prediction-of-retinopathy-of-prematurity-using-ef** | **Yes: exact title, EfficientNet-B3 + Grad-CAM, author's capstone report in `doc/`** | **None** | the original implementation |
| leehuido-git/fundus-classification | No (EfficientNet-B0, 3 classes) | none | unrelated |
| Saad99367/ROP_GraduationProject_HybridModel- | No (B3 + Transformer + fuzzy logic) | none | different method |
| institutemalabar-beep/retinopathy-of-prematurity | No (segmentation + classification) | MIT | different method |
| duashaindeewarie-commits/OptiROP | No (multi-CNN fusion) | none | different method |

No peer-reviewed paper with this exact title was found on the web. The work exists as a B.Tech project
report (`doc/Final_Report.pdf`; Alliance University, Bengaluru, May 2026; authors U. C. Pravallika,
L. B. Vignesh, Sinchana Suresh G., N. Nanda Vardhan Reddy; supervisor Dr. Ganga Holi) inside the repository.

## What the original repository contains (commit e132274)

```
README.md, requirements.txt, setup_instructions.md
architecture/Architecture.png, architecture/System Architecture.png
doc/Final Report.pdf, doc/Final_Report.pdf
src/ROP_Final_Implementaion_part.ipynb      Colab training notebook
src/rop_final_implementaion_part.py         same notebook exported
src/ROP Web Interface/app.py                Flask app (upload, predict, Grad-CAM, PDF, CSV history)
src/ROP Web Interface/templates/*.html      index / result / history pages
src/ROP Web Interface/static/...            4 sample fundus uploads, 1 Grad-CAM jpg, 1 report pdf, history.csv
```

## Missing or unusable

| Item | Status |
|---|---|
| Licence | **Missing.** Code cannot legally be copied or redistributed. |
| Trained weights `rop_detection_model.h5` | **Not committed.** `app.py` cannot start without it. |
| Dataset | Private Google Drive zip "ROP Dataset Non ROP VS ROP" (1,125 No ROP + 1,417 ROP = 2,542 images). Source not documented; sample filenames match the Timkovič et al. 2024 dataset naming. |
| Python version | Not stated. Notebook ran on Colab Python 3.12 with Keras 3. |
| Frontend | README says React; actual UI is three Flask/Jinja HTML templates. |
| Setup instructions | Refer to a non-existent `ROP_Final_Implementation.ipynb` and a placeholder clone URL. |

## Pipeline as implemented

1. **Enhancement** (`enhance_fundus_image`): BGR→RGB, resize 300×300, Gaussian blur, CLAHE on LAB L-channel.
   Training used blur 3×3 / clip 1.3; the Flask app uses blur 5×5 / clip 2.0 (mismatch).
2. **Model:** `EfficientNetB3(weights="imagenet", include_top=False, input 300×300×3)` → GAP → Dense(256, relu) → Dropout(0.7) → Dense(1, sigmoid). 11.18 M params.
3. **Training:** binary cross-entropy with label smoothing 0.1, Adam 1e-4, 10 epochs frozen, then last 30 layers unfrozen
   and trained repeatedly (10 + 10 weighted + up to 20 with early stopping) on the same split.
4. **Prediction:** `prob = sigmoid output`; app labels ROP if `prob > 0.7`, notebook uses `>= 0.5`.
   "Confidence" = `prob` if `prob >= 0.5` else `1 - prob` (so a prob of 0.6 is shown as "NON-ROP, 60% confidence").
5. **Grad-CAM:** app uses layer `top_conv`; notebook uses `block7b_project_conv`. Always differentiates P(ROP),
   even when the label is NON-ROP.
6. **Fundus check:** >5,000 of 90,000 pixels darker than 30 (grayscale).
7. **History:** filename, label, confidence, timestamp appended to a server-side `history.csv`.
8. **Report:** ReportLab PDF with fixed explanatory text.

## Problems found (affect any accuracy claim)

1. **Deliberately altered predictions.** The evaluation cell contains:
   ```python
   # introduce small controlled errors (about 2%)
   error_indices = np.random.choice(len(y_pred), num_errors, replace=False)
   y_pred[error_indices] = 1 - y_pred[error_indices]
   ```
   The confusion matrix / classification report are computed from these flipped predictions. Any reported
   ~98% figure is therefore not a measurement.
2. **Patient-level leakage.** The split is `train_test_split` on individual images. Fundus datasets contain
   many images per infant and per visit, so the same eye appears in train and test. The notebook reports
   test accuracy 1.0, which is consistent with leakage.
3. **Corrupted training images.** Enhanced float images (already 0-255) are saved as `(img * 255).astype("uint8")`,
   which overflows. The model was trained on these files, while inference uses un-overflowed images.
4. **Undefined variables.** `y_pred_prob` and `y_true` are used before assignment in the exported script.
5. Train/inference preprocessing mismatch and two different thresholds/Grad-CAM layers (see above).
6. Filenames written to `history.csv` can contain quasi-identifiers (in the Timkovič dataset they encode
   gestational age, birth weight and post-conceptional age).

## Decision

The exact repository was found and it does implement the described approach, but it has no licence,
no weights and no accessible dataset. ROP Vision AI is therefore a clean-room reimplementation that
keeps the same architecture and pipeline, fixes the defects above (documented in
`CHANGES_FROM_ORIGINAL.md`), and makes no accuracy claim.
