# Dataset instructions (Phase 7)

## Original dataset

The original notebook loads `ROP Dataset Non ROP VS ROP(1).zip` from the author's Google Drive
(1,125 "No ROP" + 1,417 "ROP" = 2,542 images). It is not published and its source and licence are not stated.
It cannot be used here.

## Recommended public dataset

**Timkovič J., Nowaková J., Kubíček J. et al. Retinal Image Dataset of Infants and Retinopathy of Prematurity. Sci Data 11, 814 (2024).**
https://doi.org/10.1038/s41597-024-03409-7 · metadata: https://github.com/JanaNowakova/Retinal-Image-Dataset-of-Infants-and-ROP

- 6,004 images, 188 infants (University Hospital Ostrava), 3 cameras (RetCam 3 640×480, Phoenix ICON 1240×1240, RetCam Envision 1440×1080)
- **Licence: free for non-commercial use; cite the paper.** Download from Kaggle or Figshare (links in the metadata repo). You must accept the terms yourself.
- Filename: `ID_SEX_GA##_BW####_PA##_DG##_PF#_D#_S##_N.jpg`; diagnosis codes:

| DG | meaning | default binary label |
|---|---|---|
| 0 | physiological | **No ROP (0)** |
| 1 | ROP stage 0 | excluded |
| 2, 3, 4 | ROP stage 1, 2, 3 | **ROP (1)** |
| 5, 6, 7 | ROP 4A, 4B, 5 (no images) | ROP (1) |
| 8 | aggressive posterior ROP | **ROP (1)** |
| 9 | status post ROP (treated) | excluded |
| 10-13 | hamartoma, haemorrhage, optic-nerve hypoplasia, toxoplasmosis | excluded |

Change the mapping with `--positive-codes` / `--negative-codes`. Record whatever mapping you use.

Note: this sandbox could not reach Kaggle or Figshare, so the dataset was not downloaded and no
model was trained in this repository.

## Rules followed by `training/`

- **Patient-level split** (`training/dataset.py::patient_split`): train/val/test = 70/15/15 % of *infants*, stratified on
  whether the infant has any ROP image; `assert_no_leakage` fails the run if any infant appears in two splits.
- Reproducible: fixed seed (42); `splits.csv` and `train_config.json` are written next to the checkpoint.
- Class imbalance: printed per split; balanced class weights applied in training.
- Duplicates: the dataset ships the same images in three folders; indexing keeps one copy per filename.
  Point `--images-dir` at `images_stack_without_captions` to avoid burned-in captions.
- Preprocessing: identical function to inference (`app/preprocessing.enhance_fundus`).

## Train and evaluate

```bash
cd backend
python -m training.train --images-dir /path/to/images_stack_without_captions --out models/
python -m training.evaluate --model models/rop_efficientnetb3.keras --splits models/splits.csv
```

Report only the numbers in `models/metrics_test.json`, together with the split summary and DG mapping.
A GPU is strongly recommended (Colab/Kaggle T4 is enough). Do not commit the checkpoint or images.
