"""Dataset indexing and patient-level splitting for the Timkovič et al. (2024) infant retinal dataset.

Filenames follow:  ID_SEX_GA##_BW####_PA##_DG##_PF#_D#_S##_N.jpg
(see https://doi.org/10.1038/s41597-024-03409-7). DG codes:
 0 physiological | 1 ROP stage 0 | 2 ROP 1 | 3 ROP 2 | 4 ROP 3 | 5 ROP 4A | 6 ROP 4B | 7 ROP 5
 8 AP-ROP | 9 status post ROP | 10 hamartoma | 11 hemorrhage | 12 optic-nerve hypoplasia | 13 toxoplasma

Default binary task (documented choice, change with CLI flags):
  negative (No ROP) = {0}
  positive (ROP)    = {2, 3, 4, 5, 6, 7, 8}  (stages 1-5 and AP-ROP)
  excluded          = everything else (stage "0", treated ROP, non-ROP pathologies)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import pandas as pd

PATTERN = re.compile(
    r"^(?P<patient>\d+)_(?P<sex>[FM])_GA(?P<ga>\d+)_BW(?P<bw>\d+)_PA(?P<pa>\d+)_DG(?P<dg>\d+)_PF(?P<pf>\d+)"
    r"_(?:D|RC)(?P<device>\d+)_S(?P<series>\d+)_(?P<n>\d+)\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)
DEFAULT_POSITIVE = (2, 3, 4, 5, 6, 7, 8)
DEFAULT_NEGATIVE = (0,)


@dataclass
class SplitSummary:
    counts: dict
    patients: dict


def index_images(images_dir: str, positive=DEFAULT_POSITIVE, negative=DEFAULT_NEGATIVE) -> pd.DataFrame:
    rows, skipped = [], 0
    for root, _dirs, files in os.walk(images_dir):
        for name in files:
            m = PATTERN.match(name)
            if not m:
                skipped += 1
                continue
            dg = int(m["dg"])
            if dg in positive:
                label = 1
            elif dg in negative:
                label = 0
            else:
                continue
            rows.append({"path": os.path.join(root, name), "patient": int(m["patient"]), "dg": dg,
                         "series": int(m["series"]), "device": int(m["device"]), "label": label})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No usable images found in {images_dir} (skipped {skipped} unparsable files).")
    # Same image can appear in several root folders of the dataset; keep one copy per filename.
    df["basename"] = df["path"].map(os.path.basename)
    return df.drop_duplicates("basename").drop(columns="basename").reset_index(drop=True)


def patient_split(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int) -> pd.DataFrame:
    """Assign train/val/test by PATIENT so no infant appears in more than one split.

    A patient is 'positive' if any of their kept images is positive; patients are stratified on that.
    """
    from sklearn.model_selection import train_test_split

    per_patient = df.groupby("patient")["label"].max()
    pats, strat = per_patient.index.values, per_patient.values
    trainval, test = train_test_split(pats, test_size=test_frac, stratify=strat, random_state=seed)
    tv_strat = per_patient.loc[trainval].values
    train, val = train_test_split(trainval, test_size=val_frac / (1 - test_frac), stratify=tv_strat, random_state=seed)
    split = {**{p: "train" for p in train}, **{p: "val" for p in val}, **{p: "test" for p in test}}
    out = df.copy()
    out["split"] = out["patient"].map(split)
    assert_no_leakage(out)
    return out


def assert_no_leakage(df: pd.DataFrame) -> None:
    sets = {s: set(df.loc[df.split == s, "patient"]) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            raise AssertionError(f"Patient leakage between {a} and {b}: {sorted(overlap)[:10]}")


def summarise(df: pd.DataFrame) -> SplitSummary:
    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0).rename(columns={0: "no_rop", 1: "rop"})
    patients = df.groupby("split")["patient"].nunique()
    return SplitSummary(counts.to_dict(orient="index"), patients.to_dict())
