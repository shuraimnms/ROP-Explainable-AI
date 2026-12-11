"""Generate SYNTHETIC fundus-like test images (no patient data).

These are drawn procedurally (orange disc on black, optic disc, branching vessels) so tests and
screenshots never depend on restricted clinical images. They are NOT real retinal photographs and
must never be used to judge model accuracy.

usage: python scripts/make_synthetic_fundus.py OUT_DIR [--n 3] [--seed 0]
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np


def synth_fundus(size: int = 640, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    c, r = size // 2, int(size * 0.44)
    yy, xx = np.mgrid[:size, :size]
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / r
    mask = d <= 1
    base = np.array([200, 90, 40], np.float32)  # RGB orange-red
    shade = np.clip(1.0 - 0.45 * d**2, 0, 1)[..., None]
    noise = rng.normal(0, 6, (size, size, 1))
    img[mask] = np.clip(base * shade + noise, 0, 255)[mask].astype(np.uint8)
    od = (int(c + r * rng.uniform(0.25, 0.45)), int(c + r * rng.uniform(-0.1, 0.1)))
    cv2.circle(img, od, int(r * 0.13), (250, 210, 150), -1)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    for _ in range(8):
        pt = np.array(od, np.float32)
        ang = rng.uniform(0, 2 * np.pi)
        width = int(rng.integers(3, 7))
        for _step in range(40):
            ang += rng.normal(0, 0.18)
            nxt = pt + 9 * np.array([np.cos(ang), np.sin(ang)], np.float32)
            if np.hypot(*(nxt - c)) > r * 0.97:
                break
            cv2.line(img, tuple(int(v) for v in pt), tuple(int(v) for v in nxt), (120, 25, 20), width, cv2.LINE_AA)
            pt = nxt
            if rng.random() < 0.06 and width > 2:
                width -= 1
    img[~mask] = 0
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for i in range(a.n):
        path = os.path.join(a.out_dir, f"synthetic_fundus_{i + 1}.jpg")
        cv2.imwrite(path, cv2.cvtColor(synth_fundus(seed=a.seed + i), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(path)


if __name__ == "__main__":
    main()
