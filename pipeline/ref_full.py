# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Full-coverage reference for 2023 (no ambiguous class): non-built / formal (MIP<0.5) / informal (MIP>=0.5).
Used for honest evaluation on ALL cells and for the stratified (Olofsson) area estimate.

Stage: 4 (morphological reference, variant). Accra.
Inputs:  {WORK_ROOT}/ref_2023.tif (reference.py), {ROOT}/obt/obt100_2023.tif (data coverage).
Outputs: {WORK_ROOT}/ref_full_2023.npy (0 non-built, 1 formal, 2 informal, 255 no building data).
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, numpy as np, rasterio
from common import *

with rasterio.open(f"{WORK_ROOT}/ref_2023.tif") as r:
    lab = r.read(1)
    mip = r.read(2)  # morphological informality probability
with rasterio.open(f"{ROOT}/obt/obt100_2023.tif") as r:
    valid = r.read(5)  # share of the cell covered by building data
# Every cell with a probability gets a class (cut at 0.5); cells without one are non-built.
full = np.where(np.isfinite(mip), np.where(mip >= 0.5, 2, 1), 0).astype("uint8")
full[valid < 0.9] = 255  # too little building data: ignore
np.save(f"{WORK_ROOT}/ref_full_2023.npy", full)
print({int(k): int(v) for k, v in zip(*np.unique(full, return_counts=True))})
