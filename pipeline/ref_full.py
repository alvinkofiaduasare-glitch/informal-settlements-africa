# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Full-coverage reference for 2023 (no ambiguous class): non-built / formal (MIP<0.5) / informal (MIP>=0.5).
Used for honest evaluation on ALL cells and for the stratified (Olofsson) area estimate."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, numpy as np, rasterio
from common import *

with rasterio.open(f"{WORK_ROOT}/ref_2023.tif") as r:
    lab = r.read(1)
    mip = r.read(2)
with rasterio.open(f"{ROOT}/obt/obt100_2023.tif") as r:
    valid = r.read(5)
full = np.where(np.isfinite(mip), np.where(mip >= 0.5, 2, 1), 0).astype("uint8")
full[valid < 0.9] = 255
np.save(f"{WORK_ROOT}/ref_full_2023.npy", full)
print({int(k): int(v) for k, v in zip(*np.unique(full, return_counts=True))})
