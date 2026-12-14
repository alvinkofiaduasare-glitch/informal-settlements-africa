# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Back-propagate 2023 reference labels to 2017 and 2020 through cells that were stable in the
Google temporal building layer (|delta built fraction| <= 0.05); newly built/changed cells -> ignore (255),
cells with no buildings in year t -> non-built (0)."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, numpy as np, rasterio
from common import *

with rasterio.open(f"{WORK_ROOT}/ref_2023.tif") as r:
    lab23 = r.read(1).astype("uint8")
with rasterio.open(f"{ROOT}/obt/obt100_2023.tif") as r:
    o23 = r.read()
for y in [2017, 2020]:
    with rasterio.open(f"{ROOT}/obt/obt100_{y}.tif") as r:
        o = r.read()
    stable = np.abs(o23[1] - o[1]) <= 0.05
    lab = np.full_like(lab23, 255)
    lab[(lab23 != 255) & stable] = lab23[(lab23 != 255) & stable]
    lab[(lab23 == 0)] = 0
    lab[(o[0] < 1) & (o[1] < 0.01)] = 0
    lab[o[4] < 0.9] = 255
    prof = dict(
        driver="GTiff",
        width=W100,
        height=H100,
        count=1,
        dtype="uint8",
        crs=CRS,
        transform=TRANSFORM100,
        compress="deflate",
    )
    with rasterio.open(f"{WORK_ROOT}/ref_{y}.tif", "w", **prof) as d:
        d.write(lab, 1)
    u, c = np.unique(lab, return_counts=True)
    print(y, dict(zip(u.tolist(), c.tolist())))
