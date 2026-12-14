# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Back-propagate 2023 reference labels to 2017 and 2020 through cells that were stable in the
Google temporal building layer (|delta built fraction| <= 0.05); newly built/changed cells -> ignore (255),
cells with no buildings in year t -> non-built (0).

Stage: 4 (morphological reference for earlier years). Accra.
Inputs:  {WORK_ROOT}/ref_2023.tif, {ROOT}/obt/obt100_2017.tif, obt100_2020.tif, obt100_2023.tif.
Outputs: {WORK_ROOT}/ref_2017.tif and ref_2020.tif (0 non-built, 1 formal, 2 informal, 255 ignore).
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, numpy as np, rasterio
from common import *

with rasterio.open(f"{WORK_ROOT}/ref_2023.tif") as r:
    lab23 = r.read(1).astype("uint8")  # 2023 reference classes
with rasterio.open(f"{ROOT}/obt/obt100_2023.tif") as r:
    o23 = r.read()  # 2023 building layers
for y in [2017, 2020]:
    with rasterio.open(f"{ROOT}/obt/obt100_{y}.tif") as r:
        o = r.read()  # building layers of the earlier year
    stable = np.abs(o23[1] - o[1]) <= 0.05  # built fraction changed by 5 points or less
    lab = np.full_like(lab23, 255)  # start with everything ignored
    lab[(lab23 != 255) & stable] = lab23[(lab23 != 255) & stable]  # copy the 2023 class where nothing changed
    lab[(lab23 == 0)] = 0  # non-built in 2023 was also non-built earlier
    lab[(o[0] < 1) & (o[1] < 0.01)] = 0  # no buildings in the earlier year: non-built
    lab[o[4] < 0.9] = 255  # too little building data: ignore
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
