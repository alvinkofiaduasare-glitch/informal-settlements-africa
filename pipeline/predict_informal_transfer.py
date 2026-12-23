# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Zero-shot map of informal settlements for another city:
mean of the Accra XGBoost and Accra GPU U-Net class probabilities, class = most probable class.

Stage: 15 (transfer test, zero-shot informal settlement maps of another city).
Inputs:  {WORK}/pred_xgb_<year>.tif (predict_transfer.py), {WORK}/pred_unetgpu_<tag>.npy (predict_unetgpu.py).
Outputs: {WORK}/informal_<year>.tif (bands: P non-built, P formal/other built, P informal settlements, class).
Run:     CITY=kumasi python pipeline/predict_informal_transfer.py
Note:    this is the informal settlement part of the former predict_core_transfer.py (now in archive/core_informal/),
         which wrote the same ensemble maps under the name deprived_fabric_<year>.tif.
"""

import numpy as np, rasterio
from dataset import *

UT = {2017: "2017", 2020: "2020", 2023: "2023", 2026: "2026h"}  # U-Net stack used per epoch (2026 = harmonised)
prof = dict(
    driver="GTiff",
    width=W100,
    height=H100,
    dtype="float32",
    crs=CRS,
    transform=TRANSFORM100,
    compress="deflate",
    nodata=np.nan,
)
for e in [2017, 2020, 2023, 2026]:
    with rasterio.open(f"{WORK}/pred_xgb_{e}.tif") as r:
        X = r.read([1, 2, 3])
        valid = np.isfinite(r.read(3))
    U = np.load(f"{WORK}/pred_unetgpu_{UT[e]}.npy")
    U = np.where(U.sum(0) > 0, U, np.nan)  # cells the U-Net did not cover are all zero: mark them missing
    P = (X + U) / 2  # Informal settlement map = mean of the XGBoost and U-Net probabilities
    ok = valid & np.isfinite(P).all(0)
    cb = np.where(ok, P.argmax(0), 255).astype("float32")  # class = most probable class
    Pm = np.where(ok, P, np.nan)
    with rasterio.open(f"{WORK}/informal_{e}.tif", "w", count=4, **prof) as d:
        d.write(np.concatenate([Pm, cb[None]]))
        for i, n in enumerate(["p_non_built", "p_formal_other_built", "p_informal", "class"]):
            d.set_band_description(i + 1, n)
    print(
        e,
        "Informal settlement km2 %.1f built km2 %.1f xgb informal settlements %.1f unet informal settlements %.1f"
        % (
            (cb == 2).sum() / 100,
            ((cb == 1) | (cb == 2)).sum() / 100,
            (X.argmax(0) == 2).sum() / 100,
            ((U.argmax(0) == 2) & ok).sum() / 100,
        ),
        flush=True,
    )
