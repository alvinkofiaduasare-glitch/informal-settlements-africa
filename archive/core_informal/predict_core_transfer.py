# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Zero-shot transfer of the two-layer product to another city:
deprived fabric (DUF) = mean of Accra XGBoost and Accra GPU U-Net probabilities;
core informal = Accra second-stage model without city-specific context (core_informal_noctx.joblib).

Stage: 15 (transfer test, zero-shot two-layer maps of another city).
Inputs:  {WORK}/pred_xgb_<year>.tif (predict_transfer.py), {WORK}/pred_unetgpu_<tag>.npy (predict_unetgpu.py),
         Accra core model {ACCRA_WORK}/models/core_informal_noctx.joblib, the city's features.
Outputs: {WORK}/deprived_fabric_<year>.tif (bands: P non-built, P formal, P deprived/unplanned fabric, class)
         and {WORK}/core_informal_<year>.tif (bands: P core informal, class).
Run:     CITY=kumasi python pipeline/predict_core_transfer.py
"""

import sys, numpy as np, joblib, rasterio
from dataset import *

M = joblib.load(f"{ACCRA_WORK}/models/core_informal_noctx.joblib")
m, feats, t = M["model"], M["feats"], M["threshold"]  # model, its feature list and its threshold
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
    df = load(e, ("s2", "s1"), s1_epoch=e)
    with rasterio.open(f"{WORK}/pred_xgb_{e}.tif") as r:
        X = r.read([1, 2, 3])
        valid = np.isfinite(r.read(3))
    U = np.load(f"{WORK}/pred_unetgpu_{UT[e]}.npy")
    U = np.where(U.sum(0) > 0, U, np.nan)  # cells the U-Net did not cover are all zero: mark them missing
    # The core model uses both models' probabilities as extra features.
    for i, n in enumerate(["nonbuilt", "formal", "informal"]):
        df[f"P_xgb_{n}"] = X[i].ravel()
        df[f"P_unet_{n}"] = U[i].ravel()
    P = (X + U) / 2  # DUF layer = mean of the XGBoost and U-Net probabilities
    ok = valid & np.isfinite(P).all(0)
    cb = np.where(ok, P.argmax(0), 255).astype("float32")  # DUF class = most probable class
    Pm = np.where(ok, P, np.nan)
    with rasterio.open(f"{WORK}/deprived_fabric_{e}.tif", "w", count=4, **prof) as d:
        d.write(np.concatenate([Pm, cb[None]]))
        [
            d.set_band_description(i + 1, n)
            for i, n in enumerate(
                [
                    "p_non_built",
                    "p_formal_other_built",
                    "p_deprived_unplanned_fabric",
                    "class",
                ]
            )
        ]
    okr = ok.ravel() & df[feats].notna().all(axis=1).values
    p = np.full(len(df), np.nan, "float32")
    p[okr] = m.predict_proba(df.loc[okr, feats])[:, 1]
    p = p.reshape(H100, W100)
    cc = np.where(ok, np.where(p >= t, 2, np.where(P[0] >= P[1], 0, 1)), 255).astype(  # core informal if p >= t, else non-built/formal from the DUF layer
        "float32"
    )
    with rasterio.open(f"{WORK}/core_informal_{e}.tif", "w", count=2, **prof) as d:
        d.write(np.stack([p, cc]))
        d.set_band_description(1, "p_core_informal")
        d.set_band_description(2, "class")
    print(
        e,
        "DUF km2 %.1f core km2 %.1f built km2 %.1f xgb DUF %.1f unet DUF %.1f"
        % (
            (cb == 2).sum() / 100,
            (cc == 2).sum() / 100,
            ((cb == 1) | (cb == 2)).sum() / 100,
            (X.argmax(0) == 2).sum() / 100,
            ((U.argmax(0) == 2) & ok).sum() / 100,
        ),
        flush=True,
    )
