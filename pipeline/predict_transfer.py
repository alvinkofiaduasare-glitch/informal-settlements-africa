# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Zero-shot transfer: apply the Accra pooled XGBoost (5 fold models, Accra prior-shift ratio) to another city's
features for every epoch. Output pred_xgb_{ep}.tif in the city's WORK folder (same bands as Accra).

Stage: 15 (transfer test, zero-shot XGBoost maps of another city).
Inputs:  Accra models {ACCRA_WORK}/models/s2-s1_pooled_XGB_fold<k>.joblib and xgb_pooled_prior_ratio.json
         (accra_priors.py); the city's features through dataset.load().
Outputs: {WORK}/pred_xgb_<year>.tif (6 bands as in Accra; class 2 here is informal and deprived settlements (IDS)).
Run:     CITY=kumasi python pipeline/predict_transfer.py
"""

import sys, json, numpy as np, joblib, rasterio
from dataset import *

models = [
    joblib.load(f"{ACCRA_WORK}/models/s2-s1_pooled_XGB_fold{k}.joblib")
    for k in range(5)
]
# Accra prior-shift ratio, applied unchanged (no local information is used)
ratio = np.array(
    json.load(open(f"{ACCRA_WORK}/models/xgb_pooled_prior_ratio.json"))["ratio"]
)
# Use exactly the features, in the same order, that the models were trained with.
feats = (
    list(models[0].feature_names_in_)
    if hasattr(models[0], "feature_names_in_")
    else None
)
for ep in [2017, 2020, 2023, 2025, 2026]:
    s1e = {2025: 2026}.get(ep, ep)  # 2025 is paired with the Dec 2025 - Nov 2026 radar composite
    df = load(ep, ("s2", "s1"), s1_epoch=s1e)
    fs = feats or [c for c in df.columns if c[:3] in ("S2_", "S1_")]
    ok = df[fs].notna().all(axis=1).values
    Ps = []
    for m in models:
        p = np.full((len(df), 3), np.nan, "float32")
        p[ok] = m.predict_proba(df.loc[ok, fs])
        p = p * ratio  # prior-shift correction, then renormalise
        p /= p.sum(1, keepdims=True)
        Ps.append(p)
    Ps = np.stack(Ps)
    P = Ps.mean(0)  # mean of the 5 fold models
    sd = Ps[:, :, 2].std(0)  # spread of P(deprived) across fold models
    ent = -(P * np.log(np.clip(P, 1e-9, 1))).sum(1) / np.log(3)  # normalised entropy (0 sure .. 1 unsure)
    cls = np.where(ok, P.argmax(1), 255)
    st = (
        np.concatenate([P.T, sd[None], ent[None], cls[None].astype("float32")])
        .reshape(6, H100, W100)
        .astype("float32")
    )
    prof = dict(
        driver="GTiff",
        width=W100,
        height=H100,
        count=6,
        dtype="float32",
        crs=CRS,
        transform=TRANSFORM100,
        compress="deflate",
        nodata=np.nan,
    )
    with rasterio.open(f"{WORK}/pred_xgb_{ep}.tif", "w", **prof) as d:
        d.write(st)
        [
            d.set_band_description(i + 1, n)
            for i, n in enumerate(
                [
                    "p_nonbuilt",
                    "p_formal",
                    "p_deprived",
                    "sd_p_deprived",
                    "entropy",
                    "class",
                ]
            )
        ]
    print(
        ep,
        "deprived km2",
        float((cls == 2).sum() / 100),
        "built km2",
        float(((cls == 1) | (cls == 2)).sum() / 100),
        flush=True,
    )
