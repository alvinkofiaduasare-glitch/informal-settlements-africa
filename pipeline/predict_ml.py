# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Apply the 5 spatial-fold models (ensemble) of a tree model to every epoch; prior-shift corrected.
Outputs per epoch: mean probabilities (3), class map, ensemble SD of P(informal), entropy.
usage: predict_ml.py GROUPS MODEL

Stage: 7 (mapping with the tabular model). Accra.
Inputs:  fold models from ml_cv.py, or from ml_pooled.py when the third argument is "pooled".
Outputs: {WORK_ROOT}/pred_<tag>_<MODEL>_<epoch>.tif, 6 bands: p_nonbuilt, p_formal, p_informal,
         sd_p_informal (spread across the 5 fold models), entropy (0 sure .. 1 unsure), class;
         {WORK_ROOT}/oofall_<tag>_<MODEL>.npy (2023 out-of-fold class and probability for every cell).
Run:     CITY=accra python pipeline/predict_ml.py s2,s1 XGB pooled
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, joblib, rasterio
from dataset import *

groups = tuple(sys.argv[1].split(","))  # feature sets, e.g. s2,s1
M = sys.argv[2]  # XGB or RF
POOL = len(sys.argv) > 3 and sys.argv[3] == "pooled"  # use the multi-year models
tag = "-".join(groups) + ("_pooled" if POOL else "")
models = [joblib.load(f"{WORK_ROOT}/models/{tag}_{M}_fold{k}.joblib") for k in range(5)]
# Prior-shift ratio = true class share / training class share.
ref = load(2023, groups)
pri = np.bincount(ref.y[ref.y != 255], minlength=3) / (ref.y != 255).sum()
ratio = pri / (1 / 3)  # single-year models were trained on equal class shares
if POOL:
    # Pooled models: same ratio as computed in accra_priors.py.
    ys = []
    for e in [2017, 2020, 2023]:
        d = load(e, groups)
        ys.append(d.y[d.y != 255].values)
    yy = np.concatenate(ys)
    pri = np.bincount(yy, minlength=3) / len(yy)
    cnt = np.zeros(3)
    for y_ in ys:
        for c in range(3):
            cnt[c] += min((y_ == c).sum() * 0.8, 8000)
    ratio = pri / (cnt / cnt.sum())
feats = [c for c in ref.columns if c[:3] in ("S2_", "S1_", "CTX")]
# Map every epoch; 2025 and the q-versions are checks of the 2026 harmonisation.
for ep in [2017, 2020, 2023, 2025, "2025q", 2026, "2026q"]:
    s1e = {2025: 2026, "2025q": 2026, "2026q": 2026}.get(ep, ep)  # radar year used with each epoch
    df = load(ep, groups, s1_epoch=s1e)
    ok = df[feats].notna().all(axis=1).values  # cells with complete features
    Ps = []
    for m in models:  # each of the 5 fold models predicts every cell
        p = np.full((len(df), 3), np.nan, "float32")
        p[ok] = m.predict_proba(df.loc[ok, feats])
        p = p * ratio  # prior-shift correction
        p /= p.sum(1, keepdims=True)
        Ps.append(p)
    Ps = np.stack(Ps)  # (5 models, cells, 3 classes)
    P = Ps.mean(0)  # ensemble probability = mean of the 5 fold models
    sd = Ps[:, :, 2].std(0)  # disagreement between fold models on P(informal)
    ent = -(P * np.log(np.clip(P, 1e-9, 1))).sum(1) / np.log(3)  # normalised entropy
    cls = np.where(ok, P.argmax(1), 255)  # most probable class; 255 = no data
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
    with rasterio.open(f"{WORK_ROOT}/pred_{tag}_{M}_{ep}.tif", "w", **prof) as d:
        d.write(st)
        [
            d.set_band_description(i + 1, n)
            for i, n in enumerate(
                [
                    "p_nonbuilt",
                    "p_formal",
                    "p_informal",
                    "sd_p_informal",
                    "entropy",
                    "class",
                ]
            )
        ]
    if (
        ep == 2023
    ):  # out-of-fold map over ALL cells (each fold model predicts only its held-out blocks)
        fold = fold_of(df.block.values)
        oo = np.full(len(df), 255.0, "float32")
        for k in range(5):
            s = (fold == k) & ok
            oo[s] = Ps[k][s].argmax(1)  # class from the model that did not see this block
        pp = np.full(len(df), np.nan, "float32")
        for k in range(5):
            s = (fold == k) & ok
            pp[s] = Ps[k][s, 2]  # P(informal) from that model
        np.save(f"{WORK_ROOT}/oofall_{tag}_{M}.npy", np.stack([oo, pp]))
    print(ep, "informal km2", float((cls == 2).sum() / 100), flush=True)  # 100 cells of 1 ha = 1 km2
