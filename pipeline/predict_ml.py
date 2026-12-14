# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Apply the 5 spatial-fold models (ensemble) of a tree model to every epoch; prior-shift corrected.
Outputs per epoch: mean probabilities (3), class map, ensemble SD of P(informal), entropy.
usage: predict_ml.py GROUPS MODEL"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, joblib, rasterio
from dataset import *

groups = tuple(sys.argv[1].split(","))
M = sys.argv[2]
POOL = len(sys.argv) > 3 and sys.argv[3] == "pooled"
tag = "-".join(groups) + ("_pooled" if POOL else "")
models = [joblib.load(f"{WORK_ROOT}/models/{tag}_{M}_fold{k}.joblib") for k in range(5)]
ref = load(2023, groups)
pri = np.bincount(ref.y[ref.y != 255], minlength=3) / (ref.y != 255).sum()
ratio = pri / (1 / 3)
if POOL:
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
for ep in [2017, 2020, 2023, 2025, "2025q", 2026, "2026q"]:
    s1e = {2025: 2026, "2025q": 2026, "2026q": 2026}.get(ep, ep)
    df = load(ep, groups, s1_epoch=s1e)
    ok = df[feats].notna().all(axis=1).values
    Ps = []
    for m in models:
        p = np.full((len(df), 3), np.nan, "float32")
        p[ok] = m.predict_proba(df.loc[ok, feats])
        p = p * ratio
        p /= p.sum(1, keepdims=True)
        Ps.append(p)
    Ps = np.stack(Ps)
    P = Ps.mean(0)
    sd = Ps[:, :, 2].std(0)
    ent = -(P * np.log(np.clip(P, 1e-9, 1))).sum(1) / np.log(3)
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
            oo[s] = Ps[k][s].argmax(1)
        pp = np.full(len(df), np.nan, "float32")
        for k in range(5):
            s = (fold == k) & ok
            pp[s] = Ps[k][s, 2]
        np.save(f"{WORK_ROOT}/oofall_{tag}_{M}.npy", np.stack([oo, pp]))
    print(ep, "informal km2", float((cls == 2).sum() / 100), flush=True)
