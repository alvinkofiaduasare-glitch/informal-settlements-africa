# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Pooled multi-city DUF model: stacking XGBoost (S2 + S1 features + Accra zero-shot XGB/U-Net probabilities) trained
on the consensus interpreter labels of the six labelled transfer cities (4 epochs each). Threshold from 5-fold
spatial-block OOF predictions (design-weighted F1, cities weighted equally). Saves the model and, with `map`,
writes DUF maps for every city (duf_pooled_{e}.tif: p_duf, class 0 non-built / 1 built not DUF / 2 DUF)."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, os, subprocess, json, numpy as np, pandas as pd, joblib

MP = f"{WORK_ROOT}/models/duf_pooled_6city.joblib"
if sys.argv[1:] == ["train"]:
    import transfer_adapt_lib as T

    D = T.D
    FE = T.FE
    d = D[D.y_duf.notna()].copy()
    ub = d.block.unique()
    rng = np.random.default_rng(7)
    fb = dict(zip(ub, rng.permutation(len(ub)) % 5))
    fo = d.block.map(fb).values
    oof = np.zeros(len(d))
    for k in range(5):
        m = T.fit(d[fo != k], "y_duf")
        oof[fo == k] = m.predict_proba(d.loc[fo == k, FE])[:, 1]
    y = d.y_duf.values.astype(bool)
    w = T.wts(d).values
    ts = np.linspace(0.05, 0.9, 35)
    f = [T.wf1(y, oof >= t, w)[0] for t in ts]
    t = float(ts[int(np.argmax(f))])
    m = T.fit(d, "y_duf")
    imp = pd.Series(m.feature_importances_, FE).sort_values(ascending=False)
    joblib.dump(
        dict(model=m, feats=FE, threshold=t, cities=sorted(d.city.unique()), n=len(d)),
        MP,
    )
    json.dump(
        dict(
            threshold=t,
            oof_weighted_F1=float(max(f)),
            n_rows=len(d),
            top_features=imp.head(12).round(4).to_dict(),
        ),
        open(f"{MULTI_DIR}/duf_pooled_6city_info.json", "w"),
        indent=1,
    )
    print("threshold", t, "OOF F1", max(f))
    print(imp.head(12))
elif sys.argv[1:] == ["map"]:
    import rasterio
    from dataset import load, WORK, H100, W100, CRS, TRANSFORM100

    M = joblib.load(MP)
    m, FE, t = M["model"], M["feats"], M["threshold"]
    UT = {2017: "2017", 2020: "2020", 2023: "2023", 2026: "2026h"}
    prof = dict(
        driver="GTiff",
        width=W100,
        height=H100,
        count=2,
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
        U = np.load(f"{WORK}/pred_unetgpu_{UT[e]}.npy")
        U = np.where(U.sum(0) > 0, U, np.nan)
        for i, n in enumerate(["nonbuilt", "formal", "informal"]):
            df[f"P_xgb_{n}"] = X[i].ravel()
            df[f"P_unet_{n}"] = U[i].ravel()
        with rasterio.open(f"{WORK}/deprived_fabric_{e}.tif") as r:
            cb = r.read(4)
        ok = df[FE].notna().all(axis=1).values & (cb.ravel() != 255)
        p = np.full(len(df), np.nan, "float32")
        p[ok] = m.predict_proba(df.loc[ok, FE])[:, 1]
        p = p.reshape(H100, W100)
        built = (cb == 1) | (cb == 2)
        cls = np.where(
            np.isfinite(p), np.where(p >= t, 2, np.where(built, 1, 0)), 255
        ).astype("float32")
        with rasterio.open(f"{WORK}/duf_pooled_{e}.tif", "w", **prof) as d:
            d.write(np.stack([p, cls]))
            d.set_band_description(1, "p_duf_pooled")
            d.set_band_description(2, "class")
        print(
            os.environ["CITY"],
            e,
            "pooled DUF km2 %.1f" % ((cls == 2).sum() / 100),
            flush=True,
        )
