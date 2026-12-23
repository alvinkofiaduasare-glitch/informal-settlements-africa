# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Pooled multi-city informal settlement model: stacking XGBoost (S2 + S1 features + Accra zero-shot XGB/U-Net probabilities) trained
on the consensus interpreter labels of the nine labelled transfer cities (4 epochs each). Threshold from 5-fold
spatial-block OOF predictions (design-weighted F1, cities weighted equally). Saves the model and, with `map`,
writes informal settlement maps for every city (informal_pooled_{e}.tif: p_informal, class 0 non-built / 1 built not informal settlements / 2 informal settlements).

Stage: 17 (the pooled 9-city informal settlements model, the recommended transfer model).
Usage:   python pipeline/pooled_informal.py train          (once, from all labelled cities)
         CITY=<city> python pipeline/pooled_informal.py map   (for each city to map)
Inputs:  train: transfer_adapt_lib.D (labelled cells of the nine cities); map: the city's features,
         zero-shot XGBoost and U-Net probabilities and informal_<year>.tif (for the built-up mask).
Outputs: {WORK_ROOT}/models/informal_pooled_9city.joblib, {MULTI_DIR}/informal_pooled_9city_info.json,
         and per city {WORK}/informal_pooled_<year>.tif (band 1 p_informal_pooled, band 2 class).
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, os, subprocess, json, numpy as np, pandas as pd, joblib

MP = f"{WORK_ROOT}/models/informal_pooled_9city.joblib"  # saved model file
if sys.argv[1:] == ["train"]:
    import transfer_adapt_lib as T

    D = T.D
    FE = T.FE
    d = D[D.y_informal.notna()].copy()  # cells where both interpreters agree on informal settlements
    # 5 spatial-block folds for out-of-fold predictions (used only to choose the threshold).
    ub = d.block.unique()
    rng = np.random.default_rng(7)
    fb = dict(zip(ub, rng.permutation(len(ub)) % 5))
    fo = d.block.map(fb).values
    oof = np.zeros(len(d))
    for k in range(5):
        m = T.fit(d[fo != k], "y_informal")
        oof[fo == k] = m.predict_proba(d.loc[fo == k, FE])[:, 1]
    y = d.y_informal.values.astype(bool)
    w = T.wts(d).values
    ts = np.linspace(0.05, 0.9, 35)
    f = [T.wf1(y, oof >= t, w)[0] for t in ts]
    t = float(ts[int(np.argmax(f))])  # threshold with the best design-weighted F1 (0.35 in the final run)
    m = T.fit(d, "y_informal")  # final model on all labelled cells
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
        open(f"{MULTI_DIR}/informal_pooled_9city_info.json", "w"),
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
        U = np.where(U.sum(0) > 0, U, np.nan)  # cells the U-Net did not cover -> missing
        for i, n in enumerate(["nonbuilt", "formal", "informal"]):
            df[f"P_xgb_{n}"] = X[i].ravel()
            df[f"P_unet_{n}"] = U[i].ravel()
        with rasterio.open(f"{WORK}/informal_{e}.tif") as r:
            cb = r.read(4)  # zero-shot informal settlement class, used for the built-up mask and the valid area
        ok = df[FE].notna().all(axis=1).values & (cb.ravel() != 255)
        p = np.full(len(df), np.nan, "float32")
        p[ok] = m.predict_proba(df.loc[ok, FE])[:, 1]  # p_informal = probability of informal settlements
        p = p.reshape(H100, W100)
        built = (cb == 1) | (cb == 2)
        cls = np.where(  # 2 informal settlements if p >= t; else 1 if built, 0 if not built; 255 no data
            np.isfinite(p), np.where(p >= t, 2, np.where(built, 1, 0)), 255
        ).astype("float32")
        with rasterio.open(f"{WORK}/informal_pooled_{e}.tif", "w", **prof) as d:
            d.write(np.stack([p, cls]))
            d.set_band_description(1, "p_informal_pooled")
            d.set_band_description(2, "class")
        print(
            os.environ["CITY"],
            e,
            "pooled informal settlement km2 %.1f" % ((cls == 2).sum() / 100),
            flush=True,
        )
