# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Strict-informal layer: a second-stage model trained on the two interpreters' visual labels (1,100 cells x 4 epochs).
Target: strict informal (visual code 3) vs anything else. Features: S2 + S1 + context features of the epoch, plus the
broad-layer probabilities of XGBoost and U-Net (and optionally Open Buildings 2.5D temporal morphology).
Rows = (cell, epoch, interpreter), weight = stratum expansion factor / 2, code 9 dropped.
Evaluation: 5-fold spatial-block CV (same 3.2 km blocks/folds as everything else), threshold chosen by inner CV,
scored with the Stehman stratified estimator per epoch against consensus and each interpreter.
Final maps: model refit on all rows, applied to every cell; class = informal if p>=t, else broad non-built/formal."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, pandas as pd, rasterio, xgboost as xgb
from common import *
from dataset import load, BLOCK
import validate_visual as V  # reuses population strata, sample, stehman(), refs()
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

EP = [2017, 2020, 2023, 2026]
UF = {
    2017: "unetgpu/pred_unetgpu_2017",
    2020: "unetgpu/pred_unetgpu_2020",
    2023: "unetgpu/pred_unetgpu_2023",
    2026: "unetgpu_cpu/pred_unetgpu_2026h",
}


def grid_features(e, morph):
    df = load(e, ("s2", "s1", "ctx"), s1_epoch=e)
    with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_{e}.tif") as r:
        X = r.read([1, 2, 3]).reshape(3, -1)
    Uu = np.load(f"{WORK_ROOT}/{UF[e]}.npy").reshape(3, -1)
    for i, n in enumerate(["nonbuilt", "formal", "informal"]):
        df[f"P_xgb_{n}"] = X[i]
        df[f"P_unet_{n}"] = Uu[i]
    if morph:
        if e <= 2023:
            with rasterio.open(f"{ROOT}/obt/obt100_{e}.tif") as r:
                O = r.read([1, 2, 3, 4]).reshape(4, -1)
        else:
            O = np.full((4, H100 * W100), np.nan)
        for i, n in enumerate(["count", "built_frac", "height", "mean_size"]):
            df[f"OBT_{n}"] = O[i]
    return df


cell = V.key.grid_row.values * W100 + V.key.grid_col.values
fold = V.fold
st = V.st
w_cell = np.array([V.Nh[h] / V.nh[h] for h in st])


def build(morph):
    G = {e: grid_features(e, morph) for e in EP}
    feats = [c for c in G[2023].columns if c not in ("row", "col", "block", "y")]
    rows = []
    for e in EP:
        F = G[e].iloc[cell][feats].values
        for i in ["KO", "YB"]:
            lab = V.lab(i, e)  # 0,1,2 / nan
            for j in range(len(cell)):
                if np.isfinite(lab[j]):
                    rows.append((j, e, i, int(lab[j] == 2), w_cell[j] / 2, *F[j]))
    D = pd.DataFrame(rows, columns=["j", "epoch", "interp", "y", "w"] + feats)
    return G, feats, D


def make(kind):
    if kind == "XGB":
        return xgb.XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.6,
            min_child_weight=5,
            reg_lambda=2,
            n_jobs=4,
        )
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=3000),
    )


def fit(kind, X, y, w):
    m = make(kind)
    if kind == "XGB":
        m.fit(X, y, sample_weight=w)
    else:
        m.fit(X, y, logisticregression__sample_weight=w)
    return m


def wf1(p, y, w, t):
    pr = p >= t
    tp = (w * (pr & (y == 1))).sum()
    fp = (w * (pr & (y == 0))).sum()
    fn = (w * (~pr & (y == 1))).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0


TS = np.round(np.arange(0.05, 0.95, 0.025), 3)


def cv(kind, D, feats):
    f = fold[D.j.values]
    X = D[feats].values
    y = D.y.values
    w = D.w.values
    p = np.full(len(D), np.nan)
    ts = []
    for k in range(5):
        tr = f != k
        # inner CV on the training folds to choose the threshold
        pin = np.full(tr.sum(), np.nan)
        fi = f[tr]
        for kk in np.unique(fi):
            m = fit(kind, X[tr][fi != kk], y[tr][fi != kk], w[tr][fi != kk])
            pin[fi == kk] = m.predict_proba(X[tr][fi == kk])[:, 1]
        t = max(TS, key=lambda t: wf1(pin, y[tr], w[tr], t))
        ts.append(float(t))
        m = fit(kind, X[tr], y[tr], w[tr])
        p[~tr] = m.predict_proba(X[~tr])[:, 1]
        D.loc[~tr, "t"] = t
    return p, ts


if __name__ == "__main__":
    out = {}
    allrows = []
    for morph in [False, True]:
        G, feats, D = build(morph)
        for kind in ["LR", "XGB"]:
            name = f"{kind}{'+OBT' if morph else ''}"
            p, ts = cv(kind, D.copy(), feats)
            D["p"] = p
            D["t"] = np.repeat(np.nan, len(D))
            f = fold[D.j.values]
            tt = np.array(ts)[f]
            # cell-level OOF prob per epoch = mean over the interpreter rows (identical features -> identical p)
            for e in EP:
                pe = np.full(len(cell), np.nan)
                te = np.full(len(cell), np.nan)
                s = D.epoch == e
                pe[D.j[s].values] = p[s.values]
                te[D.j[s].values] = tt[s.values]
                with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_{e}.tif") as r:
                    Xb = r.read([1, 2, 3])[:, V.r_, V.c_]
                Ub = np.load(f"{WORK_ROOT}/{UF[e]}.npy")[:, V.r_, V.c_]
                Pb = (Xb + Ub) / 2
                base = np.where(Pb[0] >= Pb[1], 0, 1)
                mp = np.where(
                    np.isfinite(pe),
                    np.where(pe >= te, 2, base),
                    np.where(Pb.argmax(0) == 2, 2, base),
                ).astype(float)
                for rv, rf in V.refs(e).items():
                    s_ = V.stehman(mp, rf)
                    allrows.append(
                        dict(
                            model=name,
                            epoch=e,
                            reference=rv,
                            OA=s_["OA"],
                            F1_inf=s_["informal"]["F1"],
                            UA_inf=s_["informal"]["UA"],
                            PA_inf=s_["informal"]["PA"],
                            F1_formal=s_["formal"]["F1"],
                            F1_nonbuilt=s_["non-built"]["F1"],
                            ref_inf_km2=s_["informal"]["ref_area_km2"],
                            map_inf_km2_frame=s_["informal"][
                                "map_area_in_sample_frame_km2"
                            ],
                        )
                    )
            out[name] = dict(
                thresholds=ts, n_rows=len(D), n_pos=int(D.y.sum()), feats=feats
            )
            print(name, "thresholds", ts, flush=True)
    T = pd.DataFrame(allrows)
    T.to_csv(f"{WORK_ROOT}/strict_cv.csv", index=False)
    pd.set_option("display.width", 250)
    print(
        T[T.reference == "consensus"]
        .pivot_table(
            index="model", columns="epoch", values=["F1_inf", "UA_inf", "PA_inf", "OA"]
        )
        .round(3)
        .to_string()
    )
    print(
        T.groupby(["model", "reference"])[["F1_inf", "OA"]].mean().round(3).to_string()
    )
    json.dump(out, open(f"{WORK_ROOT}/strict_cv.json", "w"), indent=1)
