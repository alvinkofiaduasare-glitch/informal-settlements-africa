# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Final strict-informal model: pool round-1 (1,100 cells) and round-2 (730 cells) visual labels, 5-fold spatial-block CV
(same 3.2 km blocks/folds), nested threshold choice, scored separately on each round with its own stratified design.
Then refit on everything and write strict_final_{e}.tif. Areas are combined across rounds by inverse-variance weighting."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, io, contextlib, json, numpy as np, pandas as pd, rasterio

with contextlib.redirect_stdout(io.StringIO()):
    import strict_model as S, validate_visual as V1, validate_round2 as V2
from common import *
from dataset import BLOCK

G, feats, _ = S.build(False)
ub = np.unique(
    np.arange(H100 * W100) // W100 // BLOCK * 1000
    + np.arange(H100 * W100) % W100 // BLOCK
)
fmap = dict(zip(ub, np.random.default_rng(42).permutation(len(ub)) % 5))


def rows(V, rnd):
    r_, c_ = V.key.grid_row.values, V.key.grid_col.values
    cell = r_ * W100 + c_
    w = (
        np.array([V.Nh[h] / V.nh[h] for h in V.st]) / V.N
    )  # inclusion-weight per cell, normalised to the design
    fold = np.array([fmap[(r // BLOCK) * 1000 + c // BLOCK] for r, c in zip(r_, c_)])
    out = []
    for e in S.EP:
        F = G[e].iloc[cell][feats].values
        for i in ["KO", "YB"]:
            lab = V.lab(i, e)
            for j in range(len(cell)):
                if np.isfinite(lab[j]):
                    out.append(
                        (
                            rnd,
                            j,
                            e,
                            i,
                            int(lab[j] == 2),
                            w[j] / 2 * 1000,
                            fold[j],
                            *F[j],
                        )
                    )
    return out


D = pd.DataFrame(
    rows(V1, 1) + rows(V2, 2),
    columns=["round", "j", "epoch", "interp", "y", "w", "fold"] + feats,
)
X, y, w, f = D[feats].values, D.y.values, D.w.values, D.fold.values
p = np.full(len(D), np.nan)
tt = np.full(len(D), np.nan)
ts = []
for k in range(5):
    tr = f != k
    pin = np.full(tr.sum(), np.nan)
    fi = f[tr]
    for kk in np.unique(fi):
        m = S.fit("XGB", X[tr][fi != kk], y[tr][fi != kk], w[tr][fi != kk])
        pin[fi == kk] = m.predict_proba(X[tr][fi == kk])[:, 1]
    t = max(S.TS, key=lambda t: S.wf1(pin, y[tr], w[tr], t))
    ts.append(float(t))
    m = S.fit("XGB", X[tr], y[tr], w[tr])
    p[~tr] = m.predict_proba(X[~tr])[:, 1]
    tt[~tr] = t
res = []
for rnd, V in [(1, V1), (2, V2)]:
    r_, c_ = V.key.grid_row.values, V.key.grid_col.values
    for e in S.EP:
        s = ((D["round"] == rnd) & (D.epoch == e)).values
        pe = np.full(len(r_), np.nan)
        te = pe.copy()
        pe[D.j[s].values] = p[s]
        te[D.j[s].values] = tt[s]
        with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_{e}.tif") as r:
            Xb = r.read([1, 2, 3])[:, r_, c_]
        Ub = np.load(f"{WORK_ROOT}/{S.UF[e]}.npy")[:, r_, c_]
        Pb = (Xb + Ub) / 2
        base = np.where(Pb[0] >= Pb[1], 0, 1)
        mp = np.where(np.isfinite(pe), np.where(pe >= te, 2, base), base).astype(float)
        for rv, rf in V.refs(e).items():
            sx = V.stehman(mp, rf)
            inf = sx["informal"]
            res.append(
                dict(
                    round=rnd,
                    epoch=e,
                    reference=rv,
                    OA=sx["OA"],
                    F1_inf=inf["F1"],
                    UA_inf=inf["UA"],
                    PA_inf=inf["PA"],
                )
            )
RT = pd.DataFrame(res)
RT.to_csv(f"{WORK_ROOT}/strict_pooled_cv.csv", index=False)
pd.set_option("display.width", 200)
print("thresholds", ts)
print(
    RT[RT.reference == "consensus"]
    .pivot_table(
        index="round", columns="epoch", values=["F1_inf", "OA", "UA_inf", "PA_inf"]
    )
    .round(3)
    .to_string()
)
print(RT.groupby(["round", "reference"])[["F1_inf", "OA"]].mean().round(3).to_string())
# final model + maps
mfin = S.fit("XGB", X, y, w)
t = float(np.median(ts))
with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_2023.tif") as r:
    prof = r.profile
    valid = np.isfinite(r.read(3))
prof.update(count=2, dtype="float32")
areas = {}
for e in S.EP:
    pm = mfin.predict_proba(G[e][feats].values)[:, 1].reshape(H100, W100)
    with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_{e}.tif") as r:
        Xb = r.read([1, 2, 3])
    Pb = (Xb + np.load(f"{WORK_ROOT}/{S.UF[e]}.npy")) / 2
    c = np.where(pm >= t, 2, np.where(Pb[0] >= Pb[1], 0, 1)).astype("float32")
    c[~valid] = 255
    pm[~valid] = np.nan
    with rasterio.open(f"{WORK_ROOT}/strict_final_{e}.tif", "w", **prof) as d:
        d.write(pm.astype("float32"), 1)
        d.write(c, 2)
        d.set_band_description(1, "p_strict_informal")
        d.set_band_description(2, "class 0 non-built,1 formal/other,2 strict informal")
    areas[e] = float((c == 2).sum() * 0.01)
print("final t", t, "map areas", areas)
# combined sample-based informal area (inverse-variance across rounds), per reference
comb = {}
A1 = {e: {i: V1.R["areas_by_interpreter"][e][i] for i in ["KO", "YB"]} for e in S.EP}
for e in S.EP:
    comb[e] = {}
    for i in ["KO", "YB", "consensus"]:
        if i == "consensus":
            a1 = V1.stehman(np.zeros(len(V1.st)), V1.refs(e)["consensus"])["informal"]
            a1 = (a1["ref_area_km2"], a1["ref_area_ci95"])
        else:
            a1 = A1[e][i]
        s2 = V2.stehman(np.zeros(len(V2.st)), V2.refs(e)[i])["informal"]
        a2 = (s2["area"], s2["area_ci"])
        w1, w2 = 1 / (a1[1] / 1.96) ** 2, 1 / (a2[1] / 1.96) ** 2
        comb[e][i] = dict(
            r1=a1,
            r2=a2,
            combined=(w1 * a1[0] + w2 * a2[0]) / (w1 + w2),
            ci=1.96 / np.sqrt(w1 + w2),
        )
    print(
        e, {i: (round(v["combined"], 1), round(v["ci"], 1)) for i, v in comb[e].items()}
    )
json.dump(
    dict(thresholds=ts, t=t, map_areas=areas, combined_areas=comb),
    open(f"{WORK_ROOT}/strict_final.json", "w"),
    indent=1,
    default=float,
)
