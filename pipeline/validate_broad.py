# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Round 3: validation of the broad layer ('high-density deprived/unplanned fabric', DUF) against the yes/no DUF
attribute added by both interpreters to the 1,830 cells of rounds 1 and 2. Same design-based estimators as before
(Stehman 2014 for strata != map classes); rounds combined by inverse variance.

Stage: 14 (accuracy, area and change of deprived/unplanned fabric). Accra.
Inputs:  {LABELS_DIR}/validation_broad/broad_labels_KO.csv and _YB.csv (yes/no DUF answers),
         rounds 1 and 2 (validate_visual.py, validate_round2.py), broad_fabric_<year>.tif, context.tif.
Outputs: {WORK_ROOT}/broad_accuracy.csv, broad_area.csv, broad_change.csv, broad_rings.csv, broad_validation.json.
Each estimate is made in round 1 and round 2 with that round's design, then combined by inverse variance.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, io, contextlib, json, numpy as np, pandas as pd, rasterio

# Importing the validation scripts runs them; their printed output is hidden here.
with contextlib.redirect_stdout(io.StringIO()):
    import validate_visual as V1, validate_round2 as V2
U = f"{LABELS_DIR}/validation_broad/"
EP = [2017, 2020, 2023, 2026]
# Round-3 answer sheets, read as text so 'N' is not turned into a missing value.
L = {
    i: pd.read_csv(
        U + f"broad_labels_{i}.csv", keep_default_na=False, dtype=str
    ).set_index("cell_id")
    for i in ["KO", "YB"]
}
with rasterio.open(f"{WORK_ROOT}/context.tif") as r:
    nm = list(r.descriptions)
    Dk = r.read(nm.index("dist_cbd_km") + 1)  # distance to the city centre, km
BR = {}
for e in EP:
    with rasterio.open(f"{OUT_DIR}/maps/broad_fabric_{e}.tif") as r:
        BR[e] = r.read(4)  # band 4 = DUF map class (2 = deprived/unplanned fabric)


# One validation round with its stratified design: cell ids and positions, strata and stratum weights.
class D:
    def __init__(s, V, nh_keys):
        s.V = V
        s.ids = V.key.cell_id.values
        s.r, s.c = V.key.grid_row.values, V.key.grid_col.values
        s.st = V.st
        s.Wh = np.array([V.Nh[h] for h in nh_keys], float) / V.N
        s.N = V.N
        s.H = len(nh_keys)

    def duf(s, i, e):
        # Interpreter i's DUF answer for epoch e: 1 yes, 0 no, missing otherwise.
        v = L[i].loc[s.ids, f"duf_{e}"].values
        return np.where(v == "Y", 1.0, np.where(v == "N", 0.0, np.nan))

    def est(s, y, m):
        # Stratified mean of y over cells m and its variance.
        t = v = 0
        for h in range(s.H):
            k = (s.st == h) & m
            t += s.Wh[h] * y[k].mean()
            v += s.Wh[h] ** 2 * y[k].var(ddof=1) / k.sum()
        return t, v

    def ratio(s, y, x, m):
        # Ratio estimate (UA or PA) and its variance.
        Y, _ = s.est(y, m)
        X, _ = s.est(x, m)
        R = Y / X
        v = 0
        for h in range(s.H):
            k = (s.st == h) & m
            d = y[k] - R * x[k]
            v += s.Wh[h] ** 2 * d.var(ddof=1) / k.sum()
        return R, v / X**2


D1 = D(V1, range(3))  # round 1: 3 strata
D2 = D(V2, range(len(V2.SN)))  # round 2: 6 strata


def comb(a, b):  # (est, var) pairs
    w = [1 / x[1] if x[1] > 0 else 0 for x in (a, b)]
    return ((w[0] * a[0] + w[1] * b[0]) / sum(w), 1 / sum(w)) if sum(w) else (a[0], 0.0)


def ref(d, rv, e):
    # DUF reference: interpreter KO, YB, or cells where both agree (consensus).
    a, b = d.duf("KO", e), d.duf("YB", e)
    return {"KO": a, "YB": b, "consensus": np.where(a == b, a, np.nan)}[rv]


def mapv(d, e, which):
    # 1 where a given map calls the cell DUF, at the sample cells of round d.
    if which == "Broad ensemble (map)":
        return (BR[e][d.r, d.c] == 2).astype(float)
    if which == "Broad XGBoost":
        return (d.V.maps[(e, "XGBoost" if d is D1 else "Broad XGBoost")] == 2).astype(
            float
        )
    if which == "Broad U-Net":
        return (d.V.maps[(e, "U-Net" if d is D1 else "Broad U-Net")] == 2).astype(float)
    if which == "Strict final":
        with rasterio.open(f"{WORK_ROOT}/strict_final_{e}.tif") as r:
            return (r.read(2)[d.r, d.c] == 2).astype(float)


out = {"interrater": {}, "accuracy": [], "area": [], "change": [], "rings": []}
# inter-rater (unweighted, pooled sample) on DUF, all cells and among cells both coded 2
for e in EP:
    a = np.concatenate([d.duf("KO", e) for d in (D1, D2)])
    b = np.concatenate([d.duf("YB", e) for d in (D1, D2)])
    c2 = np.concatenate(
        [(d.V.lab("KO", e) == 1) & (d.V.lab("YB", e) == 1) for d in (D1, D2)]
    )
    for nmx, m in [
        ("all", np.isfinite(a) & np.isfinite(b)),
        ("both_code2", np.isfinite(a) & np.isfinite(b) & c2),
    ]:
        x, y = a[m], b[m]
        po = (x == y).mean()
        pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
        out["interrater"][f"{e}_{nmx}"] = dict(
            n=int(m.sum()),
            agreement=po,
            kappa=(po - pe) / (1 - pe),
            F1_yes=2 * ((x == 1) & (y == 1)).sum() / ((x == 1).sum() + (y == 1).sum()),
        )
# accuracy
# Accuracy of each map against each reference, per round and combined.
for e in EP:
    for rv in ["consensus", "KO", "YB"]:
        for mn in [
            "Broad ensemble (map)",
            "Broad XGBoost",
            "Broad U-Net",
            "Strict final",
        ]:
            res = {}
            for k in ["OA", "UA", "PA"]:
                res[k] = []
            for d in (D1, D2):
                rf = ref(d, rv, e)
                mp = mapv(d, e, mn)
                m = np.isfinite(rf)
                rf0 = np.nan_to_num(rf)
                res["OA"].append(d.est((mp == rf0).astype(float), m))
                hit = mp * rf0
                res["UA"].append(d.ratio(hit, mp, m))
                res["PA"].append(d.ratio(hit, rf0, m))
            row = dict(epoch=e, reference=rv, map=mn)
            for k in res:
                for nmr, val in [
                    ("r1", res[k][0]),
                    ("r2", res[k][1]),
                    ("comb", comb(*res[k])),
                ]:
                    row[f"{k}_{nmr}"] = val[0]
                    row[f"{k}_{nmr}_ci"] = 1.96 * np.sqrt(val[1])
            for nmr in ["r1", "r2", "comb"]:
                row[f"F1_{nmr}"] = (
                    2
                    * row[f"UA_{nmr}"]
                    * row[f"PA_{nmr}"]
                    / (row[f"UA_{nmr}"] + row[f"PA_{nmr}"])
                )
            out["accuracy"].append(row)


# areas (DUF, DUF-not-strict) and change
def area(fn):
    # Area (km2) and variance in each round for the indicator returned by fn.
    r = []
    for d in (D1, D2):
        y, m = fn(d)
        t, v = d.est(y, m)
        r.append((t * d.N / 100, v * (d.N / 100) ** 2))
    return r


for rv in ["consensus", "KO", "YB"]:
    for e in EP:
        for what in ["DUF", "DUF but not strict informal"]:

            def fn(d, e=e, what=what):
                rf = ref(d, rv, e)
                m = np.isfinite(rf)
                if what != "DUF":
                    s = d.V.refs(e)[rv]
                    m = m & np.isfinite(s)
                    rf = np.nan_to_num(rf) * (s != 2)
                return np.nan_to_num(rf), m

            a = area(fn)
            c = comb(*a)
            out["area"].append(
                dict(
                    reference=rv,
                    epoch=e,
                    variable=what,
                    r1=a[0][0],
                    r2=a[1][0],
                    km2=c[0],
                    ci=1.96 * np.sqrt(c[1]),
                )
            )
    for e0, e1 in [
        (2017, 2020),
        (2020, 2023),
        (2023, 2026),
        (2017, 2023),
        (2017, 2026),
    ]:

        def fn(d):
            a, b = ref(d, rv, e0), ref(d, rv, e1)
            m = np.isfinite(a) & np.isfinite(b)
            return np.nan_to_num(b - a), m

        a = area(fn)
        c = comb(*a)
        out["change"].append(
            dict(
                reference=rv,
                period=f"{e0}-{e1}",
                change_km2=c[0],
                ci=1.96 * np.sqrt(c[1]),
                per_yr=c[0] / (e1 - e0),
                per_yr_ci=1.96 * np.sqrt(c[1]) / (e1 - e0),
            )
        )
    # Same estimates per distance ring around the centre.
    bins = [0, 5, 10, 20, 30, 200]
    LAB = ["0-5", "5-10", "10-20", "20-30", ">30"]
    for k, lb in enumerate(LAB):

        def ring(d):
            return np.digitize(Dk[d.r, d.c], bins) - 1 == k

        row = dict(reference=rv, band=lb)
        for e in [2017, 2026]:
            c = comb(
                *area(
                    lambda d: (
                        np.nan_to_num(ref(d, rv, e)) * ring(d),
                        np.isfinite(ref(d, rv, e)),
                    )
                )
            )
            row[f"{e}"] = c[0]
            row[f"{e}_ci"] = 1.96 * np.sqrt(c[1])

        def fn(d):
            a, b = ref(d, rv, 2017), ref(d, rv, 2026)
            m = np.isfinite(a) & np.isfinite(b)
            return np.nan_to_num(b - a) * ring(d), m

        c = comb(*area(fn))
        row["change"] = c[0]
        row["change_ci"] = 1.96 * np.sqrt(c[1])
        out["rings"].append(row)
mapA = {e: float((BR[e] == 2).sum() / 100) for e in EP}  # DUF area read straight from the maps, for comparison with the sample estimates
pd.set_option("display.width", 250)
print("interrater")
print(pd.DataFrame(out["interrater"]).T.round(3).to_string())
A = pd.DataFrame(out["accuracy"])
print(
    A[
        [
            "epoch",
            "reference",
            "map",
            "OA_comb",
            "UA_comb",
            "UA_comb_ci",
            "PA_comb",
            "PA_comb_ci",
            "F1_comb",
            "F1_r1",
            "F1_r2",
        ]
    ]
    .round(3)
    .to_string()
)
Ar = pd.DataFrame(out["area"])
print(Ar.round(1).to_string())
print("map broad area", mapA)
C = pd.DataFrame(out["change"])
print(C.round(1).to_string())
Rg = pd.DataFrame(out["rings"])
print(Rg.round(1).to_string())
W = f"{WORK_ROOT}/"
A.to_csv(W + "broad_accuracy.csv", index=False)
Ar.to_csv(W + "broad_area.csv", index=False)
C.to_csv(W + "broad_change.csv", index=False)
Rg.to_csv(W + "broad_rings.csv", index=False)
json.dump(
    {"interrater": out["interrater"], "map_area_km2": mapA},
    open(W + "broad_validation.json", "w"),
    indent=1,
    default=float,
)
