# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Round-2 independent validation of the strict-informal and broad layers (730 cells, 6 strata from the strict maps
and 2017-2026 change; none of the cells was used in training). Stehman (2014) estimator for strata != map classes,
Olofsson-style change-area estimates, inter-rater agreement. Acceptance criteria set on 9 Dec 2026:
strict informal F1 >= 0.50 (or >= 80% of inter-interpreter agreement) and 95% CI of informal area within ~ +/-25%.

Stage: 11 (accuracy, area and change against the visual labels, round 2). Accra.
Inputs:  round-2 key and the label files validation_labels_KO.csv / _YB.csv in {LABELS_DIR}/validation_round2/;
         core informal maps strict_<year>.tif, XGBoost and GPU U-Net probabilities.
Outputs: {WORK_ROOT}/round2_accuracy.csv and round2_validation.json (agreement, accuracy, area and change).
The strata here are the six sampling strata, not map classes, so every map is scored with the
Stehman (2014) estimator using each stratum's size N_h.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import numpy as np, pandas as pd, rasterio, json

# Returned label files (KO, YB = the two interpreters), reordered to match the key.
U = f"{LABELS_DIR}/validation_round2/"
key = pd.read_csv(f"{OUT_DIR}/validation_round2/analyst_only/validation_key.csv")
A = {
    i: pd.read_csv(U + f"validation_labels_{i}.csv")
    .set_index("cell_id")
    .loc[key.cell_id]
    .reset_index()
    for i in ["KO", "YB"]
}
EP = [2017, 2020, 2023, 2026]
SN = sorted(key.stratum.unique())  # stratum names
st = key.stratum.map({s: i for i, s in enumerate(SN)}).values  # stratum number of each sample cell
Nh = key.groupby("stratum").N_h.first().reindex(SN).values.astype(float)  # population size of each stratum (cells)
N = Nh.sum()
nh = np.bincount(st)  # sampled cells per stratum
r_, c_ = key.grid_row.values, key.grid_col.values
# GPU U-Net probability files per epoch (2026 = harmonised stack).
UF = {
    2017: "unetgpu/pred_unetgpu_2017",
    2020: "unetgpu/pred_unetgpu_2020",
    2023: "unetgpu/pred_unetgpu_2023",
    2026: "unetgpu_cpu/pred_unetgpu_2026h",
}
# Map classes at the sample cells: core informal layer, and the broad layer from each model and their mean.
maps = {}
for e in EP:
    with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_{e}.tif") as r:
        X = r.read([1, 2, 3])[:, r_, c_]
    Uu = np.load(f"{WORK_ROOT}/{UF[e]}.npy")[:, r_, c_]
    with rasterio.open(f"{WORK_ROOT}/strict_{e}.tif") as r:
        S = r.read(2)[r_, c_]
    maps[(e, "Strict layer")] = S
    maps[(e, "Broad ensemble")] = ((X + Uu) / 2).argmax(0)
    maps[(e, "Broad XGBoost")] = X.argmax(0)
    maps[(e, "Broad U-Net")] = Uu.argmax(0)


def lab(i, e):
    # Interpreter i's labels for epoch e as 0, 1, 2 (code 9 = no image -> missing).
    v = A[i][f"label_{e}"].values.astype(float)
    v[(v == 9) | ~np.isfinite(v)] = np.nan
    return v - 1


def refs(e):
    # Consensus (both agree) and each interpreter alone.
    a, b = lab("KO", e), lab("YB", e)
    return {"consensus": np.where(a == b, a, np.nan), "KO": a, "YB": b}


def est(y, m):
    # Stratified estimate of the population mean of y over cells m, and its variance.
    tot = var = 0
    for h in range(len(SN)):
        s = (st == h) & m
        yh = y[s]
        W = Nh[h] / N
        tot += W * yh.mean()
        var += W**2 * yh.var(ddof=1) / len(yh)
    return tot, var


def ratio(y, x, m):
    # Ratio estimator (user's / producer's accuracy) with its standard error.
    Y, _ = est(y, m)
    Xx, _ = est(x, m)
    R = Y / Xx
    var = 0
    for h in range(len(SN)):
        s = (st == h) & m
        d = y[s] - R * x[s]
        W = Nh[h] / N
        var += W**2 * d.var(ddof=1) / len(d)
    return R, np.sqrt(var) / Xx


def stehman(mp, rf):
    # Overall accuracy, per-class UA, PA, F1 and reference area (km2) with 95 % intervals.
    m = np.isfinite(rf)
    rf_ = np.where(m, rf, -9)
    out = {}
    oa, v = est((mp == rf_).astype(float), m)
    out["OA"] = oa
    out["OA_ci"] = 1.96 * np.sqrt(v)
    for k, nm in enumerate(["nonbuilt", "formal", "informal"]):
        hit = ((mp == k) & (rf_ == k)).astype(float)
        ua, uas = ratio(hit, (mp == k).astype(float), m)
        pa, pas = ratio(hit, (rf_ == k).astype(float), m)
        a, av = est((rf_ == k).astype(float), m)
        out[nm] = dict(
            UA=ua,
            UA_ci=1.96 * uas,
            PA=pa,
            PA_ci=1.96 * pas,
            F1=2 * ua * pa / (ua + pa) if ua + pa else 0,
            area=a * N / 100,
            area_ci=1.96 * np.sqrt(av) * N / 100,
        )
    out["n"] = int(m.sum())
    return out


def kappa(a, b):
    # Inter-rater agreement (Cohen's kappa) and informal-class F1 between interpreters.
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m].astype(int), b[m].astype(int)
    cm = np.zeros((3, 3))
    np.add.at(cm, (a, b), 1)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n**2
    return dict(
        n=int(n),
        agreement=po,
        kappa=(po - pe) / (1 - pe),
        informal_F1=2 * cm[2, 2] / (cm[2].sum() + cm[:, 2].sum()),
        cm=cm.astype(int).tolist(),
    )


R = {
    "N": N,
    "strata": dict(zip(SN, nh.tolist())),
    "interrater": {e: kappa(lab("KO", e), lab("YB", e)) for e in EP},
    "acc": [],
}
for e in EP:
    for rv, rf in refs(e).items():
        for (ee, mn), mp in maps.items():
            if ee != e:
                continue
            s = stehman(mp.astype(float), rf)
            R["acc"].append(
                dict(
                    epoch=e,
                    map=mn,
                    reference=rv,
                    n=s["n"],
                    OA=s["OA"],
                    OA_ci=s["OA_ci"],
                    **{
                        f"{k}_{c}": s[c][k]
                        for c in ["informal", "formal", "nonbuilt"]
                        for k in ["UA", "PA", "F1"]
                    },
                    UA_inf_ci=s["informal"]["UA_ci"],
                    PA_inf_ci=s["informal"]["PA_ci"],
                    inf_area=s["informal"]["area"],
                    inf_area_ci=s["informal"]["area_ci"],
                )
            )
T = pd.DataFrame(R["acc"])
T.to_csv(f"{WORK_ROOT}/round2_accuracy.csv", index=False)


# change 2017 -> 2026 (and 2017->2023) in informal area, per interpreter and consensus; plus accuracy of the strict-map change classes
def chg(a, b):
    # Net change, gain and loss of informal area (km2) between two epochs from paired labels, with 95 % intervals.
    m = np.isfinite(a) & np.isfinite(b)
    y = (b == 2).astype(float) - (a == 2).astype(float)
    t, v = est(y, m)
    g, gv = est(((a != 2) & (b == 2)).astype(float), m)
    l, lv = est(((a == 2) & (b != 2)).astype(float), m)
    return dict(
        net=t * N / 100,
        net_ci=1.96 * np.sqrt(v) * N / 100,
        gain=g * N / 100,
        gain_ci=1.96 * np.sqrt(gv) * N / 100,
        loss=l * N / 100,
        loss_ci=1.96 * np.sqrt(lv) * N / 100,
        n=int(m.sum()),
    )


R["change"] = {}
for e0, e1 in [(2017, 2020), (2020, 2023), (2023, 2026), (2017, 2023), (2017, 2026)]:
    r0, r1 = refs(e0), refs(e1)
    R["change"][f"{e0}-{e1}"] = {rv: chg(r0[rv], r1[rv]) for rv in ["KO", "YB"]}
    a, b = r0["consensus"], r1["consensus"]
    R["change"][f"{e0}-{e1}"]["consensus"] = chg(a, b)


# map change-class accuracy (strict layer, 2017->2026): classes stable/gain/loss/never
def cc(x0, x1):
    # Change class of a cell: 0 stable informal, 1 gain, 2 loss, 3 never informal.
    return np.where(
        (x0 == 2) & (x1 == 2), 0, np.where(x1 == 2, 1, np.where(x0 == 2, 2, 3))
    )


# Accuracy of the map's own change classes 2017 -> 2026 (does the map find real gains and losses?).
mc = cc(maps[(2017, "Strict layer")], maps[(2026, "Strict layer")]).astype(float)
R["change_class_acc"] = {}
for rv in ["consensus", "KO", "YB"]:
    a, b = refs(2017)[rv], refs(2026)[rv]
    m = np.isfinite(a) & np.isfinite(b)
    rc = np.where(m, cc(a, b), -9).astype(float)
    out = {}
    for k, nm in enumerate(["stable_informal", "gain", "loss"]):
        hit = ((mc == k) & (rc == k)).astype(float)
        ua, _ = ratio(hit, (mc == k).astype(float), m)
        pa, _ = ratio(hit, (rc == k).astype(float), m)
        out[nm] = dict(UA=ua, PA=pa)
    R["change_class_acc"][rv] = out
json.dump(R, open(f"{WORK_ROOT}/round2_validation.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250)
print("strata", R["strata"])
print(
    pd.DataFrame(
        {
            e: {
                k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in R["interrater"][e].items()
                if k != "cm"
            }
            for e in EP
        }
    )
)
cols = [
    "epoch",
    "map",
    "OA",
    "UA_informal",
    "PA_informal",
    "F1_informal",
    "F1_formal",
    "F1_nonbuilt",
    "inf_area",
    "inf_area_ci",
]
print(T[T.reference == "consensus"][cols].round(3).to_string())
print(
    T[T.reference != "consensus"]
    .groupby(["map", "reference"])[["F1_informal", "OA"]]
    .mean()
    .round(3)
    .to_string()
)
print(
    T[(T.reference != "consensus") & (T["map"] == "Strict layer")][
        ["epoch", "reference", "F1_informal", "inf_area", "inf_area_ci"]
    ]
    .round(2)
    .to_string()
)
print(json.dumps(R["change"], indent=0, default=lambda x: round(float(x), 1))[:2500])
print(json.dumps(R["change_class_acc"], default=lambda x: round(float(x), 2)))
