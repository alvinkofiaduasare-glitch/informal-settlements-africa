# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Accuracy and area estimation against the independent visual-interpretation reference (2 interpreters).
Design: stratified random sample, strata = 2023 out-of-fold XGBoost map (non-built 400, formal 400, informal 300).
Any map (other epochs, U-Net, ensemble) is assessed with the Stehman (2014) estimator for strata that differ from
the map classes; areas use the same stratified estimator (Olofsson et al. 2014; Stehman 2014). Code 9 = missing.
Inter-rater agreement: Cohen's kappa per epoch. Reference variants: consensus (both agree), each interpreter alone.

Stage: 11 (accuracy and area against the visual labels, round 1). Accra.
Inputs:  the round-1 key (analyst_only/validation_key.csv) and the two returned label files
         validation_labels_KO.csv and validation_labels_YB.csv in {LABELS_DIR}/validation/;
         XGBoost and GPU U-Net probabilities of every epoch.
Outputs: {WORK_ROOT}/visual_validation_accuracy.csv (accuracy per epoch, map and reference),
         visual_recalibration.csv (threshold tests), visual_validation.json (everything, incl. areas and change).
Label codes in the files: 1 non-built, 2 formal/other built, 3 informal, 9 no usable image.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import numpy as np, pandas as pd, rasterio, json, sys
from common import *

# Folder with the interpreters' returned files; KO and YB are the two interpreters.
U = f"{LABELS_DIR}/validation/"
key = pd.read_csv(f"{OUT_DIR}/validation/analyst_only/validation_key.csv")
A = {i: pd.read_csv(U + f"validation_labels_{i}.csv") for i in ["KO", "YB"]}
for i in A:
    A[i] = A[i].set_index("cell_id").loc[key.cell_id].reset_index()  # put both label files in the same row order as the key
EP = [2017, 2020, 2023, 2026]
# ---- population strata (replicates change_area.py)
oo = np.load(f"{WORK_ROOT}/oofall_s2-s1_pooled_XGB.npy")[0].reshape(H100, W100)  # 2023 out-of-fold XGBoost class = the map used to stratify the sample
ref = np.load(f"{WORK_ROOT}/ref_full_2023.npy")
with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_2023.tif") as r:
    valid = np.isfinite(r.read(3))
# Cells that belonged to the sampling frame.
ok = (oo != 255) & (ref != 255) & valid
Nh = {h: int(((oo == h) & ok).sum()) for h in range(3)}  # cells in each stratum (population)
N = sum(Nh.values())
CLn = {"non-built": 0, "formal/other built": 1, "informal": 2}
st = key.map_class_2023_oof.map(CLn).values  # stratum of each sampled cell
# Check that the stratum weights recomputed here match the ones stored in the key.
chk = {h: round(Nh[h] / N, 4) for h in Nh}
print(
    "N",
    N,
    "Wh",
    chk,
    "key weights",
    key.groupby("map_class_2023_oof").stratum_weight.first().round(4).to_dict(),
)
nh = {h: int((st == h).sum()) for h in range(3)}  # sampled cells per stratum
# ---- maps at sample cells
r_, c_ = key.grid_row.values, key.grid_col.values


def cls_tif(f):
    # Class probabilities (bands 1-3) of a map file at the sample cells.
    with rasterio.open(f) as r:
        return r.read([1, 2, 3])[:, r_, c_]


# Map classes at the sample cells for every epoch and model: XGBoost, GPU U-Net and their mean (Ensemble).
maps = {}
for e in EP:
    X = cls_tif(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_{e}.tif")
    uf = {
        2017: "unetgpu/pred_unetgpu_2017",
        2020: "unetgpu/pred_unetgpu_2020",
        2023: "unetgpu/pred_unetgpu_2023",
        2026: "unetgpu_cpu/pred_unetgpu_2026h",
    }[e]
    Uu = np.load(f"{WORK_ROOT}/{uf}.npy")[:, r_, c_]
    maps[(e, "XGBoost")] = X.argmax(0)
    maps[(e, "U-Net")] = Uu.argmax(0)
    maps[(e, "Ensemble")] = ((X + Uu) / 2).argmax(0)
    maps[(e, "U-Net_valid")] = Uu.sum(0) > 0  # cells where the U-Net has a prediction
# Also scored for 2023: out-of-fold maps (each cell predicted by a model that did not train on it)
# and the morphological (silver) reference itself.
maps[(2023, "XGBoost OOF")] = st
G = np.load(f"{WORK_ROOT}/oof_unet_gpu-resnet34.npy")[:, r_, c_]
maps[(2023, "U-Net OOF")] = np.where(
    np.isfinite(G).all(0), np.nan_to_num(G).argmax(0), -1
)
maps[(2023, "Silver reference")] = key.silver_ref_2023.map(CLn).values


def lab(i, e):
    # Labels of interpreter i for epoch e as 0, 1, 2; code 9 (no image) and blanks become missing.
    v = A[i][f"label_{e}"].values.astype(float)
    v[(v == 9) | ~np.isfinite(v)] = np.nan
    return v - 1  # 0,1,2


def refs(e):
    # Three reference versions: cells where both agree (consensus), and each interpreter alone.
    a, b = lab("KO", e), lab("YB", e)
    cons = np.where(a == b, a, np.nan)
    return {"consensus": cons, "KO": a, "YB": b}


def kappa(a, b):
    # Agreement between the two interpreters: share agreeing, Cohen's kappa and F1 of the informal class.
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m].astype(int), b[m].astype(int)
    cm = np.zeros((3, 3))
    np.add.at(cm, (a, b), 1)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n**2
    inf = (2 * cm[2, 2]) / (cm[2].sum() + cm[:, 2].sum())
    return dict(
        n=int(n),
        agreement=po,
        kappa=(po - pe) / (1 - pe),
        informal_agreement_F1=inf,
        cm=cm.astype(int).tolist(),
    )


def stehman(mp, rf):
    """mp, rf arrays over sample (classes 0-2, rf nan=missing). Returns OA, UA/PA/F1 per class, areas km2 with 95% CI."""
    m = np.isfinite(rf) & (mp >= 0)  # cells with a reference label and a map value
    out = {}

    # per-stratum means of indicator variables, missing treated as missing at random within stratum
    def est(
        y,
    ):  # y: indicator over sample (nan allowed); returns total-proportion estimate and its variance
        tot = 0
        var = 0
        for h in range(3):
            s = (st == h) & m
            yh = y[s]
            Wh = Nh[h] / N
            tot += Wh * yh.mean()
            var += Wh**2 * yh.var(ddof=1) / len(yh)
        return tot, var

    def ratio(y, x):
        # Ratio estimator (e.g. user's accuracy = correct & mapped k / mapped k) and its standard error.
        R, _ = est(y)
        X, _ = est(x)
        R = R / X
        var = 0
        for h in range(3):
            s = (st == h) & m
            d = y[s] - R * x[s]
            Wh = Nh[h] / N
            var += Wh**2 * d.var(ddof=1) / len(d)
        return R, np.sqrt(var) / X

    # Missing cells get codes that never match, so they drop out of every indicator.
    rf_ = np.where(m, rf, -9)
    mp_ = np.where(m, mp, -8)
    oa, v = est((mp_ == rf_).astype(float))  # overall accuracy
    out["OA"] = oa
    out["OA_se"] = np.sqrt(v)
    for k, nm in enumerate(["non-built", "formal", "informal"]):
        ua, uas = ratio(  # user's accuracy (precision) of class k
            ((mp_ == k) & (rf_ == k)).astype(float), (mp_ == k).astype(float)
        )
        pa, pas = ratio(  # producer's accuracy (recall) of class k
            ((mp_ == k) & (rf_ == k)).astype(float), (rf_ == k).astype(float)
        )
        a, av = est((rf_ == k).astype(float))  # reference share of class k -> area in km2 (N cells x share / 100)
        ma, _ = est((mp_ == k).astype(float))
        out[nm] = dict(
            UA=ua,
            UA_se=uas,
            PA=pa,
            PA_se=pas,
            F1=2 * ua * pa / (ua + pa) if ua + pa > 0 else 0,
            ref_area_km2=a * N / 100,
            ref_area_ci95=1.96 * np.sqrt(av) * N / 100,
            map_area_in_sample_frame_km2=ma * N / 100,
        )
    out["n"] = int(m.sum())
    return out


# ---- part 1: inter-rater agreement and accuracy of every map against every reference version
R = {
    "population_cells": N,
    "Nh": Nh,
    "nh": nh,
    "interrater": {},
    "accuracy": [],
    "areas": {},
}
for e in EP:
    R["interrater"][e] = kappa(lab("KO", e), lab("YB", e))
    for rv, rf in refs(e).items():
        for (ee, mn), mp in maps.items():
            if ee != e or mn == "U-Net_valid":
                continue
            s = stehman(mp.astype(float), rf)
            R["accuracy"].append(
                dict(
                    epoch=e,
                    map=mn,
                    reference=rv,
                    n=s["n"],
                    OA=s["OA"],
                    OA_ci95=1.96 * s["OA_se"],
                    UA_inf=s["informal"]["UA"],
                    PA_inf=s["informal"]["PA"],
                    F1_inf=s["informal"]["F1"],
                    UA_formal=s["formal"]["UA"],
                    PA_formal=s["formal"]["PA"],
                    UA_nonbuilt=s["non-built"]["UA"],
                    PA_nonbuilt=s["non-built"]["PA"],
                    map_informal_km2=s["informal"]["map_area_in_sample_frame_km2"],
                    ref_informal_km2=s["informal"]["ref_area_km2"],
                    ref_informal_ci95=s["informal"]["ref_area_ci95"],
                    ref_formal_km2=s["formal"]["ref_area_km2"],
                    ref_nonbuilt_km2=s["non-built"]["ref_area_km2"],
                )
            )
T = pd.DataFrame(R["accuracy"])
T.to_csv(f"{WORK_ROOT}/visual_validation_accuracy.csv", index=False)
json.dump(R, open(f"{WORK_ROOT}/visual_validation.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250)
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
for e in EP:
    print(e, "cm KO rows x YB cols", R["interrater"][e]["cm"])
print(T[T.reference == "consensus"].drop(columns=["reference"]).round(3).to_string())
print(
    T[T.reference != "consensus"][
        [
            "epoch",
            "map",
            "reference",
            "OA",
            "F1_inf",
            "UA_inf",
            "PA_inf",
            "ref_informal_km2",
        ]
    ]
    .round(3)
    .to_string()
)


# ---------- part 2: interpreter-average areas, paired change, threshold recalibration with spatial CV ----------
def area_inf(rf):
    # Stratified estimate of informal area (km2) with its 95 % confidence half-width.
    m = np.isfinite(rf)
    tot = 0
    var = 0
    for h in range(3):
        y = (rf[(st == h) & m] == 2).astype(float)
        W = Nh[h] / N
        tot += W * y.mean()
        var += W**2 * y.var(ddof=1) / len(y)
    return tot * N / 100, 1.96 * np.sqrt(var) * N / 100


R["areas_by_interpreter"] = {
    e: {i: area_inf(lab(i, e)) for i in ["KO", "YB"]} for e in EP
}


def change(i, e0, e1):
    # Change in informal area between two epochs from one interpreter's paired labels (same cells),
    # with a 95 % confidence half-width. A change is detectable only if the interval excludes 0.
    a, b = lab(i, e0), lab(i, e1)
    m = np.isfinite(a) & np.isfinite(b)
    tot = 0
    var = 0
    for h in range(3):
        s = (st == h) & m
        y = (b[s] == 2).astype(float) - (a[s] == 2).astype(float)
        W = Nh[h] / N
        tot += W * y.mean()
        var += W**2 * y.var(ddof=1) / len(y)
    return tot * N / 100, 1.96 * np.sqrt(var) * N / 100


R["change_by_interpreter"] = {
    f"{e0}-{e1}": {i: change(i, e0, e1) for i in ["KO", "YB"]}
    for e0, e1 in [(2017, 2020), (2020, 2023), (2023, 2026), (2017, 2023), (2017, 2026)]
}
print(
    "areas", json.dumps(R["areas_by_interpreter"], default=lambda x: round(float(x), 1))
)
print(
    "change",
    json.dumps(R["change_by_interpreter"], default=lambda x: round(float(x), 1)),
)
# threshold recalibration: informal only if p_informal >= t (else argmax of the other two). t chosen by spatial-block CV.
from dataset import fold_of, BLOCK

# Spatial-block folds for the sample cells, identical to the model folds.
blk = (r_ // BLOCK) * 1000 + (c_ // BLOCK)
ub = np.unique(
    np.arange(H100 * W100) // W100 // BLOCK * 1000
    + np.arange(H100 * W100) % W100 // BLOCK
)
fmap = dict(zip(ub, np.random.default_rng(42).permutation(len(ub)) % 5))
fold = np.array([fmap[b] for b in blk])
TS = np.round(np.arange(0.3, 0.996, 0.01), 3)  # candidate thresholds 0.30 to 0.99


def probs(e, mn):
    # Class probabilities at the sample cells for one model and epoch.
    X = cls_tif(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_{e}.tif")
    uf = {
        2017: "unetgpu/pred_unetgpu_2017",
        2020: "unetgpu/pred_unetgpu_2020",
        2023: "unetgpu/pred_unetgpu_2023",
        2026: "unetgpu_cpu/pred_unetgpu_2026h",
    }[e]
    Uu = np.load(f"{WORK_ROOT}/{uf}.npy")[:, r_, c_]
    return {"XGBoost": X, "U-Net": Uu, "Ensemble": (X + Uu) / 2}[mn]


def classify(P, t):
    # Informal if P(informal) >= t, otherwise the more likely of non-built and formal.
    c = np.where(P[0] >= P[1], 0, 1)
    return np.where(P[2] >= t, 2, c)


def f1w(mp, rf, w):  # weighted (by stratum weight) informal F1 on a subset
    m = np.isfinite(rf)
    tp = (w * ((mp == 2) & (rf == 2)) * m).sum()
    fp = (w * ((mp == 2) & (rf != 2)) * m).sum()
    fn = (w * ((mp != 2) & (rf == 2)) * m).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0


wts = np.array([Nh[h] / nh[h] for h in st])  # design weight of each sample cell = stratum size / cells sampled
recal = []
for mn in ["XGBoost", "U-Net", "Ensemble"]:
    P23 = probs(2023, mn)
    rf = refs(2023)["consensus"]
    pred = np.full(len(st), -1)
    chosen = []
    # Choose t on 4 folds, apply it to the 5th: an honest estimate of what recalibration gains.
    for k in range(5):
        tr = fold != k
        best = max(TS, key=lambda t: f1w(classify(P23[:, tr], t), rf[tr], wts[tr]))
        chosen.append(best)
        pred[fold == k] = classify(P23[:, fold == k], best)
    tall = max(TS, key=lambda t: f1w(classify(P23, t), rf, wts))  # threshold chosen on all cells, used for the final maps
    for e in EP:
        P = probs(e, mn)
        mp_final = classify(P, tall)
        for rv, rfe in refs(e).items():
            s_cv = stehman(pred.astype(float), rfe) if e == 2023 else None
            s_fin = stehman(mp_final.astype(float), rfe)
            recal.append(
                dict(
                    model=mn,
                    epoch=e,
                    reference=rv,
                    t_final=tall,
                    t_cv=str(chosen),
                    CV_OA=s_cv["OA"] if s_cv else np.nan,
                    CV_F1_inf=s_cv["informal"]["F1"] if s_cv else np.nan,
                    CV_UA_inf=s_cv["informal"]["UA"] if s_cv else np.nan,
                    CV_PA_inf=s_cv["informal"]["PA"] if s_cv else np.nan,
                    OA=s_fin["OA"],
                    F1_inf=s_fin["informal"]["F1"],
                    UA_inf=s_fin["informal"]["UA"],
                    PA_inf=s_fin["informal"]["PA"],
                    map_inf_km2_sampleframe=s_fin["informal"][
                        "map_area_in_sample_frame_km2"
                    ],
                )
            )
RC = pd.DataFrame(recal)
RC.to_csv(f"{WORK_ROOT}/visual_recalibration.csv", index=False)
print(RC[RC.reference == "consensus"].round(3).to_string())
json.dump(R, open(f"{WORK_ROOT}/visual_validation.json", "w"), indent=1, default=float)
