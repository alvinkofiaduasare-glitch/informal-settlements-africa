# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Re-evaluate out-of-fold probabilities with prior-shift correction (Saerens et al. 2002):
models were trained on class-balanced samples, so posteriors are rescaled by (true training prior / sample prior).

Stage: 6 (model comparison table). Accra 2023.
Inputs:  {WORK_ROOT}/oof_s2*.npy (ml_cv.py), oof_s2-s1_pooled_*.npy (ml_pooled.py), oof_unet_*.npy (unet_cv.py).
Outputs: {WORK_ROOT}/model_comparison.csv (one row per feature set, model and correction) and
         model_comparison_full.json (all scores, including per fold). This is the model comparison table.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, os, json, glob, numpy as np, pandas as pd
from metrics import evaluate

rows = []


def prior_correct(P, y, fold):
    """Rescale each fold's probabilities by (class share in its training folds / 1/3), then renormalise."""
    Q = np.empty_like(P)
    for k in np.unique(fold):
        tr = fold != k
        pri = np.bincount(y[tr], minlength=3) / tr.sum()
        q = P[fold == k] * (pri / (1 / 3))[None]
        Q[fold == k] = q / q.sum(1, keepdims=True)
    return Q


out = {}
# ---- single-year tabular models, with and without the correction
for f in sorted(glob.glob(f"{WORK_ROOT}/oof_s2*.npy")):
    if "pooled" in f:
        continue  # handled below
    d = np.load(f, allow_pickle=True).item()
    tag = f.split("oof_")[1][:-4]  # feature-set name from the file name
    for m in ["LR", "RF", "XGB", "SVM"]:
        for corr in [False, True]:
            P = d[m]
            P = prior_correct(P, d["y"], d["fold"]) if corr else P
            e = evaluate(d["y"], P, d["fold"])
            p = e["pooled"]
            rows.append(
                dict(
                    features=tag,
                    model=m,
                    prior_corrected=corr,
                    **{
                        k: p[k]
                        for k in [
                            "OA",
                            "kappa",
                            "macroF1",
                            "F1_inf",
                            "IoU_inf",
                            "P_inf",
                            "R_inf",
                            "MCC_inf",
                            "AP_inf",
                            "AUC_inf",
                            "quantity_dis",
                            "allocation_dis",
                        ]
                    },
                    F1_inf_sd=e["fold_sd"]["F1_inf_sd"],
                    IoU_inf_sd=e["fold_sd"]["IoU_inf_sd"],
                )
            )
            out[f"{tag}|{m}|{corr}"] = e
# pooled ML (already prior-corrected in training script); 2023 rows only
for M in ["XGB", "RF"]:
    f = f"{WORK_ROOT}/oof_s2-s1_pooled_{M}.npy"
    if not os.path.exists(f):
        continue
    d = np.load(f, allow_pickle=True).item()
    s_ = d["epoch"] == 2023
    e = evaluate(d["y"][s_], d["P"][s_], d["fold"][s_])
    p = e["pooled"]
    rows.append(
        dict(
            features="s2-s1 pooled 2017-23",
            model=M,
            prior_corrected=True,
            **{
                k: p[k]
                for k in [
                    "OA",
                    "kappa",
                    "macroF1",
                    "F1_inf",
                    "IoU_inf",
                    "P_inf",
                    "R_inf",
                    "MCC_inf",
                    "AP_inf",
                    "AUC_inf",
                    "quantity_dis",
                    "allocation_dis",
                ]
            },
            F1_inf_sd=e["fold_sd"]["F1_inf_sd"],
            IoU_inf_sd=e["fold_sd"]["IoU_inf_sd"],
        )
    )
# U-Net
import rasterio

for f in sorted(glob.glob(f"{WORK_ROOT}/oof_unet_*.npy")):
    G = np.load(f)  # U-Net out-of-fold probabilities as a 3 x rows x cols grid
    tag = f.split("oof_")[1][:-4]
    d = np.load(f"{WORK_ROOT}/oof_s2.npy", allow_pickle=True).item()
    idx = d["idx"]  # score the U-Net on exactly the same cells as the tabular models
    P = G.reshape(3, -1)[:, idx].T
    ok = np.isfinite(P).all(1)
    for corr in [False, True]:
        Pc = prior_correct(P[ok], d["y"][ok], d["fold"][ok]) if corr else P[ok]
        # U-Net was trained with class weights (1,1,5) on natural prevalence: correction = divide by weights
        if corr:
            Pc = P[ok] / np.array([1, 1, 5.0])
            Pc = Pc / Pc.sum(1, keepdims=True)
        e = evaluate(d["y"][ok], Pc, d["fold"][ok])
        p = e["pooled"]
        rows.append(
            dict(
                features="s2+s1 10m",
                model=tag,
                prior_corrected=corr,
                **{
                    k: p[k]
                    for k in [
                        "OA",
                        "kappa",
                        "macroF1",
                        "F1_inf",
                        "IoU_inf",
                        "P_inf",
                        "R_inf",
                        "MCC_inf",
                        "AP_inf",
                        "AUC_inf",
                        "quantity_dis",
                        "allocation_dis",
                    ]
                },
                F1_inf_sd=e["fold_sd"]["F1_inf_sd"],
                IoU_inf_sd=e["fold_sd"]["IoU_inf_sd"],
                n=int(ok.sum()),
            )
        )
        out[f"{tag}|{corr}"] = e
t = pd.DataFrame(rows)
t.to_csv(f"{WORK_ROOT}/model_comparison.csv", index=False)
print(t.round(3).to_string())
json.dump(out, open(f"{WORK_ROOT}/model_comparison_full.json", "w"), default=float)
