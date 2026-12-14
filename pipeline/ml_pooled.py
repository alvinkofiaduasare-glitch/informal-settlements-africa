# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Temporally pooled training: 2017+2020+2023 labelled cells (stable-cell label migration), same 3.2 km spatial
blocks across years (a block is in the same fold in every year, so no location leaks between years).
OOF evaluation per year; fold models saved for mapping.  usage: ml_pooled.py GROUPS MODEL

Stage: 6 (models). This produces the chosen tabular model (XGB on s2,s1).
Inputs:  dataset.load() for 2017, 2020, 2023.
Outputs: {WORK_ROOT}/models/<GROUPS>_pooled_<MODEL>_fold<k>.joblib (the 5 fold models used for mapping),
         {WORK_ROOT}/cv_<GROUPS>_pooled_<MODEL>.json (scores per year), oof_<GROUPS>_pooled_<MODEL>.npy.
Run:     CITY=accra python pipeline/ml_pooled.py s2,s1 XGB
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from dataset import *
from metrics import evaluate

groups = tuple(sys.argv[1].split(","))  # feature sets, e.g. s2,s1
M = sys.argv[2]  # XGB or RF
tag = "-".join(groups) + "_pooled"
# Stack the three training years into one table.
D = []
for e in [2017, 2020, 2023]:
    d = load(e, groups)
    d["epoch"] = e
    D.append(d)
df = pd.concat(D, ignore_index=True)
feats = [c for c in df.columns if c[:3] in ("S2_", "S1_", "CTX")]
df["fold"] = fold_of(df.block.values)  # same block -> same fold in every year
lab = df[(df.y != 255) & df[feats].notna().all(axis=1)].copy()
print(lab.groupby("epoch").y.value_counts().unstack(), flush=True)
oof = np.full((len(lab), 3), np.nan, "float32")
for k in range(5):
    tr = lab[lab.fold != k]
    te = (lab.fold == k).values
    # Balanced sample: up to 8,000 cells per class and per year.
    s = pd.concat(
        [
            g.sample(min(len(g), 8000), random_state=k)
            for _, g in tr.groupby(["epoch", "y"])
        ]
    )
    if M == "XGB":
        cw = len(s) / (3 * s.y.value_counts())  # weight = 1 / class share
        m = XGBClassifier(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.7,
            tree_method="hist",
            n_jobs=4,
            random_state=0,
        )
        m.fit(s[feats], s.y, sample_weight=s.y.map(cw).values)
    else:
        m = RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=4,
            random_state=0,
        ).fit(s[feats], s.y)
    P = m.predict_proba(lab.loc[te, feats])
    # Prior-shift correction: rescale by (true class share / sample class share), then renormalise.
    pri = np.bincount(tr.y, minlength=3) / len(tr)
    sp = np.bincount(s.y, minlength=3) / len(s)
    P = P * (pri / sp)
    oof[te] = P / P.sum(1, keepdims=True)
    joblib.dump(m, f"{WORK_ROOT}/models/{tag}_{M}_fold{k}.joblib")
    print("fold", k, flush=True)
# Scores for each year separately.
res = {}
for e in [2017, 2020, 2023]:
    s = (lab.epoch == e).values
    r = evaluate(lab.y.values[s], oof[s], lab.fold.values[s])
    res[e] = r
    print(
        e,
        {
            k: round(float(v), 3)
            for k, v in r["pooled"].items()
            if k in ["OA", "kappa", "F1_inf", "IoU_inf", "P_inf", "R_inf", "AP_inf"]
        },
        flush=True,
    )
json.dump(res, open(f"{WORK_ROOT}/cv_{tag}_{M}.json", "w"), default=float, indent=1)
np.save(
    f"{WORK_ROOT}/oof_{tag}_{M}.npy",
    {
        "P": oof,
        "y": lab.y.values,
        "fold": lab.fold.values,
        "epoch": lab.epoch.values,
        "idx": lab.index.values,
    },
    allow_pickle=True,
)
