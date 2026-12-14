# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Spatially blocked 5-fold CV of RF, XGBoost, SVM (+ logistic baseline) on the 2023 reference.
usage: ml_cv.py GROUPS (e.g. s2 | s2,s1 | s2,s1,ctx)

Stage: 6 (model comparison, tabular models). Accra 2023.
Inputs:  feature table from dataset.load(2023, GROUPS) and the 2023 reference labels.
Outputs: {WORK_ROOT}/cv_<GROUPS>.json (scores per model), oof_<GROUPS>.npy (out-of-fold probabilities),
         {WORK_ROOT}/models/<GROUPS>_RF|XGB_fold<k>.joblib (fold models).
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, time, numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from dataset import *
from metrics import *

groups = tuple(sys.argv[1].split(","))  # feature sets to use
tag = "-".join(groups)  # name used in output files, e.g. s2-s1
df = load(2023, groups)
feats = [c for c in df.columns if c[:3] in ("S2_", "S1_", "CTX")]  # feature columns
df["fold"] = fold_of(df.block.values)
lab = df[(df.y != 255) & df[feats].notna().all(1)].copy()  # labelled cells with complete features
print(tag, len(feats), "features", lab.y.value_counts().to_dict(), flush=True)


def sample(tr, n_per=12000, seed=0):
    """Class-balanced training sample: at most n_per cells of each class."""
    return pd.concat(
        [g.sample(min(len(g), n_per), random_state=seed) for _, g in tr.groupby("y")]
    )


# The four tabular classifiers compared, with their settings.
MODELS = {
    "LR": lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"),
    ),  # linear baseline
    "RF": lambda: RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=4,
        random_state=0,
    ),  # random forest
    "XGB": lambda: XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.7,
        tree_method="hist",
        n_jobs=4,
        random_state=0,
    ),  # gradient-boosted trees
    "SVM": lambda: make_pipeline(
        StandardScaler(),
        SVC(
            C=10,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=0,
        ),
    ),  # support vector machine, RBF kernel
}
res = {}
oof = {m: np.full((len(lab), 3), np.nan, "float32") for m in MODELS}  # out-of-fold probabilities
for k in range(5):  # each fold in turn is the test set
    tr = lab[lab.fold != k]
    te = lab.fold == k
    for name, mk in MODELS.items():
        s = sample(tr, 6000 if name == "SVM" else 12000, seed=k)  # SVM is slow, so a smaller sample
        w = None
        if name == "XGB":
            # XGBoost has no class_weight option: weight each cell by 1 / (share of its class).
            cw = len(s) / (3 * s.y.value_counts())
            w = s.y.map(cw).values
        t = time.time()
        m = mk()
        m.fit(s[feats], s.y, **({"sample_weight": w} if w is not None else {}))
        oof[name][te.values] = m.predict_proba(lab.loc[te, feats])
        print(k, name, f"{time.time() - t:.0f}s", flush=True)
        if name in ("RF", "XGB"):
            joblib.dump(m, f"{WORK_ROOT}/models/{tag}_{name}_fold{k}.joblib")
out = {}
for name in MODELS:
    out[name] = evaluate(lab.y.values, oof[name], lab.fold.values)
    print(
        name,
        {
            k: round(v, 3)
            for k, v in out[name]["pooled"].items()
            if not isinstance(v, (list, dict))
        },
        flush=True,
    )
json.dump(out, open(f"{WORK_ROOT}/cv_{tag}.json", "w"), indent=1, default=float)
# Save the out-of-fold probabilities with the cell index, labels and folds (used by eval_oof.py).
np.save(
    f"{WORK_ROOT}/oof_{tag}.npy",
    {m: oof[m] for m in oof}
    | {"idx": lab.index.values, "y": lab.y.values, "fold": lab.fold.values},
    allow_pickle=True,
)
