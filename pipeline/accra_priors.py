# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Save the prior-shift ratio of the pooled Accra XGBoost (as computed in predict_ml.py) for use in other cities.

Stage: 6 (models, helper).
Why:     the XGBoost is trained on a class-balanced sample (at most 8,000 cells per class), so its raw
         probabilities over-predict rare classes. The ratio "true class share / training class share"
         rescales them back (prior-shift correction, Saerens et al. 2002).
Inputs:  the 2017, 2020 and 2023 reference labels through dataset.load().
Outputs: {WORK_ROOT}/models/xgb_pooled_prior_ratio.json, read by predict_transfer.py.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np
from dataset import *

ys = []
for e in [2017, 2020, 2023]:  # the three training years
    d = load(e, ("s2", "s1"))
    ys.append(d.y[d.y != 255].values)  # labelled cells only
yy = np.concatenate(ys)
pri = np.bincount(yy, minlength=3) / len(yy)  # true share of each class
cnt = np.zeros(3)
for y_ in ys:
    for c in range(3):
        # Cells per class actually used in training: 4 of 5 folds (x 0.8), capped at 8,000 per class and year.
        cnt[c] += min((y_ == c).sum() * 0.8, 8000)
ratio = pri / (cnt / cnt.sum())  # multiply raw probabilities by this, then renormalise
json.dump(
    {"ratio": ratio.tolist()},
    open(f"{WORK_ROOT}/models/xgb_pooled_prior_ratio.json", "w"),
)
print(ratio)
