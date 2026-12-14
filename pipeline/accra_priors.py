# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Save the prior-shift ratio of the pooled Accra XGBoost (as computed in predict_ml.py) for use in other cities."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np
from dataset import *

ys = []
for e in [2017, 2020, 2023]:
    d = load(e, ("s2", "s1"))
    ys.append(d.y[d.y != 255].values)
yy = np.concatenate(ys)
pri = np.bincount(yy, minlength=3) / len(yy)
cnt = np.zeros(3)
for y_ in ys:
    for c in range(3):
        cnt[c] += min((y_ == c).sum() * 0.8, 8000)
ratio = pri / (cnt / cnt.sum())
json.dump(
    {"ratio": ratio.tolist()},
    open(f"{WORK_ROOT}/models/xgb_pooled_prior_ratio.json", "w"),
)
print(ratio)
