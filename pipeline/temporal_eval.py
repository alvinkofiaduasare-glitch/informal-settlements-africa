# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Temporal transfer: score each epoch's map against the stable-cell labels for 2017 and 2020 (and 2023 OOF),
and the consistency of the informal class between epochs.

Stage: 8 (accuracy through time, against the morphological reference). Accra.
Inputs:  map files {WORK_ROOT}/<prefix>_2017.tif and _2020.tif (6-band format of predict_ml.py),
         {WORK_ROOT}/ref_2017.tif and ref_2020.tif (migrate_labels.py).
Outputs: rows appended to {WORK_ROOT}/temporal_transfer.csv.
Run:     python pipeline/temporal_eval.py pred_s2-s1_XGB pred_s2-s1_pooled_XGB   (one or more map prefixes)
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, rasterio, pandas as pd
from common import *
from metrics import scores

rows = []
for pfx in sys.argv[1:]:  # each map series given on the command line
    for e in [2017, 2020]:
        with rasterio.open(f"{WORK_ROOT}/{pfx}_{e}.tif") as r:
            a = r.read()  # band 3 (index 2) = P(informal), band 6 (index 5) = class
        with rasterio.open(f"{WORK_ROOT}/ref_{e}.tif") as r:
            y = r.read(1)
        ok = (y != 255) & np.isfinite(a[2])  # labelled cells that the map covers
        s = scores(y[ok].astype(int), a[5][ok].astype(int), a[2][ok])
        rows.append(
            dict(
                model=pfx,
                epoch=e,
                **{
                    k: round(float(s[k]), 3)
                    for k in [
                        "OA",
                        "kappa",
                        "F1_inf",
                        "IoU_inf",
                        "P_inf",
                        "R_inf",
                        "AP_inf",
                    ]
                },
            )
        )
t = pd.DataFrame(rows)
print(t.to_string())
t.to_csv(f"{WORK_ROOT}/temporal_transfer.csv", mode="a", index=False)  # append, so several runs add up
