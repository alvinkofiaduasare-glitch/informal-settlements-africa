# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Temporal transfer: score each epoch's map against the stable-cell labels for 2017 and 2020 (and 2023 OOF),
and the consistency of the informal class between epochs."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, rasterio, pandas as pd
from common import *
from metrics import scores

rows = []
for pfx in sys.argv[1:]:
    for e in [2017, 2020]:
        with rasterio.open(f"{WORK_ROOT}/{pfx}_{e}.tif") as r:
            a = r.read()
        with rasterio.open(f"{WORK_ROOT}/ref_{e}.tif") as r:
            y = r.read(1)
        ok = (y != 255) & np.isfinite(a[2])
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
t.to_csv(f"{WORK_ROOT}/temporal_transfer.csv", mode="a", index=False)
