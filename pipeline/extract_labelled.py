# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Feature rows (S2+S1 + zero-shot XGB/U-Net probabilities) at the interpreter-labelled cells of one city (CITY env).

Stage: 16 (transfer test: training/scoring table for the labelled cells of one city).
Inputs:  {MULTI_DIR}/<city>/validation/analyst_only/validation_key.csv, the city's features, zero-shot
         XGBoost and U-Net probabilities.
Outputs: {WORK_ROOT}/transfer/feat_<city>.parquet: one row per labelled cell and epoch, with the stratum and N_h.
Used by: transfer_adapt.py and pooled_informal.py.
Run:     CITY=kumasi python pipeline/extract_labelled.py
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, numpy as np, pandas as pd, rasterio
from dataset import *

PF = f"{MULTI_DIR}"
K = pd.read_csv(f"{PF}/{CITY}/validation/analyst_only/validation_key.csv")
idx = K.grid_row.values * W100 + K.grid_col.values  # grid index of each labelled cell
UT = {2017: "2017", 2020: "2020", 2023: "2023", 2026: "2026h"}
out = []
for e in [2017, 2020, 2023, 2026]:
    df = load(e, ("s2", "s1"), s1_epoch=e).iloc[idx].reset_index(drop=True)  # features of the labelled cells only
    with rasterio.open(f"{WORK}/pred_xgb_{e}.tif") as r:
        X = r.read([1, 2, 3]).reshape(3, -1)[:, idx]
    U = np.load(f"{WORK}/pred_unetgpu_{UT[e]}.npy", mmap_mode="r").reshape(3, -1)[
        :, idx
    ]
    for i, n in enumerate(["nonbuilt", "formal", "informal"]):
        df[f"P_xgb_{n}"] = X[i]
        df[f"P_unet_{n}"] = U[i]
    df["cell_id"] = K.cell_id.values
    df["epoch"] = e
    df["stratum_id"] = K.stratum_id.values
    df["N_h"] = K.N_h.values
    df["city"] = CITY
    out.append(df)
pd.concat(out).to_parquet(f"{WORK_ROOT}/transfer/feat_{CITY}.parquet")
print(CITY, len(out[0]))
