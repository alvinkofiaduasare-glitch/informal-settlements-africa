# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Multi-evidence 'silver-standard' reference for 2023 at 100 m.
Step 1: morphological indicators (Google Open Buildings v3, Google temporal height, Overture roads, IDEAMAPS road access).
Step 2: logistic model separating literature-documented informal vs planned neighbourhoods (anchors), evaluated with
        leave-one-neighbourhood-out CV, gives a morphological informality probability (MIP) for every built cell.
Step 3: classes: 0 non-built (no/negligible buildings), 1 formal/other built (MIP<=0.35), 2 informal (MIP>=0.65), 255 ambiguous.

Stage: 4 (morphological reference, step 3 of 3). Accra.
Inputs:  {WORK_ROOT}/morph_2023.parquet (morphology.py), anchors100.npy / anchor_id100.npy (anchors.py),
         {ROOT}/obt/obt100_2023.tif (building height and data coverage).
Outputs: {WORK_ROOT}/ref_2023.tif (band 1 class, band 2 MIP), reference_2023.json (AUC, coefficients, anchor scores).
Next:    migrate_labels.py (2017, 2020 labels), ref_full.py (version without the ambiguous class).
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, pandas as pd, rasterio
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from common import *

# ---- Step 1: assemble the indicators for each 100 m cell
m = pd.read_parquet(f"{WORK_ROOT}/morph_2023.parquet").reset_index()
with rasterio.open(f"{ROOT}/obt/obt100_2023.tif") as r:
    o = r.read()
m["height"] = o[2][m.row, m["col"]]  # mean building height from the temporal product
m["built_frac"] = m.built_frac.clip(0, 1)
m["rad_high"] = (m.rad_ideamaps == 2).astype(float)  # IDEAMAPS: high road-access deprivation
m["rad_med"] = (m.rad_ideamaps == 1).astype(float)  # IDEAMAPS: medium road-access deprivation
m["log_n"] = np.log1p(m.n_bldg.fillna(0))  # log transforms make skewed counts and sizes better behaved
m["log_med_area"] = np.log(m.med_area)
m["log_nn"] = np.log(m.nn_mean)
m["road_dens"] = m.len_motorable.fillna(0)  # metres of motorable road in the cell
m["path_dens"] = m.len_path.fillna(0)  # metres of footpath/track
m["height"] = m.height.fillna(m.height.median())
# The 13 indicators used by the reference model.
X = [
    "log_n",
    "built_frac",
    "log_med_area",
    "p_small",
    "cv_area",
    "log_nn",
    "orient_disorder",
    "droad_mean",
    "road_dens",
    "path_dens",
    "rad_high",
    "rad_med",
    "height",
]
anc = np.load(f"{WORK_ROOT}/anchors100.npy")
aid = np.load(f"{WORK_ROOT}/anchor_id100.npy")
m["anc"] = anc[m.row, m["col"]]  # anchor class of the cell
m["aid"] = aid[m.row, m["col"]]  # anchor number of the cell
built = (m.n_bldg >= 3) & (m.built_frac >= 0.02)  # a cell counts as built with >= 3 buildings and >= 2 % cover
# ---- Step 2: train on built cells inside anchor neighbourhoods
tr = m[built & (m.anc > 0)].dropna(subset=X).copy()
tr["y"] = (tr.anc == 2).astype(int)  # 1 = informal anchor, 0 = formal anchor
# leave-one-neighbourhood-out CV
# Each neighbourhood is predicted by a model that never saw it, so the AUC is not inflated by
# neighbouring cells of the same place.
pred = np.zeros(len(tr))
for g in tr.aid.unique():
    te = tr.aid == g
    mdl = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced"),
    ).fit(tr.loc[~te, X], tr.loc[~te, "y"])
    pred[te.values] = mdl.predict_proba(tr.loc[te, X])[:, 1]
auc = roc_auc_score(tr.y, pred)
ids = pd.read_csv(f"{WORK_ROOT}/anchor_ids.csv", index_col=0)
tr["p"] = pred
# Per-neighbourhood summary: mean probability and the share of cells called informal / formal.
nbs = tr.groupby("aid").agg(
    p=("p", "mean"),
    share_inf=("p", lambda v: (v >= 0.65).mean()),
    share_form=("p", lambda v: (v <= 0.35).mean()),
    n=("p", "size"),
)
nbs["name"] = ids.nb.values[nbs.index - 1]
nbs["cls"] = ids.cls.values[nbs.index - 1]
print("LONO AUC", round(auc, 3))
print(nbs.sort_values("p").round(2).to_string())
# Final model on all anchor cells, applied to every built cell of the city.
mdl = make_pipeline(
    StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
).fit(tr[X], tr.y)
coef = dict(zip(X, mdl[-1].coef_[0].round(3)))  # standardised coefficients (direction and weight of each indicator)
print(coef)
m["mip"] = np.nan
ok = built & m[X].notna().all(1)
m.loc[ok, "mip"] = mdl.predict_proba(m.loc[ok, X])[:, 1]  # morphological informality probability
# ---- Step 3: turn the probability into reference classes
lab = np.zeros((H100, W100), "uint8")  # default non-built
mip = np.full((H100, W100), np.nan, "float32")
mip[m.row, m["col"]] = m.mip
cls = np.where(m.mip >= 0.65, 2, np.where(m.mip <= 0.35, 1, 255))  # 0.35-0.65 is too uncertain: 255 = ignore
cls = np.where(built, cls, np.where(m.n_bldg.fillna(0) >= 1, 255, 0))  # 1-2 buildings: ignore; none: non-built
lab[m.row, m["col"]] = cls
# outside valid building-data coverage -> ignore
lab[o[4] < 0.9] = 255
json.dump(
    {
        "lono_auc": auc,
        "coef": {k: float(v) for k, v in coef.items()},
        "counts": {int(k): int(v) for k, v in zip(*np.unique(lab, return_counts=True))},
        "anchors": nbs.round(3).to_dict(orient="records"),
    },
    open(f"{WORK_ROOT}/reference_2023.json", "w"),
    indent=1,
)
prof = dict(
    driver="GTiff",
    width=W100,
    height=H100,
    count=2,
    dtype="float32",
    crs=CRS,
    transform=TRANSFORM100,
    compress="deflate",
)
with rasterio.open(f"{WORK_ROOT}/ref_2023.tif", "w", **prof) as d:
    d.write(np.stack([lab.astype("float32"), mip]))
u, c = np.unique(lab, return_counts=True)
print(dict(zip(u, c)))
