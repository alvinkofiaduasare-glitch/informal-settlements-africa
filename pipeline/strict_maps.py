# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Final strict-informal maps: XGB second-stage model (no building morphology, so identical inputs every epoch)
refit on all visual-label rows, threshold = median of the CV-chosen thresholds. Writes strict_{e}.tif
(band1 p_strict, band2 class 0 non-built / 1 formal-other built / 2 strict informal / 255 nodata).

Stage: 12 (core informal settlement layer, first maps; superseded by strict_pooled.py). Accra.
Inputs:  strict_model.py (training table and learner), {WORK_ROOT}/strict_cv.json (CV thresholds).
Outputs: {WORK_ROOT}/strict_<year>.tif and strict_maps.json (threshold, areas, top features).
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, rasterio
import strict_model as S
from common import *

# Training table without the building-morphology features (they do not exist for 2026).
G, feats, D = S.build(False)
m = S.fit("XGB", D[feats].values, D.y.values, D.w.values)  # one model on all labelled rows
cvj = json.load(open(f"{WORK_ROOT}/strict_cv.json"))
t = float(np.median(cvj["XGB"]["thresholds"]))  # threshold = median of the 5 fold thresholds
areas = {}
with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_2023.tif") as r:
    prof = r.profile
    valid = np.isfinite(r.read(3))  # cells inside the mapped area
prof.update(count=2, dtype="float32", nodata=None)
for e in S.EP:
    p = m.predict_proba(G[e][feats].values)[:, 1].reshape(H100, W100)  # P(core informal) for every cell
    with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_{e}.tif") as r:
        Xb = r.read([1, 2, 3])
    Ub = np.load(f"{WORK_ROOT}/{S.UF[e]}.npy")
    Pb = (Xb + Ub) / 2
    # Core informal where p >= t; elsewhere the broad layer's choice between non-built (0) and formal (1).
    c = np.where(p >= t, 2, np.where(Pb[0] >= Pb[1], 0, 1)).astype("float32")
    c[~valid] = 255
    p[~valid] = np.nan
    with rasterio.open(f"{WORK_ROOT}/strict_{e}.tif", "w", **prof) as d:
        d.write(p.astype("float32"), 1)
        d.write(c, 2)
        d.set_band_description(1, "p_strict_informal")
        d.set_band_description(2, "class")
    broad = (Pb.argmax(0) == 2) & valid  # broad-layer (deprived fabric) cells
    areas[e] = dict(
        strict_km2=float((c == 2).sum() * 0.01),
        broad_ensemble_km2=float(broad.sum() * 0.01),
        strict_within_broad_share=float(
            ((c == 2) & broad).sum() / max((c == 2).sum(), 1)
        ),
    )
    print(e, areas[e], flush=True)
# The 12 most important features of the model.
imp = dict(
    sorted(zip(feats, m.feature_importances_.tolist()), key=lambda x: -x[1])[:12]
)
json.dump(
    dict(threshold=t, areas=areas, top_features=imp),
    open(f"{WORK_ROOT}/strict_maps.json", "w"),
    indent=1,
)
print("t", t)
print(imp)
