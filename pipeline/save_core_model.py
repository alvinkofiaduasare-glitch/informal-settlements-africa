# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Save the final core-informal model (refit of strict_pooled.py on all rows). Final strict-informal model: pool round-1 (1,100 cells) and round-2 (730 cells) visual labels, 5-fold spatial-block CV
(same 3.2 km blocks/folds), nested threshold choice, scored separately on each round with its own stratified design.
Then refit on everything and write strict_final_{e}.tif. Areas are combined across rounds by inverse-variance weighting.

Stage: 12 (save the final core informal model). Accra.
Refits the strict_pooled.py model on all rows of both rounds (with context features) and saves it.
Inputs:  {WORK_ROOT}/strict_final.json (threshold from strict_pooled.py).
Outputs: {WORK_ROOT}/models/core_informal_final.joblib (model, feature list, threshold).
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, io, contextlib, json, numpy as np, pandas as pd, rasterio

# Importing the validation scripts runs them; their printed output is hidden here.
with contextlib.redirect_stdout(io.StringIO()):
    import strict_model as S, validate_visual as V1, validate_round2 as V2
from common import *
from dataset import BLOCK

G, feats, _ = S.build(False)
ub = np.unique(
    np.arange(H100 * W100) // W100 // BLOCK * 1000
    + np.arange(H100 * W100) % W100 // BLOCK
)
fmap = dict(zip(ub, np.random.default_rng(42).permutation(len(ub)) % 5))


def rows(V, rnd):
    # Training rows of one validation round (see strict_pooled.py).
    r_, c_ = V.key.grid_row.values, V.key.grid_col.values
    cell = r_ * W100 + c_
    w = (
        np.array([V.Nh[h] / V.nh[h] for h in V.st]) / V.N
    )  # inclusion-weight per cell, normalised to the design
    fold = np.array([fmap[(r // BLOCK) * 1000 + c // BLOCK] for r, c in zip(r_, c_)])
    out = []
    for e in S.EP:
        F = G[e].iloc[cell][feats].values
        for i in ["KO", "YB"]:
            lab = V.lab(i, e)
            for j in range(len(cell)):
                if np.isfinite(lab[j]):
                    out.append(
                        (
                            rnd,
                            j,
                            e,
                            i,
                            int(lab[j] == 2),
                            w[j] / 2 * 1000,
                            fold[j],
                            *F[j],
                        )
                    )
    return out


D = pd.DataFrame(
    rows(V1, 1) + rows(V2, 2),
    columns=["round", "j", "epoch", "interp", "y", "w", "fold"] + feats,
)
X, y, w = D[feats].values, D.y.values, D.w.values
import joblib

t = json.load(open(f"{WORK_ROOT}/strict_final.json"))["t"]  # use the threshold already chosen by strict_pooled.py
m = S.fit("XGB", X, y, w)
joblib.dump(
    dict(model=m, feats=feats, threshold=t),
    f"{WORK_ROOT}/models/core_informal_final.joblib",
)
print("saved", len(D), t, feats[-4:])
