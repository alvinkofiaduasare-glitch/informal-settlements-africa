# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Assemble the per-cell (100 m) feature table for an epoch.

Stage: 6 (models, helper). Imported by the model scripts with `from dataset import *`.
load(epoch, groups) returns one row per 100 m cell with:
    S2_*   Sentinel-2 features (features_s2.py; 2026 uses the harmonised file feat_s2_2026h.tif)
    S1_*   Sentinel-1 features averaged from 20 m to 100 m
    CTX_*  context features (context.py), only if "ctx" is in groups
    row, col   position in the 100 m grid
    block      3.2 km spatial block, used to build cross-validation folds
    y          reference class (0 non-built, 1 formal/other, 2 informal, 255 unknown)
fold_of(block) assigns each block to one of 5 folds.
"""

import sys, numpy as np, pandas as pd, rasterio
from common import *

# Which Sentinel-2 feature file to use for each epoch name.
S2TAG = {
    2017: "2017",
    2020: "2020",
    2023: "2023",
    2025: "2025",
    2026: "2026h",  # 2026 = quarterly composites harmonised to annual
    "2025q": "2025h",
    "2026q": "2026q",  # unharmonised, kept for checks
}
BLOCK = 32  # 3.2 km spatial blocks (label autocorrelation ~0.1 at 3 km)


def read_stack(p):
    """Read every band of a GeoTIFF; returns (array, band names)."""
    with rasterio.open(p) as r:
        return r.read(), list(r.descriptions)


def s1_100(epoch):
    """Sentinel-1 features at 100 m: the mean of the 5 x 5 pixels of 20 m in each cell,
    plus the spatial standard deviation of VV inside the cell. Returns (None, []) if the file is missing."""
    p = f"{ROOT}/s1/s1_{epoch}.tif"
    if not os.path.exists(p):
        return None, []
    a, n = read_stack(p)
    a = a[:, : H100 * 5, : W100 * 5].reshape(a.shape[0], H100, 5, W100, 5)  # 5 x 5 blocks of 20 m
    m = np.nanmean(a, (2, 4))
    sd = np.nanstd(a[n.index("VV_med")], (1, 3))
    keep = [
        "VV_med",
        "VH_med",
        "VV_std",
        "VH_std",
        "VV_p90p10",
        "VH_p90p10",
        "VVminusVH",
    ]  # the number-of-dates band N is left out
    out = np.stack([m[n.index(k)] for k in keep] + [sd])
    names = [f"S1_{k}" for k in keep] + ["S1_VV_spatial_sd"]
    return out, names


def load(epoch, groups=("s2", "s1", "ctx"), s1_epoch=None):
    """Feature table of one epoch (one row per 100 m cell). `groups` picks the feature sets;
    `s1_epoch` lets a run use the radar of another year."""
    arrs = []
    names = []
    if "s2" in groups:
        a, n = read_stack(f"{WORK}/feat_s2_{S2TAG[epoch]}.tif")
        arrs.append(a)
        names += ["S2_" + x for x in n]
    if "s1" in groups:
        a, n = s1_100(s1_epoch or epoch)
        if a is None:
            raise FileNotFoundError(f"s1 {epoch}")
        arrs.append(a)
        names += n
    if "ctx" in groups:
        a, n = read_stack(f"{WORK}/context.tif")
        arrs.append(a)
        names += ["CTX_" + x for x in n]
    X = np.concatenate(arrs).reshape(len(names), -1).T  # (bands, rows, cols) -> (cells, features)
    X = np.where(np.isfinite(X), X, np.nan)  # infinities become missing values
    df = pd.DataFrame(X, columns=names)
    rr, cc = np.divmod(np.arange(H100 * W100), W100)  # row and column of each cell
    df["row"] = rr
    df["col"] = cc
    df["block"] = (rr // BLOCK) * 1000 + (cc // BLOCK)  # block id = block row x 1000 + block column
    lp = f"{WORK}/ref_{epoch}.tif"
    if os.path.exists(lp):
        with rasterio.open(lp) as r:
            df["y"] = r.read(1).ravel().astype(int)  # reference label (band 1)
    else:
        df["y"] = 255  # no reference for this epoch
    return df


def fold_of(block, k=5, seed=42):
    """Assign each spatial block at random to one of k folds (fixed seed, so folds are the same in every
    script and every year). All cells of a block share a fold, so test cells are never next to training cells."""
    ub = np.unique(block)
    rng = np.random.default_rng(seed)
    f = dict(zip(ub, rng.permutation(len(ub)) % k))
    return np.vectorize(f.get)(block)
