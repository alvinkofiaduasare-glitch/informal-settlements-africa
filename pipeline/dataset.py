# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Assemble the per-cell (100 m) feature table for an epoch."""

import sys, numpy as np, pandas as pd, rasterio
from common import *

S2TAG = {
    2017: "2017",
    2020: "2020",
    2023: "2023",
    2025: "2025",
    2026: "2026h",
    "2025q": "2025h",
    "2026q": "2026q",
}
BLOCK = 32  # 3.2 km spatial blocks (label autocorrelation ~0.1 at 3 km)


def read_stack(p):
    with rasterio.open(p) as r:
        return r.read(), list(r.descriptions)


def s1_100(epoch):
    p = f"{ROOT}/s1/s1_{epoch}.tif"
    if not os.path.exists(p):
        return None, []
    a, n = read_stack(p)
    a = a[:, : H100 * 5, : W100 * 5].reshape(a.shape[0], H100, 5, W100, 5)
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
    ]
    out = np.stack([m[n.index(k)] for k in keep] + [sd])
    names = [f"S1_{k}" for k in keep] + ["S1_VV_spatial_sd"]
    return out, names


def load(epoch, groups=("s2", "s1", "ctx"), s1_epoch=None):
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
    X = np.concatenate(arrs).reshape(len(names), -1).T
    X = np.where(np.isfinite(X), X, np.nan)
    df = pd.DataFrame(X, columns=names)
    rr, cc = np.divmod(np.arange(H100 * W100), W100)
    df["row"] = rr
    df["col"] = cc
    df["block"] = (rr // BLOCK) * 1000 + (cc // BLOCK)
    lp = f"{WORK}/ref_{epoch}.tif"
    if os.path.exists(lp):
        with rasterio.open(lp) as r:
            df["y"] = r.read(1).ravel().astype(int)
    else:
        df["y"] = 255
    return df


def fold_of(block, k=5, seed=42):
    ub = np.unique(block)
    rng = np.random.default_rng(seed)
    f = dict(zip(ub, rng.permutation(len(ub)) % k))
    return np.vectorize(f.get)(block)
