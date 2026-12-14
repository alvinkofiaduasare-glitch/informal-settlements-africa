# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""10 m version of harmonise_2026.py for the U-Net input stacks: per-channel quantile mapping
(quarterly -> annual composite) fitted on 2025 (stack10_2025q vs stack10_2025), applied to 2026q and 2025q.
Only the 13 Sentinel-2 channels are mapped; the 2 Sentinel-1 channels come from the same S1 data in all three stacks.
v2: fitted on land cells only (100 m 2025 annual MNDWI_mean<0, repeated to 10 m); see harmonise_2026.py.

Stage: 3 (radiometric consistency through time), 10 m U-Net inputs.
Inputs:  {WORK}/stack10_2025.npy, stack10_2025q.npy, stack10_2026q.npy (from stack10.py), feat_s2_2025.tif.
Outputs: {WORK}/stack10_2026h.npy (used as the 2026 U-Net input), stack10_2025h.npy (check), harmonise_10m.json.
Run:     CITY=accra python pipeline/harmonise_10m.py
"""

import rasterio
import sys, numpy as np, json
from common import WORK

W = WORK + "/"
# Memory-mapped reading: the stacks are several GB, so only the parts needed are loaded.
A = np.load(W + "stack10_2025.npy", mmap_mode="r")  # 2025 annual (target scale)
Q = np.load(W + "stack10_2025q.npy", mmap_mode="r")  # 2025 quarterly
with rasterio.open(W + "feat_s2_2025.tif") as r:
    land = r.read(r.descriptions.index("MNDWI_mean") + 1) < 0  # 100 m land mask
# Repeat the 100 m mask to 10 m, then take every 4th pixel in both directions (a 1-in-16 sample is enough to fit).
L = np.repeat(np.repeat(land, 10, 0), 10, 1)[: A.shape[1], : A.shape[2]][
    ::4, ::4
].ravel()
qs = np.linspace(0.1, 99.9, 500)  # 500 percentiles per channel (finer than the 100 m version)
maps = {}
info = {"land_frac": float(L.mean())}
for c in range(13):  # the 13 Sentinel-2 channels; channels 13 and 14 (Sentinel-1) are left as they are
    a = np.asarray(A[c, ::4, ::4], "float32").ravel()[L]
    q = np.asarray(Q[c, ::4, ::4], "float32").ravel()[L]
    a = a[np.isfinite(a)]
    q = q[np.isfinite(q)]
    pa = np.percentile(a, qs)
    pq = np.percentile(q, qs)
    pq = np.maximum.accumulate(pq + np.arange(len(pq)) * 1e-7)  # strictly increasing for interpolation
    maps[c] = (pq, pa)
    info[c] = {
        "median_annual": float(np.median(a)),
        "median_quarterly": float(np.median(q)),
    }
# Apply the mappings to the 2026 and 2025 quarterly stacks, 1000 rows at a time to limit memory.
for src, dst in [
    ("stack10_2026q", "stack10_2026h"),
    ("stack10_2025q", "stack10_2025h"),
]:
    S = np.load(W + src + ".npy", mmap_mode="r")
    O = np.lib.format.open_memmap(
        W + dst + ".npy", mode="w+", dtype="float16", shape=S.shape
    )  # output written straight to disk
    for r0 in range(0, S.shape[1], 1000):
        x = np.asarray(S[:, r0 : r0 + 1000], "float32")
        for c in range(13):
            v = x[c]
            m = np.isfinite(v)
            v[m] = np.interp(v[m], *maps[c])  # quarterly value -> annual-equivalent value
            x[c] = v
        O[:, r0 : r0 + 1000] = x.astype("float16")
    O.flush()
    print(dst, "done", flush=True)
json.dump(info, open(W + "harmonise_10m.json", "w"), indent=1)
