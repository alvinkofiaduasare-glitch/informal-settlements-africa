# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Composite-type harmonisation for 2026: the 2026 composite is a median of quarterly geomedians, while other epochs are
annual geomedians. For 2025 both exist, so per-feature quantile mappings (quarterly -> annual) are fitted on 2025
and applied to 2026 (and to 2025q as a check).
v2: mappings are fitted on land cells only (2025 annual MNDWI_mean<0). In coastal windows the open-water
population differs between quarterly and annual composites (glint, whitecaps) and, when pooled, shifts the
quantile ranks of land cells (Cape Town 2026 deprived area x4 with v1)."""

import sys, numpy as np, rasterio, json
from common import *


def rd(t):
    with rasterio.open(f"{WORK}/feat_s2_{t}.tif") as r:
        return r.read(), r.descriptions, r.profile


A, names, prof = rd("2025")
Q, _, _ = rd("2025q")
Z, _, _ = rd("2026q")
land = A[names.index("MNDWI_mean")] < 0
qs = np.linspace(0.5, 99.5, 100)
info = {"land_frac": float(land.mean())}
out26 = np.empty_like(Z)
out25 = np.empty_like(Q)
for i, n in enumerate(names):
    a = A[i][land & np.isfinite(A[i])]
    q = Q[i][land & np.isfinite(Q[i])]
    pa = np.percentile(a, qs)
    pq = np.percentile(q, qs)
    pq = np.maximum.accumulate(pq + np.arange(len(pq)) * 1e-9)
    out26[i] = np.interp(Z[i], pq, pa)
    out25[i] = np.interp(Q[i], pq, pa)
    out26[i][~np.isfinite(Z[i])] = np.nan
    out25[i][~np.isfinite(Q[i])] = np.nan
    info[n] = float(np.nanmedian(A[i]) - np.nanmedian(Q[i]))
for t, o in [("2026h", out26), ("2025h", out25)]:
    with rasterio.open(f"{WORK}/feat_s2_{t}.tif", "w", **prof) as d:
        d.write(o)
        [d.set_band_description(i + 1, n) for i, n in enumerate(names)]
json.dump(info, open(f"{WORK}/harmonise_2026.json", "w"), indent=1)
print("ok")
