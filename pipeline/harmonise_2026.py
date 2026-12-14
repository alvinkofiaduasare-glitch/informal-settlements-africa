# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Composite-type harmonisation for 2026: the 2026 composite is a median of quarterly geomedians, while other epochs are
annual geomedians. For 2025 both exist, so per-feature quantile mappings (quarterly -> annual) are fitted on 2025
and applied to 2026 (and to 2025q as a check).
v2: mappings are fitted on land cells only (2025 annual MNDWI_mean<0). In coastal windows the open-water
population differs between quarterly and annual composites (glint, whitecaps) and, when pooled, shifts the
quantile ranks of land cells (Cape Town 2026 deprived area x4 with v1).

Stage: 3 (radiometric consistency through time), 100 m features.
Inputs:  {WORK}/feat_s2_2025.tif (annual), feat_s2_2025q.tif and feat_s2_2026q.tif (quarterly) from features_s2.py.
Outputs: {WORK}/feat_s2_2026h.tif (2026 features made comparable with annual composites; used as the 2026 epoch),
         {WORK}/feat_s2_2025h.tif (check: should match feat_s2_2025.tif), {WORK}/harmonise_2026.json.
Run:     CITY=accra python pipeline/harmonise_2026.py
"""

import sys, numpy as np, rasterio, json
from common import *


def rd(t):
    """Read a 100 m feature file: returns (array, band names, file profile)."""
    with rasterio.open(f"{WORK}/feat_s2_{t}.tif") as r:
        return r.read(), r.descriptions, r.profile


A, names, prof = rd("2025")  # 2025 from the annual composite (the target scale)
Q, _, _ = rd("2025q")  # 2025 from quarterly composites (same year, other composite type)
Z, _, _ = rd("2026q")  # 2026 from quarterly composites (to be corrected)
land = A[names.index("MNDWI_mean")] < 0  # land cells: water index below zero
qs = np.linspace(0.5, 99.5, 100)  # the 100 percentiles that define each mapping
info = {"land_frac": float(land.mean())}
out26 = np.empty_like(Z)
out25 = np.empty_like(Q)
for i, n in enumerate(names):  # one mapping per feature
    a = A[i][land & np.isfinite(A[i])]
    q = Q[i][land & np.isfinite(Q[i])]
    pa = np.percentile(a, qs)  # annual percentiles
    pq = np.percentile(q, qs)  # quarterly percentiles
    pq = np.maximum.accumulate(pq + np.arange(len(pq)) * 1e-9)  # make strictly increasing for interpolation
    # Quantile mapping: a value at the k-th quarterly percentile becomes the k-th annual percentile.
    out26[i] = np.interp(Z[i], pq, pa)
    out25[i] = np.interp(Q[i], pq, pa)
    out26[i][~np.isfinite(Z[i])] = np.nan  # keep no-data as no-data
    out25[i][~np.isfinite(Q[i])] = np.nan
    info[n] = float(np.nanmedian(A[i]) - np.nanmedian(Q[i]))  # size of the annual-vs-quarterly shift
for t, o in [("2026h", out26), ("2025h", out25)]:
    with rasterio.open(f"{WORK}/feat_s2_{t}.tif", "w", **prof) as d:
        d.write(o)
        [d.set_band_description(i + 1, n) for i, n in enumerate(names)]
json.dump(info, open(f"{WORK}/harmonise_2026.json", "w"), indent=1)
print("ok")
