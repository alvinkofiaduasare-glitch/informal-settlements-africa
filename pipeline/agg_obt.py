# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Aggregate temporal building layers (10 m) to 100 m cells: count, built fraction, mean height, mean size.

Stage: 2 (ancillary data: building change over time).
Inputs:  {ROOT}/obt/obt_<year>.tif from get_obt.py or get_obt_city.py.
Outputs: {ROOT}/obt/obt100_<year>.tif, 100 m, 5 bands: count, built_frac, height, mean_size, valid.
Used by: reference.py (building morphology over time) and harmonisation (stable built cells).
"""

import sys, numpy as np, rasterio
from common import *


def blocks(a, f=10):
    """Reshape a 10 m array so that each 10 x 10 block (one 100 m cell) can be summed or averaged."""
    h, w = a.shape[0] // f * f, a.shape[1] // f * f  # drop any partial block at the edges
    return a[:h, :w].reshape(h // f, f, w // f, f)


for y in [2017, 2020, 2023]:
    if not os.path.exists(f"{ROOT}/obt/obt_{y}.tif"):
        continue  # year not downloaded for this city
    with rasterio.open(f"{ROOT}/obt/obt_{y}.tif") as r:
        a = r.read()
    cnt = np.nansum(blocks(a[0]), axis=(1, 3))  # buildings per 100 m cell
    bf = np.nanmean(blocks(a[1]), axis=(1, 3))  # share of the cell covered by buildings (0 to 1)
    # Mean building height = sum(height x mask) / sum(mask).
    hm = np.nansum(blocks(a[2]), axis=(1, 3)) / np.maximum(
        np.nansum(blocks(a[1]), axis=(1, 3)), 1e-6
    )
    valid = np.mean(~np.isnan(blocks(a[1])), axis=(1, 3))  # share of the cell with data
    # Mean building footprint in m2 = built area (bf x 10,000 m2) / building count.
    size = np.where(cnt > 0.5, bf * 1e4 / np.maximum(cnt, 1e-6), np.nan)
    hm[bf < 0.005] = np.nan  # height is meaningless where almost nothing is built
    st = np.stack([cnt, bf, hm, size, valid]).astype("float32")
    prof = dict(
        driver="GTiff",
        width=W100,
        height=H100,
        count=5,
        dtype="float32",
        crs=CRS,
        transform=TRANSFORM100,
        compress="deflate",
        nodata=np.nan,
    )
    with rasterio.open(f"{ROOT}/obt/obt100_{y}.tif", "w", **prof) as d:
        d.write(st)
        [
            d.set_band_description(i + 1, n)
            for i, n in enumerate(
                ["count", "built_frac", "height", "mean_size", "valid"]
            )
        ]
    # Short summary for a sanity check: total buildings, built-up km2, typical size and height.
    print(
        y,
        "bldgs %.0f" % np.nansum(cnt),
        "built km2 %.1f" % (np.nansum(bf) * 0.01),
        "median size %.0f" % np.nanmedian(size[cnt > 5]),
        "median h %.1f" % np.nanmedian(hm),
    )
