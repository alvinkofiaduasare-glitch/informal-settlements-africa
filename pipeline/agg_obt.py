# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Aggregate temporal building layers (10 m) to 100 m cells: count, built fraction, mean height, mean size."""

import sys, numpy as np, rasterio
from common import *


def blocks(a, f=10):
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:h, :w].reshape(h // f, f, w // f, f)


for y in [2017, 2020, 2023]:
    if not os.path.exists(f"{ROOT}/obt/obt_{y}.tif"):
        continue
    with rasterio.open(f"{ROOT}/obt/obt_{y}.tif") as r:
        a = r.read()
    cnt = np.nansum(blocks(a[0]), axis=(1, 3))
    bf = np.nanmean(blocks(a[1]), axis=(1, 3))
    hm = np.nansum(blocks(a[2]), axis=(1, 3)) / np.maximum(
        np.nansum(blocks(a[1]), axis=(1, 3)), 1e-6
    )
    valid = np.mean(~np.isnan(blocks(a[1])), axis=(1, 3))
    size = np.where(cnt > 0.5, bf * 1e4 / np.maximum(cnt, 1e-6), np.nan)
    hm[bf < 0.005] = np.nan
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
    print(
        y,
        "bldgs %.0f" % np.nansum(cnt),
        "built km2 %.1f" % (np.nansum(bf) * 0.01),
        "median size %.0f" % np.nanmedian(size[cnt > 5]),
        "median h %.1f" % np.nanmedian(hm),
    )
