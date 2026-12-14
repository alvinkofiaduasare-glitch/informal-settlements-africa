# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Download Digital Earth Africa Sentinel-2 GeoMAD composites for the Accra window.
Annual composites (gm_s2_annual) for 2017/2020/2023/2025; for 2026 (year not complete) the
four quarterly rolling geomedians Dec-2025..Nov-2026 are fetched and combined later; the same is
done for Dec-2024..Nov-2025 to calibrate quarterly-vs-annual differences."""

import sys, numpy as np, rasterio, concurrent.futures as cf
from rasterio.windows import from_bounds
from rasterio.merge import merge
from common import *


def read(product, period, band):
    arrs = []
    srcs = []
    for x, y in TILES:
        u = f"/vsicurl/{DEA}/{product}/{x}/{y}/{period}/{product.split('/')[0]}_{x}{y}_{period}_{band}.tif"
        srcs.append(rasterio.open(u))
    a, tr = merge(srcs, bounds=(X0, Y0, X1, Y1), res=RES, nodata=0)
    for s in srcs:
        s.close()
    return a[0]


def job(product, period, tag):
    out = f"{ROOT}/s2/{tag}.tif"
    if os.path.exists(out):
        return out
    bands = S2BANDS + MADS
    with cf.ThreadPoolExecutor(7) as ex:
        arrs = list(ex.map(lambda b: read(product, period, b), bands))
    prof = dict(
        driver="GTiff",
        width=W,
        height=H,
        count=len(bands),
        dtype="float32",
        crs=CRS,
        transform=TRANSFORM,
        compress="deflate",
        predictor=3,
        tiled=True,
        nodata=np.nan,
    )
    with rasterio.open(out + ".tmp", "w", **prof) as d:
        for i, (b, a) in enumerate(zip(bands, arrs)):
            a = a.astype("float32")
            if b in S2BANDS:
                a[a == 0] = np.nan
            d.write(a, i + 1)
            d.set_band_description(i + 1, b)
    os.rename(out + ".tmp", out)
    return out


jobs = [
    ("gm_s2_annual/1-0-0", f"{y}--P1Y", f"annual_{y}") for y in [2017, 2020, 2023, 2025]
]
jobs += [
    ("gm_s2_rolling/0-0-1", p + "--P3M", "q_" + p)
    for p in [
        "2024-12",
        "2025-03",
        "2025-06",
        "2025-09",
        "2025-12",
        "2026-03",
        "2026-06",
        "2026-09",
    ]
]
for j in jobs:
    try:
        print(job(*j), flush=True)
    except Exception as e:
        print("FAIL", j, e, flush=True)
