# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Download Digital Earth Africa Sentinel-2 GeoMAD composites for the Accra window.
Annual composites (gm_s2_annual) for 2017/2020/2023/2025; for 2026 (year not complete) the
four quarterly rolling geomedians Dec-2025..Nov-2026 are fetched and combined later; the same is
done for Dec-2024..Nov-2025 to calibrate quarterly-vs-annual differences.

Stage: 1 (satellite data download).
Inputs:  DE Africa public S3 bucket (no account needed).
Outputs: {ROOT}/s2/annual_<year>.tif and {ROOT}/s2/q_<yyyy-mm>.tif, 14 bands each
         (10 surface-reflectance bands + EMAD, SMAD, BCMAD, COUNT), 10 m, EPSG:6933.
Next:    harmonise_2026.py builds the 2026 annual-like composite; features_s2.py computes features.
Run:     CITY=accra python pipeline/get_s2.py
"""

import sys, numpy as np, rasterio, concurrent.futures as cf
from rasterio.windows import from_bounds
from rasterio.merge import merge
from common import *


def read(product, period, band):
    """Read one band of one composite for the whole study window, mosaicking the tiles that cover it."""
    arrs = []
    srcs = []
    for x, y in TILES:
        # Address of the cloud-optimised GeoTIFF for this tile, period and band, read over HTTP.
        u = f"/vsicurl/{DEA}/{product}/{x}/{y}/{period}/{product.split('/')[0]}_{x}{y}_{period}_{band}.tif"
        srcs.append(rasterio.open(u))
    # Mosaic the tiles and crop to the window at 10 m; 0 marks missing data in GeoMAD files.
    a, tr = merge(srcs, bounds=(X0, Y0, X1, Y1), res=RES, nodata=0)
    for s in srcs:
        s.close()
    return a[0]


def job(product, period, tag):
    """Download all 14 bands of one composite and save them as one GeoTIFF. Skips files already done."""
    out = f"{ROOT}/s2/{tag}.tif"
    if os.path.exists(out):
        return out
    bands = S2BANDS + MADS
    # Fetch the bands in parallel (7 at a time) to save download time.
    with cf.ThreadPoolExecutor(7) as ex:
        arrs = list(ex.map(lambda b: read(product, period, b), bands))
    # Output file settings: float32, compressed, tiled, NaN = no data.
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
    # Write to a temporary name first so an interrupted run never leaves a half-written file.
    with rasterio.open(out + ".tmp", "w", **prof) as d:
        for i, (b, a) in enumerate(zip(bands, arrs)):
            a = a.astype("float32")
            if b in S2BANDS:
                a[a == 0] = np.nan  # reflectance 0 = no data; keep 0 for the MAD/COUNT layers
            d.write(a, i + 1)
            d.set_band_description(i + 1, b)  # store the band name inside the file
    os.rename(out + ".tmp", out)
    return out


# List of composites to download: (DE Africa product, period, output name).
# Annual GeoMADs for the epochs (2025 is used only to calibrate the 2026 quarterly composite).
jobs = [
    ("gm_s2_annual/1-0-0", f"{y}--P1Y", f"annual_{y}") for y in [2017, 2020, 2023, 2025]
]
# Quarterly (3-month) rolling geomedians: Dec 2024 to Nov 2025 (calibration) and Dec 2025 to Nov 2026 (2026 epoch).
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
# Run every job; a failure is reported and the next job continues.
for j in jobs:
    try:
        print(job(*j), flush=True)
    except Exception as e:
        print("FAIL", j, e, flush=True)
