# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Google Open Buildings 2.5D Temporal (v1) -> 10 m layers on the study grid for 2017, 2020, 2023.
Per tile we read the ~4 m overview (effective resolution of the product), threshold presence>=0.5,
and reproject (average) to the 10 m equal-area grid:
  cnt  = building count per 10 m pixel (fractional count density * native pixels)
  bfr  = built-up fraction (presence>=0.5)
  hgt  = mean building height over built pixels (m) [stored as height*mask, divided at aggregation]

Stage: 2 (ancillary data: building change over time), Accra version.
Inputs:  per-year tile URL lists ({EXT_DIR}/obt/urls_part1/GHA_<year>.txt, from
         github.com/saiga143/google-2.5d-bulk-download) and the list of tiles that touch the window
         ({WORK_ROOT}/obt_2020_hits.json).
Outputs: {ROOT}/obt/obt_<year>.tif with 3 bands: count, built_frac, height_x_mask (10 m).
Next:    agg_obt.py aggregates these to 100 m. For other cities use get_obt_city.py.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, rasterio, concurrent.futures as cf
from rasterio.warp import reproject, Resampling
from common import *

# S2 cells of the product that cover Accra, plus six neighbouring cells added by hand at the window edges.
cells = json.load(open(f"{WORK_ROOT}/obt_cells.json")) + [
    "0fdec",
    "0fde4",
    "0fe0c",
    "10214",
    "1021c",
    "0fe04",
]
F = 8  # 0.5 m * 8 = 4 m


def tile(u):
    """Read one product tile at 4 m and reproject its three layers onto the 10 m study grid."""
    with rasterio.open("/vsicurl/" + u) as r:
        h, w = r.height // F, r.width // F  # size of the 4 m overview
        a = r.read(out_shape=(3, h, w)).astype("float32")  # bands: count density, height, presence
        tr = r.transform * r.transform.scale(r.width / w, r.height / h)  # transform of the 4 m overview
        crs = r.crs
    a[a < 0] = 0  # negative values are no-data fill
    m = (a[2] >= 0.5).astype("float32")  # building present where presence >= 0.5
    src = np.stack(
        [a[0] * F * F, m, a[1] * m]
    )  # count per 4 m pixel, mask, height*mask
    dst = np.full((3, H, W), np.nan, "float32")
    for i in range(3):
        # Average the 4 m values into each 10 m cell of the equal-area grid.
        reproject(
            src[i],
            dst[i],
            src_transform=tr,
            src_crs=crs,
            dst_transform=TRANSFORM,
            dst_crs=CRS,
            resampling=Resampling.average,
            src_nodata=None,
            dst_nodata=np.nan,
        )
    dst[0] *= (RES / 4.0) ** 2  # average count per 4 m pixel -> count per 10 m pixel
    return dst


for year in [2017, 2020, 2023]:  # years available in the product that match the epochs
    out = f"{ROOT}/obt/obt_{year}.tif"
    if os.path.exists(out):
        continue
    # All tile URLs for Ghana in this year ...
    urls = [
        l.strip() for l in open(f"{EXT_DIR}/obt/urls_part1/GHA_{year}.txt") if l.strip()
    ]
    # ... reduced to the tiles that overlap the window (found once, from the 2020 list).
    hits = json.load(open(f"{WORK_ROOT}/obt_2020_hits.json"))
    ids = set(h.split("/")[-1] for h in hits)
    urls = [u for u in urls if u.split("/")[-1] in ids]
    print(year, len(urls), flush=True)
    acc = np.full((3, H, W), np.nan, "float32")  # mosaic of all tiles
    with cf.ThreadPoolExecutor(4) as ex:
        for d in ex.map(tile, urls):
            v = ~np.isnan(d[1]) & np.isnan(acc[1])  # cells this tile covers that are still empty
            for i in range(3):
                acc[i][v] = d[i][v]
    prof = dict(
        driver="GTiff",
        width=W,
        height=H,
        count=3,
        dtype="float32",
        crs=CRS,
        transform=TRANSFORM,
        compress="deflate",
        predictor=3,
        tiled=True,
        nodata=np.nan,
    )
    with rasterio.open(out, "w", **prof) as d:
        d.write(acc)
        for i, n in enumerate(["count", "built_frac", "height_x_mask"]):
            d.set_band_description(i + 1, n)
    print("wrote", out, flush=True)
