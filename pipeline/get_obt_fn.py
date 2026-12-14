# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Google Open Buildings 2.5D Temporal (v1) -> 10 m layers on the study grid for 2017, 2020, 2023.
Per tile we read the ~4 m overview (effective resolution of the product), threshold presence>=0.5,
and reproject (average) to the 10 m equal-area grid:
  cnt  = building count per 10 m pixel (fractional count density * native pixels)
  bfr  = built-up fraction (presence>=0.5)
  hgt  = mean building height over built pixels (m) [stored as height*mask, divided at aggregation]

Stage: 2 (helper). Holds the tile reader of get_obt.py as an importable function, used by
get_obt_city.py. It does nothing when run on its own.
"""

import sys, json, numpy as np, rasterio, concurrent.futures as cf
from rasterio.warp import reproject, Resampling
from common import *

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
