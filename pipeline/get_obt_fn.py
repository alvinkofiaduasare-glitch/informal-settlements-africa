# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Google Open Buildings 2.5D Temporal (v1) -> 10 m layers on the study grid for 2017, 2020, 2023.
Per tile we read the ~4 m overview (effective resolution of the product), threshold presence>=0.5,
and reproject (average) to the 10 m equal-area grid:
  cnt  = building count per 10 m pixel (fractional count density * native pixels)
  bfr  = built-up fraction (presence>=0.5)
  hgt  = mean building height over built pixels (m) [stored as height*mask, divided at aggregation]"""

import sys, json, numpy as np, rasterio, concurrent.futures as cf
from rasterio.warp import reproject, Resampling
from common import *

F = 8  # 0.5 m * 8 = 4 m


def tile(u):
    with rasterio.open("/vsicurl/" + u) as r:
        h, w = r.height // F, r.width // F
        a = r.read(out_shape=(3, h, w)).astype("float32")
        tr = r.transform * r.transform.scale(r.width / w, r.height / h)
        crs = r.crs
    a[a < 0] = 0
    m = (a[2] >= 0.5).astype("float32")
    src = np.stack(
        [a[0] * F * F, m, a[1] * m]
    )  # count per 4 m pixel, mask, height*mask
    dst = np.full((3, H, W), np.nan, "float32")
    for i in range(3):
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
