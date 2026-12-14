# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Static context layers at 100 m: elevation, slope, distance to CBD, distance to the coast."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, numpy as np, rasterio
from scipy import ndimage as ndi
from pyproj import Transformer
from common import *

with rasterio.open(f"{ROOT}/dem/dem10.tif") as r:
    dem = r.read(1)
gy, gx = np.gradient(dem, RES)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
b = lambda a: a[: H100 * 10, : W100 * 10].reshape(H100, 10, W100, 10).mean((1, 3))
elev = b(dem)
slp = b(slope)
erel = elev - ndi.uniform_filter(
    elev, 51
)  # relative elevation vs 5 km neighbourhood (flood-prone lowlands)
cx, cy = Transformer.from_crs(4326, CRS, always_xy=True).transform(
    -0.2070, 5.5490
)  # Accra Central / Makola
xs = X0 + 50 + 100 * np.arange(W100)
ys = Y1 - 50 - 100 * np.arange(H100)
dcbd = np.hypot(xs[None] - cx, ys[:, None] - cy) / 1000
with rasterio.open(f"{WORK_ROOT}/feat_s2_2023.tif") as r:
    mw = r.read(r.descriptions.index("MNDWI_mean") + 1)
water = np.nan_to_num(mw, nan=1) > 0.1
lb, n = ndi.label(water)
sea = np.isin(lb, np.unique(lb[-1, :][lb[-1, :] > 0]))
dcoast = ndi.distance_transform_edt(~sea) * 0.1
st = np.stack([elev, slp, erel, dcbd, dcoast]).astype("float32")
prof = dict(
    driver="GTiff",
    width=W100,
    height=H100,
    count=5,
    dtype="float32",
    crs=CRS,
    transform=TRANSFORM100,
    compress="deflate",
)
with rasterio.open(f"{WORK_ROOT}/context.tif", "w", **prof) as d:
    d.write(st)
    [
        d.set_band_description(i + 1, n)
        for i, n in enumerate(
            ["elev", "slope", "elev_rel5km", "dist_cbd_km", "dist_coast_km"]
        )
    ]
print("ok", np.nanmax(dcbd), sea.sum())
