# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Static context layers at 100 m: elevation, slope, distance to CBD, distance to the coast.

Stage: 3 (context features), Accra.
Inputs:  {ROOT}/dem/dem10.tif (Copernicus DEM 30 m resampled to the 10 m grid), {WORK_ROOT}/feat_s2_2023.tif.
Outputs: {WORK_ROOT}/context.tif, 5 bands: elev, slope, elev_rel5km, dist_cbd_km, dist_coast_km.
Used by: the "CTX" feature set of the models (core informal settlement model with context).
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, numpy as np, rasterio
from scipy import ndimage as ndi
from pyproj import Transformer
from common import *

with rasterio.open(f"{ROOT}/dem/dem10.tif") as r:
    dem = r.read(1)  # elevation in metres at 10 m
gy, gx = np.gradient(dem, RES)  # elevation change per metre in y and x
slope = np.degrees(np.arctan(np.hypot(gx, gy)))  # slope in degrees
b = lambda a: a[: H100 * 10, : W100 * 10].reshape(H100, 10, W100, 10).mean((1, 3))  # 10 m -> 100 m mean
elev = b(dem)
slp = b(slope)
erel = elev - ndi.uniform_filter(
    elev, 51
)  # relative elevation vs 5 km neighbourhood (flood-prone lowlands)
cx, cy = Transformer.from_crs(4326, CRS, always_xy=True).transform(
    -0.2070, 5.5490
)  # Accra Central / Makola
xs = X0 + 50 + 100 * np.arange(W100)  # x of each 100 m cell centre
ys = Y1 - 50 - 100 * np.arange(H100)  # y of each 100 m cell centre
dcbd = np.hypot(xs[None] - cx, ys[:, None] - cy) / 1000  # straight-line distance to the centre, km
with rasterio.open(f"{WORK_ROOT}/feat_s2_2023.tif") as r:
    mw = r.read(r.descriptions.index("MNDWI_mean") + 1)
water = np.nan_to_num(mw, nan=1) > 0.1  # water cells (no data counts as water, e.g. open sea)
lb, n = ndi.label(water)  # connected water bodies
sea = np.isin(lb, np.unique(lb[-1, :][lb[-1, :] > 0]))  # the sea = water bodies that touch the southern edge
dcoast = ndi.distance_transform_edt(~sea) * 0.1  # distance to the sea in cells x 0.1 = km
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
