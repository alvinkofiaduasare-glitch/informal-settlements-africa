# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Add Accra ancillary layers (building morphology, terrain context, anchors, roads, districts) to the release.

Stage: 18 (data release).
Inputs:  {WORK_ROOT}/morph_2023.parquet, context.tif, anchors.gpkg, districts.gpkg, {DATA_ROOT}/overture/segments.parquet
Outputs: {RELEASE_DIR}/accra/ancillary/ building_morphology_2023.tif, terrain_context.tif, accra_ancillary.gpkg, shapefiles/
Run:     python release/add_ancillary.py   (after build_release.py)
"""

import sys
from pathlib import Path

# make pipeline/config.py importable from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import *  # noqa: E402,F403
import os, numpy as np, pandas as pd, geopandas as gpd, rasterio

OUT = f"{RELEASE_DIR}/accra/ancillary"
os.makedirs(f"{OUT}/shapefiles", exist_ok=True)
# Grid of the 100 m feature stack, reused for the output rasters.
with rasterio.open(f"{WORK_ROOT}/feat_s2_2023.tif") as r:
    tr, crs, H, W = r.transform, r.crs, r.height, r.width
m = pd.read_parquet(f"{WORK_ROOT}/morph_2023.parquet")  # building morphology per 100 m cell, indexed by (row, column)
rows = m.index.get_level_values(0).values
cols = m.index.get_level_values(1).values
a = np.full((m.shape[1], H, W), np.nan, "float32")  # one raster band per morphology measure, empty cells = NaN
for i, c in enumerate(m.columns):
    a[i, rows, cols] = m[c].values
# GeoTIFF settings: compressed, tiled, float32
p = dict(
    driver="GTiff",
    compress="deflate",
    zlevel=9,
    predictor=3,
    tiled=True,
    height=H,
    width=W,
    count=a.shape[0],
    dtype="float32",
    crs=crs,
    transform=tr,
    nodata=np.nan,
)
with rasterio.open(f"{OUT}/building_morphology_2023.tif", "w", **p) as d:
    d.write(a)
    [d.set_band_description(i + 1, c) for i, c in enumerate(m.columns)]
# Terrain and distance context layers.
with rasterio.open(f"{WORK_ROOT}/context.tif") as r:
    b = r.read()
    p.update(count=b.shape[0])
    with rasterio.open(f"{OUT}/terrain_context.tif", "w", **p) as d:
        d.write(b.astype("float32"))
        [d.set_band_description(i + 1, n) for i, n in enumerate(r.descriptions)]
# Anchor neighbourhoods and districts as GeoPackage layers and shapefiles.
an = gpd.read_file(f"{WORK_ROOT}/anchors.gpkg")
an.to_file(f"{OUT}/shapefiles/anchor_neighbourhoods.shp")
an.to_file(f"{OUT}/accra_ancillary.gpkg", layer="anchor_neighbourhoods")
ds = gpd.read_file(f"{WORK_ROOT}/districts.gpkg")
shp_safe(ds).to_file(f"{OUT}/shapefiles/districts.shp")
ds.to_file(f"{OUT}/accra_ancillary.gpkg", layer="districts")
# Overture road segments, keeping only id, type, class and name (text columns for shapefile export).
rd = gpd.read_parquet(f"{DATA_ROOT}/overture/segments.parquet")
print(rd.shape, rd.columns.tolist()[:15], rd.crs)
keep = [c for c in ["id", "subtype", "class", "road_class", "name"] if c in rd.columns]
rd = rd[keep + ["geometry"]]
for c in keep:
    rd[c] = rd[c].astype(str)
rd.to_file(f"{OUT}/accra_ancillary.gpkg", layer="overture_roads")
rd.to_file(f"{OUT}/shapefiles/overture_roads.shp")
print("ok")
