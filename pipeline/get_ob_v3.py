# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Filter Google Open Buildings v3 polygons (imagery ~2020-2023) to the study area.

Stage: 2 (ancillary data: buildings).
Inputs:  {DATA_ROOT}/ob/0fd.csv.gz and 103.csv.gz, the two Open Buildings v3 S2-cell files that
         cover Accra (downloaded from storage.googleapis.com/open-buildings-data/v3/).
Outputs: {DATA_ROOT}/ob/accra_ob_v3.parquet, one row per building footprint (lon/lat, area, confidence).
Next:    morphology.py turns the footprints into 100 m building-morphology indicators.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import pandas as pd, geopandas as gpd, shapely, sys

# Bounding box of the Accra study window in degrees (slightly larger than the window).
xmin, ymin, xmax, ymax = -0.59, 5.43, 0.11, 5.89
parts = []
for t in ["0fd", "103"]:  # the two S2 level-4 cells that cover the window
    # The files are large, so read 2 million rows at a time and keep only rows inside the box.
    for ch in pd.read_csv(f"{DATA_ROOT}/ob/{t}.csv.gz", chunksize=2_000_000):
        s = ch[
            (ch.longitude > xmin)
            & (ch.longitude < xmax)
            & (ch.latitude > ymin)
            & (ch.latitude < ymax)
        ]
        if len(s):
            parts.append(s)
            print(t, len(s), flush=True)
df = pd.concat(parts)
# Turn the WKT text polygons into geometries and save as GeoParquet (much faster to read than CSV).
g = gpd.GeoDataFrame(
    df.drop(columns=["geometry"]),
    geometry=shapely.from_wkt(df.geometry.values),
    crs=4326,
)
g.to_parquet(f"{DATA_ROOT}/ob/accra_ob_v3.parquet")
print("total", len(g))
