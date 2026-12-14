# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Literature-documented informal neighbourhoods and planned/formal neighbourhoods in Accra (Overture/OSM polygons),
rasterised to the 100 m grid. Used ONLY to calibrate/check the morphological reference, never as model input."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, numpy as np, pandas as pd, geopandas as gpd, shapely, rasterio
from rasterio.features import rasterize
from common import *

INFORMAL = [
    "New Fadama",
    "Sabon Zongo",
    "Chorkor",
    "James Town",
    "Ussher Town",
    "Nima",
    "Maamobi",
    "Accra New Town",
    "Alajo",
    "Avenor",
    "Gbegbeyise",
    "Adedeinkpo",
    "Kpehe",
    "Sukura",
    "Korle Dudor",
]
FORMAL = [
    "Airport Residential Area",
    "East Legon",
    "Roman Ridge",
    "North Ridge",
    "West Ridge",
    "Dzorwulu",
    "Abelenkpe",
    "Ringway Estates",
    "Tesano Estates",
    "Casilda Estate",
    "Airport West",
    "North Dzorwolu",
    "East Legon Extension",
    "South Legon",
    "Kaneshie",
    "North Kaneshie",
    "Dansoman",
    "Kokomlemle",
    "Asylum Down",
    "Adabraka",
    "Tesano",
    "Burma Camp",
]
dv = pd.read_parquet(f"{DATA_ROOT}/overture/divisions.parquet")
dv["name"] = dv.names.apply(lambda x: x["primary"] if x is not None else "")
gv = dv.geometry.values
gv = shapely.from_wkb(gv) if isinstance(gv[0], (bytes, bytearray)) else gv
g = (
    gpd.GeoDataFrame(dv[["name", "subtype"]], geometry=gpd.GeoSeries(list(gv)).values)
    .set_crs(4326, allow_override=True)
    .to_crs(CRS)
)
g = g[g.subtype.isin(["macrohood", "neighborhood", "microhood"])]
a = g[g.name.isin(INFORMAL)].copy()
a["cls"] = 2
f = g[g.name.isin(FORMAL)].copy()
f["cls"] = 1
print(
    "informal found", sorted(a.name.unique()), "\nformal found", sorted(f.name.unique())
)
print("missing", set(INFORMAL) - set(a.name), set(FORMAL) - set(f.name))
a["nb"] = a.name
f["nb"] = f.name
anc = pd.concat([a, f])
anc.to_file(f"{WORK_ROOT}/anchors.gpkg")
r = rasterize(
    ((geom, c) for geom, c in zip(anc.geometry, anc.cls)),
    out_shape=(H100, W100),
    transform=TRANSFORM100,
    fill=0,
    dtype="uint8",
)
np.save(f"{WORK_ROOT}/anchors100.npy", r)
anc = anc.reset_index(drop=True)
rn = rasterize(
    ((geom, i + 1) for i, geom in enumerate(anc.geometry)),
    out_shape=(H100, W100),
    transform=TRANSFORM100,
    fill=0,
    dtype="int16",
)
np.save(f"{WORK_ROOT}/anchor_id100.npy", rn)
anc[["nb", "cls"]].to_csv(f"{WORK_ROOT}/anchor_ids.csv")
print("cells", (r == 2).sum(), (r == 1).sum())
# district raster
d = g = None
dv2 = dv[dv.subtype == "county"].copy()
gv = dv2.geometry.values
gv = shapely.from_wkb(gv) if isinstance(gv[0], (bytes, bytearray)) else gv
dd = (
    gpd.GeoDataFrame(dv2[["name"]], geometry=gpd.GeoSeries(list(gv)).values)
    .set_crs(4326, allow_override=True)
    .to_crs(CRS)
    .reset_index(drop=True)
)
dd.to_file(f"{WORK_ROOT}/districts.gpkg")
dr = rasterize(
    ((geom, i + 1) for i, geom in enumerate(dd.geometry)),
    out_shape=(H100, W100),
    transform=TRANSFORM100,
    fill=0,
    dtype="uint8",
)
np.save(f"{WORK_ROOT}/district100.npy", dr)
