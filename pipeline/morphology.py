# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Building-morphology and road-access indicators per 100 m equal-area cell (reference-generation inputs).
Inputs: Google Open Buildings v3 polygons (conf>=0.70), Overture/OSM road segments, IDEAMAPS road-access deprivation.
Outputs a parquet table indexed by (row, col) of the 100 m grid.

Stage: 4 (morphological reference, step 1 of 3: indicators). Accra.
Inputs:  {DATA_ROOT}/ob/accra_ob_v3.parquet, {DATA_ROOT}/overture/segments.parquet,
         IDEAMAPS clone in {EXT_DIR}/ideamaps-models (road-access deprivation for Accra).
Outputs: {WORK_ROOT}/morph_2023.parquet, one row per 100 m cell with the indicators listed in `out`.
Next:    anchors.py (training neighbourhoods) and reference.py (the reference model).
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, numpy as np, pandas as pd, geopandas as gpd, shapely
from scipy.spatial import cKDTree
from common import *

# ---- buildings: keep confident footprints and find the 100 m cell of each one
b = gpd.read_parquet(f"{DATA_ROOT}/ob/accra_ob_v3.parquet")
b = b[b.confidence >= 0.70].to_crs(CRS)  # drop low-confidence detections; project to metres
c = b.geometry.centroid
x = c.x.values
y = c.y.values
ok = (x > X0) & (x < X1) & (y > Y0) & (y < Y1)  # inside the study window
b = b[ok]
x = x[ok]
y = y[ok]
col = ((x - X0) // 100).astype(int)  # 100 m grid column of each building
row = ((Y1 - y) // 100).astype(int)  # 100 m grid row (rows count down from the top)
area = b.geometry.area.values  # footprint area, m2
# orientation of minimum rotated rectangle (mod 90 deg)
# Informal areas have buildings facing many directions; planned areas are aligned.
mrr = shapely.minimum_rotated_rectangle(b.geometry.values)
co = shapely.get_coordinates(mrr).reshape(-1, 5, 2)  # the 5 corner points of each rectangle
dx = co[:, 1, 0] - co[:, 0, 0]
dy = co[:, 1, 1] - co[:, 0, 1]
th = np.mod(np.arctan2(dy, dx), np.pi / 2)  # angle of the first side, 0 to 90 degrees
z = np.exp(1j * 4 * th)  # angle as a unit vector (x4 so 0 and 90 degrees count as the same direction)
# nearest neighbour distance (centroid)
d, _ = cKDTree(np.c_[x, y]).query(np.c_[x, y], k=2)  # k=2: the first match is the building itself
nn = d[:, 1]
# distance to nearest motorable road
seg = gpd.read_parquet(f"{DATA_ROOT}/overture/segments.parquet")
gv = seg.geometry.values
gv = shapely.from_wkb(gv) if isinstance(gv[0], (bytes, bytearray)) else gv  # geometry may come as WKB bytes
seg = (
    gpd.GeoDataFrame(
        seg.drop(columns="geometry"), geometry=gpd.GeoSeries(list(gv)).values
    )
    .set_crs(4326, allow_override=True)
    .to_crs(CRS)
)
seg = seg[seg.subtype == "road"]  # drop rail and water lines
# Road classes a car can use.
MOT = [
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "residential",
    "unclassified",
    "living_street",
    "service",
]
mot = seg[seg["class"].isin(MOT)]
pts = shapely.points(x, y)
tree = shapely.STRtree(mot.geometry.values)  # spatial index for fast nearest-road search
_, dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
# One row per building with everything needed for the cell summaries.
df = pd.DataFrame(
    dict(
        row=row,
        col=col,
        area=area,
        small=(area < 50).astype(float),  # small building (< 50 m2)
        nn=nn,
        zr=z.real,
        zi=z.imag,
        droad=dist,
    )
)
g = df.groupby(["row", "col"])  # group buildings by 100 m cell
out = pd.DataFrame(
    {
        "n_bldg": g.size(),  # number of buildings
        "built_area": g.area.sum(),  # total footprint, m2
        "med_area": g.area.median(),
        "mean_area": g.area.mean(),
        "cv_area": g.area.std() / g.area.mean(),  # variation of building size
        "p_small": g.small.mean(),  # share of small buildings
        "nn_mean": g.nn.mean(),  # mean distance to the nearest other building
        "orient_disorder": 1 - np.hypot(g.zr.mean(), g.zi.mean()),  # 0 = all aligned, 1 = random directions
        "droad_mean": g.droad.mean(),  # mean distance from a building to a motorable road
    }
)
out["built_frac"] = out.built_area / 1e4  # share of the 10,000 m2 cell covered by buildings


# road lengths per cell (clip segments to cells via sampling points every 5 m)
def seglen(gs, name):
    """Road length (m) per 100 m cell: points every ~5 m along each line, each carrying its share of the length."""
    L = shapely.length(gs.geometry.values)
    n = np.maximum((L / 5).astype(int), 1)  # number of sample points per line
    pts = []
    for geom, k in zip(gs.geometry.values, n):
        pts.append(
            shapely.get_coordinates(
                shapely.line_interpolate_point(
                    geom, np.linspace(0, 1, k, endpoint=False), normalized=True
                )
            )
        )
    p = np.vstack(pts)
    w = np.repeat(L / n, n)  # length represented by each point
    cc = ((p[:, 0] - X0) // 100).astype(int)
    rr = ((Y1 - p[:, 1]) // 100).astype(int)
    s = (
        pd.DataFrame(dict(row=rr, col=cc, w=w))
        .groupby(["row", "col"])
        .w.sum()
        .rename(name)
    )
    return s


# Paved roads: surface says "paved" but not "unpaved".
paved = mot["road_surface"].astype(str).str.contains("paved") & ~mot[
    "road_surface"
].astype(str).str.contains("unpaved")
# Add three road-length columns: motorable, paved, footpaths/tracks.
out = (
    out.join(seglen(mot, "len_motorable"), how="outer")
    .join(seglen(mot[paved.values], "len_paved"), how="outer")
    .join(
        seglen(
            seg[seg["class"].isin(["footway", "path", "pedestrian", "steps", "track"])],
            "len_path",
        ),
        how="outer",
    )
)
# IDEAMAPS road access deprivation (Accra v0): cell centroid -> our grid
ra = pd.read_csv(
    f"{EXT_DIR}/ideamaps-models/models/road-access-deprivation/accra/model-outputs.csv"
)
from pyproj import Transformer

tx, ty = Transformer.from_crs(4326, CRS, always_xy=True).transform(
    ra.longitude.values, ra.latitude.values
)
ra["col"] = ((tx - X0) // 100).astype(int)
ra["row"] = ((Y1 - ty) // 100).astype(int)
out = out.join(
    ra.groupby(["row", "col"]).result.max().rename("rad_ideamaps"), how="outer"
)  # worst (highest) deprivation score that falls in the cell
# Keep only cells inside the grid.
out = out[
    (out.index.get_level_values(0) >= 0)
    & (out.index.get_level_values(0) < H100)
    & (out.index.get_level_values(1) >= 0)
    & (out.index.get_level_values(1) < W100)
]
out.to_parquet(f"{WORK_ROOT}/morph_2023.parquet")
print(out.describe().T.to_string())
