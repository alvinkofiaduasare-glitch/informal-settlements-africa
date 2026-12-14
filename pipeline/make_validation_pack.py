# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Build the blind visual-interpretation validation pack from the stratified sample.
Outputs (OUT): validation_cells.gpkg (layers cells, centres, examples), validation_cells.kml,
validation_examples.kml, validation_labels.csv (blank, to fill), analyst_only/validation_key.csv
(map classes and stratum weights; not for interpreters).

Stage: 10 (independent validation, round 1). Accra.
Inputs:  {WORK_ROOT}/validation_sample_pred_s2-s1_pooled_XGB.csv (stratified random sample drawn by
         change_area.py), the pooled XGBoost maps, {WORK_ROOT}/anchors.gpkg (example neighbourhoods).
Outputs: {OUT_DIR}/validation/: the files given to the two interpreters, plus analyst_only/ (never sent).
Design:  cells are shuffled and renamed V0001.. so their map class cannot be guessed from the order;
         110 cells (10 %) are labelled by both interpreters to measure agreement; batches of 100 cells.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import numpy as np, pandas as pd, geopandas as gpd, rasterio, os
from shapely.geometry import box
from xml.sax.saxutils import escape

# Output folder; analyst_only/ holds the answer key and must never be shared with interpreters.
OUT = f"{OUT_DIR}/validation/"
os.makedirs(OUT + "analyst_only", exist_ok=True)
# Top-left corner of the Accra 100 m grid (EPSG:6933) and the cell size.
X0, Y1, RES = -56000, 748900, 100
# The stratified sample: one row per sampled cell with its stratum weight.
s = pd.read_csv(f"{WORK_ROOT}/validation_sample_pred_s2-s1_pooled_XGB.csv")
# Sample points -> equal-area metres -> grid row and column -> the 100 m square of each cell.
pts = gpd.GeoSeries(gpd.points_from_xy(s.lon, s.lat), crs=4326).to_crs(6933)
col = np.floor((pts.x - X0) / RES).astype(int)
row = np.floor((Y1 - pts.y) / RES).astype(int)
cells = gpd.GeoSeries(
    [
        box(X0 + c * RES, Y1 - (r + 1) * RES, X0 + (c + 1) * RES, Y1 - r * RES)
        for c, r in zip(col, row)
    ],
    crs=6933,
)
# Class codes used in the maps.
CL = {0: "non-built", 1: "formal/other built", 2: "informal"}
# Answer key: what the map said for each cell (used only when scoring).
key = pd.DataFrame(
    {
        "sample_id": s.id,
        "grid_row": row,
        "grid_col": col,
        "map_class_2023_oof": s.map_class_2023,
        "stratum_weight": s.stratum_weight,
        "silver_ref_2023": s.silver_ref_2023,
    }
)
# Add the map class and P(informal) of every epoch to the key.
for y in [2017, 2020, 2023, 2026]:
    with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_{y}.tif") as r:
        cls = r.read(6)
        pinf = r.read(3)
    key[f"map_class_{y}"] = [CL.get(int(v), "nodata") for v in cls[row, col]]
    key[f"p_informal_{y}"] = np.round(pinf[row, col], 3)
# blind order: shuffle and give new ids so map stratum cannot be inferred from id order
rng = np.random.default_rng(2026)
perm = rng.permutation(len(s))
key = key.iloc[perm].reset_index(drop=True)
cells = cells.iloc[perm].reset_index(drop=True)
key.insert(0, "cell_id", [f"V{i + 1:04d}" for i in range(len(key))])
# 10% double-interpreted for inter-rater agreement
dbl = np.zeros(len(key), bool)
dbl[rng.choice(len(key), 110, replace=False)] = True
key["double_check"] = np.where(dbl, "yes", "no")
key["batch"] = [f"B{i // 100 + 1:02d}" for i in range(len(key))]
key.to_csv(OUT + "analyst_only/validation_key.csv", index=False)  # Saved in analyst_only/ only.
# Cell squares and centres in longitude/latitude for Google Earth and QGIS.
c4326 = cells.to_crs(4326)
cen = cells.centroid.to_crs(4326)
base = pd.DataFrame(
    {
        "cell_id": key.cell_id,
        "batch": key.batch,
        "double_check": key.double_check,
        "lon": cen.x.round(6),
        "lat": cen.y.round(6),
    }
)
# Blank label sheet for the interpreters: label, image date and confidence per epoch.
lab = base.copy()
for y in [2017, 2020, 2023, 2026]:
    lab[f"label_{y}"] = ""
    lab[f"image_date_{y}"] = ""
    lab[f"confidence_{y}"] = ""
for c in ["flag", "interpreter", "notes"]:
    lab[c] = ""
lab.to_csv(OUT + "validation_labels.csv", index=False)
# The same cells as a GeoPackage: squares (cells) and points (centres).
gpd.GeoDataFrame(lab, geometry=c4326.values, crs=4326).to_file(
    OUT + "validation_cells.gpkg", layer="cells", driver="GPKG"
)
gpd.GeoDataFrame(base, geometry=cen.values, crs=4326).to_file(
    OUT + "validation_cells.gpkg", layer="centres", driver="GPKG"
)
# examples: anchor neighbourhoods
# Known informal and formal neighbourhoods as visual examples (codes 3 and 2 of the protocol).
a = gpd.read_file(f"{WORK_ROOT}/anchors.gpkg").to_crs(4326)
a["example_class"] = np.where(
    a.cls == 2, "informal (class 3)", "formal/other built (class 2)"
)
a[["name", "example_class", "geometry"]].to_file(
    OUT + "validation_cells.gpkg", layer="examples", driver="GPKG"
)


def ring(geom):
    # KML coordinate text of a polygon outline (lon,lat,0 ...).
    return " ".join(f"{x:.7f},{y:.7f},0" for x, y in geom.exterior.coords)


# ---- Google Earth file of the cells, one folder per batch; double-check cells drawn in magenta.
head = '<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>\n'
sty = (
    '<Style id="c"><LineStyle><color>ff00ffff</color><width>2</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>'
    '<Style id="d"><LineStyle><color>ffff00ff</color><width>2</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>\n'
)
k = [head, "<name>Accra validation cells (100 m)</name>", sty]
for b in sorted(lab.batch.unique()):
    k.append(f"<Folder><name>{b}</name>")
    for i in np.where(lab.batch == b)[0]:
        st = "#d" if lab.double_check[i] == "yes" else "#c"
        k.append(
            f"<Placemark><name>{lab.cell_id[i]}</name><description>batch {b}; double_check={lab.double_check[i]}</description>"
            f"<styleUrl>{st}</styleUrl><Polygon><outerBoundaryIs><LinearRing><coordinates>{ring(c4326.iloc[i])}</coordinates>"
            "</LinearRing></outerBoundaryIs></Polygon></Placemark>"
        )
    k.append("</Folder>")
k.append("</Document></kml>\n")
open(OUT + "validation_cells.kml", "w").write("\n".join(k))
# ---- Google Earth file of the example neighbourhoods (red informal, blue formal).
e = [
    head,
    "<name>Accra class examples</name>",
    '<Style id="i"><LineStyle><color>ff0000ff</color><width>2</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>'
    '<Style id="f"><LineStyle><color>ffff0000</color><width>2</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>',
]
for _, r in a.iterrows():
    gs = [r.geometry] if r.geometry.geom_type == "Polygon" else list(r.geometry.geoms)
    polys = "".join(
        f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{ring(p)}</coordinates></LinearRing></outerBoundaryIs></Polygon>"
        for p in gs
    )
    e.append(
        f"<Placemark><name>{escape(r['name'])}</name><description>{escape(r.example_class)}</description>"
        f"<styleUrl>#{'i' if 'informal' in r.example_class else 'f'}</styleUrl><MultiGeometry>{polys}</MultiGeometry></Placemark>"
    )
e.append("</Document></kml>\n")
open(OUT + "validation_examples.kml", "w").write("\n".join(e))
# Check: map classes in the sample, number of double-check cells and of batches.
print(
    key.map_class_2023_oof.value_counts(),
    key.double_check.value_counts(),
    lab.batch.nunique(),
)
