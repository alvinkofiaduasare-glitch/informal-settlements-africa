# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Round-2 validation pack: stratified by the strict-informal maps AND by 2017-2026 change, excluding round-1 cells.
Strata: stable strict informal, gain, loss, broad-only (broad informal, not strict), formal, non-built.
Same blind design, protocol and file layout as round 1; IDs W0001...

Stage: 10 (independent validation, round 2). Accra.
Why:     round 1 was stratified by the old map, so it had few cells where the core informal layer or its
         change could be tested. Round 2 samples those strata directly.
Inputs:  {WORK_ROOT}/strict_<year>.tif (core informal maps from strict_maps.py), the 2026 XGBoost and GPU
         U-Net probabilities (for the broad layer), the round-1 key (to exclude cells already labelled).
Outputs: {OUT_DIR}/validation_round2/ with the same files as round 1; IDs W0001..W0730.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import numpy as np, pandas as pd, geopandas as gpd, rasterio, os
from shapely.geometry import box
from xml.sax.saxutils import escape

# Output folder; analyst_only/ is never shared with interpreters.
OUT = f"{OUT_DIR}/validation_round2/"
os.makedirs(OUT + "analyst_only", exist_ok=True)
# Accra 100 m grid: top-left corner, cell size, rows, columns.
X0, Y1, RES, H100, W100 = -56000, 748900, 100, 560, 657
# Core informal class map of each epoch (band 2 of strict_<year>.tif).
C = {}
for e in [2017, 2020, 2023, 2026]:
    with rasterio.open(f"{WORK_ROOT}/strict_{e}.tif") as r:
        C[e] = r.read(2)
with rasterio.open(f"{WORK_ROOT}/pred_s2-s1_pooled_XGB_2026.tif") as r:
    Xb = r.read([1, 2, 3])  # XGBoost class probabilities 2026
Ub = np.load(f"{WORK_ROOT}/unetgpu_cpu/pred_unetgpu_2026h.npy")  # GPU U-Net class probabilities 2026 (harmonised stack)
broad26 = ((Xb + Ub) / 2).argmax(0) == 2  # broad layer 2026 = most probable class of the mean of the two models
a, b = C[2017] == 2, C[2026] == 2  # core informal in 2017 (a) and in 2026 (b)
v = C[2026] != 255  # cells with a valid 2026 map
# Exclude every cell already labelled in round 1.
k1 = pd.read_csv(f"{OUT_DIR}/validation/analyst_only/validation_key.csv")
used = np.zeros((H100, W100), bool)
used[k1.grid_row, k1.grid_col] = True
v &= ~used
# The six strata: core informal stable / gained / lost 2017-2026, broad-only, formal, non-built.
SD = {
    "stable_strict": a & b & v,
    "gain_strict": ~a & b & v,
    "loss_strict": a & ~b & v,
    "broad_only_2026": ~a & ~b & broad26 & v,
    "formal_2026": ~a & ~b & ~broad26 & (C[2026] == 1) & v,
    "nonbuilt_2026": ~a & ~b & ~broad26 & (C[2026] == 0) & v,
}
# Number of cells drawn per stratum (730 in total).
NH = {
    "stable_strict": 120,
    "gain_strict": 120,
    "loss_strict": 120,
    "broad_only_2026": 120,
    "formal_2026": 150,
    "nonbuilt_2026": 100,
}
# Draw the cells at random within each stratum; keep N_h (stratum size) and W_h (its share of the map)
# for the stratified estimators used when scoring.
rng0 = np.random.default_rng(909)
rows = []
Ntot = sum(m.sum() for m in SD.values())
for h, m in SD.items():
    idx = rng0.choice(np.flatnonzero(m), NH[h], replace=False)
    for i in idx:
        rows.append((h, i // W100, i % W100, m.sum(), m.sum() / Ntot))
S = pd.DataFrame(rows, columns=["stratum", "grid_row", "grid_col", "N_h", "W_h"])
row, col = S.grid_row.values, S.grid_col.values
cells = gpd.GeoSeries(
    [
        box(X0 + c * RES, Y1 - (r + 1) * RES, X0 + (c + 1) * RES, Y1 - r * RES)
        for c, r in zip(col, row)
    ],
    crs=6933,
)
# Class codes used in the maps.
CL = {0: "non-built", 1: "formal/other built", 2: "informal"}
# Answer key: stratum and core informal map class/probability per epoch.
key = S.copy()
for y in [2017, 2020, 2023, 2026]:
    with rasterio.open(f"{WORK_ROOT}/strict_{y}.tif") as r:
        cls = r.read(2)
        p = r.read(1)
    key[f"strict_class_{y}"] = [CL.get(int(v_), "nodata") for v_ in cls[row, col]]
    key[f"p_strict_{y}"] = np.round(p[row, col], 3)
# blind order: shuffle and give new ids so map stratum cannot be inferred from id order
rng = np.random.default_rng(3036)
perm = rng.permutation(len(key))
key = key.iloc[perm].reset_index(drop=True)
cells = cells.iloc[perm].reset_index(drop=True)
key.insert(0, "cell_id", [f"W{i + 1:04d}" for i in range(len(key))])
# 10% double-interpreted for inter-rater agreement
dbl = np.zeros(len(key), bool)
dbl[rng.choice(len(key), 73, replace=False)] = True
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
# Known informal and formal neighbourhoods as visual examples.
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
k = [head, "<name>Accra validation round 2 cells (100 m)</name>", sty]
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
# Check: cells per stratum, double-check cells and batches.
print(key.stratum.value_counts(), key.double_check.value_counts(), lab.batch.nunique())
