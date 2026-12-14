# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Assemble the Accra deliverables (no raw satellite imagery): rasters, vectors (GeoPackage + shapefiles), validation
data, tables, protocols, figures, code.

Stage: 17 (deliverables: the Accra data package handed to users).
Inputs:  final maps in {OUT_DIR}/maps and {WORK_ROOT} (core, DUF, XGBoost, U-Net), silver reference, context layers,
         districts, anchors, the interpreter labels of all three validation rounds, tables, protocols, figures.
Outputs: {OUT_DIR}/deliverables_accra/ with 01_rasters, 02_vectors (GeoPackage + shapefiles), 03_validation,
         04_tables, 05_protocols, 06_figures, 07_code.
Run:     python pipeline/make_deliverables.py   (after all Accra stages)
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import os, shutil, glob, numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio import features
from shapely.geometry import box, Point

P = f"{OUT_DIR}/"  # project output folder
O = P + "deliverables_accra/"  # package root; one numbered sub-folder per kind of file
for d in [
    "01_rasters",
    "02_vectors/shapefiles",
    "03_validation",
    "04_tables",
    "05_protocols",
    "06_figures",
    "07_code",
]:
    os.makedirs(O + d, exist_ok=True)
EP = [2017, 2020, 2023, 2026]
X0, Y1 = -56000, 748900  # west and north edge of the Accra grid (EPSG:6933, metres)
# Every output raster copies the grid and georeferencing of an existing 100 m map.
with rasterio.open(P + "maps/broad_fabric_2023.tif") as r:
    prof = r.profile
    T = r.transform
prof.update(compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256)


# Write a multi-band GeoTIFF into 01_rasters with a readable description on every band.
def wr(fn, arr, desc, dtype="float32", nodata=np.nan):
    p = prof.copy()
    p.update(count=arr.shape[0], dtype=dtype, nodata=nodata)
    if dtype != "float32":
        p.pop("predictor", None)
    with rasterio.open(O + "01_rasters/" + fn, "w", **p) as w:
        w.write(arr.astype(dtype))
        for i, d in enumerate(desc):
            w.set_band_description(i + 1, d)


UF = {  # U-Net probability files per epoch (2026 = the harmonised CPU-predicted version)
    2017: "unetgpu/pred_unetgpu_2017",
    2020: "unetgpu/pred_unetgpu_2020",
    2023: "unetgpu/pred_unetgpu_2023",
    2026: "unetgpu_cpu/pred_unetgpu_2026h",
}
vec = {}  # polygons per layer, filled in the loop and saved as vectors below
# For each epoch: core informal, DUF, XGBoost and U-Net rasters, then polygons.
for e in EP:
    with rasterio.open(f"{WORK_ROOT}/strict_final_{e}.tif") as r:
        S = r.read()
    wr(
        f"core_informal_{e}.tif",
        S,
        [
            "p_core_informal",
            "class: 0 non-built, 1 formal/other built, 2 core informal",
        ],
    )
    with rasterio.open(P + f"maps/broad_fabric_{e}.tif") as r:
        B = r.read()
    wr(
        f"deprived_fabric_{e}.tif",
        B,
        [
            "p_non_built",
            "p_formal_other_built",
            "p_deprived_unplanned_fabric",
            "class: 0 non-built, 1 formal/other built, 2 deprived/unplanned fabric",
        ],
    )
    with rasterio.open(P + f"maps/pred_s2-s1_pooled_XGB_{e}.tif") as r:
        X = r.read()
        xd = r.descriptions
    wr(
        f"model_xgboost_{e}.tif",
        X,
        [
            "p_non_built",
            "p_formal_other_built",
            "p_deprived_unplanned_fabric",
            "sd_p_deprived_5fold",
            "normalised_entropy",
            "class",
        ],
    )
    Uu = np.load(f"{WORK_ROOT}/{UF[e]}.npy")
    Uu = np.where(Uu.sum(0) > 0, Uu, np.nan)
    wr(
        f"model_unet_{e}.tif",
        np.concatenate(
            [
                Uu,
                np.nanargmax(np.nan_to_num(Uu, nan=-1), 0)[None].astype("float32")
                + np.where(np.isfinite(Uu[0]), 0, np.nan)[None],
            ]
        ),
        ["p_non_built", "p_formal_other_built", "p_deprived_unplanned_fabric", "class"],
    )
    # Turn class-2 cells of each layer into polygons (8-connected) with their area in hectares.
    for nm, cls in [
        ("core_informal", S[1]),
        ("deprived_fabric", B[3]),
        ("built_up", np.where(np.isfinite(B[3]), (B[3] >= 1) * 2, np.nan)),
    ]:
        m = (cls == 2).astype("uint8")
        from shapely.geometry import shape

        g = [
            shape(s)
            for s, v in features.shapes(m, mask=m == 1, transform=T, connectivity=8)
        ]
        gd = gpd.GeoDataFrame(geometry=g, crs=6933)
        gd["year"] = e
        gd["area_ha"] = (gd.area / 1e4).round(1)
        vec.setdefault(nm, []).append(gd)
# Silver (morphological) reference maps; there is none for 2026.
for y in [2017, 2020, 2023]:
    with rasterio.open(P + f"reference/ref_{y}.tif") as r:
        R = r.read()
    wr(
        f"silver_reference_{y}.tif",
        R.astype("float32"),
        [
            "class: 0 non-built, 1 formal/other, 2 informal (silver), 255 ambiguous/unlabelled"
        ]
        + (["morphological_informality_probability"] if R.shape[0] > 1 else []),
    )
# Ancillary context layers (roads, buildings, distance etc.) as one multi-band raster.
with rasterio.open(f"{WORK_ROOT}/context.tif") as r:
    C = r.read()
    cd = r.descriptions
wr("context_layers.tif", C, list(cd))
GP = O + "02_vectors/accra_informal_2017_2026.gpkg"  # all vector layers go into one GeoPackage, rebuilt from scratch
if os.path.exists(GP):
    os.remove(GP)


# Save a layer in the GeoPackage and, by default, also as a shapefile.
def save(gdf, layer, shp=True):
    gdf.to_file(GP, layer=layer, driver="GPKG")
    if shp:
        gdf.to_file(O + f"02_vectors/shapefiles/{layer}.shp")


for nm, L in vec.items():
    for gd in L:
        save(gd, f"{nm}_{int(gd.year.iloc[0])}")
# Study area outline.
sa = gpd.GeoDataFrame(
    {"name": ["Study area (IDEAMAPS Accra grid extent)"]},
    geometry=[box(X0, 692900, 9700, Y1)],
    crs=6933,
)
save(sa, "study_area")
# Distance bands around the Accra CBD (used in the ring growth analysis).
cbd = gpd.GeoSeries([Point(-0.2070, 5.5490)], crs=4326).to_crs(6933).iloc[0]
rings = [
    cbd.buffer(b * 1000).difference(cbd.buffer(a * 1000)).intersection(sa.geometry[0])
    for a, b in [(0, 5), (5, 10), (10, 20), (20, 30), (30, 80)]
]
save(
    gpd.GeoDataFrame(
        {"band_km": ["0-5", "5-10", "10-20", "20-30", ">30"]}, geometry=rings, crs=6933
    ),
    "distance_bands_cbd",
)
# Anchor neighbourhoods used to train the morphological reference.
an = gpd.read_file(P + "reference/anchors.gpkg")
save(an, "anchor_neighbourhoods")
# District boundaries (Overture).
dd = gpd.read_file(f"{WORK_ROOT}/districts.gpkg").to_crs(6933)
save(dd, "districts")
# validation: all 1,830 cells with both interpreters' labels (3 rounds)
U1 = f"{LABELS_DIR}/"
rows = []
for rnd, d in [(1, "validation"), (2, "validation_round2")]:
    k = pd.read_csv(P + f"{d}/analyst_only/validation_key.csv")
    g = gpd.read_file(P + f"{d}/validation_cells.gpkg")[["cell_id", "geometry"]]
    g = g.merge(
        k[
            ["cell_id"]
            + [
                c
                for c in k.columns
                if c in ("map_class_2023_oof", "stratum", "stratum_weight", "N_h")
            ]
        ],
        on="cell_id",
    )
    # Add each interpreter's class label and image date per epoch, then their DUF yes/no answer (round 3).
    for i in ["KO", "YB"]:
        L = pd.read_csv(U1 + f"{d}/validation_labels_{i}.csv").set_index("cell_id")
        for e in EP:
            g[f"{i}_{e}"] = L.loc[g.cell_id, f"label_{e}"].values
            g[f"{i}_dt{e}"] = L.loc[g.cell_id, f"image_date_{e}"].astype(str).values
        D = pd.read_csv(
            P + f"validation_broad/returned/broad_labels_{i}.csv",
            keep_default_na=False,
            dtype=str,
        ).set_index("cell_id")
        for e in EP:
            g[f"{i}_duf{e}"] = D.loc[g.cell_id, f"duf_{e}"].values
    g["round"] = rnd
    g["design"] = (
        "stratified by 2023 OOF XGBoost map"
        if rnd == 1
        else "stratified by strict map and 2017-26 change"
    )
    rows.append(g.to_crs(6933))
# Merge rounds 1 and 2 and give the sampling-design columns clear names.
V = pd.concat(rows, ignore_index=True)
V = V.rename(
    columns={
        "map_class_2023_oof": "stratum1",
        "stratum_weight": "w_strat1",
        "stratum": "stratum2",
        "N_h": "N_h2",
    }
)
save(gpd.GeoDataFrame(V, crs=6933), "validation_cells_1830")
V.drop(columns="geometry").to_csv(
    O + "03_validation/validation_labels_all_rounds.csv", index=False
)
gpd.GeoDataFrame(V, crs=6933).to_crs(4326).to_file(
    O + "03_validation/validation_cells_1830.kml", driver="KML"
)
# Copy tables, protocols, figures and code into the package.
for f in glob.glob(P + "tables/*"):
    shutil.copy(f, O + "04_tables/")
for f in ["scale_sensitivity.json"]:
    shutil.copy(f"{WORK_ROOT}/" + f, O + "04_tables/")
for s, t in [
    ("validation/VALIDATION_PROTOCOL.docx", "protocol_round1.docx"),
    ("validation_round2/VALIDATION_PROTOCOL.docx", "protocol_round2.docx"),
    (
        "validation_broad/BROAD_LAYER_PROTOCOL.docx",
        "protocol_round3_deprived_fabric.docx",
    ),
]:
    shutil.copy(P + s, O + "05_protocols/" + t)
for f in glob.glob(P + "figures/*.png"):
    shutil.copy(f, O + "06_figures/")
for f in glob.glob(f"{CODE_DIR}/*.py"):
    shutil.copy(f, O + "07_code/")
print("done")
