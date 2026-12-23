# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Assemble the public data release: processed imagery, map products, vectors and labels per city.

Stage: 18 (data release, step 1; then add_ancillary.py and prepare_webmap_data.py).
Inputs:  per city: harmonised 100 m Sentinel-2 features and Sentinel-1 statistics, the map products (Accra from
         deliverables_accra, other cities from {MULTI_DIR}/<city>/maps), the validation cells and, for the nine
         labelled cities, both interpreters' labels.
Outputs: {RELEASE_DIR}/<city>/ imagery/, maps/, vectors/ (GeoPackage + shapefiles), validation/
Run:     python release/build_release.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import *  # noqa: E402,F403
import os, json, shutil, sys, numpy as np, rasterio, geopandas as gpd, pandas as pd
from rasterio.features import shapes
from shapely.geometry import shape, box

OUT = f"{RELEASE_DIR}"
UP = f"{LABELS_DIR}/multicity"  # returned interpreter labels of the transfer cities
LABELLED = {"kumasi", "lagos", "nairobi", "dar", "capetown", "juba", "kano", "tamale", "monrovia"}  # cities whose labels were returned and are published
CITIES = [
    "accra",
    "kumasi",
    "lagos",
    "nairobi",
    "dar",
    "capetown",
    "juba",
    "kano",
    "tamale",
    "monrovia",
]
NAMES = {
    "accra": "Accra",
    "kumasi": "Kumasi",
    "lagos": "Lagos",
    "nairobi": "Nairobi",
    "dar": "Dar es Salaam",
    "capetown": "Cape Town",
    "juba": "Juba",
    "kano": "Kano",
    "tamale": "Tamale",
    "monrovia": "Monrovia",
}
EP = [2017, 2020, 2023, 2026]
# common GeoTIFF settings (lossless deflate, 256 x 256 tiles)
PROF = dict(
    driver="GTiff",
    compress="deflate",
    zlevel=9,
    tiled=True,
    blockxsize=256,
    blockysize=256,
)


# Write a multi-band GeoTIFF with a description on every band.
def write(path, arr, names, tr, crs, dtype="float32", nodata=None, predictor=3):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    p = dict(
        PROF,
        height=arr.shape[1],
        width=arr.shape[2],
        count=arr.shape[0],
        dtype=dtype,
        crs=crs,
        transform=tr,
        predictor=predictor,
    )
    if nodata is not None:
        p["nodata"] = nodata
    with rasterio.open(path, "w", **p) as d:
        d.write(arr.astype(dtype))
        for i, n in enumerate(names, 1):
            d.set_band_description(i, n)


# Re-write an existing map with the release compression; integer maps use predictor 2.
def copy_tif(src, dst):
    with rasterio.open(src) as r:
        a = r.read()
        write(
            dst,
            a,
            list(r.descriptions),
            r.transform,
            r.crs,
            dtype=a.dtype.name,
            predictor=3 if a.dtype.kind == "f" else 2,
        )


# Sentinel-1 is stored at 20 m: average 5 x 5 blocks to the 100 m grid and add the spatial SD of VV
# (a texture measure).
def s1_100(path, H, W):
    with rasterio.open(path) as r:
        a = r.read()
        n = list(r.descriptions)
    a = a[:, : H * 5, : W * 5].reshape(a.shape[0], H, 5, W, 5)
    m = np.nanmean(a, (2, 4))
    sd = np.nanstd(a[n.index("VV_med")], (1, 3))
    keep = [
        "VV_med",
        "VH_med",
        "VV_std",
        "VH_std",
        "VV_p90p10",
        "VH_p90p10",
        "VVminusVH",
    ]
    return np.stack([m[n.index(k)] for k in keep] + [sd]).astype("float32"), keep + [
        "VV_spatial_sd"
    ]


# Polygons of all cells of one class value in the class band (last band) of a map.
def vectorise(cls_path, value, out, epoch, layer):
    with rasterio.open(cls_path) as r:
        b = r.count
        a = r.read(b)
        tr = r.transform
        crs = r.crs
    m = a == value
    geoms = [
        shape(g) for g, v in shapes(m.astype("uint8"), mask=m, transform=tr) if v == 1
    ]
    g = gpd.GeoDataFrame(
        {"layer": [layer] * len(geoms), "epoch": [epoch] * len(geoms)},
        geometry=geoms,
        crs=crs,
    )
    g["area_ha"] = g.area / 1e4
    return g


log = {}
for c in CITIES:
    # Accra used the top-level folders; the transfer cities have one sub-folder each.
    wk = f"{WORK_ROOT}" if c == "accra" else f"{WORK_ROOT}/{c}"
    dt = f"{DATA_ROOT}" if c == "accra" else f"{DATA_ROOT}/{c}"
    od = f"{OUT}/{c}"
    info = {"name": NAMES[c]}
    # 1 processed imagery: harmonised Sentinel-2 features (100 m) and Sentinel-1 statistics (100 m)
    for e in EP:
        tag = "2026h" if e == 2026 else str(e)  # 2026 = quarterly composites harmonised to annual
        src = f"{wk}/feat_s2_{tag}.tif"
        with rasterio.open(src) as r:
            a = r.read()
            n = list(r.descriptions)
            tr = r.transform
            crs = r.crs
            H, W = r.height, r.width
        write(f"{od}/imagery/s2_features_{e}.tif", a, n, tr, crs)
        s1 = f"{dt}/s1/s1_{e}.tif"
        if os.path.exists(s1):
            b, nn = s1_100(s1, H, W)
            write(
                f"{od}/imagery/s1_features_{e}.tif", b, ["S1_" + x for x in nn], tr, crs
            )
    # 2 map products
    if c == "accra":
        base = f"{OUT_DIR}/deliverables_accra/01_rasters"
        for f in sorted(os.listdir(base)):
            if f.endswith(".tif") and not f.startswith("context"):
                copy_tif(f"{base}/{f}", f"{od}/maps/{f}")
        ids = lambda e: f"{base}/informal_{e}.tif"
    else:
        base = f"{MULTI_DIR}/{c}/maps"
        ren = {  # clearer public names for the transfer-city maps
            "informal": "informal_zero_shot",
            "informal_pooled": "informal_pooled",
            "pred_xgb": "model_xgboost_zero_shot",
        }
        for f in sorted(os.listdir(base)):
            if not f.endswith(".tif") or "2025" in f:  # 2025 was only an intermediate epoch
                continue
            stem, e = f[:-9], f[-8:-4]
            copy_tif(f"{base}/{f}", f"{od}/maps/{ren.get(stem, stem)}_{e}.tif")
        ids = lambda e: f"{base}/informal_pooled_{e}.tif"  # outside Accra the vectors come from the pooled 9-city informal settlement map
    # 3 vectors
    vd = f"{od}/vectors"
    os.makedirs(vd, exist_ok=True)
    parts = []
    for e in EP:
        for path, val, name in [
            (ids(e), 2, "informal"),
            (ids(e), 1, "formal_other_built"),
        ]:
            g = vectorise(path, val, None, e, name)
            parts.append(g)
    allg = pd.concat(parts)
    gpkg = f"{vd}/{c}_map_layers.gpkg"
    if os.path.exists(gpkg):
        os.remove(gpkg)
    # one GeoPackage layer per map layer and epoch; shapefiles (dissolved) for informal settlements only
    for (lay, e), g in allg.groupby(["layer", "epoch"]):
        g = gpd.GeoDataFrame(g, crs=parts[0].crs)
        g.to_file(gpkg, layer=f"{lay}_{e}", driver="GPKG")
        if lay != "formal_other_built":
            sd = f"{vd}/shapefiles"
            os.makedirs(sd, exist_ok=True)
            g.dissolve().explode(index_parts=False).assign(
                area_ha=lambda d: d.area / 1e4
            ).to_file(f"{sd}/{c}_{lay}_{e}.shp")
    with rasterio.open(ids(2023)) as r:
        bb = r.bounds
        crs = r.crs
    # study area = the map window
    sa = gpd.GeoDataFrame({"city": [NAMES[c]]}, geometry=[box(*bb)], crs=crs)
    sa.to_file(f"{vd}/shapefiles/{c}_study_area.shp")
    sa.to_file(gpkg, layer="study_area", driver="GPKG")
    # 4 validation sample and labels (KO_c2017 = class code, KO_i2017 = informal settlement yes/no)
    vdir = f"{od}/validation"
    os.makedirs(vdir, exist_ok=True)
    if c == "accra":
        src = f"{OUT_DIR}/deliverables_accra"
        shutil.copy(
            f"{src}/03_validation/validation_labels_all_rounds.csv",
            f"{vdir}/accra_labels_all_rounds.csv",
        )
        g = gpd.read_file(f"{src}/02_vectors/shapefiles/validation_cells_1830.shp")
    else:
        src = f"{MULTI_DIR}/{c}/validation"
        g = gpd.read_file(f"{src}/validation_cells.gpkg")
        g = g[[x for x in g.columns if x in ("cell_id", "geometry")]]
        for who in ["KO", "YB"]:
            p = f"{UP}/{c}/validation/validation_labels_{who}.csv"
            if c in LABELLED and os.path.exists(p):
                # Rename label columns to KO_c2017 / YB_d2017 etc. so both interpreters fit in one table.
                L = pd.read_csv(p)
                # Returned sheets call the informal settlement answer duf_<year> or informal_<year> (earlier names); publish it as informal_<year>.
                L = L.rename(columns={k: "informal_" + k[4:] for k in L.columns if k.startswith(("duf_", "informal" + "_"))})
                L["interpreter"] = who  # publish initials only, never the interpreters' names
                L.to_csv(f"{vdir}/{c}_labels_{who}.csv", index=False)
                keep = [
                    k
                    for k in L.columns
                    if k == "cell_id" or k.startswith(("label_", "informal_"))
                ]
                ren = {
                    k: f"{who}_{'c' if k.startswith('label_') else 'i'}{k[-4:]}"
                    for k in keep
                    if k != "cell_id"
                }
                g = g.merge(L[keep].rename(columns=ren), on="cell_id", how="left")
    g.to_file(f"{vdir}/{c}_validation_cells.gpkg", driver="GPKG")
    shp_safe(g).to_file(f"{vd}/shapefiles/{c}_validation_cells.shp")
    print(c, "done", flush=True)
