# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Prepare the web map data: Web Mercator overlays, query grids, validation cells and statistics.

Stage: 18 (web map data; run after build_release.py, then get_districts.py and prepare_districts.py).
Inputs:  the DUF and core class/probability maps of every city, the validation cells and labels,
         Accra tables (deliverables_accra/04_tables) and the transfer scores in {MULTI_DIR}.
Outputs: {WEB_DATA}/cities.json (list of cities, bounds, notes) and per city in {WEB_DATA}/<city>/:
         classes_<year>.png, classes_zs_<year>.png, core_<year>.png, prob_<year>.png (Web Mercator overlays),
         query_<year>.png (values read by the map on click), validation_cells.geojson and stats.json.
Run:     python release/prepare_webmap_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import *  # noqa: E402,F403
import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.warp import (
    Resampling,
    calculate_default_transform,
    reproject,
    transform_bounds,
)

UP = f"{LABELS_DIR}/multicity"
OUT = f"{WEB_DATA}"
EPOCHS = [2017, 2020, 2023, 2026]

# City list shown in the atlas. role: development (Accra), test (labelled) or unlabelled; note is shown on the city card.
CITIES = {
    "accra": dict(
        name="Accra",
        country="Ghana",
        role="development",
        region="West Africa",
        note="Development site. Models were trained and tuned here with a silver reference and 1,830 visually labelled cells.",
    ),
    "kumasi": dict(
        name="Kumasi",
        country="Ghana",
        role="test",
        region="West Africa",
        note="Labelled test city, 500 cells. Same country as the development site.",
    ),
    "lagos": dict(
        name="Lagos",
        country="Nigeria",
        role="test",
        region="West Africa",
        note="Labelled test city, 500 cells. Window cut to 25 km half-width for disk space.",
    ),
    "nairobi": dict(
        name="Nairobi",
        country="Kenya",
        role="test",
        region="East Africa",
        note="Labelled test city, 500 cells.",
    ),
    "dar": dict(
        name="Dar es Salaam",
        country="Tanzania",
        role="test",
        region="East Africa",
        note="Labelled test city, 500 cells. Zero-shot maps undercount deprived fabric here.",
    ),
    "capetown": dict(
        name="Cape Town",
        country="South Africa",
        role="test",
        region="Southern Africa",
        note="Labelled test city, 500 cells. The only test city with detectable growth 2017 to 2026.",
    ),
    "juba": dict(
        name="Juba",
        country="South Sudan",
        role="test",
        region="East Africa",
        note="Labelled data-poor test city, 500 cells.",
    ),
    "kano": dict(
        name="Kano",
        country="Nigeria",
        role="unlabelled",
        region="West Africa",
        note="Mapped but not labelled. Maps are unvalidated.",
    ),
    "tamale": dict(
        name="Tamale",
        country="Ghana",
        role="unlabelled",
        region="West Africa",
        note="Data-poor city, mapped but not labelled. Maps are unvalidated.",
    ),
    "monrovia": dict(
        name="Monrovia",
        country="Liberia",
        role="unlabelled",
        region="West Africa",
        note="Data-poor city, mapped but not labelled. Weak building data. Maps are unvalidated.",
    ),
}
LABELLED = ["kumasi", "lagos", "nairobi", "dar", "capetown", "juba"]

# RGBA colours for the overlays (validated categorical palette)
C_BUILT = (63, 111, 168, 255)  # formal / other built
C_DUF = (217, 150, 43, 255)  # deprived/unplanned fabric
C_CORE = (178, 45, 30, 255)  # core informal settlement
RAMP = [(253, 240, 213), (245, 196, 120), (217, 150, 43), (160, 90, 20), (95, 45, 10)]


# Map files per city: "duf" is the map shown (pooled 6-city model outside Accra), "duf_zs" the zero-shot map.
def sources(city):
    if city == "accra":
        base = f"{OUT_DIR}/deliverables_accra/01_rasters"
        return {
            "duf": f"{base}/deprived_fabric_{{e}}.tif",
            "core": f"{base}/core_informal_{{e}}.tif",
        }
    base = f"{MULTI_DIR}/{city}/maps"
    return {
        "duf": f"{base}/duf_pooled_{{e}}.tif",
        "duf_zs": f"{base}/deprived_fabric_{{e}}.tif",
        "core": f"{base}/core_informal_{{e}}.tif",
    }


def read_pc(path):
    """Return (probability of the target class, class band, profile)."""
    with rasterio.open(path) as r:
        a = r.read()
        names = list(r.descriptions)
        prof = dict(
            crs=r.crs,
            transform=r.transform,
            width=r.width,
            height=r.height,
            bounds=r.bounds,
        )
    cls = a[-1]
    if "p_deprived_unplanned_fabric" in names:
        p = a[names.index("p_deprived_unplanned_fabric")]
    else:
        p = a[0]
    return p, cls, prof


# Reproject one band to Web Mercator (EPSG:3857), the projection of web map tiles. Nearest neighbour
# keeps class values intact.
def warp(arr, prof, dst_tr, W, H, fill):
    out = np.full((H, W), fill, dtype="float32")
    reproject(
        arr.astype("float32"),
        out,
        src_transform=prof["transform"],
        src_crs=prof["crs"],
        dst_transform=dst_tr,
        dst_crs="EPSG:3857",
        resampling=Resampling.nearest,
        src_nodata=None,
        dst_nodata=fill,
    )
    return out


# Colour a probability with the orange ramp; values under 0.1 are transparent.
def ramp(p):
    xs = np.linspace(0.1, 1.0, len(RAMP))
    rgb = np.stack([np.interp(p, xs, [c[i] for c in RAMP]) for i in range(3)], -1)
    a = np.where(p >= 0.1, 230, 0)
    return np.dstack([rgb, a]).astype("uint8")


# Write an RGBA image as a compressed PNG.
def save_png(rgba, path):
    Image.fromarray(rgba).save(path, optimize=True)


# Consensus of two interpreters: the shared label, "disagree", or None if either is missing.
def consensus(a, b):
    if pd.isna(a) or pd.isna(b):
        return None
    return a if a == b else "disagree"


def labels_city(city):
    """Validation cells with both interpreters' labels, in WGS84."""
    if city == "accra":
        src = f"{OUT_DIR}/deliverables_accra/02_vectors/shapefiles/validation_cells_1830.shp"
        g = gpd.read_file(src)
        rows = []
        for _, r in g.iterrows():
            d = {"id": r.cell_id}
            for e in EPOCHS:
                for who in ["KO", "YB"]:
                    c = r.get(f"{who}_{e}")
                    d[f"{who}_c{e}"] = None if pd.isna(c) else int(c)
                    f = r.get(f"{who}_duf{e}")
                    d[f"{who}_d{e}"] = None if pd.isna(f) else str(f)
            rows.append(d)
        g = gpd.GeoDataFrame(rows, geometry=g.geometry.values, crs=g.crs)
    elif city in LABELLED:
        g = gpd.read_file(f"{MULTI_DIR}/{city}/validation/validation_cells.gpkg")[
            ["cell_id", "geometry"]
        ]
        g = g.rename(columns={"cell_id": "id"})
        for who in ["KO", "YB"]:
            L = pd.read_csv(f"{UP}/{city}/validation/validation_labels_{who}.csv")
            keep = {"cell_id": "id"}
            for e in EPOCHS:
                keep[f"label_{e}"] = f"{who}_c{e}"
                keep[f"duf_{e}"] = f"{who}_d{e}"
            g = g.merge(L[list(keep)].rename(columns=keep), on="id", how="left")
    else:
        return None
    for e in EPOCHS:
        for who in ["KO", "YB"]:
            g[f"{who}_c{e}"] = g[f"{who}_c{e}"].map(
                lambda v: None if pd.isna(v) else int(v)
            )
            # DUF answers reduced to one capital letter: Y or N
            g[f"{who}_d{e}"] = g[f"{who}_d{e}"].map(
                lambda v: None if pd.isna(v) else str(v).strip().upper()[:1]
            )
        g[f"cons_c{e}"] = [
            consensus(a, b) for a, b in zip(g[f"KO_c{e}"], g[f"YB_c{e}"])
        ]
        g[f"cons_d{e}"] = [
            consensus(a, b) for a, b in zip(g[f"KO_d{e}"], g[f"YB_d{e}"])
        ]
    g = g.to_crs(4326)
    g["geometry"] = g.geometry.simplify(0)  # drop duplicate vertices
    return g


# Statistics for the city panel: map areas, sample-based area estimates and accuracy (F1).
def stats_city(city, areas):
    s = {"map_area_km2": areas}
    if city == "accra":
        t = f"{OUT_DIR}/deliverables_accra/04_tables"
        ba = pd.read_csv(f"{t}/broad_area.csv")
        ba = ba[(ba.reference == "consensus") & (ba.variable == "DUF")]
        st = json.load(open(f"{t}/strict_final.json"))["combined_areas"]
        s["sample_area_km2"] = {
            "duf": {
                str(int(r.epoch)): [round(r.km2, 1), round(r.ci, 1)]
                for r in ba.itertuples()
            },
            "core": {
                e: [
                    round(v["consensus"]["combined"], 1),
                    round(v["consensus"]["ci"], 1),
                ]
                for e, v in st.items()
            },
            "note": "Stratified estimates from consensus labels, 95% CI half-width.",
        }
        acc = pd.read_csv(f"{t}/broad_accuracy.csv")
        acc = acc[acc.reference == "consensus"]
        s["accuracy"] = {
            "kind": "accra",
            "rows": [
                {
                    "map": m,
                    **{
                        str(int(r.epoch)): round(r.F1_comb, 2)
                        for r in acc[acc["map"] == m].itertuples()
                    },
                }
                for m in [
                    "Broad ensemble (map)",
                    "Broad XGBoost",
                    "Broad U-Net",
                    "Strict final",
                ]
            ],
            "note": "F1 against consensus visual labels (both validation rounds, Stehman weights).",
        }
    elif city in LABELLED:
        # Transfer cities: F1 per test arm (zero-shot, leave-one-city-out, local, combined, learning curve).
        ad = pd.read_csv(f"{MULTI_DIR}/transfer_scores_adaptation.csv")
        ad = ad[ad.city == city]
        arms = ["ZS", "LOCO", "LOCAL", "LOCO+LOC", "LC_25", "LC_50", "LC_100", "LC_200"]
        s["accuracy"] = {
            "kind": "transfer",
            "duf": {
                a: round(float(ad[(ad.target == "duf") & (ad.arm == a)].F1.mean()), 2)
                for a in arms
            },
            "core": {
                a: round(float(ad[(ad.target == "core") & (ad.arm == a)].F1.mean()), 2)
                for a in arms
            },
            "note": "F1 against consensus labels, mean of epochs and repeats.",
        }
        ch = pd.read_csv(f"{MULTI_DIR}/sample_area_change_2017_2026.csv")  # sample estimates of area in 2017 and 2026 and their change
        ch = ch[ch.city == city]
        s["sample_area_km2"] = {
            lay: {
                "2017": [r.area2017, round(1.96 * r.se2017, 1)],
                "2026": [r.area2026, round(1.96 * r.se2026, 1)],
                "change": [
                    r.change,
                    round(r.change_ci_lo, 1),
                    round(r.change_ci_hi, 1),
                ],
            }
            for lay, r in ((r.layer, r) for r in ch.itertuples())
        }
        s["sample_area_km2"]["note"] = (
            "Sample estimates from consensus labels, 95% CI half-width."
        )
    return s


def main():
    os.makedirs(OUT, exist_ok=True)
    index = []
    for city, meta in CITIES.items():
        od = f"{OUT}/{city}"
        os.makedirs(od, exist_ok=True)
        src = sources(city)
        _, _, prof = read_pc(src["duf"].format(e=2023))
        # Web Mercator grid that covers the city map window
        dst_tr, W, H = calculate_default_transform(
            prof["crs"], "EPSG:3857", prof["width"], prof["height"], *prof["bounds"]
        )
        b = transform_bounds(
            "EPSG:3857",
            "EPSG:4326",
            dst_tr.c,
            dst_tr.f + dst_tr.e * H,
            dst_tr.c + dst_tr.a * W,
            dst_tr.f,
        )
        bounds = [[b[1], b[0]], [b[3], b[2]]]  # [[south, west], [north, east]] as Leaflet expects
        areas = {}
        for e in EPOCHS:
            p_duf, c_duf, pr = read_pc(src["duf"].format(e=e))
            p_core, c_core, _ = read_pc(src["core"].format(e=e))
            valid = c_duf != 255
            areas[str(e)] = {  # 100 m equal-area cells = 1 ha each
                "built": round(float(((c_duf == 1) | (c_duf == 2)).sum()) / 100, 1),
                "duf": round(float((c_duf == 2).sum()) / 100, 1),
                "core": round(float((c_core == 2).sum()) / 100, 1),
            }
            # DUF class, core class and both probabilities on the Web Mercator grid
            wc = warp(np.where(valid, c_duf, 255), pr, dst_tr, W, H, 255)
            wk = warp(c_core, pr, dst_tr, W, H, 255)
            wp = np.nan_to_num(warp(p_duf, pr, dst_tr, W, H, 0))
            wq = np.nan_to_num(warp(p_core, pr, dst_tr, W, H, 0))
            rgba = np.zeros((H, W, 4), "uint8")
            # Overlay images: built/DUF classes, core informal, and DUF probability.
            rgba[wc == 1] = C_BUILT
            rgba[wc == 2] = C_DUF
            save_png(rgba, f"{od}/classes_{e}.png")
            rgba = np.zeros((H, W, 4), "uint8")
            rgba[wk == 2] = C_CORE
            save_png(rgba, f"{od}/core_{e}.png")
            save_png(ramp(np.where(wc == 255, 0, wp)), f"{od}/prob_{e}.png")
            # query grid: R = DUF class + 3 * core flag (255 = no data), G = p(DUF), B = p(core)
            r = np.where(wc == 255, 255, wc + 3 * (wk == 2)).astype("uint8")
            q = np.dstack(
                [
                    r,
                    np.round(np.clip(wp, 0, 1) * 250),
                    np.round(np.clip(wq, 0, 1) * 250),
                ]
            ).astype("uint8")
            save_png(q, f"{od}/query_{e}.png")
            # Transfer cities also get the zero-shot map, so users can compare it with the pooled model.
            if "duf_zs" in src:
                p_zs, c_zs, pz = read_pc(src["duf_zs"].format(e=e))
                areas[str(e)]["duf_zero_shot"] = round(
                    float((c_zs == 2).sum()) / 100, 1
                )
                wz = warp(c_zs, pz, dst_tr, W, H, 255)
                rgba = np.zeros((H, W, 4), "uint8")
                rgba[wz == 1] = C_BUILT
                rgba[wz == 2] = C_DUF
                save_png(rgba, f"{od}/classes_zs_{e}.png")
        g = labels_city(city)
        if g is not None:
            g.to_file(
                f"{od}/validation_cells.geojson",
                driver="GeoJSON",
                COORDINATE_PRECISION=6,
            )
        st = stats_city(city, areas)
        json.dump(st, open(f"{od}/stats.json", "w"), indent=1)
        # entry for this city in cities.json
        index.append(
            {
                "id": city,
                **meta,
                "bounds": bounds,
                "size": [W, H],
                "has_zero_shot": "duf_zs" in src,
                "n_cells": 0 if g is None else int(len(g)),
                "center": [
                    (bounds[0][0] + bounds[1][0]) / 2,
                    (bounds[0][1] + bounds[1][1]) / 2,
                ],
            }
        )
        print(city, W, H, areas, flush=True)
    json.dump(
        {"epochs": EPOCHS, "cities": index}, open(f"{OUT}/cities.json", "w"), indent=1
    )


if __name__ == "__main__":
    main()
