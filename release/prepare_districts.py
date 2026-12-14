# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""District-level statistics for the web map: built-up, deprived/unplanned fabric (DUF) and core
informal area per administrative unit and epoch, from the 100 m map products.

Units come from Overture Maps divisions (get_districts.py). The second administrative level is used
where it splits the city; Cape Town and Juba use named neighbourhoods instead.

Stage: 18 (web map districts; step 2 of 2, after get_districts.py).
Inputs:  {DATA_ROOT}/districts/<city>.parquet, the 100 m class maps of each city (Accra: deliverables_accra rasters;
         other cities: pooled DUF, zero-shot DUF and core maps in {MULTI_DIR}/<city>/maps), {WEB_DATA}/cities.json.
Outputs: {WEB_DATA}/<city>/districts.geojson (km2 per unit and epoch: b = built, d = DUF, z = zero-shot DUF,
         c = core informal) and unit_name / n_units added to cities.json.
Run:     python release/prepare_districts.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import *  # noqa: E402,F403
import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from shapely.geometry import box  # noqa: E402

EPOCHS = [2017, 2020, 2023, 2026]
# Overture subtype used as the district unit; "county" (second admin level) unless listed here
LEVEL = {"capetown": "neighborhood", "juba": "neighborhood"}
# what the units are called locally, shown in the web map
UNIT_NAME = {
    "accra": "District assemblies", "kumasi": "District assemblies", "tamale": "District assemblies",
    "lagos": "Local government areas", "kano": "Local government areas",
    "nairobi": "Sub-counties", "dar": "Municipal councils", "monrovia": "Districts",
    "capetown": "Wards", "juba": "Neighbourhoods",
}


# File patterns of the class maps per city. "d" = DUF map shown in the atlas (pooled 6-city model outside Accra),
# "z" = zero-shot DUF, "c" = core informal.
def maps(city):
    if city == "accra":
        b = f"{OUT_DIR}/deliverables_accra/01_rasters"
        return {"d": f"{b}/deprived_fabric_{{e}}.tif", "c": f"{b}/core_informal_{{e}}.tif"}
    b = f"{MULTI_DIR}/{city}/maps"
    return {"d": f"{b}/duf_pooled_{{e}}.tif", "z": f"{b}/deprived_fabric_{{e}}.tif", "c": f"{b}/core_informal_{{e}}.tif"}


# Read the last band (the class band) of a map with its grid.
def cls(path):
    with rasterio.open(path) as r:
        return r.read(r.count), r.transform, r.crs, r.shape


meta = json.load(open(f"{WEB_DATA}/cities.json"))
for C in meta["cities"]:
    city = C["id"]
    src = maps(city)
    a, tr, crs, shape = cls(src["d"].format(e=2023))
    win = box(tr.c, tr.f + tr.e * shape[0], tr.c + tr.a * shape[1], tr.f)  # outline of the city map window
    g = gpd.read_parquet(f"{DATA_ROOT}/districts/{city}.parquet")
    g = g[(g["class"] != "maritime") & (g["subtype"] == LEVEL.get(city, "county"))].copy()  # land units of the chosen level only
    g["name"] = g["names"].map(lambda n: (n or {}).get("primary") or "Unnamed")
    g = g.set_geometry(g.geometry.make_valid()).to_crs(crs)
    g["geometry"] = g.geometry.intersection(win)
    g = g[~g.geometry.is_empty]
    g["area_km2"] = g.geometry.area / 1e6
    g = g[g.area_km2 >= 0.5].reset_index(drop=True)  # drop slivers under 0.5 km2 left by clipping to the window
    idx = rasterize([(geom, i + 1) for i, geom in enumerate(g.geometry)], out_shape=shape, transform=tr, fill=0, dtype="int32")  # district number of every 100 m cell (0 = outside every unit)
    # cells outside every unit: keep them as one remainder unit when much built-up land falls there
    rows = {i: {} for i in range(len(g) + 1)}
    for e in EPOCHS:
        d, *_ = cls(src["d"].format(e=e))
        c, *_ = cls(src["c"].format(e=e))
        z = cls(src["z"].format(e=e))[0] if "z" in src else None
        n = len(g) + 1
        # Sum cells per district; each 100 m cell is 0.01 km2, hence / 100.
        built = np.bincount(idx.ravel(), weights=((d == 1) | (d == 2)).ravel(), minlength=n) / 100
        duf = np.bincount(idx.ravel(), weights=(d == 2).ravel(), minlength=n) / 100
        core = np.bincount(idx.ravel(), weights=(c == 2).ravel(), minlength=n) / 100
        dz = np.bincount(idx.ravel(), weights=(z == 2).ravel(), minlength=n) / 100 if z is not None else None
        for i in range(n):
            rows[i][f"b{e}"] = round(float(built[i]), 2)
            rows[i][f"d{e}"] = round(float(duf[i]), 2)
            rows[i][f"c{e}"] = round(float(core[i]), 2)
            if dz is not None:
                rows[i][f"z{e}"] = round(float(dz[i]), 2)
    for k in rows[1]:
        g[k] = [rows[i + 1][k] for i in range(len(g))]
    # Share of 2026 built-up land outside every named unit decides whether a remainder unit is added (> 15%).
    total_built = sum(rows[i]["b2026"] for i in rows)
    rest = rows[0]["b2026"]
    if total_built and rest / total_built > 0.15:
        rem = gpd.GeoDataFrame({"name": [f"Rest of {C['name']} (no named unit)"]},
                               geometry=[win.difference(g.geometry.union_all())], crs=crs)
        rem["area_km2"] = rem.geometry.area / 1e6
        for k, v in rows[0].items():
            rem[k] = v
        g = gpd.GeoDataFrame(gpd.pd.concat([g, rem], ignore_index=True), crs=crs)
    g = g[g["b2026"] + g["b2017"] > 0.2].reset_index(drop=True)  # drop units with almost no built-up land
    g["id"] = [f"{city}-{i + 1:03d}" for i in range(len(g))]
    keep = ["id", "name", "area_km2"] + [k for k in rows[1]] + ["geometry"]
    out = g[keep].to_crs(4326)
    out["area_km2"] = out.area_km2.round(1)
    out["geometry"] = out.geometry.simplify(0.0004, preserve_topology=True)  # about 40 m tolerance: smaller files, no visible change at city scale
    out.to_file(f"{WEB_DATA}/{city}/districts.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
    C["unit_name"] = UNIT_NAME[city]
    C["n_units"] = int(len(out))
    cov = 1 - rest / total_built if total_built else 0
    print(city, len(out), f"built covered by named units {cov:.0%}", flush=True)
json.dump(meta, open(f"{WEB_DATA}/cities.json", "w"), indent=1)
