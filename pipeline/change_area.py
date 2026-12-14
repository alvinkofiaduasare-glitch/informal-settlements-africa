# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Per-epoch areas, transitions, intensity analysis, per-district and distance-ring statistics,
and Olofsson et al. (2014) stratified area estimation for 2023.
usage: change_area.py PRED_PREFIX OOF_NPY   e.g. pred_s2-s1-ctx_XGB  oofall_s2-s1-ctx_XGB.npy

Stage: 9 (map-based area and change statistics) and 10 (drawing the round-1 validation sample). Accra.
Inputs:  6-band map files {WORK_ROOT}/<PRED_PREFIX>_<year>.tif, districts and context layers, and
         optionally the 2023 out-of-fold map (OOF_NPY) with ref_full_2023.npy.
Outputs: {WORK_ROOT}/change_<prefix>.json (areas, transitions, intensity analysis, rings, Olofsson estimate),
         district_stats_<prefix>.csv, and validation_sample_<prefix>.csv (the 1,100 cells for visual checking).
Note:    map-based change is reported for description only; the study's change estimates come from the
         labelled samples (validate_*.py), because map differencing overstated change.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, pandas as pd, rasterio, geopandas as gpd
from common import *

PFX = sys.argv[1]  # map series, e.g. pred_s2-s1_pooled_XGB
OOF = sys.argv[2] if len(sys.argv) > 2 else None  # 2023 out-of-fold map; needed for the Olofsson estimate and the sample
EPS = [2017, 2020, 2023, 2026]
CL = {0: "non-built", 1: "formal/other built", 2: "informal"}
maps = {}
unc = {}
for e in EPS:
    with rasterio.open(f"{WORK_ROOT}/{PFX}_{e}.tif") as r:
        a = r.read()
        maps[e] = a[5]  # band 6 = class
        unc[e] = a[3]  # band 4 = spread of P(informal) across fold models
with rasterio.open(f"{ROOT}/obt/obt100_2023.tif") as r:
    valid = r.read(5) >= 0.9  # cells with building-data coverage
# Use only cells mapped in all four epochs, so areas are comparable through time.
common = valid & np.all([np.isfinite(maps[e]) & (maps[e] != 255) for e in EPS], 0)
for e in EPS:
    maps[e] = np.where(common, maps[e], 255).astype("uint8")
dist = gpd.read_file(f"{WORK_ROOT}/districts.gpkg")  # district polygons and the district number of each cell (anchors.py)
dr = np.load(f"{WORK_ROOT}/district100.npy")
with rasterio.open(f"{WORK_ROOT}/context.tif") as r:
    dcbd = r.read(4)
ring = np.digitize(dcbd, [5, 10, 20, 30])  # distance ring from the centre: 0-5, 5-10, 10-20, 20-30, >30 km
RN = ["0-5 km", "5-10 km", "10-20 km", "20-30 km", ">30 km"]
R = {}
# 1 areas per epoch (km2; 1 cell = 0.01 km2)
R["area"] = {e: {CL[c]: float((maps[e] == c).sum() / 100) for c in CL} for e in EPS}
R["informal_share_of_built"] = {
    e: float((maps[e] == 2).sum() / max(((maps[e] == 1) | (maps[e] == 2)).sum(), 1))
    for e in EPS
}
# mean ensemble SD inside informal cells
R["mean_sd_informal"] = {e: float(np.nanmean(unc[e][maps[e] == 2])) for e in EPS}
# 2 transitions & intensity analysis (Aldwaik & Pontius 2012)
T = {}
IA = {}
for a, b in zip(EPS[:-1], EPS[1:]):
    m = common
    ct = (  # from-to table in km2
        pd.crosstab(
            pd.Series(maps[a][m], name=str(a)).map(CL),
            pd.Series(maps[b][m], name=str(b)).map(CL),
        )
        / 100
    )
    T[f"{a}-{b}"] = ct.round(2).to_dict()
    yrs = b - a
    tot = m.sum() / 100
    changed = (maps[a][m] != maps[b][m]).sum() / 100
    S = changed / tot / yrs * 100  # interval change intensity: % of the area changing per year
    cat = {}
    for c, n in CL.items():
        ga = ((maps[a][m] != c) & (maps[b][m] == c)).sum() / 100
        lo = ((maps[a][m] == c) & (maps[b][m] != c)).sum() / 100
        cat[n] = {
            "gain_km2": ga,
            "loss_km2": lo,
            "gain_intensity_pct_yr": ga
            / max((maps[b][m] == c).sum() / 100, 1e-9)
            / yrs
            * 100,
            "loss_intensity_pct_yr": lo
            / max((maps[a][m] == c).sum() / 100, 1e-9)
            / yrs
            * 100,
        }
    # transition level: where do informal gains come from (intensity relative to source category size)
    src = {}
    for c, n in CL.items():
        if c == 2:
            continue
        tr = ((maps[a][m] == c) & (maps[b][m] == 2)).sum() / 100
        src[n] = {
            "km2": tr,
            "intensity_pct_yr": tr
            / max((maps[a][m] == c).sum() / 100, 1e-9)
            / yrs
            * 100,
        }
    # If gains were spread evenly over all non-informal land, this is the intensity they would have.
    unif = (
        ((maps[a][m] != 2) & (maps[b][m] == 2)).sum()
        / 100
        / max((maps[a][m] != 2).sum() / 100, 1e-9)
        / yrs
        * 100
    )
    IA[f"{a}-{b}"] = {
        "interval_change_pct_yr": S,
        "category": cat,
        "informal_gain_sources": src,
        "uniform_transition_intensity_to_informal": unif,
    }
R["transitions"] = T
R["intensity"] = IA
# 3 per district and ring
rows = []
for i, nm in enumerate(dist.name, 1):
    m = (dr == i) & common
    if m.sum() < 100:  # skip districts with less than 1 km2 in the window
        continue
    row = {"district": nm, "cells": int(m.sum())}
    for e in EPS:
        row[f"inf_km2_{e}"] = (maps[e][m] == 2).sum() / 100
        row[f"built_km2_{e}"] = ((maps[e][m] == 1) | (maps[e][m] == 2)).sum() / 100
    rows.append(row)
dd = pd.DataFrame(rows)
dd["inf_change_17_26_km2"] = dd.inf_km2_2026 - dd.inf_km2_2017
dd.sort_values("inf_km2_2023", ascending=False).to_csv(
    f"{WORK_ROOT}/district_stats_{PFX}.csv", index=False
)
rr = []
for k, nm in enumerate(RN):
    m = (ring == k) & common
    row = {"ring": nm}
    for e in EPS:
        row[f"inf_km2_{e}"] = (maps[e][m] == 2).sum() / 100
    rr.append(row)
R["rings"] = rr
# 4 Olofsson stratified estimator for 2023 using the out-of-fold map and the full-coverage reference
if OOF:
    oo = np.load(f"{WORK_ROOT}/{OOF}")[0].reshape(H100, W100)
    ref = np.load(f"{WORK_ROOT}/ref_full_2023.npy")
    ok = (oo != 255) & (ref != 255) & valid
    mp = oo[ok].astype(int)
    rf = ref[ok].astype(int)
    rng = np.random.default_rng(7)
    nh = {0: 400, 1: 400, 2: 300}  # sample size per map stratum: non-built, formal, informal (1,100 cells)
    Wh = {h: (mp == h).mean() for h in nh}  # stratum weight = share of the map in each class
    samp = []
    for h, n in nh.items():
        idx = rng.choice(np.flatnonzero(mp == h), n, replace=False)
        samp.append(idx)
    samp = np.concatenate(samp)
    m_s = mp[samp]
    r_s = rf[samp]
    # Estimated area proportions p[map class, reference class] (Olofsson et al. 2014, eq. 4).
    p = np.zeros((3, 3))
    for h in nh:
        s = m_s == h
        for j in range(3):
            p[h, j] = Wh[h] * np.mean(r_s[s] == j)
    Atot = ok.sum() / 100
    est = {}
    for j in range(3):
        pj = p[:, j].sum()
        se = np.sqrt(  # standard error of the area proportion of class j
            sum(
                Wh[h] ** 2
                * np.mean(r_s[m_s == h] == j)
                * (1 - np.mean(r_s[m_s == h] == j))
                / (nh[h] - 1)
                for h in nh
            )
        )
        ua = p[j, j] / p[j, :].sum()
        pa = p[j, j] / pj
        est[CL[j]] = {
            "map_area_km2": float(Wh[j] * Atot),
            "adjusted_area_km2": float(pj * Atot),
            "ci95_km2": float(1.96 * se * Atot),
            "UA": float(ua),
            "PA": float(pa),
        }
    est["OA"] = float(np.trace(p))
    est["n_sample"] = {CL[h]: n for h, n in nh.items()}
    # census (all cells) for comparison: the reference exists wall-to-wall, so the true reference area is known
    est["reference_area_km2_all_cells"] = {
        CL[j]: float((rf == j).sum() / 100) for j in range(3)
    }
    R["olofsson_2023"] = est
    # export the sample for independent visual verification
    from pyproj import Transformer

    # Centre coordinates of the sampled cells; this file feeds make_validation_pack.py.
    rows_, cols_ = np.divmod(np.flatnonzero(ok)[samp], W100)
    x = X0 + 50 + 100 * cols_
    y = Y1 - 50 - 100 * rows_
    lon, lat = Transformer.from_crs(CRS, 4326, always_xy=True).transform(x, y)
    pd.DataFrame(
        {
            "id": range(len(samp)),
            "lon": lon,
            "lat": lat,
            "map_class_2023": [CL[v] for v in m_s],
            "stratum_weight": [Wh[v] for v in m_s],
            "silver_ref_2023": [CL[v] for v in r_s],
            "visual_label_2017": "",
            "visual_label_2020": "",
            "visual_label_2023": "",
            "visual_label_2026": "",
            "confidence_1to3": "",
            "notes": "",
        }
    ).to_csv(f"{WORK_ROOT}/validation_sample_{PFX}.csv", index=False)
json.dump(R, open(f"{WORK_ROOT}/change_{PFX}.json", "w"), indent=1, default=float)
print(
    json.dumps(
        {k: R[k] for k in ["area", "informal_share_of_built", "mean_sd_informal"]},
        indent=1,
        default=float,
    )
)
if OOF:
    print(json.dumps(R["olofsson_2023"], indent=1, default=float))
print(json.dumps(R["intensity"], indent=1, default=float)[:3000])
