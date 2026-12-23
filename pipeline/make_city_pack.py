# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Blind validation pack for a transfer city (~500 cells), stratified by the zero-shot 2023 maps:
non-built 100, formal/other built 150, informal settlements 250. Interpreters label all four
epochs with the Accra codes (1/2/3/9) AND the informal settlement yes/no attribute in one pass.
The six test-city packs of Dec 2026 split the informal settlement stratum in two (125 + 125) with an auxiliary narrow-informal
map (archive/core_informal/); the stratum sizes N_h in each key keep the estimators correct either way.

Stage: 15 (transfer test: one blind validation pack per city).
Inputs:  {WORK}/informal_2023.tif (zero-shot informal settlement map of the city).
Outputs: {MULTI_DIR}/<city>/validation/: validation_cells.gpkg and .kml, one blank label sheet per interpreter
         (validation_labels_KO.csv, _YB.csv), and analyst_only/validation_key.csv (never sent).
Protocol for the interpreters: docs/protocols/04_transfer_city_labelling.md.
Run:     CITY=kumasi python pipeline/make_city_pack.py
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, os, numpy as np, pandas as pd, geopandas as gpd, rasterio
from shapely.geometry import box
from common import *

OUT = f"{MULTI_DIR}/{CITY}/validation/"
os.makedirs(OUT + "analyst_only", exist_ok=True)
with rasterio.open(f"{WORK}/informal_2023.tif") as r:
    B = r.read(4)
# Stratum of each cell from the zero-shot map: 0 non-built, 1 formal/other built, 2 informal settlements.
strat = np.full(B.shape, -1)
strat[B == 0] = 0
strat[B == 1] = 1
strat[B == 2] = 2
NAMES = [
    "non-built",
    "formal/other built",
    "informal settlements",
]
NS = [100, 150, 250]  # cells drawn per stratum (fewer if a stratum is smaller)
rng = np.random.default_rng(2026)
rows = []
for h, n in enumerate(NS):
    rr, cc = np.where(strat == h)
    k = rng.choice(len(rr), min(n, len(rr)), replace=False)
    for i in k:
        rows.append((h, rr[i], cc[i], int((strat == h).sum())))  # N_h = stratum size, for the estimators
K = pd.DataFrame(rows, columns=["stratum_id", "grid_row", "grid_col", "N_h"])
K["stratum"] = K.stratum_id.map(dict(enumerate(NAMES)))
K = K.sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle so the stratum cannot be guessed from the cell order
pre = CITY[:2].upper()  # cell ids start with the city's first two letters, e.g. KU0001
K["cell_id"] = [f"{pre}{i + 1:04d}" for i in range(len(K))]
K["batch"] = ["B%02d" % (i // 50 + 1) for i in range(len(K))]  # batches of 50 cells
g = gpd.GeoDataFrame(
    K[["cell_id", "batch"]],
    geometry=[
        box(X0 + c * 100, Y1 - (r + 1) * 100, X0 + (c + 1) * 100, Y1 - r * 100)
        for r, c in zip(K.grid_row, K.grid_col)
    ],
    crs=6933,
).to_crs(4326)
K["lon"] = g.geometry.centroid.x.round(6).values
K["lat"] = g.geometry.centroid.y.round(6).values
K.to_csv(OUT + "analyst_only/validation_key.csv", index=False)
g.to_file(OUT + "validation_cells.gpkg", driver="GPKG")
g.to_file(OUT + "validation_cells.kml", driver="KML")
# Blank sheet: for every epoch a code (1/2/3/9), informal settlement yes/no, image date and confidence.
F = K[["cell_id", "batch", "lon", "lat"]].copy()
for e in EPOCHS:
    for c in ["label", "informal", "image_date", "confidence"]:
        F[f"{c}_{e}"] = ""
F["flag"] = ""
F["interpreter"] = ""
F["notes"] = ""
for i in ["KO", "YB"]:
    F.to_csv(OUT + f"validation_labels_{i}.csv", index=False)
print(CITY, len(K), K.groupby("stratum").N_h.first().to_dict())
