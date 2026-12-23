# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Round 3 (attribute-only): add yes/no informal settlements to the 1,830 cells already labelled.
Prefill: interpreter's code 1 -> N, code 3 -> Y (the narrow informal class is always informal settlements), 9/missing -> '-'. Only code-2 epochs are blank.

Stage: 14 (validation round 3: the informal settlements attribute). Accra.
Why:     rounds 1 and 2 labelled a narrow visual informal class. The maps cover more than that, so the
         interpreters went back to the same cells and answered yes/no "informal settlements".
Inputs:  round-1 and round-2 keys and labels (validate_visual.py, validate_round2.py) and their cell files.
Outputs: {OUT_DIR}/validation_informal/informal_labels_KO.csv and _YB.csv (each interpreter's own sheet),
         informal_cells.gpkg and informal_cells.kml (only the cells that still need an answer).
Only cells an interpreter coded 2 (formal/other built) need a new answer: code 1 is always "N" and code 3 always "Y".
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, io, contextlib, numpy as np, pandas as pd, geopandas as gpd

# Importing the validation scripts runs them; their printed output is hidden here.
with contextlib.redirect_stdout(io.StringIO()):
    import validate_visual as V1, validate_round2 as V2
OUT = f"{OUT_DIR}/validation_informal/"
import os

os.makedirs(OUT, exist_ok=True)
E = [2017, 2020, 2023, 2026]
need = set()  # cells that at least one interpreter must open
stats = {}
# One sheet per interpreter, prefilled with that interpreter's own earlier codes.
for i in ["KO", "YB"]:
    rows = []
    for V, rnd in [(V1, 1), (V2, 2)]:
        df = V.key[["cell_id"]].copy()
        src = pd.read_csv(
            f"{OUT_DIR}/{'validation' if rnd == 1 else 'validation_round2'}/validation_labels.csv"
        ).set_index("cell_id")
        df["round"] = rnd
        df["lon"] = src.loc[df.cell_id, "lon"].values
        df["lat"] = src.loc[df.cell_id, "lat"].values
        for e in E:
            l = V.lab(i, e)
            df[f"your_code_{e}"] = np.where(np.isfinite(l), l + 1, 9).astype(
                int
            )  # lab() is 0/1/2 -> codes 1/2/3
        rows.append(df)
    D = pd.concat(rows, ignore_index=True)
    for e in E:
        c = D[f"your_code_{e}"]
        D[f"informal_{e}"] = np.select([c == 1, c == 3, c == 2], ["N", "Y", ""], "-")  # prefill: code 1 -> N, code 3 -> Y, code 2 -> blank (to answer), 9 -> '-'
        D[f"informal_conf_{e}"] = ""
    D["notes"] = ""
    D["interpreter"] = i
    D = D[
        ["cell_id", "round", "lon", "lat"]
        + [f"{p}_{e}" for e in E for p in ["your_code", "informal", "informal_conf"]]
        + ["interpreter", "notes"]
    ]
    todo = (D[[f"informal_{e}" for e in E]] == "").any(axis=1)  # rows with at least one blank answer
    need |= set(D.cell_id[todo])
    stats[i] = dict(
        cells_to_open=int(todo.sum()),
        cell_epochs_to_answer=int((D[[f"informal_{e}" for e in E]] == "").values.sum()),
    )
    D.to_csv(OUT + f"informal_labels_{i}.csv", index=False)
print(stats)
# Polygons of the cells to open, for Google Earth (KML) and QGIS (GeoPackage).
G = pd.concat(
    [
        gpd.read_file(f"{OUT_DIR}/{d}/validation_cells.gpkg")
        for d in ["validation", "validation_round2"]
    ]
)
G = G[G.cell_id.isin(need)][["cell_id", "geometry"]].sort_values("cell_id")
G.to_file(OUT + "informal_cells.gpkg", driver="GPKG")
G.to_crs(4326).to_file(OUT + "informal_cells.kml", driver="KML")
print(len(G))
