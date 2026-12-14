# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Round 3 (attribute-only): add yes/no 'high-density deprived/unplanned fabric' (DUF) to the 1,830 cells already labelled.
Prefill: interpreter's code 1 -> N, code 3 -> Y (strict is a subset of broad), 9/missing -> '-'. Only code-2 epochs are blank."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, io, contextlib, numpy as np, pandas as pd, geopandas as gpd

with contextlib.redirect_stdout(io.StringIO()):
    import validate_visual as V1, validate_round2 as V2
OUT = f"{OUT_DIR}/validation_broad/"
import os

os.makedirs(OUT, exist_ok=True)
E = [2017, 2020, 2023, 2026]
need = set()
stats = {}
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
        D[f"duf_{e}"] = np.select([c == 1, c == 3, c == 2], ["N", "Y", ""], "-")
        D[f"duf_conf_{e}"] = ""
    D["notes"] = ""
    D["interpreter"] = i
    D = D[
        ["cell_id", "round", "lon", "lat"]
        + [f"{p}_{e}" for e in E for p in ["your_code", "duf", "duf_conf"]]
        + ["interpreter", "notes"]
    ]
    todo = (D[[f"duf_{e}" for e in E]] == "").any(axis=1)
    need |= set(D.cell_id[todo])
    stats[i] = dict(
        cells_to_open=int(todo.sum()),
        cell_epochs_to_answer=int((D[[f"duf_{e}" for e in E]] == "").values.sum()),
    )
    D.to_csv(OUT + f"broad_labels_{i}.csv", index=False)
print(stats)
G = pd.concat(
    [
        gpd.read_file(f"{OUT_DIR}/{d}/validation_cells.gpkg")
        for d in ["validation", "validation_round2"]
    ]
)
G = G[G.cell_id.isin(need)][["cell_id", "geometry"]].sort_values("cell_id")
G.to_file(OUT + "broad_cells.gpkg", driver="GPKG")
G.to_crs(4326).to_file(OUT + "broad_cells.kml", driver="KML")
print(len(G))
