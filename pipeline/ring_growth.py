# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Sample-based (Stehman/Olofsson) built-up and strict-informal area by distance-from-CBD band, per interpreter,
rounds 1 and 2 combined by inverse variance; compared with map totals per band.

Stage: 13 (where growth happens: rings around the centre). Accra.
Inputs:  round-1 and round-2 labels (validate_visual.py, validate_round2.py), {WORK_ROOT}/context.tif
         (distance to the centre), broad_fabric_<year>.tif and strict_final_<year>.tif (for map totals).
Outputs: {WORK_ROOT}/ring_growth_sample.csv (sample estimates per ring, interpreter and year, with 95 % CI
         and 2017-2026 change) and ring_growth_maps.csv (the same totals read from the maps).
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, io, contextlib, json, numpy as np, pandas as pd, rasterio

# Importing the validation scripts runs them; their printed output is hidden here.
with contextlib.redirect_stdout(io.StringIO()):
    import validate_visual as V1, validate_round2 as V2
with rasterio.open(f"{WORK_ROOT}/context.tif") as r:
    nm = list(r.descriptions)
    Dk = r.read(nm.index("dist_cbd_km") + 1)  # distance to the city centre, km
bins = [0, 5, 10, 20, 30, 200]  # ring edges in km
LAB = ["0-5", "5-10", "10-20", "20-30", ">30"]


def est1(y, m):
    # Round-1 stratified estimate of an area (km2) and its standard error.
    t = v = 0
    for h in range(3):
        s = (V1.st == h) & m
        W = V1.Nh[h] / V1.N
        t += W * y[s].mean()
        v += W**2 * y[s].var(ddof=1) / s.sum()
    return t * V1.N / 100, np.sqrt(v) * V1.N / 100


def est2(y, m):
    # Round-2 stratified estimate of an area (km2) and its standard error.
    t, v = V2.est(y, m)
    return t * V2.N / 100, np.sqrt(v) * V2.N / 100


def comb(a, b):
    # Combine two independent (estimate, standard error) pairs by inverse-variance weighting.
    w = [1 / x[1] ** 2 if x[1] > 0 else 0 for x in (a, b)]
    if sum(w) == 0:
        return a[0], 0.0
    return (w[0] * a[0] + w[1] * b[0]) / sum(w), 1 / np.sqrt(sum(w))


rows = []
for k, lab in enumerate(LAB):
    for what, cls in [("built-up", [1, 2]), ("strict informal", [2])]:  # built-up = codes formal + informal; strict informal = code informal only
        for i in ["KO", "YB"]:
            r = {}
            for e in [2017, 2020, 2023, 2026]:
                out = []
                for V, est in [(V1, est1), (V2, est2)]:
                    ring = (
                        np.digitize(
                            Dk[V.key.grid_row.values, V.key.grid_col.values], bins
                        )
                        - 1
                        == k
                    )
                    l = V.lab(i, e)
                    m = np.isfinite(l)
                    out.append(est((np.isin(l, cls) & ring).astype(float), m))
                r[e] = comb(*out)
            # Paired 2017 -> 2026 change in each round, then combined.
            ch = []
            for V, est in [(V1, est1), (V2, est2)]:
                ring = (
                    np.digitize(Dk[V.key.grid_row.values, V.key.grid_col.values], bins)
                    - 1
                    == k
                )
                a, b = V.lab(i, 2017), V.lab(i, 2026)
                m = np.isfinite(a) & np.isfinite(b)
                ch.append(
                    est(
                        (
                            (np.isin(b, cls)).astype(float)
                            - (np.isin(a, cls)).astype(float)
                        )
                        * ring,
                        m,
                    )
                )
            c = comb(*ch)
            rows.append(
                dict(
                    band=lab,
                    variable=what,
                    interpreter=i,
                    **{f"{e}": r[e][0] for e in r},
                    **{f"{e}_ci": 1.96 * r[e][1] for e in r},
                    change_17_26=c[0],
                    change_ci=1.96 * c[1],
                    rate_per_yr=c[0] / 9,  # 9 years between 2017 and 2026
                    rate_ci=1.96 * c[1] / 9,
                )
            )
T = pd.DataFrame(rows)
# Map totals per ring for comparison (map-based, not used for the change estimates).
mp = []
for e in [2017, 2026]:
    with rasterio.open(f"{OUT_DIR}/maps/broad_fabric_{e}.tif") as r:
        B = r.read(4)
    with rasterio.open(f"{WORK_ROOT}/strict_final_{e}.tif") as r:
        S = r.read(2)
    ring = np.digitize(Dk, bins) - 1
    for k, lab in enumerate(LAB):
        mp.append(
            dict(
                epoch=e,
                band=lab,
                map_built=((B >= 1) & (B < 255) & (ring == k)).sum() / 100,
                map_broad=((B == 2) & (ring == k)).sum() / 100,
                map_strict=((S == 2) & (ring == k)).sum() / 100,
            )
        )
M = pd.DataFrame(mp)
T.to_csv(f"{WORK_ROOT}/ring_growth_sample.csv", index=False)
M.to_csv(f"{WORK_ROOT}/ring_growth_maps.csv", index=False)
pd.set_option("display.width", 250)
for w in ["built-up", "strict informal"]:
    print(w)
    print(
        T[T.variable == w][
            [
                "band",
                "interpreter",
                "2017",
                "2017_ci",
                "2026",
                "2026_ci",
                "change_17_26",
                "change_ci",
                "rate_per_yr",
                "rate_ci",
            ]
        ]
        .round(1)
        .to_string()
    )
print(
    M.pivot_table(
        index="band", columns="epoch", values=["map_built", "map_broad", "map_strict"]
    )
    .reindex(LAB)
    .round(1)
    .to_string()
)
