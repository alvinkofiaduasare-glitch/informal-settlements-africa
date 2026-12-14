# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Google Open Buildings 2.5D Temporal for a city window (any country): select tiles by header bounds from the
per-country URL lists, then same processing as get_obt.py (only the years needed for radiometric PIFs).

Stage: 2 (ancillary data: building change over time), any-city version.
Inputs:  per-country URL lists ({EXT_DIR}/obt/urls_part1/<ISO3>_<year>.txt); downloaded if missing.
         For NGA, KEN, TZA, ZAF, LBR and SSD the lists are in urls_part2.zip of the same repository.
Outputs: {WORK}/obt_hits.json (tiles that overlap the window) and {ROOT}/obt/obt_<year>.tif.
         The building layers are used to find pseudo-invariant cells for radiometric normalisation.
Run:     CITY=kumasi python pipeline/get_obt_city.py [years]   (default years: 2017 2023)
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, os, json, numpy as np, rasterio, concurrent.futures as cf, zipfile, io, requests
from rasterio.warp import transform_bounds
from common import *
import get_obt_fn as G  # the tile reader shared with get_obt.py

L = f"{EXT_DIR}/obt/urls_part1"
# Step 1: download the country's URL lists if they are not there yet.
if not os.path.exists(f"{L}/{ISO3}_2020.txt"):
    z = zipfile.ZipFile(
        io.BytesIO(
            requests.get(
                "https://raw.githubusercontent.com/saiga143/google-2.5d-bulk-download/main/urls_part1.zip",
                timeout=300,
            ).content
        )
    )
    for n in z.namelist():
        if n.split("/")[-1].startswith(ISO3 + "_"):  # keep only this country's lists
            open(f"{L}/" + n.split("/")[-1], "wb").write(z.read(n))
urls = [l.strip() for l in open(f"{L}/{ISO3}_2020.txt") if l.strip()]
hp = f"{WORK}/obt_hits.json"
# Step 2: find which tiles overlap the window by reading only each tile's header (no pixels).
if not os.path.exists(hp):

    def hit(u):
        """Return the URL if the tile's bounds overlap the study window, else None."""
        try:
            with rasterio.open("/vsicurl/" + u) as r:
                b = transform_bounds(r.crs, CRS, *r.bounds)
            return u if (b[0] < X1 and b[2] > X0 and b[1] < Y1 and b[3] > Y0) else None
        except Exception:
            return None  # unreadable tile: skip it

    with cf.ThreadPoolExecutor(32) as ex:
        hits = [h for h in ex.map(hit, urls) if h]
    json.dump(hits, open(hp, "w"))  # save so the search runs only once
ids = set(h.split("/")[-1] for h in json.load(open(hp)))
print("tiles", len(ids), flush=True)
# Step 3: for each requested year, read the overlapping tiles and mosaic them onto the 10 m grid.
for year in [int(a) for a in sys.argv[1:]] or [2017, 2023]:
    out = f"{ROOT}/obt/obt_{year}.tif"
    if os.path.exists(out):
        continue
    us = [
        l.strip()
        for l in open(f"{L}/{ISO3}_{year}.txt")
        if l.strip() and l.strip().split("/")[-1] in ids
    ]
    acc = np.full((3, H, W), np.nan, "float32")
    with cf.ThreadPoolExecutor(4) as ex:
        for d in ex.map(G.tile, us):
            v = ~np.isnan(d[1]) & np.isnan(acc[1])  # fill only cells still empty
            for i in range(3):
                acc[i][v] = d[i][v]
    prof = dict(
        driver="GTiff",
        width=W,
        height=H,
        count=3,
        dtype="float32",
        crs=CRS,
        transform=TRANSFORM,
        compress="deflate",
        predictor=3,
        tiled=True,
        nodata=np.nan,
    )
    with rasterio.open(out, "w", **prof) as d:
        d.write(acc)
        [
            d.set_band_description(i + 1, n)
            for i, n in enumerate(["count", "built_frac", "height_x_mask"])
        ]
    print("wrote", out, len(us), flush=True)
