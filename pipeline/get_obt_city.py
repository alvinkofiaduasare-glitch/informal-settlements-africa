# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Google Open Buildings 2.5D Temporal for a city window (any country): select tiles by header bounds from the
per-country URL lists, then same processing as get_obt.py (only the years needed for radiometric PIFs)."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, os, json, numpy as np, rasterio, concurrent.futures as cf, zipfile, io, requests
from rasterio.warp import transform_bounds
from common import *
import get_obt_fn as G

L = f"{EXT_DIR}/obt/urls_part1"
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
        if n.split("/")[-1].startswith(ISO3 + "_"):
            open(f"{L}/" + n.split("/")[-1], "wb").write(z.read(n))
urls = [l.strip() for l in open(f"{L}/{ISO3}_2020.txt") if l.strip()]
hp = f"{WORK}/obt_hits.json"
if not os.path.exists(hp):

    def hit(u):
        try:
            with rasterio.open("/vsicurl/" + u) as r:
                b = transform_bounds(r.crs, CRS, *r.bounds)
            return u if (b[0] < X1 and b[2] > X0 and b[1] < Y1 and b[3] > Y0) else None
        except Exception:
            return None

    with cf.ThreadPoolExecutor(32) as ex:
        hits = [h for h in ex.map(hit, urls) if h]
    json.dump(hits, open(hp, "w"))
ids = set(h.split("/")[-1] for h in json.load(open(hp)))
print("tiles", len(ids), flush=True)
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
            v = ~np.isnan(d[1]) & np.isnan(acc[1])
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
