# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Shared definitions: study area, grid, epochs. City chosen by the CITY environment variable (default accra)."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import os, math

os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF")
from rasterio.transform import from_origin

CRS = "EPSG:6933"  # equal-area (same as Digital Earth Africa products) -> unbiased area statistics
CITY = os.environ.get("CITY", "accra")
RES = 10.0
if CITY == "accra":
    # Study area = IDEAMAPS Accra grid extent (GAMA + peri-urban fringe incl. Kasoa), snapped to 100 m
    X0, Y1, X1, Y0 = -56000.0, 748900.0, 9700.0, 692900.0
    TILES = [("x180", "y084"), ("x181", "y084")]
    ROOT = f"{DATA_ROOT}"
    WORK = f"{WORK_ROOT}"
    CBD = (-0.2070, 5.5490)
    ISO3 = "GHA"
else:
    from pyproj import Transformer
    import sys
    from cities import CITIES

    lon, lat, hw, ISO3 = CITIES[CITY]
    CBD = (lon, lat)
    cx, cy = Transformer.from_crs(4326, CRS, always_xy=True).transform(lon, lat)
    X0 = math.floor((cx - hw * 1000) / 100) * 100.0
    X1 = X0 + round(2 * hw * 10) * 100.0
    Y1 = math.ceil((cy + hw * 1000) / 100) * 100.0
    Y0 = Y1 - round(2 * hw * 10) * 100.0
    TILES = sorted(
        {
            (
                f"x{181 + math.floor(x / 96000):03d}",
                f"y{77 + math.floor(y / 96000):03d}",
            )
            for x in (X0, X1 - 1)
            for y in (Y0, Y1 - 1)
        }
    )
    ROOT = f"{DATA_ROOT}/{CITY}"
    WORK = f"{WORK_ROOT}/{CITY}"
    for d in [ROOT + "/s2", ROOT + "/s1", ROOT + "/obt", WORK]:
        os.makedirs(d, exist_ok=True)
W = int(round((X1 - X0) / RES))
H = int(round((Y1 - Y0) / RES))
TRANSFORM = from_origin(X0, Y1, RES, RES)
TRANSFORM100 = from_origin(X0, Y1, 100, 100)
W100 = W // 10
H100 = H // 10
EPOCHS = [2017, 2020, 2023, 2026]
S2BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
MADS = ["EMAD", "SMAD", "BCMAD", "COUNT"]
DEA = "https://deafrica-services.s3.af-south-1.amazonaws.com"
ACCRA_WORK = f"{WORK_ROOT}"


def s1_tiles():
    """1-degree Digital Earth Africa S1 RTC tiles (named by SW corner) covering the window."""
    from pyproj import Transformer

    t = Transformer.from_crs(CRS, 4326, always_xy=True)
    ts = set()
    for x in (X0, X1):
        for y in (Y0, Y1):
            lo, la = t.transform(x, y)
            ts.add((math.floor(la), math.floor(lo)))
    return sorted(
        f"{'N' if a >= 0 else 'S'}{abs(a):02d}{'E' if o >= 0 else 'W'}{abs(o):03d}"
        for a, o in ts
    )
