# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Shared definitions: study area, grid, epochs. City chosen by the CITY environment variable (default accra).

Stage: 0 (setup). Imported by every pipeline script with `from common import *`.

What it defines:
    CRS            map projection used everywhere (EPSG:6933, equal area)
    X0, X1, Y0, Y1 bounds of the study window in metres
    W, H / W100, H100   size of the 10 m and 100 m grids in cells
    TRANSFORM(100) affine transforms that tie grid cells to map coordinates
    TILES          Digital Earth Africa 96 km tiles that cover the window
    ROOT, WORK     per-city folders for raw data and intermediate files
    EPOCHS         the four mapping years (2017, 2020, 2023, 2026)
    S2BANDS, MADS  Sentinel-2 GeoMAD bands and their variability layers

Run a script for another city with, for example: CITY=nairobi python pipeline/get_s2.py
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import os, math

# GDAL settings for reading public cloud-optimised GeoTIFFs straight from AWS S3:
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")  # public buckets need no AWS account
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")  # do not list the bucket folder (much faster)
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")  # retry a failed download up to 5 times
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")  # wait 2 s between retries
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF")  # only fetch GeoTIFFs over HTTP
from rasterio.transform import from_origin

CRS = "EPSG:6933"  # equal-area (same as Digital Earth Africa products) -> unbiased area statistics
CITY = os.environ.get("CITY", "accra")  # which city this run works on
RES = 10.0  # base pixel size in metres (Sentinel-2 resolution)
if CITY == "accra":
    # Study area = IDEAMAPS Accra grid extent (GAMA + peri-urban fringe incl. Kasoa), snapped to 100 m
    X0, Y1, X1, Y0 = -56000.0, 748900.0, 9700.0, 692900.0
    TILES = [("x180", "y084"), ("x181", "y084")]  # the two DE Africa tiles that cover Accra
    ROOT = f"{DATA_ROOT}"  # Accra keeps its raw data at the top of the data folder
    WORK = f"{WORK_ROOT}"  # and its intermediate files at the top of the work folder
    CBD = (-0.2070, 5.5490)  # city centre (lon, lat), used for distance-from-centre rings
    ISO3 = "GHA"  # country code used to pick the Open Buildings temporal URL list
else:
    # Any other city: build a square window around its centre from cities.py.
    from pyproj import Transformer
    import sys
    from cities import CITIES

    lon, lat, hw, ISO3 = CITIES[CITY]  # centre, half-width (km), country code
    CBD = (lon, lat)
    # Centre of the city in EPSG:6933 metres.
    cx, cy = Transformer.from_crs(4326, CRS, always_xy=True).transform(lon, lat)
    # Window edges, snapped to whole 100 m cells so the 10 m and 100 m grids line up exactly.
    X0 = math.floor((cx - hw * 1000) / 100) * 100.0
    X1 = X0 + round(2 * hw * 10) * 100.0
    Y1 = math.ceil((cy + hw * 1000) / 100) * 100.0
    Y0 = Y1 - round(2 * hw * 10) * 100.0
    # DE Africa tile names for every window corner: tile x = 181 + floor(X / 96 km), y = 77 + floor(Y / 96 km).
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
    ROOT = f"{DATA_ROOT}/{CITY}"  # per-city raw data folder
    WORK = f"{WORK_ROOT}/{CITY}"  # per-city intermediate folder
    for d in [ROOT + "/s2", ROOT + "/s1", ROOT + "/obt", WORK]:
        os.makedirs(d, exist_ok=True)
W = int(round((X1 - X0) / RES))  # width of the 10 m grid (columns)
H = int(round((Y1 - Y0) / RES))  # height of the 10 m grid (rows)
TRANSFORM = from_origin(X0, Y1, RES, RES)  # 10 m grid: top-left corner and pixel size
TRANSFORM100 = from_origin(X0, Y1, 100, 100)  # 100 m analysis grid
W100 = W // 10  # 100 m grid width
H100 = H // 10  # 100 m grid height
EPOCHS = [2017, 2020, 2023, 2026]  # mapping years, three years apart
S2BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]  # Sentinel-2 bands used
MADS = ["EMAD", "SMAD", "BCMAD", "COUNT"]  # GeoMAD variability layers + number of clear observations
DEA = "https://deafrica-services.s3.af-south-1.amazonaws.com"  # Digital Earth Africa public bucket
ACCRA_WORK = f"{WORK_ROOT}"  # where the Accra models and features live (used by transfer scripts)


def s1_tiles():
    """1-degree Digital Earth Africa S1 RTC tiles (named by SW corner) covering the window."""
    from pyproj import Transformer

    t = Transformer.from_crs(CRS, 4326, always_xy=True)
    ts = set()
    # Convert each window corner to lon/lat and keep the 1-degree cell it falls in.
    for x in (X0, X1):
        for y in (Y0, Y1):
            lo, la = t.transform(x, y)
            ts.add((math.floor(la), math.floor(lo)))
    # Name each tile like DE Africa does, e.g. N05W001.
    return sorted(
        f"{'N' if a >= 0 else 'S'}{abs(a):02d}{'E' if o >= 0 else 'W'}{abs(o):03d}"
        for a, o in ts
    )
