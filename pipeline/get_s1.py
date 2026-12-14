# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Sentinel-1 RTC (Digital Earth Africa, gamma0, 20 m) annual temporal statistics for the Accra window.
DE Africa S1 RTC starts Jan 2018, so the 2017 epoch uses 2018 (documented substitution).
2026 uses Dec-2025..Nov-2026 so that it is a full 12-month window like the other epochs.

Stage: 1 (satellite data download).
Inputs:  DE Africa Sentinel-1 radiometrically terrain-corrected scenes (public S3 bucket).
Outputs: {ROOT}/s1/s1_<epoch>.tif, 20 m, 8 bands: VV/VH median, VV/VH standard deviation,
         VV/VH 90th minus 10th percentile, VV minus VH, and number of dates used.
Run:     CITY=accra python pipeline/get_s1.py
"""

import sys, re, requests, numpy as np, rasterio, concurrent.futures as cf, datetime as dt
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from common import *
from rasterio.transform import from_origin

B = "https://deafrica-sentinel-1.s3.af-south-1.amazonaws.com"  # DE Africa Sentinel-1 bucket
T20 = from_origin(X0, Y1, 20, 20)  # 20 m grid aligned with the 10 m grid
W20, H20 = W // 2, H // 2  # size of the 20 m grid


def listing(prefix):
    """List every VV scene file in the bucket under `prefix` (the S3 listing returns at most 1000 keys per page)."""
    keys = []
    tok = None
    while True:
        p = {"list-type": 2, "prefix": prefix, "max-keys": 1000}
        if tok:
            p["continuation-token"] = tok  # ask for the next page
        t = requests.get(B, params=p, timeout=60).text
        keys += re.findall(r"<Key>([^<]*_VV\.tif)</Key>", t)  # keep only VV files; VH is found by name later
        m = re.search(r"<NextContinuationToken>([^<]*)", t)
        if not m:
            break  # last page reached
        tok = m.group(1)
    return keys


def scenes(epoch):
    """Group the scene files of one epoch by acquisition date. Returns {yyyymmdd: [VV file keys]}."""
    if epoch == 2017:
        yrs = [(2018, range(1, 13))]  # no S1 RTC before 2018, so 2017 uses all of 2018
    elif epoch == 2026:
        yrs = [(2025, [12]), (2026, range(1, 12))]  # Dec 2025 to Nov 2026, the same 12 months as Sentinel-2
    else:
        yrs = [(epoch, range(1, 13))]  # the full calendar year
    out = {}
    for y, ms in yrs:
        for tile in s1_tiles():
            for k in listing(f"s1_rtc/{tile}/{y}/"):
                m = int(k.split("/")[3])  # month is the 4th part of the key path
                if m in ms:
                    d = k.split("/")[2] + k.split("/")[3] + k.split("/")[4]  # year + month + day
                    out.setdefault(d, []).append(k)
    return out


def read(key):
    """Read one scene and resample it onto the 20 m study grid (averaging the pixels that fall in each cell)."""
    a = np.full((H20, W20), np.nan, "float32")
    with rasterio.open(f"/vsicurl/{B}/{key}") as src:
        with WarpedVRT(
            src,
            crs=CRS,
            transform=T20,
            width=W20,
            height=H20,
            resampling=Resampling.average,
            src_nodata=np.nan,
            nodata=np.nan,
        ) as v:
            a = v.read(1)
    return a


def comp(epoch, maxdates=30):
    """Build the annual radar statistics for one epoch from up to `maxdates` acquisition dates."""
    out = f"{ROOT}/s1/s1_{epoch}.tif"
    if os.path.exists(out):
        return
    sc = scenes(epoch)
    dates = sorted(sc)
    # Keep at most 30 dates, spread evenly through the year, to limit memory and download time.
    if len(dates) > maxdates:
        dates = [
            dates[i]
            for i in np.linspace(0, len(dates) - 1, maxdates).round().astype(int)
        ]
    print(epoch, "dates", len(dates), flush=True)
    stacks = {}
    for pol in ["VV", "VH"]:  # the two polarisations

        def per_date(d):
            """Mosaic all scenes of one date (scenes from several tiles fill each other's gaps)."""
            m = np.full((H20, W20), np.nan, "float32")
            for k in sc[d]:
                a = read(k.replace("_VV.tif", f"_{pol}.tif"))
                m = np.where(np.isnan(m), a, m)  # fill only cells still empty
            return m

        with cf.ThreadPoolExecutor(6) as ex:
            st = np.stack(list(ex.map(per_date, dates)))  # array of shape (dates, rows, cols)
        st[st <= 0] = np.nan  # zero or negative backscatter is invalid
        db = 10 * np.log10(st)  # convert linear gamma0 to decibels
        del st
        n = np.sum(~np.isnan(db), 0)  # number of valid dates per cell
        mean = np.nanmean(db, 0)
        sd = np.sqrt(np.nanmean((db - mean) ** 2, 0))  # temporal standard deviation
        db.sort(axis=0)  # NaNs sort to the end

        def q(p):
            """Percentile p (0 to 1) of each cell's valid dates, read from the sorted stack."""
            k = np.clip(np.round(p * (n - 1)).astype(int), 0, None)
            return np.take_along_axis(db, k[None], 0)[0]

        med, p10, p90 = q(0.5), q(0.1), q(0.9)
        med[n == 0] = np.nan  # cells with no valid date
        stacks[pol] = (med, sd, p90 - p10, n.astype("float32"))
        del db
    vv, vh = stacks["VV"], stacks["VH"]
    # Output bands. Built-up areas have high, stable VV; VV minus VH separates buildings from vegetation.
    bands = {
        "VV_med": vv[0],
        "VH_med": vh[0],
        "VV_std": vv[1],
        "VH_std": vh[1],
        "VV_p90p10": vv[2],
        "VH_p90p10": vh[2],
        "VVminusVH": vv[0] - vh[0],
        "N": vv[3],
    }
    prof = dict(
        driver="GTiff",
        width=W20,
        height=H20,
        count=len(bands),
        dtype="float32",
        crs=CRS,
        transform=T20,
        compress="deflate",
        predictor=3,
        tiled=True,
        nodata=np.nan,
    )
    with rasterio.open(out, "w", **prof) as d:
        for i, (k, a) in enumerate(bands.items()):
            d.write(a.astype("float32"), i + 1)
            d.set_band_description(i + 1, k)
    print("wrote", out, flush=True)


# Build the radar statistics for every epoch; a failure is reported and the next epoch continues.
for e in EPOCHS:
    try:
        comp(e)
    except Exception as ex:
        print("FAIL", e, ex, flush=True)
