# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Sentinel-2 features at 100 m from 10 m GeoMAD composites, with relative radiometric normalisation to 2023.
usage: features_s2.py TAG   (TAG in 2017,2020,2023,2025,2025q,2026q)

Stage: 3 (features for the tabular models).
Inputs:  {ROOT}/s2/*.tif from get_s2.py; {ROOT}/obt/obt100_2017.tif and obt100_2023.tif (stable built cells).
Outputs: {WORK}/feat_s2_<TAG>.tif (39 features per 100 m cell), {WORK}/s2means_<TAG>.npy (band means),
         {WORK}/rrn_<TAG>.json (normalisation gains and offsets).
Order:   run TAG 2023 first, because every other year is normalised to it.
How:     pass 1 averages each band to 100 m; then gains/offsets to 2023 are fitted on pseudo-invariant cells
         (built in both 2017 and 2023 and with almost no NDVI change); pass 2 computes the features from the
         normalised 10 m bands.
"""

import sys, json, numpy as np, rasterio
from scipy import ndimage as ndi
from common import *

TAG = sys.argv[1]  # which composite to process
# Source composites for each TAG. A quarterly TAG uses the median of its four quarters.
SRC = {
    "2017": ["annual_2017"],
    "2020": ["annual_2020"],
    "2023": ["annual_2023"],
    "2025": ["annual_2025"],
    "2025q": ["q_2024-12", "q_2025-03", "q_2025-06", "q_2025-09"],
    "2026q": ["q_2025-12", "q_2026-03", "q_2026-06", "q_2026-09"],
}[TAG]
NB = len(S2BANDS)  # 10 reflectance bands


def read_rows(r0, r1):
    """Read rows r0..r1 of the 10 reflectance bands; for quarterly TAGs take the median of the four quarters."""
    st = []
    for s in SRC:
        with rasterio.open(f"{ROOT}/s2/{s}.tif") as r:
            st.append(r.read(list(range(1, NB + 1)), window=((r0, r1), (0, W))))
    return st[0] if len(st) == 1 else np.nanmedian(np.stack(st), 0)


def bmean(a, f=10):
    """Mean of each 10 x 10 block of 10 m pixels, i.e. the value of each 100 m cell."""
    h, w = a.shape[-2] // f * f, a.shape[-1] // f * f
    return np.nanmean(
        a[..., :h, :w].reshape(*a.shape[:-2], h // f, f, w // f, f), axis=(-3, -1)
    )


def bstd(a, f=10):
    """Standard deviation of the 10 m pixels inside each 100 m cell (a texture measure)."""
    h, w = a.shape[-2] // f * f, a.shape[-1] // f * f
    return np.nanstd(
        a[..., :h, :w].reshape(*a.shape[:-2], h // f, f, w // f, f), axis=(-3, -1)
    )


STRIP = 600  # rows of 10 m pixels processed at a time (keeps memory low)
# ---- pass 1: 100 m band means (for PIF normalisation)
p1 = f"{WORK}/s2means_{TAG}.npy"
if not os.path.exists(p1):
    M = np.full((NB, H100, W100), np.nan, "float32")
    for r0 in range(0, H100 * 10, STRIP):
        a = read_rows(r0, min(r0 + STRIP, H100 * 10)).astype("float32")
        M[:, r0 // 10 : r0 // 10 + a.shape[1] // 10] = bmean(a)
    np.save(p1, M)
M = np.load(p1)
# ---- gains/offsets to the 2023 reference using pseudo-invariant cells
gains = np.ones(NB, "float32")  # 2023 itself keeps gain 1 and offset 0
offs = np.zeros(NB, "float32")
if TAG != "2023":
    R = np.load(f"{WORK}/s2means_2023.npy")  # the 2023 reference band means
    with rasterio.open(f"{ROOT}/obt/obt100_2017.tif") as r:
        bf17 = r.read(2)  # built fraction 2017
    with rasterio.open(f"{ROOT}/obt/obt100_2023.tif") as r:
        bf23 = r.read(2)  # built fraction 2023
    ndvi = lambda X: (X[6] - X[2]) / (X[6] + X[2])  # NDVI from band means (B08 = index 6, B04 = index 2)
    # Pseudo-invariant features (PIFs): mature built cells (>40 % built in 2017 and 2023)
    # whose greenness hardly changed (|dNDVI| < 0.03), with valid data in both years.
    pif = (
        (bf17 > 0.4)
        & (bf23 > 0.4)
        & (np.abs(ndvi(M) - ndvi(R)) < 0.03)
        & np.all(np.isfinite(M), 0)
        & np.all(np.isfinite(R), 0)
    )
    rng = np.random.default_rng(0)  # fixed seed so the sample is reproducible
    idx = np.flatnonzero(pif.ravel())
    idx = rng.choice(idx, min(20000, len(idx)), replace=False)  # random sample of PIF cells
    from scipy.stats import theilslopes

    for b in range(NB):
        x = M[b].ravel()[idx]
        y = R[b].ravel()[idx]
        # Theil-Sen line (resistant to outliers) through the first 4000 sampled cells: 2023 = gain * this year + offset.
        sl, ic, _, _ = theilslopes(y[:4000], x[:4000])
        gains[b] = sl
        offs[b] = ic
    json.dump(
        {"n_pif": int(pif.sum()), "gain": gains.tolist(), "offset": offs.tolist()},
        open(f"{WORK}/rrn_{TAG}.json", "w"),
        indent=1,
    )
    print(
        "PIF cells",
        pif.sum(),
        "gains",
        np.round(gains, 3),
        "offsets",
        np.round(offs, 0),
        flush=True,
    )
# ---- pass 2: features
# Feature names, in the order they are stacked below.
names = [f"{b}_mean" for b in S2BANDS] + ["B04_std", "B08_std", "B11_std"]  # band means + 3 band textures
idxn = ["NDVI", "NDBI", "MNDWI", "BSI", "BRIGHT"]  # spectral indices
names += [f"{i}_mean" for i in idxn] + [f"{i}_std" for i in idxn]
# Spatial-pattern features computed at 10 m and averaged to 100 m.
names += [
    "grad_mean",  # edge strength of brightness (dense small roofs give many edges)
    "lap_mean",  # Laplacian of brightness (fine-scale changes)
    "lstd3_mean",  # local standard deviation in 3 x 3 pixels
    "ndvi_grad_mean",  # edge strength of greenness
    "built10_frac",  # share of 10 m pixels that look built
    "veg10_frac",  # share of 10 m pixels with dense vegetation
]
F = np.full((len(names), H100, W100), np.nan, "float32")
for r0 in range(0, H100 * 10, STRIP):
    r1 = min(r0 + STRIP, H100 * 10)
    # Read the strip and apply the normalisation to 2023.
    a = read_rows(r0, r1).astype("float32") * gains[:, None, None] + offs[:, None, None]
    B = dict(zip(S2BANDS, a))  # band name -> 10 m array
    e = 1e-6  # avoids division by zero
    ndvi = (B["B08"] - B["B04"]) / (B["B08"] + B["B04"] + e)  # vegetation
    ndbi = (B["B11"] - B["B08"]) / (B["B11"] + B["B08"] + e)  # built-up
    mndwi = (B["B03"] - B["B11"]) / (B["B03"] + B["B11"] + e)  # water
    bsi = ((B["B11"] + B["B04"]) - (B["B08"] + B["B02"])) / (
        (B["B11"] + B["B04"]) + (B["B08"] + B["B02"]) + e
    )  # bare soil
    bright = (B["B02"] + B["B03"] + B["B04"] + B["B08"]) / 4  # overall brightness
    br = np.nan_to_num(bright, nan=np.nanmean(bright))  # filters cannot handle NaN
    grad = np.hypot(ndi.sobel(br, 0), ndi.sobel(br, 1))  # Sobel gradient magnitude
    lap = np.abs(ndi.laplace(br))
    lstd = np.sqrt(
        np.maximum(ndi.uniform_filter(br**2, 3) - ndi.uniform_filter(br, 3) ** 2, 0)
    )  # local standard deviation = sqrt(mean of squares - square of mean)
    nv = np.nan_to_num(ndvi)
    ngrad = np.hypot(ndi.sobel(nv, 0), ndi.sobel(nv, 1))
    built = ((ndbi > -0.15) & (ndvi < 0.3) & (mndwi < 0)).astype("float32")  # simple built-pixel rule
    veg = (ndvi > 0.45).astype("float32")  # dense vegetation rule
    s = slice(r0 // 10, r0 // 10 + (r1 - r0) // 10)  # the 100 m rows this strip fills
    stack = np.concatenate(
        [
            bmean(a),
            bstd(np.stack([B["B04"], B["B08"], B["B11"]])),
            bmean(np.stack([ndvi, ndbi, mndwi, bsi, bright])),
            bstd(np.stack([ndvi, ndbi, mndwi, bsi, bright])),
            bmean(np.stack([grad, lap, lstd, ngrad, built, veg])),
        ]
    )
    F[:, s] = stack
# multi-scale context (focal means over 3x3 and 7x7 cells)
# The neighbourhood of a cell (300 m and 700 m) helps tell a dense informal area from an isolated dense block.
for nm in ["NDVI_mean", "NDBI_mean", "BRIGHT_mean", "grad_mean", "built10_frac"]:
    x = F[names.index(nm)]
    m = np.isfinite(x)
    xx = np.where(m, x, 0)
    for k in (3, 7):
        # Mean of valid neighbours only: sum of values / number of valid cells in the window.
        F = np.concatenate(
            [
                F,
                (
                    ndi.uniform_filter(xx, k)
                    / np.maximum(ndi.uniform_filter(m.astype("float32"), k), 1e-6)
                )[None],
            ]
        )
        names.append(f"{nm}_ctx{k}")
prof = dict(
    driver="GTiff",
    width=W100,
    height=H100,
    count=len(names),
    dtype="float32",
    crs=CRS,
    transform=TRANSFORM100,
    compress="deflate",
    nodata=np.nan,
)
with rasterio.open(f"{WORK}/feat_s2_{TAG}.tif", "w", **prof) as d:
    d.write(F)
    [d.set_band_description(i + 1, n) for i, n in enumerate(names)]
print("done", TAG, len(names), flush=True)
