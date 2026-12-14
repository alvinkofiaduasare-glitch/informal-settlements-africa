# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""10 m input stack for the CNN: 10 S2 bands (radiometrically normalised to 2023) + NDVI, NDBI, MNDWI + S1 VV/VH median (20 m -> 10 m).
Stored as float16 .npy (C,H,W), standardised with 2023 statistics."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, rasterio
from common import *

TAG = sys.argv[1]  # 2017,2020,2023,2025,2025q,2026q
SRC = {
    "2017": ["annual_2017"],
    "2020": ["annual_2020"],
    "2023": ["annual_2023"],
    "2025": ["annual_2025"],
    "2025q": ["q_2024-12", "q_2025-03", "q_2025-06", "q_2025-09"],
    "2026q": ["q_2025-12", "q_2026-03", "q_2026-06", "q_2026-09"],
}[TAG]
S1E = {
    "2017": 2017,
    "2020": 2020,
    "2023": 2023,
    "2025": 2026,
    "2025q": 2026,
    "2026q": 2026,
}[TAG]
g = np.ones(10, "float32")
o = np.zeros(10, "float32")
if TAG != "2023":
    j = json.load(open(f"{WORK}/rrn_{TAG}.json"))
    g = np.array(j["gain"], "float32")
    o = np.array(j["offset"], "float32")
H10, W10 = H100 * 10, W100 * 10
out = np.lib.format.open_memmap(
    f"{WORK}/stack10_{TAG}.npy", mode="w+", dtype="float16", shape=(15, H10, W10)
)
with rasterio.open(f"{ROOT}/s1/s1_{S1E}.tif") as r:
    s1 = r.read([1, 2])[:, : H10 // 2, : W10 // 2]
s1 = np.repeat(np.repeat(s1, 2, 1), 2, 2)
stats = (
    json.load(open(f"{ACCRA_WORK}/stack10_stats.json"))
    if (TAG != "2023" or CITY != "accra")
    else {"mean": [], "std": []}
)
for r0 in range(0, H10, 800):
    r1 = min(r0 + 800, H10)
    st = []
    for s in SRC:
        with rasterio.open(f"{ROOT}/s2/{s}.tif") as r:
            st.append(r.read(list(range(1, 11)), window=((r0, r1), (0, W10))))
    a = (st[0] if len(st) == 1 else np.nanmedian(np.stack(st), 0)).astype(
        "float32"
    ) * g[:, None, None] + o[:, None, None]
    e = 1e-6
    B = dict(zip(S2BANDS, a))
    ndvi = (B["B08"] - B["B04"]) / (B["B08"] + B["B04"] + e)
    ndbi = (B["B11"] - B["B08"]) / (B["B11"] + B["B08"] + e)
    mndwi = (B["B03"] - B["B11"]) / (B["B03"] + B["B11"] + e)
    x = np.concatenate(
        [a / 10000.0, ndvi[None], ndbi[None], mndwi[None], s1[:, r0:r1] / 10.0]
    )
    out[:, r0:r1] = x.astype("float16")
out.flush()
if TAG == "2023" and CITY == "accra":
    sub = np.asarray(out[:, ::7, ::7], dtype="float32")
    m = np.nanmean(sub, (1, 2))
    s = np.nanstd(sub, (1, 2))
    json.dump(
        {"mean": m.tolist(), "std": s.tolist()},
        open(f"{WORK_ROOT}/stack10_stats.json", "w"),
    )
    stats = {"mean": m.tolist(), "std": s.tolist()}
m = np.array(stats["mean"], "float32")
s = np.array(stats["std"], "float32")
for c in range(15):
    x = np.asarray(out[c], dtype="float32")
    x = (x - m[c]) / s[c]
    x[~np.isfinite(x)] = 0
    out[c] = x.astype("float16")
out.flush()
print("done", TAG)
