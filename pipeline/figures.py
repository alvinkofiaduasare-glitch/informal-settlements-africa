# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Report figures.

Stage: 17 (report figures for Accra).
Usage:   python pipeline/figures.py <map prefix>   e.g. strict_final, so maps are read from {WORK_ROOT}/<prefix>_<year>.tif
Inputs:  the maps (band 6 = class, band 3 = probability, band 4 = ensemble SD), districts.gpkg, anchors.gpkg,
         reference maps, the 2023 Sentinel-2 geomedian.
Outputs: {WORK_ROOT}/fig/maps_epochs.png, change_2017_2026.png, prob_uncert_2023.png, reference_2023.png, zoom_central.png
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, pandas as pd, rasterio, geopandas as gpd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import *

PFX = sys.argv[1]  # which set of maps to draw
OUT = f"{WORK_ROOT}/fig"
os.makedirs(OUT, exist_ok=True)
EPS = [2017, 2020, 2023, 2026]
ext = [X0 / 1000, X1 / 1000, Y0 / 1000, Y1 / 1000]  # map extent in km
dist = gpd.read_file(f"{WORK_ROOT}/districts.gpkg")
dist.geometry = dist.geometry.scale(1e-3, 1e-3, origin=(0, 0))  # districts converted to km to match the extent
cm3 = ListedColormap(["#f2efe9", "#9aa5b1", "#c0392b"])  # class colours: non-built, formal/other built, informal


# Common map frame: district outlines, fixed extent, no axis ticks.
def base(ax):
    dist.boundary.plot(ax=ax, color="k", lw=0.25)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")


# Load the map of every epoch.
maps = {}
for e in EPS:
    with rasterio.open(f"{WORK_ROOT}/{PFX}_{e}.tif") as r:
        maps[e] = r.read()
# Fig maps per epoch
fig, axs = plt.subplots(2, 2, figsize=(12, 9.5))
for ax, e in zip(axs.flat, EPS):
    c = maps[e][5].copy()  # band 6 = class
    c[c == 255] = np.nan
    ax.imshow(c, cmap=cm3, vmin=0, vmax=2, extent=ext, interpolation="nearest")
    base(ax)
    ax.set_title(f"{e}  informal: {np.nansum(c == 2) / 100:.1f} km²", fontsize=11)
from matplotlib.patches import Patch

fig.legend(
    handles=[
        Patch(color=c, label=l)
        for c, l in zip(
            ["#f2efe9", "#9aa5b1", "#c0392b"],
            ["Non-built", "Formal / other built", "Informal (morphological)"],
        )
    ],
    loc="lower center",
    ncol=3,
    frameon=False,
)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(f"{OUT}/maps_epochs.png", dpi=130)
plt.close()
# Change map 2017->2026
a = maps[2017][5]
b = maps[2026][5]
ch = np.full(a.shape, np.nan)  # 0 informal both years, 1 new on bare land, 2 formal -> informal, 3 informal lost
ch[(a == 2) & (b == 2)] = 0
ch[(a != 2) & (b == 2) & (a == 0)] = 1
ch[(a == 1) & (b == 2)] = 2
ch[(a == 2) & (b != 2)] = 3
fig, ax = plt.subplots(figsize=(11, 8.5))
bg = np.where((b == 1) | (b == 0), np.where(b == 1, 0.85, 0.97), np.nan)  # grey background: built (darker) or not built (light) in 2026
ax.imshow(bg, cmap="gray", vmin=0, vmax=1, extent=ext)
ax.imshow(
    ch,
    cmap=ListedColormap(["#7b241c", "#f39c12", "#8e44ad", "#2e86c1"]),
    vmin=0,
    vmax=3,
    extent=ext,
    interpolation="nearest",
)
base(ax)
ax.legend(
    handles=[
        Patch(color=c, label=l)
        for c, l in zip(
            ["#7b241c", "#f39c12", "#8e44ad", "#2e86c1"],
            [
                "Informal in 2017 and 2026",
                "New informal on non-built land",
                "Formal/other built → informal",
                "Informal → other (loss)",
            ],
        )
    ],
    loc="lower right",
    fontsize=9,
)
ax.set_title("Change in informal settlement extent, 2017 → 2026")
plt.tight_layout()
plt.savefig(f"{OUT}/change_2017_2026.png", dpi=130)
plt.close()
# Probability + uncertainty 2023
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6))
im = axs[0].imshow(maps[2023][2], cmap="magma_r", vmin=0, vmax=1, extent=ext)  # probability of informal
base(axs[0])
axs[0].set_title("P(informal), 2023 (ensemble mean)")
plt.colorbar(im, ax=axs[0], shrink=0.8)
im = axs[1].imshow(maps[2023][3], cmap="viridis", vmin=0, vmax=0.3, extent=ext)  # uncertainty: standard deviation of P(informal) across ensemble members
base(axs[1])
axs[1].set_title("Ensemble SD of P(informal), 2023")
plt.colorbar(im, ax=axs[1], shrink=0.8)
plt.tight_layout()
plt.savefig(f"{OUT}/prob_uncert_2023.png", dpi=130)
plt.close()
# Reference map 2023
with rasterio.open(f"{WORK_ROOT}/ref_2023.tif") as r:
    lab = r.read(1).astype(float)
    mip = r.read(2)
anc = gpd.read_file(f"{WORK_ROOT}/anchors.gpkg")
anc.geometry = anc.geometry.scale(1e-3, 1e-3, origin=(0, 0))
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6))
l = lab.copy()
l[l == 255] = np.nan
axs[0].imshow(l, cmap=cm3, vmin=0, vmax=2, extent=ext, interpolation="nearest")
base(axs[0])
axs[0].set_title("Silver-standard reference 2023 (white = ambiguous/excluded)")
im = axs[1].imshow(mip, cmap="RdYlBu_r", vmin=0, vmax=1, extent=ext)
base(axs[1])
anc[anc.cls == 2].boundary.plot(ax=axs[1], color="k", lw=0.8)
anc[anc.cls == 1].boundary.plot(ax=axs[1], color="b", lw=0.8, ls="--")
axs[1].set_title(
    "Morphological informality probability (black: documented informal, blue: planned)"
)
plt.colorbar(im, ax=axs[1], shrink=0.8)
for ax in axs:
    pass
plt.tight_layout()
plt.savefig(f"{OUT}/reference_2023.png", dpi=130)
plt.close()
# zoom central Accra 2023 S2 RGB vs map
cx0, cy0 = -21000, 710500
with rasterio.open(f"{ROOT}/s2/annual_2023.tif") as r:
    win = rasterio.windows.from_bounds(
        cx0 - 6000, cy0 - 4000, cx0 + 6000, cy0 + 5000, r.transform
    )
    rgb = r.read([3, 2, 1], window=win)
rgb = np.clip(np.moveaxis(rgb, 0, -1) / np.nanpercentile(rgb, 98), 0, 1)  # true-colour image stretched to the 98th percentile
rs = slice(int((Y1 - (cy0 + 5000)) / 100), int((Y1 - (cy0 - 4000)) / 100))  # rows and columns of the zoom window on the 100 m grid
cs = slice(int((cx0 - 6000 - X0) / 100), int((cx0 + 6000 - X0) / 100))
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
axs[0].imshow(rgb)
axs[0].set_title("Sentinel-2 2023 geomedian (central Accra)")
l2 = l[rs, cs]
axs[1].imshow(l2, cmap=cm3, vmin=0, vmax=2, interpolation="nearest")
axs[1].set_title("Reference 2023")
c = maps[2023][5][rs, cs].astype(float)
c[c == 255] = np.nan
axs[2].imshow(c, cmap=cm3, vmin=0, vmax=2, interpolation="nearest")
axs[2].set_title("Model 2023")
for ax in axs:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/zoom_central.png", dpi=130)
plt.close()
print("figs ok")
