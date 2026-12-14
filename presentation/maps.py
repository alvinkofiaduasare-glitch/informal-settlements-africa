# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
# Stage: 19 (seminar slides): map images for the deck.
# Run from presentation/: python maps.py
# Outputs: img/map_accra_2023.png, img/map_<city>_2023.png (pooled DUF map per city), img/africa_locator.png
# and a dark-background version africa_locator_dark.png (needs dl/ne.geojson, Natural Earth countries).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import *  # noqa: E402,F403
import rasterio, numpy as np, geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

plt.rcParams["font.family"] = "DejaVu Sans"
INK = "#2B2F2C"
MUTED = "#6B6F69"
C = {
    "sea": "#DCE6EA",
    "nb": "#F1F0EA",
    "formal": "#9AA7B2",
    "duf": "#E0A030",
    "core": "#B5381F",
}


# Combine a DUF class map and, optionally, a core informal map into one 5-colour map:
# 0 sea/no data, 1 non-built, 2 formal/other built, 3 DUF, 4 core informal (drawn on top).
def classmap(dpath, cpath=None, band=4):
    r = rasterio.open(dpath)
    a = r.read(band)
    m = np.full(a.shape, 0, np.uint8)  # 0 sea/nodata
    m[a == 0] = 1
    m[a == 1] = 2
    m[a == 2] = 3
    if cpath:
        c = rasterio.open(cpath).read(2)
        m[c == 2] = 4
    return m, r


cmap = ListedColormap([C["sea"], C["nb"], C["formal"], C["duf"], C["core"]])
# Accra
base = f"{OUT_DIR}/deliverables_accra/01_rasters/"
m, r = classmap(base + "deprived_fabric_2023.tif", base + "core_informal_2023.tif")
w = rasterio.open(f"{WORK_ROOT}/feat_s2_2023.tif").read(16)  # band 16 = MNDWI (water index)
m[(w > 0) & (m == 1)] = 0  # non-built cells that are water are shown as sea
m[~np.isfinite(w)] = 0
fig = plt.figure(figsize=(9, 7.7), dpi=220)
ax = fig.add_axes([0, 0, 1, 1])
b = r.bounds
ax.imshow(
    m,
    cmap=cmap,
    vmin=0,
    vmax=4,
    extent=[b.left, b.right, b.bottom, b.top],
    interpolation="nearest",
)
ax.set_axis_off()
x0 = b.left + 3000
y0 = b.bottom + 3000
ax.plot([x0, x0 + 10000], [y0, y0], color=INK, lw=3, solid_capstyle="butt")
ax.text(x0 + 5000, y0 + 900, "10 km", ha="center", color=INK, fontsize=11)
fig.savefig("img/map_accra_2023.png", facecolor=C["sea"])
plt.close(fig)
# small multiples, pooled DUF 2023 (band 2 class)
# city id and display name of each small map
cities = [
    ("kumasi", "Kumasi"),
    ("lagos", "Lagos"),
    ("nairobi", "Nairobi"),
    ("dar", "Dar es Salaam"),
    ("capetown", "Cape Town"),
    ("juba", "Juba"),
]
cm2 = ListedColormap([C["sea"], C["nb"], C["formal"], C["duf"]])
for k, n in cities:
    r = rasterio.open(f"{MULTI_DIR}/{k}/maps/duf_pooled_2023.tif")
    a = r.read(2)
    p = r.read(1)
    mm = np.zeros(a.shape, np.uint8)
    valid = np.isfinite(p)
    mm[valid & (a == 0)] = 1
    mm[valid & (a == 1)] = 2
    mm[valid & (a == 2)] = 3
    import os

    fp = f"{WORK_ROOT}/{k}/feat_s2_2023.tif"
    if os.path.exists(fp):
        w = rasterio.open(fp).read(16)
        mm[((w > 0) | ~np.isfinite(w)) & (mm == 1)] = 0
    fig = plt.figure(figsize=(5, 5), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(mm, cmap=cm2, vmin=0, vmax=3, interpolation="nearest")
    ax.set_axis_off()
    fig.savefig(f"img/map_{k}_2023.png", facecolor=C["sea"])
    plt.close(fig)
    print(k, a.shape, np.unique(a, return_counts=True))
# Africa locator
w = gpd.read_file("dl/ne.geojson")
af = w[w.CONTINENT == "Africa"]
fig = plt.figure(figsize=(6, 6.6), dpi=220)
ax = fig.add_axes([0, 0, 1, 1])
af.plot(ax=ax, color="#E4E2DA", edgecolor="white", lw=0.6)
pts = {
    "Accra": (-0.19, 5.6, "dev"),
    "Kumasi": (-1.62, 6.69, "test"),
    "Lagos": (3.38, 6.52, "test"),
    "Nairobi": (36.82, -1.29, "test"),
    "Dar es Salaam": (39.28, -6.79, "test"),
    "Cape Town": (18.42, -33.92, "test"),
    "Juba": (31.58, 4.85, "test"),
    "Kano": (8.52, 12.0, "map"),
    "Tamale": (-0.84, 9.4, "map"),
    "Monrovia": (-10.8, 6.3, "map"),
}
off = {
    "Accra": (-1, -3.2, "right"),
    "Kumasi": (-1.6, 1.2, "right"),
    "Lagos": (1.2, -2.6, "left"),
    "Nairobi": (1.6, 0.6, "left"),
    "Dar es Salaam": (1.6, -1.2, "left"),
    "Cape Town": (1.6, -0.6, "left"),
    "Juba": (1.6, 0.4, "left"),
    "Kano": (1.2, 0.6, "left"),
    "Tamale": (-1.2, 1.0, "right"),
    "Monrovia": (-1.2, -1.2, "right"),
}
for n, (x, y, t) in pts.items():
    if t == "dev":
        ax.scatter(
            x,
            y,
            s=170,
            marker="*",
            color=C["core"],
            edgecolor="white",
            lw=0.8,
            zorder=5,
        )
    elif t == "test":
        ax.scatter(x, y, s=60, color=INK, edgecolor="white", lw=0.8, zorder=5)
    else:
        ax.scatter(x, y, s=45, facecolor="white", edgecolor=MUTED, lw=1.2, zorder=5)
    dx, dy, ha = off[n]
    ax.text(
        x + dx,
        y + dy,
        n,
        ha=ha,
        va="center",
        fontsize=10.5,
        color=INK if t != "map" else MUTED,
        zorder=6,
    )
ax.set_xlim(-20, 55)
ax.set_ylim(-37, 38)
ax.set_axis_off()
fig.savefig("img/africa_locator.png", transparent=True)
# Dark version: recolour the labels and points for a dark slide background.
for t in ax.texts:
    t.set_color("#E8E9E4" if t.get_color() == INK else "#9AA7B2")
for c in ax.collections[1:]:
    fc = c.get_facecolor()
    if len(fc) and fc[0][0] < 0.3:
        c.set_facecolor("#FFFFFF")
        c.set_edgecolor("#18201D")
ax.collections[0].set_facecolor("#3A423E")
ax.collections[0].set_edgecolor("#18201D")
fig.savefig("img/africa_locator_dark.png", transparent=True)
plt.close(fig)
