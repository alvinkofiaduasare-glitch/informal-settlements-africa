# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
# Stage: 19 (seminar slides): example image chips for the four classes.
# Run from presentation/: python chips.py   (needs deck/example_candidates.csv with cell_id, x, y)
# For each picked validation cell it writes deck/img/s2_<class>_<cell>.png (700 m Sentinel-2 2025 true-colour chip)
# and deck/img/fp_<class>_<cell>.png (400 m view of Google Open Buildings footprints). The white square is the
# 100 m cell that was labelled.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import *  # noqa: E402,F403
import pandas as pd, geopandas as gpd, numpy as np, rasterio, sys
from rasterio.windows import from_bounds
from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import box

g = pd.read_csv("deck/example_candidates.csv").set_index("cell_id")
# two example cells per class, chosen by eye from the labelled samples
picks = {
    "non-built": ["V0008", "V0012"],
    "formal": ["W0445", "V0906"],
    "duf": ["W0473", "W0197"],
    "core": ["W0248", "W0070"],
}
col = {"non-built": "#7FA36B", "formal": "#6E8CA8", "duf": "#E0A030", "core": "#C4472B"}  # footprint colour per class
r = rasterio.open(f"{DATA_ROOT}/s2/annual_2025.tif")
# global stretch from a central sample
W = from_bounds(-30000, 700000, -10000, 720000, r.transform)
samp = r.read([3, 2, 1], window=W).astype(float)
# 2nd-98th percentile stretch shared by all chips, so colours are comparable
lo = [np.nanpercentile(b, 2) for b in samp]
hi = [np.nanpercentile(b, 98) for b in samp]
# building footprints for Accra (Open Buildings v3)
p = pd.read_parquet(
    f"{DATA_ROOT}/ob/accra_ob_v3.parquet",
    columns=["latitude", "longitude", "confidence", "geometry"],
)
for cls, ids in picks.items():
    for cid in ids:
        x, y = g.loc[cid, "x"], g.loc[cid, "y"]
        # S2 chip 700 m
        h = 350  # half-width in metres
        a = r.read(
            [3, 2, 1],
            window=from_bounds(x - h, y - h, x + h, y + h, r.transform),
            boundless=True,
        ).astype(float)
        rgb = (
            np.stack(
                [np.clip((a[i] - lo[i]) / (hi[i] - lo[i]), 0, 1) for i in range(3)], -1
            )
            ** 0.85
        )
        im = Image.fromarray((rgb * 255).astype(np.uint8)).resize(
            (700, 700), Image.LANCZOS
        )
        d = ImageDraw.Draw(im)
        s = 700 / (2 * h)
        # outline of the 100 m labelled cell
        d.rectangle(
            [(h - 50) * s, (h - 50) * s, (h + 50) * s, (h + 50) * s],
            outline=(255, 255, 255),
            width=4,
        )
        im.save(f"deck/img/s2_{cls}_{cid}.png")
        # footprints 400 m
        q = 210  # half-width of the footprint view in metres
        import pyproj

        tr = pyproj.Transformer.from_crs(6933, 4326, always_xy=True)
        lon0, lat0 = tr.transform(x - q - 60, y - q - 60)
        lon1, lat1 = tr.transform(x + q + 60, y + q + 60)
        sub = p[
            (p.longitude.between(lon0, lon1))
            & (p.latitude.between(lat0, lat1))
            & (p.confidence >= 0.7)  # only confident footprints
        ]
        gs = gpd.GeoSeries.from_wkb(sub.geometry.values, crs=4326).to_crs(6933)
        fig = plt.figure(figsize=(7, 7), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor("#1F2421")
        fig.patch.set_facecolor("#1F2421")
        if len(gs):
            gs.plot(ax=ax, color=col[cls], edgecolor="none")
        ax.plot(
            [x - 50, x + 50, x + 50, x - 50, x - 50],
            [y - 50, y - 50, y + 50, y + 50, y - 50],
            color="white",
            lw=2.5,
        )
        ax.set_xlim(x - q, x + q)
        ax.set_ylim(y - q, y + q)
        ax.set_axis_off()
        fig.savefig(f"deck/img/fp_{cls}_{cid}.png", facecolor=fig.get_facecolor())
        plt.close(fig)
        print(cid, cls, len(gs))
