# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Scale sensitivity of the 100 m analytical unit: how much strict-informal and DUF area survives majority aggregation
to coarser cells, and how much lies in small patches.

Stage: 9 (sensitivity analysis). Accra 2023.
Inputs:  {WORK_ROOT}/strict_final_2023.tif (core informal map, band 2) and {OUT_DIR}/maps/broad_fabric_2023.tif
         (deprived/unplanned fabric map, band 4).
Outputs: {WORK_ROOT}/scale_sensitivity.json: patch sizes and the area kept at 200, 300 and 500 m cells.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import numpy as np, rasterio, json
from scipy import ndimage

out = {}
for nm, f, b in [
    ("strict", f"{WORK_ROOT}/strict_final_2023.tif", 2),  # (layer name, file, band holding the class)
    ("broad", f"{OUT_DIR}/maps/broad_fabric_2023.tif", 4),
]:
    with rasterio.open(f) as r:
        c = r.read(b)
    m = (c == 2).astype(np.uint8)  # 1 where the layer's positive class is mapped
    A0 = m.sum() / 100  # area at 100 m, km2
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))  # patches of touching cells (8 neighbours)
    sz = np.bincount(lab.ravel())[1:]  # patch sizes in cells (1 cell = 1 ha)
    d = {
        "area_100m_km2": float(A0),
        "patches": int(n),
        "median_patch_ha": float(np.median(sz)),
        "share_area_in_patches_lt4ha": float(sz[sz < 4].sum() / sz.sum()),
        "share_area_in_patches_lt9ha": float(sz[sz < 9].sum() / sz.sum()),
        "share_area_in_patches_lt25ha": float(sz[sz < 25].sum() / sz.sum()),
    }
    for k in [2, 3, 5]:  # aggregate to 200, 300 and 500 m cells
        H, W = (m.shape[0] // k) * k, (m.shape[1] // k) * k
        frac = m[:H, :W].reshape(H // k, k, W // k, k).mean((1, 3))  # share of positive 100 m cells
        maj = (frac > 0.5).sum() * k * k / 100  # area if a coarse cell is positive by majority
        # Share of the original positive 100 m cells that fall inside a positive coarse cell.
        hit = (
            np.kron((frac > 0.5).astype(np.uint8), np.ones((k, k), np.uint8))
            & m[:H, :W]
        ).sum() / m[:H, :W].sum()
        d[f"{k * 100}m"] = dict(
            area_km2=float(maj),
            area_ratio=float(maj / A0),
            share_of_100m_cells_retained=float(hit),
            mean_purity_of_positive_cells=float(frac[frac > 0.5].mean()),
        )
    out[nm] = d
print(json.dumps(out, indent=1))
json.dump(out, open(f"{WORK_ROOT}/scale_sensitivity.json", "w"), indent=1)
