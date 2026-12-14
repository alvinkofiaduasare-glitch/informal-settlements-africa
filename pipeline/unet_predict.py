# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Predict every epoch with the 5 fold U-Nets (ensemble), sliding 160 px tiles with 16 px context; output 100 m cells,
class-weight corrected (training used CE weights 1,1,5).

Stage: 7 (mapping with the small CPU U-Net). Accra.
Inputs:  {WORK_ROOT}/models/<name>_fold<k>.pt (unet_cv.py), {WORK_ROOT}/stack10_<tag>.npy.
Outputs: {WORK_ROOT}/pred_<name>_<epoch>.tif in the same 6-band format as predict_ml.py.
Run:     CITY=accra python pipeline/unet_predict.py unet_2023
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, numpy as np, torch, rasterio
from common import *
from unet_model import UNet

torch.set_num_threads(4)
name = sys.argv[1] if len(sys.argv) > 1 else "unet_2023"  # which trained U-Net set to use
# Load the 5 fold models.
nets = []
for k in range(5):
    n = UNet()
    n.load_state_dict(torch.load(f"{WORK_ROOT}/models/{name}_fold{k}.pt"))
    n.eval()
    nets.append(n)
P = 160  # tile size, 10 m pixels
PC = 16  # tile size, 100 m cells
pad = 16  # context margin, pixels
for tag in ["2023", "2017", "2020", "2026q"]:
    S = np.load(f"{WORK_ROOT}/stack10_{tag}.npy", mmap_mode="r")
    G = np.full((5, 3, H100, W100), np.nan, "float32")  # probabilities of each of the 5 models
    with torch.no_grad():
        for pr in range(0, H100 - PC + 1, PC):  # slide over the window tile by tile
            for pc in range(0, W100 - PC + 1, PC):
                r0, c0 = pr * 10 - pad, pc * 10 - pad
                x = np.zeros((15, P + 2 * pad, P + 2 * pad), "float32")
                rs, cs = max(r0, 0), max(c0, 0)
                re, ce = (
                    min(r0 + P + 2 * pad, S.shape[1]),
                    min(c0 + P + 2 * pad, S.shape[2]),
                )
                x[:, rs - r0 : re - r0, cs - c0 : ce - c0] = S[:, rs:re, cs:ce]
                xt = torch.from_numpy(x)[None]
                for k, n in enumerate(nets):
                    # Softmax probabilities, margin removed, averaged from 10 m to 100 m.
                    p = (
                        torch.softmax(n(xt), 1)[0]
                        .numpy()[:, pad : pad + P, pad : pad + P]
                        .reshape(3, PC, 10, PC, 10)
                        .mean((2, 4))
                    )
                    G[k, :, pr : pr + PC, pc : pc + PC] = p
    # Undo the 5x loss weight of the informal class, then renormalise (prior correction for the U-Net).
    G = G / np.array([1, 1, 5.0], "float32")[None, :, None, None]
    G /= G.sum(1, keepdims=True)
    Pm = G.mean(0)  # ensemble mean
    sd = G[:, 2].std(0)  # spread of P(informal) across the 5 models
    ent = -(Pm * np.log(np.clip(Pm, 1e-9, 1))).sum(0) / np.log(3)  # normalised entropy
    cls = np.where(np.isfinite(Pm[0]), np.nan_to_num(Pm).argmax(0), 255).astype(
        "float32"
    )
    st = np.concatenate([Pm, sd[None], ent[None], cls[None]]).astype("float32")
    ep = {"2026q": 2026}.get(tag, int(tag))  # file name uses 2026 for the quarterly stack
    prof = dict(
        driver="GTiff",
        width=W100,
        height=H100,
        count=6,
        dtype="float32",
        crs=CRS,
        transform=TRANSFORM100,
        compress="deflate",
        nodata=np.nan,
    )
    with rasterio.open(f"{WORK_ROOT}/pred_{name}_{ep}.tif", "w", **prof) as d:
        d.write(st)
        [
            d.set_band_description(i + 1, n)
            for i, n in enumerate(
                [
                    "p_nonbuilt",
                    "p_formal",
                    "p_informal",
                    "sd_p_informal",
                    "entropy",
                    "class",
                ]
            )
        ]
    print(tag, "informal km2", float((cls == 2).sum() / 100), flush=True)
