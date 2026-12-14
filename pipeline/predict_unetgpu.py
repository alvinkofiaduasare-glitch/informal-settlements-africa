# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Apply the 5 fold models of the GPU-trained U-Net (mac_unet.py) to any 10 m stack; output = mean of fold
probabilities on the 100 m grid, (3,H,W) .npy. Runs on CPU, MPS or CUDA.
usage: predict_unetgpu.py MODEL_DIR STACK_DIR OUT_DIR TAG [TAG ...]   (TAG e.g. 2026h -> stack10_2026h.npy)"""

import sys, numpy as np, torch, segmentation_models_pytorch as smp

MD, SD, OD = sys.argv[1:4]
TAGS = sys.argv[4:]
dev = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)
torch.set_num_threads(4)
P = 160
PC = P // 10
pad = 16
nets = []
for k in range(5):
    n = smp.Unet("resnet34", encoder_weights=None, in_channels=15, classes=3)
    n.load_state_dict(torch.load(f"{MD}/unetgpu_fold{k}.pt", map_location="cpu"))
    nets.append(n.to(dev).eval())
for t in TAGS:
    S = np.load(f"{SD}/stack10_{t}.npy", mmap_mode="r")
    H100, W100 = S.shape[1] // 10, S.shape[2] // 10
    G = np.zeros((3, H100, W100), "float32")
    rr = list(range(0, H100 - PC + 1, PC))
    cc = list(range(0, W100 - PC + 1, PC))
    if rr[-1] != H100 - PC:
        rr.append(H100 - PC)
    if cc[-1] != W100 - PC:
        cc.append(W100 - PC)
    patches = [(pr, pc) for pr in rr for pc in cc]
    with torch.no_grad():
        for b in range(0, len(patches), 8):
            xs = []
            for pr, pc in patches[b : b + 8]:
                r0, c0 = pr * 10 - pad, pc * 10 - pad
                x = np.zeros((15, P + 2 * pad, P + 2 * pad), "float32")
                rs, cs = max(r0, 0), max(c0, 0)
                re, ce = (
                    min(r0 + P + 2 * pad, S.shape[1]),
                    min(c0 + P + 2 * pad, S.shape[2]),
                )
                x[:, rs - r0 : re - r0, cs - c0 : ce - c0] = np.nan_to_num(
                    S[:, rs:re, cs:ce]
                )
                xs.append(x)
            x = torch.from_numpy(np.stack(xs)).to(dev)
            p = sum(torch.softmax(n(x), 1) for n in nets).cpu().numpy() / len(nets)
            for (pr, pc), pp in zip(patches[b : b + 8], p):
                G[:, pr : pr + PC, pc : pc + PC] = (
                    pp[:, pad : pad + P, pad : pad + P]
                    .reshape(3, PC, 10, PC, 10)
                    .mean((2, 4))
                )
            if b % 400 == 0:
                print(t, b, len(patches), flush=True)
    np.save(f"{OD}/pred_unetgpu_{t}.npy", G)
    print(
        t,
        "informal km2",
        float(((G.argmax(0) == 2) & (G.sum(0) > 0)).sum() * 0.01),
        flush=True,
    )
