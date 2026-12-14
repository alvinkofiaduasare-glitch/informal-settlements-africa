# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""U-Net (10 m Sentinel-2 + Sentinel-1) with the same 3.2 km spatial-block folds as the ML models.
Pixel labels = 100 m reference upsampled (ignore=255); predictions are averaged back to 100 m cells.
usage: unet_cv.py TRAIN_TAGS (e.g. 2023 or 2017,2020,2023)  [--final]

Stage: 6 (models: small CPU U-Net). Accra.
Inputs:  {WORK_ROOT}/stack10_<tag>.npy (stack10.py) and ref_<tag>.tif (reference labels).
Outputs: {WORK_ROOT}/models/unet_<tags>_fold<k>.pt (5 fold models), {WORK_ROOT}/oof_unet_<tags>.npy
         (2023 out-of-fold probabilities on the 100 m grid, scored by eval_oof.py).
Settings: 160 x 160 pixel patches (1.6 km), batch 16, UNET_EPOCHS (default 14), AdamW with a one-cycle schedule.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, rasterio
from common import *
from dataset import fold_of, BLOCK

torch.set_num_threads(4)
torch.manual_seed(0)  # fixed seeds for reproducible training
np.random.seed(0)
TAGS = sys.argv[1].split(",")  # training years
FINAL = "--final" in sys.argv  # with --final no cross-validation is run
P = 160  # patch size in 10 m pixels
PC = P // 10  # patch size in 100 m cells (16)
EPOCHS = int(os.environ.get("UNET_EPOCHS", 14))
BS = 16  # patches per training step


# Same network as unet_model.py (kept here so this script runs on its own).
def conv(i, o):
    """Two 3 x 3 convolutions, each followed by batch normalisation and ReLU."""
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """4-level U-Net; see unet_model.py for the line-by-line description."""

    def __init__(s, ci=15, nc=3, b=16):
        super().__init__()
        ch = [b, b * 2, b * 4, b * 8]
        s.d = nn.ModuleList(
            [
                conv(ci, ch[0]),
                conv(ch[0], ch[1]),
                conv(ch[1], ch[2]),
                conv(ch[2], ch[3]),
            ]
        )
        s.u = nn.ModuleList(
            [nn.ConvTranspose2d(ch[i], ch[i - 1], 2, 2) for i in (3, 2, 1)]
        )
        s.c = nn.ModuleList([conv(ch[i - 1] * 2, ch[i - 1]) for i in (3, 2, 1)])
        s.h = nn.Conv2d(ch[0], nc, 1)
        s.drop = nn.Dropout2d(0.1)

    def forward(s, x):
        sk = []
        for i, d in enumerate(s.d):
            x = d(x)
            if i < 3:
                sk.append(x)
                x = Fn.max_pool2d(x, 2)
        x = s.drop(x)
        for u, c in zip(s.u, s.c):
            x = u(x)
            x = c(torch.cat([x, sk.pop()], 1))
        return s.h(x)


def labels(tag):
    """100 m reference labels of one year."""
    with rasterio.open(f"{WORK_ROOT}/ref_{tag}.tif") as r:
        return r.read(1).astype("uint8")


# Input stacks (memory-mapped) and labels for the training years plus 2023 (always needed for scoring).
stacks = {
    t: np.load(f"{WORK_ROOT}/stack10_{t}.npy", mmap_mode="r")
    for t in set(TAGS + ["2023"])
}
labs = {t: labels(t) for t in set(TAGS + ["2023"])}
# patch grid & folds (identical block->fold mapping to the ML models)
rr, cc = np.divmod(np.arange(H100 * W100), W100)
allblocks = (rr // BLOCK) * 1000 + (cc // BLOCK)
ub = np.unique(allblocks)
rng = np.random.default_rng(42)  # same seed as dataset.fold_of, so the folds match the tabular models
fmap = dict(zip(ub, rng.permutation(len(ub)) % 5))
# Non-overlapping 1.6 km patches covering the window (top-left cell of each).
patches = [
    (pr, pc) for pr in range(0, H100 - PC + 1, PC) for pc in range(0, W100 - PC + 1, PC)
]
pfold = np.array([fmap[(pr // BLOCK) * 1000 + pc // BLOCK] for pr, pc in patches])  # fold of each patch


def get(tag, pr, pc, aug=False):
    """One training patch: 15-channel image (160 x 160) and its labels repeated from 100 m to 10 m.
    With aug=True the patch is rotated by a random multiple of 90 degrees and sometimes mirrored."""
    x = np.asarray(
        stacks[tag][:, pr * 10 : pr * 10 + P, pc * 10 : pc * 10 + P], dtype="float32"
    )
    y = np.repeat(
        np.repeat(labs[tag][pr : pr + PC, pc : pc + PC], 10, 0), 10, 1
    ).astype("int64")
    y[y == 255] = -100  # PyTorch skips pixels labelled -100 in the loss
    if aug:
        k = np.random.randint(4)
        x = np.rot90(x, k, (1, 2))
        y = np.rot90(y, k)
        if np.random.rand() < 0.5:
            x = x[:, :, ::-1]
            y = y[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


W_CLS = torch.tensor([1.0, 1.0, 5.0])  # loss weights: informal pixels count 5 times (rare class)


def train(train_idx):
    """Train one U-Net on the patches in train_idx (all training years) and return it."""
    # Keep patches where at least 20 % of the cells are labelled.
    items = [
        (t, i)
        for t in TAGS
        for i in train_idx
        if (
            labs[t][
                patches[i][0] : patches[i][0] + PC, patches[i][1] : patches[i][1] + PC
            ]
            != 255
        ).mean()
        > 0.2
    ]
    # oversample patches with informal cells
    # A patch with any informal cell is drawn 5 times as often as one without.
    w = np.array(
        [
            1
            + 4
            * (
                labs[t][
                    patches[i][0] : patches[i][0] + PC,
                    patches[i][1] : patches[i][1] + PC,
                ]
                == 2
            ).any()
            for t, i in items
        ],
        float,
    )
    w /= w.sum()
    net = UNet()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    steps = EPOCHS * (len(items) // BS)  # one epoch = as many steps as there are batches of patches
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)  # learning rate up then down
    net.train()
    t0 = time.time()
    for st in range(steps):
        b = np.random.choice(len(items), BS, p=w)  # draw a batch with the oversampling weights
        xs, ys = zip(*[get(items[j][0], *patches[items[j][1]], aug=True) for j in b])
        x = torch.from_numpy(np.stack(xs))
        y = torch.from_numpy(np.stack(ys))
        loss = Fn.cross_entropy(net(x), y, weight=W_CLS, ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if st % 200 == 0:
            print(
                f"  step {st}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s",
                flush=True,
            )
    return net


@torch.no_grad()
def predict(net, tag, idx, pad=16):
    """Predict patches idx of year `tag`. Each patch is read with 16 extra pixels on every side so the
    network sees context at the edges; the margin is cut off and 10 m probabilities are averaged to 100 m."""
    net.eval()
    S = stacks[tag]
    out = {}
    for i in idx:
        pr, pc = patches[i]
        r0, c0 = pr * 10 - pad, pc * 10 - pad  # top-left corner including the margin
        x = np.zeros((15, P + 2 * pad, P + 2 * pad), "float32")  # zeros where the margin falls outside the window
        rs, cs = max(r0, 0), max(c0, 0)
        re, ce = min(r0 + P + 2 * pad, S.shape[1]), min(c0 + P + 2 * pad, S.shape[2])
        x[:, rs - r0 : re - r0, cs - c0 : ce - c0] = S[:, rs:re, cs:ce]
        p = torch.softmax(net(torch.from_numpy(x)[None]), 1)[0].numpy()[
            :, pad : pad + P, pad : pad + P
        ]
        out[i] = p.reshape(3, PC, 10, PC, 10).mean((2, 4))  # 10 m -> 100 m
    return out


def to_grid(pred):
    """Place patch predictions on the full 100 m grid (3 x H100 x W100)."""
    G = np.full((3, H100, W100), np.nan, "float32")
    for i, p in pred.items():
        pr, pc = patches[i]
        G[:, pr : pr + PC, pc : pc + PC] = p
    return G


name = "unet_" + "-".join(TAGS)
if not FINAL:
    # 5-fold cross-validation: train on 4 folds, predict 2023 on the held-out fold.
    G = np.full((3, H100, W100), np.nan, "float32")
    for k in range(5):
        tr = np.flatnonzero(pfold != k)
        te = np.flatnonzero(pfold == k)
        print("fold", k, len(tr), flush=True)
        net = train(tr)
        torch.save(net.state_dict(), f"{WORK_ROOT}/models/{name}_fold{k}.pt")
        g = to_grid(predict(net, "2023", te))
        G = np.where(np.isnan(G), g, G)  # fill in this fold's patches
    np.save(f"{WORK_ROOT}/oof_{name}.npy", G)
