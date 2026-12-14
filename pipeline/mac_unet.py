# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Full-size U-Net for Accra informal settlement mapping, GPU (Apple MPS / CUDA) version.
Same inputs, labels, 3.2 km spatial-block folds (seed 42) and pooled 2017+2020+2023 training as the
cloud CPU run (unet_cv.py), so results are directly comparable with XGBoost.
Differences from the CPU run: ImageNet-pretrained ResNet-34 encoder (segmentation_models_pytorch),
batch 32, many more epochs, cosine LR, flips/rotations, CE + Dice loss.

usage:
  python mac_unet.py --data DATA_DIR --ref REF_DIR --out OUT_DIR [--epochs 40] [--bench]
DATA_DIR holds stack10_{2017,2020,2023,2026q}.npy ; REF_DIR holds ref_{2017,2020,2023}.tif
Outputs in OUT_DIR: oof_unetgpu.npy (3,H,W probabilities, 2023, spatially independent),
pred_unetgpu_{2017,2020,2023,2026}.npy (3,H,W, mean of the 5 fold models), log.json

Stage: 6 (models: the GPU U-Net used in the final ensemble). Accra.
This run took about 4.2 hours on an Apple M2 Pro (16 GB). The 5 saved models are unetgpu_fold<k>.pt.
--bench trains 30 steps only and prints the time, to estimate how long a full run will take.
"""

import argparse, json, os, time, numpy as np, torch, torch.nn.functional as Fn, rasterio
import segmentation_models_pytorch as smp

# ---- command-line options
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)  # folder with the stack10_*.npy files
ap.add_argument("--ref", required=True)  # folder with the ref_*.tif labels
ap.add_argument("--out", required=True)  # output folder
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--bs", type=int, default=32)  # batch size
ap.add_argument("--encoder", default="resnet34")
ap.add_argument("--bench", action="store_true")
ap.add_argument("--folds", default="0,1,2,3,4")  # which folds to train (all by default)
ap.add_argument("--no-pretrained", action="store_true")  # start from random weights instead of ImageNet
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
# Use the Apple GPU if present, otherwise an NVIDIA GPU, otherwise the CPU.
dev = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)
print("device", dev, flush=True)
torch.manual_seed(0)
np.random.seed(0)
H100, W100, BLOCK, P = 560, 657, 32, 160  # Accra 100 m grid size, block size (cells), patch size (pixels)
PC = P // 10  # patch size in 100 m cells
TRAIN = ["2017", "2020", "2023"]  # pooled training years
PRED = {"2017": "2017", "2020": "2020", "2023": "2023", "2026": "2026q"}  # epoch -> stack used for mapping
stacks = {
    t: np.load(f"{A.data}/stack10_{t}.npy", mmap_mode="r")
    for t in set(TRAIN) | set(PRED.values())
}
labs = {}
for t in TRAIN:
    with rasterio.open(f"{A.ref}/ref_{t}.tif") as r:
        labs[t] = r.read(1).astype("uint8")
# identical block -> fold mapping to the ML models and the CPU U-Net
rr, cc = np.divmod(np.arange(H100 * W100), W100)
allblocks = (rr // BLOCK) * 1000 + (cc // BLOCK)
ub = np.unique(allblocks)
rng = np.random.default_rng(42)
fmap = dict(zip(ub, rng.permutation(len(ub)) % 5))
patches = [
    (pr, pc) for pr in range(0, H100 - PC + 1, PC) for pc in range(0, W100 - PC + 1, PC)
]
pfold = np.array([fmap[(pr // BLOCK) * 1000 + pc // BLOCK] for pr, pc in patches])  # fold of each patch


def get(tag, pr, pc, aug=False):
    """One training patch (15 x 160 x 160) and its labels repeated from 100 m to 10 m; random
    rotation and mirroring when aug=True. Missing input values are set to 0."""
    x = np.nan_to_num(
        np.asarray(
            stacks[tag][:, pr * 10 : pr * 10 + P, pc * 10 : pc * 10 + P],
            dtype="float32",
        )
    )
    y = np.repeat(
        np.repeat(labs[tag][pr : pr + PC, pc : pc + PC], 10, 0), 10, 1
    ).astype("int64")
    y[y == 255] = -100  # ignored by both losses
    if aug:
        k = np.random.randint(4)
        x = np.rot90(x, k, (1, 2))
        y = np.rot90(y, k)
        if np.random.rand() < 0.5:
            x = x[:, :, ::-1]
            y = y[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


W_CLS = torch.tensor([1.0, 1.0, 5.0], device=dev)  # cross-entropy weights: informal x 5
dice = smp.losses.DiceLoss("multiclass", ignore_index=-100)  # Dice loss rewards overlap of the rare class


def make():
    """A fresh U-Net with a ResNet-34 encoder, 15 input channels and 3 classes."""
    return smp.Unet(
        A.encoder,
        encoder_weights=None if A.no_pretrained else "imagenet",
        in_channels=15,
        classes=3,
    ).to(dev)


def train(train_idx, log):
    """Train one model on the patches in train_idx; appends run details to `log`."""
    # Patches with at least 20 % labelled cells, from every training year.
    items = [
        (t, i)
        for t in TRAIN
        for i in train_idx
        if (
            labs[t][
                patches[i][0] : patches[i][0] + PC, patches[i][1] : patches[i][1] + PC
            ]
            != 255
        ).mean()
        > 0.2
    ]
    # Patches containing informal cells are drawn 5 times as often.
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
    net = make()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    spe = max(1, len(items) // A.bs)  # steps per epoch
    steps = (3 if A.bench else A.epochs) * spe if not A.bench else 30
    # One-cycle schedule: 10 % warm-up to 1e-3, then a cosine decay.
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, 1e-3, total_steps=steps, pct_start=0.1
    )
    net.train()
    t0 = time.time()
    for st in range(steps):
        b = np.random.choice(len(items), A.bs, p=w)
        xs, ys = zip(*[get(items[j][0], *patches[items[j][1]], aug=True) for j in b])
        x = torch.from_numpy(np.stack(xs)).to(dev)
        y = torch.from_numpy(np.stack(ys)).to(dev)
        out = net(x)
        loss = Fn.cross_entropy(out, y, weight=W_CLS, ignore_index=-100) + dice(out, y)  # CE + Dice
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if st % 100 == 0 or st == steps - 1:
            el = time.time() - t0
            print(
                f"  step {st + 1}/{steps} loss {loss.item():.3f} {el:.0f}s (~{el / (st + 1) * steps / 60:.0f} min/fold)",
                flush=True,
            )
    log.append({"items": len(items), "steps": steps, "sec": time.time() - t0})
    return net


@torch.no_grad()
def predict(net, tag, idx, pad=16):
    """Predict patches idx of stack `tag` with a 16-pixel context margin; returns 100 m probabilities per patch."""
    net.eval()
    S = stacks[tag]
    out = {}
    for i in idx:
        pr, pc = patches[i]
        r0, c0 = pr * 10 - pad, pc * 10 - pad
        x = np.zeros((15, P + 2 * pad, P + 2 * pad), "float32")
        rs, cs = max(r0, 0), max(c0, 0)
        re, ce = min(r0 + P + 2 * pad, S.shape[1]), min(c0 + P + 2 * pad, S.shape[2])
        x[:, rs - r0 : re - r0, cs - c0 : ce - c0] = np.nan_to_num(S[:, rs:re, cs:ce])
        p = (
            torch.softmax(net(torch.from_numpy(x)[None].to(dev)), 1)[0]
            .cpu()
            .numpy()[:, pad : pad + P, pad : pad + P]
        )
        out[i] = p.reshape(3, PC, 10, PC, 10).mean((2, 4))  # 10 m -> 100 m
    return out


def to_grid(pred):
    """Place patch predictions on the full 100 m grid."""
    G = np.full((3, H100, W100), np.nan, "float32")
    for i, p in pred.items():
        pr, pc = patches[i]
        G[:, pr : pr + PC, pc : pc + PC] = p
    return G


log = []
T0 = time.time()
OOF = np.full((3, H100, W100), np.nan, "float32")  # 2023 out-of-fold probabilities
FULL = {e: np.zeros((3, H100, W100), "float32") for e in PRED}  # mean of fold models, per epoch
folds = [int(k) for k in A.folds.split(",")]
for k in folds:
    tr = np.flatnonzero(pfold != k)
    te = np.flatnonzero(pfold == k)
    print(f"fold {k}: {len(tr)} train patches", flush=True)
    net = train(tr, log)
    if A.bench:
        print("benchmark done:", json.dumps(log[-1]))
        raise SystemExit
    torch.save(net.state_dict(), f"{A.out}/unetgpu_fold{k}.pt")
    g = to_grid(predict(net, "2023", te))  # held-out fold only, for honest scores
    OOF = np.where(np.isnan(OOF), g, OOF)
    for e, t in PRED.items():
        # Whole-window prediction of every epoch; each fold model adds 1/5 of the mean.
        FULL[e] += np.nan_to_num(to_grid(predict(net, t, range(len(patches))))) / len(
            folds
        )
    # Save after every fold so a stopped run keeps its progress.
    np.save(f"{A.out}/oof_unetgpu.npy", OOF)
    json.dump(
        {
            "device": str(dev),
            "encoder": A.encoder,
            "epochs": A.epochs,
            "bs": A.bs,
            "folds_done": log,
            "total_min": (time.time() - T0) / 60,
        },
        open(f"{A.out}/log.json", "w"),
        indent=1,
    )
for e in PRED:
    np.save(f"{A.out}/pred_unetgpu_{e}.npy", FULL[e])
print("ALL DONE", (time.time() - T0) / 60, "min")
