# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""U-Net definition shared by training and prediction.

Stage: 6 (models, helper). The small CPU U-Net (about 0.5 million parameters) trained by unet_cv.py and
used by unet_predict.py. The larger GPU U-Net with a ResNet-34 encoder is in mac_unet.py.
Input: 15 channels at 10 m (stack10.py). Output: scores for 3 classes per 10 m pixel.
"""

import torch, torch.nn as nn, torch.nn.functional as Fn


def conv(i, o):
    """Two 3 x 3 convolutions, each followed by batch normalisation and ReLU (the basic U-Net block)."""
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """U-Net with 4 levels. ci = input channels, nc = classes, b = filters at the first level (doubled per level)."""

    def __init__(s, ci=15, nc=3, b=16):
        super().__init__()
        ch = [b, b * 2, b * 4, b * 8]  # 16, 32, 64, 128 filters
        # Encoder: one conv block per level.
        s.d = nn.ModuleList(
            [
                conv(ci, ch[0]),
                conv(ch[0], ch[1]),
                conv(ch[1], ch[2]),
                conv(ch[2], ch[3]),
            ]
        )
        # Decoder: transposed convolutions double the resolution ...
        s.u = nn.ModuleList(
            [nn.ConvTranspose2d(ch[i], ch[i - 1], 2, 2) for i in (3, 2, 1)]
        )
        # ... and conv blocks merge them with the encoder features of the same level (skip connections).
        s.c = nn.ModuleList([conv(ch[i - 1] * 2, ch[i - 1]) for i in (3, 2, 1)])
        s.h = nn.Conv2d(ch[0], nc, 1)  # 1 x 1 convolution to the class scores
        s.drop = nn.Dropout2d(0.1)  # dropout at the bottleneck against over-fitting

    def forward(s, x):
        sk = []  # encoder outputs kept for the skip connections
        for i, d in enumerate(s.d):
            x = d(x)
            if i < 3:
                sk.append(x)
                x = Fn.max_pool2d(x, 2)  # halve the resolution
        x = s.drop(x)
        for u, c in zip(s.u, s.c):
            x = u(x)
            x = c(torch.cat([x, sk.pop()], 1))  # join with the matching encoder level
        return s.h(x)
