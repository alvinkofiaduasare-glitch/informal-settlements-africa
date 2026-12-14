# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""U-Net definition shared by training and prediction."""

import torch, torch.nn as nn, torch.nn.functional as Fn


def conv(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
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
