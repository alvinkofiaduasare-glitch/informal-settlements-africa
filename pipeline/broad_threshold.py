# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Threshold check for the broad layer: choose a cut on p(deprived) using round-1 cells only (per-interpreter mean F1),
then evaluate it on the independent round-2 cells."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, io, contextlib, numpy as np, rasterio

with contextlib.redirect_stdout(io.StringIO()):
    import validate_broad as B
P = {}
for e in B.EP:
    with rasterio.open(f"{OUT_DIR}/maps/broad_fabric_{e}.tif") as r:
        P[e] = r.read(3)


def f1(d, e, t, rv):
    rf = B.ref(d, rv, e)
    m = np.isfinite(rf)
    rf0 = np.nan_to_num(rf)
    mp = (P[e][d.r, d.c] >= t).astype(float)
    hit = mp * rf0
    ua = d.ratio(hit, mp, m)[0]
    pa = d.ratio(hit, rf0, m)[0]
    return 2 * ua * pa / (ua + pa), ua, pa


TS = np.arange(0.2, 0.81, 0.05)
for e in B.EP:
    sc = [np.mean([f1(B.D1, e, t, rv)[0] for rv in ["KO", "YB"]]) for t in TS]
    tb = TS[int(np.argmax(sc))]
    r2 = {rv: f1(B.D2, e, tb, rv) for rv in ["consensus", "KO", "YB"]}
    r2a = {rv: f1(B.D2, e, 0.0 + 1e-9, rv) for rv in []}
    base = {rv: f1(B.D2, e, -1, rv) for rv in []}
    am = {rv: None for rv in []}
    mapped = (P[e] >= tb).sum() / 100
    print(
        e,
        "best t (round1)",
        round(tb, 2),
        "round2 F1/UA/PA",
        {k: tuple(round(x, 3) for x in v) for k, v in r2.items()},
        "map area",
        mapped,
    )
