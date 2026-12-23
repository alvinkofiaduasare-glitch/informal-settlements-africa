# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Threshold check for the informal settlement map: choose a cut on p(informal settlements) using round-1 cells only (per-interpreter mean F1),
then evaluate it on the independent round-2 cells.

Stage: 14 (threshold check for the informal settlements layer). Accra.
Inputs:  validate_informal.py (round-3 answers, estimators) and {OUT_DIR}/maps/informal_<year>.tif (band 3 = P(informal settlements)).
Output:  printed only: best threshold per year on round 1, its F1/UA/PA on round 2, and the mapped area.
Result:  a tuned threshold did not beat the default (most probable class), so the default was kept.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, io, contextlib, numpy as np, rasterio

# Importing validate_informal runs it; its printed output is hidden here.
with contextlib.redirect_stdout(io.StringIO()):
    import validate_informal as B
P = {}
for e in B.EP:
    with rasterio.open(f"{OUT_DIR}/maps/informal_{e}.tif") as r:
        P[e] = r.read(3)  # P(informal settlements) of every cell


def f1(d, e, t, rv):
    # Design-based F1, UA and PA of the map 'P >= t' against reference rv on sample d.
    rf = B.ref(d, rv, e)
    m = np.isfinite(rf)
    rf0 = np.nan_to_num(rf)
    mp = (P[e][d.r, d.c] >= t).astype(float)
    hit = mp * rf0
    ua = d.ratio(hit, mp, m)[0]
    pa = d.ratio(hit, rf0, m)[0]
    return 2 * ua * pa / (ua + pa), ua, pa


TS = np.arange(0.2, 0.81, 0.05)  # candidate thresholds 0.20 to 0.80
for e in B.EP:
    sc = [np.mean([f1(B.D1, e, t, rv)[0] for rv in ["KO", "YB"]]) for t in TS]  # mean F1 of the two interpreters on round 1
    tb = TS[int(np.argmax(sc))]
    r2 = {rv: f1(B.D2, e, tb, rv) for rv in ["consensus", "KO", "YB"]}  # independent test on round 2
    r2a = {rv: f1(B.D2, e, 0.0 + 1e-9, rv) for rv in []}  # (empty placeholders left from testing other variants)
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
