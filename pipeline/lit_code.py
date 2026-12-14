# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Keyword-based coding of the project literature corpus (first pass; verified manually for key papers)."""

import re, os, sys, json, collections, pandas as pd

D = sys.argv[1]
out = sys.argv[2]
pats = {
    "landsat": r"\blandsat",
    "sentinel2": r"sentinel[- ]?2|\bmsi\b",
    "sentinel1": r"sentinel[- ]?1\b|\bsar\b",
    "vhr": r"worldview|quickbird|pleiades|geoeye|spot[- ]?[67]|ikonos|google earth|very high resolution|\bvhr\b|uav|drone|planetscope",
    "nightlights": r"night[- ]?time light|viirs|dmsp",
    "gee": r"google earth engine|\bgee\b",
    "mlc": r"maximum likelihood",
    "rf": r"random forest",
    "svm": r"support vector",
    "xgb": r"xgboost|gradient boost",
    "dt": r"decision tree|\bcart\b",
    "ann": r"artificial neural|multi[- ]?layer perceptron|\bmlp\b|neural network",
    "cnn": r"convolutional|\bcnn\b|u-?net|deep learning|resnet|lstm",
    "obia": r"object[- ]based|\bobia\b|\bgeobia\b|segmentation",
    "camarkov": r"ca[- ]?markov|cellular automat",
    "sleuth": r"\bsleuth\b",
    "lcm": r"land change modeler|\blcm\b",
    "entropy": r"shannon",
    "metrics": r"landscape metric|fragstats|spatial metric",
    "intensity": r"intensity analysis",
    "kappa": r"kappa",
    "f1": r"f1[- ]?score|f-score|f-measure",
    "iou": r"\biou\b|intersection over union|jaccard",
    "olofsson": r"olofsson|area[- ]adjusted|error[- ]adjusted|unbiased (area )?estimat|stratified (random )?sampl",
    "spatialcv": r"spatial(ly)? (cross[- ]validation|independent|block)|block(ed)? cross",
    "informal": r"informal settlement|\bslum|deprived area|unplanned|squatter",
    "morphology": r"building footprint|building density|morpholog",
    "osm": r"openstreetmap|\bosm\b",
    "census": r"\bcensus\b",
    "texture": r"\bglcm\b|texture|lacunarity|\bhog\b",
}
rows = []
for f in sorted(os.listdir(D)):
    t = open(os.path.join(D, f), errors="ignore").read()
    tl = t.lower()
    # cut references section
    i = max(
        tl.rfind("\nreferences"), tl.rfind("\nreference\n"), tl.rfind("\nbibliography")
    )
    body = tl[:i] if i > len(tl) * 0.5 else tl
    r = {"file": f[:-4], "words": len(t.split())}
    for k, p in pats.items():
        r[k] = len(re.findall(p, body))
    oa = [
        float(x)
        for x in re.findall(r"overall accuracy[^0-9]{0,40}?(\d{2}(?:\.\d+)?)\s?%", body)
        if 50 < float(x) <= 100
    ]
    r["oa_reported"] = ";".join(sorted(set(f"{x:g}" for x in oa))[:6])
    yrs = [int(y) for y in re.findall(r"\b(19[789]\d|20[0-2]\d)\b", body)]
    r["first_year"] = min(yrs) if yrs else None
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
flags = [c for c in pats]
print("n papers", len(df))
print((df[flags] >= 2).sum().sort_values(ascending=False).to_string())
