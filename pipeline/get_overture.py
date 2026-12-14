# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Extract Overture Maps (OSM-derived) road segments and places for the Accra study area."""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import pyarrow.dataset as ds, pyarrow.fs as fs, pyarrow.parquet as pq, pyarrow.compute as pc, os, sys

REL = "overturemaps-us-west-2/release/2026-11-18.0"
s3 = fs.S3FileSystem(
    anonymous=True,
    region="us-west-2",
    proxy_options=os.environ.get("HTTPS_PROXY"),
    tls_ca_file_path=os.path.expanduser("~/.ccr/ca-bundle.crt"),
)
xmin, ymin, xmax, ymax = -0.59, 5.43, 0.11, 5.89


def get(theme, typ, cols, out):
    d = ds.dataset(f"{REL}/theme={theme}/type={typ}/", filesystem=s3, format="parquet")
    f = (
        (ds.field("bbox", "xmin") < xmax)
        & (ds.field("bbox", "xmax") > xmin)
        & (ds.field("bbox", "ymin") < ymax)
        & (ds.field("bbox", "ymax") > ymin)
    )
    cols = [c for c in cols if c in d.schema.names]
    t = d.to_table(columns=cols, filter=f, use_threads=True)
    pq.write_table(t, out)
    print(out, t.num_rows, flush=True)


# get('transportation','segment',['id','subtype','class','subclass','road_surface','geometry'],f'{DATA_ROOT}/overture/segments.parquet')
get(
    "places",
    "place",
    ["id", "names", "categories", "basic_category", "confidence", "geometry"],
    f"{DATA_ROOT}/overture/places.parquet",
)
get(
    "base",
    "land_use",
    ["id", "subtype", "class", "names", "geometry"],
    f"{DATA_ROOT}/overture/landuse.parquet",
)
