# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Download administrative areas (Overture Maps divisions, from OpenStreetMap and geoBoundaries)
that intersect each city window, for district-level statistics in the web map."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import *  # noqa: E402,F403
import pyarrow.dataset as ds  # noqa: E402
import pyarrow.fs as fs  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

REL = "overturemaps-us-west-2/release/2026-11-18.0"
s3 = fs.S3FileSystem(anonymous=True, region="us-west-2", proxy_options=os.environ.get("HTTPS_PROXY"),
                     tls_ca_file_path=os.path.expanduser("~/.ccr/ca-bundle.crt"))
OUT = f"{DATA_ROOT}/districts"
os.makedirs(OUT, exist_ok=True)
d = ds.dataset(f"{REL}/theme=divisions/type=division_area/", filesystem=s3, format="parquet")
cities = json.load(open(f"{WEB_DATA}/cities.json"))["cities"]
for c in cities:
    (ymin, xmin), (ymax, xmax) = c["bounds"]
    f = ((ds.field("bbox", "xmin") < xmax) & (ds.field("bbox", "xmax") > xmin)
         & (ds.field("bbox", "ymin") < ymax) & (ds.field("bbox", "ymax") > ymin))
    cols = [k for k in ["id", "subtype", "class", "names", "country", "region", "admin_level", "is_land", "geometry"] if k in d.schema.names]
    t = d.to_table(columns=cols, filter=f)
    pq.write_table(t, f"{OUT}/{c['id']}.parquet")
    print(c["id"], t.num_rows, flush=True)
