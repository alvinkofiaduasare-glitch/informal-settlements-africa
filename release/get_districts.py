# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Download administrative areas (Overture Maps divisions, from OpenStreetMap and geoBoundaries)
that intersect each city window, for district-level statistics in the web map.

Stage: 18 (web map districts; step 1 of 2, then prepare_districts.py).
Inputs:  {WEB_DATA}/cities.json (city bounding boxes) and the Overture Maps release on public S3 (no account needed).
Outputs: {DATA_ROOT}/districts/<city>.parquet with all division areas that touch each city window.
Run:     python release/get_districts.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import *  # noqa: E402,F403
import pyarrow.dataset as ds  # noqa: E402
import pyarrow.fs as fs  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

REL = "overturemaps-us-west-2/release/2026-11-18.0"  # Overture release used for the districts
# Anonymous S3 access. proxy_options and tls_ca_file_path are only needed behind the cloud proxy used here;
# on a normal computer they can be removed.
s3 = fs.S3FileSystem(anonymous=True, region="us-west-2", proxy_options=os.environ.get("HTTPS_PROXY"),
                     tls_ca_file_path=os.path.expanduser("~/.ccr/ca-bundle.crt"))
OUT = f"{DATA_ROOT}/districts"
os.makedirs(OUT, exist_ok=True)
d = ds.dataset(f"{REL}/theme=divisions/type=division_area/", filesystem=s3, format="parquet")  # the division_area table (polygons of countries, regions, counties, neighbourhoods)
cities = json.load(open(f"{WEB_DATA}/cities.json"))["cities"]
for c in cities:
    (ymin, xmin), (ymax, xmax) = c["bounds"]
    # keep areas whose bounding box overlaps the city window
    f = ((ds.field("bbox", "xmin") < xmax) & (ds.field("bbox", "xmax") > xmin)
         & (ds.field("bbox", "ymin") < ymax) & (ds.field("bbox", "ymax") > ymin))
    cols = [k for k in ["id", "subtype", "class", "names", "country", "region", "admin_level", "is_land", "geometry"] if k in d.schema.names]
    t = d.to_table(columns=cols, filter=f)
    pq.write_table(t, f"{OUT}/{c['id']}.parquet")
    print(c["id"], t.num_rows, flush=True)
