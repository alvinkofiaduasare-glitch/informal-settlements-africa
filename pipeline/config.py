# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Folder settings for the whole pipeline.

Stage: 0 (setup). Imported by every other script through common.py.

Every script reads and writes through these paths. Override any of them with an
environment variable before running a script, for example:

    export ISA_DATA=/data/informal       # raw downloads (Sentinel, buildings, roads)
    export ISA_WORK=/scratch/informal    # intermediate rasters, features, models
    export ISA_OUT=~/informal_outputs    # tables, maps, validation packs

By default everything is placed inside the repository folder (and ignored by git).
"""

import os
from pathlib import Path

# Folder that holds the repository (one level above pipeline/).
REPO = Path(__file__).resolve().parents[1]
# Folder of the pipeline scripts themselves; some scripts call others from here.
CODE_DIR = str(Path(__file__).resolve().parent)


def _env(name, default):
    """Return the environment variable `name` if it is set, otherwise `default`; '~' is expanded."""
    return os.path.expanduser(os.environ.get(name, str(default)))


DATA_ROOT = _env("ISA_DATA", REPO / "data")  # raw downloads
WORK_ROOT = _env(
    "ISA_WORK", REPO / "work"
)  # intermediate products; one sub-folder per transfer city
OUT_DIR = _env(
    "ISA_OUT", REPO / "outputs"
)  # Accra outputs: tables, maps, validation packs, models
MULTI_DIR = _env("ISA_MULTI", f"{OUT_DIR}/multicity")  # transfer-city outputs
LABELS_DIR = _env(
    "ISA_LABELS", OUT_DIR
)  # where the interpreters' returned label files are kept
EXT_DIR = _env(
    "ISA_EXT", f"{DATA_ROOT}/external"
)  # third-party downloads (URL lists, IDEAMAPS clone)
RELEASE_DIR = _env(
    "ISA_RELEASE", f"{OUT_DIR}/informal_settlements_data"
)  # public data release
WEB_DATA = _env(
    "ISA_WEB_DATA", REPO / "webmap" / "site" / "data"
)  # web map overlays and statistics

# Create the three main folders on first use so that no script fails on a missing folder.
for _d in (DATA_ROOT, WORK_ROOT, OUT_DIR):
    os.makedirs(_d, exist_ok=True)


def informal_col(df, epoch):
    """Name of the informal settlement yes/no column for an epoch in a label table.

    Released label tables use informal_<year>. Label sheets as returned by the interpreters use
    informal_<year> (rounds after 2026-12-16) or duf_<year> (earlier rounds): earlier names of the same
    yes/no question, so all three are accepted.
    """
    for c in (f"informal_{epoch}", "informal" + f"_{epoch}", "duf" + f"_{epoch}"):
        if c in df.columns:
            return c
    return "duf" + f"_{epoch}"


def shp_safe(df):
    """Shorten column names that exceed the 10-character limit of shapefile fields.

    informal2017 -> inf2017, informalzs2017 -> infzs2017, KO_informal2017 -> KO_inf2017.
    GeoPackage and CSV copies keep the full names.
    """
    import re
    return df.rename(columns=lambda c: re.sub(r"^((?:KO|YB)_)?informal(zs)?(\d{4})$",
                                              lambda m: (m.group(1) or "") + "inf" + (m.group(2) or "") + m.group(3), c))
