"""List the data release for the atlas Download dialog (webmap/site/data/downloads.json).

The local atlas (serve.py) offers single files from the data release; the online atlas (GitHub Pages)
offers the zips attached to the GitHub release. This script writes both lists.

Stage: 18 (web map downloads; after build_release.py, add_ancillary.py and make_github_release_assets.py).
Usage:
    python3 release/make_downloads_index.py --data PATH/informal_settlements_data \\
        --assets PATH/release_assets --out webmap/site/data/downloads.json [--tag data-v2.0]

Author: Alvin Kofi Adu-Asare
"""
import argparse
import json
import os

GROUPS = {"maps": "maps", "vectors": "vectors", "validation": "validation", "imagery": "imagery", "ancillary": None}


def group(rel):
    # Folder of a file inside its city folder decides its group in the dialog; ancillary rasters count as imagery.
    part = rel.split("/")[1]
    if part == "ancillary":
        return "vectors" if rel.endswith((".gpkg", ".zip")) else "imagery"
    return GROUPS.get(part)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="data-v2.0")
    a = ap.parse_args()
    cities, shared = {}, []
    for city in sorted(os.listdir(a.data)):
        src = os.path.join(a.data, city)
        if not os.path.isdir(src) or city in ("tables",) or city.startswith("."):
            continue
        files = []
        for root, dirs, fs in os.walk(src):
            # serve.py zips a shapefiles folder on request, so it is listed as one <folder>.zip entry
            for d in sorted(dirs):
                if d == "shapefiles":
                    rel = os.path.relpath(os.path.join(root, d), a.data) + ".zip"
                    size = sum(os.path.getsize(os.path.join(root, d, x)) for x in os.listdir(os.path.join(root, d)))
                    anc = "/ancillary/" in rel
                    files.append({"path": rel, "name": ("ancillary_" if anc else "") + "shapefiles.zip (all shapefiles)",
                                  "bytes": size, "group": "vectors"})
            dirs[:] = sorted(d for d in dirs if d not in ("analyst_only", "shapefiles"))
            for f in sorted(fs):
                if f.startswith("."):
                    continue
                rel = os.path.relpath(os.path.join(root, f), a.data)
                g = group(rel)
                if g:
                    files.append({"path": rel, "name": f, "bytes": os.path.getsize(os.path.join(root, f)), "group": g})
        cities[city] = files
    # shared files: the data dictionary, all tables as one zip (made by serve.py on request) and each table
    shared.append({"path": "README.md", "name": "README.md (data dictionary)", "bytes": os.path.getsize(os.path.join(a.data, "README.md"))})
    tabs = []
    for root, dirs, fs in os.walk(os.path.join(a.data, "tables")):
        dirs.sort()
        for f in sorted(fs):
            if not f.startswith("."):
                tabs.append((os.path.relpath(os.path.join(root, f), a.data), os.path.getsize(os.path.join(root, f))))
    shared.append({"path": "tables.zip", "name": "tables.zip (accuracy, area and change tables)", "bytes": sum(b for _, b in tabs)})
    shared += [{"path": r, "name": r[len("tables/"):], "bytes": b} for r, b in tabs]
    rel = {"tag": a.tag, "base": None, "cities": {}, "shared": []}
    for f in sorted(os.listdir(a.assets)):
        p = os.path.join(a.assets, f)
        if f.startswith(".") or not os.path.isfile(p):
            continue
        stem = f[:-4] if f.endswith(".zip") else f
        if stem in cities:
            rel["cities"][stem] = {"name": f, "bytes": os.path.getsize(p)}
        else:
            rel["shared"].append({"name": f, "bytes": os.path.getsize(p)})
    json.dump({"base": "/download/", "cities": cities, "shared": shared, "release": rel}, open(a.out, "w"))
    print("wrote", a.out, {c: len(v) for c, v in cities.items()})


if __name__ == "__main__":
    main()
