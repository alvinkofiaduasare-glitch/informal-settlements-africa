"""Build the files to attach to the GitHub release that the online atlas links to.

The online atlas (GitHub Pages) cannot serve the 1.6 GB data release, so each city
is packed into one zip and attached to a GitHub release tagged data-v3.0 (data-v2.0 and data-v1.0 hold the same data under earlier file names: ids_* and duf_*):

    <city>.zip      maps, vectors, checked sample labels and processed imagery
    tables.zip      accuracy, area and change tables
    README.md       data dictionary

Usage:
    python3 release/make_github_release_assets.py --data PATH/informal_settlements_data --out PATH/release_assets

Author: Alvin Kofi Adu-Asare
"""
import argparse
import os
import shutil
import zipfile


# Zip one city folder; paths inside the zip start with the city name.
def zip_folder(src, dst):
    base = os.path.dirname(src)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for root, dirs, files in os.walk(src):
            dirs[:] = sorted(d for d in dirs if d != "analyst_only")  # never pack analyst_only folders (validation keys)
            for f in sorted(files):
                if f.startswith("."):  # skip hidden files such as .DS_Store
                    continue
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, base))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder of the data release")
    ap.add_argument("--out", required=True, help="folder to write the release files to")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # one zip per sub-folder of the release (cities and tables)
    for name in sorted(os.listdir(a.data)):
        src = os.path.join(a.data, name)
        if not os.path.isdir(src) or name.startswith("."):
            continue
        dst = os.path.join(a.out, f"{name}.zip")
        print(f"packing {name} ...", flush=True)
        zip_folder(src, dst)
        print(f"  {dst}  {os.path.getsize(dst) / 1e6:.0f} MB")
    # the data dictionary is attached unzipped
    shutil.copy(os.path.join(a.data, "README.md"), os.path.join(a.out, "README.md"))
    print("done. Attach every file in", a.out, "to a GitHub release tagged data-v3.0.")


if __name__ == "__main__":
    main()
