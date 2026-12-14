#!/usr/bin/env bash
# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
#
# Zero-shot transfer chain for one city: download, features, predictions, interpreter pack.
#   usage: scripts/run_city.sh <city>        (city ids are listed in pipeline/cities.py)
# Needs the trained Accra models (OUT_DIR/models) and the GPU U-Net fold weights (UNET_DIR).
set -euo pipefail  # stop at the first error or unset variable
C=$1  # city id, e.g. kumasi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
P="$REPO/pipeline"
# Folders come from the same ISA_* environment variables as pipeline/config.py.
DATA="${ISA_DATA:-$REPO/data}"; WORK="${ISA_WORK:-$REPO/work}"; OUT="${ISA_OUT:-$REPO/outputs}"
MULTI="${ISA_MULTI:-$OUT/multicity}"; UNET_DIR="${UNET_DIR:-$OUT/unet_gpu/out}"
export CITY=$C
W="$WORK/$C"; mkdir -p "$W"
# A finished city is skipped, so the script can be re-run safely after a failure.
[ -f "$W/CITY_DONE" ] && { echo "already done: $C"; exit 0; }

# 1) Downloads: Sentinel-2 and Sentinel-1 run in parallel; Open Buildings temporal only if not there yet.
python "$P/get_s2.py" > "$W/get_s2.log" 2>&1 &
python "$P/get_s1.py" > "$W/get_s1.log" 2>&1 &
if [ ! -f "$DATA/$C/obt/obt100_2023.tif" ]; then
  python "$P/get_obt_city.py" 2017 2023 > "$W/obt.log" 2>&1
  python "$P/agg_obt.py" >> "$W/obt.log" 2>&1
fi
wait
# Check that all imagery arrived: at least 12 Sentinel-2 and 4 Sentinel-1 files.
n2=$(ls "$DATA/$C"/s2/*.tif 2>/dev/null | wc -l); n1=$(ls "$DATA/$C"/s1/*.tif 2>/dev/null | wc -l)
if [ "$n2" -lt 12 ] || [ "$n1" -lt 4 ]; then echo "download incomplete for $C (s2=$n2, s1=$n1)"; exit 1; fi

# 2) 100 m features per epoch, 2026 harmonisation, 10 m stacks for the U-Net and their harmonisation.
for t in 2023 2017 2020 2025 2025q 2026q; do python "$P/features_s2.py" $t; done > "$W/feat.log" 2>&1
python "$P/harmonise_2026.py" >> "$W/feat.log" 2>&1
for t in 2023 2017 2020 2025 2025q 2026q; do python "$P/stack10.py" $t; done >> "$W/feat.log" 2>&1
python "$P/harmonise_10m.py" >> "$W/feat.log" 2>&1

# 3) Zero-shot predictions with the Accra models: U-Net, XGBoost/ensemble DUF, core informal; then the interpreter pack.
python "$P/predict_unetgpu.py" "$UNET_DIR" "$W" "$W" 2017 2020 2023 2026h > "$W/unet.log" 2>&1
python "$P/predict_transfer.py" > "$W/pred.log" 2>&1
python "$P/predict_core_transfer.py" >> "$W/pred.log" 2>&1
python "$P/make_city_pack.py" > "$W/pack.log" 2>&1

# 4) Copy the maps to the shared output folder and mark the city as done.
mkdir -p "$MULTI/$C/maps"
cp "$W"/core_informal_20*.tif "$W"/deprived_fabric_20*.tif "$W"/pred_xgb_20*.tif "$MULTI/$C/maps/"
n=$(ls "$W"/core_informal_20*.tif | wc -l); [ "$n" -eq 4 ] || { echo "maps missing for $C"; exit 3; }
touch "$W/CITY_DONE"; echo "done: $C"
