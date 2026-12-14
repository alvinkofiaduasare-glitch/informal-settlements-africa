#!/usr/bin/env bash
# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
# Run the zero-shot transfer chain for every test city, retrying a failed city up to three times.
REPO="$(cd "$(dirname "$0")/.." && pwd)"
for c in kumasi lagos nairobi dar kano capetown tamale monrovia juba; do
  bash "$REPO/scripts/run_city.sh" "$c" || for i in 1 2 3; do sleep 60; bash "$REPO/scripts/run_city.sh" "$c" && break; done
done
