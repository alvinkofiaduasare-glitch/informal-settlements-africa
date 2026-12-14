#!/usr/bin/env bash
# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
# Run the zero-shot transfer chain for every test city, retrying a failed city up to three times.
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# the nine test cities, in the order they were run
for c in kumasi lagos nairobi dar kano capetown tamale monrovia juba; do
  # on failure wait a minute and try again (download errors are usually temporary)
  bash "$REPO/scripts/run_city.sh" "$c" || for i in 1 2 3; do sleep 60; bash "$REPO/scripts/run_city.sh" "$c" && break; done
done
