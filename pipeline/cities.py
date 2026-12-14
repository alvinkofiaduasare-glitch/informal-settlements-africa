# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Study-area definitions for the multi-city transfer test. Windows are 100 m-snapped squares on EPSG:6933
centred on the city centre; size chosen to cover the built-up area and its peri-urban fringe."""

CITIES = {
    # name: (centre lon, centre lat, half-width km, ISO3 for Open Buildings temporal lists)
    "kumasi": (-1.6244, 6.6930, 22, "GHA"),
    "tamale": (-0.8393, 9.4034, 15, "GHA"),
    "lagos": (3.3792, 6.5244, 25, "NGA"),
    "kano": (8.5167, 12.0000, 20, "NGA"),
    "nairobi": (36.8219, -1.2864, 25, "KEN"),
    "dar": (39.2803, -6.8160, 25, "TZA"),
    "capetown": (18.4241, -33.9249, 25, "ZAF"),
    "monrovia": (-10.7969, 6.3008, 18, "LBR"),
    "juba": (31.5825, 4.8594, 15, "SSD"),
}
