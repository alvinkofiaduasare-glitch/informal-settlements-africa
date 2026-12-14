#!/bin/bash
# Double-click to start the Informal Settlements Atlas (macOS). Author: Alvin Kofi Adu-Asare
cd "$(dirname "$0")"
( sleep 2; open "http://localhost:8080" ) &
python3 serve.py --port 8080
