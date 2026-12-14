#!/bin/bash
# Double-click to start the Informal Settlements Atlas (macOS). Author: Alvin Kofi Adu-Asare
cd "$(dirname "$0")"  # run from the webmap folder
( sleep 2; open "http://localhost:8080" ) &  # open the browser once the server is up
python3 serve.py --port 8080
