# Informal Settlements Atlas

An interactive map of informal settlements in ten African cities for 2017, 2020, 2023 and 2026.

Author: Alvin Kofi Adu-Asare

## Start it

You need Python 3 and nothing else.

```bash
python3 serve.py
```

On a Mac you can double-click `start_atlas.command` instead. The first time, macOS may ask you to confirm that you want to open it (right-click, then Open).

The server prints two addresses:

- `http://localhost:8080` works on this computer.
- `http://<your-ip>:8080` works for anyone on the same Wi-Fi or office network.

If others cannot connect, allow incoming connections for Python in System Settings > Network > Firewall. Keep the laptop awake while people use the site.

Options:

| Option | Meaning |
|---|---|
| `--port 8090` | use another port |
| `--data PATH` | folder of the data release, served under `/download/`. Without it the server looks for an `informal_settlements_data` folder next to the web map or next to the repository |
| `--local-only` | do not accept connections from the network |

## What it does

- A home page lists the ten cities with the share of built-up land in informal settlements in 2026. Click a city on the list or the map.
- Each city opens as a district map: district assemblies (Ghana), local government areas (Nigeria), sub-counties (Nairobi), municipal councils (Dar es Salaam), wards (Cape Town), districts (Monrovia) and neighbourhoods (Juba).
- Colour the districts by the informal settlement share, informal settlement area, change since 2017 or built-up area. Pick the year at the top or press Play.
- Point at a district for its value; click it for a profile with its trend, rank and comparison with the city.
- A ranked, searchable list of districts sits in the side panel, together with city totals, the sample estimates with confidence intervals and a plain-language reliability rating.
- A "100 m raster" view shows the map cells themselves (built-up and informal settlements, and the probability of informal settlements) with an opacity slider. Click any cell to see its class in every year.
- The checked sample cells can be shown on either view.
- Downloads of every file, plus a district table as CSV.
- Background maps are Esri World Imagery and OpenStreetMap, which need no API key. "None" shows a plain country outline and works offline.
- The address bar keeps the city, year, measure and district, so a link reopens the same view.

## Files

```
serve.py              local and network server (standard library only)
start_atlas.command   double-click launcher for macOS
site/index.html       page
site/js/app.js        map logic
site/css/app.css      styles
site/data/            overlays (PNG in Web Mercator), query grids, validation cells, statistics
site/vendor/          Leaflet 1.9.4 and Chart.js 4 with their licences
```

`site/data/` is produced by `release/prepare_webmap_data.py`.

## Hosting online (GitHub Pages)

The site is static, so GitHub can host it for free. The workflow in `.github/workflows/pages.yml` publishes `webmap/site/` every time `main` is pushed.

1. Push the repository to GitHub. On a free account, GitHub Pages needs a public repository.
2. On GitHub, open Settings > Pages and set Source to "GitHub Actions". The next push (or Actions > "Deploy atlas to GitHub Pages" > Run workflow) publishes the atlas at `https://<user>.github.io/informal-settlements-africa/`.
3. For downloads, pack the data release and attach it to a GitHub release:

   ```bash
   python3 release/make_github_release_assets.py --data ../informal_settlements_data --out ../release_assets
   ```

   Then list the files for the Download dialog:

   ```bash
   python3 release/make_downloads_index.py --data ../informal_settlements_data --assets ../release_assets --out webmap/site/data/downloads.json
   ```

   On GitHub, open Releases > "Draft a new release", type the tag `data-v3.0`, drag in every file from `release_assets/` and publish. (`data-v2.0` and `data-v1.0` hold the same data under earlier file names, `ids_*` and `duf_*`; leave them in place so old links keep working.)

Online, the Download dialog links to these zips (one per city, plus `tables.zip` and the data dictionary). Run locally with `serve.py`, it lists every file one by one as before. To host the zips somewhere else (for example Zenodo), set `release.base` in `site/data/downloads.json` to that address.
