# Mapping informal settlements across African cities with open data

Interactive atlas: https://alvinkofiaduasare-glitch.github.io/informal-settlements-africa/


**Author:** Alvin Kofi Adu-Asare

This repository holds the code for a methods study. The study asks one question: which open-data method can estimate the extent of informal settlements in African cities, and how they change, from the start of the Sentinel era (2017) to 2026?

Accra is the development site. The methods were then tested in six cities with blind interpreter labels (Kumasi, Lagos, Nairobi, Dar es Salaam, Cape Town and Juba). Kano, Tamale and Monrovia were mapped without labels.

The repository covers the whole chain: data download, feature building, a silver reference from building morphology, machine-learning and deep-learning models, design-based accuracy assessment, transfer to new cities, the public data release, an interactive web map and the figures for the seminar deck.

## Main findings

- **Two layers, not one.** The study separates *high-density deprived/unplanned fabric* (DUF), which is built-up land with the morphology of unplanned and deprived neighbourhoods, from *core informal settlement*, which is what interpreters call an informal settlement on very high resolution imagery. DUF can be mapped. Core informal settlement can only be estimated from a labelled sample.
- **Pattern travels, spectra stay home.** A ResNet-34 U-Net, which learns spatial pattern from 10 m imagery, transferred from Accra to other regions. An XGBoost model on spectral features did well in West Africa but failed in East and Southern Africa.
- **A few hundred local labels are enough to adapt.** Stacking the Accra models with local labels from about 500 cells lifted DUF F1 to 0.54 to 0.78 in the six test cities.
- **Change comes from the sample, not the map.** Differencing maps from separate epochs overstates change. Area and change are reported from paired sample labels with confidence intervals.

## Repository layout

```
pipeline/       every analysis step as a script (see run order below)
  config.py     folder settings, overridable with environment variables
  common.py     study area, 100 m grid, epochs; city chosen with the CITY variable
  cities.py     study windows for the transfer cities
scripts/        shell drivers for the transfer cities
release/        builds the public data release and the web map data
webmap/         Informal Settlements Atlas: static site plus a small local server
presentation/   figure and deck scripts for the seminar slides
docs/protocols/ interpreter protocols for each labelling round
docs/CODE_GUIDE.md  what every script does, its stage, inputs and outputs
```

Every script begins with a header (stage, inputs, outputs, how to run it) and has comments on each step.
See [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md) for the full list and the codes used in the files.

## Installation

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or with conda: `conda env create -f environment.yml`.

The U-Net was trained on an Apple M2 Pro laptop (PyTorch with the MPS backend, about 4 hours). Any CUDA GPU works too. All other steps run on a CPU with 16 GB of memory.

## Folders and settings

All paths come from `pipeline/config.py`. By default they sit inside the repository and are ignored by git. Point them elsewhere with environment variables:

| Variable | Default | Holds |
|---|---|---|
| `ISA_DATA` | `data/` | raw downloads (Sentinel-2, Sentinel-1, buildings, roads, DEM) |
| `ISA_WORK` | `work/` | intermediate rasters, feature stacks, fold models; one sub-folder per transfer city |
| `ISA_OUT` | `outputs/` | Accra tables, maps, validation packs and saved models |
| `ISA_MULTI` | `outputs/multicity/` | transfer-city maps, packs and scores |
| `ISA_LABELS` | same as `ISA_OUT` | where the interpreters' returned label files are kept |
| `ISA_EXT` | `data/external/` | third-party downloads (Open Buildings URL lists, IDEAMAPS clone) |
| `CITY` | `accra` | city to process (`kumasi`, `lagos`, `nairobi`, `dar`, `capetown`, `juba`, `kano`, `tamale`, `monrovia`) |

Run scripts from inside `pipeline/`, for example `cd pipeline && python features_s2.py 2023`.

## Data sources

All inputs are free and open. Nothing needs an account.

| Data | Source |
|---|---|
| Sentinel-2 annual and quarterly GeoMAD | Digital Earth Africa, public S3 bucket `deafrica-services` |
| Sentinel-1 RTC backscatter | Digital Earth Africa, public S3 bucket `deafrica-sentinel-1` |
| Building footprints | Google Open Buildings v3 and 2.5D Temporal Buildings v1 |
| Roads and places | Overture Maps (S3 `overturemaps-us-west-2`) |
| Road-access deprivation and Accra grid | IDEAMAPS models (github.com/urbanbigdatacentre/ideamaps-models) |
| Elevation | Copernicus DEM GLO-30 (S3 `copernicus-dem-30m`) |

The per-country URL lists for the temporal building layer come from github.com/saiga143/google-2.5d-bulk-download. Put them in `$ISA_EXT/obt/`.

## Run order

### 1. Accra: data

```bash
python get_s2.py                               # Sentinel-2 GeoMAD: annual 2017, 2020, 2023, 2025 and quarterly to 2026
python get_s1.py                               # Sentinel-1 annual statistics
python get_obt.py && python agg_obt.py         # temporal buildings, aggregated to 100 m
python get_ob_v3.py && python get_overture.py  # footprints, roads, places
python context.py                              # elevation, slope, distance to centre and coast
```

### 2. Accra: features

```bash
for t in 2023 2017 2020 2025 2025q 2026q; do python features_s2.py $t; done   # 2023 first: it is the radiometric reference
python harmonise_2026.py                       # quarterly-to-annual quantile matching, land only
for t in 2023 2017 2020 2025 2025q 2026q; do python stack10.py $t; done      # 10 m stacks for the U-Net
python harmonise_10m.py
```

### 3. Accra: silver reference

```bash
python morphology.py      # building and road-access indicators per 100 m cell
python anchors.py         # documented informal and planned neighbourhoods
python reference.py       # logistic model on the anchors -> 2023 silver reference
python migrate_labels.py  # carry labels to 2017 and 2020 on stable cells
python ref_full.py
```

### 4. Accra: model comparison

```bash
python ml_cv.py s2 ; python ml_cv.py s2,s1 ; python ml_cv.py s2,s1,ctx   # RF, XGBoost, SVM, logistic; spatial-block CV
python ml_pooled.py s2,s1 XGB                  # training pooled over 2017, 2020, 2023
python unet_cv.py 2023                         # CPU U-Net baseline
python mac_unet.py --data ... --ref ... --out ...   # ResNet-34 U-Net on a GPU (see the script header)
python eval_oof.py && python temporal_eval.py pred_s2-s1_pooled_XGB
python predict_ml.py s2,s1 XGB pooled && python predict_unetgpu.py MODEL_DIR STACK_DIR OUT_DIR 2017 2020 2023 2026h
python change_area.py pred_s2-s1_pooled_XGB oofall_s2-s1_pooled_XGB.npy
```

### 5. Accra: visual validation and the two layers

```bash
python make_validation_pack.py   # round 1: 1,100 blind stratified cells
python validate_visual.py        # accuracy and area against both interpreters
python strict_model.py && python strict_maps.py          # core informal layer
python make_validation_round2.py && python validate_round2.py
python strict_pooled.py && python save_core_model.py     # final core model
python make_broad_pack.py && python validate_broad.py    # DUF yes/no labels
python ring_growth.py && python scale_sensitivity.py
python make_deliverables.py
```

The interpreters follow the protocols in `docs/protocols/`. They never see the files under `analyst_only/`.

### 6. Transfer to other cities

```bash
python accra_priors.py
bash ../scripts/run_all_cities.sh        # zero-shot maps and a 500-cell blind pack per city
# ...interpreters label the packs...
CITY=kumasi python extract_labelled.py   # repeat for each labelled city
python score_transfer.py                 # zero-shot accuracy (Stehman estimator)
python transfer_adapt.py                 # leave-one-city-out, local-only, combined, learning curve
python pooled_duf.py train && python pooled_duf.py map
```

### 7. Release and web map

```bash
python ../release/build_release.py          # GeoTIFFs, GeoPackages, shapefiles and labels per city
python ../release/add_ancillary.py          # Accra building morphology, terrain, anchors, roads
python ../release/prepare_webmap_data.py    # Web Mercator overlays, query grids and statistics
python ../release/get_districts.py          # administrative units from Overture Maps
python ../release/prepare_districts.py      # district statistics for the web map
python ../webmap/serve.py --data "$ISA_OUT/informal_settlements_data"
```

## Web map

`webmap/` is a static site (Leaflet and Chart.js, both bundled, so it works without a CDN). Start it with:

```bash
python3 webmap/serve.py --data /path/to/informal_settlements_data
```

It prints a local address and a network address. Anyone on the same network can open the network address. On a Mac you can also double-click `webmap/start_atlas.command`. See `webmap/README.md`.

The same site can be published online with GitHub Pages: the workflow in `.github/workflows/pages.yml` deploys `webmap/site/` on every push to `main` once Settings > Pages > Source is set to "GitHub Actions". Downloads then link to the zips of a GitHub release tagged `data-v1.0`, built with `release/make_github_release_assets.py`. Step-by-step instructions are in `webmap/README.md`.

## Citation

If you use this code, please cite it as described in `CITATION.cff`.

## Licence

Code: MIT (see `LICENSE`). The bundled Leaflet and Chart.js keep their own licences (BSD-2-Clause and MIT), which are included in `webmap/site/vendor/`.
