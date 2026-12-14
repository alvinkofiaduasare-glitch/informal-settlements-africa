# Code guide

This guide lists every script in the repository, what it is for, and where it sits in the workflow.
The exact commands, in order, are in the **Run order** section of the main [README](../README.md).

## How to read the code

Every script starts with a header that says:

- **Stage**: where the script sits in the workflow (the numbers below).
- **Inputs** and **Outputs**: which files it reads and writes. Folder names in braces, such as
  `{WORK_ROOT}` or `{OUT_DIR}`, are set in `pipeline/config.py` and can be changed with the
  `ISA_*` environment variables (see the README).
- **Next / Used by**: which script comes after it, or which scripts import it.
- **Run**: the command line.

Inside the scripts, comments explain each step: what a block does, why a value was chosen, and what
the columns or bands of a file mean. Codes used everywhere:

| Code | Meaning |
|---|---|
| class 0 / 1 / 2 | non-built / formal or other built-up / informal (core or DUF, depending on the layer) |
| 255 | no data (sea, outside the window, no image) |
| interpreter codes 1 / 2 / 3 / 9 | non-built / formal-other built / informal / no clear image |
| DUF | high-density deprived/unplanned fabric (the broad layer) |
| core informal | the strict layer, informal settlement as defined for visual interpretation |
| KO, YB | the two interpreters |
| ZS, LOCO, LOCAL, LOCO+LOC | zero-shot, leave-one-city-out, local labels only, both combined |
| epochs | 2017, 2020, 2023, 2026 (2026 = quarterly composites harmonised to annual) |

All maps use a 100 m grid in the equal-area projection EPSG:6933, so one cell is 1 ha and 100 cells are 1 km².

## Stage 0. Setup

| Script | What it does |
|---|---|
| `pipeline/config.py` | Folder settings for the whole project (reads the `ISA_*` environment variables). |
| `pipeline/common.py` | Study area, grid and epochs; chooses the city from the `CITY` environment variable. |
| `pipeline/cities.py` | Map windows of the transfer cities. Add one line here to add a city. |
| `pipeline/lit_code.py` | Literature review support: counts sensors, methods and accuracy measures mentioned in each paper. |

## Stage 1. Satellite data

| Script | What it does |
|---|---|
| `pipeline/get_s2.py` | Downloads Digital Earth Africa Sentinel-2 annual and quarterly GeoMAD composites. |
| `pipeline/get_s2_2025on.py` | Same, only the 2025 and later composites (update run). |
| `pipeline/get_s1.py` | Sentinel-1 radar (RTC, 20 m) annual statistics. |

## Stage 2. Ancillary data

| Script | What it does |
|---|---|
| `pipeline/get_ob_v3.py` | Google Open Buildings v3 footprints for the study area. |
| `pipeline/get_obt.py`, `get_obt_city.py`, `get_obt_fn.py` | Google Open Buildings 2.5D Temporal (building presence and height through time); Accra version, any-city version and shared tile reader. |
| `pipeline/agg_obt.py` | Aggregates the temporal building layers to 100 m cells. |
| `pipeline/get_overture.py` | Overture Maps roads and places. |

## Stage 3. Features

| Script | What it does |
|---|---|
| `pipeline/features_s2.py` | 100 m Sentinel-2 features (band means, textures, indices) with radiometric normalisation to 2023. |
| `pipeline/harmonise_2026.py` | Makes the 2026 quarterly composite comparable with the annual ones (100 m features). |
| `pipeline/stack10.py` | 10 m image stacks for the U-Net. |
| `pipeline/harmonise_10m.py` | 2026 harmonisation for the 10 m stacks. |
| `pipeline/context.py` | Elevation, slope, distance to the centre and to the coast. |

## Stage 4. Morphological (silver) reference, Accra

| Script | What it does |
|---|---|
| `pipeline/morphology.py` | Building and road-access indicators per 100 m cell. |
| `pipeline/anchors.py` | Known informal and planned neighbourhoods used as training anchors. |
| `pipeline/reference.py` | The 2023 silver-standard reference from those indicators. |
| `pipeline/ref_full.py` | Variant of the reference without an ambiguous class. |
| `pipeline/migrate_labels.py` | Carries 2023 labels back to 2017 and 2020 on cells that did not change. |

## Stage 6. Model comparison and training, Accra

(The feature table, sometimes called stage 5, is built inside `dataset.py`.)

| Script | What it does |
|---|---|
| `pipeline/dataset.py` | Builds the per-cell feature table for an epoch. |
| `pipeline/metrics.py` | Accuracy measures (F1, kappa and others) shared by the model scripts. |
| `pipeline/ml_cv.py` | Random forest, XGBoost, SVM and logistic regression with spatial-block cross-validation. |
| `pipeline/ml_pooled.py` | The chosen tabular model: XGBoost trained on 2017, 2020 and 2023 together. |
| `pipeline/accra_priors.py` | Saves the prior-shift correction used when the model is applied elsewhere. |
| `pipeline/eval_oof.py` | Model comparison table from out-of-fold predictions. |
| `pipeline/unet_model.py`, `unet_cv.py` | Small CPU U-Net and its cross-validation. |
| `pipeline/mac_unet.py` | Full GPU U-Net used in the final ensemble (trained on a Mac with Apple MPS). |

## Stage 7. Mapping, Accra

| Script | What it does |
|---|---|
| `pipeline/predict_ml.py` | Applies the XGBoost fold models to every epoch. |
| `pipeline/unet_predict.py` | Applies the CPU U-Net. |
| `pipeline/predict_unetgpu.py` | Applies the GPU U-Net to any city's 10 m stacks. |

## Stages 8 and 9. Accuracy through time, area and change

| Script | What it does |
|---|---|
| `pipeline/temporal_eval.py` | Scores the 2017 and 2020 maps against the carried-back labels. |
| `pipeline/change_area.py` | Map areas, transitions and district statistics; also draws the round-1 validation sample. |
| `pipeline/scale_sensitivity.py` | How much of each layer survives if the 100 m cells are aggregated. |

## Stages 10 and 11. Visual validation (rounds 1 and 2), Accra

| Script | What it does |
|---|---|
| `pipeline/make_validation_pack.py` | Blind interpreter pack for round 1 (1,100 cells). |
| `pipeline/make_validation_round2.py` | Round 2 pack (730 cells), stratified by the core map and by change. |
| `pipeline/validate_visual.py` | Accuracy and area against the round-1 labels. |
| `pipeline/validate_round2.py` | Independent accuracy, area and change from round 2. |

## Stage 12. Core informal layer, Accra

| Script | What it does |
|---|---|
| `pipeline/strict_model.py` | Second-stage model trained on the visual labels (model selection). |
| `pipeline/strict_maps.py` | First core maps (superseded by `strict_pooled.py`). |
| `pipeline/strict_pooled.py` | Final core model and maps, using both rounds of labels. |
| `pipeline/strict_pooled_noctx.py` | Same without context features, for use in other cities. |
| `pipeline/save_core_model.py` | Saves the final core model. |

## Stages 13 and 14. Growth rings and the DUF layer, Accra

| Script | What it does |
|---|---|
| `pipeline/ring_growth.py` | Built-up and core area growth by distance from the centre. |
| `pipeline/make_broad_pack.py` | Round 3 pack: a yes/no DUF question on the cells already labelled. |
| `pipeline/validate_broad.py` | Accuracy, area and change of the DUF layer. |
| `pipeline/broad_threshold.py` | Checks whether a different probability cut improves the DUF map. |

## Stages 15 and 16. Transfer to other cities

| Script | What it does |
|---|---|
| `scripts/run_city.sh` | Runs stages 1 to 3, the zero-shot maps and the interpreter pack for one city. |
| `scripts/run_all_cities.sh` | Runs `run_city.sh` for the nine test cities. |
| `pipeline/predict_transfer.py` | Zero-shot XGBoost maps of another city. |
| `pipeline/predict_core_transfer.py` | Zero-shot two-layer maps of another city: DUF (XGBoost + U-Net ensemble) and core informal. |
| `pipeline/make_city_pack.py` | Blind 500-cell interpreter pack per city. |
| `pipeline/extract_labelled.py` | Feature rows at the labelled cells of one city. |
| `pipeline/score_transfer.py` | Accuracy of the zero-shot maps against the local labels. |
| `pipeline/transfer_adapt_lib.py`, `transfer_adapt.py` | Leave-one-city-out, local and combined models, and the learning curve. |

## Stage 17. Pooled model, figures and Accra deliverables

| Script | What it does |
|---|---|
| `pipeline/pooled_duf.py` | Pooled six-city DUF model (the recommended model) and its maps for every city. |
| `pipeline/figures.py` | Report figures. |
| `pipeline/make_deliverables.py` | The Accra data package (rasters, vectors, validation, tables, protocols, code). |

## Stage 18. Data release and web map

| Script | What it does |
|---|---|
| `release/build_release.py` | Public data release per city: imagery features, maps, vectors, validation labels. |
| `release/add_ancillary.py` | Adds Accra building, terrain, anchor, road and district layers. |
| `release/prepare_webmap_data.py` | Web map overlays, click-query images, sample cells and statistics. |
| `release/get_districts.py` | Downloads district boundaries (Overture Maps divisions). |
| `release/prepare_districts.py` | Built-up, DUF and core area per district and year. |
| `release/make_github_release_assets.py` | Zips each city for the GitHub release `data-v1.0`. |
| `webmap/serve.py`, `webmap/start_atlas.command` | Runs the atlas on your own computer and local network. |
| `webmap/site/js/app.js` | The atlas itself (map, districts, side panel, downloads). |
| `.github/workflows/pages.yml` | Publishes the atlas to GitHub Pages on every push. |

## Stage 19. Seminar slides

| Script | What it does |
|---|---|
| `presentation/chips.py` | Example image and building footprint chips for each class. |
| `presentation/maps.py` | Map images and the Africa locator map. |
| `presentation/build.js` | Builds the slide deck (`seminar.pptx`). |
| `presentation/animate.py` | Adds slide transitions and click-by-click builds. |
