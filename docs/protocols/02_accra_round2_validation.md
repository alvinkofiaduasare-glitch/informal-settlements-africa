# Accra informal settlement maps: visual validation protocol, round 2

**Purpose.** This pack gives the independent reference labels needed to report gold-standard accuracy and bias-adjusted (Olofsson) area estimates for the Accra maps for 2017, 2020, 2023 and 2026. The current accuracies are measured against a model-derived "silver" reference. Your labels replace that reference.

**What is new in round 2.** There are 730 new cells (IDs W0001–W0730), none of them from round 1. They are sampled to test the informal class mapped after round 1 and, above all, **change between 2017 and 2026**, so more cells sit where the maps show informal areas appearing or disappearing. The classes and rules are the same as round 1, with one clarification taken from how you both labelled round 1 (see Code 2). As in round 1, it is best if **both interpreters label every cell**.

**What you label.** There are 730 square cells, each 100 m × 100 m, drawn from Greater Accra by stratified random sampling. For each cell, assign one class for each of the four years.

---

## 1. Files

| File | What it is | Who uses it |
|---|---|---|
| `validation_cells.kml` | The 730 cell outlines for Google Earth Pro, in folders B01–B08 of about 100 cells each. Yellow is a normal cell. Magenta is a double-check cell (see section 6). | Interpreters |
| `validation_examples.kml` | Outlines of 37 known neighbourhoods. Red is informal examples (for instance Old Fadama, shown as "New Fadama", Sabon Zongo, Chorkor, Nima). Blue is planned or formal examples (for instance East Legon, Airport Residential, Dzorwulu). | Interpreters, for calibration |
| `validation_cells.gpkg` | The same cells for QGIS or ArcGIS. It has three layers: `cells` (polygons with the empty label fields), `centres` (points) and `examples`. | Interpreters using GIS |
| `validation_labels.csv` | **The form you fill in.** It has one row per cell. | Interpreters |
| `analyst_only/validation_key.csv` | The model's map classes and sampling weights. | **Do not open and do not give it to interpreters.** Seeing the map's answer biases the labels. |

Cell IDs (W0001–W0730) are in random order, and the map class is hidden on purpose.

---

## 2. Classes and codes

Write the **code** (1, 2, 3 or 9) in `label_YYYY`.

Judge the **whole 100 m square**, not just its centre. "Building" means a **roofed structure**. Shells without roofs, foundations, walls and fences are not buildings.

### Code 1: Non-built

The cell has **fewer than 3 roofed buildings**, or the buildings cover only a tiny fraction of it (roughly under 2%, for example 1–2 small isolated houses in a large empty plot).

This includes:
- bush, farmland, grass, wetland, lagoon, sea and beach
- bare or cleared ground, quarries, sand winning
- roads or interchanges only
- sports fields and cemeteries
- plots with foundations or walls but no roofs

### Code 2: Formal / other built

The cell has 3 or more roofed buildings, and **most of the roof area** belongs to planned or non-slum fabric:
- a regular plot layout, with buildings set back from plot edges and with visible space between buildings
- most buildings reached by roads that a car could drive on
- consistent orientation along streets

This includes:
- planned residential estates, gated communities and government estates
- gridded middle-income neighbourhoods
- apartment blocks and high-rises
- commercial centres, offices, malls, warehouses and factories
- port and airport facilities
- schools, hospitals, barracks and churches with grounds
- **dense compound houses laid out along a regular street grid with roads that cars can use.** These fail criteria 3 and 4 below, so they are code 2 even when the roofs are packed together. This matches how you both labelled round 1.
- **low-density unplanned self-built houses on the urban fringe**. These are detached houses on their own plots with yards and vehicle tracks, even when the layout is irregular. Give these code 2 and add flag `U` (section 4).

### Code 3: Informal (slum / deprived morphology)

The cell has 3 or more roofed buildings, and **more than half of the roof area** belongs to fabric that meets **at least 3 of these 5 criteria**:

1. **Small structures.** Most individual roofs are under about 60 m² (about 8 × 8 m), or roofs join into continuous blocks that you cannot separate into houses.
2. **Very high density.** Roofs touch or have gaps of less than about 2 m, and there is little open ground.
3. **Irregular layout.** There is no consistent plot grid, and orientation is mixed or organic.
4. **Footpath access.** Most structures are reached only by narrow alleys or footpaths (under about 3 m, impassable to cars), not by roads.
5. **Makeshift materials.** Rusted or patchy corrugated sheets, timber, kiosks, shipping containers or tarpaulins.

This includes:
- Old Fadama type settlements
- dense, older, contiguous **compound-house** neighbourhoods with alley access, such as James Town, Ussher Town, Nima, Maamobi and Chorkor. These are **code 3**, even though they are long-established. This matches how the reference and the maps define the class.
- shoreline and lagoon-edge shack clusters
- dense kiosk or scrap-yard clusters. Label these by their morphology, and add flag `K` if they are mainly non-residential (market, scrap or workshops).

### Code 9: Cannot interpret

Use code 9 when:
- no image is available within the date window (section 3), or
- cloud, haze, shadow or blur prevents a decision.

---

## 3. Imagery and dates

1. **Main tool:** Google Earth Pro (desktop, free).
   - Open `validation_cells.kml` and `validation_examples.kml` with File > Open.
   - Turn on **Historical Imagery** (the clock icon on the toolbar).
2. **Pick an image for each year.** For each epoch, use the image closest to **1 July** of that year, within **±12 months**.
   - Record its date as YYYY-MM-DD in `image_date_YYYY`.
   - For **2026**, use the most recent image dated 2026. Wayback now has some 2026 images, so check it before falling back to Google Earth. If none exists, use the latest 2025 image, record its date, and add flag `D`.
3. **Backup imagery:** Esri World Imagery Wayback (livingatlas.arcgis.com/wayback), or the current Bing or Esri basemap in QGIS. Note "wayback" in `notes` if you used it.
4. **Order of work.** Label **2023 first**, then 2020, 2017 and 2026.
   - Change a later or earlier year's label only when you can **see** a change in the image, for example new roofs, demolition or redevelopment.
   - Do not change a label just because one image is sharper than another.

---

## 4. Confidence and flags

**`confidence_YYYY`:**
- 3 means clear-cut.
- 2 means probable.
- 1 means a borderline or difficult call.

**`flag`:** use one or more letters, separated by `;`:

| Flag | Meaning |
|---|---|
| `M` | Mixed cell. Informal and formal fabric each cover roughly 40–60% of the roof area. Label the majority anyway. |
| `U` | Low-density unplanned fringe housing (labelled code 2). |
| `K` | Mainly non-residential kiosks, market, scrap or workshops. |
| `C` | Active construction, with many roofless shells. |
| `X` | Demolition or eviction seen between epochs. Say which years in `notes`. |
| `D` | The image date is outside the ±12-month window. |

Put any comments in **`notes`**. In **`interpreter`**, write your initials.

---

## 5. Decision rules for common doubts

- **Mixed cell:** label whichever class covers the most roof area.
- **Exactly 3 small huts in farmland:** code 3 only if they meet the 3-of-5 criteria. Otherwise it is code 2, or code 1 if they cover under about 2% of the cell.
- **Roofs hidden by trees:** label from what is visible, and set confidence 1.
- **A cell split by a major road:** judge the built part on both sides together.
- **Shells without roofs:** they do not count as buildings.
- **Do not use local knowledge of land tenure, legality or income.** Label only from what the image shows, using the rules above.

---

## 6. Quality control

1. **Calibration.** Before starting:
   - All interpreters look at `validation_examples.kml` together.
   - All interpreters label the first 30 cells of B01 independently.
   - Compare the results and discuss every disagreement before going on. Keep the agreed labels.
2. **Double-check cells.** There are 73 magenta cells, with `double_check = yes`. A **second interpreter labels these independently**, in their own copy of the CSV, without seeing the first person's labels. I use them to compute inter-rater agreement if only one person labels the rest (kappa).
3. **Do not open** `analyst_only/` or any model map until all labelling is finished.

---

## 7. Effort and priorities

Allow about 2–3 minutes per cell for all four years, which is roughly 25–35 hours in total. If time is limited:

1. Label **2017 and 2026 for all cells first.** Those two years are what this round is mainly for, since they measure change.
2. Then label 2023, then 2020.

---

## 8. What to send back

Send `validation_labels.csv`, filled in, with `cell_id` unchanged. Send one file per interpreter, named `validation_labels_<initials>.csv`.

With the returned labels I will compute:
- confusion matrices
- user's, producer's and overall accuracy, kappa and F1 for each epoch
- Olofsson / Stehman stratified area estimates with 95% confidence intervals for each epoch
- inter-rater agreement
- a comparison of the silver reference against your labels
