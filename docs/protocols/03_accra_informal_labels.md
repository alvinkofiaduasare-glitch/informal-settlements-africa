# Accra validation, round 3: informal settlements

## 1. What you are asked

You have already labelled 1,830 cells (V0001–V1100 and W0001–W0730) for 2017, 2020, 2023 and 2026. For every cell-year you coded **2 (formal/other)**, answer one question:

> **Is this cell part of informal settlements? Y or N.**

Informal settlements is a **wider** category than the narrow informal class (code 3). It includes every informal settlement. It also includes dense, crowded, hard-to-reach neighbourhoods that have some formal features, for example a street grid or legal plots, and that you therefore did not call informal.

Do **not** change your earlier codes (the `your_code_` columns). If you now think an earlier code was wrong, write that in `notes`.

## 2. What is prefilled

| Your earlier code | `informal_` column | Action |
|---|---|---|
| 1 non-built | `N` | none |
| 3 informal | `Y` | none (all informal settlement is informal settlements) |
| 9 / no image | `-` | none |
| **2 formal/other** | **blank** | **answer Y or N** |

## 3. Unit of judgement

- Judge the same 100 m cell, on the same image dates you used before (the dates are in your earlier label files).
- Look only at the **built part** of the cell. Ignore empty land, roads wider than 10 m, water and bush.
- Answer **Y** if built fabric of this kind makes up **at least half of the built part**. If it is less than half, answer **N**. If it is close to half, decide, set confidence to 1, and add flag **M**.

## 4. The five indicators: answer Y when at least 3 are true for the built part

| # | Indicator | Count it as TRUE when… | Count it as FALSE when… |
|---|---|---|---|
| 1 | **Dense roofs** | Roofs cover more than about half of the built part. Gaps between neighbouring buildings are mostly narrower than about 3 m (narrower than a car). | Most buildings are separated by yards, gardens or gaps wider than a car. |
| 2 | **Poor vehicle access** | More than half of the buildings do **not** sit directly on a road a car could drive along (about 4 m wide or more, continuous to other roads). Access is by footpaths, alleys or dead-end tracks. | Most buildings have a road frontage or a driveway that a car can use. |
| 3 | **Unplanned or broken layout** | There is no regular plot or street grid, **or** there is a grid but blocks are so infilled that individual plots can no longer be told apart. | Regular plots are still readable: repeated plot shapes, building lines, and set-backs from the street. |
| 4 | **Small, low-rise, mixed structures** | Most structures are 1–2 storeys, small (compound rooms, kiosks, extensions, shacks), with a patchwork of roof materials, colours or ages (rusted, mixed, patched). | Most buildings are large or uniform houses, multi-storey blocks, or one clear building type with uniform roofs. |
| 5 | **Little open or green space, no visible amenity** | Under about 10% of the built part is trees, gardens, lawns, paved yards, parking, pools or sports fields. | Gardens, trees, parking, pools or sports grounds are common. |

Record the indicators that are true in `notes` as digits, for example `1,3,4`. This makes disagreements easy to trace.

## 5. Edge cases (decide these the same way every time)

| Situation | Answer |
|---|---|
| Dense **compound-house** neighbourhood on a street grid with car access (you coded 2 under the round-2 rule) | **Y** if indicators 1, 4 and 5 are true. This is the main group informal settlement adds to code 3. |
| Older planned estate that has been heavily extended (boys' quarters, shops, rooms added until plots disappear) | **Y** if 3 or more indicators are true, otherwise **N**. |
| Planned estate or gated community, regular plots, car access, gardens | **N** |
| Low-density detached houses, including unfinished ones and walled empty plots on the fringe | **N** (indicator 1 is false) |
| Medium- or high-rise apartment blocks | **N** |
| Market, lorry park, workshops or industrial yards with no visible housing | **N**, flag **K** |
| Dense mixed trading and housing (shops at the front, rooms behind) | Judge the fabric with the 5 indicators. Usually **Y**. |
| Schools, hospitals, barracks, churches or mosques with compounds, government land | **N** |
| Cell half dense fabric and half large compound or estate | Use the half-of-built-part rule, flag **M** |
| Image too poor to tell for that year | `-`, flag **C** |

## 6. Confidence

`informal_conf_YYYY`: 1 = unsure, 2 = fairly sure, 3 = sure.

## 7. Steps

1. Work through your own form **independently**. Do not discuss individual cells with the other interpreter, and do not look at the project's maps.
2. Do the years in this order: **2023, then 2017, then 2026, then 2020.** In most cells the fabric does not change. Once a year is decided, check the other years and copy the answer if nothing has changed.
3. Return `informal_labels_KO.csv` or `informal_labels_YB.csv` with the same file name.

## 8. Files

- `informal_labels_KO.csv`, `informal_labels_YB.csv`: the forms.
- `informal_cells_KO.kml/.gpkg` (1,095 cells) and `informal_cells_YB.kml/.gpkg` (1,102 cells): the cells **you** need to answer. Open your own file.
- `informal_cells.kml/.gpkg`: both sets combined (1,173 cells), for the project team only.
