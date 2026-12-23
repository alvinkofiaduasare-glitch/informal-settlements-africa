# Visual validation protocol for transfer cities (one pass: class code + informal settlement yes/no)

This protocol is for the cities to which the Accra method is transferred (Kumasi first). It merges the Accra rules for round 2 (class codes) and round 3 (informal settlements, informal settlements) so that each cell is opened once.

You receive about 500 square cells of 100 m x 100 m per city, in random order, with the map's answer hidden. For each cell and each year (2017, 2020, 2023, 2026) record:

1. `label_YYYY`: the class code (1, 2, 3 or 9), exactly as in Accra round 2.
2. `informal_YYYY`: Y or N for informal settlements, exactly as in Accra round 3.
3. `image_date_YYYY` (YYYY-MM-DD) and `confidence_YYYY` (1 unsure, 2 fairly sure, 3 sure).

Work independently. Do not discuss individual cells with the other interpreter, and do not look at any project map.

## 1. Class codes (`label_YYYY`)

Judge the whole 100 m square. A building is a roofed structure; shells, foundations and walls are not.

**Code 1, non-built.** Fewer than 3 roofed buildings, or buildings covering under about 2% of the cell. Includes bush, farmland, water, bare or cleared land, roads only, sports fields, cemeteries, and walled plots or foundations without roofs.

**Code 2, formal/other built.** Three or more roofed buildings, and most of the roof area is planned or non-slum fabric: regular plots, set-backs, car access, consistent orientation. Includes estates, gridded neighbourhoods, apartments, commercial, industrial and institutional sites, dense compound houses on a regular street grid with car access, and low-density self-built houses on the fringe (add flag U).

**Code 3, informal (narrow visual definition; always informal settlements).** Three or more roofed buildings, and more than half of the roof area meets at least 3 of these 5 criteria:
1. Small structures: most roofs under about 60 m2, or roofs merged into blocks that cannot be separated.
2. Very high density: roofs touch or gaps under about 2 m, little open ground.
3. Irregular layout: no consistent plot grid, mixed or organic orientation.
4. Footpath access: most structures reached only by alleys or paths under about 3 m.
5. Makeshift materials: rusted or patched sheets, timber, kiosks, containers, tarpaulins.

**Code 9.** No usable image within the date window, or cloud, haze or blur prevents a decision.

## 2. Informal settlements (`informal_YYYY`)

- Code 1: write N. Code 3: write Y. Code 9: write -.
- Code 2: answer Y or N using the rule below.

Answer **Y** if built fabric of this kind makes up at least half of the built part of the cell, judged by at least 3 of these 5 indicators:

| # | Indicator | TRUE when | FALSE when |
|---|---|---|---|
| 1 | Dense roofs | Roofs cover more than about half of the built part; gaps mostly narrower than a car (about 3 m) | Buildings separated by yards, gardens or wide gaps |
| 2 | Poor vehicle access | More than half of buildings are not on a road a car could use (about 4 m wide, continuous) | Most buildings have road frontage or a driveway |
| 3 | Unplanned or broken layout | No regular plot grid, or a grid infilled until plots cannot be told apart | Regular plots, building lines and set-backs are readable |
| 4 | Small, low-rise, mixed structures | Mostly 1-2 storey small structures with patchwork roofs | Large or uniform houses, multi-storey blocks |
| 5 | Little open or green space | Under about 10% trees, gardens, yards, parking, pools or fields | Gardens, trees, parking or sports grounds are common |

Edge cases: dense compound houses on a grid with car access are Y if indicators 1, 4 and 5 hold; heavily extended old estates are Y if 3 or more hold; planned estates, gated communities, low-density detached houses (finished or not), apartment blocks, institutions and pure markets or workshops (flag K) are N; half-and-half cells follow the half-of-built-part rule (flag M). Record the indicator numbers that hold in `notes` (for example `1,3,4`).

## 3. Imagery and dates

Use Google Earth Pro historical imagery or Esri World Imagery Wayback. For each epoch take the image closest to 1 July of that year within plus or minus 12 months and record its date. For 2026 use the most recent image; if only 2025 is available, use it and add flag D. In some cities historical imagery for 2017 may be missing: use code 9 rather than guessing.

Order of work: 2023 first, then 2017, 2026 and 2020. Change a label between years only when a change is visible.

## 4. Flags (`flag`, separated by `;`)

M mixed cell; U low-density unplanned fringe housing; K mainly non-residential kiosks, market or workshops; C active construction; X demolition or eviction seen (say which years in notes); D image date outside the window.

## 5. Effort and return

About 2-3 minutes per cell for all four years, roughly 15-25 hours per interpreter per city. Return `validation_labels_<initials>.csv` with `cell_id` unchanged.
