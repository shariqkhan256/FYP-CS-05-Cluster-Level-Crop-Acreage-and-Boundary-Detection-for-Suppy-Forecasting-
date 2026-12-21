# Dashboard UI/UX audit (before redesign)

Method: every page of the running app (run `demo_mianwali_2026`) captured at a laptop size
(1366 × 768, first screen and full length) and a phone size (390 × 844), then reviewed against the
ui-ux-pro-max checklist (accessibility, touch, layout, typography and colour, charts). Contrast
figures are computed with the WCAG 2 formula, not estimated. No page raised an exception.

## Across the whole app

| # | Problem | Evidence |
|---|---|---|
| G1 | The sidebar does an operator's job on every page | "Crop groups (k)" (a clustering parameter) and "Pipeline progress" sit above the fold on all six pages. A VGreen manager never needs k. |
| G2 | Engineering names instead of plain words | Titles "Module 2 · Crop identification", "Cluster crop acreage"; labels "Fields delineated", "Strata", "Macro-F1", "Prediction-set coverage", "Mean cropland NDVI". |
| G3 | Captions carry most explanations but fail contrast | Caption text measures 4.46:1 on white and 4.31:1 in the sidebar (minimum 4.5:1). |
| G4 | No hierarchy: every block is the same bordered card | The map, the most important thing, has the same weight and chrome as a minor histogram. |
| G5 | Colour used decoratively | Four badge colours in the Overview header (green, blue, violet, orange) encode nothing. |
| G6 | Near-invisible marks | "Not cropped" grey #d9dcdf is 1.38:1 on white; the "Map count" light blue is 1.74:1. |
| G7 | Cold start blocks the map | First visit shows "Building monthly satellite composites (first load only)…" for several minutes on this PC, in the map's place. |
| G8 | Phone layout is a long column of cards | Overview needs ~1,500 px of scrolling before the map; Crop identification ~1,700 px; the Overview map-layer control overflows ("Satellite" cut off). |
| G9 | Two vocabularies for crops | Crop names (Rice, Wheat…) and unsupervised "Group A / Group B" appear side by side on Overview and Season with no link between them. |

## Overview

- At 1366 × 768 the map starts ~300 px down and only its top half is visible. The title
  ("Cluster crop acreage") names the product, not the answer.
- Five equal KPI cards; "Median field" and "Field-check points" are not front-page numbers for a manager.
- Bug: in "Where the acres are" the Rabi chart drops crop names (Rapeseed Mustard 886 ac, Barseem 162 ac,
  the not-cropped bar) because the bars are too thin and the axis hides overlapping labels. Those bars
  are identified by colour only.
- The map shows Kharif only; there is no way to see the Rabi map here.
- "Growth through the season" and "Crop calendar" show Group A/B next to crop names (G9).

## Season timelapse

- Clearest page: one control, one map. The month slider and the "Show" control sit on different baselines.
- "Mean cropland NDVI 0.62" and "Greenness (NDVI)" use jargon; dates are ISO ("2026-03-08").
- "Growing this month" lists Group B, not crops.
- The year bar chart uses a decorative light green (#a7c4ad) for unselected months.

## 1 · Field boundaries

- Opens with method text (watershed segmentation at 5 m) before any result.
- The field-details panel is mostly empty white space beside a 560 px map.
- The "Three-way area check" table truncates its Note column at 1366 px.
- Axis titles written for researchers: "|10 m pixel count − polygon| %", "bins of 2 kanal".

## 2 · Crop identification

- At 1366 × 768 eight sparkline cards fill the whole first screen; the map starts at the fold.
- The sparklines are the survey's median curves, not this area's fields, but read as if they were ours.
- Card text truncates: "Unrecognised / not c…", "Not cropped: 363 · Un…".
- Six research charts (accuracy grid, per-crop table, confusion matrix, benchmark against 8 published
  models, ablation, feature importance) sit on the manager page; they are evidence for Method.
- The "Growth-pattern groups" tab is a second full page hidden behind a tab.

## 3 · Acreage & supply

- Five step cards take a full row; the intro paragraph uses "omission and commission errors" and "Olofsson".
- The "Area share" progress bars clip their numbers ("11.", "20.").
- The real outcome (adjusted acres) is at the bottom, behind an upload.

## Method & research

- Works as a document. The KPI "Global AI field model (FTW) h…" truncates and "max p = 0.29" means
  nothing to a manager.

## Phone (390 × 844)

- Navigation collapses to a menu button: fine.
- Overview: five full-width KPI cards (~480 px) before the map.
- Crop identification: eight full-width sparkline cards (~1,500 px) before the map.
- Acreage: five step cards (~700 px) before the sample map.
