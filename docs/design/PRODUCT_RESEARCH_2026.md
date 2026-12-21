# Dashboard redesign, December 2026: what crop-monitoring products do, and what CropAcre adopts

FYP CS-05 · December 2026. This study backs the December 2026 restructure of the dashboard. It keeps the
"Field ledger" visual system ([DESIGN_SYSTEM.md](DESIGN_SYSTEM.md)): the same colour tokens, crop colours,
font and card style. What changes is **how the app is organised**, so it reads like an agri-analytics
product rather than a research notebook. The earlier page-by-page audit is in [UI_AUDIT.md](UI_AUDIT.md).

Product notes come from each vendor's public help pages, guides and app-store listings (linked under
Sources). They describe what each product shows users, not how it is built. Where a source was thin, this
says so.

---

## 1. What the products do

| Product | Who it's for | How it's organised | Patterns worth copying | Not for us |
|---|---|---|---|---|
| **OneSoil** (web + mobile) | Farmers and agronomists, field by field | A map of the user's fields, with a field list beside it. A field opens a **Status** tab with the latest image and an NDVI history. A **layer selector on the map** switches index, imagery and productivity; a Labels tab can print average NDVI on each field. Split view compares two dates. ([help: NDVI](https://help.onesoil.ai/en/articles/5237493-how-to-monitor-a-field-s-ndvi-index), [help: web vs mobile](https://help.onesoil.ai/en/articles/5237584-how-the-onesoil-web-and-mobile-apps-differ)) | One map with a layer switch, not one page per layer. Field detail opens beside the map. A scouting app that **works offline** and drops notes on points ([blog](https://blog.onesoil.ai/en/onesoil-scouting-is-going-offline)). | Paid-tier gating, prescription maps. |
| **EOSDA Crop Monitoring** | Agribusiness, insurers, input suppliers | A field list (search, sort, "find field") beside a map. A Monitoring view stacks five map layers: **My crops, Vegetation, Water stress, Vegetation rating, Crop classification**. Field lists can be **downloaded as PDF or spreadsheet**. ([user guide](https://eos.com/products/crop-monitoring/user-guide/), [crop map](https://eos.com/user-guide/crop-monitoring/work-with-crop-map)) | Crop classification as just another map layer. A sortable list that ranks fields by what needs attention. **PDF and spreadsheet export** of what's on screen. | Weather and water-stress layers (no data source in this project). |
| **Syngenta Cropwise Imagery** | Growers and retail agronomists | Field-level imagery history on phone, tablet or desktop. Problems are located on the map and **shared by text, email or messaging apps** ([App Store](https://apps.apple.com/us/app/-/id1547493499), [Syngenta sheet](https://www.syngenta-us.com/p/tradeshows/pdf/FarmShots-Syngenta-Imagery-Sheet.pdf)). Scouting sits in a separate app, Cropwise Protector Scouting, which collects offline and syncs later. | Mobile-first field visits that **survive a dropped connection**. Every finding has a place on the map and a way to send it on. | Spraying and telemetry modules. Public detail on the Imagery screens was thin. |
| **Planet Insights Platform** (Crop Biomass) | Large-area monitoring, analysts | A per-field **time series** (a 0–1 biomass index, daily) next to the imagery ([Crop Biomass docs](https://docs.planet.com/data/planetary-variables/crop-biomass/), [Planet Pulse](https://planet.com/pulse/next-generation-agriculture-monitoring-at-scale-with-planets-crop-biomass)) | The season as a **time series with the latest observation marked**, so users see how current the data is. | Commercial daily imagery. |
| **GEOGLAM Crop Monitor** | Ministries, FAO, market analysts | A monthly **synthesis map** of crop conditions in plain categories (exceptional / favourable / watch / poor), backed by **crop calendars** that show planting → growing → harvest for each crop and region ([StoryMap](https://storymaps.arcgis.com/stories/8c091564bdc248a5ad13bb7698786669), [condition categories](https://wesr-search.unep.org/ckan/dataset/78fc763c-5063-47e9-b305-b0a8c4f408a5)) | Lead with **one plain-language conclusion**, then the map. A **crop calendar** as the season's timeline. A small, fixed vocabulary of states. | Condition ratings need multi-year averages, which this project doesn't have. |

**What they share:** one map with layers, not a page per layer. Field details open next to the map. The
season shown as a calendar or time series that marks how fresh the data is. Field work on a phone. Export
of what's on screen. None of them makes users choose between "Fields", "Crops" and "Season" pages to see one
place.

## 2. Guidance applied

| Source | Guideline | How CropAcre applies it |
|---|---|---|
| NN/g, *Dashboards: making charts easier to understand* ([article](https://www.nngroup.com/articles/dashboards-preattentive/)) | Use preattentive attributes. Position and length are the most accurate for numbers; area and angle are weak. Colour flags outliers. | Acres are always **bars on a common baseline**, never pies or areas. Crop colour carries identity only and always has a text label. The headline sentence states the answer first. |
| NN/g, *Designing empty states in complex applications* ([article](https://nngroup.com/articles/empty-state-interface-design), [video](https://www.nngroup.com/videos/empty-states-in-application-design-guidelines/)) | An empty state should show system status, help users learn, and give a direct path to the key task. Never say "no data" when data is still loading or still being processed. | One `empty_state()` component says **what's missing, why, and the next step**, with a link to the page that fixes it. Areas still processing are shown as *processing*, not *empty*. |
| Carbon, *Empty states* ([pattern](https://carbondesignsystem.com/patterns/empty-states-pattern/)) | The empty state goes **where the missing content would be**, in its context. | Empty states sit inside the card whose content is missing, not as a page-level banner. |
| Carbon, *Loading* ([pattern](https://preview.carbondesignsystem.com/building-blocks/core/patterns/loading)) | Skeletons are for containers and data components (tiles, tables, cards), not menus or toasts. Dashboards load progressively. | `st.skeleton` holds the place of the season timeline and the monthly images while their first-time composites build. Fast content renders first. |
| Material Design, navigation ([Android layout and navigation patterns](https://developer.android.com/design/ui/mobile/guides/layout-and-content/layout-and-nav-patterns), [navigation rail](https://m2.material.io/components/navigation-rail)) | A navigation bar holds 3–5 top-level destinations; a rail 3–7. Destinations are tasks at the same level. Support deep links. | **Six** top-level destinations, named by task. Area, season and page are kept in the URL (`?run=…&season=…`), so a link opens the same view. |

## 3. What CropAcre adopts

### Navigation by user task

| Old page | New home | Why |
|---|---|---|
| Overview | **Overview**: answer, key figures, crop map preview and the **season timeline** | One screen for "what's growing here and how far is the season". |
| Season | Merged into the **Overview** timeline (green cropland by month + crop calendar) and the **Map**'s monthly images | The month-by-month view is a time layer, not a destination. |
| Fields, Crops | Merged into **Map**: one map with **layer toggles** (Crops · How sure · Growth groups · Field size · Greenness · Satellite) and a **crop filter** | OneSoil and EOS: one map, many layers. The field inspector opens beside it. |
| Acreage & supply | **Acreage & supply**: map count → corrected acres → supply | The numbers VGreen reports, in the order they become available. |
| (inside Acreage) sample design and upload | **Field check**: the points, a **visit mode** for phones, and upload | Field staff have a different job from managers; Cropwise and OneSoil both separate scouting. |
| New area | **Areas**: every processed area, its status, and **New area** | Switching and adding areas is one task. |
| Method & research | **About**: method, model evidence, documents | Evidence for the FYP report; not a daily task. |

### Header bar

A single bar under the navigation on every page: **CropAcre · area · season · newest image date · Export**.
It replaces the sidebar, which was hidden on phones and repeated the run's dates. The area and season set the
context for every page, and both are kept in the URL.

### Streamlit chrome

`client.toolbarMode = "minimal"` in `app/.streamlit/config.toml` removes the Deploy button and developer menu.
These were controls for the developer, not for VGreen staff.

### Export

The header's **Export** menu offers what's on screen:
- **Area report (PDF)**, one page per area and season: the headline, key figures, crop map, acres by crop, and
  field-check status. Built with matplotlib (already a dependency) only when clicked.
- **Fields and crops (CSV)**: one row per field, with area in acres, kanal and hectares, the crop for each
  season with its confidence, and coordinates for Google Maps.
- **Field boundaries (GeoJSON)**.
- **Field-check sheet (CSV)**.

### States

Every card has four states, following Carbon's widget states: **content**, **loading** (skeleton),
**empty** (what's missing, why, the next step) and **processing** (an area still running in the pipeline).

### Real data only

The "preview with a simulated sheet" toggle on the acreage page is removed. Corrected acres appear only once
a real field-check sheet exists. Until then the page shows the map count and how far each crop's label can be
trusted, measured on surveyed fields.

### Field visit mode (phones)

One point at a time:
- The map's class at the point, the field, a large **Open in Google Maps** button, and the crop seen on the
  ground.
- **Save and next** writes the answer to the run's `reference_sample_filled.csv` straight away, so a dropped
  connection or a closed tab loses nothing; this is the closest Streamlit gets to OneSoil's offline scouting.
- The same file feeds the corrected acres.

## 4. Before and after

Every page was captured at laptop (1366 × 768) and phone (390 × 844) size, as a full-page image, before and after
the change. They are kept, downscaled, in [`screenshots/before/`](screenshots/before/) and
[`screenshots/after/`](screenshots/after/) (`<page>_<width>.jpg`). The "before" set was taken from a clean
checkout of the previous commit, so edits in progress could not taint it.

| | Before | After |
|---|---|---|
| Pages | 7 built around how it was made (Overview, Season, and under menus Boundaries, Crop ID, Acreage, Method, New area) | 6 built around what the user does (Overview, Map, Acreage & supply, Field check, Areas, About); New area is reached from Areas |
| Navigation | Top bar with "Results" and "Project" menus, plus a sidebar holding the area picker and run facts | Flat top bar, no sidebar; area, season and newest image date sit in one header row on every page |
| Streamlit chrome | Deploy button and developer menu visible | Hidden (`toolbarMode = "minimal"`) |
| Maps | Four maps on four pages (crops on Overview, greenness on Season, outlines on Boundaries, crops again on Crop ID) | One map with six layers, a crop filter and a field inspector |
| Season | A separate page | A timeline on Overview: green cropland by month above each crop's season, with the newest image marked |
| Field check | A CSV to download and fill in on a computer | Points map, visit mode for a phone (navigate, pick the crop, save, next) and upload |
| Export | Scattered: field sheet on Acreage, GeoJSON and areas CSV on Boundaries; no report | One Export menu: one-page PDF report, fields CSV, boundaries GeoJSON, field-check sheet |
| Empty states | One info box on Acreage ("No ground checks yet"), with no link to the step that fills it | Each missing result says why, and links the step that fills it |
| Demo data | A "simulate a filled sheet" toggle on Acreage | Removed: every number on screen comes from the run's real files |
| Errors in the screenshots | Acreage 1, Method 4, New area 4 browser errors | 0 app errors on every page, both sizes; one scripted phone capture of About logged two "Failed to fetch" browser messages that did not recur on a fresh load or a resize |

## 5. Issues found in the screenshots, and the fixes

| Seen in | Issue | Fix |
|---|---|---|
| Overview, Map (first visit) | A grey skeleton and Streamlit's own cache spinner both showed while the monthly images were built | One loading state (`season_products_loading`): a sentence saying what is happening and for how long, above a skeleton; the cache spinner is off |
| Overview | The slow season timeline sat above the next-step card, so the call to action waited on it | The next-step card comes first; the timeline loads last |
| Overview (both sizes) | The green-cropland chart drew flat: Streamlit sizes Altair charts with Vega's `fit` mode, so the axis title, labels and padding all had to fit in the 110 px and left the plot almost no height; on a phone its twelve % labels also piled on top of each other | The chart sets `fit-x` (fit the width, keep 110 px for the plot) and is drawn as an area and line; only each season's peak and the newest month carry a number; the "Newest image" label sits above the plot, where no month reaches |
| Map, Acreage, Field check | Shares showed two decimals in one table and none in the next (30.99 %, 7 %) | Whole percents everywhere |
| Acreage | "Treat maize, sorghum with care" | "Treat maize and sorghum with care: in the test, fewer than half the fields mapped as maize or sorghum really were" |
| Acreage, Field check (phone) | The last column (precision bar, checked bar) was cut off at 390 px | Acreage: a short column title, the district moved into the column's help; it now fits. Field check: the checked bar became a plain count; the table still scrolls sideways by a few pixels on a phone (Streamlit's `small` column width made it wider, so it was not used) |
| Acreage | A second heading inside an already-headed card made two headings in a row | Empty states inside a card use bold text, not a heading |
| Areas | "Add a new area" was a small link | A primary button, the page's main action |
| About | The run's folder name (`demo_mianwali_2026`) | Its display name ("Mianwali 2026 (demo)") |
| PDF report | The map overlapped the bars; labels were clipped; field counts printed as 862.0 | Fixed axes, column widths and whole numbers; checked by rendering the PDF |
| Before set | The first "before" run caught pages mid-edit and showed errors that were not in the committed code | Retaken from a clean checkout of the previous commit |
