# CropAcre design system: "Field ledger"

A calm, light, data-first look for VGreen managers who read the dashboard on a laptop in the office and on a
phone in the field, and for the printed FYP report. Chosen over a dark "satellite desk" direction because dark
screens wash out in sunlight, on projectors and on paper. The problems it fixes are listed in
[UI_AUDIT.md](UI_AUDIT.md).

## Principles

1. **Answer first.** Every page opens with a sentence computed from the run's real data
   ("Kharif 2026: rice leads with 1,596 of 5,150 acres"), then the map, then detail.
2. **Plain words.** Acres and kanal, crop names, "1 Jan 2026" dates. Model terms (macro-F1, conformal,
   strata) live in the "evidence" expanders and on the About page.
3. **Fewer, better charts.** Each chart has one job and one `note()` line saying what it means.
4. **Identity is never colour alone.** Every coloured mark is also named: a legend chip, a bar label or a
   tooltip.
5. **One card style.** A 1 px sage border with a 10 px radius, used for primary blocks only. Evidence goes in
   expanders, not in more cards.

## Tokens

Three layers in `app/viz.py`: `PRIMITIVE` (raw values) → `TOKENS` (semantic roles, used by pages and charts) →
component helpers. `app/.streamlit/config.toml` carries the same semantic values for Streamlit's own widgets.

### Colour

| Token | Value | Use | Contrast on paper |
|---|---|---|---|
| `ink` | `#1B2A22` loam-900 | body text, values, chart labels | 14.99:1 |
| `muted` | `#4F5B54` loam-700 | notes, axis labels, legends (`grayTextColor`) | 7.10:1 (6.27:1 on sage) |
| `faint` | `#7A857E` loam-500 | rules and secondary marks, never text | – |
| `quiet` | `#C5CFC3` sage-300 | unselected bars beside a highlighted one (always value-labelled) | – |
| `surface` | `#FFFFFF` paper | page | – |
| `surface-alt` | `#EEF2EC` sage-100 | table headers, season bands | – |
| `border` / `grid` | `#DCE3DA` sage-200 | card borders, gridlines | – |
| `primary` | `#1F6B3A` canal-700 | actions, selected month, "this project" | 6.52:1 (white text on it: 6.52:1) |
| `accent` | `#8A5A00` gold-700 | waiting and simulated states (`orangeColor`) | 5.93:1 |
| `selected` / `selected-halo` | white on `#1B2A22` | selected field on a map | visible on every crop colour |

### Crop colours (fixed per crop, never by rank)

From the validated colour-blind-safe categorical order (dataviz reference palette). Within a season every crop
has its own slot; two pairs share a slot because they never grow in the same season.

| Crop | Colour | Season |
|---|---|---|
| Rice | `#257de0` | Kharif |
| Maize | `#f47230` | both |
| Barseem / Jantar | `#00b894` | Rabi / Kharif |
| Wheat | `#f2a600` | Rabi |
| Cotton | `#ee7fac` | Kharif |
| Sugarcane | `#008a17` | both |
| Rapeseed Mustard / Sesame (Til) | `#6a4ce2` | Rabi / Kharif |
| Sorghum | `#ec4647` | Kharif |

### Status colours (reserved)

| Status | Colour | Why |
|---|---|---|
| Not cropped | `#9C8F7A` soil-400 | bare or fallow earth; 3.17:1 on paper |
| Unfamiliar crop | `#6B7280` stone-500 | a crop the survey does not cover |
| Too cloudy | `#C3C9CF` cloud-300 | no clear view; always labelled |
| Other or not cropped | `#9C8F7A` | the merged class in acres charts and field-check classes |

Sequential ramps: `GREENS` for greenness (NDVI), `BLUES` for size and confidence. Both are single-hue, light to
dark.

### Type

Atkinson Hyperlegible Next for everything, plus its Mono for code. It was designed for legibility, with
distinct 0/O and 1/l/I shapes, which helps numbers read at a glance on a phone in sunlight.

| Role | Size / weight |
|---|---|
| Page answer (h1) | 30 px / 700 |
| Card title (h3) | 17 px / 600 |
| Body | 15 px / 400 |
| Metric value | 28 px / 600 |
| Note | small markdown in `muted` |

Captions (`st.caption`) render at 60 % opacity, which measured 4.46:1. Notes therefore use
`note()` = `:small[:gray[…]]`, which keeps full opacity in the muted token.

### Spacing and shape

`SPACE = {"tight": "small", "block": "medium", "section": "large"}` for Streamlit gaps. Base radius is 10 px
and buttons 8 px. Maps are 500 px tall in the hero card, so the answer, the map and the ranked acres fit on a
1366 × 768 screen.

## Components (`app/viz.py`)

| Component | What it does |
|---|---|
| `answer(headline, facts)` | Page title as a data sentence, plus one wrapping line of icon-labelled facts |
| `note(text)` | The one-line "what this means" under a chart or block |
| `ranked_bars(...)` | Horizontal bars, every bar named and value-labelled; the chart grows rather than drop a label |
| `legend(items)` / `ramp_legend(...)` | Map legends; ramps can use words ("bare soil" → "dense crop") |
| `field_map(...)` | Satellite image, field polygons, token tooltip, selection halo |
| `season_image(rd)` | Season image from `rgb.png`; maps no longer wait for the monthly composites |
| `fmt_date`, `fmt_acres` | "13 Dec 2026", "1,596 acres" |
| `empty_state(title, body, page=…)` | What is missing, why, and the next step, inside the card whose content is missing |
| `season_products_loading(rd)` | The monthly composites with one loading state: a skeleton and one line of text |
| `green_timeline` / `crop_timeline` | The season timeline: green cropland per month (area and line, numbers on each season's peak and the newest month only) above each crop's green window, sharing one time axis and the newest-image line. A short chart sets `autosize` to `fit-x`: Streamlit's default `fit` squeezes axis titles and labels into the chart's height |

## Page pattern

Every page sits under the header bar (CropAcre · area · season · newest image · Export), which is
the context for the page; see [PRODUCT_RESEARCH_2026.md](PRODUCT_RESEARCH_2026.md) for the navigation and states.

```
answer sentence                                  (h1, from data)
icon facts on one line                           (note)
┌ card: title ─────────── [season] [map view] ┐
│ map (3/5)               │ ranked acres / field panel (2/5) │
│ legend                  │ note                              │
└──────────────────────────────────────────────┘
one supporting chart in a card, with a note
"evidence for the FYP report" expander          (research charts)
```
