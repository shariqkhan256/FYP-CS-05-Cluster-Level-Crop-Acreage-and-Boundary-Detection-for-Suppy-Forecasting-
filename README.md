# Cluster-Level Crop Acreage and Boundary Detection for Supply Forecasting

FYP CS-05, Namal University, with industry partner **VGreen**. This is a working prototype that turns free satellite imagery into:

1. **Field boundaries** with verified acreage (Module 1).
2. **Crop identification**: crop type for every field, Rabi and Kharif, from a model trained on **85,618 ground-surveyed fields** of the Asian Development Bank crop-type survey of Pakistan (Ali et al. 2026, Mianwali included). It uses Sentinel-2 greenness, red-edge **chlorophyll** and moisture signatures, and gives calibrated uncertainty (Module 2).
3. **Error-adjusted cluster acreage with a 95 % confidence interval** and a **supply signal** (Module 3).

All of this is shown on a dashboard built for VGreen's procurement and planning teams, organised by task: **Overview** (the answer, key figures and the season timeline), **Map** (one map with crop, confidence, growth-group, field-size and monthly-image layers, a crop filter and a field inspector), **Acreage & supply**, **Field check** (sample points, a phone visit mode that saves as you go, and upload), **Areas** and **About**. The header sets the area and season for every page and offers PDF, CSV and GeoJSON export. The design research behind it is in [docs/design/PRODUCT_RESEARCH_2026.md](docs/design/PRODUCT_RESEARCH_2026.md).

The literature study and the evidence behind every design choice are in **[docs/research/RESEARCH_ANALYSIS.md](docs/research/RESEARCH_ANALYSIS.md)**, and the crop-identification study is in **[docs/research/CROP_IDENTIFICATION.md](docs/research/CROP_IDENTIFICATION.md)**. Measured results on real data are in **[docs/research/DEMO_RESULTS.md](docs/research/DEMO_RESULTS.md)**. A 2022–2026 literature review, with a ranked list of what to adopt next and the experiments behind the current crop-type ensemble, is in **[docs/research/LITERATURE_REVIEW_2026.md](docs/research/LITERATURE_REVIEW_2026.md)**.

## Architecture

```
 Sentinel-2 L2A (AWS Earth Search, free)    FTW 2.5 m boundary prob.    AlphaEarth 64-d embeddings
            │                                        │                              │
            ▼                                        │                              │
 Stage 1  ingest: SCL cloud screening, 8-day thinning, co-registered 10 m UTM cube  │
            │                                        │                              │
            ▼                                        ▼                              │
 Module 1 boundaries: multi-temporal edges (+FTW cue) → cropland mask → watershed   │
          → NDVI-profile region merging → polygons → area ×3 (geodesic/UTM/raster)  │
            │                                                                       ▼
 Module 2 crop id: pure-pixel zonal stats of 11 indices → despike → 10-day grid → Savitzky-Golay
          → phenology → growth-pattern groups (clustering)
 Module 2b crop types: monthly S2 composites (same recipe as the survey) → per-field mean/sd
          → LightGBM trained on the ADB Pakistan survey (district-held-out CV, leave-Mianwali-out)
          → crop + probability + 90 % prediction set + "unfamiliar" / "not cropped" flags
            │
            ▼
 Module 3 acreage: strata (crop map + non-field) → stratified random reference sample (field sheet)
          → VGreen field checks → Olofsson (2014) estimator → acres ± 95 % CI → harvest curve × yield range
            │
            ▼
 Dashboard (Streamlit + pydeck): overview · map · acreage & supply · field check · areas · about
```

## Quick start

On the lab workstation (Windows, NVIDIA RTX 5070) use the setup script instead; it installs
Python 3.12 packages with CUDA PyTorch, runs the tests and starts the dashboard on
`0.0.0.0:8501`. See [docs/WORKSTATION_SETUP.md](docs/WORKSTATION_SETUP.md):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_workstation.ps1 -DataDir D:\CropAcre_transfer
```

```bash
pip install -r requirements.txt

# 1. run the pipeline on the demo AOI (Mianwali, 2025; downloads ~40 Sentinel-2 dates, ~5 min)
python -m cropacre.pipeline --config configs/demo_mianwali.yaml

# 2. open the dashboard
python -m streamlit run app/streamlit_app.py

# crop-type model evaluation: benchmark vs published models, chlorophyll ablation and the
# LightGBM + TempCNN ensemble check (~1 h CPU)
python scripts/croptype_evaluate.py

# 3. VGreen staff record crops in the dashboard (Field check → Visit mode, or Upload); the same
#    answers file also works from the command line
python -m cropacre.pipeline --config configs/demo_mianwali.yaml --stages estimate \
       --reference runs/demo_mianwali_2025/reference_sample_filled.csv

# optional: tune boundary parameters on reference field outlines (from VGreen or traced on high-resolution imagery)
python -m cropacre.boundary.calibrate --config configs/demo_mianwali.yaml --reference my_fields.geojson

# tests (incl. reproduction of the Olofsson et al. 2014 worked example)
python -m pytest tests -q
```

To map another area without the command line, open **Areas → Add a new area** in the dashboard. Enter a
centre point (coordinates or a Google Maps link) and a box size, or draw a box on the satellite map.
Then pick the year and district and press **Run the pipeline**. The page writes `configs/<name>_<year>.yaml`
and runs every stage in the background, showing live progress, a Stop button and the log. When the run
finishes, the area appears in the header's area picker and under Areas. One run at a time; the crop-type step needs a few GB of memory.

## Switching to the VGreen pilot

Copy `configs/demo_mianwali.yaml` and set the following. No code changes are needed.

| Setting | From VGreen |
|---|---|
| `aoi.bbox` | Cluster extent |
| `season.start/end` | Crop season |
| `crop.labels_path`, `crop.label_column` | Ground-truth plots (GeoJSON/GPKG points or polygons) |
| `crop.target_crop` | Pilot crop name as written in the labels |
| `supply.*` | Emergence-to-harvest days and yield range per acre (yield is an input, never forecast) |

## Repository layout

```
cropacre/
  data/sentinel2.py      Stage 1: STAC search, SCL screening, co-registered cube
  data/external.py       FTW boundary probabilities, AlphaEarth embeddings
  indices.py             NDVI, EVI, GNDVI, NDRE, CIre, CIgreen, MTCI, S2REP, IRECI, MCARI, NDMI
  boundary/segment.py    Module 1 delineation (watershed | slic | felzenszwalb + merging)
  boundary/area.py       acres/kanal, geodesic vs UTM vs raster cross-check
  boundary/evaluate.py   IoU, mIoU, detection rate, over/under-segmentation
  boundary/calibrate.py  parameter grid search against reference polygons
  crop/features.py       per-field time series + phenology (+ AEF)
  crop/classify.py       RF / LightGBM, spatial CV, feature ablation, importance
  crop/cluster.py        unsupervised crop groups
  crop/croptype.py       crop-type model: survey data, features, LightGBM, conformal sets, open-set flags
  data/composites.py     monthly Sentinel-2 median composites (survey recipe) and per-field stats
  acreage/estimator.py   Olofsson et al. (2014) stratified estimator
  acreage/sampling.py    sample size, allocation, field sheet
  acreage/supply.py      harvest curve and supply projection
  pipeline.py            CLI orchestrating all stages
app/                     Streamlit dashboard (streamlit_app.py + app_pages/)
configs/                 run configurations
docs/research/           research analysis + demo results
tests/                   unit tests (synthetic scenes + published worked example)
```

## Data licences

- **Sentinel-2:** Copernicus open licence.
- **FTW global data:** CC-BY.
- **AlphaEarth Foundations Satellite Embedding:** CC-BY-4.0. Attribution: "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."
- **Basemap tiles:** © CARTO, © OpenStreetMap contributors.
- **Crop-type ground truth:** Ali, Fraz, Ullah & Zafar (2026), Zenodo 10.5281/zenodo.22806699, CC-BY-4.0; source survey: Asian Development Bank crop-type survey of Pakistan. Downloaded automatically into `data_cache/` on first use.
