# Research study and analysis: the method behind the prototype

**Project:** Cluster-Level Crop Acreage and Boundary Detection for Supply Forecasting (FYP CS-05, Namal University; industry partner VGreen / Vital Green)
**Prepared:** December 2026. This file is also shown in the dashboard's *Method & research* page.

Rule followed throughout: **nothing is assumed**. Every design choice below cites published evidence or a measurement made in this project. Anything that only VGreen can decide (pilot crop, cluster boundary, season, yields, units) is a configuration input, never a hard-coded value.

---

## 1. What the meetings asked for, and where it is answered

| Follow-up from the minutes | Where it is answered |
|---|---|
| Crop identification vs boundary identification: which is needed? (Co-supervisor 01, Industry 02) | §2 |
| Review studies: datasets, problems, methods, results (Co-supervisor 02) | §3–§6 and the reference list |
| Use drone images from juniors (Co-supervisor 02, Industry 02) | §3.4: not obtained or used yet; if they become available they would serve only as a *reference* to calibrate and validate boundaries |
| NDVI, chlorophyll, Sentinel-2 bands (Co-supervisor 04) | §5 and CROP_IDENTIFICATION.md §5 (measured ablation) |
| Clustering for boundary detection (Co-supervisor 04) | §4.3: SLIC / Felzenszwalb superpixels and profile-based region merging are implemented and compared |
| Raster area must be cross-checked; are the acres correct? (Co-supervisor 04) | §4.5: three independent area measurements per field |
| Sentinel-1 and Sentinel-2 (Industry 02) | §3.1 |
| Historical data, ground truth (Industry 01/02) | §3.3, §6; public ADB crop-type survey: CROP_IDENTIFICATION.md §2 |
| Gemini API / Google AI Studio (Co-supervisor 03) | §8 |

## 2. Crop identification or boundary identification?

**Both, but with different roles.** The cluster acreage figure depends on *which crop* is on the ground, not on where the field edges are. A statistically valid acreage can in principle be estimated from a pixel-level crop map plus a reference sample (§6). Boundaries are still needed for four reasons:

1. **Better crop identification.** Averaging all pure pixels inside a field removes pixel noise and mixed edge pixels before classification. The Indian Punjab study used a −10 m buffer for exactly this reason (Microsoft 2025, arXiv 2507.08605).
2. **A field-level product for VGreen.** Procurement and planning teams think in fields and farmers, not pixels.
3. **Field-level supply timing.** Each field's own green-up date is used to predict when its harvest arrives (§7).
4. **Practical field checks.** Staff visit a *field*, so the sample sheet names the field each point falls in.

So Module 1 (boundaries) feeds Module 2 (crop identification), and Module 3 turns both into acreage with a confidence interval.

## 3. Data sources

### 3.1 Satellite and drone options

| Source | Resolution / revisit | Cost / access | Suitability here |
|---|---|---|---|
| **Sentinel-2 L2A** (MSI) | 10 m (B2, B3, B4, B8), 20 m (red-edge B5–B7, B8A, SWIR); ~2–3 days with S2A/B/C | Free, open COGs (AWS Earth Search, no login) | **Core source.** Only free sensor with three red-edge bands (chlorophyll, §5) |
| Sentinel-1 GRD (C-band SAR) | 10 m, 12 days per satellite | Free | Cloud-independent; recommended add-on if the pilot season is monsoon-cloudy. Fusion gains in smallholder regions range from a few points upward (Kazakhstan, Tajikistan, Pakistan study; Nigeria: SAR-only 85.3 % vs optical-only 81.7 % OA at 84 % cloud). |
| Landsat 8/9 | 30 m, 8 days combined | Free | Too coarse for 0.5 ha fields |
| PlanetScope | 3 m, daily | Commercial | Better boundaries; licence cost for VGreen |
| Drone (UAV) | cm-level, on demand | Own flights | Too small an area for the whole cluster; could give reference boundaries if obtained (§3.4). **Not used so far** |

### 3.2 Field size in Punjab (sets the resolution need)

- Deep-learning crop study in Pakistani Punjab (Sensors 2023, 23(4):1779): **average field ≈ 1.2 acres (≈ 0.5 ha)**, about 2,600 fields across 3 sites.
- Indian Punjab rice study: mean plot 0.5 ± 0.7 ha (survey) and 0.6 ± 0.5 ha.

A 0.5 ha field is about 50 Sentinel-2 10 m pixels, of which roughly a third are edge pixels. Sentinel-2 can therefore *identify the crop* of most fields, but delineating every boundary is marginal. That matches the measured results in §4.1.

### 3.3 Open auxiliary layers (no login needed)

- **Fields of The World (FTW) Global Data, 2nd edition**: 2.5 m field/boundary probability COGs and polygons, 2017–2025 (Source Cooperative).
- **AlphaEarth Foundations Satellite Embedding V1** (Google DeepMind): annual 64-d embeddings at 10 m, 2017–2025, CC-BY-4.0, as COGs on Source Cooperative / AWS. They summarise each year's multi-sensor time series.
- **Historical data:** both layers go back to 2017, so earlier seasons in the cluster can be examined with the same pipeline (set `season` and `aef_year`).

### 3.4 Reference field outlines (and the role drone images could play)

**Status (Dec 2026): no drone imagery has been obtained or used, and no reference field outlines exist yet.** Drone images from earlier student projects were suggested in the meetings (Co-supervisor 02, Industry 02) but have not been received.

Boundary accuracy needs reference polygons: true field outlines over a part of the cluster. They can come from VGreen (fields walked with GPS or marked by field staff) or be traced by the team in QGIS on high-resolution satellite imagery; drone orthomosaics would also work if they become available. The reference polygons serve two purposes:
1. **Calibrating** the segmentation parameters (`python -m cropacre.boundary.calibrate`).
2. **Measuring** boundary accuracy with the FTW benchmark metrics (dashboard → Module 1).

Both tools are implemented and wait for reference polygons. Running a model directly on very high-resolution imagery (e.g. drone) is also possible: Delineate Anything v2 accepts 0.25–10 m RGB, but see the licensing note in §4.2.

## 4. Module 1: field boundary delineation

### 4.1 Global pretrained models: what the literature and our own measurement say

| Study | Result relevant to Pakistan |
|---|---|
| FTW benchmark (Kerner et al., AAAI 2025) | 24 training countries, **Pakistan not included** |
| FTW global map (arXiv 2605.11055) | Mean pixel recall 0.85 in the 24 countries. Authors list as gaps: "semi-arid and arid irrigated agriculture" absent from training, and over-fragmentation of smallholder fields (median 0.07 ha vs 0.31 ha reference in Zambia) |
| FTW in **Indian Punjab** (arXiv 2507.08605) | Only **57 % of sub-1 ha plots detected, mIoU 0.41 ± 0.2, 36 % of plots missed**, ~1.4 sub-plots per real field |
| **Our measurement, Mianwali (Dec 2026)** | FTW 2025 field probability over the demo AOI: **max 0.27**, so **0 pixels** pass the default 0.5 threshold. At tile level, `field_frac` ≈ 0 for the Faisalabad, Kasur, Sargodha and Mianwali tiles, against a global median of 0.014. The boundary channel still traces real field edges |
| Delineate Anything v2 (ECCV 2026) | Best open model: Asia & Oceania mAP@0.5 **0.44** (v1: 0.16). Weights public (HuggingFace `MykolaL/DelineateAnything`), but the code is **AGPL-3.0**, which has consequences for commercial use by VGreen. It needs a GPU for reasonable speed (25 ms per 512² patch on an A100) |
| SAM zero-shot | Poor on field delineation. UAV study: 35–51 % field IoU vs ~95 % for a trained U-Net. ICIAP 2025: zero-shot poor, LoRA fine-tuning needed |

**Conclusion:** no off-the-shelf global model can be trusted for this cluster. The core method must be local and must be checked against local references.

### 4.2 Chosen method (training-free, calibratable)

1. **Multi-temporal edges.** Sobel gradient magnitude of normalised B2, B3, B4, B8, B11 and NDVI on every clear date, averaged over the season. Neighbouring fields that look alike on one date usually differ on another, because they were sown at different times or carry different crops.
2. **FTW boundary channel** fused as a down-weighted (0.3), rescaled edge cue: it is useful as a relative signal even though it is under-confident here.
3. **Cropland mask.** Season 95th-percentile NDVI > 0.45 and seasonal NDVI amplitude > 0.15, which removes settlements, water, bare land and perennial tree cover.
4. **Marker-controlled watershed** at 5 m (2× upsampled). Watershed beat multi-threshold and multi-resolution segmentation in the multi-temporal Sentinel-2 comparison by Watkins & van Niekerk.
5. **Region merging (the "clustering" step).** Adjacent segments are merged when their monthly NDVI profiles differ by less than an RMS threshold *and* the edge between them is weak. Then small slivers are absorbed.
6. **Vectorise and simplify**; flag segments larger than the configured maximum as possibly under-segmented.

SLIC and Felzenszwalb superpixel clustering are available as `boundary.method` alternatives so the three can be compared on the reference polygons.

### 4.3 Why calibration is required (measured)

On a synthetic scene with known fields (tests), changing only the profile-merge threshold from 0.06 to 0.03 moved object mIoU from **0.55 to 0.74** and detection rate from **47 % to 71 %**. The right thresholds depend on the cluster, so they are tuned once with `cropacre.boundary.calibrate` on reference field outlines (from VGreen or traced on high-resolution imagery; none yet), then applied to the whole cluster.

### 4.4 Upgrade path once labels exist

Fine-tune FTW (U-Net, CC-BY weights) or Delineate Anything v2 (check AGPL first) on 100–300 digitised fields from the cluster. The proposal planned exactly this: "fine-tuned … instead of trained from zero". Training needs a GPU, for example Colab.

### 4.5 Area: are the acres correct? (supervisor request)

Every field area is measured three independent ways:

| Method | What it is | Expected error |
|---|---|---|
| **Geodesic** (reference) | Area on the WGS84 ellipsoid (pyproj.Geod, Karney 2013) | Exact for the polygon |
| UTM planar | Shoelace area in UTM 42N | UTM is conformal, not equal-area: area scales by k², where k = 0.9996 on the central meridian. Predictable, and checked per field against k² |
| Raster pixel count | Pixels × pixel area | Discretisation of edges, largest for small fields |

Units are acre (4046.856 m²) and Punjab revenue units (1 acre = 8 kanal = 160 marla). Confirm with VGreen which unit their staff use. If VGreen has surveyed plot areas, `compare_with_reference` reports the error per plot.

## 5. Module 2: crop identification with NDVI and chlorophyll (red-edge) indices

> **Update: crop types are now identified without waiting for VGreen labels.** A model trained
> on 85,618 ground-surveyed fields of the Asian Development Bank crop-type survey of Pakistan
> (released by Ali et al. 2026; Mianwali included) maps Rabi and Kharif crops for every field.
> It is evaluated on held-out districts and on Mianwali's own survey fields, gives calibrated
> prediction sets, and flags crops the survey doesn't cover. The full study is in
> **docs/research/CROP_IDENTIFICATION.md**. The clustering below remains as the
> "Growth-pattern groups" view.

### 5.1 Physics

NDVI = (NIR − Red)/(NIR + Red) responds to green biomass, but **saturates** at medium-to-high canopy chlorophyll and LAI. Two dense, green crops can then have the same NDVI. Chlorophyll absorbs strongly in the red. The **red-edge**, the steep rise in reflectance between about 690 and 750 nm, shifts and changes slope with chlorophyll content. Sentinel-2 samples it with B5 (705 nm), B6 (740 nm) and B7 (783 nm). Red-edge indices keep their sensitivity where NDVI saturates (Gitelson et al. 2003; Clevers & Gitelson 2013; Frampton et al. 2013).

### 5.2 Indices implemented (cropacre/indices.py)

| Index | Formula (S2 bands) | Source |
|---|---|---|
| NDVI | (B8−B4)/(B8+B4) | Rouse 1974 |
| EVI | 2.5(B8−B4)/(B8+6B4−7.5B2+1) | Huete 2002 |
| GNDVI | (B8−B3)/(B8+B3) | Gitelson 1996 |
| NDRE | (B8A−B5)/(B8A+B5) | Barnes 2000 |
| CIred-edge | B7/B5 − 1 | Gitelson 2003; Clevers & Gitelson 2013 |
| CIgreen | B7/B3 − 1 | Gitelson 2003; Clevers & Gitelson 2013 |
| MTCI | (B6−B5)/(B5−B4) | Dash & Curran 2004 |
| S2REP | 705 + 35·((B4+B7)/2 − B5)/(B6−B5) | Frampton 2013 |
| IRECI | (B7−B4)/(B5/B6) | Frampton 2013 (ESA SNAP spec) |
| MCARI | [(B5−B4) − 0.2(B5−B3)]·(B5/B4) | Daughtry 2000 |
| NDMI | (B8−B11)/(B8+B11) | Gao 1996 |

### 5.3 What the evidence says about chlorophyll indices for crop identification

- Oasis crop mapping with tomato (Remote Sensing 2020, 12(1):158): adding red-edge bands and indices raised OA by **+3.06 %**, and red-edge indices showed good separability of tomato.
- Crop classification from S2 indices (J. Appl. Remote Sens. 2018): **REIP was the top predictor for potato** in RF, SVM and the ensemble. The red-edge region was the most important spectral region.
- GF-6 red-edge study (Sensors 2021): red-edge bands added +2.39 % and red-edge indices +1.63 % OA. Ranking MTCI > NDVIre1 > CIre > NDRE, with small differences.
- Weed vs crop (arXiv 2025): CIre and NDRE were the strongest competitors to broadband NDVI, but declined late in the season.

**Honest conclusion.** Chlorophyll indices are **not crop identifiers on their own**. A field's chlorophyll changes with growth stage, nitrogen and stress as much as with species. Crops are identified by the **temporal trajectory** (phenology: green-up, peak, senescence, double cropping). Red-edge chlorophyll indices add a few points of accuracy, mostly around peak canopy where NDVI saturates. There is one caveat specific to small fields: the red-edge bands are 20 m, so edge mixing is worse. The prototype therefore *measures* the gain for VGreen's crop with a built-in ablation, rather than assuming it:

> NDVI only → broadband → + chlorophyll (red-edge) → + moisture and phenology → AlphaEarth embeddings → all, each scored with **spatially blocked** cross-validation (Random Forest and LightGBM).

### 5.4 Foundation-model embeddings (strong, label-efficient option)

- AlphaEarth embeddings, California crop types: **94.7 % OA** with RF, vs 91.9 % for Landsat + NAIP (USGS 2026).
- Morocco national mapping (arXiv 2611.12681): AlphaEarth + **FTW field boundaries**, 3 classes, **87.17 ± 0.42 %** accuracy. This is the closest published pipeline to ours.
- Indian Punjab rice (arXiv 2507.08605): AlphaEarth + Fourier features gave the best sowing-method F1 of **0.798**.

The prototype extracts the per-field mean AlphaEarth embedding for the season year and includes it in the ablation.

### 5.5 Classification design

- Per-field features: zonal means over **pure pixels only**; cloud-residue despiking; 10-day regular grid; Savitzky–Golay smoothing; phenology (peak, SOS, EOS, length, integral, green-up rate, number of seasons).
- Models: Random Forest (standard S2 crop-mapping baseline, used in the Punjab studies) and LightGBM.
- **Spatial cross-validation.** Whole 1 km blocks are held out. The proposal's validation design requires spatially separated test fields, because random splits inflate accuracy through spatial autocorrelation.
- Before labels exist: **unsupervised clustering** of NDVI/CIre profiles and phenology into crop groups, with k chosen by silhouette. This is for exploration and sample stratification only; acreage is never reported from clusters alone.

## 6. Module 3: acreage with a confidence interval

**Pixel or field counting is biased** whenever omission and commission errors do not cancel. The good-practice method (Olofsson et al. 2013, 2014; the proposal's refs [10, 11]; used nationally by Wagner et al. 2026 for Ukraine) works as follows:

1. **Stratify** the whole cluster by map class. This includes a *non-field* stratum, so target-crop land the delineation missed is still counted.
2. Draw a **stratified random sample of points**. Sample size comes from Cochran/Olofsson eq. 13, with a minimum of 30 points per stratum.
3. **VGreen field staff record the crop** at each point. The sheet gives a Google Maps link and the field id.
4. **Stratified estimator.** p̂·j = Σ W_i n_ij/n_i·, with SE from eq. 10, giving a 95 % CI. User's, producer's and overall accuracy each come with an SE.

**Verification.** `tests/test_estimator.py` reproduces the published worked example of Olofsson et al. (2014) exactly: area 235,086 px ± 68,418 (95 % CI); user's accuracy 0.88/0.73/0.93/0.96; producer's 0.75/0.85/0.93/0.96; overall 0.95.

The dashboard's **precision planner** shows the expected CI width for any sample size before field work starts, so VGreen can choose how many points to visit.

## 7. Supply signal

Yield forecasting is **out of scope** (proposal §2.3). Supply is computed as error-adjusted acres (with CI) × VGreen's yield range per acre.

Timing comes from each field's own observed green-up date (SOS) plus VGreen's emergence-to-harvest duration. Spreading each field's area over its window gives a weekly harvest-availability curve with low, mid and high scenarios.

Background (cited, not built into the code): Punjab sources put turmeric sowing between mid-March and May, with harvest 7–9 months later (Dawn; Pak. J. Agri. Sci. 2017). The tomato calendar varies by variety. The actual calendar must come from VGreen.

## 8. Gemini API / Google AI Studio (supervisor meeting 03)

General vision-language models are not validated for crop-type classification from multispectral time series. They see RGB images, not the red-edge and SWIR bands or the temporal profile, and they give no calibrated accuracy. They are therefore **not used in the measurement pipeline**. A sensible later use is narrative: turning the dashboard's numbers into a plain-language weekly brief for VGreen managers. That is optional and does not affect the acreage figures.

## 9. Decisions only VGreen can make (inputs, not assumptions)

1. Pilot **crop**, **cluster boundary** (polygon) and **season**.
2. **Ground-truth plots.** As a rough guide, at least 30–50 labelled fields per class spread across the cluster, for spatial CV.
3. The **reference sample** visit (point sheet generated by the prototype).
4. **Crop calendar** (emergence-to-harvest days) and **yield range per acre** with its unit (maund = 40 kg).
5. Area unit used by their staff (acre / kanal).

## 10. Data-quality problems found while building the prototype

These are real issues met on real data. Each is now handled automatically and logged.

1. **Wrong reflectance-offset metadata.** Since processing baseline 04.00 (Jan 2022), Sentinel-2 L2A DNs carry a +1000 offset. Earth Search marks items whose offset was already removed with `earthsearch:boa_offset_applied: true`. Over the demo AOI, **4 of 39 scenes** (S2C, Feb–Mar 2025, during S2C commissioning) say `false`, but their pixels are clearly already corrected: red-band 0.5th percentile = 170 DN, while uncorrected data cannot fall below ~1000. Trusting the flag subtracted the offset twice. Red went negative, NDVI reached 1.0, and smoothed field NDVI exceeded 1 exactly at the wheat peak. **Fix:** an asymmetric, physics-based rule (`_offset_applied_empirically`). Reflectance cannot be negative, so if subtracting the offset would make more than 1 % of clear red pixels negative, the offset was already removed. Otherwise the metadata is trusted. A first, symmetric version of the rule ("dark pixels are missing, so the offset must be present") wrongly flipped 3 bare-soil scenes after harvest. Scenes can legitimately lack dark pixels, so only the impossible case is evidence. Every override is logged and stored in `s2_meta.json`. **Lesson:** sanity-check physical ranges (NDVI ≤ 1, reflectance ≥ 0) before trusting any downstream result.
2. **Slow data proxy.** From Pakistan, the `data.source.coop` proxy delivered about **35 KB/s**, versus about **150 KB/s per connection** from the same bucket directly on S3 (`s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/…`). AlphaEarth COGs are band-interleaved with 1024² blocks, so a 64-band window means hundreds of range requests. The prototype reads AlphaEarth and FTW directly from S3, reads bands in parallel, and retries truncated transfers, which GDAL does not retry by itself.
3. **Download volume.** One year of Sentinel-2 over 5 × 5 km is about 1 MB/s-bound. Screening all days with the small SCL band first, then keeping the clearest day per 8-day window, cut the download from 106 clear days to 39 (≈ 6 min) without losing phenology.

## 11. Results on the demo AOI (real data, Mianwali)

See `docs/research/DEMO_RESULTS.md`, generated from the actual run.

## References

1. Kerner, H. et al. (2025). Fields of The World. AAAI 39. https://arxiv.org/abs/2409.16252
2. Fields of The World: A Field Guide for Extracting Agricultural Field Boundaries (2026). https://arxiv.org/abs/2602.08131
3. The first global agricultural field boundary map at 10 m resolution (2026). https://arxiv.org/abs/2605.11055 · data: https://source.coop/ftw/global-data, https://data.source.coop/ftw/global-data-2e/
4. Lavreniuk, M. et al. (2025). Delineate Anything. https://arxiv.org/abs/2504.02534 · DelAnyFlow https://arxiv.org/abs/2511.13417 · v2 (ECCV 2026) https://arxiv.org/abs/2607.19069 · code (AGPL-3.0) https://github.com/Lavreniuk/Delineate-Anything
5. Tripathy, P. et al. (2024). SAM for smallholder field boundaries. https://arxiv.org/abs/2407.01846 · SAM fine-tuning for fields (ICIAP 2025) https://arxiv.org/abs/2506.16318
6. Region-scale monitoring of water-saving rice practices in Punjab, India (2025). https://arxiv.org/abs/2507.08605
7. National-scale crop type mapping in Morocco using AlphaEarth embeddings and the FTW field boundary map (2026). https://arxiv.org/abs/2611.12681
8. Brown, C. et al. (2025). AlphaEarth Foundations. https://arxiv.org/abs/2507.22291 · data https://source.coop/tge-labs/aef · USGS comparative study https://www.usgs.gov/publications/satellite-embeddings-crop-type-classification-a-comparative-examination
9. Tseng, G. et al. (2024). Presto: lightweight pretrained transformers for remote sensing timeseries. https://arxiv.org/abs/2304.14065
10. Watkins, B., van Niekerk, A. (2019). Agricultural field boundary delineation using multi-temporal Sentinel-2 imagery. https://scholar.sun.ac.za/handle/10019.1/107064 · SNIC + Canny (2025) https://arxiv.org/abs/2502.04529
11. Frampton, W. et al. (2013). Evaluating the capabilities of Sentinel-2 for quantitative estimation of biophysical variables in vegetation. ISPRS J. 82. https://eprints.soton.ac.uk/351485
12. Clevers, J., Gitelson, A. (2013). Remote estimation of crop and grass chlorophyll and nitrogen content using red-edge bands on Sentinel-2 and -3. JAG 23.
13. Gitelson, A. et al. (2003). Relationships between leaf chlorophyll content and spectral reflectance. J. Plant Physiol. 160.
14. Dash, J., Curran, P. (2004). The MERIS terrestrial chlorophyll index. IJRS 25.
15. Oasis crop mapping with S1 + S2 and red-edge features (2020). Remote Sensing 12(1):158. https://mdpi.com/2072-4292/12/1/158
16. Crop classification from Sentinel-2-derived vegetation indices using ensemble learning (2018). J. Appl. Remote Sens. 12(2):026019.
17. Crop classification based on red-edge features of GF-6 WFV data (2021). Sensors 21:4328. https://doi.org/10.3390/s21134328
18. Early identification of crop type for smallholder farming systems using deep learning on S2 time series, Punjab (2023). Sensors 23(4):1779. https://doi.org/10.3390/s23041779
19. Feature selection for RF crop classification, LCC Punjab (2024). PFG. https://link.springer.com/article/10.1007/s41064-024-00329-4
20. Olofsson, P. et al. (2013). Making better use of accuracy data … stratified estimation. RSE 129:122–131.
21. Olofsson, P. et al. (2014). Good practices for estimating area and assessing accuracy of land change. RSE 148:42–57.
22. Wagner, J. et al. (2026). Monitoring winter crop areas during wartime. npj Sustainable Agriculture 4:1.
23. Karney, C. (2013). Algorithms for geodesics. J. Geodesy 87.
24. Turmeric sowing/harvest, Punjab: Dawn https://www.dawn.com/news/244673 · Punjab Agriculture Dept. https://agripunjab.punjab.gov.pk/node/9631
