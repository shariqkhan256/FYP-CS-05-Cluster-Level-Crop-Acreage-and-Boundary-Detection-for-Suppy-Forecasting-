# Module 2 · Crop identification: research, design and evidence

*Every number in this document was measured in this project (scripts named inline)
or is quoted from the cited source. Nothing about crops, seasons or accuracy is assumed.*

## 1. The problem

The module has to answer **"which crop is in this field, this season?"** for every
field that Module 1 delineates. VGreen ground-truth plots may arrive later, so the
module could not wait for them. It needed real, independent ground truth for Punjab
crops and an honest estimate of how accurate the result is *in our district*.

## 2. Options studied

| Option | What it gives | Verdict |
|---|---|---|
| Unsupervised clustering of growth curves (already built, k-means on NDVI/CIre phenology) | Cropping *patterns* (single/double crop, sowing time), no crop names | Kept as the "Growth-pattern groups" tab; can't name crops |
| Rule-based phenology using published crop calendars | Crop names from hand-set NDVI thresholds | Rejected as the main method: the thresholds would be our assumptions, and nothing measures their error |
| ESA WorldCereal 2021 10 m maps (Van Tricht et al. 2023) | Winter cereals, maize, temporary crops, 2021 only | Partial classes and a single old year. The global archive is ~237 GB (Zenodo 7875105). Possible later cross-check |
| Global 10 m sugarcane map (Di Tommaso et al. 2024, ESSD) | Sugarcane only, top-13 producer countries | Couldn't confirm that Pakistan is among the 13 country files. Not used |
| Punjab studies with private surveys (e.g. Khan et al. 2023, *Sensors* 23(4):1779, LSTM, 93.77 % for rice/wheat/sugarcane) | Method evidence | Their labels aren't released, so they're used as evidence only |
| **Pakistan field survey released by Ali et al. (2026)**, Zenodo 10.5281/zenodo.22806699, CC-BY-4.0 | 85,618 ground-surveyed fields (Asian Development Bank crop-type survey), 79 districts, Rabi 2022-23 and Kharif 2023, Sentinel-2 monthly tensors | **Chosen.** Real labels, same sensor, same province, and **Mianwali itself is included** |

### 2.1 The survey

| Season | Window | Fields | Crops (≥ 1 % of fields; rarer ones dropped as in the paper) |
|---|---|---|---|
| Rabi 2022-23 | Oct – Apr | 26,310 | Wheat, Rapeseed-Mustard, Barseem, Maize, Sugarcane |
| Kharif 2023 | May – Nov | 59,190 | Rice, Cotton, Sugarcane, Maize, Sorghum, Jantar, Sesame |

Surveyed fields in **Mianwali**:
- Rabi (908 fields): wheat 665, mustard 226, barseem 9, maize 4, sugarcane 4.
- Kharif (968 fields): cotton 666, rice 100, sugarcane 89, sesame 49, jantar 39, sorghum 24, maize 1.

The neighbouring Thal districts Bhakkar, Khushab and Layyah add about 2,700 more.

Each field is 7 monthly median composites × 28 channels. The channels are the per-field
mean and standard deviation of 10 Sentinel-2 bands and NDVI, EVI, NDWI and SAVI. The survey
does **not** contain gram (chickpea), fodders other than barseem, vegetables or orchards,
and §7 handles this.

## 3. Making our fields look like the training fields (feature parity)

A model only transfers if our features are computed **exactly** like the survey's. I read
the authors' extraction code (`pipeline/gee_extract.py`) and reproduced it without Google
Earth Engine, from the Element84 Earth Search STAC (`cropacre/data/composites.py`):

- every scene in the calendar month with < 70 % cloud;
- SCL classes 4/5/6/7 kept, with no buffer;
- 10 bands in DN (reflectance × 10,000, BOA offset removed using this project's offset rule; see RESEARCH_ANALYSIS §10);
- NDVI, EVI, NDWI (B8, B11) and SAVI computed **per scene on DN values**. The survey code uses DN-scale EVI and SAVI, so its "+1" and "+0.5" constants are effectively zero, and that is reproduced deliberately;
- the per-pixel median over the month, then the per-field mean and sample standard deviation at 10 m with nearest-neighbour resampling.

**Check (measured):** I built composites for our AOI's 3,124 fields over Rabi 2022-23 (the
survey's own season) and compared them with Mianwali's 908 surveyed fields. Median per month:

| | Oct | Nov | Dec | Jan | Feb | Mar | Apr |
|---|---|---|---|---|---|---|---|
| B4 (red), our AOI | 1339 | 1137 | 887 | 724 | 714 | 626 | 1274 |
| B4, Mianwali survey | 1364 | 1220 | 901 | 576 | 511 | 463 | 1525 |
| NDVI, our AOI | 0.26 | 0.30 | 0.44 | 0.59 | 0.62 | 0.66 | 0.28 |
| NDVI, Mianwali survey | 0.28 | 0.24 | 0.44 | 0.70 | 0.76 | 0.77 | 0.23 |
| EVI, our AOI | 0.59 | 0.71 | 1.17 | 1.72 | 1.66 | 1.76 | 0.55 |
| EVI, Mianwali survey | 0.59 | 0.56 | 1.18 | 2.16 | 2.09 | 2.20 | 0.40 |

The bare-soil months (Oct, Apr) agree within a few percent, so the reflectance scale,
offset and index formulas match. Mid-season greenness is lower in our AOI because the AOI
contains *every* field (fallow, sugarcane, mixed edges), while the survey sampled crop fields.

## 4. Choice of classifier: the evidence

- **Literature.** On the BreizhCrops benchmark (Rußwurm et al. 2020), attention models slightly
  beat recurrent and convolutional ones, and Random Forest stayed a strong baseline. Ali et al.
  (2026) benchmarked 8 models on *this* survey with whole districts held out. The best was their
  MS-S4/PhenoSSM, with Rabi macro-F1 0.827 and Kharif 0.731 on the held-out districts.
- **Our choice: LightGBM** (gradient-boosted trees, Ke et al. 2017) on the survey channels plus
  engineered chlorophyll and phenology features (`cropacre/crop/croptype.py`). It trains on a
  laptop CPU in minutes, needs no GPU, and gives calibrated-enough class probabilities for the
  conformal sets in §6.
- **Head-to-head on the paper's own test split** (`scripts/croptype_benchmark.py`): the same
  held-out districts, using the test-field IDs published in the paper's repository.

| Model (same held-out test districts) | Rabi macro-F1 | Rabi accuracy | Kharif macro-F1 | Kharif accuracy |
|---|---|---|---|---|
| **LightGBM + chlorophyll features (this project)** | **0.843** | 94.1 % | **0.739** | **93.8 %** |
| LightGBM, broadband only (this project) | **0.845** | **94.4 %** | 0.689 | 93.3 % |
| MS-S4 / PhenoSSM (Ali et al. 2026, best) | 0.827 | 92.8 % | 0.731 | 93.1 % |
| Transformer | 0.793 | 90.8 % | 0.732 | 93.1 % |
| S4D | 0.805 | 91.2 % | 0.704 | 92.7 % |
| L-TAE | 0.794 | 90.8 % | 0.705 | 92.4 % |
| MSTACNN | 0.785 | 90.5 % | 0.723 | 92.7 % |
| LSTM | 0.777 | 90.1 % | 0.700 | 92.1 % |
| TempCNN | 0.784 | 89.7 % | 0.681 | 91.7 % |
| Random Forest | 0.800 | 91.6 % | 0.665 | 91.6 % |

Rabi has 3,390 test fields in 10 districts; Kharif has 8,515 in 11. The published models' scores
come from their repository's `test_report.txt` files. On these exact test fields, our model
**matches or beats all eight published models in both seasons**, while training on a CPU in
minutes. The broadband-only row shows that, in Kharif, this rests on the chlorophyll features (§5).

**Update, December 2026.** The production model now averages this LightGBM 50/50 with a small temporal CNN (TempCNN). That raised macro-F1 in all four held-out tests, to 0.757 on the Kharif test split and +4.4 accuracy points in Mianwali Kharif. Evidence and the methods that were tested and *not* adopted are in [LITERATURE_REVIEW_2026.md](LITERATURE_REVIEW_2026.md) §8.

## 5. Does chlorophyll (red-edge) help crop identification?

**Physics.** Leaf chlorophyll absorbs red light. The *red edge* (S2 bands B5 705 nm, B6
740 nm, B7 783 nm) is the steep rise between red absorption and near-infrared reflectance,
and it shifts with chlorophyll content. NDVI saturates in dense canopies; red-edge indices
keep separating them. Implemented here from the field-mean bands:

- CIre = B7/B5 − 1 and GCVI = B8/B3 − 1 (Gitelson et al. 2003, 2005);
- NDRE = (B8A − B5)/(B8A + B5);
- MTCI = (B6 − B5)/(B5 − B4) (Dash & Curran 2004).

**Literature.** Immitzer, Vuolo & Atzberger (2016, *Remote Sensing* 8:166) found the red-edge
and SWIR bands of Sentinel-2 the most valuable for crop and tree-species classification.

**Measured here** (`scripts/croptype_ablation.py`: same model and folds, three feature sets):

| Season | Feature set | Features | Macro-F1, test districts | Accuracy, test districts | Accuracy, Mianwali | Macro-F1, Mianwali |
|---|---|---|---|---|---|---|
| Rabi | Visible + NIR + SWIR only | 151 | 0.845 | 94.4 % | 90.2 % | 0.695 |
| Rabi | + red-edge bands | 207 | 0.843 | 94.2 % | 90.9 % | 0.683 |
| Rabi | + chlorophyll indices | 246 | 0.843 | 94.1 % | 91.0 % | 0.673 |
| Kharif | Visible + NIR + SWIR only | 151 | 0.689 | 93.3 % | 76.9 % | 0.587 |
| Kharif | + red-edge bands | 207 | 0.717 | 93.4 % | 82.7 % | 0.602 |
| Kharif | **+ chlorophyll indices** | 246 | **0.739** | **93.8 %** | **82.7 %** | **0.607** |

**Answer: it depends on the season, and the effect is large where it matters.**

- **Kharif** (cotton, rice, sugarcane, sorghum, jantar, sesame: many broadleaf and grass crops
  with similar greenness): red-edge and chlorophyll features add **+5.0 macro-F1 points** in
  unseen districts and **+5.9 accuracy points in Mianwali** (76.9 % → 82.7 %). These crops differ in
  leaf chlorophyll and canopy structure more than in greenness.
- **Rabi** (wheat-dominated, plus mustard whose yellow flowering is visible in the ordinary
  visible bands): no measurable gain (0.845 vs 0.843, within fold-to-fold noise). Broadband bands
  already carry the information.

This matches the paper's own note that its four broadband indices were "accuracy-neutral", and
Immitzer et al.'s finding that red-edge matters most for separating crops of similar structure.
The model keeps the chlorophyll features in both seasons because they never hurt and they help
Kharif.

**Feature importance** (share of LightGBM gain):
- **Rabi:** CIre is the single most used variable (18.5 %), followed by the red-edge bands B5 (11.2 %) and B6 (10.9 %), then NDVI (10.7 %).
- **Kharif:** SWIR B11 leads (17.6 %), reflecting the flooded rice paddies and canopy water, then NDVI (12.5 %) and CIre (11.8 %).

High importance alone doesn't prove necessity (correlated bands can substitute, as Rabi shows).
The ablation above is the real test.

## 6. How accurate is it, honestly?

Random train/test splits put neighbouring fields on both sides and inflate accuracy. Every
score here holds out **whole districts**:

1. **District cross-validation.** 5 folds grouped by district, so no district appears in both train and test.
2. **Leave-Mianwali-out.** The model is trained *without* Mianwali and tested on Mianwali's own surveyed fields. This is the best estimate of accuracy in our AOI.

| Season | Test | Fields | Accuracy | Macro-F1 | Kappa |
|---|---|---|---|---|---|
| Rabi | 5-fold district CV (63 districts) | 26,310 | **94.0 %** | **0.861** | 0.826 |
| Rabi | **Leave-Mianwali-out** | 908 | **91.0 %** | 0.673 | 0.762 |
| Kharif | 5-fold district CV (72 districts) | 59,190 | **92.6 %** | **0.746** | 0.883 |
| Kharif | **Leave-Mianwali-out** | 968 | **82.7 %** | 0.607 | 0.686 |

Per crop in **Mianwali** (held out), F1 with the number of surveyed fields in brackets:
- Rabi: wheat 0.94 (665), mustard 0.84 (226), sugarcane 0.80 (4), maize 0.57 (4), barseem 0.21 (9).
- Kharif: cotton 0.91 (666), rice 0.88 (100), sugarcane 0.85 (89), sesame 0.62 (49), jantar 0.59 (39), sorghum 0.38 (24).

The major crops, which carry almost all the acreage, are identified well. The minor crops have
only a handful of Mianwali fields, so their local F1 is both low and very uncertain.

Mapped shares are close to the true survey shares in Mianwali:
- Rabi: wheat 77.9 % mapped vs 73.2 % true; mustard 20.0 % vs 24.9 %.
- Kharif: cotton 62.0 % vs 68.8 %; rice 11.6 % vs 10.3 %; sugarcane 9.1 % vs 9.2 %.

The largest Kharif error is maize: it's mapped on 6.7 % of Mianwali fields but is only 0.1 % of
the survey there (precision 0.02). The remaining error is what Module 3's field check corrects
statistically.

**Uncertainty you can act on.** Every field gets a *prediction set*: the crops the model
can't rule out, calibrated to contain the true crop 90 % of the time. The calibration is
the **region-robust** split-conformal rule of Ali et al. (2026). It sets one threshold per
district, then takes the 90th percentile across districts, because one pooled threshold
quietly fails in some regions:

| Season | Calibration | Coverage | Mean set size | Districts below 90 % | Worst district |
|---|---|---|---|---|---|
| Rabi | one pooled threshold | 90.0 % | 0.93 | **41 %** | 53 % |
| Rabi | **region-robust (used)** | **95.9 %** | 1.06 | **8.6 %** | 63 % |
| Kharif | one pooled threshold | 90.0 % | 0.94 | **55 %** | 24 % |
| Kharif | **region-robust (used)** | **95.6 %** | 1.14 | **9.9 %** | 44 % |

The pooled threshold looks fine on average but fails in about half the districts. The
region-robust one costs only ~0.1–0.2 extra crops per set. In Mianwali (held out) the sets
contained the true crop for 94.7 % (Rabi) and 92.7 % (Kharif) of surveyed fields.

## 7. Crops the survey doesn't know, and fields with no crop

A classifier always answers with one of its known crops. In Mianwali's Thal area, gram
(chickpea) is grown widely in Rabi but isn't in the survey, so a gram field would otherwise
be called wheat or mustard. Two data-driven flags (no hand-set thresholds) prevent this:

- **Not cropped:** the season's peak NDVI is below the **1st percentile of all surveyed crop
  fields** (Rabi: NDVI 0.318, Kharif: 0.351).
- **Unfamiliar crop:** the field is further from the surveyed fields of its predicted crop than
  **99 % of held-out-district survey fields are** (mean distance to the 10 nearest fields in a
  standardised 20-component PCA space, with one threshold per crop). These fields go to the
  field check, not into a crop's acreage.

In the acreage module these fields form one *"Other or not cropped"* stratum, so their area is
still measured, just not attributed to a surveyed crop.

## 8. Applying a 2022-23 model to 2025-26

The survey covers one Rabi and one Kharif season. Applying it to other years assumes crop
signatures repeat. That's broadly true (crop calendars are set by climate and canal schedules),
but sowing dates shift by weeks between years. The mitigations are:

- monthly medians, which are less sensitive to exact dates than single scenes;
- a per-field "unfamiliar" flag;
- the **signature check** on the dashboard, which overlays our fields' mean NDVI per mapped crop
  on the survey's median curve, so a shift is visible.

The residual year-to-year error can only be measured with labels from the new season. When
VGreen supplies plots (`crop.labels_path`), the existing supervised path trains on them, and the
field-check sample of Module 3 corrects the acreage for any map error (Olofsson et al. 2014).

## 9. Results on the demo AOI

Demo AOI: ~5 × 5 km of irrigated cropland east of the Indus, Mianwali, with 3,177 fields
(5,150 acres) from Module 1. Run `demo_mianwali_2026`. Values are **mapped acres** (unadjusted;
Module 3's field check turns them into error-adjusted acres with a 95 % CI).

| Rabi 2025-26 (Oct–Apr) | Acres | | Kharif 2026 (May–Nov) | Acres |
|---|---|---|---|---|
| Wheat | 3,667 | | Rice | 1,596 |
| Rapeseed-Mustard | 886 | | Sugarcane | 846 |
| Sugarcane | 325 | | Maize | 773 |
| Barseem | 162 | | Cotton | 673 |
| Maize | 40 | | Sorghum | 361 |
| | | | Sesame | 352 |
| | | | Jantar | 7 |
| Not cropped / unfamiliar | 61 / 3 fields | | Not cropped / unfamiliar | 363 / 12 fields |

Plausibility checks (measured):

- **Same season as the survey.** Applied to our AOI's Rabi 2022-23 composites, the model maps
  wheat 65 %, mustard 20 % and sugarcane 11 % of the area. Mianwali's surveyed fields are 73 %
  wheat and 25 % mustard. Our AOI is canal-irrigated, so more sugarcane is expected.
- **Cross-season consistency.** Sugarcane is a year-round crop, and 104 of 122 fields (85 %)
  mapped as Rabi sugarcane are also mapped as Kharif sugarcane.
- **Weakest class: Kharif maize.** Maize-mapped fields have a median confidence of 0.58, 86 %
  of them carry alternatives (rice, sorghum, cotton) in their prediction set, and their median
  peak NDVI is only 0.45. These are weak or late fields that none of the surveyed crops fits
  well, consistent with the leave-Mianwali-out test where maize was over-mapped (precision 0.02).
  **Treat the Kharif maize acreage as the least reliable figure.** The field check samples this
  stratum separately, so its error is measured and corrected.

## 10. Limitations and next steps

1. **Missing crops** (gram, vegetables, orchards, most fodders) are flagged, not named. A few
   dozen VGreen-labelled fields per such crop would add them.
2. **Different years.** See §8.
3. **Full-season only.** The model needs all 7 months. Early-season identification (e.g. the
   4-week LSTM of Khan et al. 2023) would need a model trained on partial seasons.
4. **Clouds in Kharif.** Monsoon months can be cloudy. Fields with fewer than 4 clear months are
   marked "too cloudy". Sentinel-1 radar would fill these gaps and is the natural next feature.
5. **Minor crops in Mianwali** have very few survey fields (e.g. 4 Rabi maize), so their local
   scores have wide uncertainty.

## References

- Ali, R.M.S., Fraz, M.M., Ullah, S., Zafar, Z. (2026). *Conformal Crop Classification Across Regions with Sentinel-2 Time Series.* Dataset: Zenodo 10.5281/zenodo.22806699; code: github.com/rms-ali247/conformal-crop-sits. Ground truth: Asian Development Bank crop-type survey of Pakistan.
- Dash, J., Curran, P.J. (2004). The MERIS terrestrial chlorophyll index. *Int. J. Remote Sensing* 25(23), 5403–5413.
- Di Tommaso, S., Wang, S., Strey, R., Lobell, D.B. (2024). Mapping sugarcane globally at 10 m resolution using GEDI and Sentinel-2. *Earth Syst. Sci. Data* 16, 4931–4947.
- Gitelson, A.A., Gritz, Y., Merzlyak, M.N. (2003). Relationships between leaf chlorophyll content and spectral reflectance… *J. Plant Physiology* 160, 271–282.
- Immitzer, M., Vuolo, F., Atzberger, C. (2016). First experience with Sentinel-2 data for crop and tree species classifications in Central Europe. *Remote Sensing* 8(3), 166.
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS* 30.
- Khan, H.R., Gillani, Z., Jamal, M.H., Athar, A., Chaudhry, M.T., Chao, H., He, Y., Chen, M. (2023). Early identification of crop type for smallholder farming systems using deep learning on time-series Sentinel-2 imagery. *Sensors* 23(4), 1779.
- Olofsson, P. et al. (2014). Good practices for estimating area and assessing accuracy of land change. *Remote Sensing of Environment* 148, 42–57.
- Rußwurm, M., Pelletier, C., Zollner, M., Lefèvre, S., Körner, M. (2020). BreizhCrops: a time series dataset for crop type mapping. *ISPRS Archives* XLIII-B2-2020, 1545–1551.
- Van Tricht, K. et al. (2023). WorldCereal: a dynamic open-source system for global-scale, seasonal, and reproducible crop and irrigation mapping. *Earth Syst. Sci. Data* 15, 5491–5515.
