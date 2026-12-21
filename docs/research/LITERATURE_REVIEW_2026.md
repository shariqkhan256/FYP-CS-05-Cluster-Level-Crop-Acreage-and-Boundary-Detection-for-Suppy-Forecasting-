# Literature review 2022–2026: what to adopt next, and what we tested

FYP CS-05 · December 2026. This review covers six questions the prototype has not yet settled:

1. Field boundaries for smallholder farms with few or no labels.
2. Crop-type mapping in Pakistan and India, and few-shot or transfer methods for crops and regions the model has not seen.
3. Sentinel-1 + Sentinel-2 fusion for the cloudy Kharif season.
4. Early-season crop classification.
5. Cross-region and cross-year transfer.
6. Yield and harvest-date forecasting from Sentinel-2.

It builds on [RESEARCH_ANALYSIS.md](RESEARCH_ANALYSIS.md) (data, boundaries, indices) and
[CROP_IDENTIFICATION.md](CROP_IDENTIFICATION.md) (crop-type model and its evaluation), and does not repeat them.

**How to read the numbers.** Figures for other papers are the authors' own, taken from their abstracts or
papers. They come from different regions, crops and metrics, so they are *not* comparable with each other or
with ours. Only the figures marked **measured here** were produced on our data, with our tests.

**What "fits" means here.** The prototype runs on one laptop: CPU only, 8 GB of memory, and an internet link
that is often slow to servers abroad (see §8.4). The crop-type training data is the ADB survey of Pakistan
([Ali et al. 2026](#ref-ali2026)): monthly Sentinel-2 composites, 7 months × 28 channels per field, for one
Rabi and one Kharif season. It has **no field geometry or coordinates and no Sentinel-1**. So any method that
needs radar for the training fields, embeddings at their locations, or more than one year of labels can't be
trained on it as it stands.

---

## 1. Ranked list: what to adopt

Ranked by expected gain for VGreen against effort and risk on our hardware. "Status" says what was done in this round.

| # | Idea | Why | Expected gain | Effort | Status |
|---|---|---|---|---|---|
| 1 | **Ensemble LightGBM with a small temporal CNN** (TempCNN, [Pelletier et al. 2019](#ref-pelletier2019)) | The paper's deep models score about as high as our trees on Kharif (0.73 vs 0.74 macro-F1) but are a different kind of model, so their errors differ. Averaging is standard and low-risk. | **Measured here:** macro-F1 +0.2 to +5.7 points in all four tests; Mianwali accuracy +2.2 (Rabi) and +4.4 (Kharif) points | Low: CPU, minutes | **Adopted** (§8.3) |
| 2 | **Adapt to the target area with its own unlabelled fields** (class-balanced self-training, [Zou et al. 2018](#ref-zou2018); TimeMatch, [Nyborg et al. 2022](#ref-nyborg2022)) | The model is trained on other districts. The AOI's fields are always available unlabelled. | Literature: large gains (TimeMatch +11 F1 points across 5 European region pairs). Here: mixed (§8.2) | Low | **Tested, not adopted** |
| 3 | **Correct for the area's crop mix** (label-shift EM, [Saerens et al. 2002](#ref-saerens2002); with calibration, [Alexandari et al. 2020](#ref-alexandari2020); for crop maps, [Kluger et al. 2021](#ref-kluger2021)) | Every district grows a different mix (Mianwali Kharif is mostly cotton; the survey is 55 % rice). | Literature: 22 % fewer misclassifications on average in France (prior + feature shift). Here: unreliable (§8.2) | Very low | **Tested, not adopted** |
| 4 | **Collect 100–300 labelled fields in the VGreen cluster** and fine-tune on them | In the transfer studies reviewed ([Wang et al. 2022](#ref-wang2022); [Reuss et al. 2025](#ref-reuss2025)), a few local labels plus fine-tuning work better than methods with none, and our own unsupervised tests (§8.2) were mixed. It also gives the first honest test of the boundaries. | Likely the largest; not measurable until labels exist | Field work (VGreen) | Recommended |
| 5 | **Sentinel-1 radar for Kharif** | Monsoon cloud removes optical images. Fusion gains of about 3 F-score points over Sentinel-2 alone ([Ofori-Ampofo et al. 2021](#ref-ofori2021)). | Our estimate: +2–5 points in cloudy months | High: needs field locations for training (not in the survey), and downloads | Later, with VGreen labels |
| 6 | **Early-season prediction** (models trained on the first 2–4 months) | VGreen needs supply estimates before harvest. A Punjab study reports 93.8 % within weeks of sowing ([Khan et al. 2023](#ref-khan2023)). | New capability | Medium | Recommended next |
| 7 | **Better boundaries:** FTW PRUE model (CC-BY weights) or Delineate Anything v2 (AGPL-3.0) | Ours are training-free and need calibration. | PRUE: 76 % IoU on the FTW benchmark ([PRUE 2026](#ref-prue2026)) | Medium: GPU or a slow CPU run, plus about 50 digitised fields to test | Recommended after labels |
| 8 | **Foundation-model embeddings** (AlphaEarth, Presto, Galileo) for crop type | Strong with few labels ([Brown et al. 2025](#ref-brown2025); [Butsko et al. 2025](#ref-butsko2025)). | +0.03–0.09 macro-F1 (WorldCereal) | Needs field locations for training: blocked on the survey | With VGreen labels |
| 9 | **Harvest window from our own phenology**, yield only with VGreen data | Harvest detection is mature (RMSE 3–16 days); yield without ground data is weak in South Asia. | Supply timing | Low (harvest), high (yield) | Recommended |

---

## 2. Field boundaries with few or no labels

| Paper | What it does | Results (authors') | Code / data, licence | Fit for us |
|---|---|---|---|---|
| **Fields of The World** (FTW), [Kerner et al. 2025](#ref-kerner2025) (AAAI) | Benchmark: 70,462 Sentinel-2 samples, 24 countries, 1.6 M field polygons; U-Net baselines | Models trained on FTW generalise better to held-out countries than ones trained on less diverse data | Code MIT; **weights in a commercial (CC-BY) and a non-commercial set**; global prediction layer CC-BY | **Already used:** we take FTW's CC-BY global boundary-probability layer as one input (`cropacre/data/external.py`). Pakistan isn't one of the 24 countries. |
| **PRUE**, [Microsoft Research 2026](#ref-prue2026) | U-Net recipe for field boundaries at scale | **76 % IoU, 47 % object-F1 on FTW**, about 6 and 9 points over the previous baseline; reported best of 18 models | A CC-BY checkpoint (trained without non-commercial countries) is listed | Good: CC-BY suits VGreen. 10 m Sentinel-2 input matches ours. Inference is feasible on CPU for small areas. |
| **Delineate Anything** v1/v2, [Lavreniuk et al. 2025](#ref-lavreniuk2025) | Field boundaries as *instance* segmentation (YOLOv11), on FBIS-22M (22.9 M fields, 0.25–10 m) | Twice the mAP of SAM2 and 400× faster; DelAnyFlow mapped all of Ukraine from Sentinel-2 in under 6 h | Code, weights and data public; **AGPL-3.0** (weights inherit it in derived models) | Accurate, but AGPL obliges VGreen to publish any service built on it. Needs a GPU for speed. Already noted in RESEARCH_ANALYSIS §4. |
| [Wang, Waldner & Lobell 2022](#ref-wang2022) | Transfer learning (pretrain France, fine-tune India) + weak supervision (partly labelled images) | Median IoU **0.86** in India with 1.5 m SPOT; **5–10× fewer labels**; with 4.8 m imagery, IoU > 0.8 only for fields > 1 ha | 10,000 Indian field labels and the model released | The recipe for our upgrade path: fine-tune on a few hundred partly labelled Mianwali fields. Their result also warns that **10 m Sentinel-2 is coarse for sub-hectare fields**. |
| SAM zero-shot, [Tripathy et al. 2024](#ref-tripathy2024); fabSAM 2025 | Segment Anything on smallholder fields, no training | About **58 %** of fields found (Bihar, 2 m SkySat); multi-date input helps; tends to over-segment. Prompted or fine-tuned SAM: +15–24 % mIoU | SAM Apache-2.0 | Needs 2–3 m imagery and a GPU. Not a fit for 10 m Sentinel-2 on CPU. |

**Takeaway.** No method removes the need for some local labels: transfer + weak supervision cuts how many are
needed (5–10×) but doesn't remove them. Our training-free watershed + FTW approach is a reasonable
zero-label start. The next step is **50–100 fields digitised in the VGreen cluster** (the existing
`cropacre.boundary.calibrate` takes them), then test PRUE's CC-BY weights against our method on those fields.

---

## 3. Crop-type mapping in Pakistan and India; unseen crops

| Paper | What it does | Results (authors') | Code / data, licence | Fit for us |
|---|---|---|---|---|
| [Ali et al. 2026](#ref-ali2026) | ADB survey (85,618 fields, 79 districts), 8 deep and tree models, region-robust conformal prediction | Best Rabi macro-F1 0.827 (MS-S4), Kharif 0.732 (Transformer), on held-out districts | Data CC-BY-4.0 (Zenodo); code public | **Our training data.** Our LightGBM matches or beats all 8 models on the same test fields (CROP_IDENTIFICATION §4). |
| [Khan et al. 2023](#ref-khan2023) (Sensors) | Deep learning on Sentinel-2 series, Punjab districts | **93.77 %** for rice, wheat and sugarcane within the first four weeks after sowing | Not checked | Shows early identification is possible in Punjab (§5). |
| Paddy mapping, southern Punjab, [Sci. Reports 2022](#ref-scirep2022) | Sensor comparison for rice | Overall accuracy: Sentinel-2 96 %, Landsat-8 91.7 %, MODIS 82.6 %; area close to official statistics | Open access | Confirms Sentinel-2 at 10 m is enough for Punjab paddy. |
| Cotton, Sindh (ISPRS 2026) | Cotton mapping with ADB ground-truth labels | Not read in full | Not checked | Same ground-truth source. Worth reading if VGreen's crop is cotton. |
| **Few-shot benchmark** EuroCropsML, [Reuss et al. 2025](#ref-reuss2025) | Transfer learning vs meta-learning (MAML, ANIL, TIML) for crops with few labels | Meta-learning did **not** beat plain transfer learning, and needs more compute. A follow-up finds transfer learning equal or better under realistic class imbalance. | Dataset and code public | For new crops (gram, fodder, vegetables, which the survey lacks): **fine-tune on a few labelled VGreen fields** rather than meta-learn. Until then the model's "unfamiliar" flag handles them (CROP_IDENTIFICATION §7). |
| WorldCereal + Presto, [Butsko et al. 2025](#ref-butsko2025); Presto, [Tseng et al. 2023](#ref-tseng2023) | Fine-tuning a small pretrained time-series transformer (< 1 M parameters) for operational crop maps | Fine-tuned Presto beat a CatBoost baseline (e.g. Austria macro-F1 0.519 → 0.605); an extra self-supervised round added nothing | Presto code public (licence not confirmed here) | Runs on CPU. But it needs pixel time series in Presto's own input format (Sentinel-1, Sentinel-2, weather, elevation) at known locations: **the survey has no locations**. Use once VGreen fields arrive. |
| Galileo, [Tseng et al. 2025](#ref-tseng2025) (ICML) | Multimodal pretrained model (optical, SAR, elevation, weather) | One model beats specialist models on 11 benchmarks | Public | Same limitation as Presto. Heavier. |
| AlphaEarth Foundations, [Brown et al. 2025](#ref-brown2025); USGS evaluation 2026 | Precomputed 64-d yearly embeddings at 10 m | About 24 % lower error than the next-best method on sparse-label tasks; 94.7 % agreement with California's crop map using embeddings alone | Embeddings free (Earth Engine / source.coop) | **Already read by our pipeline** for the growth-pattern groups. For crop *type* it needs labels at locations: VGreen labels. |

---

## 4. Sentinel-1 + Sentinel-2 fusion for Kharif

| Paper | Results (authors') | Fit for us |
|---|---|---|
| [Ofori-Ampofo, Pelletier & Lang 2021](#ref-ofori2021) (France), comparing input-, layer- and decision-level fusion | Input-level fusion beat Sentinel-2 alone by **3** and Sentinel-1 alone by **9** F-score points. Fusion matters most early in the season and under heavy cloud. | The clearest controlled number. |
| Fusion for early mapping on Earth Engine (heterogeneous, fragmented region) | Overall accuracy **95.0 %** fused. Red-edge and SWIR bands added only about 1.7 %. | Similar fragmented farmland. |
| Southern India thesis (PSE-TAE) | Fusion 94–95 %; Sentinel-1 alone was the weakest | Fusion helps; radar alone doesn't replace optical. |
| Kharif SAR, India (ISPRS 2026) | Notes that monsoon cloud and moisture "severely restrict" optical imagery | Our motivation. |
| Pan-India farm-level crop maps (2025 preprint) | Sentinel-1 + Sentinel-2 with national farm boundaries, in-season | Shows the approach works at national scale. |
| Microsoft Research, Indian Punjab rice, 2024 | Sentinel-1 + Sentinel-2 over about 3 M plots to map direct-seeded rice | Rice management, next door. |

**Why not now.** The survey has Sentinel-2 only and no field locations, so a fused model can't be trained on it.
Sentinel-1 would also mean about 1 GB more download per area over a link that is currently slow (§8.4).
The prototype already flags months that are too cloudy. **Adopt Sentinel-1 once VGreen labelled fields
exist**, starting with rice (flooded paddies have a distinctive low radar backscatter).

---

## 5. Early-season classification

| Paper | Results (authors') | Code | Fit |
|---|---|---|---|
| ELECTS, [Rußwurm et al. 2023](#ref-russwurm2023) (ISPRS J.) | A model that also decides *when* it has seen enough; state-of-the-art accuracy on four datasets (Europe, Africa) while using less data | github.com/marccoru/elects | The idea fits; the code is a PyTorch LSTM. |
| [Khan et al. 2023](#ref-khan2023) | Punjab staples at 93.77 % within four weeks of sowing | Not checked | Directly relevant. |
| Kondmann et al. 2022 (ICLR workshop) | Daily revisits help early classification but are "no silver bullet" | Not checked | Sentinel-2's 5-day revisit is fine. |

**How we would do it.** The survey tensor is monthly, so train one LightGBM per cut-off (first 2, 3, 4 … months) and
report accuracy against lead time with the same district hold-out. This is a few hours of work and gives VGreen a
"how early can we trust it" curve. It's a new feature rather than an accuracy gain, so it's left out of this round.

---

## 6. Cross-region and cross-year transfer

| Paper | What it does | Results (authors') | Code | Fit |
|---|---|---|---|---|
| **TimeMatch**, [Nyborg et al. 2022](#ref-nyborg2022) (ISPRS J.) | Estimates the target region's phenology shift, then self-trains on shifted target data | **+11 F1 points** on average over 5 European adaptation pairs | github.com/jnyborg/timematch | The shift idea needs finer than monthly time steps: one survey month is a large shift. Tested a half-month version and self-training (§8.2). |
| STDAN (2022), CSTN, PLCM (2025) | Self-training with adversarial or contrastive alignment | PLCM: Macro-F1 on hard classes 65.5 → 96.6 % (US 2022 → Xinjiang 2024) | Varies | Deep-network methods; the core is pseudo-labelling, which we tested. |
| [Kluger, Wang & Lobell 2021](#ref-kluger2021) (RSE) | Corrects a classifier for the target region's crop mix (prior shift) and a mean feature shift | **2.8–42.2 % fewer misclassifications** (mean 21.9 %) across 11 French departments; 6.6–42.7 % in Kenya | R code on Zenodo | Uses official crop statistics. Pakistan has district statistics (Crop Reporting Service), but not yet in our data. We tested the version that estimates the mix from the image itself (EM). |
| [Alexandari et al. 2020](#ref-alexandari2020) (ICML) | EM label-shift correction with bias-corrected calibration (BCTS) | "Hard to beat" across benchmarks | Public | Tested (§8.2). |
| T3S (2025) | Temperature-informed sampling for **cross-year** generalisation (Switzerland, multi-year) | Better cross-season generalisation | arXiv | Needs several labelled years; the survey has one. |
| Transfer-learning review (2025) | Spatial, temporal and sensor transfer | Transfer matched to the size of the shift is viable | n/a | Supports few local labels plus fine-tuning. |

**Cross-year in our pipeline.** The survey is 2022-23. The pipeline applies it to 2025-26 and checks
feature parity (CROP_IDENTIFICATION §8). Self-training and label-shift correction are also the standard tools
for a new *year* with no labels, so §8.2's results apply to both kinds of shift.

---

## 7. Yield and harvest-date forecasting

| Paper | Results (authors') | Fit |
|---|---|---|
| Harvest maps, Castilla y León 2021–23 (Agriculture 2025) | Sentinel-2 harvest dates: RMSE **9.5–16.1 days**; 90.5 % within 10 days | Detection after the fact; method transfers. |
| VeRCYe, Australia (Sentinel-2 + PlanetScope) | Harvest dates RMSE **2.7 days** (27 wheat fields, 3 seasons) | Needs daily Planet imagery (commercial). |
| Serbia, Sentinel-1 LSTM | Harvest date MAE **6.8 days**, R² 0.72 | Radar route. |
| SCYM, [Lobell et al. 2015](#ref-lobell2015) and follow-ups | Yield from crop-model simulations + imagery, no ground calibration; Kenya district level about 50 % of variance explained; **India wheat: failed to track year-to-year changes** | Weak where we need it. |
| Punjab (Pakistan) yield preprints 2025–26 | Sentinel-2 NDVI + CHIRPS rain + ERA5 temperature, ElasticNet; another warns that **random validation hides** the true error | Preprints, not peer-reviewed. Confirms the need for district or year hold-outs. |

**Recommendation.** Our phenology features already give start, peak and end of season per field. Turning the
end-of-season date into a **harvest window** (with VGreen's emergence-to-harvest days as the prior) is low effort
and matches the 1–2 week accuracy the literature reports. **Yield should wait for VGreen yield records**: no
label-free method tracks year-to-year yield changes reliably in South Asia.

---

## 8. Experiments run here

All on the existing tests of `scripts/croptype_evaluate.py`: the paper's held-out districts (Rabi 3,390 fields
in 10 districts; Kharif 8,515 in 11) and **leave-Mianwali-out** (908 / 968 fields). Same features and
LightGBM settings as the production model. "Share error" is the total-variation distance between true and
mapped crop shares (half the sum of absolute differences), which is what acreage depends on.

### 8.1 Baseline (current model)

| Season | Test | Accuracy | Macro-F1 | Share error |
|---|---|---|---|---|
| Rabi | Test districts | 94.07 % | 0.843 | 0.010 |
| Rabi | Mianwali | 90.97 % | 0.673 | 0.050 |
| Kharif | Test districts | 93.83 % | 0.739 | 0.015 |
| Kharif | Mianwali | 82.75 % | 0.607 | 0.095 |

### 8.2 Adapting to the target area (not adopted)

Each method uses only the *unlabelled* fields of the area being tested, as the pipeline would with its own AOI.
Pseudo-labelled fields get half weight. EM is run per district, since each district has its own crop mix.

**Macro-F1** (change from baseline in brackets; ▲ better, ▼ worse):

| Method | Rabi, test districts | Rabi, Mianwali | Kharif, test districts | Kharif, Mianwali |
|---|---|---|---|---|
| Baseline | 0.843 | 0.673 | 0.739 | 0.607 |
| Label-shift EM (Saerens) | 0.823 ▼2.0 | 0.630 ▼4.3 | 0.700 ▼3.8 | 0.586 ▼2.1 |
| Calibration only (BCTS) | 0.845 ▲0.2 | 0.703 ▲3.1 | 0.733 ▼0.6 | 0.610 ▲0.4 |
| BCTS + EM (Alexandari) | 0.807 ▼3.6 | 0.653 ▼2.0 | 0.686 ▼5.2 | 0.530 ▼7.7 |
| Self-training, p ≥ 0.9 | 0.833 ▼1.0 | 0.659 ▼1.4 | 0.710 ▼2.9 | 0.616 ▲0.9 |
| Class-balanced self-training (Zou) | 0.847 ▲0.5 | 0.709 ▲3.6 | 0.727 ▼1.2 | 0.608 ▲0.2 |
| Half-month phenology-shift augmentation | 0.843 ±0.0 | 0.648 ▼2.5 | 0.724 ▼1.5 | 0.608 ▲0.1 |

**Accuracy and crop-share error** (the share error drives acreage):

| Method | Rabi test: acc. / share err. | Rabi Mianwali | Kharif test | Kharif Mianwali |
|---|---|---|---|---|
| Baseline | 94.1 % / 0.010 | 91.0 % / 0.050 | 93.8 % / 0.015 | 82.7 % / 0.095 |
| Label-shift EM | 93.5 % / 0.022 | 91.1 % / 0.061 | 93.4 % / 0.018 | **87.7 % / 0.055** |
| BCTS + EM | 91.6 % / 0.035 | **94.1 % / 0.012** | 92.3 % / 0.026 | 83.5 % / 0.105 |
| Self-training, p ≥ 0.9 | 93.8 % / 0.014 | 91.6 % / 0.056 | 93.5 % / 0.019 | **87.0 % / 0.050** |
| Class-balanced self-training | 94.2 % / 0.012 | 92.3 % / 0.045 | 93.8 % / 0.016 | 82.1 % / 0.104 |
| Phenology-shift augmentation | 94.2 % / 0.009 | 92.0 % / 0.037 | 93.8 % / 0.013 | 82.8 % / 0.114 |

**Verdict: none adopted.** Each method wins somewhere and loses somewhere else, and none improves macro-F1 in
both seasons on both tests. The rule for this round was "keep only if results improve", and we can't tell in
advance which areas a method will help. The pattern is still informative:

- **EM is unstable.** It can fix Mianwali's crop shares dramatically (Rabi share error 0.050 → 0.012 with
  calibration; Kharif accuracy 82.7 → 87.7 % without). But on the test districts it always hurts, and
  calibration helps in one season and hurts in the other. EM assumes each crop *looks the same* in every district
  and only the mix changes. Sowing dates, varieties and irrigation differ between districts, so that assumption
  fails, as [Kluger et al. 2021](#ref-kluger2021) also noted when they added a feature-shift correction.
- **Self-training mostly helps where the model is already confident.** Class-balanced selection fixes the
  plain version's bias towards wheat and rice (Rabi gains), but in Kharif it pseudo-labels sorghum and
  jantar fields that are wrong, and learns from them.
- **Monthly composites are too coarse for TimeMatch-style shifts.** Half a month barely changes anything,
  and a whole month is larger than the real north–south phenology gap.

With **official district crop statistics** (Crop Reporting Service) instead of EM's own estimate, the
prior-shift correction becomes [Kluger et al. 2021](#ref-kluger2021)'s supervised version. That is worth
trying once VGreen confirms the target district and season.

### 8.3 LightGBM + TempCNN ensemble

A TempCNN ([Pelletier et al. 2019](#ref-pelletier2019)) is trained on the raw monthly tensor: log-scaled and
standardised per channel, three 64-filter convolutions, one 128-unit dense layer, dropout 0.3, AdamW with a
one-cycle schedule. It uses the same square-root class weights as LightGBM. Two networks (seeds 0 and 1) are
averaged, then the result is averaged 50/50 with LightGBM's probabilities. The 0.5 weight is a plain average,
chosen before testing; only 0.3 and 0.5 were tried. Settings: 15 epochs, batch 1,024, about 1–3 minutes per
network on the laptop CPU. "Before" and "after" rows come from `scripts/croptype_evaluate.py` with the committed
code (`data_cache/models/ensemble_<season>.csv`); the TempCNN-alone rows come from the experiment run.

| Test | Model | Accuracy | Macro-F1 | Share error |
|---|---|---|---|---|
| Rabi, test districts | LightGBM (before) | 94.07 % | 0.843 | 0.010 |
| | TempCNN alone | 92.45 % | 0.823 | 0.038 |
| | **Ensemble (after)** | 93.95 % ▼0.1 | **0.845** ▲0.2 | 0.014 ▼ |
| Rabi, Mianwali | LightGBM (before) | 90.97 % | 0.673 | 0.050 |
| | TempCNN alone | 93.61 % | 0.728 | 0.013 |
| | **Ensemble (after)** | **93.17 %** ▲2.2 | **0.709** ▲3.7 | **0.022** ▲ |
| Kharif, test districts | LightGBM (before) | 93.83 % | 0.739 | 0.015 |
| | TempCNN alone | 93.65 % | 0.736 | 0.018 |
| | **Ensemble (after)** | **94.27 %** ▲0.4 | **0.757** ▲1.9 | **0.013** ▲ |
| Kharif, Mianwali | LightGBM (before) | 82.75 % | 0.607 | 0.095 |
| | TempCNN alone | 88.53 % | 0.682 | 0.080 |
| | **Ensemble (after)** | **87.19 %** ▲4.4 | **0.664** ▲5.7 | **0.072** ▲ |

With 3 networks and 25 epochs (Rabi only; Kharif was stopped because the laptop was on battery), the blend
gave Rabi test-district macro-F1 0.851 and Mianwali 0.719: the same picture.

**Verdict: adopted.** Macro-F1 rises in all four tests, most where it matters: in Mianwali, our AOI's own
district, accuracy is +2.2 points in Rabi and +4.4 points in Kharif. The Kharif ensemble (0.757) is now above every
published model on the paper's test split (best 0.732). The one regression is small: on the Rabi test districts
accuracy is −0.1 points and the share error 0.010 → 0.014.

**A third, independent check.** Training the production model through the pipeline (`train_season`) repeats
the 5-fold district cross-validation over all 63 Rabi districts. Macro-F1 rises from 0.861 to **0.868** and accuracy
from 94.0 % to 94.2 %. Region-robust confidence sets cover 96.2 % of fields (target ≥ 90 %) with 1.05 crops per
set on average. The Kharif cross-validation (about an hour of training) runs the first time the pipeline needs
that model.

**Why it works.** LightGBM sees hand-made summaries (indices, peaks, month-to-month changes). The CNN
learns its own temporal patterns from the raw bands. Their mistakes overlap less than either model's mistakes
with itself, so averaging cancels some of them. The CNN alone is weaker on unseen districts in Rabi but stronger
in Mianwali. That is another reason to average rather than switch: we can't know in advance which kind of area
VGreen will pick.

**Cost.** First-time model training goes from about 5 minutes to about **30 minutes (Rabi) and about an hour
(Kharif)** on this laptop, because the conformal calibration trains the pair once per district fold (5 folds +
leave-Mianwali-out + final model). The result is cached, so later runs are unaffected. It adds
PyTorch (CPU build, about 200 MB) as an optional dependency: without it the pipeline logs that it's using LightGBM
alone and carries on.

### 8.4 A practical finding: the image link

During this work, downloads from the Sentinel-2 archive (AWS us-west-2) ran at **9–17 KB/s**, while a server in
Pakistan gave 775 KB/s. The Microsoft (Azure) copy and other servers abroad were as slow, so this is the route
abroad, not one provider. The pipeline needs a few MB per date for a small area. Methods that need *more*
downloads (Sentinel-1, longer series, weather) carry a real operational cost here, which lowers their rank above.

---

## References

- <a id="ref-alexandari2020"></a>Alexandari, A., Kundaje, A., Shrikumar, A. (2020). Maximum likelihood with bias-corrected calibration is hard-to-beat at label shift adaptation. *ICML 2020*. https://arxiv.org/abs/1901.06852
- <a id="ref-ali2026"></a>Ali, R.M.S., Fraz, M.M., Ullah, S., Zafar, Z. (2026). Conformal crop classification across regions with Sentinel-2 time series. Data: Zenodo 10.5281/zenodo.22806699 (CC-BY-4.0); code: github.com/rms-ali247/conformal-crop-sits
- <a id="ref-brown2025"></a>Brown, C.F. et al. (2025). AlphaEarth Foundations: an embedding field model for accurate and efficient global mapping from sparse label data. https://arxiv.org/abs/2507.22291
- <a id="ref-butsko2025"></a>Butsko, C., Van Tricht, K., Tseng, G., Kerner, H. et al. (2025). Deploying geospatial foundation models in the real world: lessons from WorldCereal. *PMLR* 292 (ICML TerraBytes workshop). https://arxiv.org/abs/2508.00858
- <a id="ref-kerner2025"></a>Kerner, H. et al. (2025). Fields of The World: a machine learning benchmark dataset for global agricultural field boundary segmentation. *AAAI 2025*. https://arxiv.org/abs/2409.16252 · code github.com/fieldsoftheworld/ftw-baselines
- <a id="ref-khan2023"></a>Khan, H.R. et al. (2023). Early identification of crop type for smallholder farming systems using deep learning on time-series Sentinel-2 imagery. *Sensors* 23(4), 1779. https://doi.org/10.3390/s23041779
- <a id="ref-kluger2021"></a>Kluger, D.M., Wang, S., Lobell, D.B. (2021). Two shifts for crop mapping: leveraging aggregate crop statistics to improve satellite-based maps in new regions. *Remote Sensing of Environment* 262. https://arxiv.org/abs/2109.01246 · code https://zenodo.org/records/6377526
- <a id="ref-lavreniuk2025"></a>Lavreniuk, M. et al. (2025). Delineate Anything: resolution-agnostic field boundary delineation on satellite imagery. https://arxiv.org/abs/2504.02534 · Delineate Anything Flow https://arxiv.org/abs/2511.13417 · v2 https://arxiv.org/abs/2607.19069
- <a id="ref-lobell2015"></a>Lobell, D.B. et al. (2015). A scalable satellite-based crop yield mapper. *Remote Sensing of Environment* 164, 324–333.
- <a id="ref-nyborg2022"></a>Nyborg, J., Pelletier, C., Lefèvre, S., Assent, I. (2022). TimeMatch: unsupervised cross-region adaptation by temporal shift estimation. *ISPRS J. Photogramm. Remote Sens.* 188, 301–313. https://arxiv.org/abs/2111.02682 · code github.com/jnyborg/timematch
- <a id="ref-ofori2021"></a>Ofori-Ampofo, S., Pelletier, C., Lang, S. (2021). Crop type mapping from optical and radar time series using attention-based deep learning. *Remote Sensing* 13(22), 4668.
- <a id="ref-pelletier2019"></a>Pelletier, C., Webb, G.I., Petitjean, F. (2019). Temporal convolutional neural network for the classification of satellite image time series. *Remote Sensing* 11(5), 523.
- <a id="ref-prue2026"></a>PRUE: a practical recipe for field boundary segmentation at scale (2026). Microsoft Research. https://arxiv.org/abs/2603.27101
- <a id="ref-reuss2025"></a>Reuss, J. et al. (2025). Benchmarking for practice: few-shot time-series crop-type classification on the EuroCropsML dataset. https://arxiv.org/abs/2504.11022 · dataset https://arxiv.org/abs/2407.17458
- <a id="ref-russwurm2023"></a>Rußwurm, M., Courty, N., Emonet, R., Lefèvre, S., Tuia, D., Tavenard, R. (2023). End-to-end learned early classification of time series for in-season crop type mapping. *ISPRS J. Photogramm. Remote Sens.* 196, 445–456. https://doi.org/10.1016/j.isprsjprs.2022.12.016
- <a id="ref-saerens2002"></a>Saerens, M., Latinne, P., Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure. *Neural Computation* 14(1), 21–41.
- <a id="ref-scirep2022"></a>Paddy rice mapping in southern Punjab, Pakistan, with Sentinel-2, Landsat-8 and MODIS (2022). *Scientific Reports*. https://doi.org/10.1038/s41598-022-17454-y
- <a id="ref-tripathy2024"></a>Tripathy, P. et al. (2024). Zero-shot field boundary delineation with Segment Anything on smallholder farms (Bihar, India). https://arxiv.org/abs/2407.01846
- <a id="ref-tseng2023"></a>Tseng, G., Cartuyvels, R., Zvonkov, I., Purohit, M., Rolnick, D., Kerner, H. (2023). Lightweight, pre-trained transformers for remote sensing timeseries (Presto). https://arxiv.org/abs/2304.14065
- <a id="ref-tseng2025"></a>Tseng, G., Fuller, A., Kerner, H. et al. (2025). Galileo: learning global & local features of many remote sensing modalities. *ICML 2025*, PMLR 267. https://arxiv.org/abs/2502.09356
- <a id="ref-wang2022"></a>Wang, S., Waldner, F., Lobell, D.B. (2022). Unlocking large-scale crop field delineation in smallholder farming systems with transfer learning and weak supervision. *Remote Sensing* 14(22), 5738. https://arxiv.org/abs/2201.04771
- <a id="ref-zou2018"></a>Zou, Y., Yu, Z., Kumar, B.V.K.V., Wang, J. (2018). Unsupervised domain adaptation for semantic segmentation via class-balanced self-training. *ECCV 2018*.

Other sources read for §4 and §7 (abstracts only): fusion for early mapping on Earth Engine (PMC9783565);
Kharif SAR classification, India (ISPRS Archives XLVIII-M-10-2025); southern India PSE-TAE thesis (Lund University,
2025); pan-India farm-level crop identification (arXiv 2507.02972); harvest-date mapping in Castilla y León
(Agriculture 15(18):1984, 2025); Punjab yield preprints (arXiv 2610.07059; Preprints 202610.0752); USGS satellite-embedding
crop-type comparison (2026); T3S cross-season generalisation (arXiv 2506.12885); PLCM class-aware adaptation (Remote
Sensing 17(22):3762).
