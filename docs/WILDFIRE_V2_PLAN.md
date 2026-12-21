# Wildfire V2: audit and implementation plan

Owner: Aya Driouche · Under the Clouds, NASA Space Apps 2026 · written 20 Dec 2026

This plan follows a full audit of the existing wildfire component (V1). Every number below was
measured on this project's code and data, or checked against the source named next to it. Nothing
in V1 is replaced until a V2 model beats it on the same test, and V1's results stay in
`experiments/burnscar_run1/` for comparison.

---

## Status and findings (updated 21 Dec 2026)

What has been measured or built so far, and where the work departs from the plan below. Each
change has a reason, and the plan text is kept as written.

**Facts about the data that change the plan**
- All 804 HLS Burn Scars scenes are **S30 (Sentinel-2 based), none are L30**. The "by sensor"
  breakdown has a single group, so it says nothing, and there is no Landsat test.
- **Every scene contains a burn of at least about 1 km².** There are no fire-free scenes, so the
  false-alarm rate on unburned scenes cannot be measured from this dataset. The "<1 km²" and "no
  burn" size bins stay empty.
- **Leakage measured:** 89 of the 264 official test scenes share some ground with a training or
  validation scene: 84 by more than 1% of their area, up to 64%. In `test_new_tiles`, 5 of 70 do.

**Stage 1 result: V1 model re-evaluated (`experiments/burnscar_eval_v2/`, 21 Dec 2026)**

| Test scenes | U-Net IoU (95% CI, bootstrap over locations) | NBR IoU |
|---|---|---|
| All 264 | 0.790 (0.744–0.829) | 0.460 |
| 175 with no shared ground | 0.832 (0.788–0.866) | 0.500 |
| 89 overlapping training | 0.678 (0.585–0.768) | 0.350 |
| 70 new tiles | 0.778 (0.694–0.838) | 0.401 |

- **Leakage did not inflate the V1 headline.** The overlapping scenes are harder: precision 0.74,
  area +19%. This compares scenes and is not a controlled test; M1 is the controlled test.
- **Paired comparison on the leak-free scenes:** U-Net better on 164 of 175, NBR better on 7.
  Wilcoxon p = 1.4e-28.
- **Weak spots:**

  | Breakdown | Weak group (scenes) | IoU | For comparison | IoU |
  |---|---|---|---|---|
  | Fire size | 1–5 km² (58) | 0.51 | > 20 km² | 0.87 |
  | Region | east of 100°W (93) | 0.56 | west of 100°W | 0.84 |
  | Season | spring (71) | 0.53 | summer | 0.84 |
  | Season | winter (10) | 0.42 | autumn | 0.88 |

- **Failures:** 30 scenes score below 0.3.
  - T17SNU 2018-05-09 (IoU 0.00): the U-Net marks a different burn of 9.3 km² in the same scene,
    while the reference is 2.9 km². This is likely an unlabelled burn, but that is not verified.
  - Others: the scar is not visible after green-up in winter or spring, in wetlands, or in farmland.
- **Uncertainty:** test-time augmentation with 4 transforms.
  - Bands (cut-offs 0.18 and 0.70 bits, fitted on validation) cover 92.1%, 5.5% and 2.4% of test
    pixels. They are wrong 0.5%, 13.9% and 36.8% of the time on test, against 0.6%, 14.5% and
    37.8% on validation.
  - AUROC 0.95. ECE 0.010 for a single pass, 0.008 with TTA.

**Dataset V2 (built, `src/utc/wildfire/dataset_v2.py`)**
- Location groups: footprints are linked when they intersect, then grouped with union-find. That
  gives 605 groups, the largest holding 14 scenes.
- Leak-free split (seed 0, stratified by fire size × west/east of 100°W): train 526, valid 119,
  test_internal 159 scenes. `check_no_leak` confirms that no two splits share any ground. File:
  `datasets/wildfire_v2/splits_v2.json`.
- **Pre-fire and recovery images (`hls_v2.py`):** a plan with no login, from NASA CMR, for all 804
  scenes, with 0 failures. Clear HLS v2.0 S30 images were found for 801 pre-fire dates, 803 at +1
  year, 804 at +2 years and 803 at +3 years; 800 scenes have all four. The rule is: same MGRS tile,
  same season one year earlier, ±45 days, tile cloud ≤30%, the clearest image wins. Downloading the
  images needs a free NASA Earthdata token, which the Colab notebook takes from Colab Secrets.
- **Severity labels (`severity.py`)** come from MTBS thematic burn severity mosaics ver. 9.0
  (ScienceBase, CONUS 2018–2021). They are mapped as follows:

  | MTBS class | Label used |
  |---|---|
  | 1 unburned-low, 5 increased greenness, 0 background | 0 |
  | 2 low | 1 |
  | 3 moderate | 2 |
  | 4 high | 3 |
  | 6 non-processing mask | ignored |

  793 of 804 scenes have severity; 11 have none. The median scene has 89.5% of its mask-burned
  pixels in classes low to high; 13 scenes are below 50%. Pixel counts: unburned 183.2 M, low
  16.8 M, moderate 4.9 M, high 1.6 M.

**Changes from the plan**
- *Fmask-aware loss (M2)*: deferred. HLS Burn Scars v1.4 ships without Fmask. Fmask is used for
  the pre-fire image only, where masked pixels fall back to the post-fire values.
- *Lovász loss (M3)*: dropped. The comparison is focal + Dice against BCE + Dice.
- *Hard negatives*: not built. They need unburned windows with verified "no fire" labels, and MTBS
  misses small fires, so they would bring in label noise that cannot be measured. This remains a
  limitation, together with the absence of fire-free scenes.
- *External test (EFFIS Europe, Morocco, Australia)*: no verified open pixel-level reference
  matching our label definition was found for Morocco or Australia. EFFIS was not downloaded.
- *Recovery imagery in the web map*: the map shows Sentinel-2 L2A from Planetary Computer
  (anonymous, 2017 onwards), not HLS v2. Reading HLS v2 needs a personal token, and a public web
  page must not hold one.
  - Checked on T13TBF 2018-07-09: right after the fire, the burned area's NBR is −0.344 from
    Sentinel-2 L2A against −0.352 from HLS.
  - Before the fire, the burned area and the control ring match (NDVI 0.363 against 0.364).
  - Processing baseline 04.00 and later adds a −1000 offset, which `s2_offset` corrects.
- *Uncertainty*: test-time augmentation uses 4 dihedral transforms (identity, 90° rotation and two
  flips), not 8, to fit the CPU time budget.
  - Confidence bands come from the per-bin validation error rate: wrong ≤5% → high, >30% → low,
    medium in between. They are fitted on validation and checked on test.

**Built code (all tested; see `tests/test_wildfire_*.py`)**

| Module or notebook | What it does |
|---|---|
| `evaluate_v2.py` | Per-scene rows; intervals from a bootstrap over location groups; Wilcoxon test; breakdowns; calibration; confidence bands; failure list |
| `figures_v2.py` | Evaluation charts and failure gallery |
| `train_v2.py` | Experiments M1–M5, S1 and the grids (U-Net, U-Net++, DeepLabV3+, Siamese U-Net; focal loss; strong augmentation; severity) |
| `web_v2.py` | Confidence, severity, NDVI and Sentinel-2 recovery layers for the map, plus the dashboard data |
| `notebooks/wildfire_v2_experiments_colab.ipynb` | Runs M1–M4 in Colab |
| `notebooks/wildfire_v2_temporal_severity_colab.ipynb` | Runs M5 and S1 in Colab |

**Still to run (Colab, GPU):** M1–M5 and S1. No V2 model result exists yet, and the V1 model stays
the model in use until a V2 run beats it on the leak-free test.

---

## Phase 1: audit of V1

### What exists

| Part | Where | State |
|---|---|---|
| Model | `src/utc/burnscar.py` (`train`, `load_burnscar_model`) via `src/utc/model.py` | U-Net, ResNet-34 encoder pre-trained on ImageNet (segmentation_models_pytorch 0.6.0), 6 input bands, 1 output (burned probability). No dropout layers |
| Data | HLS Burn Scars (NASA IMPACT / IBM, DOI 10.57967/hf/0956, CC BY 4.0) | 804 scenes, 512×512 px at 30 m, HLS **v1.4**, post-fire only, bands blue, green, red, NIR, SWIR1, SWIR2. Masks 1 burned / 0 not / −1 no data, from MTBS perimeters. US only, 2018–2021 |
| Pre-processing | `load_scene`, `band_stats`, `normalize` | Per-band mean/std from up to 200 training scenes. No cloud or shadow mask (the dataset has no Fmask layer) |
| Augmentation | `_torch_dataset` | Random 256×256 crops, flips, 90° rotations |
| Training | `train`; notebook `notebooks/train_burnscar_colab.ipynb` | BCE + Dice, AdamW lr 3e-4, cosine schedule, batch 8, 40 epochs, best epoch by validation IoU. Run on a Colab T4 |
| Baseline | `fit_nbr_threshold`, `nbr_mask` | NBR = (NIR − SWIR2)/(NIR + SWIR2), cut-off fitted on train: −0.15 |
| Evaluation | `evaluate` | Pixel counts **pooled over all scenes** (one IoU for the whole set), cut-off 0.5 and a cut-off tuned on validation (0.6), median per-scene IoU |
| Web | `export_web` → `app/data/fire/`, `app/index.html` (static site, Leaflet, no backend/API) | 8 random scenes from new tiles: image, truth, U-Net, NBR layers, slider, per-fire IoU, km² |
| Tests | `tests/test_burnscar.py` | 7 tests on synthetic scenes (data handling, NBR, train/evaluate/predict end-to-end, web export) |
| Docs | README section, `docs/Aya_Driouche_wildfire_report.pdf`, slides 7–12 | Report the V1 numbers below |

### V1 baseline (frozen)

Evaluation unit: **scenes** (one 512×512 HLS image each; one fire can appear in several scenes).
IoU is pooled over all valid pixels of the split.

| Split | Scenes | U-Net IoU | F1 | Precision | Recall | NBR IoU | Median scene IoU |
|---|---|---|---|---|---|---|---|
| test (official `validation` folder) | 264 | 0.790 | 0.883 | 0.865 | 0.901 | 0.460 | 0.845 |
| test, tiles not used in training | 70 | 0.778 | 0.875 | 0.886 | 0.865 | 0.401 | 0.815 |

Best epoch 34 of 40, validation IoU 0.797.

### Weaknesses found

1. **Geographic leakage in the official split (measured).** HLS Burn Scars' official
   `training`/`validation` folders are split by scene, not by place. In our test set, **84 of 264
   test scenes overlap a training or validation scene by more than 1 % of their area** (same MGRS
   tile, other date; up to 64 % overlap). The 0.790 is therefore optimistic. Our own
   `test_new_tiles` subset (70 scenes) is much cleaner, but **5 of its 70 scenes still overlap a
   training scene** because neighbouring MGRS tiles overlap at their edges. A tile is not a fire:
   the same fire can sit in two tiles.
2. **One date per fire.** The model sees only the post-fire image, so it cannot tell "burned this
   year" from "dark and dry all the time". This is the main cause of false positives.
3. **No cloud/shadow mask.** Clouds, cloud shadows and haze are scored like clear land. HLS v1.4
   files in the dataset have no Fmask band.
4. **Pooled metrics only.** One IoU per split hides how the model behaves on small fires, other
   regions or bad images. There are no confidence intervals and no per-scene table.
5. **No uncertainty.** The probability map is not calibrated and has no confidence measure.
6. **US only, one label source (MTBS).** MTBS maps only large fires (about ≥ 1000 acres in the
   West and ≥ 500 acres in the East), so small burns outside the perimeter can sit in the
   "unburned" class (label noise). No test on other countries or label definitions.
7. **The 0.00 fire** (`T17SNU`, 9 May 2018, 2.9 km² burned): neither the U-Net nor NBR finds it.
   It is small and in the humid south-east. To be studied in Phase 4.

---

## Hardware and cost limits (these shape the plan)

- **Laptop:** 5.8 GB RAM, no GPU, 62 GB free disk. Good for data preparation of small image
  windows, inference, evaluation and the web app. **Not** for training.
- **Training:** Google Colab free T4, run by Aya with notebooks prepared here. Sessions are limited
  to a few hours, so every experiment must fit in one session and save its results to Drive.
- **Storage:** datasets and checkpoints stay out of git (`.gitignore` already blocks `*.pt`, `*.tif`,
  `/data/`, `outputs/`). Git gets code, configs, manifests (lists + checksums), metrics and figures.
- **Only free data and tools.** One new dependency is planned (`earthaccess`, for NASA downloads);
  everything else uses libraries already installed (rasterio, geopandas, shapely, scikit-learn,
  scipy, torch, segmentation_models_pytorch).

---

## Phase 2: Dataset V2

### Sources checked

| Source | Access (checked) | Coverage | Resolution | Labels | Licence | Use in V2 |
|---|---|---|---|---|---|---|
| **HLS Burn Scars** (current) | Hugging Face, open | US 2018–2021, post-fire | 30 m | Binary, from MTBS | CC BY 4.0 | Post-fire images + binary labels (kept) |
| **NASA HLS v2.0** (LP DAAC) | Search open (CMR); **download needs a free NASA Earthdata login**. Checked: 14 L30 + 22 S30 images before the Jul-2018 test fire | Global, 2013– (L30), 2015– (S30) | 30 m, with **Fmask** (cloud, shadow, snow, water) | none | NASA open data | **Pre-fire and recovery images** for every scene, same product family as the training data |
| **HLS v2.0 on Microsoft Planetary Computer** | Anonymous, checked | **Only from 1 Jan 2020** | 30 m + Fmask | none | see PC terms | Free images for 2020+ events (Europe, Morocco 2022) without a login |
| **Landsat C2 L2, Sentinel-2 L2A** (Planetary Computer) | Anonymous, checked (2018 images found) | Global | 30 m / 10–20 m | none | open | Fallback if Earthdata is not possible |
| **MTBS thematic burn severity** (USGS/USFS) | Annual CONUS mosaics, GeoTIFF | US 1984– | 30 m | unburned-low / low / moderate / high / increased greenness | US government data (cite USGS/USFS, version used) | **Severity labels** |
| **EFFIS burnt areas** (Copernicus/JRC) | Download page on forest-fire.emergency.copernicus.eu | Europe (+ some neighbours; **Morocco coverage not confirmed**) | polygons, fires ≥ ~30 ha | binary perimeters | CC BY 4.0 (to confirm on download page) | **Independent external test**: Spain, Portugal, France, Greece |
| **Copernicus EMS Rapid Mapping** | per-activation vector products | event-based, worldwide | high-res delineations | burned area for specific fires | Copernicus open licence | External test for individual events when an activation exists |
| **CaBuAr** (California, CAL FIRE labels) | Hugging Face | California 2015– | Sentinel-2 L2A, pre + post | binary | OpenRAIL (dataset) | Optional: test against a **different label source** (overlapping tiles removed) |
| **ESA WorldCover 2020/2021** | Planetary Computer, anonymous | Global | 10 m | land cover | CC BY 4.0 | Vegetation type per pixel for the analysis by vegetation |

Not planned without a verified open label source: **Australia** (no pixel-level open labels found
yet that match our definition) and a **scored Morocco test** (no open burned-area reference for
Larache/Ksar El Kebir 2022 found yet). Morocco is still shown as an **application case**
(prediction, uncertainty and recovery) and clearly marked "no reference, not scored", unless EFFIS
or Copernicus EMS turn out to cover it.

### Label definitions are not the same

MTBS (US), EFFIS (Europe), CAL FIRE (CaBuAr) and Copernicus EMS draw "burned" differently
(minimum fire size, unburned islands inside the perimeter, sensor, date). V2 never mixes them in one
score. External sets are reported separately, with an extra boundary-tolerant score (pixels within
1 px of a reference edge ignored), so differences in tracing do not look like model errors.

### Pipeline (`src/utc/wildfire/dataset_v2.py`, CLI `scripts/wildfire.py dataset ...`)

1. **Collect**: for each of the 804 scenes, read its exact footprint and date from the GeoTIFF; search
   HLS v2.0 for (a) the clearest image 30–120 days **before** the scene date in the same season
   window and (b) clear images at roughly **+1, +2 and +3 years** for recovery. Read only the
   512×512 window (cloud-optimised GeoTIFF windowed reads, about 3 MB per image, not whole tiles).
2. **Align**: reproject/resample every window onto the scene's own grid (same CRS, transform and
   shape). Test: a pixel's lat/lon must match across dates to within 1 pixel.
3. **Mask**: decode Fmask bits (cloud, adjacent cloud, shadow, snow/ice, water). Masked pixels → −1
   (ignored in loss and metrics). Report the masked fraction per scene.
4. **Labels**: keep the binary MTBS label; add MTBS severity cropped to the same grid (restricted to
   the MTBS perimeter); flag mixed/edge pixels (1 px buffer) as an optional ignore band.
5. **Duplicates and leakage**: build footprint polygons for every scene and group scenes whose
   footprints overlap (any date, any tile) into one **location group** (connected components).
   Splits are made by group, so no ground is shared between train, validation and test. Same for
   hard negatives and external data.
6. **Splits**: `train` / `valid` / `test_internal` (held-out US groups, stratified by fire size and
   region) / `test_external` (EFFIS Europe, never used for training or tuning).
7. **Hard negatives**: unburned windows that look burned: dry grassland, bare soil, harvested fields,
   forest shadow, from the same tiles in years with no MTBS fire, selected using WorldCover classes
   and low NBR. Labelled 0 only where no MTBS perimeter exists within ±1 year. Note: MTBS misses
   small fires, so these labels are "probably unburned" and kept in a separate subset so their effect
   can be measured.
8. **Statistics and versioning**: class balance, masked fraction, fire-size distribution and region
   counts per split; `datasets/wildfire_v2/manifest.json` with file list, SHA-256 checksums, sources,
   dates and code commit. Data itself stays in Drive/local disk, not git.

---

## Phase 3: models (all trained in Colab, every run saves config + metrics + checkpoint to Drive)

Every experiment uses the **leak-free V2 split** and at least **3 random seeds**, so differences can
be tested statistically.

| Id | Experiment | Question it answers |
|---|---|---|
| M0 | V1 checkpoint, unchanged | Reference |
| M1 | V1 recipe retrained on the leak-free split | How much of 0.79 was leakage? |
| M2 | Inputs: 6 bands · 6 bands + NBR + NDVI · + Fmask-aware loss | Do indices or cloud masking help? Only kept if they improve validation IoU |
| M3 | Loss: BCE+Dice (V1) · Focal+Dice · Lovász; stronger augmentation (brightness, haze, scale) | Imbalance handling and robustness |
| M4 | Architectures with the same encoder: U-Net++ · DeepLabV3+ | Only kept if better than M1–M3 with a significant paired test |
| M5 | **Multi-temporal**: early fusion (pre + post, 12 bands) · Siamese U-Net (shared encoder, feature-difference fusion). Baseline: dNBR threshold | Does seeing the "before" image cut false positives? |
| S1 | **Severity** (4 classes: unburned, low, moderate, high), pre + post input, trained on MTBS severity | See note below |
| U1 | **Uncertainty**, no retraining: test-time augmentation (8 flips/rotations), per-pixel variance | Usable now on M0 |
| U2 | **Deep ensemble**: the 3–5 seeds of the best model | Better-calibrated uncertainty |
| R1 | **Recovery**: NDVI, EVI and NBR time series from Fmask-clean HLS v2 images, inside the burn vs an unburned ring around it | Monitoring |

Notes that keep this honest:
- **Extra bands:** red-edge bands exist only on Sentinel-2 (S30) and thermal only on Landsat (L30),
  so they cannot be used for every scene without breaking the model on the other sensor. V2 tests
  only bands that both sensors share; thermal is left out (wrong time of day for active fire and not
  in S30).
- **Severity is circular by construction.** MTBS severity is itself an analyst-thresholded dNBR map.
  A CNN trained on it learns to reproduce MTBS, and a dNBR-threshold baseline will look strong. V2
  reports both, calls the output "MTBS-style severity estimate from satellite", and does not claim it
  measures ecological damage. The binary task is likewise evaluated against MTBS perimeters, which
  are partly drawn from NBR, so the NBR baseline is if anything favoured.
- **Confidence is not correctness.** Uncertainty is checked against real errors (calibration curve,
  expected calibration error, error rate per confidence band); high/medium/low bands are fixed on the
  validation set, never on test.
- **Greener is not recovered.** Recovery shows spectral trends only; the interface says so.

---

## Phase 4: scientific evaluation (`src/utc/wildfire/evaluate_v2.py`)

- **Metrics**, pooled and per scene: IoU, Dice/F1, precision, recall, false-positive rate,
  false-negative rate, burned-area error (km² and %).
- **Uncertainty of the numbers:** 95 % bootstrap confidence intervals, resampling **location groups**
  (not pixels), 2000 resamples; paired bootstrap and Wilcoxon signed-rank tests between models.
- **Breakdowns:** (A) fire size bins; (B) region (US state / EPA level-I ecoregion; Europe by country);
  (C) vegetation (WorldCover class of the burned and surrounding pixels); (D) conditions: season,
  sensor (L30 vs S30), sun angle; (E) leak-free new places; (F) external EFFIS / CaBuAr; (G) cloud /
  shadow / haze fraction from Fmask; (H) calibration (reliability diagram, ECE, Brier).
- **Failures:** every scene with IoU < 0.3 gets a figure (image, label, prediction, uncertainty) and a
  written cause, starting with the 0.00 fire. No cherry-picking: dashboards show all test scenes.
- V1 numbers stay on every chart as the reference line.

---

## Phase 5: web app (same design, same Earth entry)

All data are pre-computed into `app/data/fire/` (static site, no server needed, works on GitHub Pages).

- Event list (US test fires, Europe external fires, Morocco application) with filters and search.
- Layers with legends: satellite image · AI burned area · reference · severity · uncertainty
  (high/medium/low) · NBR · NDVI/EVI · recovery.
- Before/after slider on aligned pre- and post-fire images, with prediction/reference toggles.
- Recovery timeline: only real observation dates, NDVI/EVI/NBR chart, burn vs control.
- **Evaluation dashboard** page: overall scores with confidence intervals, U-Net vs NBR, all fires,
  by region, by fire size, calibration, failure gallery.
- **Downloadable report per fire**, generated in the browser (print-to-PDF): event info, images,
  prediction, area, severity (if available), confidence, evaluation context, sources, limitations.
  Missing values are written as "not available", never invented.

---

## Phase 6: tests and documentation

- Unit tests (synthetic data, no downloads): Fmask decoding, grid alignment, location-group split
  (no group in two splits), metric functions vs hand-computed values, bootstrap, calibration, severity
  thresholds, temporal stacking, web export files.
- Browser test of every new layer and page (Playwright), plus the existing flood flow.
- Model cards per run (`experiments/<run>/run_info.json`, config, metrics, data manifest hash).
- README, report PDF and slides updated **only with measured results**.

---

## Order of work and what Aya needs to do

| Stage | Work | Runs on | Aya needs to |
|---|---|---|---|
| 1 | **Evaluation V2 on the V1 model**: per-scene table, leak-free subset, confidence intervals, fire-size and sensor breakdowns, failure analysis, TTA uncertainty + calibration | laptop | nothing |
| 2 | Dataset V2 builder: location groups + leak-free splits (no download), then pre-fire / recovery / Fmask collection | laptop / Colab | create a free **NASA Earthdata account** (urs.earthdata.nasa.gov) |
| 3 | M1 (leakage effect), M2, M3 with seeds | Colab | run the prepared notebook (one session per experiment group) |
| 4 | M5 multi-temporal, S1 severity, U2 ensemble | Colab | run notebooks |
| 5 | External test (EFFIS Europe), recovery series, Morocco application | laptop | nothing |
| 6 | Web app V2, dashboard, reports, tests, docs | laptop | review in the browser |

Each stage ends with tests passing and a short results note; nothing is presented as an improvement
before it is measured.

## Sources checked for this plan

- HLS Burn Scars dataset card: https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars
- NASA CMR search (HLSL30 / HLSS30 v2.0): https://cmr.earthdata.nasa.gov/search/
- Planetary Computer HLS v2 collections (temporal extent from 2020-01-01): https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-s30
- Planetary Computer anonymous SAS tokens: https://planetarycomputer.microsoft.com/docs/concepts/sas
- MTBS product descriptions: https://www.mtbs.gov/product-descriptions · methods: https://mtbs.gov/mapping-methods
- EFFIS data and services: https://forest-fire.emergency.copernicus.eu/applications/data-and-services
- CaBuAr: https://huggingface.co/datasets/DarthReca/california_burned_areas · paper: https://arxiv.org/abs/2401.11519
