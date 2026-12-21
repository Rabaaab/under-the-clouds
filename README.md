# Under the Clouds

**Seeing disasters through radar: AI change detection for floods and surface change, with road and village impact.**

Built for the NASA Space Apps Challenge 2026 (Meknès, Morocco), challenge *"Dancing with the SARs"* (observe changes on Earth's surface with radar data).

> **Status: hackathon prototype.** The model is trained and scored on a public benchmark, and it has been run on a real flood in Morocco (the Loukkos plain near Ksar El Kebir, January to February 2026). We have no expert flood map for the Moroccan event. A first, **preliminary** check against independent but threshold-made water masks is unfavourable to the model (see "Independent check in Morocco"), so the Moroccan numbers below are model estimates, not verified measurements. Items marked **TBD** are not done.

**Live map:** https://rabaaab.github.io/under-the-clouds/app/ opens on a spinning Earth built from NASA Blue Marble and Black Marble imagery. Click the orange marker (live case: Morocco 2026) or any white marker (benchmark floods in 10 other countries). Go straight to the map with https://rabaaab.github.io/under-the-clouds/app/#map

**Time machine:** on the live map, "Time machine" shows the model's water on each Sentinel-1 pass over Ksar El Kebir, with a curve and a play button. Orange is water the U-Net finds on that date that is not water on at least 80% of the dates (sea, rivers and reservoirs are removed). The lowest value, on the dry date, is the model's false-alarm floor. It has all eleven passes (22 Dec to 20 Feb, including the 21 Jan and 8 Feb pair of the main map). Before February the curve sits between 4 and 12 km2 on dry dates, which is the model's false-alarm floor; it peaks at 58 km2 on 8 February, then falls to 39 km2 on 14 February and 22 km2 on 20 February. This is a space-time use of our 2D model, not a trained 3D CNN, and the values are model estimates.

**Evidence and NISAR windows:** the "Evidence" tab lists the five checks we ran (11-flood benchmark, held-out Bolivia flood, Morocco against Zenodo masks, Morocco against a Sentinel-2 water map of the same day, 14 Feb, NISAR on the Mozambique flood), each with what it shows and what it does not. The "NISAR" tab shows the NISAR L-band radar over Ksar El Kebir (also available as a map layer) and the Mozambique test.

**Guided tour:** press "60-second tour" on the first screen for a five-step walk-through: the flood, NASA's cloud-covered image, the radar, what the water reaches, and how far to trust it.

**Situation report:** on the live map, "Situation report for responders" downloads a CSV (opens in Excel) with the estimate figures, the places within 500 m of new water (Latin and Arabic names, coordinates) and the road segments that touch the flood. It is marked as a model estimate. The road rows list whole road segments, so their lengths are larger than the headline figure, which counts only the part inside flooded areas.

**Cloud test:** on the live map, press "Cloud test" to compare NASA's own optical satellite image of 8 Feb 2026 (MODIS Terra true colour, via NASA GIBS) with our Sentinel-1 radar and the flooded area the model finds. Over Ksar El Kebir the optical image is covered by cloud on that day, the radar is not. This is a visual comparison for one place and one date, not a measurement of how often clouds hide floods.

**Radar change (not only floods):** the optional "Radar change" layer shows how much the radar brightness moved between the two dates (blue: darker, gold: brighter), for any kind of surface change. It is not a flood map and is not classified by the model: wind on open water, crops and building work also change it. Only the flood classifier is flood-specific. Other disasters (landslides, wildfire, oil spills, deforestation) are the roadmap, not built and not tested, because they need labelled examples we do not have.

---

## The problem

Floods, landslides and earthquakes cut roads and isolate villages. The first days matter most, but heavy cloud and rain often hide the affected area from ordinary optical satellites, and radar images are noisy and hard for non-experts to read.

## What it does

1. The user picks a real event and a location.
2. The tool loads a radar image from **before** and **after** the event.
3. A **CNN (U-Net)** labels water on each date, and the **difference** shows newly flooded land.
4. A web map shows a **before/after slider** with the detected change in color.
5. An **impact panel** reports how much road length and how many villages are affected, using OpenStreetMap.

*Pitch line: when clouds hide the disaster, radar still sees it, and AI reads it in seconds.*

## Why radar

SAR (Synthetic Aperture Radar) satellites send their own radio pulses and measure what comes back, so they work **day and night, through clouds, rain and smoke**. NISAR (NASA-ISRO) carries an **L-band** radar, a longer wavelength that reaches deeper into vegetation, and revisits the same place about every 12 days, which suits before/after comparison.

## How it works

```
before + after radar images
        |
  preprocess (speckle filter, decibels, 256x256 chips)
        |
  U-Net water segmentation on each date
        |
  change = water after, minus water before
        |
  clean-up (land/sea mask, remove tiny blobs; the code supports a slope mask, which we did not use)
        |
  intersect with OpenStreetMap roads and villages
        |
  web map: before/after slider + change layer + impact panel
```

### The model

- **Architecture:** U-Net with a **ResNet-34 encoder**, ImageNet-pretrained, first layer adapted to 2 radar channels (VV and VH).
- **Task:** per-pixel water segmentation (semantic segmentation).
- **Loss:** binary cross-entropy + Dice loss.
- **Baseline to beat:** a simple threshold on dark (water) radar values, for example Otsu's method.
- **Metrics:** IoU and F1 on a held-out set, reported for the CNN **and** the baseline.

## Data

| Data | Use | Source |
|---|---|---|
| NISAR L-band radar | Supplementary experiments only (see "NISAR experiments"), not part of the main pipeline. **Not used for the Morocco Jan to Feb flood**: ASF Vertex has no NISAR data for those dates | NASA Earthdata / ASF DAAC |
| Sentinel-1 radar (IW GRD, VV+VH) | Training data (via Sen1Floods11) and the Morocco flood event, processed to RTC by ASF HyP3 | ASF DAAC / Copernicus (ESA) |
| Sen1Floods11 (hand-labelled subset) | Labeled water masks for training and testing | Public Google Cloud bucket (Bonafilia et al., 2020; check the dataset's terms before reuse) |
| NASA true-colour imagery (MODIS Terra, VIIRS) | Display only: the cloud test and the basemaps. **Not** a model input and **not** a reference | NASA GIBS |
| Zenodo SAR Morocco Flood Dataset | Independent, semi-automatic water masks used for a preliminary check (CC BY 4.0, DOI 10.5281/zenodo.22964153) | Zenodo |
| NASADEM | **Not used.** The code can take a slope mask; we did not use one | NASA Earthdata |
| OpenStreetMap | Roads and villages for the impact layer | OpenStreetMap (not NASA data) |

**Important data note:** the public NISAR archive (ASF Vertex) has no scene over Ksar El Kebir for the January to February 2026 flood dates. We therefore used Sentinel-1, which has the same VV and VH polarisations as our training data. The main pipeline uses Sentinel-1 only. Separate NISAR experiments (Ksar El Kebir, and a real flood in Mozambique) are reported below.

## Results

**Water segmentation on the Sen1Floods11 hand-labelled test split (90 scenes, scored per pixel over valid pixels):**

| Method | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| Otsu threshold per scene, VV (naive) | 0.306 | 0.469 | 0.355 | 0.691 |
| Otsu threshold per scene, VH (naive) | 0.250 | 0.400 | 0.277 | 0.723 |
| One tuned threshold, VV | 0.464 | 0.634 | 0.771 | 0.538 |
| One tuned threshold, VH (**best simple baseline**) | 0.530 | 0.692 | 0.754 | 0.640 |
| **U-Net (ResNet-34)** | **0.687** | **0.814** | **0.837** | **0.793** |

How to read this:
- The tuned thresholds (-16.75 dB for VV, -23.75 dB for VH) were fitted on the 252 training scenes. The naive Otsu method gave an implausible threshold in 33 (VV) and 10 (VH) of the 90 scenes, so a fixed value was used there.
- **Caution:** the train, validation and test splits contain scenes from the same ten flood events, so this test is easier than a new region. The out-of-event Bolivia test below is the fairer check.
- Training settings of this run: best checkpoint at epoch 29 (validation IoU about 0.68, read from the saved model file); learning rate 1e-4 and batch size 16 (the notebook defaults); trained for 30 epochs in total.
- This is water segmentation on a benchmark dataset. The Moroccan event is described further down; it has no accuracy score yet.

**Out-of-event test: the held-out Bolivia flood (15 scenes, an event that appears in none of train, validation or test):**

| Method | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| Otsu threshold per scene, VV (naive) | 0.586 | 0.739 | 0.691 | 0.793 |
| Otsu threshold per scene, VH (naive) | 0.496 | 0.663 | 0.540 | 0.860 |
| One tuned threshold, VV | 0.441 | 0.612 | 0.880 | 0.469 |
| One tuned threshold, VH | 0.522 | 0.686 | 0.873 | 0.565 |
| **U-Net (ResNet-34)** | **0.601** | **0.751** | **0.837** | **0.681** |

On the new event the U-Net is still the best method, but its lead shrinks: it is only 0.015 IoU above the naive per-scene VV threshold, and 15 scenes are too few to call that a real difference. The CNN is clearly better than the single global thresholds (+0.08 IoU over the best one). The global thresholds transfer badly to a new event, and the CNN transfers better.

### Accuracy by flood, in 11 countries

Same model, scored per flood on the Sen1Floods11 hand-labelled scenes (90 test scenes from 10 floods, plus the held-out Bolivia flood). The model beats the best simple threshold on every flood. Pakistan is the weakest.

| Flood | Scenes | U-Net IoU | Best simple threshold IoU (VH) | U-Net F1 |
|---|---|---|---|---|
| Nigeria | 4 | 0.893 | 0.709 | 0.944 |
| Sri Lanka | 9 | 0.838 | 0.705 | 0.912 |
| Mekong Delta | 6 | 0.834 | 0.720 | 0.910 |
| Spain | 6 | 0.735 | 0.638 | 0.848 |
| India | 14 | 0.693 | 0.585 | 0.818 |
| Paraguay | 14 | 0.651 | 0.469 | 0.788 |
| Bolivia (held out of training) | 15 | 0.601 | 0.522 | 0.751 |
| USA | 14 | 0.595 | 0.387 | 0.746 |
| Somalia | 6 | 0.582 | 0.251 | 0.735 |
| Ghana | 11 | 0.559 | 0.450 | 0.717 |
| Pakistan | 6 | 0.274 | 0.148 | 0.430 |

The test scenes come from the same floods as the training scenes (different pictures), so the held-out Bolivia flood is the fairer check. The simple threshold is one global VH cut-off (-23.75 dB) fitted on the training scenes. The web app shows a typical scene (the median-scoring one) for each flood, not the best one.

### Real event: the Loukkos floods near Ksar El Kebir, Morocco (no accuracy score yet)

| Item | Value |
|---|---|
| Satellite | Sentinel-1 IW GRD, VV+VH, ascending, path 147 / frame 110 |
| Before | 21 January 2026 |
| After | 8 February 2026 |
| Processing | ASF HyP3 On Demand RTC (30 m, sigma0, power) |
| Area | longitude -6.25 to -5.75, latitude 34.90 to 35.25 (Larache to Ksar El Kebir) |
| Prepared scene | 1855 x 1299 pixels, EPSG:4326 |
| Roads and villages | OpenStreetMap: 10,092 road segments, 321 places |

Newly flooded area found by each method, and the effect of the clean-up step:

| Clean-up step | Threshold baseline (km²) | U-Net (km²) |
|---|---|---|
| None (raw) | 55.1 | 66.7 |
| Land mask with a 300 m coastal margin | 55.0 | 58.5 |
| Land mask with a 1 km margin, plus removal of shapes below about 120 m (vector test) | 46.0 | 48.9 |
| The same clean-up built into the pipeline (raster, below about 150 m) | - | 51.2 |

Most of the U-Net's extra raw area was false water on the sea and the coastline, plus some straight lines where image tiles meet. After clean-up the two methods give similar totals. The U-Net maps the northern flooded fields as solid shapes, while the baseline finds more flooding in the south, near Ksar El Kebir. Without a reference map we cannot say which is closer to reality.

Impact on roads and places (OpenStreetMap):

| Flood used | New water | Road length in flooded areas | Places within 500 m |
|---|---|---|---|
| Baseline, cleaned (vector) | 46.0 km² | 32.2 km | 33 |
| Baseline, cleaned in the pipeline (the "Threshold baseline" view on the web map) | 48.6 km² | 34.8 km (78 segments) | 34 |
| U-Net, cleaned (vector) | 48.9 km² | 21.3 km | 32 |
| U-Net, cleaned in the pipeline (shown on the web map) | 51.2 km² | 22.9 km (60 segments) | 35 |

We say "road in flooded areas" and "places within 500 m of new water". We do not say "roads cut" or "villages flooded", because we have not checked whether any road is actually impassable. About 1 to 2 of the 35 places sit next to known false alarms.

**What these Moroccan numbers are not:** they are model outputs, not measured accuracy. Taking out thin shapes also removes some real narrow flooding (ditches and channels), so the true flooded area is probably between the cleaned and the raw values.

### Independent check in Morocco (unfavourable to the model)

Aya scored our results against the Zenodo SAR Morocco Flood Dataset (semi-automatic water masks made with HSBA and Otsu thresholding). These masks are not expert ground truth, they may favour a threshold method, they cover only part of the scene, their dates are unknown, and they are water masks rather than change maps. 634,522 pixels were scored.

| Method | IoU | Precision | Recall |
|---|---|---|---|
| Threshold baseline (Otsu, about -14.4 dB) | 0.442 | 0.48 | 0.85 |
| U-Net (TP 10,682, FP 10,611, FN 20,506; see `experiments/morocco_check.md`) | 0.256 | 0.502 | 0.343 |

**What this means:** the threshold wins on this reference. The reference itself is close to a threshold map (85 % of its water is below the Otsu line and 95 % of its non-water is above it), and the model misses water that is only moderately dark (median about -19.5 dB). Aya re-scored the model from its water mask for the 8 February scene (a data file kept on the team Drive, not in this repo) and the numbers match (units were detected as linear power and converted). One caveat remains: the patch dates are not readable, and the dataset's own README lists scenes from 27 January to 4 February 2026 while our scene is from 8 February, so the reference may not match the flood day. We report both numbers and do not call the Moroccan result validated. On the 11 hand-labelled benchmark floods, where the reference is not threshold-made, the model beats the best simple threshold on every flood.

### NISAR experiments (supplementary, not part of the main pipeline)

We ran two additional experiments with real NISAR L-band data after the main pipeline was complete. Full details are in [`experiments/`](experiments/README.md) and in `NISAR_Experiment_and_Mozambique_Ikram.pdf`.

**Experiment 1 — Ksar El Kebir, NISAR Oct 25 2026 (open-water workaround)**

Feeding NISAR HH/HV directly to the U-Net (trained on Sentinel-1 C-band VV/VH) finds no water. The cause is the much smaller radar contrast of water in L-band: about 4 dB darker in NISAR HV, versus 13 dB in Sentinel-1 VH. Fix without retraining: replace VH with a synthetic channel derived from HH plus a constant level shift. With this input the model finds the reservoirs around Ksar El Kebir with IoU 0.63 versus OpenStreetMap water polygons.

**Experiment 2 — Mozambique, Limpopo flood (Jan 2026), validated against Copernicus EMS**

| Item | Value |
|---|---|
| Satellite | NISAR (L-band HH/HV, pre-calibration / early release) |
| Before scene | 5 January 2026 |
| During scene | 17 January 2026 |
| Reference | Copernicus EMS EMSR857, AOI 06 (image date 18 Jan 2026) |
| Workaround | HH + synthetic VH. The synthetic-VH relation and the shift rule come from Ksar El Kebir. The level shift is computed from the radar only: shift = -9.7 dB (median Sentinel-1 VV of our Ksar scene) minus the median NISAR HH of the before image (5 Jan), which gives +0.6 dB here (+1.8 dB at Ksar). The Copernicus map was used only to score the result, never to choose a setting. |

Scored on all water of 17 January against the Copernicus flood (new water only, 17 Jan minus 5 Jan: IoU 0.275, precision 0.96, recall 0.28):

| Metric | Value |
|---|---|
| Precision | **0.96** — almost everything the model marks as flood is confirmed by Copernicus |
| Recall | ~0.33 — finds about one third of the total flood extent |
| F1 | **0.51** |
| IoU | **0.34** |

Why recall is low: 11.5 km² of flood was already present on 5 January (change detection cannot recover it), and flooded vegetation is bright in L-band HV (not dark), so the model trained on C-band misses it.

**Honest framing:** this is a validated workaround, not a full solution. The 96 % precision shows the model is not generating random false alarms on a new sensor and a new continent. The low recall shows it misses a large part of the flood. The next step is retraining or fine-tuning with L-band labelled scenes, including flooded-vegetation examples.

> **Data note:** the NISAR products used here are early / pre-calibration releases. Absolute backscatter values may shift in the final product; treat these numbers as indicative.

### Same-day Sentinel-2 check, 14 February (first optical reference for Morocco)

Sentinel-2 imaged the Ksar El Kebir plain on 14 February 2026 at 11:11 UTC (NASA HLS granule HLS.S30.T29SQU.2026045T111151.v2.0, the best of 12 granules from 12 to 16 February). Sentinel-1 passed at 18:26 UTC the same day. We built a water map from the optical image (MNDWI = (green - shortwave infrared) / (green + shortwave infrared) above 0) and scored the U-Net water on the radar against it. Only clear pixels are scored (cloud, near-cloud and shadow removed by the HLS Fmask: 44% of the scene), and the sea and about 1 km of coast are removed.

| Method, 14 Feb, 1,067,448 clear land pixels | Precision | Recall | IoU | F1 |
|---|---|---|---|---|
| U-Net | 0.988 | 0.336 | 0.335 | 0.502 |
| Best simple threshold (VV below -16.75 dB) | 0.990 | 0.341 | 0.340 | 0.507 |

How to read it: 99% of the pixels the radar methods mark as water are water in the optical image too, so what they find is real. But they find only about a third of what the optical image calls water: the thin river corridor, shallow edges and flooded vegetation are missed. The simple threshold scores the same, so this check does **not** separate the model from the threshold. Limits: MNDWI above 0 is a lenient rule (wet fields can pass), the optical image is 7 hours earlier than the radar, and 56% of the scene is not scored. Taking permanent water out makes no difference (IoU 0.334). Figure: [`docs/hls_check_14feb.png`](docs/hls_check_14feb.png). An earlier, cruder check with 250 m MODIS imagery of the same day gave a similar picture (79% of the water it saw was also marked) and is superseded by this one.

## Second hazard: wildfire burn scars

**The real problem:** after a wildfire, responders and forest services need to know quickly how much land burned and where, to plan help, estimate losses, and warn about the next risk. Burned slopes have no roots or plant cover left, so the first heavy rains bring floods and mudflows, which links this hazard to our flood work. Morocco has large forest fires every summer (for example the July 2022 fires near Larache and Ksar El Kebir, the same area as our flood case). Field mapping of a burn takes days. This model maps burned land from one satellite image, and the burned polygons can go into the same roads-and-villages impact step as the flood.

| Item | Value |
|---|---|
| Data | **HLS Burn Scars** (NASA IMPACT, Phillips et al., 2023, DOI 10.57967/hf/0956, CC BY 4.0): 804 scenes of 512 x 512 pixels at 30 m from NASA's Harmonized Landsat and Sentinel-2 (HLS v1.4), United States, 2018 to 2021. Burn labels come from MTBS fire perimeters, with burn presence checked by hand |
| Input | 6 bands in reflectance: Blue, Green, Red, NIR, SWIR 1, SWIR 2 |
| Labels | 1 burned, 0 not burned, -1 no data (not scored). About 11% of the pixels are burned |
| Splits | the dataset's `training` folder (540 scenes) is split by **HLS tile** into our train and validation sets (about 15% of the scenes, whole tiles held out, so the same place on another date cannot leak). The dataset's `validation` folder (264 scenes) is our **test** set, used once. `test_new_tiles` is the part of test from tiles that never appear in training, the harder check |
| Model | the same U-Net (ImageNet-pretrained ResNet-34) and BCE + Dice loss as the flood model, first layer adapted to 6 bands; AdamW with a cosine schedule, random 256 x 256 crops, flips and rotations; best checkpoint by validation IoU |
| Baseline to beat | the **Normalized Burn Ratio**, NBR = (NIR - SWIR2) / (NIR + SWIR2), the index fire analysts use: burned where NBR is below one cut-off fitted on the train scenes |
| Fair comparison | NBR cut-off fitted on train; U-Net probability cut-off tuned on validation; both scored once on test, pooled over all valid pixels |

**Results on the 264 test scenes** (Colab T4 run, 18 December 2026, scored once; files in [`experiments/burnscar_run1/`](experiments/burnscar_run1/)):

| Method | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| NBR, cut-off fitted on train (burned if NBR < -0.15) | 0.460 | 0.630 | 0.724 | 0.557 |
| **U-Net, cut-off 0.5** | **0.790** | **0.883** | 0.865 | 0.901 |
| U-Net, cut-off tuned on validation (0.6) | 0.790 | 0.883 | 0.877 | 0.889 |

**On the 70 test scenes from places (HLS tiles) never seen in training**, the harder check:

| Method | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| NBR, cut-off fitted on train | 0.401 | 0.572 | 0.671 | 0.499 |
| **U-Net, cut-off 0.5** | **0.778** | **0.875** | 0.886 | 0.865 |
| U-Net, cut-off tuned on validation | 0.776 | 0.874 | 0.897 | 0.852 |

How to read this:
- The U-Net beats the fire index by a wide margin: IoU 0.79 against 0.46 on all test scenes, and 0.78 against 0.40 on new places. It finds 90% of the burned pixels where the index finds 56%, while also making fewer false alarms (precision 0.87 against 0.72).
- On new places the U-Net loses only 0.01 IoU, so it is not just remembering the places it trained on. The median IoU per scene is 0.84 (all test scenes) and 0.82 (new places).
- Tuning the probability cut-off on validation (0.6) changes almost nothing, so the model's 0.5 output is already well calibrated for this task.
- Training: best checkpoint at epoch 34 of 40 (validation IoU 0.797); the validation curve flattens after about epoch 30, with a small gap to training IoU (about 0.87). Settings: learning rate 3e-4, batch 8, 256 x 256 crops. One run only: no repeat with other random seeds yet.
- The NBR index works pixel by pixel and leaves holes and speckle inside burns (see the figure); the U-Net uses the shape and context around each pixel and maps whole burn scars.

![Burn-scar examples: false colour, reference, NBR and U-Net](docs/burnscar_examples.png)

*Four test scenes picked at random (seed 0): false colour, MTBS reference, NBR baseline, U-Net. In rows 1 and 3 both methods also mark a second burn that the reference does not label (each scene labels only its central fire), which is scored as a false alarm. Row 2 shows a real U-Net false alarm at the bottom edge. Training curve: [`docs/burnscar_curve.png`](docs/burnscar_curve.png).*

Checks on the data and code: the downloader and file layout were checked against the real archive (540 + 264 scenes, 6 float32 reflectance bands, masks holding only -1, 0 and 1 across all 804 files). The tile split gives 459 train, 81 validation and 264 test scenes, 70 of them on tiles never seen in training. On all 459 train scenes the best NBR cut-off is -0.15 (burned below it), with a train IoU of 0.46, so the baseline is a real bar to clear. The full chain (training, evaluation, example figure, `predict` to GeoTIFF and GeoJSON) ran on real scenes, first on a CPU as a check, then the full run on a Colab GPU (the results above). 7 unit tests cover the code with fake files built like the real ones.

**In the web map:** the "Wildfire model" button (Earth screen) or the "Wildfire" link (flood map) opens 8 test fires from places never seen in training, picked at random, with the U-Net map, the real burn perimeter, the NBR index and the IoU of each; the "Wildfire" page explains the model and links to the [report (PDF)](docs/Aya_Driouche_wildfire_report.pdf). The map files are made by `python scripts/burnscar.py export-web --root data/hls_burn_scars --checkpoint outputs/burnscar_unet.pt`.

**Not done yet:** a repeat run with other random seeds, and any test on a Moroccan fire. Applying the model to a Moroccan fire needs an HLS image after the fire (free from NASA Earthdata, in the same 6 bands) and a reference burn map to score it against. The `predict` command already takes any 6-band HLS GeoTIFF and writes the burned area as a GeoTIFF and as polygons.

**Limits to keep in mind:** a single after-fire image cannot tell a fresh burn from other dark bare ground (dark soil, shadows, recently ploughed fields), which a before/after change model would. The training scenes are all in the United States, so performance in Morocco is unknown until tested. The labels are fire perimeters, which can include unburned islands inside the fire. Each scene labels only the fire it was cut around: another burn in the same picture is labelled "not burned", so it counts as a false alarm for both methods, and the scores are a little pessimistic.

```bash
python scripts/burnscar.py download --root data/hls_burn_scars        # about 2.6 GB from Hugging Face
python scripts/burnscar.py train    --root data/hls_burn_scars --epochs 40 --device cuda --out outputs/burnscar_unet.pt
python scripts/burnscar.py evaluate --root data/hls_burn_scars --checkpoint outputs/burnscar_unet.pt --device cuda \
    --out outputs/burnscar_eval.json --examples outputs/burnscar_examples.png
python scripts/burnscar.py predict  --checkpoint outputs/burnscar_unet.pt --image my_hls_scene.tif \
    --out burned.tif --geojson burned.geojson                             # any 6-band HLS GeoTIFF
```

On Colab, use [`notebooks/train_burnscar_colab.ipynb`](notebooks/train_burnscar_colab.ipynb). Its last cell packs every result (test numbers, training curve, example maps, logs, settings) into one zip and keeps a copy and the model file on Google Drive.

### Wildfire V2: a fairer test, uncertainty, severity and recovery (Aya Driouche)

Full plan and status: [`docs/WILDFIRE_V2_PLAN.md`](docs/WILDFIRE_V2_PLAN.md). Code: [`src/utc/wildfire/`](src/utc/wildfire/), command line `python scripts/wildfire.py <command>`.

**Leakage check.** The official test set shares ground with training. Each scene footprint was compared with every training and validation footprint: 89 of the 264 test scenes overlap one (84 by more than 1% of their area, up to 64%). The re-evaluation of the same V1 model below splits the test set into the 175 scenes that share no ground with training and the 89 that do. All 264 scenes are Sentinel-2 based (HLS S30), and every scene contains a burn, so no Landsat result and no false-alarm rate on fire-free scenes can be measured.

| Test scenes (V1 model, 0.5 threshold) | U-Net IoU (95% CI) | with 4-flip TTA | NBR index IoU | locations |
|---|---|---|---|---|
| All 264 (official) | 0.790 (0.744–0.829) | 0.796 | 0.460 | 227 |
| 175 sharing no ground with training | **0.832 (0.788–0.866)** | 0.837 | 0.500 | 161 |
| 89 overlapping training | 0.678 (0.585–0.768) | 0.687 | 0.350 | 68 |
| 70 on tiles never used in training | 0.778 (0.694–0.838) | 0.783 | 0.401 | 66 |

Intervals: 2000 bootstrap resamples of whole locations (connected groups of overlapping footprints), not pixels. Results ([`experiments/burnscar_eval_v2/`](experiments/burnscar_eval_v2/), produced by `evaluate-v2` and `figures-v2`):
- **Leakage did not inflate the headline score.** The scenes that share no ground with training score higher, not lower. The overlapping scenes are harder ones: precision 0.74 against 0.91, and burned area overestimated by 19%. This is a comparison of scenes, not a controlled experiment. The controlled test, retraining on the leak-free split (experiment M1), is prepared for Colab and not yet run.
- **U-Net against the index**, on the 175 fair-test scenes: the U-Net is better on 164 scenes and the index on 7 (Wilcoxon signed-rank p = 1.4e-28). The difference in pooled IoU is 0.28–0.39 (95% CI). Total burned area is within 0.3% of the reference (precision 0.91, recall 0.91).
- **Where it is weak** (all 264 test scenes):
  - Fire size: small fires of 1–5 km² reach IoU 0.51 (58 scenes), against 0.66 for 5–20 km² and 0.87 above 20 km².
  - Region: east of 100°W reaches 0.56 (93 scenes), against 0.84 in the west.
  - Season: spring reaches 0.53 (71 scenes) and winter 0.42 (10 scenes), against 0.84 in summer and 0.88 in autumn.
- **Failures:** 30 test scenes score below 0.3. All are listed in `summary.json`, and the 12 worst are drawn in `fig_failures.png`. Seen in the images:
  - In several, the scar is hardly visible in the post-fire image: green vegetation in winter or spring, a wetland in the Everglades, farm fields.
  - In others, the U-Net marks a different burn in the same picture, which the reference does not label. This is the case for the 0.00 fire T17SNU 2018-05-09, where the U-Net finds 9.3 km² away from the 2.9 km² reference.
- **Uncertainty is informative.** Uncertainty comes from test-time augmentation (4 flips and rotations) and the entropy of the mean probability. Confidence bands were fitted on the validation scenes and then checked on the test scenes:

  | Band | Share of test pixels | Wrong (test) | Wrong (validation) |
  |---|---|---|---|
  | High | 92.1% | 0.5% | 0.6% |
  | Medium | 5.5% | 13.9% | 14.5% |
  | Low | 2.4% | 36.8% | 37.8% |

  Ranking pixels by uncertainty separates right from wrong pixels with AUROC 0.95. Calibration error (ECE) is 0.010 for one pass and 0.008 with TTA.

**Prepared, not yet run (needs a Colab GPU and a free NASA Earthdata token):**
- Leak-free retraining (M1), indices, focal loss and strong augmentation (M2–M3).
- U-Net++ and DeepLabV3+ (M4), 3 seeds each: [`notebooks/wildfire_v2_experiments_colab.ipynb`](notebooks/wildfire_v2_experiments_colab.ipynb).
- Pre + post multi-temporal models and a Siamese U-Net (M5), plus 4-class severity trained on MTBS severity (S1): [`notebooks/wildfire_v2_temporal_severity_colab.ipynb`](notebooks/wildfire_v2_temporal_severity_colab.ipynb).

Data prepared for these:
- Leak-free location-group splits (train 526, valid 119, test 159; no shared ground between them).
- Pre-fire and +1/+2/+3-year HLS v2.0 dates, found for 801/803/804/803 of the 804 scenes.
- MTBS severity labels for 793 of the 804 scenes.

MTBS severity is itself thresholded dNBR, so a severity model trained on it learns to reproduce MTBS, not ecological damage. No V2 model result is claimed until these runs are done.

**In the web map (fire mode):**
- The Before/after, Severity (MTBS reference), Confidence and NDVI buttons each come with their own legend.
- "Details, recovery & report" opens a report for each fire:
  - areas and scores, plus a note on whether the scene shares ground with training;
  - confidence shares and MTBS severity areas;
  - NBR and NDVI curves from Sentinel-2 L2A over the burn and over an unburned ring 90 m–1 km around it, one year before and up to 3 years after the fire;
  - a print or save-as-PDF button.
- The Wildfire page has a "fairer test" dashboard with the tables and figures above.
- Made by `python scripts/wildfire.py web-v2 --root <hls_burn_scars data>`. The recovery images are for display and indicators only, not for training or scoring.

## Limitations (stated up front)

- Training labels come from **C-band** (Sentinel-1) data, while NISAR is **L-band**. Open water is dark in both, but **flooded vegetation** is bright in L-band HV (double-bounce), so the model misses it. Tested on a real NISAR scene (Mozambique, Limpopo Jan 2026): precision 0.96 but recall only ~0.33. Full solution requires retraining on L-band labels. See [`experiments/`](experiments/README.md).
- Radar shadow on steep terrain can look like water. The code supports a slope mask, but we did not use one for the Moroccan run, so such errors are not removed.
- Built during a hackathon (about 24 hours of build time), so scope is deliberately small: one event, one main model.
- The impact layer uses OpenStreetMap, whose coverage varies by region.
- **No verified accuracy for Morocco.** The benchmark results above do not prove the same performance on the Moroccan flood, and the preliminary independent check (below) is unfavourable to the model.
- **Known false alarms on the Moroccan map:** a small blob near the top-right corner (about 35.24 N, -5.77 E) and a short coastal line near Larache. The land mask uses Natural Earth, which is only accurate to a few hundred metres, so we use a 1 km coastal margin.
- The clean-up settings (coastal margin and thin-shape removal) were chosen by looking at the result, not tuned against a reference.
- Flooded vegetation and very shallow water look grey, not black, in radar, so both methods can miss them.

- **Floods only in the app.** A wildfire burn-scar model (see "Second hazard") is trained, scored on its benchmark and shown in the web map on 8 United States test fires; it has not been run on a Moroccan fire. The app's "Other disasters" page shows which pipeline steps are general and what each next hazard (earthquake, wildfire, landslide, oil spill, deforestation) would need; it is a plan and shows no results. Landslides, earthquakes, wildfire, oil spills and deforestation are the roadmap, not built and not tested: each needs labelled examples we do not have. The "Radar change" layer shows any change in radar brightness, but it is not classified by the model. The change-and-impact steps of the pipeline are not flood-specific; only the classifier is.

## Repository structure

```
under-the-clouds/
  README.md
  requirements.txt
  pytest.ini
  src/utc/
    preprocess.py   # dB, speckle filter, normalisation, tiling
    baseline.py     # Otsu threshold water mask (the baseline to beat)
    model.py        # U-Net (ResNet-34) + BCE/Dice loss
    dataset.py      # chips and the PyTorch dataset
    sen1floods11.py # download, chips, scene-level evaluation (CNN vs baselines)
    burnscar.py     # wildfire burn scars (HLS): data, NBR baseline, training, evaluation, prediction
    osm.py          # roads and villages from OpenStreetMap
    prepare.py      # radar GeoTIFFs (e.g. HyP3) -> same-grid scenes for run_event
    train.py        # training loop
    infer.py        # sliding-window prediction over a scene
    change.py       # new water = after minus before
    postprocess.py  # remove small blobs, mask steep slopes
    metrics.py      # IoU, F1, precision, recall
    impact.py       # roads and villages affected (+ OSM loader, untested)
    pipeline.py     # end-to-end run
    synthetic.py    # fake radar scenes with a known flood (for tests/demo)
    export_web.py   # writes the files the web map reads
    demo.py, event.py
  scripts/          # run_demo.py, run_event.py, train.py, sen1floods11.py, burnscar.py, fetch_osm.py, prepare_scene.py
  notebooks/        # train_colab.ipynb (flood), train_burnscar_colab.ipynb (wildfire burn scars)
  app/              # web map: before/after slider, Sentinel-1 timeline, flood layer, roads and places
    data/baseline/  # threshold-baseline result for the "Threshold baseline" view
    earth/          # textures for the Earth first screen (generated from Natural Earth outlines)
  tests/
  docs/DATA.md      # how to get the real data (checklist)
  experiments/      # supplementary NISAR experiments (Ikram): nisar_ksar/, nisar_mozambique/; burnscar_run1/ (Aya: wildfire results)
  data/, outputs/   # not committed
```

## How to run

```bash
pip install -r requirements.txt
python -m pytest                              # unit tests
python scripts/run_demo.py --out app/data     # end-to-end run on SYNTHETIC data
python -m http.server -d app 8000             # then open http://localhost:8000
```

For real data see [docs/DATA.md](docs/DATA.md). Training and real-event commands:

```bash
# 1. Training data: Sen1Floods11 hand-labelled set (about 650 MB), cut into chips
python scripts/sen1floods11.py download --root data/sen1floods11
python scripts/sen1floods11.py prepare  --root data/sen1floods11 --out data/chips

# 2. Train (use a GPU: see notebooks/train_colab.ipynb for Colab / Kaggle)
python scripts/train.py --train-dir data/chips/train --val-dir data/chips/valid --epochs 30 --out outputs/unet.pt

# 3. Compare the CNN with threshold baselines on the held-out test scenes
python scripts/sen1floods11.py evaluate --root data/sen1floods11 --split test --checkpoint outputs/unet.pt

# 3b. Harder test: a flood event (Bolivia) that is in none of train/valid/test
python scripts/sen1floods11.py download --root data/sen1floods11 --splits bolivia
python scripts/sen1floods11.py evaluate --root data/sen1floods11 --split bolivia --checkpoint outputs/unet.pt

# 4. Roads and villages for the event area (needs internet and `pip install osmnx`)
python scripts/fetch_osm.py --bbox WEST SOUTH EAST NORTH --out data/osm

# 4b. Turn per-polarisation radar GeoTIFFs (e.g. ASF HyP3 RTC) into same-grid scenes
python scripts/prepare_scene.py --before-vv B_VV.tif --before-vh B_VH.tif --after-vv A_VV.tif --after-vh A_VH.tif \
    --bbox WEST SOUTH EAST NORTH --res 30 --unit power --out data/event

# 5. Run an event
python scripts/run_event.py --before before.tif --after after.tif --linear --checkpoint outputs/unet.pt \
    --roads data/osm/roads.geojson --villages data/osm/villages.geojson --out app/data
```

### How the model is trained

We trained a U-Net with a ResNet-34 encoder (starting from ImageNet weights) on the public Sen1Floods11 dataset: 911 training chips of 256 x 256 pixels cut from 252 hand-labelled Sentinel-1 radar scenes, with the VV and VH radar bands as input and water / not-water labels as the target. Training ran for 30 epochs on a Google Colab GPU with the Adam optimiser (learning rate 1e-4, batch size 16), a combined cross-entropy and Dice loss to cope with the small share of water pixels, and flips and rotations as augmentation, and we kept the best checkpoint (epoch 29, validation IoU about 0.68). We then scored it on 90 held-out test scenes and on 15 scenes from a flood event it never saw (Bolivia), always against simple threshold baselines, and we report the results as they came out, including the smaller lead on the new event.

**Details:** U-Net with an ImageNet-pretrained ResNet-34 encoder, two input channels (VV and VH in dB, scaled from -50..1 dB to 0..1), BCE + Dice loss, Adam (learning rate 1e-4 by default), flips and rotations as augmentation, 256 x 256 chips. The best checkpoint is chosen by validation IoU, and the test split is used once at the end. Results are scored per scene, pooled over valid pixels, against two baselines: an Otsu threshold per scene, and one global threshold fitted on the training scenes (the strongest simple baseline).

### What has and has not been verified

- **Verified (89 unit tests pass: 35 flood, 7 for the burn-scar model, 47 for wildfire V2):** preprocessing, threshold baselines, metrics, change logic, clean-up, the U-Net forward pass and loss, training, sliding-window prediction, the roads/villages impact layer, GeoTIFF reading, the web export, and the Sen1Floods11 chip and evaluation code.
- **Verified against the real dataset (small sample only):** the Sen1Floods11 file layout, units and label values were checked against the official repo and a few real chips. The downloader, chip preparation, a 2-epoch CPU training run and the evaluation script ran end to end on 3 real scenes per split. The numbers from that run are meaningless (tiny data, 2 epochs).
- **Verified:** the OpenStreetMap download worked on two areas (near Merzouga, and the Ksar El Kebir area for the Moroccan event).
- **Verified:** the full training run on a Colab GPU, the benchmark and Bolivia scoring, and an end-to-end run on a real Sentinel-1 pair for the Moroccan flood. The web map shows that real result.
- **Not yet done:** a verified accuracy score on the Moroccan event against an expert flood map, a confirmed re-run of the model on the Zenodo patches (band order and units to be checked), training on NISAR L-band labels, and a check of whether the flagged roads are actually impassable.

## Team

Team "Lunar", NASA Space Apps Challenge 2026, Meknès:

- **Rabab** (repo owner): the model, training, evaluation, the pipeline and this documentation.
- **Ikram**: the real Moroccan scenes, ASF processing, running the model on them, the coastal clean-up, the road and village impact, and the web map data.
- **Aya Driouche**: the independent reference masks and the first check of the threshold baseline and the model against them; the wildfire burn-scar model (HLS Burn Scars data, NBR baseline, training and evaluation).

## AI tools disclosure

AI tools were used during the project, as required by the NASA Space Apps submission form. Claude (Anthropic) was used for: research on challenges and datasets, writing and debugging code and tests, the Colab training notebook, drafting documentation such as this README, and Claude Design for the logo and interface mockups. The team ran the code, trained the model on a Colab GPU, ran the Moroccan scenes and checked the results. No NASA logos, insignia or branding were used or generated. All results, numbers and claims in this repository must be checked by the team.

## Acknowledgements and data attribution

- NISAR is a joint mission of NASA and ISRO. NISAR data is distributed through NASA Earthdata and the Alaska Satellite Facility (ASF) DAAC. NISAR was not available for the Moroccan Jan to Feb event; it is used only in the supplementary experiments.
- Contains modified Copernicus Sentinel data (2026), processed by ASF DAAC HyP3.
- Land outline for the coastal mask: Natural Earth.
- Earth textures and the optional basemaps: NASA Blue Marble (Next Generation, with bathymetry), VIIRS Black Marble 2016, VIIRS Suomi NPP true colour of 8 Feb 2026 (the cloud layer on the Earth) and MODIS Terra true colour, via NASA GIBS (Global Imagery Browse Services) and NASA Visible Earth. We acknowledge the use of imagery provided by services from NASA's GIBS, part of NASA's Earth Science Data and Information System (ESDIS).
- Flood benchmark: Sen1Floods11 (Bonafilia et al., 2020), Sentinel-1 scenes with hand-labelled water.
- Wildfire benchmark: HLS Burn Scars (Phillips, Roy, Ankur, Ramachandran, 2023; NASA IMPACT), DOI 10.57967/hf/0956, CC BY 4.0; burn perimeters from Monitoring Trends in Burn Severity (MTBS).
- Zenodo SAR Morocco Flood Dataset (CC BY 4.0), DOI 10.5281/zenodo.22964153: independent semi-automatic water masks used for a preliminary check.
- Mozambique flood reference: Copernicus Emergency Management Service (© 2026 European Union), activation EMSR857.
- Road and village data: © OpenStreetMap contributors.
- Created for the NASA Space Apps Challenge. This is an independent team project, not an official NASA product.

## References

- NASA Space Apps Challenge: https://www.spaceappschallenge.org
- NASA Earthdata: https://www.earthdata.nasa.gov
- ASF Vertex data search: https://search.asf.alaska.edu
- Bonafilia, Tellman, Anderson, Issenberg (2020), *Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1*, CVPR Workshops. https://github.com/cloudtostreet/Sen1Floods11
- Daudt et al. (2018), *Fully Convolutional Siamese Networks for Change Detection* (background for change-detection CNNs)

## License

MIT. See the [`LICENSE`](LICENSE) file.
