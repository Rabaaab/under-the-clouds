"""Build Aya Driouche's wildfire burn-scar report (PDF) from the real run files."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
WORK = Path(sys.argv[3])
RUN = REPO / "experiments" / "burnscar_run1"
ev = json.loads((RUN / "burnscar_eval.json").read_text())
info = json.loads((RUN / "run_info.json").read_text())
hist = json.loads((RUN / "burnscar_unet.history.json").read_text())

ORANGE = colors.HexColor("#D9622B")
INK = colors.HexColor("#1F2933")
GREY = colors.HexColor("#6B7280")
LIGHT = colors.HexColor("#F3F4F6")
LINE = colors.HexColor("#D1D5DB")

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=10, leading=14.5, textColor=INK, spaceAfter=7)
small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11.5, textColor=GREY)
cap = ParagraphStyle("cap", parent=small, spaceBefore=3, spaceAfter=12)
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=15, leading=19, spaceBefore=16, spaceAfter=8, textColor=INK, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=11.5, leading=15, spaceBefore=10, spaceAfter=5, textColor=INK, keepWithNext=1)
title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=22, leading=27, spaceAfter=6)
subtitle = ParagraphStyle("subtitle", parent=body, fontSize=12, leading=16, textColor=GREY, spaceAfter=4)
cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=12, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=4)


def P(t, s=body):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(t, bullet, bulletText="\u2022") for t in items]


def table(rows, widths, header=True, bold_rows=()):
    data = [[c if not isinstance(c, str) else Paragraph(c, cellb if (header and i == 0) or i in bold_rows else cell)
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), LIGHT), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK)]
    t.setStyle(TableStyle(st))
    return t


def f3(x):
    return f"{x:.3f}"


# ------------------------------------------------------------ figures
t, n = ev["test"], ev["test_new_tiles"]
metrics = ["iou", "f1", "precision", "recall"]
labels = ["IoU", "F1", "Precision", "Recall"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
for ax, split, name in ((axes[0], t, f"All test scenes ({t['n_scenes']})"), (axes[1], n, f"New places only ({n['n_scenes']})")):
    xs = range(len(metrics))
    b = [split["baseline_nbr"][m] for m in metrics]
    u = [split["unet_0.5"][m] for m in metrics]
    ax.bar([x - 0.19 for x in xs], b, 0.36, color="#9CA3AF", label="NBR fire index")
    ax.bar([x + 0.19 for x in xs], u, 0.36, color="#D9622B", label="U-Net (this work)")
    for x, v in zip(xs, b):
        ax.text(x - 0.19, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color="#4B5563")
    for x, v in zip(xs, u):
        ax.text(x + 0.19, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color="#1F2933")
    ax.set_xticks(list(xs), labels)
    ax.set_title(name, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(WORK / "bars.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 2.8))
ep = [h["epoch"] for h in hist]
ax.plot(ep, [h["train_iou"] for h in hist], color="#9CA3AF", lw=1.6, label="training IoU")
ax.plot(ep, [h["val_iou"] for h in hist], color="#D9622B", lw=2, label="validation IoU (held-out places)")
best = max(hist, key=lambda h: h["val_iou"])
ax.scatter([best["epoch"]], [best["val_iou"]], color="#D9622B", zorder=5)
ax.annotate(f"best: epoch {best['epoch']}, IoU {best['val_iou']:.3f}", (best["epoch"], best["val_iou"]),
            xytext=(-150, -32), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", color="#6B7280"))
ax.set_xlabel("epoch", fontsize=9)
ax.set_ylabel("IoU", fontsize=9)
ax.tick_params(labelsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(WORK / "curve.png", dpi=200)
plt.close(fig)


def pipeline():
    d = Drawing(17 * cm, 3.3 * cm)
    steps = ["Satellite image\nafter the fire\n(HLS, 6 bands)", "Standardise\neach band\n(train stats)", "U-Net\nResNet-34\nencoder",
             "Burn\nprobability\nper pixel", "Burned-area map\n+ polygons\n(GeoTIFF, GeoJSON)", "Roads and\nvillages hit\n(team impact step)"]
    w, gap, y, hgt = 2.45 * cm, 0.42 * cm, 0.35 * cm, 2.5 * cm
    for i, s in enumerate(steps):
        x = i * (w + gap)
        hl = i == 2
        d.add(Rect(x, y, w, hgt, rx=5, ry=5, fillColor=ORANGE if hl else LIGHT, strokeColor=ORANGE if hl else LINE, strokeWidth=0.8))
        lines = s.split("\n")
        for k, ln in enumerate(lines):
            d.add(String(x + w / 2, y + hgt / 2 + (len(lines) / 2 - k - 0.75) * 10, ln, fontName="Helvetica-Bold" if k == 0 else "Helvetica",
                         fontSize=7.6, textAnchor="middle", fillColor=colors.white if hl else INK))
        if i < len(steps) - 1:
            ax0, ay = x + w + 2, y + hgt / 2
            d.add(Line(ax0, ay, ax0 + gap - 6, ay, strokeColor=GREY, strokeWidth=1))
            d.add(Polygon([ax0 + gap - 6, ay + 2.5, ax0 + gap - 2, ay, ax0 + gap - 6, ay - 2.5], fillColor=GREY, strokeColor=GREY))
    return d


# ------------------------------------------------------------ document
def on_page(c, doc):
    c.saveState()
    c.setFont("Helvetica", 8)
    c.setFillColor(GREY)
    c.drawString(2 * cm, 1.2 * cm, "Under the Clouds \u2014 wildfire burn-scar model \u2014 Aya Driouche")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    c.setStrokeColor(ORANGE)
    c.setLineWidth(2)
    c.line(2 * cm, A4[1] - 1.3 * cm, A4[0] - 2 * cm, A4[1] - 1.3 * cm)
    c.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title="Mapping wildfire burn scars with a U-Net", author="Aya Driouche",
                        subject="Under the Clouds, NASA Space Apps Challenge 2026: second hazard, wildfire burn scars")
W = A4[0] - 4 * cm
S = []

S += [Spacer(1, 0.6 * cm), P("Mapping wildfire burn scars with a U-Net", title),
      P("A second hazard for <i>Under the Clouds</i> (NASA Space Apps Challenge 2026, Mekn\u00e8s)", subtitle),
      P("Aya Driouche \u00b7 December 2026", subtitle), Spacer(1, 0.4 * cm)]

kp = Table([[P(f"<b>{ev['test']['unet_0.5']['iou']:.2f}</b>", ParagraphStyle("k", parent=body, fontSize=24, leading=28, textColor=ORANGE, alignment=TA_CENTER)),
             P(f"<b>{ev['test']['baseline_nbr']['iou']:.2f}</b>", ParagraphStyle("k2", parent=body, fontSize=24, leading=28, textColor=GREY, alignment=TA_CENTER)),
             P(f"<b>{ev['test_new_tiles']['unet_0.5']['iou']:.2f}</b>", ParagraphStyle("k3", parent=body, fontSize=24, leading=28, textColor=ORANGE, alignment=TA_CENTER)),
             P(f"<b>{ev['test']['unet_0.5']['recall'] * 100:.0f}%</b>", ParagraphStyle("k4", parent=body, fontSize=24, leading=28, textColor=ORANGE, alignment=TA_CENTER))],
            [P("U-Net IoU on 264 test scenes", ParagraphStyle("kc", parent=small, alignment=TA_CENTER)),
             P("Fire index (NBR) IoU, same scenes", ParagraphStyle("kc", parent=small, alignment=TA_CENTER)),
             P("U-Net IoU on places never seen in training", ParagraphStyle("kc", parent=small, alignment=TA_CENTER)),
             P("of burned pixels found (index: 56%)", ParagraphStyle("kc", parent=small, alignment=TA_CENTER))]],
           colWidths=[W / 4] * 4)
kp.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ("LINEAFTER", (0, 0), (2, -1), 0.5, colors.white)]))
S += [kp, Spacer(1, 0.3 * cm)]

S += [P("Summary", h1),
      P("Our team project <i>Under the Clouds</i> maps floods from satellite radar with a convolutional neural network (CNN) and reports the roads "
        "and villages affected. My part adds a <b>second hazard: wildfires</b>. I trained a CNN that looks at one satellite image taken after a fire "
        "and marks, pixel by pixel, the land that burned. It uses the same U-Net design as the team's flood model, adapted to six optical bands, "
        "and it is trained on NASA's public <b>HLS Burn Scars</b> dataset (804 scenes with burn areas outlined by the US Monitoring Trends in Burn "
        "Severity programme)."),
      P(f"I compared it with the method fire analysts commonly use, a cut-off on the <b>Normalized Burn Ratio</b> (NBR). On 264 test scenes that "
        f"were never used for training or tuning, the U-Net reaches an IoU of <b>{t['unet_0.5']['iou']:.3f}</b> against <b>{t['baseline_nbr']['iou']:.3f}</b> "
        f"for the index. On the 70 test scenes from places the model never saw, it still reaches <b>{n['unet_0.5']['iou']:.3f}</b> (index: "
        f"{n['baseline_nbr']['iou']:.3f}), so it has learned what a burn looks like, not where the training fires were. The model's output can go "
        "straight into the team's roads-and-villages step."),
      ]

S += [P("1. The problem", h1),
      P("After a wildfire, emergency services, forest agencies and local authorities need to know quickly <b>how much land burned and where</b>: to "
        "send help, estimate losses, plan replanting, and warn people living downhill. Mapping a burn on the ground takes days and can be "
        "dangerous. Satellites see the whole area at once, but someone still has to turn the image into a map."),
      P("Burns also create the next disaster. A burned slope has lost the plants and roots that held the soil and slowed the water, so the first "
        "heavy rains after a fire often cause <b>floods and mudflows</b>. This is why wildfires fit our project: the same villages and roads that our "
        "flood model watches can be threatened by a burn upstream."),
      P("Morocco has large forest fires most summers, for example in July 2022 near Larache and Ksar El Kebir, the same area as our team's "
        "flood case study. A tool that maps a burn automatically from free NASA images would help there, once it has been tested on Moroccan fires "
        "(see section 6)."),
      ]

S += [P("2. Data", h1),
      P("<b>HLS Burn Scars</b> (NASA IMPACT; Phillips, Roy, Ankur and Ramachandran, 2023; DOI 10.57967/hf/0956; licence CC BY 4.0). The images "
        "come from NASA's <b>Harmonized Landsat and Sentinel-2</b> (HLS) product, which merges Landsat 8/9 and Sentinel-2 into one consistent "
        "30 m record. I checked every file myself before training; the facts below are from that check."),
      table([["Item", "Value"],
             ["Scenes", "804 scenes of 512 \u00d7 512 pixels (about 15 \u00d7 15 km each), 30 m pixels, United States, fires of 2018 to 2021"],
             ["Input bands (6)", "Blue, Green, Red, near infrared (NIR), shortwave infrared 1 and 2 (SWIR 1, SWIR 2), already in reflectance (0 to 1)"],
             ["Labels", "1 = burned, 0 = not burned, \u22121 = missing data (not scored). Only these three values occur in all 804 masks"],
             ["Where labels come from", "Fire perimeters from the Monitoring Trends in Burn Severity (MTBS) programme, with burn presence checked by hand"],
             ["Burned share", "About 11% of pixels (dataset card), so most pixels are not burned and the classes are unbalanced"]],
            [3.6 * cm, W - 3.6 * cm]),
      Spacer(1, 6),
      P("<b>Why these bands.</b> Healthy plants reflect a lot of near-infrared light; burned land reflects little near-infrared and more shortwave "
        "infrared (charcoal, ash and bare soil). Giving the model all six bands lets it learn this and more on its own."),
      P("2.1 How I split the data (so the test is fair)", h2),
      P("The dataset comes in two folders, <i>training</i> (540 scenes) and <i>validation</i> (264 scenes). I never tuned anything on the second "
        "folder: it is my <b>test set</b>, scored once at the end. To choose the best model during training I needed my own validation set, which I "
        "cut out of the training folder. I held out <b>whole HLS tiles</b> (a tile is a fixed 110 km square on the ground), so the same place "
        "photographed on another date cannot appear in both training and validation and make the model look better than it is."),
      table([["Split", "Scenes", "Tiles (places)", "Used for"],
             ["Train", "459", "259", "learning the model weights; fitting the NBR cut-off"],
             ["Validation", "81", "44", "choosing the best epoch and the probability cut-off"],
             ["Test", "264", "186", "final score, once"],
             ["Test, new places only", "70", "62", "part of the test set whose tiles never appear in the training folder: the harder check"]],
            [3.6 * cm, 1.8 * cm, 2.6 * cm, W - 8 * cm]),
      ]

S += [P("3. Method", h1),
      KeepTogether([pipeline(), P("Figure 1. From a satellite image to a list of affected roads and villages. The CNN (orange) is my trained model; "
                                  "the last step is the team's existing impact code.", cap)]),
      P("3.1 The baseline to beat: the Normalized Burn Ratio", h2),
      P("NBR = (NIR \u2212 SWIR2) / (NIR + SWIR2). It is high on healthy vegetation and low on burned land. A pixel is called burned when its NBR "
        f"is below a cut-off. To make this baseline as strong as possible, I did not guess the cut-off: I tried every value from \u22121 to 1 in "
        f"steps of 0.01 on all 459 training scenes and kept the one with the best IoU. The best cut-off is <b>{ev['nbr_threshold']:.2f}</b> "
        f"(training IoU {ev['nbr_train_iou']:.3f}). If a CNN cannot beat this, it is not worth using."),
      P("3.2 The CNN: a U-Net", h2),
      P("A <b>U-Net</b> is a CNN built for image segmentation (one answer per pixel). Its first half, the <i>encoder</i>, shrinks the image step by "
        "step and learns features, from edges and colours to whole shapes. Its second half, the <i>decoder</i>, grows the result back to full size, "
        "and <i>skip connections</i> carry fine detail across so that burn edges stay sharp. Unlike the index, which looks at one pixel at a time, "
        "the U-Net looks at each pixel together with its surroundings."),
      table([["Choice", "What I used", "Why"],
             ["Encoder", "ResNet-34, pre-trained on ImageNet photos", "starts from general visual features, so 459 scenes are enough"],
             ["Input", "6 bands, each standardised with the mean and standard deviation of the training scenes",
              "puts all bands on the same scale; the statistics are saved inside the model file"],
             ["Output", "one value per pixel, turned into a burn probability (0 to 1)", "burned if above a cut-off (0.5 by default)"],
             ["Loss", "binary cross-entropy + Dice loss, missing-data pixels ignored", "Dice stops the model from ignoring the rare burned class"],
             ["Optimiser", "AdamW, learning rate 3\u00d710<super>\u22124</super>, cosine schedule, batch 8, 40 epochs", "standard, stable settings"],
             ["Augmentation", "random 256 \u00d7 256 crops, flips and 90\u00b0 rotations", "more variety from the same scenes; burns have no fixed orientation"],
             ["Model selection", "keep the epoch with the best validation IoU", "never looks at the test set"]],
            [2.6 * cm, 6.6 * cm, W - 9.2 * cm]),
      Spacer(1, 6),
      P("3.3 How I scored it", h2),
      P("Every method is scored on exactly the same pixels (missing data excluded), with counts added up over all scenes: true positives (TP, burned "
        "and found), false positives (FP, false alarms) and false negatives (FN, missed burns)."),
      table([["Metric", "Formula", "Meaning"],
             ["IoU", "TP / (TP + FP + FN)", "overlap between the predicted and the real burn; the main score"],
             ["Precision", "TP / (TP + FP)", "of what the method calls burned, how much really is"],
             ["Recall", "TP / (TP + FN)", "of what really burned, how much the method finds"],
             ["F1", "2TP / (2TP + FP + FN)", "balance of precision and recall"]],
            [2.6 * cm, 4.2 * cm, W - 6.8 * cm]),
      Spacer(1, 6),
      P("Fair-comparison rules: the NBR cut-off is fitted on the training scenes; the U-Net's probability cut-off is tuned on the validation scenes; "
        "both are then scored <b>once</b> on the test scenes."),
      ]

S += [P("4. Training", h1),
      P(f"Training ran on a free Google Colab GPU (NVIDIA Tesla T4), with PyTorch {info['versions']['torch'].split('+')[0]} and "
        f"segmentation-models-pytorch {info['versions']['segmentation_models_pytorch']}. The best model came at epoch {best['epoch']} with a validation "
        f"IoU of {best['val_iou']:.3f}. The validation curve flattens after about epoch 30, and the gap to the training IoU (about 0.87) is small, so "
        "the model is not badly over-fitting."),
      Image(str(WORK / "curve.png"), width=W, height=W * 2.8 / 8),
      P("Figure 2. IoU per epoch on the training scenes and on the held-out validation places.", cap),
      ]

S += [P("5. Results", h1),
      P("All numbers below are copied from the evaluation file of the run (experiments/burnscar_run1/burnscar_eval.json)."),
      P(f"5.1 All {t['n_scenes']} test scenes", h2),
      table([["Method", "IoU", "F1", "Precision", "Recall"],
             [f"NBR fire index (burned if NBR < {ev['nbr_threshold']:.2f})"] + [f3(t["baseline_nbr"][m]) for m in metrics],
             ["<b>U-Net, cut-off 0.5</b>"] + [f"<b>{f3(t['unet_0.5'][m])}</b>" for m in metrics],
             [f"U-Net, cut-off tuned on validation ({ev['unet_cutoff_tuned_on_valid']})"] + [f3(t["unet_tuned"][m]) for m in metrics]],
            [7.4 * cm] + [(W - 7.4 * cm) / 4] * 4),
      P(f"5.2 The {n['n_scenes']} test scenes from places never seen in training", h2),
      table([["Method", "IoU", "F1", "Precision", "Recall"],
             ["NBR fire index"] + [f3(n["baseline_nbr"][m]) for m in metrics],
             ["<b>U-Net, cut-off 0.5</b>"] + [f"<b>{f3(n['unet_0.5'][m])}</b>" for m in metrics],
             ["U-Net, cut-off tuned on validation"] + [f3(n["unet_tuned"][m]) for m in metrics]],
            [7.4 * cm] + [(W - 7.4 * cm) / 4] * 4),
      Spacer(1, 8),
      Image(str(WORK / "bars.png"), width=W, height=W * 3.1 / 9),
      P("Figure 3. The U-Net (orange) against the NBR fire index (grey) on every metric.", cap),
      P("5.3 What the numbers say", h2),
      *bullets([
          f"<b>The CNN clearly wins.</b> IoU {t['unet_0.5']['iou']:.2f} against {t['baseline_nbr']['iou']:.2f}. It finds "
          f"{t['unet_0.5']['recall'] * 100:.0f}% of the burned pixels where the index finds {t['baseline_nbr']['recall'] * 100:.0f}%, and at the same "
          f"time it makes fewer false alarms (precision {t['unet_0.5']['precision']:.2f} against {t['baseline_nbr']['precision']:.2f}).",
          f"<b>It works on new places.</b> On places it never saw, the U-Net loses only {t['unet_0.5']['iou'] - n['unet_0.5']['iou']:.3f} IoU, "
          f"while the index drops more ({t['baseline_nbr']['iou'] - n['baseline_nbr']['iou']:.3f}). The typical (median) scene scores "
          f"{t['unet_scene_iou_median']:.2f} IoU on all test scenes and {n['unet_scene_iou_median']:.2f} on new places.",
          "<b>The default cut-off is fine.</b> Tuning the probability cut-off on validation (0.6 instead of 0.5) changes the test IoU by less than "
          "0.001, so the model's probabilities are already well balanced.",
          "<b>Why the CNN does better.</b> The index judges each pixel alone, so shadows, dark soil and partly burned pixels break the map into holes "
          "and speckle. The U-Net uses the shape and context around each pixel and draws whole, clean burn scars (Figure 4).",
      ]),
      Image(str(REPO / "docs" / "burnscar_examples.png"), width=W, height=W),
      P("Figure 4. Four test scenes picked at random. Columns: false-colour image (burns look red-brown), the MTBS reference, the NBR index, the "
        "U-Net; each map shows its IoU for that scene. In rows 1 and 3 both methods also mark a second burn that the reference does not label "
        "(each scene only labels its central fire), which the score counts as a false alarm. Row 2 shows a real U-Net false alarm at the "
        "bottom edge.", cap),
      ]

S += [P("6. Limits (what this does not show yet)", h1),
      *bullets([
          "<b>Only United States fires.</b> All scenes are from the US. Moroccan forests, soils and fire types differ, so performance in Morocco is "
          "unknown until the model is tested on a Moroccan fire with a reference map.",
          "<b>One image, after the fire.</b> The model never sees the area before the fire, so it can confuse a fresh burn with other dark bare ground "
          "(dark soil, deep shadow, ploughed fields). A before-and-after version would reduce this.",
          "<b>Labels are imperfect.</b> MTBS perimeters can include unburned islands inside a fire, and each scene labels only its central fire: other "
          "burns in the picture count as false alarms, so the scores are slightly pessimistic for both methods.",
          "<b>Clouds.</b> Optical images cannot see through cloud or thick smoke. This is where the team's radar work matters: radar sees through "
          "both, and a radar burn model is a natural next step.",
          "<b>One training run.</b> I trained once, with one random seed. Repeating with other seeds would show how much the score varies.",
      ]),
      ]

S += [P("7. What I built and how it fits the project", h1),
      P("Everything is in the team repository and reuses the team's code (the same U-Net builder, loss, metrics and sliding-window prediction), so "
        "the wildfire model behaves like the flood model."),
      table([["File", "What it does"],
             ["src/utc/burnscar.py", "downloads the data, pairs images and masks, splits by tile, the NBR baseline, training, evaluation, example "
                                    "figure, and prediction on any image"],
             ["scripts/burnscar.py", "command line: download, splits, train, evaluate, predict"],
             ["notebooks/train_burnscar_colab.ipynb", "the Colab notebook I trained with; its last cell saves every result in one zip and keeps the "
                                                      "model on Google Drive"],
             ["tests/test_burnscar.py", "7 automatic tests with small fake files built like the real ones (all 42 project tests pass)"],
             ["experiments/burnscar_run1/", "the results of the run: scores, training history, logs, settings, figures"],
             ["app/index.html, app/data/fire/", "the wildfire mode and page of the web map, and its data (made by the export-web command)"]],
            [6.4 * cm, W - 6.4 * cm]),
      Spacer(1, 6),
      P("The <b>predict</b> command takes any 6-band HLS image (free from NASA Earthdata) and writes the burned area as a map (GeoTIFF) and as "
        "polygons (GeoJSON) with the burned area in km<super>2</super>. These polygons are in the same format as the flood polygons, so the team's "
        "impact code can list the roads and villages inside or near a burn without changes."),
      P("<b>In the team's web map.</b> I added a wildfire mode to the team's map. The \u201cWildfire model\u201d button on the Earth screen "
        "opens 8 test fires from places never seen in training, picked at random (not by score). For each fire the map shows the satellite "
        "image, my U-Net's burned area, the real burn perimeter and the NBR index, with a slider to compare them and the IoU of both methods. A "
        "new \u201cWildfire\u201d page explains the model and its results, and the \u201cOther disasters\u201d page now lists wildfire as built."),
      ]

S += [P("8. Next steps", h1),
      *bullets([
          "Test the model on a Moroccan fire (for example Larache, July 2022) with an HLS image from NASA Earthdata, and compare it with an official "
          "burn map if one is available.",
          "Combine with the flood model: flag villages that sit below a fresh burn, where floods and mudflows are more likely after rain.",
          "Train a before-and-after version and a radar version (Sentinel-1) that works through cloud and smoke.",
          "Repeat training with several random seeds and report the spread.",
      ]),
      ]

S += [P("References and data credits", h1),
      *[P(r, small) for r in [
          "Phillips, C., Roy, S., Ankur, K., Ramachandran, R. (2023). <i>HLS Foundation Burnscars Dataset</i>. NASA IMPACT. DOI 10.57967/hf/0956. CC BY 4.0.",
          "Masek, J. et al. <i>Harmonized Landsat and Sentinel-2 (HLS)</i>, NASA. https://hls.gsfc.nasa.gov",
          "Monitoring Trends in Burn Severity (MTBS), USGS and USDA Forest Service. https://mtbs.gov",
          "Ronneberger, O., Fischer, P., Brox, T. (2015). <i>U-Net: Convolutional Networks for Biomedical Image Segmentation</i>. MICCAI.",
          "He, K., Zhang, X., Ren, S., Sun, J. (2016). <i>Deep Residual Learning for Image Recognition</i> (ResNet). CVPR.",
          "Key, C. H., Benson, N. C. (2006). <i>Landscape Assessment: Ground measure of severity and remote sensing of fire severity, the Normalized "
          "Burn Ratio</i>. USDA Forest Service, RMRS-GTR-164-CD.",
          "Iakubovskii, P. <i>Segmentation Models PyTorch</i>. https://github.com/qubvel/segmentation_models.pytorch",
      ]],
      Spacer(1, 8),
      P("<b>AI tools.</b> As for the rest of the team project, Claude (Anthropic) helped write and test the code, the training notebook and this report. "
        "I ran the training and the evaluation, and the numbers in this report are copied from the files that run produced. This is an independent "
        "student team project, not an official NASA product.", small),
      ]

doc.build(S, onFirstPage=on_page, onLaterPages=on_page)
print("written", OUT)
