"""Charts for evaluation V2: per-scene comparison, fire size, calibration, uncertainty, failure gallery."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import evaluate_v2 as ev

CORAL, SLATE, BLUE, INK, GRID = "#E8604C", "#7D8CA3", "#4A90D9", "#1F2733", "#E3E7EE"


def _style(ax, title):
    ax.set_title(title, fontsize=11, color=INK, loc="left", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=9)


def _load(eval_dir):
    eval_dir = Path(eval_dir)
    rows = [json.loads(x) for x in (eval_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    return rows, summary


def scatter(rows, out):
    import matplotlib.pyplot as plt

    t = [r for r in rows if r["split"] == "test" and r["ref_km2"] > 0]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for lf, col, lab in ((True, CORAL, "leak-free (no shared ground with training)"),
                         (False, SLATE, "overlaps a training scene")):
        s = [r for r in t if bool(r["leak_free"]) == lf]
        ax.scatter([ev.scene_iou(r, "nbr") for r in s], [ev.scene_iou(r) for r in s], s=16, alpha=0.75, c=col,
                   edgecolors="none", label=f"{lab} ({len(s)})")
    ax.plot([0, 1], [0, 1], color=INK, lw=0.8, ls="--")
    ax.text(0.62, 0.05, "NBR better", fontsize=8, color=INK)
    ax.text(0.05, 0.92, "U-Net better", fontsize=8, color=INK)
    ax.set_xlabel("NBR fire index IoU (per scene)")
    ax.set_ylabel("U-Net IoU (per scene)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, "Every test scene with a burn")
    ax.legend(fontsize=7.5, loc="lower right", frameon=False, bbox_to_anchor=(1, 0.08))
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def by_size(summary, out):
    import matplotlib.pyplot as plt

    d = summary["by_size"]
    order = [b[2] for b in ev.SIZE_BINS[1:] if b[2] in d]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    u = [d[k]["unet"]["iou"] for k in order]
    n = [d[k]["nbr"]["iou"] for k in order]
    ax.bar(x - 0.19, n, 0.38, color=SLATE, label="NBR fire index")
    ax.bar(x + 0.19, u, 0.38, color=CORAL, label="U-Net")
    for i, k in enumerate(order):
        ax.text(x[i] + 0.19, u[i] + 0.015, f"{u[i]:.2f}", ha="center", fontsize=8, color=INK)
        ax.text(x[i], -0.11, f"{d[k]['n_scenes']} scenes", ha="center", fontsize=7.5, color=SLATE)
    ax.set_xticks(x, order)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("IoU (pooled)")
    _style(ax, "Small fires are the hardest (burned area in the scene)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def calibration(summary, out):
    import matplotlib.pyplot as plt

    c = summary["calibration_test"]
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=INK, lw=0.8, ls="--", label="perfect calibration")
    for key, col, lab in (("single", SLATE, "single pass"), ("tta", CORAL, "test-time augmentation")):
        m = np.array(c[key]["mean_prob"])
        f = np.array(c[key]["burned_fraction"])
        n = np.array(c[key]["n"])
        ok = n > 200
        ax.plot(m[ok], f[ok], "o-", color=col, ms=4, lw=1.4, label=f"{lab} (ECE {c[key]['ece']:.3f})")
    ax.set_xlabel("Predicted burn probability")
    ax.set_ylabel("Share of pixels really burned")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, "Does 70 % mean 70 %? (test pixels)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def uncertainty(rows, summary, out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    centres = (np.arange(ev.N_UNC_BINS) + 0.5) / ev.N_UNC_BINS
    for split, col in (("valid", SLATE), ("test", CORAL)):
        rs = [r for r in rows if r["split"] == split and "unc_count" in r]
        if not rs:
            continue
        cnt = np.sum([r["unc_count"] for r in rs], axis=0).astype(float)
        err = np.sum([r["unc_error"] for r in rs], axis=0).astype(float)
        ok = cnt > 500
        ax.plot(centres[ok], (err / np.maximum(cnt, 1))[ok], "o-", ms=3, color=col, lw=1.3,
                label=f"{'validation' if split == 'valid' else 'test'} pixels")
    b = summary["confidence_bands"]["cutoffs"]
    ax.axvspan(0, b["high_below_bits"], color="#5FD3A0", alpha=0.15, label="high confidence")
    ax.axvspan(b["high_below_bits"], b["medium_below_bits"], color="#F2C14E", alpha=0.15, label="medium")
    ax.axvspan(b["medium_below_bits"], 1, color=CORAL, alpha=0.12, label="low")
    ax.set_xlabel("Uncertainty (entropy of the averaged probability, bits)")
    ax.set_ylabel("Share of pixels wrong")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.7)
    _style(ax, f"More uncertain pixels are wrong more often (AUROC {summary['uncertainty_auroc_test']:.2f})")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def failure_gallery(summary, root, checkpoint, out, max_rows: int = 12):
    """Every scene with IoU < 0.3 (up to max_rows): false colour, reference, U-Net, uncertainty."""
    import matplotlib.pyplot as plt

    from .. import burnscar as bs

    fails = summary["failures"][:max_rows]
    if not fails:
        return
    from .train_v2 import load_model_v2

    model, stats, feats = load_model_v2(checkpoint)
    fig, axes = plt.subplots(len(fails), 4, figsize=(9.2, 2.35 * len(fails)))
    axes = np.atleast_2d(axes)
    for row, f in zip(axes, fails):
        folder = Path(root) / ("validation" if f["split"] == "test" else "training")
        x, y = bs.load_scene(folder / f"{f['scene']}_merged.tif", folder / f"{f['scene']}.mask.tif")
        mean, _ = ev.tta_probability(model, x, stats, features=feats)
        panels = [bs.false_colour(x), np.where(y < 0, 0.5, y), mean > 0.5, ev.entropy_bits(mean)]
        titles = [f"{f['date']} · {f['sensor']}", f"reference {f['ref_km2']} km²",
                  f"U-Net IoU {f['unet_iou']:.2f} (NBR {f['nbr_iou']:.2f})", "uncertainty"]
        cmaps = [None, "gray", "Reds", "magma"]
        for ax, img, t, cm in zip(row, panels, titles, cmaps):
            ax.imshow(img, cmap=cm, vmin=0 if cm else None, vmax=1 if cm else None, interpolation="nearest")
            ax.set_title(t, fontsize=8, color=INK)
            ax.axis("off")
        row[0].text(-0.04, 0.5, f"{f['lat']:.2f}°N\n{-f['lon']:.2f}°W", transform=row[0].transAxes, rotation=90,
                    ha="right", va="center", fontsize=7.5, color=SLATE)
    n_all = len(summary["failures"])
    head = (f"All {n_all} test scenes where the U-Net scores below 0.3 IoU" if n_all <= len(fails) else
            f"The {len(fails)} worst of the {n_all} test scenes where the U-Net scores below 0.3 IoU (all are in summary.json)")
    fig.suptitle(head, fontsize=11, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_size_inches()[1]))  # keep room for the title above the first row
    fig.savefig(out, dpi=130)
    plt.close(fig)


def make_all(eval_dir, root=None, checkpoint="outputs/burnscar_unet.pt"):
    import matplotlib

    matplotlib.use("Agg")
    rows, summary = _load(eval_dir)
    d = Path(eval_dir)
    scatter(rows, d / "fig_scene_scatter.png")
    by_size(summary, d / "fig_by_size.png")
    if "calibration_test" in summary:
        calibration(summary, d / "fig_calibration.png")
        uncertainty(rows, summary, d / "fig_uncertainty.png")
    if root:
        failure_gallery(summary, root, checkpoint, d / "fig_failures.png")
    print(f"figures written to {d}")
