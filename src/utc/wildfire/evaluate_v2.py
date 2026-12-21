"""Evaluation V2 of the burn-scar model: per scene, leak-free, with confidence intervals and uncertainty.

Same pixel rules as V1 (`utc.burnscar.evaluate`): masks 1/0 scored, -1 ignored, U-Net cut-off 0.5, NBR cut-off
fitted on the train scenes. What is new:

* every test scene gets its own row (counts, areas, metadata), so results can be broken down and checked;
* scenes are grouped by **location** (footprints that overlap, any date or tile), and a test scene is
  "leak-free" only if its footprint touches no train/validation scene;
* 95 % bootstrap intervals resample location groups, not pixels;
* uncertainty from test-time augmentation (flips/rotations): per-pixel entropy of the mean probability,
  confidence bands fixed on the validation scenes and then checked on test;
* calibration (reliability, expected calibration error) for the plain and the augmented probabilities.
"""

from __future__ import annotations

import json
import math
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .. import burnscar as bs
from ..metrics import confusion, scores_from_counts

PIXEL_KM2 = 0.03 * 0.03  # HLS pixels are 30 m
N_UNC_BINS = 50  # binary entropy in bits, 0..1
N_CAL_BINS = 20  # probability, 0..1
SIZE_BINS = [(0.0, 0.0, "no burn"), (0.0, 1.0, "< 1 km²"), (1.0, 5.0, "1-5 km²"), (5.0, 20.0, "5-20 km²"),
             (20.0, math.inf, "> 20 km²")]


# ---------------------------------------------------------------- scene metadata and location groups


def scene_meta(img_path) -> dict:
    """Tile, date, sensor and footprint (lon/lat box) of an HLS Burn Scars scene."""
    import rasterio
    from rasterio.warp import transform_bounds

    name = Path(img_path).name
    m = re.search(r"HLS\.(S30|L30)\.(T\w{5})\.(\d{4})(\d{3})\.", name)
    if not m:
        raise ValueError(f"not an HLS scene name: {name}")
    sensor, tile, year, doy = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
    d = date(year, 1, 1) + timedelta(days=doy - 1)
    with rasterio.open(img_path) as src:
        w, s, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return {"scene": name.replace("_merged.tif", ""), "tile": tile, "sensor": sensor, "date": d.isoformat(),
            "year": year, "month": d.month, "bounds": [w, s, e, n], "lat": (s + n) / 2, "lon": (w + e) / 2}


def _box(b):
    from shapely.geometry import box

    return box(*b)


def location_groups(bounds: list) -> list[int]:
    """Group id per footprint: footprints that overlap (directly or through a chain) share a group."""
    from shapely.strtree import STRtree

    geoms = [_box(b) for b in bounds]
    parent = list(range(len(geoms)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = STRtree(geoms)
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j != i and g.intersection(geoms[j]).area > 0:
                parent[find(i)] = find(j)
    roots = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(geoms))]


def overlaps_any(bounds: list, others: list) -> list[float]:
    """Largest overlap (fraction of each footprint's area) with any footprint in `others`."""
    from shapely.strtree import STRtree

    og = [_box(b) for b in others]
    tree = STRtree(og)
    out = []
    for b in bounds:
        g = _box(b)
        fr = [g.intersection(og[int(j)]).area / g.area for j in tree.query(g)]
        out.append(max(fr, default=0.0))
    return out


# ---------------------------------------------------------------- uncertainty from test-time augmentation


def _dihedral(a: np.ndarray, k: int) -> np.ndarray:
    """k in 0..7: rotation by 90°·(k % 4), then a horizontal flip if k >= 4 (last two axes)."""
    a = np.rot90(a, k % 4, axes=(-2, -1))
    return a[..., ::-1] if k >= 4 else a


def _undihedral(a: np.ndarray, k: int) -> np.ndarray:
    if k >= 4:
        a = a[..., ::-1]
    return np.rot90(a, -(k % 4), axes=(-2, -1))


def tta_probability(model, x: np.ndarray, stats: dict, ks=(0, 2, 4, 6), device: str = "cpu",
                    features: str = "bands6"):
    """(mean, std) of the burn probability over the given flips/rotations of the scene."""
    from .train_v2 import predict_probability_v2

    probs = []
    for k in ks:
        xk = np.ascontiguousarray(_dihedral(x, k))
        probs.append(np.ascontiguousarray(_undihedral(predict_probability_v2(model, xk, stats, features, device), k)))
    p = np.stack(probs)
    return p.mean(0), p.std(0)


def entropy_bits(p: np.ndarray) -> np.ndarray:
    """Binary entropy in bits: 0 = certain, 1 = a coin flip."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


# ---------------------------------------------------------------- one scene


def scene_record(model, stats, img, mask, nbr_threshold: float, device: str = "cpu", tta: bool = True,
                 features: str = "bands6") -> dict:
    """Counts, areas and histograms for one scene (U-Net single pass, U-Net with TTA, NBR)."""
    from .train_v2 import predict_probability_v2

    x, y = bs.load_scene(img, mask)
    truth, valid = y == 1, y >= 0
    prob = predict_probability_v2(model, x, stats, features, device)
    rec = {
        "valid_px": int(valid.sum()),
        "ref_km2": float(truth[valid].sum() * PIXEL_KM2),
        "unet": confusion(prob > 0.5, truth, valid),
        "nbr": confusion(bs.nbr_mask(x, nbr_threshold), truth, valid),
        "cal_single": _cal_hist(prob[valid], truth[valid]),
    }
    rec["unet_km2"] = (rec["unet"]["tp"] + rec["unet"]["fp"]) * PIXEL_KM2
    rec["nbr_km2"] = (rec["nbr"]["tp"] + rec["nbr"]["fp"]) * PIXEL_KM2
    if tta:
        mean, std = tta_probability(model, x, stats, device=device, features=features)
        u = entropy_bits(mean)
        pred = mean > 0.5
        rec["unet_tta"] = confusion(pred, truth, valid)
        rec["cal_tta"] = _cal_hist(mean[valid], truth[valid])
        err = (pred != truth)[valid]
        ub = np.minimum((u[valid] * N_UNC_BINS).astype(int), N_UNC_BINS - 1)
        rec["unc_count"] = np.bincount(ub, minlength=N_UNC_BINS).tolist()
        rec["unc_error"] = np.bincount(ub, weights=err, minlength=N_UNC_BINS).astype(int).tolist()
        rec["tta_std_mean"] = float(std[valid].mean()) if valid.any() else 0.0
    return rec


def _cal_hist(p: np.ndarray, t: np.ndarray) -> dict:
    b = np.minimum((p * N_CAL_BINS).astype(int), N_CAL_BINS - 1)
    return {"n": np.bincount(b, minlength=N_CAL_BINS).tolist(),
            "pos": np.bincount(b, weights=t, minlength=N_CAL_BINS).astype(int).tolist(),
            "psum": np.bincount(b, weights=p, minlength=N_CAL_BINS).tolist()}


# ---------------------------------------------------------------- aggregation


def pooled(rows: list, key: str = "unet") -> dict:
    """Pooled scores over rows: IoU, Dice(=F1), precision, recall, false-positive and false-negative rates."""
    c = {k: sum(r[key][k] for r in rows) for k in ("tp", "fp", "fn", "tn")}
    s = scores_from_counts(c)
    s["dice"] = s["f1"]
    s["fpr"] = c["fp"] / max(c["fp"] + c["tn"], 1)
    s["fnr"] = c["fn"] / max(c["fn"] + c["tp"], 1)
    ref = sum(r["ref_km2"] for r in rows)
    est = sum(r[f"{key}_km2"] if f"{key}_km2" in r else (r[key]["tp"] + r[key]["fp"]) * PIXEL_KM2 for r in rows)
    s["ref_km2"], s["est_km2"] = ref, est
    s["area_error_pct"] = 100.0 * (est - ref) / ref if ref else float("nan")
    s["n_scenes"] = len(rows)
    return s


def scene_iou(r: dict, key: str = "unet") -> float:
    """Per-scene IoU; NaN when the scene has no burned reference pixel (IoU is undefined there)."""
    c = r[key]
    return float("nan") if c["tp"] + c["fn"] == 0 else c["tp"] / (c["tp"] + c["fp"] + c["fn"])


def bootstrap(rows: list, stat, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % interval of stat(rows), resampling whole location groups (column 'group')."""
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        sample = [r for i in pick for r in groups[keys[i]]]
        vals.append(stat(sample))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def calibration(rows: list, key: str) -> dict:
    """Reliability table and expected calibration error from per-scene histograms."""
    n = np.sum([r[key]["n"] for r in rows], axis=0).astype(float)
    pos = np.sum([r[key]["pos"] for r in rows], axis=0)
    psum = np.sum([r[key]["psum"] for r in rows], axis=0)
    conf = np.divide(psum, n, out=np.zeros_like(n), where=n > 0)
    freq = np.divide(pos, n, out=np.zeros_like(n), where=n > 0)
    ece = float(np.sum(n * np.abs(conf - freq)) / max(n.sum(), 1))
    return {"mean_prob": conf.tolist(), "burned_fraction": freq.tolist(), "n": n.astype(int).tolist(), "ece": ece}


def confidence_bands(rows: list, high_max_error: float = 0.05, low_min_error: float = 0.30,
                     min_pixels: int = 1000) -> dict:
    """Entropy cut-offs from the error rate *at* each uncertainty level, fitted on validation rows only.

    'high' ends at the first entropy bin whose pixels were wrong more than `high_max_error` of the time;
    'low' starts at the first bin wrong more than `low_min_error` of the time. Bins with fewer than
    `min_pixels` pixels are skipped (too few to estimate a rate). Error rates are made non-decreasing first.
    """
    cnt = np.sum([r["unc_count"] for r in rows], axis=0).astype(float)
    err = np.sum([r["unc_error"] for r in rows], axis=0).astype(float)
    rate = np.where(cnt >= min_pixels, np.divide(err, cnt, out=np.zeros_like(cnt), where=cnt > 0), np.nan)
    rate = np.fmax.accumulate(np.nan_to_num(rate, nan=0.0))
    edges = np.arange(N_UNC_BINS) / N_UNC_BINS  # lower edge of each bin
    above_h = np.nonzero(rate > high_max_error)[0]
    above_l = np.nonzero(rate > low_min_error)[0]
    hb = float(edges[above_h[0]]) if len(above_h) else 1.0
    lb = float(edges[above_l[0]]) if len(above_l) else 1.0
    return {"high_below_bits": hb, "medium_below_bits": max(lb, hb),
            "rule": f"high: bins wrong <= {high_max_error:.0%} on validation; low: bins wrong > {low_min_error:.0%}"}


def band_report(rows: list, bands: dict) -> dict:
    """Share of pixels and error rate in the high / medium / low confidence bands."""
    cnt = np.sum([r["unc_count"] for r in rows], axis=0).astype(float)
    err = np.sum([r["unc_error"] for r in rows], axis=0).astype(float)
    lower = np.arange(N_UNC_BINS) / N_UNC_BINS
    hb, mb = bands["high_below_bits"], bands["medium_below_bits"]
    sel = {"high": lower < hb - 1e-9, "medium": (lower >= hb - 1e-9) & (lower < mb - 1e-9), "low": lower >= mb - 1e-9}
    tot = max(cnt.sum(), 1)
    return {k: {"pixel_share": float(cnt[m].sum() / tot),
                "error_rate": float(err[m].sum() / cnt[m].sum()) if cnt[m].sum() else float("nan")}
            for k, m in sel.items()}


def uncertainty_auroc(rows: list) -> float:
    """How well entropy ranks wrong pixels above right ones (0.5 = no better than chance)."""
    cnt = np.sum([r["unc_count"] for r in rows], axis=0).astype(float)
    err = np.sum([r["unc_error"] for r in rows], axis=0).astype(float)
    ok = cnt - err
    # Mann-Whitney with ties inside a bin counted as half
    ok_below = np.concatenate([[0], np.cumsum(ok)[:-1]])
    num = float(np.sum(err * (ok_below + 0.5 * ok)))
    den = float(err.sum() * ok.sum())
    return num / den if den else float("nan")


def size_bin(km2: float) -> str:
    if km2 == 0:
        return SIZE_BINS[0][2]
    for lo, hi, name in SIZE_BINS[1:]:
        if lo < km2 <= hi:
            return name
    return SIZE_BINS[-1][2]


def season(month: int) -> str:
    return {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer",
            8: "summer"}.get(month, "autumn")


def summarise(rows: list, valid_rows: list, n_boot: int = 2000) -> dict:
    """Everything the report and the dashboard need, from per-scene rows."""
    out: dict = {}
    subsets = {"test_all": rows, "test_new_tiles": [r for r in rows if r["new_tile"]],
               "test_leak_free": [r for r in rows if r["leak_free"]],
               "test_overlapping_train": [r for r in rows if not r["leak_free"]]}
    for name, rs in subsets.items():
        if not rs:
            continue
        d = {}
        for key in ("unet", "unet_tta", "nbr"):
            if key in rs[0]:
                d[key] = pooled(rs, key)
                d[key]["iou_ci95"] = bootstrap(rs, lambda s, k=key: pooled(s, k)["iou"], n_boot)
                ious = [scene_iou(r, key) for r in rs]
                d[key]["scene_iou_median"] = float(np.nanmedian(ious))
        d["unet_minus_nbr_iou_ci95"] = bootstrap(rs, lambda s: pooled(s, "unet")["iou"] - pooled(s, "nbr")["iou"],
                                                 n_boot)
        d["n_location_groups"] = len({r["group"] for r in rs})
        out[name] = d

    lf = subsets["test_leak_free"]
    out["paired_scene_test_leak_free"] = _paired(lf)
    for field, fn in (("size", lambda r: size_bin(r["ref_km2"])), ("sensor", lambda r: r["sensor"]),
                      ("season", lambda r: season(r["month"])), ("year", lambda r: str(r["year"])),
                      ("region", lambda r: "west of 100°W" if r["lon"] < -100 else "east of 100°W")):
        groups: dict = {}
        for r in rows:
            groups.setdefault(fn(r), []).append(r)
        out[f"by_{field}"] = {k: {"n_scenes": len(v), "unet": _short(pooled(v, "unet")), "nbr": _short(pooled(v, "nbr")),
                                  "scene_iou_median": float(np.nanmedian([scene_iou(r) for r in v]))
                                  if any(r["ref_km2"] > 0 for r in v) else None}
                              for k, v in sorted(groups.items())}
    if rows and "cal_tta" in rows[0]:
        out["calibration_test"] = {"single": calibration(rows, "cal_single"), "tta": calibration(rows, "cal_tta")}
        bands = confidence_bands(valid_rows) if valid_rows else confidence_bands(rows)
        out["confidence_bands"] = {"fitted_on": "validation" if valid_rows else "test (no validation rows)",
                                   "cutoffs": bands, "validation": band_report(valid_rows, bands) if valid_rows else None,
                                   "test": band_report(rows, bands)}
        out["uncertainty_auroc_test"] = uncertainty_auroc(rows)
    out["failures"] = sorted(
        [{"scene": r["scene"], "split": r["split"], "ref_km2": round(r["ref_km2"], 2),
          "unet_km2": round(r["unet_km2"], 2), "unet_iou": round(scene_iou(r), 3),
          "nbr_iou": round(scene_iou(r, "nbr"), 3), "sensor": r["sensor"], "date": r["date"], "lat": round(r["lat"], 3),
          "lon": round(r["lon"], 3)} for r in rows if r["ref_km2"] > 0 and scene_iou(r) < 0.3],
        key=lambda f: f["unet_iou"])
    out["false_alarms_no_burn_scenes"] = sorted(
        [{"scene": r["scene"], "unet_km2": round(r["unet_km2"], 2), "nbr_km2": round(r["nbr_km2"], 2)}
         for r in rows if r["ref_km2"] == 0], key=lambda f: -f["unet_km2"])
    return out


def _short(s: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()
            if k in ("iou", "precision", "recall", "f1", "fpr", "fnr", "area_error_pct")}


def _paired(rows: list) -> dict:
    """Wilcoxon signed-rank test, U-Net vs NBR per-scene IoU, scenes with burned reference only."""
    from scipy.stats import wilcoxon

    pairs = [(scene_iou(r), scene_iou(r, "nbr")) for r in rows if r["ref_km2"] > 0]
    if len(pairs) < 5:
        return {"n": len(pairs)}
    a, b = np.array(pairs).T
    res = wilcoxon(a, b)
    return {"n": len(pairs), "unet_better": int(np.sum(a > b)), "nbr_better": int(np.sum(b > a)),
            "median_difference": float(np.median(a - b)), "wilcoxon_p": float(res.pvalue)}


# ---------------------------------------------------------------- driver


def run(root, checkpoint, out_dir, device: str = "cpu", tta: bool = True, limit: int | None = None,
        n_boot: int = 2000, log=print) -> dict:
    """Score every validation and test scene (resumable: rows are appended to rows.jsonl as they finish)."""
    from ..burnscar import fit_nbr_threshold, make_splits
    from .train_v2 import load_model_v2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = make_splits(root)
    fit = fit_nbr_threshold(splits["train"][:limit])
    thr = fit["nbr_threshold"]
    log(f"NBR cut-off (fitted on train): {thr:.2f}")

    train_meta = [scene_meta(p[0]) for p in splits["train"] + splits["valid"]]
    new_names = {p[0].name for p in splits["test_new_tiles"]}
    todo = [("valid", p) for p in splits["valid"][:limit]] + [("test", p) for p in splits["test"][:limit]]
    metas = [scene_meta(p[0]) for _, p in todo]
    test_idx = [i for i, (s, _) in enumerate(todo) if s == "test"]
    groups = location_groups([metas[i]["bounds"] for i in test_idx])
    overlap = overlaps_any([metas[i]["bounds"] for i in test_idx], [m["bounds"] for m in train_meta])
    extra = {}
    for g, ov, i in zip(groups, overlap, test_idx):
        extra[i] = {"group": g, "train_overlap": ov, "leak_free": ov == 0.0,
                    "new_tile": todo[i][1][0].name in new_names}

    rows_path = out_dir / "rows.jsonl"
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["split"], r["scene"]))
    model, stats, features = load_model_v2(checkpoint, device)
    with rows_path.open("a", encoding="utf-8") as fh:
        for i, ((split, (img, mask)), meta) in enumerate(zip(todo, metas)):
            if (split, meta["scene"]) in done:
                continue
            rec = scene_record(model, stats, img, mask, thr, device, tta, features)
            rec.update(meta, split=split, **extra.get(i, {"group": -1, "train_overlap": None, "leak_free": None,
                                                         "new_tile": None}))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            log(f"[{i + 1}/{len(todo)}] {split} {meta['scene']}: U-Net IoU {scene_iou(rec):.3f}")

    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    test_rows = [r for r in rows if r["split"] == "test"]
    valid_rows = [r for r in rows if r["split"] == "valid"]
    summary = {"nbr_threshold": thr, "checkpoint": str(checkpoint), "tta": tta,
               "unit": "scene (512x512 px HLS image, 30 m)", **summarise(test_rows, valid_rows, n_boot)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_scene_table(test_rows, out_dir / "per_scene.csv")
    log(f"wrote {out_dir / 'summary.json'}")
    return summary


def write_scene_table(rows: list, path) -> None:
    import csv

    cols = ["scene", "date", "sensor", "lat", "lon", "group", "new_tile", "leak_free", "train_overlap", "ref_km2",
            "unet_km2", "nbr_km2", "unet_iou", "nbr_iou", "unet_tta_iou", "tta_std_mean"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in sorted(rows, key=lambda r: r["scene"]):
            vals = dict(r, unet_iou=scene_iou(r), nbr_iou=scene_iou(r, "nbr"),
                        unet_tta_iou=scene_iou(r, "unet_tta") if "unet_tta" in r else "")
            w.writerow([round(v, 4) if isinstance(v, float) else v for v in (vals.get(c, "") for c in cols)])
