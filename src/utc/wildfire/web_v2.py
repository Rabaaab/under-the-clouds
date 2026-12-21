"""Wildfire V2 layers for the web map: uncertainty, reference severity, NDVI, before/after and a recovery timeline.

Adds to every fire already exported in app/data/fire/ (by `burnscar export-web`):

* unc.png       confidence bands of the U-Net (test-time augmentation; cut-offs fitted on validation scenes)
* sev.png       MTBS reference severity (a reference map, NOT a model output)
* ndvi.png      post-fire NDVI from the HLS image
* tl_<date>.jpg false-colour images of the same ground, one year before and 0-3 years after (Sentinel-2 L2A)
* fire.json     per fire: uncertainty shares, severity km², timeline of NDVI / EVI / NBR inside the burn and in an
                unburned control ring, data sources

Timeline images come from **Sentinel-2 L2A** (ESA Copernicus, via Microsoft Planetary Computer, anonymous access),
used for display and change indicators only, never for training or scoring. Reflectance from processing baseline
04.00 onwards (25 Jan 2022) carries a -1000 offset, removed here so all years are comparable. Only clear pixels
(Scene Classification: vegetation, bare soil, water, unclassified) are used, and a date is kept only if at least
half of the burn is clear. Greener does not mean ecologically recovered: the timeline shows spectral trends only.
"""

from __future__ import annotations

import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .. import burnscar as bs
from . import evaluate_v2 as ev

PC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
S2_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]  # blue, green, red, NIR narrow, SWIR1, SWIR2 (HLS order)
SCL_CLEAR = {4, 5, 6, 7}  # vegetation, not vegetated, water, unclassified
SEV_RGBA = {1: (242, 193, 78, 200), 2: (240, 138, 60, 215), 3: (184, 50, 42, 230)}
UNC_RGBA = {"medium": (242, 193, 78, 150), "low": (255, 90, 95, 215)}


# ---------------------------------------------------------------- indices and small images


def ndvi(x):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x[3] - x[2]) / (x[3] + x[2])


def evi(x):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2.5 * (x[3] - x[2]) / (x[3] + 6 * x[2] - 7.5 * x[0] + 1)


def _png(rgba: np.ndarray, path) -> None:
    from PIL import Image

    Image.fromarray(rgba.astype(np.uint8), "RGBA").save(path, optimize=True)


def _jpg(x: np.ndarray, path) -> None:
    from PIL import Image

    Image.fromarray((np.clip(np.nan_to_num(bs.false_colour(x), nan=0), 0, 1) * 255).astype(np.uint8)).save(
        path, quality=86, optimize=True)


def class_png(lab: np.ndarray, colours: dict, path) -> None:
    rgba = np.zeros(lab.shape + (4,), np.uint8)
    for k, c in colours.items():
        rgba[lab == k] = c
    _png(rgba, path)


def ndvi_png(v: np.ndarray, path, lo: float = -0.1, hi: float = 0.8) -> None:
    """Brown (bare / burned) -> green (dense vegetation)."""
    t = np.clip((np.nan_to_num(v, nan=lo) - lo) / (hi - lo), 0, 1)[..., None]
    a, b = np.array([140, 90, 43]), np.array([46, 160, 87])
    rgba = np.concatenate([a + (b - a) * t, np.full(t.shape, 215)], axis=-1)
    rgba[~np.isfinite(v)] = 0
    _png(rgba, path)


def confidence_band(entropy: np.ndarray, cutoffs: dict) -> np.ndarray:
    """0 high, 1 medium, 2 low (same rule as evaluate_v2.band_report)."""
    out = np.zeros(entropy.shape, np.uint8)
    out[entropy >= cutoffs["high_below_bits"]] = 1
    out[entropy >= cutoffs["medium_below_bits"]] = 2
    return out


def control_ring(truth: np.ndarray, valid: np.ndarray, inner_px: int = 3, outer_px: int = 33) -> np.ndarray:
    """Unburned pixels 90 m - 1 km outside the burn: a nearby comparison for the timeline."""
    from scipy.ndimage import binary_dilation

    near = binary_dilation(truth, iterations=inner_px)
    far = binary_dilation(truth, iterations=outer_px)
    return far & ~near & valid & ~truth


def zone_means(x: np.ndarray, clear: np.ndarray, zone: np.ndarray) -> dict | None:
    m = zone & clear & np.isfinite(x).all(0)
    if m.sum() < 20:
        return None
    return {"ndvi": float(np.nanmean(ndvi(x)[m])), "evi": float(np.nanmean(evi(x)[m])),
            "nbr": float(np.nanmean(bs.nbr(x)[m])), "pixels": int(m.sum())}


# ---------------------------------------------------------------- Sentinel-2 L2A from Planetary Computer


def s2_offset(processing_baseline) -> float:
    """BOA_ADD_OFFSET: -1000 from processing baseline 04.00 (25 Jan 2022) onwards, else 0."""
    try:
        return -1000.0 if float(processing_baseline) >= 4.0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def s2_search(lon, lat, start: date, end: date, mgrs: str, session=None) -> list[dict]:
    import requests

    s = session or requests
    r = s.post(PC_SEARCH, json={"collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
                                "datetime": f"{start.isoformat()}/{end.isoformat()}", "limit": 200,
                                "query": {"eo:cloud_cover": {"lt": 60}}}, timeout=120)
    r.raise_for_status()
    feats = [f for f in r.json().get("features", []) if f["properties"].get("s2:mgrs_tile") == mgrs]
    return sorted(feats, key=lambda f: f["properties"].get("eo:cloud_cover", 100))


def s2_read(item: dict, token: str, crs, transform, shape) -> tuple[np.ndarray, np.ndarray]:
    """(reflectance (6,H,W) with NaN, clear mask (H,W)) of one Sentinel-2 L2A item on the scene grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    def read(href, resampling):
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(f"{href}?{token}") as src, \
                WarpedVRT(src, crs=crs, transform=transform, width=shape[1], height=shape[0],
                          resampling=resampling) as vrt:
            return vrt.read(1)

    from concurrent.futures import ThreadPoolExecutor

    off = s2_offset(item["properties"].get("s2:processing_baseline"))
    names = ["SCL"] + S2_BANDS
    with ThreadPoolExecutor(len(names)) as pool:  # the 7 files are independent: read them at the same time
        arrs = list(pool.map(lambda n: read(item["assets"][n]["href"],
                                            Resampling.nearest if n == "SCL" else Resampling.average), names))
    clear = np.isin(arrs[0], list(SCL_CLEAR))
    bands = [np.where(a > 0, (a.astype(np.float32) + off) / 10000.0, np.nan) for a in arrs[1:]]
    return np.stack(bands), clear


def timeline(meta: dict, truth, valid, crs, transform, shape, out_dir, years=(-1, 0, 1, 2, 3), window: int = 45,
             tries: int = 3, log=print) -> list[dict]:
    """Clearest Sentinel-2 date near each anniversary; NDVI/EVI/NBR in the burn and in a control ring."""
    import requests

    sess = requests.Session()
    token = sess.get(PC_TOKEN, timeout=60).json()["token"]
    ring = control_ring(truth, valid)
    d0 = date.fromisoformat(meta["date"])
    out = []
    for y in years:
        try:
            target = d0.replace(year=d0.year + y)
        except ValueError:
            target = d0.replace(year=d0.year + y, day=28)
        if y == 0:  # the post-fire point: closest clear date around the HLS image
            lo, hi = target - timedelta(days=20), target + timedelta(days=20)
        else:
            lo, hi = target - timedelta(days=window), target + timedelta(days=window)
        if lo > date.today():
            continue
        items = s2_search(meta["lon"], meta["lat"], lo, min(hi, date.today()), meta["tile"].lstrip("T"), sess)[:tries]
        for it in items:
            try:
                x, clear = s2_read(it, token, crs, transform, shape)
            except Exception as e:  # unreadable item: try the next one
                log(f"  skip {it['id']}: {e!r}"[:160])
                continue
            burn_clear = float((clear & truth).sum() / max(truth.sum(), 1))
            if burn_clear < 0.5:
                continue
            day = it["properties"]["datetime"][:10]
            name = f"tl_{day}.jpg"
            _jpg(np.where(clear[None], x, np.nan), Path(out_dir) / name)
            out.append({"date": day, "years_after": y, "source": "Sentinel-2 L2A", "item": it["id"],
                        "processing_baseline": it["properties"].get("s2:processing_baseline"),
                        "burn_clear_fraction": round(burn_clear, 3), "image": name,
                        "burn": zone_means(x, clear, truth), "control": zone_means(x, clear, ring)})
            break
        else:
            log(f"  no clear Sentinel-2 image near {target}")
    return out


# ---------------------------------------------------------------- per fire


def find_scene(root, tile: str, day: str):
    """HLS Burn Scars image/mask for a tile and date (YYYY-MM-DD)."""
    d = date.fromisoformat(day)
    key = f"HLS.S30.{tile}.{d.year}{d.timetuple().tm_yday:03d}."
    for folder in ("validation", "training"):
        for img, mask in bs.list_pairs(Path(root) / folder):
            if key in img.name:
                return img, mask
    raise FileNotFoundError(key)


def augment_fire(root, checkpoint, fire_dir="app/data/fire", eval_dir="experiments/burnscar_eval_v2",
                 severity_dir="datasets/wildfire_v2/severity", with_timeline: bool = True, log=print) -> dict:
    """Add the V2 layers and timeline to every fire in fire_dir/fire.json (in place)."""
    import rasterio

    from .train_v2 import load_model_v2

    fire_dir, eval_dir = Path(fire_dir), Path(eval_dir)
    doc = json.loads((fire_dir / "fire.json").read_text(encoding="utf-8"))
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    cut = summary["confidence_bands"]["cutoffs"]
    rows = {}
    if (eval_dir / "rows.jsonl").exists():
        for line in (eval_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["split"] == "test":
                rows[r["scene"]] = r
    model, stats, feats = load_model_v2(checkpoint)
    for sid, e in doc["scenes"].items():
        img, mask = find_scene(root, e["tile"], e["date"])
        scene = img.name.replace("_merged.tif", "")
        d = fire_dir / sid
        log(f"{sid}: layers")
        x, y = bs.load_scene(img, mask)
        truth, valid = y == 1, y >= 0
        mean, _ = ev.tta_probability(model, x, stats, features=feats)
        band = confidence_band(ev.entropy_bits(mean), cut)
        band[~valid] = 0
        class_png(band, {1: UNC_RGBA["medium"], 2: UNC_RGBA["low"]}, d / "unc.png")
        pred = mean > 0.5
        e["uncertainty"] = {
            "method": "test-time augmentation (4 flips/rotations), entropy of the mean probability",
            "cutoffs_bits": {k: cut[k] for k in ("high_below_bits", "medium_below_bits")},
            "share_of_scene": {k: round(float((band[valid] == i).mean()), 4) for i, k in enumerate(("high", "medium", "low"))},
            "share_of_predicted_burn": {k: round(float((band[pred & valid] == i).mean()), 4) if (pred & valid).any() else None
                                        for i, k in enumerate(("high", "medium", "low"))},
            "validation_error_rate": {k: round(v["error_rate"], 4) for k, v in summary["confidence_bands"]["validation"].items()}}
        ndvi_png(np.where(valid, ndvi(x), np.nan), d / "ndvi.png")
        sp = Path(severity_dir) / f"{scene}.tif"
        if sp.exists():
            with rasterio.open(sp) as src:
                sev = src.read(1)
            class_png(sev, SEV_RGBA, d / "sev.png")
            e["severity_reference"] = {"source": "MTBS thematic burn severity, ver. 9.0 (USGS/USFS)",
                                       "km2": {n: round(float((sev == k).sum() * ev.PIXEL_KM2), 2)
                                               for k, n in ((1, "low"), (2, "moderate"), (3, "high"))},
                                       "note": "reference map, not a model output"}
        else:
            e["severity_reference"] = None
        r = rows.get(scene)
        if r:
            e["eval_v2"] = {"leak_free": r["leak_free"], "train_overlap": round(r["train_overlap"], 4),
                            "tta_iou": round(ev.scene_iou(r, "unet_tta"), 4) if "unet_tta" in r else None,
                            "group": r["group"]}
        e["scene_file"] = scene
        if with_timeline:
            with rasterio.open(img) as src:
                crs, transform, shape = src.crs, src.transform, (src.height, src.width)
            meta = ev.scene_meta(img)
            log(f"{sid}: Sentinel-2 timeline")
            for old in d.glob("tl_*.jpg"):
                old.unlink()
            e["timeline"] = timeline(meta, truth, valid, crs, transform, shape, d, log=log)
    doc["v2"] = {"layers": ["unc", "sev", "ndvi", "timeline"],
                 "timeline_source": "Sentinel-2 L2A (ESA Copernicus) via Microsoft Planetary Computer; display and "
                                    "change indicators only, not used for training or scoring",
                 "severity_source": "MTBS thematic burn severity mosaics ver. 9.0 (USGS/USFS), reference only",
                 "uncertainty_rule": cut.get("rule"), "eval_dir": str(eval_dir).replace("\\", "/")}
    (fire_dir / "fire.json").write_text(json.dumps(json_safe(doc), indent=1, allow_nan=False), encoding="utf-8")
    export_eval(eval_dir, fire_dir / "eval")
    return doc


def json_safe(v):
    """NaN and infinity become null: the browser's JSON.parse rejects the NaN that json.dumps writes."""
    if isinstance(v, float):
        return v if np.isfinite(v) else None
    if isinstance(v, dict):
        return {k: json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    return v


def export_eval(eval_dir, out_dir) -> None:
    """Dashboard data: a compact summary.json plus the evaluation figures."""
    eval_dir, out_dir = Path(eval_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    keep = {k: s[k] for k in ("unit", "nbr_threshold", "test_all", "test_new_tiles", "test_leak_free",
                              "test_overlapping_train", "paired_scene_test_leak_free", "by_size", "by_season",
                              "by_year", "by_region", "confidence_bands", "uncertainty_auroc_test", "failures",
                              "false_alarms_no_burn_scenes") if k in s}
    if "calibration_test" in s:
        keep["calibration_ece"] = {k: v["ece"] for k, v in s["calibration_test"].items()}
    (out_dir / "summary.json").write_text(json.dumps(json_safe(keep), indent=1, allow_nan=False), encoding="utf-8")
    for f in eval_dir.glob("fig_*.png"):
        shutil.copy(f, out_dir / f.name)
