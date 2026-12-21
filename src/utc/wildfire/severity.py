"""Burn-severity labels from the MTBS thematic burn severity mosaics, on each HLS Burn Scars scene's grid.

Source: MTBS (USGS / USDA Forest Service) annual CONUS mosaics, ver. 9.0 (August 2024), ScienceBase.
Use constraints (from the metadata): no restrictions except proper acknowledgement of the source.

MTBS classes -> our labels:
    1 unburned/underburned-to-low, 5 increased greenness, 0 background -> 0 "unburned / very low"
    2 low -> 1, 3 moderate -> 2, 4 high -> 3
    6 non-processing area (cloud, no data) -> 255 ignored

Important: MTBS severity is an analyst-thresholded dNBR (pre- minus post-fire NBR) map. A model trained on it
learns to reproduce MTBS, and its scores against MTBS are not an independent check of ecological damage.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .. import burnscar as bs

CLASSES = ["unburned/very low", "low", "moderate", "high"]
IGNORE = 255
_LUT = np.full(256, IGNORE, np.uint8)
_LUT[[0, 1, 5]] = 0
_LUT[2], _LUT[3], _LUT[4] = 1, 2, 3


def map_mtbs(a: np.ndarray) -> np.ndarray:
    """MTBS class raster -> 0..3 severity labels, 255 = ignored."""
    return _LUT[a.astype(np.uint8)]


def crop_to_scene(mosaic_tif, crs, transform, shape) -> np.ndarray:
    """MTBS classes (nearest neighbour) on the scene's grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    with rasterio.open(mosaic_tif) as src, WarpedVRT(src, crs=crs, transform=transform, width=shape[1],
                                                      height=shape[0], resampling=Resampling.nearest,
                                                      src_nodata=None, nodata=0) as vrt:
        return vrt.read(1)


def scene_labels(img, mask, mosaics: dict) -> tuple[np.ndarray, dict]:
    """Severity labels for one scene plus agreement statistics with its binary burn mask.

    The MTBS year is the scene's year; if MTBS shows no burned class there, the previous year is tried (a
    post-fire image taken the year after the fire).
    """
    import rasterio

    with rasterio.open(img) as src:
        crs, transform, shape = src.crs, src.transform, (src.height, src.width)
    _, y = bs.load_scene(img, mask)
    year = int(Path(img).name.split(".")[3][:4])
    used, raw = None, None
    for yr in (year, year - 1):
        if yr in mosaics:
            r = crop_to_scene(mosaics[yr], crs, transform, shape)
            if np.isin(r, (2, 3, 4)).any():
                used, raw = yr, r
                break
    if raw is None:
        lab = np.full(shape, IGNORE, np.uint8)
        return lab, {"mtbs_year": None, "burned_px": int((y == 1).sum())}
    lab = map_mtbs(raw)
    lab[y < 0] = IGNORE
    b = y == 1
    st = {"mtbs_year": used, "burned_px": int(b.sum()),
          "mask_burned_with_mtbs_low_mod_high": float(np.isin(raw[b], (2, 3, 4)).mean()) if b.any() else None,
          "mtbs_low_mod_high_outside_mask": int((np.isin(raw, (2, 3, 4)) & (y == 0)).sum()),
          "class_px": {CLASSES[k]: int((lab == k).sum()) for k in range(4)}, "ignored_px": int((lab == IGNORE).sum())}
    return lab, st


def build(root, mosaic_dir, out_dir="datasets/wildfire_v2/severity", log=print) -> dict:
    """Write <scene>.tif (uint8 labels, 255 ignored) for every scene and severity_stats.json."""
    import rasterio

    mosaics = {int(p.stem.split("_")[-1]): p for p in Path(mosaic_dir).rglob("mtbs_CONUS_*.tif")}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [p for f in ("training", "validation") for p in bs.list_pairs(Path(root) / f)]
    per = {}
    for i, (img, mask) in enumerate(pairs, 1):
        lab, st = scene_labels(img, mask, mosaics)
        name = img.name.replace("_merged.tif", "")
        with rasterio.open(img) as src:
            prof = dict(src.profile, count=1, dtype="uint8", nodata=IGNORE, compress="deflate")
        with rasterio.open(out_dir / f"{name}.tif", "w", **prof) as dst:
            dst.write(lab, 1)
        per[name] = st
        if i % 100 == 0:
            log(f"{i}/{len(pairs)}")
    tot = Counter()
    for st in per.values():
        tot.update(st.get("class_px", {}))
    agree = [s["mask_burned_with_mtbs_low_mod_high"] for s in per.values()
             if s.get("mask_burned_with_mtbs_low_mod_high") is not None]
    summary = {"source": "MTBS thematic burn severity mosaics ver. 9.0 (USGS/USFS), CONUS 2018-2021",
               "mosaic_years": sorted(mosaics), "scenes": len(per),
               "scenes_without_mtbs_severity": sum(1 for s in per.values() if s["mtbs_year"] is None),
               "scenes_using_previous_year": sum(1 for n, s in per.items() if s["mtbs_year"] is not None
                                                 and s["mtbs_year"] != int(n.split(".")[3][:4])),
               "class_pixels": dict(tot),
               "binary_mask_vs_mtbs": {"median_share_of_burned_px_in_low_mod_high": float(np.median(agree)) if agree else None,
                                       "scenes_below_50pct": int(sum(a < 0.5 for a in agree))},
               "per_scene": per}
    (out_dir / "severity_stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(json.dumps({k: v for k, v in summary.items() if k != "per_scene"}, indent=1))
    return summary


SCIENCEBASE = "https://www.sciencebase.gov/catalog/items"


def download_mosaics(out_dir, years=(2018, 2019, 2020, 2021), log=print) -> dict:
    """Download and unpack the MTBS CONUS thematic severity mosaics (ver. 9.0) from ScienceBase (~31 MB)."""
    import io
    import zipfile

    import requests

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    got = {}
    for y in years:
        tif = out_dir / f"mtbs_CONUS_{y}.tif"
        if tif.exists():
            got[y] = tif
            continue
        r = requests.get(SCIENCEBASE, params={"q": f"Monitoring Trends in Burn Severity Thematic Burn Severity Mosaic for {y}",
                                              "format": "json", "fields": "title,files", "max": 10}, timeout=120)
        r.raise_for_status()
        item = next(i for i in r.json()["items"] if f"Mosaic for {y} (" in i["title"])
        f = next(f for f in item["files"] if f["name"] == f"mtbs_CONUS_{y}.zip")
        data = requests.get(f["url"], timeout=600).content
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.namelist():
                if m.startswith(("/", "\\")) or ".." in Path(m).parts:
                    raise ValueError(f"unsafe path in archive: {m}")
                if m.endswith((".tif", ".xml")):
                    (out_dir / Path(m).name).write_bytes(z.read(m))
        log(f"MTBS {y}: {item['title']}")
        got[y] = tif
    return got
