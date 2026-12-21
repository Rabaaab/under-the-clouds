"""Dataset V2, step 2: pre-fire and recovery images from NASA HLS v2.0, on each scene's own grid.

Why these dates: HLS Burn Scars gives only the date of the post-fire image, not when the fire started, so an
image taken "just before" could fall during the fire. As in burn-severity mapping, the pre-fire image is taken
from the **same season one year earlier** (anniversary date ± 45 days), and recovery images from the same season
1, 2 and 3 years later. All training scenes are Sentinel-2 based (HLS S30), so the S30 product is used.

Searching NASA's catalogue (CMR) needs no account. **Reading the images needs a free NASA Earthdata login**:
create a token at https://urs.earthdata.nasa.gov (Profile > Generate Token) and put it in the environment
variable EARTHDATA_TOKEN. Only the scene's 512 x 512 window is read from each cloud-optimised GeoTIFF.

Fmask bits (HLS v2.0 user guide): 1 cloud, 2 adjacent to cloud/shadow, 3 cloud shadow, 4 snow/ice, 5 water.
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
S30_BANDS = {"blue": "B02", "green": "B03", "red": "B04", "nir": "B8A", "swir1": "B11", "swir2": "B12"}
ORDER = ["blue", "green", "red", "nir", "swir1", "swir2"]  # same order as HLS Burn Scars
SCALE, FILL = 1e-4, -9999
WINDOW_DAYS = 45
FMASK_BITS = {"cloud": 1, "adjacent": 2, "shadow": 3, "snow": 4, "water": 5}


def anniversary(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 February
        return d.replace(year=d.year + years, day=28)


def search(lon: float, lat: float, start: date, end: date, tile: str, short_name: str = "HLSS30",
           session=None) -> list[dict]:
    """HLS v2.0 images covering a point between two dates, on one MGRS tile, with tile-level cloud cover."""
    import requests

    s = session or requests
    out, page = [], 1
    while True:
        r = s.get(CMR, params={"short_name": short_name, "version": "2.0", "point": f"{lon},{lat}",
                               "temporal": f"{start.isoformat()}T00:00:00Z,{end.isoformat()}T23:59:59Z",
                               "page_size": 2000, "page_num": page}, timeout=120)
        r.raise_for_status()
        items = r.json().get("items", [])
        for it in items:
            u = it["umm"]
            attrs = {a["Name"]: a["Values"][0] for a in u.get("AdditionalAttributes", [])}
            if attrs.get("MGRS_TILE_ID") != tile.lstrip("T"):
                continue
            gid = u["GranuleUR"]
            doy = gid.split(".")[3][:7]
            d = date(int(doy[:4]), 1, 1) + timedelta(days=int(doy[4:]) - 1)
            urls = {k: v for k, v in ((Path(x["URL"]).name.split(".")[-2], x["URL"]) for x in u.get("RelatedUrls", [])
                                      if x["URL"].startswith("https://") and x["URL"].endswith(".tif"))}
            out.append({"id": gid, "date": d.isoformat(), "cloud": float(attrs.get("CLOUD_COVERAGE", 100)),
                        "coverage": float(attrs.get("SPATIAL_COVERAGE", 0)), "urls": urls})
        if len(items) < 2000 or page >= 5:  # a ±45-day window never has 10 000 images: stop runaway paging
            break
        page += 1
    return sorted(out, key=lambda g: g["date"])


def pick(granules: list[dict], target: date, window: int = WINDOW_DAYS, max_cloud: float = 30.0) -> dict | None:
    """Clearest image within ± window days of target (tile cloud <= max_cloud); ties: closest date."""
    c = [g for g in granules if abs((date.fromisoformat(g["date"]) - target).days) <= window and g["cloud"] <= max_cloud]
    if not c:
        return None
    return min(c, key=lambda g: (g["cloud"], abs((date.fromisoformat(g["date"]) - target).days)))


def plan_scene(meta: dict, session=None, years=(-1, 1, 2, 3)) -> dict:
    """Which HLS v2.0 images to use for one scene: {'pre': granule, 'rec_1y': ..., ...} (None if none clear)."""
    d = date.fromisoformat(meta["date"])
    out = {"scene": meta["scene"], "post_date": meta["date"], "n_candidates": 0}
    for y in years:  # one small search per ±45-day window (much faster than one search over all years)
        key = "pre" if y == -1 else f"rec_{y}y"
        t = anniversary(d, y)
        if t - timedelta(days=WINDOW_DAYS) > date.today():
            out[key] = None
            continue
        gr = search(meta["lon"], meta["lat"], t - timedelta(days=WINDOW_DAYS),
                    min(t + timedelta(days=WINDOW_DAYS), date.today()), meta["tile"], session=session)
        out["n_candidates"] += len(gr)
        g = pick(gr, t)
        out[key] = None if g is None else {k: g[k] for k in ("id", "date", "cloud", "urls")}
    return out


def decode_fmask(fm: np.ndarray) -> dict:
    """Boolean layers from an HLS v2.0 Fmask array, plus 'clear' (no cloud, adjacent, shadow or snow)."""
    fm = fm.astype(np.uint8)
    layers = {k: (fm >> b) & 1 == 1 for k, b in FMASK_BITS.items()}
    layers["clear"] = ~(layers["cloud"] | layers["adjacent"] | layers["shadow"] | layers["snow"])
    return layers


def read_on_grid(url: str, crs, transform, shape, token: str | None = None, resampling: str = "nearest") -> np.ndarray:
    """Read one band onto the scene's grid (same CRS/transform/shape), streaming only the needed window."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "4", "GDAL_HTTP_RETRY_DELAY": "2",
           "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif"}
    if token:
        env["GDAL_HTTP_HEADERS"] = f"Authorization: Bearer {token}"
    with rasterio.Env(**env), rasterio.open(url) as src, WarpedVRT(
            src, crs=crs, transform=transform, width=shape[1], height=shape[0],
            resampling=getattr(Resampling, resampling)) as vrt:
        return vrt.read(1)


def fetch_image(granule: dict, crs, transform, shape, token: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(reflectance (6,H,W) float32 with NaN for fill, Fmask (H,W) uint8) on the scene grid."""
    bands = []
    for name in ORDER:
        a = read_on_grid(granule["urls"][S30_BANDS[name]], crs, transform, shape, token).astype(np.float32)
        a[a == FILL] = np.nan
        bands.append(a * SCALE)
    fm = read_on_grid(granule["urls"]["Fmask"], crs, transform, shape, token)
    return np.stack(bands), fm.astype(np.uint8)


def collect(root, out_dir="datasets/wildfire_v2/temporal", scenes: list | None = None, token: str | None = None,
            keys: list | None = None, workers: int = 6, log=print) -> dict:
    """For each scene: plan the dates and, with a token, write <scene>/{pre,rec_1y,...}.tif and *_fmask.tif."""
    import rasterio
    import requests

    from .. import burnscar as bs
    from . import evaluate_v2 as ev

    token = token or os.environ.get("EARTHDATA_TOKEN")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [p for f in ("training", "validation") for p in bs.list_pairs(Path(root) / f)]
    if scenes:
        pairs = [p for p in pairs if p[0].name.replace("_merged.tif", "") in set(scenes)]
    plans_path = out_dir / "plans.jsonl"
    plans = {}
    if plans_path.exists():
        for line in plans_path.read_text(encoding="utf-8").splitlines():
            p = json.loads(line)
            plans[p["scene"]] = p
    from concurrent.futures import ThreadPoolExecutor, as_completed

    metas = [ev.scene_meta(img) for img, _ in pairs]
    todo = [m for m in metas if m["scene"] not in plans]
    with plans_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(6) as pool:
        futs = {pool.submit(plan_scene, m, requests.Session()): m for m in todo}
        failed = 0
        for k, f in enumerate(as_completed(futs), 1):
            try:
                p = f.result()
            except Exception as e:  # network trouble: skip, a re-run retries it
                failed += 1
                log(f"plan failed for {futs[f]['scene']}: {e!r}"[:200])
                continue
            plans[p["scene"]] = p
            fh.write(json.dumps(p) + "\n")
            fh.flush()
            if k % 10 == 0:
                log(f"planned {k}/{len(todo)} ({failed} failed)")
    def fetch_scene(img, meta):
        with rasterio.open(img) as src:
            crs, transform, shape, profile = src.crs, src.transform, (src.height, src.width), src.profile
        d = out_dir / meta["scene"]
        d.mkdir(exist_ok=True)
        for key, g in plans[meta["scene"]].items():
            if not isinstance(g, dict) or "urls" not in g or (d / f"{key}.tif").exists() or \
                    (keys and key not in keys):
                continue
            x, fm = fetch_image(g, crs, transform, shape, token)
            # write the mask first and the image last: an existing image file means this date is complete
            with rasterio.open(d / f"{key}_fmask.tif", "w", **dict(profile, count=1, dtype="uint8", nodata=255,
                                                                     compress="deflate")) as dst:
                dst.write(fm, 1)
            tmp = d / f"{key}.part.tif"
            with rasterio.open(tmp, "w", **dict(profile, count=6, dtype="float32", nodata=np.nan,
                                                compress="deflate")) as dst:
                dst.write(x)
            tmp.replace(d / f"{key}.tif")
        return meta["scene"]

    if token:
        errors = []
        with ThreadPoolExecutor(workers) as pool:
            futs = [pool.submit(fetch_scene, img, meta) for (img, _), meta in zip(pairs, metas)]
            for k, f in enumerate(as_completed(futs), 1):
                try:
                    f.result()
                except Exception as e:  # keep going; a re-run retries what failed
                    errors.append(repr(e)[:200])
                if k % 25 == 0:
                    log(f"downloaded {k}/{len(futs)} scenes ({len(errors)} errors)")
        if errors:
            log(f"{len(errors)} scenes failed (run again to retry), first: {errors[0]}")
    return availability(list(plans.values()))


def availability(plans: list[dict]) -> dict:
    """How many scenes have a clear pre-fire image and recovery images (tile-level cloud <= 30 %)."""
    n = len(plans)
    keys = sorted({k for p in plans for k in p if k == "pre" or k.startswith("rec_")})
    out = {"scenes": n}
    for k in keys:
        have = sum(1 for p in plans if p.get(k))
        out[k] = {"scenes_with_image": have, "share": round(have / n, 3) if n else 0.0}
    out["pre_and_all_recovery"] = sum(1 for p in plans if all(p.get(k) for k in keys))
    return out
