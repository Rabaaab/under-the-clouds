"""Dataset V2, step 1: leak-free splits of HLS Burn Scars by location group.

V1 split by MGRS tile name, but tiles overlap at their edges and the dataset's own `training`/`validation`
folders reuse the same ground on other dates. Here every scene's footprint is compared with every other one;
scenes whose footprints overlap (directly or through a chain) form one **location group**, and whole groups
are assigned to train / valid / test_internal. No pixel of ground can then appear in two splits.

Groups are assigned at random within strata (largest fire size in the group × west/east of 100°W), so every
split gets small and large fires from both halves of the country.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .. import burnscar as bs
from . import evaluate_v2 as ev

SPLIT_SHARES = {"train": 0.65, "valid": 0.15, "test_internal": 0.20}


def scan(root) -> list[dict]:
    """Metadata of every scene in training/ and validation/ (footprint, date, sensor, burned area)."""
    import rasterio

    rows = []
    for folder in ("training", "validation"):
        for img, mask in bs.list_pairs(Path(root) / folder):
            m = ev.scene_meta(img)
            with rasterio.open(mask) as src:
                y = src.read(1)
            m.update(source_folder=folder, image=f"{folder}/{img.name}", mask=f"{folder}/{mask.name}",
                     burned_km2=float((y == 1).sum() * ev.PIXEL_KM2), valid_fraction=float(((y == 0) | (y == 1)).mean()))
            rows.append(m)
    return rows


def _stratum(group_rows: list[dict]) -> str:
    size = ev.size_bin(max(r["burned_km2"] for r in group_rows))
    lon = float(np.mean([r["lon"] for r in group_rows]))
    return f"{size}|{'west' if lon < -100 else 'east'}"


def assign_splits(rows: list[dict], shares: dict = SPLIT_SHARES, seed: int = 0) -> dict:
    """Add 'group' and 'split' to every row; whole groups go to one split. Returns the rows by split."""
    groups = ev.location_groups([r["bounds"] for r in rows])
    by_group: dict = {}
    for r, g in zip(rows, groups):
        r["group"] = g
        by_group.setdefault(g, []).append(r)
    strata: dict = {}
    for g, rs in by_group.items():
        strata.setdefault(_stratum(rs), []).append(g)
    rng = random.Random(seed)
    names = list(shares)
    for key in sorted(strata):
        gs = sorted(strata[key])
        rng.shuffle(gs)
        total = sum(len(by_group[g]) for g in gs)
        filled = Counter()
        for g in gs:
            # put the group in the split that is furthest below its share of this stratum's scenes
            need = {s: shares[s] * total - filled[s] for s in names}
            s = max(names, key=lambda k: (need[k], -names.index(k)))
            for r in by_group[g]:
                r["split"] = s
            filled[s] += len(by_group[g])
    out = {s: [r for r in rows if r["split"] == s] for s in names}
    return out


def check_no_leak(splits: dict) -> dict:
    """Largest footprint overlap between any two splits (must be 0.0) and groups shared across splits (must be 0)."""
    res = {}
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if splits[a] and splits[b]:
                ov = ev.overlaps_any([r["bounds"] for r in splits[a]], [r["bounds"] for r in splits[b]])
                res[f"{a}~{b}_max_overlap"] = max(ov)
    seen: dict = {}
    for s, rs in splits.items():
        for r in rs:
            seen.setdefault(r["group"], set()).add(s)
    res["groups_in_more_than_one_split"] = sum(len(v) > 1 for v in seen.values())
    return res


def split_stats(splits: dict) -> dict:
    out = {}
    for s, rs in splits.items():
        out[s] = {
            "scenes": len(rs),
            "location_groups": len({r["group"] for r in rs}),
            "burned_km2_total": round(sum(r["burned_km2"] for r in rs), 1),
            "scenes_without_burn": sum(r["burned_km2"] == 0 for r in rs),
            "fire_size": dict(Counter(ev.size_bin(r["burned_km2"]) for r in rs)),
            "region": dict(Counter("west" if r["lon"] < -100 else "east" for r in rs)),
            "sensor": dict(Counter(r["sensor"] for r in rs)),
            "year": dict(sorted(Counter(str(r["year"]) for r in rs).items())),
            "from_official_folder": dict(Counter(r["source_folder"] for r in rs)),
        }
    return out


def sha256(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def build(root, out_dir="datasets/wildfire_v2", seed: int = 0, hash_files: bool = True, log=print) -> dict:
    """Write splits_v2.json (scene lists, groups, stats, leak check) and manifest.json (files + checksums)."""
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = scan(root)
    log(f"{len(rows)} scenes scanned")
    splits = assign_splits(rows, seed=seed)
    leak = check_no_leak(splits)
    stats = split_stats(splits)
    sizes = Counter(r["group"] for r in rows)
    doc = {
        "version": "wildfire_v2-splits-1",
        "source": "HLS Burn Scars (NASA IMPACT / IBM), DOI 10.57967/hf/0956, CC BY 4.0",
        "rule": "scenes whose footprints overlap (any date/tile, directly or through a chain) share a location "
                "group; whole groups are assigned to one split, at random within strata of fire size x region",
        "seed": seed,
        "shares": SPLIT_SHARES,
        "n_location_groups": len(sizes),
        "largest_group_scenes": max(sizes.values()),
        "leak_check": leak,
        "stats": stats,
        "splits": {s: [{"image": r["image"], "mask": r["mask"], "group": r["group"]} for r in rs]
                   for s, rs in splits.items()},
    }
    (out_dir / "splits_v2.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    if hash_files:
        files = [{"path": r[k], "sha256": sha256(root / r[k])} for r in rows for k in ("image", "mask")]
        (out_dir / "manifest.json").write_text(json.dumps({"root_relative": True, "files": files}, indent=0),
                                               encoding="utf-8")
    log(f"splits: { {s: v['scenes'] for s, v in stats.items()} }, leak check: {leak}")
    return doc


def load_split_pairs(root, splits_json) -> dict:
    """{split: [(image_path, mask_path), ...]} from a splits_v2.json, for training and evaluation."""
    doc = json.loads(Path(splits_json).read_text(encoding="utf-8"))
    root = Path(root)
    return {s: [(root / e["image"], root / e["mask"]) for e in es] for s, es in doc["splits"].items()}
