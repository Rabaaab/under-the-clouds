"""Wildfire burn scars: NASA HLS Burn Scars data, NBR baseline, U-Net training, evaluation and prediction.

Data: HLS Burn Scars (Phillips et al., 2023, DOI 10.57967/hf/0956, CC BY 4.0), checked against the real files:
804 scenes of 512 x 512 pixels at 30 m, Harmonized Landsat and Sentinel-2 (HLS v1.4), contiguous United States,
2018 to 2021. Each scene `*_merged.tif` has 6 float32 bands already in reflectance (about 0 to 1, nodata 0):
Blue (B02), Green (B03), Red (B04), NIR (B8A), SWIR 1 (B11), SWIR 2 (B12). Each mask `*.mask.tif` holds
1 = burn scar, 0 = not burned, -1 = missing data. Burn scars come from MTBS fire perimeters.

The archive has two folders, `training` (2/3) and `validation` (1/3). We never tune anything on `validation`:
it is our **test** set, scored once at the end. Our own validation set is carved out of `training` by holding
out whole HLS tiles (e.g. T10SGE), so the same place on another date cannot be in both.

Local layout (made by `download`):
    <root>/training/*_merged.tif, *.mask.tif     <root>/validation/...
"""

from __future__ import annotations

import json
import math
import random
import re
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from .metrics import confusion, scores_from_counts

ARCHIVE_URL = "https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars/resolve/main/hls_burn_scars.tar.gz"
BANDS = ("blue", "green", "red", "nir", "swir1", "swir2")
NIR, SWIR2, RED = 3, 5, 2


# ---------------------------------------------------------------- data files


def download(root, log=print) -> Path:
    """Download (about 2.6 GB) and unpack the archive into <root>. Skips steps already done."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "training").is_dir() and (root / "validation").is_dir():
        log(f"already unpacked in {root}")
        return root
    archive = root / "hls_burn_scars.tar.gz"
    if not archive.exists():
        log("downloading about 2.6 GB from Hugging Face ...")
        tmp = archive.with_suffix(".part")
        for attempt in range(1, 4):
            try:
                urllib.request.urlretrieve(ARCHIVE_URL, tmp)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * attempt)
        tmp.rename(archive)
    log("unpacking ...")
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():  # refuse odd paths inside the archive
            if member.name.startswith(("/", "\\")) or ".." in Path(member.name).parts:
                raise ValueError(f"unsafe path in archive: {member.name}")
        tar.extractall(root)
    log(f"done: {root}")
    return root


def list_pairs(folder) -> list[tuple[Path, Path]]:
    """(scene, mask) pairs in one folder, sorted by name. Scenes without a mask are skipped."""
    pairs = []
    for img in sorted(Path(folder).glob("*_merged.tif")):
        mask = img.with_name(img.name.replace("_merged.tif", ".mask.tif"))
        if mask.exists():
            pairs.append((img, mask))
    return pairs


def tile_of(path) -> str:
    """HLS tile id from a file name, e.g. 'T10SGE' from '..._HLS.S30.T10SGE.2019187.v1.4_merged.tif'."""
    m = re.search(r"\.(T\d{2}[A-Z]{3})\.", Path(path).name)
    return m.group(1) if m else Path(path).stem


def make_splits(root, val_fraction: float = 0.15, seed: int = 0) -> dict[str, list[tuple[Path, Path]]]:
    """train / valid from the `training` folder (held out by tile), test from `validation`.

    Also `test_new_tiles`: the test scenes whose tile never appears in `training`, a harder check of how the
    model does on places it has not seen (like the held-out Bolivia flood for the flood model).
    """
    root = Path(root)
    pool = list_pairs(root / "training")
    test = list_pairs(root / "validation")
    if not pool:
        raise FileNotFoundError(f"no scenes in {root / 'training'}: run `download` first")
    tiles = sorted({tile_of(p[0]) for p in pool})
    random.Random(seed).shuffle(tiles)
    target = max(1, round(len(pool) * val_fraction))
    val_tiles: set[str] = set()
    n_val = 0
    for t in tiles:
        if n_val >= target:
            break
        val_tiles.add(t)
        n_val += sum(tile_of(p[0]) == t for p in pool)
    train = [p for p in pool if tile_of(p[0]) not in val_tiles]
    valid = [p for p in pool if tile_of(p[0]) in val_tiles]
    seen = {tile_of(p[0]) for p in pool}
    return {
        "train": train,
        "valid": valid,
        "test": test,
        "test_new_tiles": [p for p in test if tile_of(p[0]) not in seen],
    }


def load_scene(img_path, mask_path=None) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (x (6,H,W) float32 reflectance with NaN for no data, y (H,W) int8 1/0/-1 or None)."""
    import rasterio

    with rasterio.open(img_path) as src:
        x = src.read().astype(np.float32)
        if src.nodata is not None:
            x[x == src.nodata] = np.nan
    if mask_path is None:
        return x, None
    with rasterio.open(mask_path) as src:
        y = src.read(1)
    y = np.where((y == 0) | (y == 1), y, -1).astype(np.int8)  # anything else (-1, file nodata, NaN): not scored
    y[~np.isfinite(x).any(axis=0)] = -1  # no data in every band: do not score
    return x, y


# ---------------------------------------------------------------- inputs and baseline


def nbr(x: np.ndarray) -> np.ndarray:
    """Normalized Burn Ratio (NIR - SWIR2) / (NIR + SWIR2). Burned land has a low NBR."""
    a, b = x[NIR], x[SWIR2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a - b) / (a + b)


def band_stats(pairs, max_scenes: int | None = 200, seed: int = 0) -> dict:
    """Per-band mean and standard deviation over training scenes (stored with the model)."""
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    s = np.zeros(len(BANDS))
    s2 = np.zeros(len(BANDS))
    n = np.zeros(len(BANDS))
    for img, _ in pairs[:max_scenes]:
        x, _ = load_scene(img)
        for b in range(len(BANDS)):
            v = x[b][np.isfinite(x[b])].astype(np.float64)
            s[b] += v.sum()
            s2[b] += (v * v).sum()
            n[b] += v.size
    mean = s / np.maximum(n, 1)
    std = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - mean**2, 1e-12))
    return {"mean": mean.tolist(), "std": std.tolist(), "bands": list(BANDS)}


def normalize(x: np.ndarray, stats: dict) -> np.ndarray:
    """Standardise each band with the training statistics; no data becomes 0 (the band mean)."""
    mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
    return np.nan_to_num((x - mean) / std, nan=0.0).astype(np.float32)


_NBR_EDGES = np.arange(-1.0, 1.0001, 0.01)


def fit_nbr_threshold(pairs) -> dict:
    """The single NBR cut-off that gives the best pooled IoU on the given (training) scenes.

    This is the strongest simple baseline, the index fire analysts use, with a cut-off learned from labels.
    """
    nb = len(_NBR_EDGES) - 1
    burned, other = np.zeros(nb), np.zeros(nb)
    for img, mask in pairs:
        x, y = load_scene(img, mask)
        v = np.clip(np.nan_to_num(nbr(x), nan=1.0), -1.0, 1.0 - 1e-6)
        burned += np.histogram(v[y == 1], bins=_NBR_EDGES)[0]
        other += np.histogram(v[y == 0], bins=_NBR_EDGES)[0]
    tp = np.cumsum(burned)
    fp = np.cumsum(other)
    fn = burned.sum() - tp
    iou = tp / np.maximum(tp + fp + fn, 1.0)
    k = int(np.argmax(iou))
    return {"nbr_threshold": float(_NBR_EDGES[k + 1]), "train_iou": float(iou[k]), "n_scenes": len(pairs)}


def nbr_mask(x: np.ndarray, threshold: float) -> np.ndarray:
    v = nbr(x)
    return np.isfinite(v) & (v < threshold)


# ---------------------------------------------------------------- PyTorch dataset and training


def _torch_dataset(pairs, stats, augment: bool, crop: int | None):
    import torch
    from torch.utils.data import Dataset

    class BurnScarDataset(Dataset):
        """Each item: (x (6,H,W), target (1,H,W), valid (1,H,W)). Optional random crop and flips/rotations."""

        def __len__(self):
            return len(pairs)

        def __getitem__(self, i):
            x, y = load_scene(*pairs[i])
            x = normalize(x, stats)
            if crop and crop < y.shape[0]:
                r = random.randint(0, y.shape[0] - crop)
                c = random.randint(0, y.shape[1] - crop)
                x, y = x[:, r : r + crop, c : c + crop], y[r : r + crop, c : c + crop]
            if augment:
                k = random.randint(0, 3)
                x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
                if random.random() < 0.5:
                    x, y = x[:, :, ::-1], y[:, ::-1]
            return (
                torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy((y == 1).astype(np.float32)[None].copy()),
                torch.from_numpy((y >= 0).astype(np.float32)[None].copy()),
            )

    return BurnScarDataset()


def train(
    root,
    out_path="outputs/burnscar_unet.pt",
    epochs: int = 40,
    batch_size: int = 8,
    lr: float = 3e-4,
    crop: int | None = 256,
    device: str | None = None,
    encoder: str = "resnet34",
    pretrained: bool = True,
    limit: int | None = None,
    workers: int = 2,
    log=print,
):
    """Train the U-Net; keep the checkpoint with the best IoU on our validation tiles."""
    import torch
    from torch.utils.data import DataLoader

    from .model import build_unet, save_checkpoint
    from .train import run_epoch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    splits = make_splits(root)
    tr, va = splits["train"][:limit], splits["valid"][:limit]
    log(f"{len(tr)} train scenes, {len(va)} validation scenes (held-out tiles); device {device}")
    stats = band_stats(tr)
    model = build_unet(encoder, len(BANDS), pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    train_loader = DataLoader(
        _torch_dataset(tr, stats, True, crop), batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=len(tr) > batch_size
    )
    val_loader = DataLoader(_torch_dataset(va, stats, False, None), batch_size=max(1, batch_size // 2), num_workers=workers)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    for epoch in range(1, epochs + 1):
        tl, ts = run_epoch(model, train_loader, device, opt)
        vl, vs = run_epoch(model, val_loader, device)
        sched.step()
        row = {"epoch": epoch, "train_loss": tl, "train_iou": ts["iou"], "val_loss": vl, "val_iou": vs["iou"], "val_f1": vs["f1"]}
        history.append(row)
        log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if vs["iou"] > best:
            best = vs["iou"]
            save_checkpoint(
                out_path, model, encoder, len(BANDS),
                {"score": best, "epoch": epoch, "stats": stats, "task": "burn_scar",
                 "val_tiles": sorted({tile_of(p[0]) for p in va})},
            )
    (out_path.with_suffix(".history.json")).write_text(json.dumps(history, indent=2))
    log(f"best validation IoU {best:.4f}; saved to {out_path}")
    return history, best


# ---------------------------------------------------------------- evaluation and prediction


def load_burnscar_model(checkpoint, device: str = "cpu"):
    """(model, stats) from a checkpoint written by `train`."""
    import torch

    from .model import load_model

    stats = torch.load(checkpoint, map_location="cpu")["stats"]
    return load_model(checkpoint, device), stats


def predict_probability(model, x: np.ndarray, stats: dict, device: str = "cpu") -> np.ndarray:
    """Burn-scar probability (H,W) for a reflectance scene (6,H,W) of any size."""
    from .infer import predict_scene

    return predict_scene(model, normalize(x, stats), size=256, overlap=64, device=device)


_PROB_CUTS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def _new_counts():
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def _add(counts, pred, truth, valid):
    for k, v in confusion(pred, truth, valid).items():
        counts[k] += v


def _cnn_counts(model, stats, pairs, device, cuts):
    """Pooled counts per probability cut-off, plus per-scene IoU at 0.5."""
    per_cut = {float(c): _new_counts() for c in cuts}
    scene_iou = []
    for img, mask in pairs:
        x, y = load_scene(img, mask)
        prob = predict_probability(model, x, stats, device)
        truth, valid = y == 1, y >= 0
        for c in cuts:
            _add(per_cut[float(c)], prob > c, truth, valid)
        scene_iou.append(scores_from_counts(confusion(prob > 0.5, truth, valid))["iou"])
    return per_cut, scene_iou


def evaluate(root, checkpoint=None, device: str = "cpu", limit: int | None = None, log=print) -> dict:
    """Score the NBR baseline and the U-Net on the test scenes (and on test tiles never seen in training).

    Fair protocol: the NBR cut-off is fitted on the train scenes; the U-Net probability cut-off is tuned on
    our validation tiles; nothing is tuned on test. Scores are pooled over all valid pixels.
    """
    splits = make_splits(root)
    fit = fit_nbr_threshold(splits["train"][:limit])
    t = fit["nbr_threshold"]
    log(f"NBR cut-off fitted on {fit['n_scenes']} train scenes: burned if NBR < {t:.2f}")
    out: dict = {"nbr_threshold": t, "nbr_train_iou": fit["train_iou"]}

    model = stats = None
    tuned = 0.5
    if checkpoint:
        model, stats = load_burnscar_model(checkpoint, device)
        val_counts, _ = _cnn_counts(model, stats, splits["valid"][:limit], device, _PROB_CUTS)
        tuned = max(val_counts, key=lambda c: scores_from_counts(val_counts[c])["iou"])
        out["unet_cutoff_tuned_on_valid"] = tuned
        out["valid_unet_iou_at_tuned"] = scores_from_counts(val_counts[tuned])["iou"]
        log(f"U-Net cut-off tuned on validation tiles: {tuned}")

    for split in ("test", "test_new_tiles"):
        pairs = splits[split][:limit]
        res: dict = {"n_scenes": len(pairs)}
        if not pairs:
            out[split] = res
            continue
        base = _new_counts()
        for img, mask in pairs:
            x, y = load_scene(img, mask)
            _add(base, nbr_mask(x, t), y == 1, y >= 0)
        res["baseline_nbr"] = scores_from_counts(base)
        if model is not None:
            per_cut, scene_iou = _cnn_counts(model, stats, pairs, device, sorted({0.5, tuned}))
            res["unet_0.5"] = scores_from_counts(per_cut[0.5])
            res["unet_tuned"] = scores_from_counts(per_cut[tuned])
            res["unet_scene_iou_median"] = float(np.median(scene_iou))
        out[split] = res
        log(f"{split}: {json.dumps(res)}")
    return out


def false_colour(x: np.ndarray) -> np.ndarray:
    """SWIR2 / NIR / Red composite (H,W,3) in 0..1: burned land shows red-brown, vegetation green."""
    rgb = np.stack([x[SWIR2], x[NIR], x[RED]], axis=-1)
    rgb = np.nan_to_num(rgb, nan=0.0)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)


def example_figure(root, checkpoint, out_png, n: int = 4, device: str = "cpu", split: str = "test", seed: int = 0):
    """A figure of n test scenes: false colour, reference, NBR baseline, U-Net. Scenes are picked at random."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = make_splits(root)
    t = fit_nbr_threshold(splits["train"])["nbr_threshold"]
    model, stats = load_burnscar_model(checkpoint, device)
    pairs = list(splits[split])
    random.Random(seed).shuffle(pairs)
    pairs = pairs[:n]
    fig, axes = plt.subplots(len(pairs), 4, figsize=(12, 3 * len(pairs)), squeeze=False)
    for row, (img, mask) in zip(axes, pairs):
        x, y = load_scene(img, mask)
        prob = predict_probability(model, x, stats, device)
        valid = y >= 0
        panels = [
            (false_colour(x), "false colour (SWIR2, NIR, Red)"),
            (np.where(valid, y == 1, np.nan), "reference (MTBS)"),
            (nbr_mask(x, t), f"NBR < {t:.2f}, IoU {scores_from_counts(confusion(nbr_mask(x, t), y == 1, valid))['iou']:.2f}"),
            (prob > 0.5, f"U-Net, IoU {scores_from_counts(confusion(prob > 0.5, y == 1, valid))['iou']:.2f}"),
        ]
        for ax, (im, title) in zip(row, panels):
            ax.imshow(im, cmap=None if im.ndim == 3 else "Reds", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        row[0].set_ylabel(tile_of(img))
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def predict_file(checkpoint, image_path, out_tif, out_geojson=None, cutoff: float = 0.5, device: str = "cpu") -> dict:
    """Burned-area map for any 6-band GeoTIFF in HLS band order (Blue, Green, Red, NIR, SWIR1, SWIR2).

    Reflectance may be 0..1 or HLS integers scaled by 10000 (detected automatically). Writes a 0/1 GeoTIFF and,
    if asked, the burned polygons as GeoJSON (EPSG:4326) for the roads-and-villages impact step.
    """
    import rasterio

    from .io import mask_to_gdf, write_geotiff

    with rasterio.open(image_path) as src:
        if src.count != len(BANDS):
            raise ValueError(f"expected {len(BANDS)} bands in HLS order, found {src.count}")
        x = src.read().astype(np.float32)
        if src.nodata is not None:
            x[x == src.nodata] = np.nan
        transform, crs = src.transform, src.crs
    scaled = bool(np.nanpercentile(x, 99) > 2.0)
    if scaled:
        x = x / 10000.0
    model, stats = load_burnscar_model(checkpoint, device)
    burned = predict_probability(model, x, stats, device) > cutoff
    burned &= np.isfinite(x).any(axis=0)
    write_geotiff(out_tif, burned.astype(np.uint8), transform, crs)
    px_area = abs(transform.a * transform.e) if crs is not None and crs.is_projected else float("nan")
    info = {
        "burned_pixels": int(burned.sum()),
        "burned_km2": float(burned.sum() * px_area / 1e6) if not math.isnan(px_area) else None,
        "input_scaled_by_10000": scaled,
        "cutoff": cutoff,
    }
    if out_geojson:
        gdf = mask_to_gdf(burned, transform, crs)
        (gdf.to_crs("EPSG:4326") if crs is not None else gdf).to_file(out_geojson, driver="GeoJSON")
        info["polygons"] = int(len(gdf))
    return info


# ---------------------------------------------------------------- web map export

MODEL_RGBA = (211, 95, 63, 215)  # same colours as the flood benchmark scenes in the web map
TRUTH_RGBA = (127, 209, 255, 205)


def _scene_date(path) -> str:
    """'2019-07-06' from an HLS name such as '...T10SGE.2019187.v1.4...' (year + day of year)."""
    import datetime

    m = re.search(r"\.(\d{4})(\d{3})\.v", Path(path).name)
    if not m:
        return ""
    d = datetime.date(int(m.group(1)), 1, 1) + datetime.timedelta(days=int(m.group(2)) - 1)
    return d.isoformat()


def _mask_png(mask: np.ndarray, rgba, path) -> None:
    from PIL import Image

    out = np.zeros(mask.shape + (4,), np.uint8)
    out[mask] = rgba
    Image.fromarray(out, "RGBA").save(path, optimize=True)


def export_web(root, checkpoint, out_dir, eval_json=None, n: int = 8, seed: int = 0, split: str = "test_new_tiles",
               final: bool = True, device: str = "cpu", log=print) -> dict:
    """Write the wildfire layer of the web map: n test scenes picked at random (not by score), each with a
    false-colour image, the MTBS reference, the U-Net map, per-scene scores and real map bounds.

    `final=False` marks the export as made with a test checkpoint: the web map then shows a warning.
    """
    import rasterio
    from PIL import Image
    from rasterio.warp import transform_bounds

    splits = make_splits(root)
    nbr_t = fit_nbr_threshold(splits["train"])["nbr_threshold"]
    model, stats = load_burnscar_model(checkpoint, device)
    import torch

    ck = torch.load(checkpoint, map_location="cpu")
    pairs = list(splits[split])
    random.Random(seed).shuffle(pairs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scenes = {}
    for img, mask in pairs[:n]:
        sid = f"{tile_of(img)}_{_scene_date(img)}"
        x, y = load_scene(img, mask)
        with rasterio.open(img) as src:
            w, s, e, nn = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        prob = predict_probability(model, x, stats, device)
        valid, truth = y >= 0, y == 1
        unet, nbrm = prob > 0.5, nbr_mask(x, nbr_t)
        d = out / sid
        d.mkdir(exist_ok=True)
        Image.fromarray((false_colour(x) * 255).astype(np.uint8), "RGB").save(d / "image.jpg", quality=88)
        _mask_png(truth & valid, TRUTH_RGBA, d / "truth.png")
        _mask_png(unet & valid, MODEL_RGBA, d / "model.png")
        _mask_png(nbrm & valid, MODEL_RGBA, d / "nbr.png")
        cu = scores_from_counts(confusion(unet, truth, valid))
        cb = scores_from_counts(confusion(nbrm, truth, valid))
        px_km2 = 0.03 * 0.03
        scenes[sid] = {
            "tile": tile_of(img), "date": _scene_date(img),
            "bounds": [[s, w], [nn, e]], "centre": [(s + nn) / 2, (w + e) / 2],
            "model": cu, "baseline": cb,
            "burned_km2_reference": round(float((truth & valid).sum()) * px_km2, 1),
            "burned_km2_model": round(float((unet & valid).sum()) * px_km2, 1),
        }
        log(f"{sid}: U-Net IoU {cu['iou']:.3f}, NBR IoU {cb['iou']:.3f}")
    summary = {}
    if eval_json:
        ev = json.loads(Path(eval_json).read_text())
        summary = {k: ev[k] for k in ("test", "test_new_tiles", "nbr_threshold", "unet_cutoff_tuned_on_valid") if k in ev}
    doc = {
        "model_status": "final" if final else "test-checkpoint",
        "checkpoint": {"epoch": ck.get("epoch"), "val_iou": ck.get("score")},
        "picked": f"{n} scenes from '{split}' at random (seed {seed}), not chosen by score",
        "nbr_threshold": nbr_t, "summary": summary, "scenes": scenes,
    }
    (out / "fire.json").write_text(json.dumps(doc, indent=1))
    log(f"wrote {len(scenes)} scenes to {out}")
    return doc
