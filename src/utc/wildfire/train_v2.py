"""Wildfire V2 experiments: one config = one training run, saved with everything needed to compare runs.

V1's `utc.burnscar.train` is left untouched (it reproduces the baseline). This module adds what the V2 plan
tests, each as a config option, so every change can be measured on its own:

    split      "v1" (V1 tile split) or a path to datasets/wildfire_v2/splits_v2.json (leak-free groups)
    features   "bands6" (V1) or "bands6+idx" (adds NBR and NDVI as two extra input channels)
    loss       "bce_dice" (V1) or "focal_dice"
    arch       "unet" (V1), "unetplusplus" or "deeplabv3plus" (same ResNet-34 encoder)
    augment    "basic" (V1: crop, flips, rotations) or "strong" (+ per-band gain, haze, noise)
    seed       random seed (runs are repeated with several seeds for statistics)
    task       "burned" (binary, V1) or "severity" (4 classes from MTBS: unburned/very low, low, moderate, high)
    features   also "prepost" (post + pre-fire bands, 12 channels) and "prepost+dnbr" (+ post NBR and dNBR)
    arch       also "siamese": one shared encoder for both dates, decoder fed [post, post - pre] features

Multi-temporal inputs read datasets/wildfire_v2/temporal/<scene>/pre.tif (+ pre_fmask.tif, written by
`hls_v2.collect`). Pixels without a clear pre-fire observation get the post-fire value (no change information),
so every pixel is still scored and single- and multi-date models are compared on identical pixels.

After training, the best checkpoint (by validation IoU) is scored on the split's test scenes with the same
per-scene rows as `evaluate_v2`, so runs can be compared scene by scene (paired tests).
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .. import burnscar as bs

FEATURES = {"bands6": 6, "bands6+idx": 8, "prepost": 12, "prepost+dnbr": 14}
N_SEVERITY = 4
IGNORE = 255


@dataclass
class Config:
    name: str
    split: str = "v1"
    features: str = "bands6"
    loss: str = "bce_dice"
    arch: str = "unet"
    augment: str = "basic"
    seed: int = 0
    epochs: int = 40
    batch_size: int = 8
    lr: float = 3e-4
    crop: int = 256
    encoder: str = "resnet34"
    pretrained: bool = True  # ImageNet weights (needs internet); False for offline tests
    task: str = "burned"
    temporal_dir: str = "datasets/wildfire_v2/temporal"
    severity_dir: str = "datasets/wildfire_v2/severity"


# ---------------------------------------------------------------- inputs


def scene_name(img) -> str:
    return Path(img).name.replace("_merged.tif", "")


def load_pre(img, temporal_dir) -> np.ndarray | None:
    """Pre-fire reflectance (6,H,W) on the scene grid, NaN where Fmask is not clear; None if not downloaded."""
    import rasterio

    from .hls_v2 import decode_fmask

    d = Path(temporal_dir) / scene_name(img)
    if not (d / "pre.tif").exists():
        return None
    with rasterio.open(d / "pre.tif") as src:
        pre = src.read().astype(np.float32)
    if (d / "pre_fmask.tif").exists():
        with rasterio.open(d / "pre_fmask.tif") as src:
            pre[:, ~decode_fmask(src.read(1))["clear"]] = np.nan
    return pre


def make_input(x: np.ndarray, stats: dict, features: str, pre: np.ndarray | None = None) -> np.ndarray:
    """Model input (C,H,W) from reflectance (6,H,W): standardised bands, plus indices / pre-fire bands if asked."""
    z = bs.normalize(x, stats)
    if features == "bands6":
        return z
    if features.startswith("prepost"):
        p = x.copy() if pre is None else np.where(np.isfinite(pre), pre, x)  # no clear pre value: no change
        zp = bs.normalize(p, stats)
        if features == "prepost":
            return np.concatenate([z, zp], axis=0)
        if features == "prepost+dnbr":
            nb_post = np.nan_to_num(bs.nbr(x), nan=0.0)
            dnbr = np.nan_to_num(bs.nbr(p), nan=0.0) - nb_post
            idx = np.stack([np.clip(nb_post, -1, 1), np.clip(dnbr, -1, 1)]).astype(np.float32) / 0.5
            return np.concatenate([z, zp, idx], axis=0)
    if features == "bands6+idx":
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = (x[bs.NIR] - x[2]) / (x[bs.NIR] + x[2])
        idx = np.stack([np.nan_to_num(bs.nbr(x), nan=0.0), np.nan_to_num(ndvi, nan=0.0)]).astype(np.float32)
        return np.concatenate([z, np.clip(idx, -1, 1) / 0.5], axis=0)  # indices live in -1..1; /0.5 ~ unit scale
    raise ValueError(f"unknown features: {features}")


def _strong(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """Radiometric augmentation on standardised bands: per-band gain/offset, haze, sensor noise."""
    c = 6
    gain = np.array([rng.uniform(0.9, 1.1) for _ in range(c)], np.float32)[:, None, None]
    off = np.array([rng.uniform(-0.1, 0.1) for _ in range(c)], np.float32)[:, None, None]
    x = x.copy()
    x[:c] = x[:c] * gain + off
    if rng.random() < 0.3:  # thin haze: brightens short wavelengths most
        x[:3] += np.float32(rng.uniform(0.0, 0.4))
    if rng.random() < 0.3:
        x[:c] += np.random.default_rng(rng.randrange(1 << 30)).normal(0, 0.05, x[:c].shape).astype(np.float32)
    return x


def dataset(pairs, stats, cfg: Config, train: bool):
    import torch
    from torch.utils.data import Dataset

    class D(Dataset):
        def __len__(self):
            return len(pairs)

        def __getitem__(self, i):
            rng = random.Random()
            x, y = bs.load_scene(*pairs[i])
            pre = load_pre(pairs[i][0], cfg.temporal_dir) if cfg.features.startswith("prepost") else None
            z = make_input(x, stats, cfg.features, pre)
            if cfg.task == "severity":  # labels 0..3, 255 ignored; stored as y = label, -1 = ignored
                y = load_severity(pairs[i][0], cfg.severity_dir, y)
            if train and cfg.crop and cfg.crop < y.shape[0]:
                r, c = rng.randint(0, y.shape[0] - cfg.crop), rng.randint(0, y.shape[1] - cfg.crop)
                z, y = z[:, r:r + cfg.crop, c:c + cfg.crop], y[r:r + cfg.crop, c:c + cfg.crop]
            if train:
                k = rng.randint(0, 3)
                z, y = np.rot90(z, k, axes=(1, 2)), np.rot90(y, k)
                if rng.random() < 0.5:
                    z, y = z[:, :, ::-1], y[:, ::-1]
                if cfg.augment == "strong":
                    z = _strong(np.ascontiguousarray(z), rng)
            if cfg.task == "severity":
                return (torch.from_numpy(np.ascontiguousarray(z)),
                        torch.from_numpy(np.where(y >= 0, y, IGNORE).astype(np.int64).copy()),
                        torch.from_numpy((y >= 0).astype(np.float32)[None].copy()))
            return (torch.from_numpy(np.ascontiguousarray(z)),
                    torch.from_numpy((y == 1).astype(np.float32)[None].copy()),
                    torch.from_numpy((y >= 0).astype(np.float32)[None].copy()))

    return D()


def load_severity(img, severity_dir, y_binary: np.ndarray) -> np.ndarray:
    """Severity labels (H,W) int16: 0..3, -1 where ignored (MTBS 255 or no data in the scene)."""
    import rasterio

    p = Path(severity_dir) / f"{scene_name(img)}.tif"
    if not p.exists():
        return np.full(y_binary.shape, -1, np.int16)
    with rasterio.open(p) as src:
        s = src.read(1).astype(np.int16)
    s[(s == IGNORE) | (y_binary < 0)] = -1
    return s


# ---------------------------------------------------------------- model and loss


class _Siamese:
    """Factory for the Siamese U-Net (kept lazy so torch is only imported when needed)."""

    @staticmethod
    def make(encoder: str, pretrained: bool, classes: int):
        import torch
        import torch.nn as nn

        class SiameseUNet(nn.Module):
            """Shared encoder on post (channels 0-5) and pre (6-11); each level fuses [post, post - pre]."""

            def __init__(self):
                super().__init__()
                base = build("unet", encoder, 6, pretrained, classes)
                self.encoder, self.decoder, self.segmentation_head = base.encoder, base.decoder, base.segmentation_head
                self.fuse = nn.ModuleList(nn.Conv2d(2 * c, c, 1) for c in base.encoder.out_channels)

            def forward(self, x):
                fp, fq = self.encoder(x[:, :6]), self.encoder(x[:, 6:12])
                feats = [f(torch.cat([a, a - b], 1)) for f, a, b in zip(self.fuse, fp, fq)]
                return self.segmentation_head(self.decoder(feats))

        return SiameseUNet()


def build(arch: str, encoder: str, in_channels: int, pretrained: bool = True, classes: int = 1):
    import segmentation_models_pytorch as smp

    if arch == "siamese":
        if in_channels != 12:
            raise ValueError("the Siamese U-Net needs features='prepost' (12 channels)")
        return _Siamese.make(encoder, pretrained, classes)
    cls = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}[arch]
    return cls(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, in_channels=in_channels,
               classes=classes)


def loss_fn(name: str):
    import torch
    import torch.nn.functional as F

    from ..model import bce_dice_loss

    if name == "bce_dice":
        return bce_dice_loss

    def focal_dice(logits, targets, valid, gamma: float = 2.0, alpha: float = 0.25, eps: float = 1e-6):
        valid = valid.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)
        a = alpha * targets + (1 - alpha) * (1 - targets)
        focal = (a * (1 - pt) ** gamma * bce * valid).sum() / valid.sum().clamp(min=1.0)
        pv, tv = p * valid, targets * valid
        dice = 1 - (2 * (pv * tv).sum((1, 2, 3)) + eps) / (pv.sum((1, 2, 3)) + tv.sum((1, 2, 3)) + eps)
        return 10.0 * focal + dice.mean()  # focal values are ~10x smaller than BCE; keep both terms comparable

    if name == "focal_dice":
        return focal_dice
    raise ValueError(f"unknown loss: {name}")


def severity_loss(weights):
    """Class-weighted cross-entropy for the 4 severity classes, ignoring label 255."""
    import torch
    import torch.nn.functional as F

    w = torch.as_tensor(weights, dtype=torch.float32)

    def f(logits, targets, valid=None):
        return F.cross_entropy(logits, targets, weight=w.to(logits.device), ignore_index=IGNORE)

    return f


def load_model_v2(checkpoint, device: str = "cpu"):
    """(model, stats, features) for V2 checkpoints and for V1 checkpoints (V1 = unet, bands6, 1 class)."""
    import torch

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    arch, feats = ck.get("arch", "unet"), ck.get("features", "bands6")
    model = build(arch, ck["encoder"], ck["in_channels"], pretrained=False, classes=ck.get("classes", 1))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck["stats"], feats


def predict_probability_v2(model, x, stats, features: str = "bands6", device: str = "cpu", pre=None) -> np.ndarray:
    """Burn probability (H,W)."""
    from ..infer import predict_scene

    return predict_scene(model, make_input(x, stats, features, pre), size=256, overlap=64, device=device)


def predict_classes_v2(model, x, stats, features: str = "bands6", device: str = "cpu", pre=None,
                       size: int = 256, overlap: int = 64) -> np.ndarray:
    """Class probabilities (C,H,W) for a multi-class model, overlapping tiles averaged."""
    import torch

    from ..preprocess import tile_positions

    z = make_input(x, stats, features, pre)
    _, h, w = z.shape
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        z = np.pad(z, ((0, 0), (0, ph), (0, pw)), mode="edge")
    _, hp, wp = z.shape
    model = model.to(device).eval()
    out, cnt = None, np.zeros((hp, wp), np.float32)
    with torch.no_grad():
        for r, c in tile_positions(hp, wp, size, size - overlap):
            t = torch.from_numpy(np.ascontiguousarray(z[None, :, r:r + size, c:c + size])).float().to(device)
            pr = torch.softmax(model(t), 1)[0].cpu().numpy()
            if out is None:
                out = np.zeros((pr.shape[0], hp, wp), np.float32)
            out[:, r:r + size, c:c + size] += pr
            cnt[r:r + size, c:c + size] += 1
    return (out / np.maximum(cnt, 1))[:, :h, :w]


# ---------------------------------------------------------------- severity scores and baselines


def severity_confusion(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """4x4 counts [truth, pred] over pixels with a label (truth 0..3)."""
    ok = (truth >= 0) & (truth < N_SEVERITY)
    return np.bincount(truth[ok].astype(int) * N_SEVERITY + pred[ok].astype(int),
                       minlength=N_SEVERITY ** 2).reshape(N_SEVERITY, N_SEVERITY)


def severity_scores(conf) -> dict:
    """Per-class IoU and F1, macro F1, accuracy and quadratic weighted kappa from a 4x4 [truth, pred] matrix."""
    from .severity import CLASSES

    c = np.asarray(conf, dtype=float)
    tp = np.diag(c)
    fp, fn = c.sum(0) - tp, c.sum(1) - tp
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
    iou = np.divide(tp, tp + fp + fn, out=np.zeros_like(tp), where=(tp + fp + fn) > 0)
    n = c.sum()
    k = len(c)
    wgt = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    expected = np.outer(c.sum(1), c.sum(0)) / max(n, 1)
    qwk = 1 - (wgt * c).sum() / max((wgt * expected).sum(), 1e-12)
    return {"per_class_f1": dict(zip(CLASSES, f1.round(4).tolist())),
            "per_class_iou": dict(zip(CLASSES, iou.round(4).tolist())),
            "macro_f1": float(f1.mean()), "burned_classes_macro_f1": float(f1[1:].mean()),
            "accuracy": float(tp.sum() / max(n, 1)), "quadratic_kappa": float(qwk)}


# dNBR class limits used for MTBS-style thresholds (Key & Benson 2006): < 0.10 unburned, < 0.27 low,
# < 0.66 moderate (moderate-low and moderate-high together), >= 0.66 high.
DNBR_LIMITS = (0.10, 0.27, 0.66)


def classify_dnbr(dnbr: np.ndarray, limits=DNBR_LIMITS) -> np.ndarray:
    return np.digitize(np.nan_to_num(dnbr, nan=-1.0), limits).astype(np.int16)


def fit_nbr_severity(pairs, severity_dir, bins: int = 40, max_pixels_per_scene: int = 20000, seed: int = 0) -> dict:
    """Three post-fire NBR cut-offs (lower NBR = more severe) that maximise macro F1 on the train scenes."""
    rng = np.random.default_rng(seed)
    v_all, t_all = [], []
    for img, mask in pairs:
        x, y = bs.load_scene(img, mask)
        t = load_severity(img, severity_dir, y)
        v = bs.nbr(x)
        ok = (t >= 0) & np.isfinite(v)
        idx = np.flatnonzero(ok)
        if idx.size > max_pixels_per_scene:
            idx = rng.choice(idx, max_pixels_per_scene, replace=False)
        v_all.append(v.ravel()[idx])
        t_all.append(t.ravel()[idx])
    v, t = np.concatenate(v_all), np.concatenate(t_all)
    edges = np.quantile(v, np.linspace(0.01, 0.99, bins))
    # per-class histogram over the intervals between edges; a cut at edge m puts intervals 0..m below it
    b = np.digitize(v, edges)  # 0..bins
    hist = np.zeros((N_SEVERITY, bins + 1))
    np.add.at(hist, (t.astype(int), b), 1)
    cum = np.cumsum(hist, axis=1)
    total = hist.sum(1)
    best, cut = -1.0, None
    for i in range(bins):
        for j in range(i + 1, bins):
            for k in range(j + 1, bins):
                # pred 3 for v < e_i, 2 for e_i <= v < e_j, 1 for e_j <= v < e_k, 0 above (columns: pred 0..3)
                c3, c2, c1 = cum[:, i], cum[:, j] - cum[:, i], cum[:, k] - cum[:, j]
                conf = np.stack([total - cum[:, k], c1, c2, c3], axis=1)
                f = severity_scores(conf)["macro_f1"]
                if f > best:
                    best, cut = f, (float(edges[i]), float(edges[j]), float(edges[k]))
    return {"nbr_cuts_high_moderate_low": cut, "train_macro_f1": best, "pixels": int(v.size)}


def nbr_severity(x: np.ndarray, cuts) -> np.ndarray:
    return (3 - np.digitize(np.nan_to_num(bs.nbr(x), nan=1.0), cuts)).astype(np.int16)


# ---------------------------------------------------------------- run


def get_splits(root, split: str) -> dict:
    """{'train','valid','test'} pairs. v1: V1 tile split (test = official folder); else splits_v2.json groups."""
    if split == "v1":
        s = bs.make_splits(root)
        return {"train": s["train"], "valid": s["valid"], "test": s["test"]}
    from .dataset_v2 import load_split_pairs

    s = load_split_pairs(root, split)
    return {"train": s["train"], "valid": s["valid"], "test": s["test_internal"]}


def _seed_all(seed: int):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run(cfg: Config, root, out_dir, device: str | None = None, limit: int | None = None, workers: int = 2,
        log=print) -> dict:
    """Train one config, keep the best checkpoint, score its test scenes. Writes into out_dir/cfg.name/."""
    import torch
    from torch.utils.data import DataLoader

    from ..metrics import scores_from_counts
    from ..model import save_checkpoint
    from . import evaluate_v2 as ev

    if cfg.task == "severity":
        return run_severity(cfg, root, out_dir, device, limit, workers, log)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    _seed_all(cfg.seed)
    run_dir = Path(out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    sp = get_splits(root, cfg.split)
    tr, va, te = sp["train"][:limit], sp["valid"][:limit], sp["test"][:limit]
    log(f"[{cfg.name}] {len(tr)} train / {len(va)} valid / {len(te)} test scenes; device {device}")
    stats = bs.band_stats(tr)
    nb = bs.fit_nbr_threshold(tr)["nbr_threshold"]
    model = build(cfg.arch, cfg.encoder, FEATURES[cfg.features], cfg.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    tl = DataLoader(dataset(tr, stats, cfg, True), batch_size=cfg.batch_size, shuffle=True, num_workers=workers,
                    drop_last=len(tr) > cfg.batch_size, generator=g)
    vl = DataLoader(dataset(va, stats, cfg, False), batch_size=max(1, cfg.batch_size // 2), num_workers=workers)
    lossf = loss_fn(cfg.loss)

    def epoch(loader, train):
        model.train(train)
        c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        tot, n = 0.0, 0
        with torch.set_grad_enabled(train):
            for x, y, v in loader:
                x, y, v = x.to(device), y.to(device), v.to(device)
                logits = model(x)
                loss = lossf(logits, y, v)
                if train:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                p, t, ok = torch.sigmoid(logits) > 0.5, y.bool(), v.bool()
                c["tp"] += int((p & t & ok).sum())
                c["fp"] += int((p & ~t & ok).sum())
                c["fn"] += int((~p & t & ok).sum())
                c["tn"] += int((~p & ~t & ok).sum())
                tot += float(loss.item())
                n += 1
        return tot / max(n, 1), scores_from_counts(c)["iou"]

    ck_path = run_dir / "model.pt"
    history, best, t0 = [], -1.0, time.time()
    for e in range(1, cfg.epochs + 1):
        trl, tri = epoch(tl, True)
        val, vai = epoch(vl, False)
        sched.step()
        history.append({"epoch": e, "train_loss": trl, "train_iou": tri, "val_loss": val, "val_iou": vai})
        log(f"[{cfg.name}] epoch {e} train_iou {tri:.4f} val_iou {vai:.4f}")
        if vai > best:
            best = vai
            save_checkpoint(ck_path, model, cfg.encoder, FEATURES[cfg.features],
                            {"arch": cfg.arch, "features": cfg.features, "stats": stats, "epoch": e, "score": vai,
                             "task": "burn_scar", "config": asdict(cfg)})
    minutes = (time.time() - t0) / 60

    # score the best checkpoint on the test scenes, one row per scene
    model, stats, feats = load_model_v2(ck_path, device)
    groups = ev.location_groups([ev.scene_meta(p[0])["bounds"] for p in te]) if te else []
    rows = []
    for (img, mask), grp in zip(te, groups):
        x, y = bs.load_scene(img, mask)
        truth, valid = y == 1, y >= 0
        pre = load_pre(img, cfg.temporal_dir) if feats.startswith("prepost") else None
        prob = predict_probability_v2(model, x, stats, feats, device, pre)
        r = {"scene": Path(img).name.replace("_merged.tif", ""), "group": grp,
             "ref_km2": float(truth[valid].sum() * ev.PIXEL_KM2),
             "unet": ev.confusion(prob > 0.5, truth, valid), "nbr": ev.confusion(bs.nbr_mask(x, nb), truth, valid)}
        r["unet_km2"] = (r["unet"]["tp"] + r["unet"]["fp"]) * ev.PIXEL_KM2
        r["nbr_km2"] = (r["nbr"]["tp"] + r["nbr"]["fp"]) * ev.PIXEL_KM2
        rows.append(r)
    with (run_dir / "test_rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    result = {"config": asdict(cfg), "best_epoch": max(history, key=lambda h: h["val_iou"])["epoch"],
              "best_val_iou": best, "train_minutes": round(minutes, 1), "nbr_threshold": nb,
              "n": {"train": len(tr), "valid": len(va), "test": len(te)},
              "test_unet": ev.pooled(rows, "unet"), "test_nbr": ev.pooled(rows, "nbr"),
              "test_scene_iou_median": float(np.nanmedian([ev.scene_iou(r) for r in rows])) if rows else None}
    (run_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    log(f"[{cfg.name}] best val IoU {best:.4f} (epoch {result['best_epoch']}); test IoU "
        f"{result['test_unet']['iou']:.4f} vs NBR {result['test_nbr']['iou']:.4f}; {minutes:.1f} min")
    return result


def run_severity(cfg: Config, root, out_dir, device=None, limit=None, workers: int = 2, log=print) -> dict:
    """Train a 4-class severity model; best checkpoint by validation macro F1; score test scenes + baselines."""
    import torch
    from torch.utils.data import DataLoader

    from ..model import save_checkpoint
    from . import evaluate_v2 as ev

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    _seed_all(cfg.seed)
    run_dir = Path(out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    sp = get_splits(root, cfg.split)
    tr, va, te = sp["train"][:limit], sp["valid"][:limit], sp["test"][:limit]
    log(f"[{cfg.name}] severity: {len(tr)} train / {len(va)} valid / {len(te)} test scenes; device {device}")
    stats = bs.band_stats(tr)
    counts = np.zeros(N_SEVERITY)
    for img, mask in tr:
        t = load_severity(img, cfg.severity_dir, bs.load_scene(img, mask)[1])
        counts += np.bincount(t[t >= 0].ravel(), minlength=N_SEVERITY)[:N_SEVERITY]
    weights = (counts.sum() / np.maximum(counts, 1)) ** 0.5  # inverse square-root frequency
    weights = (weights / weights.mean()).tolist()
    model = build(cfg.arch, cfg.encoder, FEATURES[cfg.features], cfg.pretrained, N_SEVERITY).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    tl = DataLoader(dataset(tr, stats, cfg, True), batch_size=cfg.batch_size, shuffle=True, num_workers=workers,
                    drop_last=len(tr) > cfg.batch_size, generator=g)
    vl = DataLoader(dataset(va, stats, cfg, False), batch_size=max(1, cfg.batch_size // 2), num_workers=workers)
    lossf = severity_loss(weights)

    def epoch(loader, train):
        model.train(train)
        conf, tot, n = np.zeros((N_SEVERITY, N_SEVERITY)), 0.0, 0
        with torch.set_grad_enabled(train):
            for x, y, _ in loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = lossf(logits, y)
                if train:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                yy = y.cpu().numpy()
                conf += severity_confusion(logits.argmax(1).cpu().numpy(), np.where(yy == IGNORE, -1, yy))
                tot += float(loss.item())
                n += 1
        return tot / max(n, 1), severity_scores(conf)["macro_f1"]

    ck_path = run_dir / "model.pt"
    history, best, t0 = [], -1.0, time.time()
    for e in range(1, cfg.epochs + 1):
        trl, trf = epoch(tl, True)
        val, vaf = epoch(vl, False)
        sched.step()
        history.append({"epoch": e, "train_loss": trl, "train_macro_f1": trf, "val_loss": val, "val_macro_f1": vaf})
        log(f"[{cfg.name}] epoch {e} train_macroF1 {trf:.4f} val_macroF1 {vaf:.4f}")
        if vaf > best:
            best = vaf
            save_checkpoint(ck_path, model, cfg.encoder, FEATURES[cfg.features],
                            {"arch": cfg.arch, "features": cfg.features, "stats": stats, "epoch": e, "score": vaf,
                             "classes": N_SEVERITY, "task": "burn_severity", "class_weights": weights,
                             "config": asdict(cfg)})
    minutes = (time.time() - t0) / 60

    fit = fit_nbr_severity(tr, cfg.severity_dir)
    model, stats, feats = load_model_v2(ck_path, device)
    groups = ev.location_groups([ev.scene_meta(p[0])["bounds"] for p in te]) if te else []
    totals = {k: np.zeros((N_SEVERITY, N_SEVERITY)) for k in ("model", "nbr", "dnbr")}
    rows = []
    for (img, mask), grp in zip(te, groups):
        x, y = bs.load_scene(img, mask)
        t = load_severity(img, cfg.severity_dir, y)
        pre = load_pre(img, cfg.temporal_dir)
        prob = predict_classes_v2(model, x, stats, feats, device, pre if feats.startswith("prepost") else None)
        r = {"scene": scene_name(img), "group": grp,
             "model": severity_confusion(prob.argmax(0), t).tolist(),
             "nbr": severity_confusion(nbr_severity(x, fit["nbr_cuts_high_moderate_low"]), t).tolist()}
        if pre is not None:
            p = np.where(np.isfinite(pre), pre, np.nan)
            r["dnbr"] = severity_confusion(classify_dnbr(bs.nbr(p) - bs.nbr(x)), t).tolist()
        for k in totals:
            if k in r:
                totals[k] += np.array(r[k])
        rows.append(r)
    with (run_dir / "test_rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    result = {"config": asdict(cfg), "task": "severity", "best_epoch": max(history, key=lambda h: h["val_macro_f1"])["epoch"],
              "best_val_macro_f1": best, "train_minutes": round(minutes, 1), "class_weights": weights,
              "train_class_pixels": counts.astype(int).tolist(), "nbr_baseline": fit,
              "n": {"train": len(tr), "valid": len(va), "test": len(te)},
              "test_model": severity_scores(totals["model"]), "test_nbr_post_only": severity_scores(totals["nbr"]),
              "test_dnbr_key_benson": severity_scores(totals["dnbr"]) if totals["dnbr"].sum() else None,
              "test_scenes_with_prefire": sum("dnbr" in r for r in rows),
              "note": "MTBS severity is itself thresholded dNBR: scores measure agreement with MTBS, "
                      "not ecological damage."}
    (run_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    log(f"[{cfg.name}] test macro F1 {result['test_model']['macro_f1']:.4f} vs post-NBR "
        f"{result['test_nbr_post_only']['macro_f1']:.4f}; {minutes:.1f} min")
    return result


# ---------------------------------------------------------------- the planned grid


def grid(splits_json: str) -> list[Config]:
    """Stage 3 experiments, in priority order (each with 3 seeds). M1 first: it measures the leakage effect."""
    out = []
    for seed in (0, 1, 2):
        out.append(Config(f"M1_v2split_s{seed}", split=splits_json, seed=seed))
    for seed in (0, 1, 2):
        out.append(Config(f"M2_idx_s{seed}", split=splits_json, features="bands6+idx", seed=seed))
    for seed in (0, 1, 2):
        out.append(Config(f"M3_focal_s{seed}", split=splits_json, loss="focal_dice", seed=seed))
    for seed in (0, 1, 2):
        out.append(Config(f"M3_strongaug_s{seed}", split=splits_json, augment="strong", seed=seed))
    for arch in ("unetplusplus", "deeplabv3plus"):
        for seed in (0, 1, 2):
            out.append(Config(f"M4_{arch}_s{seed}", split=splits_json, arch=arch, seed=seed))
    return out


def grid_temporal(splits_json: str) -> list[Config]:
    """Stage 4: multi-temporal burned-area models (M5) and severity models (S1), 3 seeds each.

    M5 needs pre-fire images (hls_v2.collect with a NASA Earthdata token); S1 needs the MTBS severity labels
    (severity.build). M1 (single date, same split) is the reference for M5.
    """
    out = []
    for seed in (0, 1, 2):
        out.append(Config(f"M5_prepost_s{seed}", split=splits_json, features="prepost", seed=seed))
    for seed in (0, 1, 2):
        out.append(Config(f"M5_prepostdnbr_s{seed}", split=splits_json, features="prepost+dnbr", seed=seed))
    for seed in (0, 1, 2):
        out.append(Config(f"M5_siamese_s{seed}", split=splits_json, features="prepost", arch="siamese", seed=seed))
    for seed in (0, 1, 2):
        out.append(Config(f"S1_post_s{seed}", split=splits_json, task="severity", seed=seed))
    for seed in (0, 1, 2):
        out.append(Config(f"S1_prepost_s{seed}", split=splits_json, task="severity", features="prepost+dnbr",
                          seed=seed))
    return out


def compare(out_dir, a: str, b: str) -> dict:
    """Paired comparison of two runs on the same test scenes: IoU difference with a bootstrap interval."""
    from scipy.stats import wilcoxon

    from . import evaluate_v2 as ev

    def rows(name):
        return {json.loads(l)["scene"]: json.loads(l)
                for l in (Path(out_dir) / name / "test_rows.jsonl").read_text(encoding="utf-8").splitlines()}

    ra, rb = rows(a), rows(b)
    common = sorted(set(ra) & set(rb))
    merged = [{"group": ra[s].get("group", i), "a": ra[s]["unet"], "b": rb[s]["unet"], "ref_km2": ra[s]["ref_km2"]}
              for i, s in enumerate(common)]
    diff = ev.pooled([{"unet": m["a"], "ref_km2": m["ref_km2"]} for m in merged])["iou"] - \
        ev.pooled([{"unet": m["b"], "ref_km2": m["ref_km2"]} for m in merged])["iou"]
    lo, hi = ev.bootstrap(merged, lambda s: ev.pooled([{"unet": m["a"], "ref_km2": 0} for m in s])["iou"]
                          - ev.pooled([{"unet": m["b"], "ref_km2": 0} for m in s])["iou"], n=2000)
    sa = [ev.scene_iou({"unet": m["a"]}) for m in merged if m["ref_km2"] > 0]
    sb = [ev.scene_iou({"unet": m["b"]}) for m in merged if m["ref_km2"] > 0]
    p = float(wilcoxon(sa, sb).pvalue) if len(sa) >= 5 and any(x != y for x, y in zip(sa, sb)) else float("nan")
    return {"a": a, "b": b, "n_scenes": len(common), "iou_difference": diff, "ci95": [lo, hi], "wilcoxon_p": p}


def summarize_grid(out_dir, baseline_prefix: str = "M1_v2split") -> dict:
    """Mean ± sd over seeds per experiment, and paired comparisons with the baseline run of the same seed."""
    out_dir = Path(out_dir)
    runs = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in out_dir.glob("*/result.json")}
    runs = {k: v for k, v in runs.items() if v.get("task", "burned") != "severity"}  # see summarize_severity
    exps: dict = {}
    for name, r in runs.items():
        exps.setdefault(name.rsplit("_s", 1)[0], []).append((name, r))
    table = {}
    for exp, items in sorted(exps.items()):
        test = [r["test_unet"]["iou"] for _, r in items]
        val = [r["best_val_iou"] for _, r in items]
        row = {"seeds": len(items), "test_iou_mean": float(np.mean(test)), "test_iou_sd": float(np.std(test)),
               "val_iou_mean": float(np.mean(val)), "nbr_test_iou": items[0][1]["test_nbr"]["iou"],
               "minutes_mean": float(np.mean([r["train_minutes"] for _, r in items]))}
        if exp != baseline_prefix:
            comps = []
            for name, _ in items:
                base = f"{baseline_prefix}_s{name.rsplit('_s', 1)[1]}"
                if base in runs:
                    comps.append(compare(out_dir, name, base))
            if comps:
                row["vs_baseline"] = {"mean_iou_difference": float(np.mean([c["iou_difference"] for c in comps])),
                                      "per_seed": comps}
        table[exp] = row
    (out_dir / "grid_summary.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    return table


def summarize_severity(out_dir) -> dict:
    """Severity runs: model vs post-fire NBR cut-offs vs dNBR (Key & Benson), mean ± sd over seeds."""
    out_dir = Path(out_dir)
    exps: dict = {}
    for p in out_dir.glob("*/result.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("task") == "severity":
            exps.setdefault(p.parent.name.rsplit("_s", 1)[0], []).append(r)
    table = {}
    for exp, rs in sorted(exps.items()):
        def ms(key, field="macro_f1"):
            v = [r[key][field] for r in rs if r.get(key)]
            return (float(np.mean(v)), float(np.std(v))) if v else None
        table[exp] = {"seeds": len(rs), "model_macro_f1": ms("test_model"), "model_kappa": ms("test_model", "quadratic_kappa"),
                      "nbr_post_macro_f1": ms("test_nbr_post_only"), "dnbr_macro_f1": ms("test_dnbr_key_benson"),
                      "per_class_f1_seed0": rs[0]["test_model"]["per_class_f1"]}
    (out_dir / "severity_summary.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    return table
