"""Tests for the multi-temporal and severity parts of the V2 trainer (synthetic data, offline, CPU)."""

import json

import numpy as np
import pytest

from test_burnscar import build_fake
from utc import burnscar as bs
from utc.wildfire import train_v2 as tv


def _add_fake_severity_and_pre(root, sev_dir, tmp_dir):
    """Severity = 1..3 inside the fake burn (by NBR), 0 outside; pre-fire = unburned vegetation (+ a cloudy corner)."""
    import rasterio

    for folder in ("training", "validation"):
        for img, mask in bs.list_pairs(root / folder):
            x, y = bs.load_scene(img, mask)
            sev = np.where(y == 1, 1 + (np.arange(y.size).reshape(y.shape) % 3), 0).astype(np.uint8)
            sev[y < 0] = 255
            with rasterio.open(img) as src:
                prof = src.profile
            sev_dir.mkdir(parents=True, exist_ok=True)
            with rasterio.open(sev_dir / f"{tv.scene_name(img)}.tif", "w",
                               **dict(prof, count=1, dtype="uint8", nodata=255)) as dst:
                dst.write(sev, 1)
            d = tmp_dir / tv.scene_name(img)
            d.mkdir(parents=True, exist_ok=True)
            pre = np.stack([np.full(y.shape, v, np.float32) for v in (0.05, 0.08, 0.07, 0.35, 0.20, 0.12)])
            with rasterio.open(d / "pre.tif", "w", **dict(prof, count=6, dtype="float32", nodata=None)) as dst:
                dst.write(pre)
            fm = np.zeros(y.shape, np.uint8)
            fm[:8, :8] = 0b10  # cloud
            with rasterio.open(d / "pre_fmask.tif", "w", **dict(prof, count=1, dtype="uint8", nodata=255)) as dst:
                dst.write(fm, 1)


def test_severity_scores_perfect_and_kappa():
    conf = np.diag([100, 50, 20, 10])
    s = tv.severity_scores(conf)
    assert s["macro_f1"] == pytest.approx(1.0) and s["quadratic_kappa"] == pytest.approx(1.0)
    off_by_one = np.array([[0, 100, 0, 0], [0, 0, 50, 0], [0, 0, 0, 20], [0, 0, 0, 10]])
    off_by_three = np.array([[0, 0, 0, 100], [0, 0, 50, 0], [0, 20, 0, 0], [10, 0, 0, 0]])
    assert tv.severity_scores(off_by_one)["quadratic_kappa"] > tv.severity_scores(off_by_three)["quadratic_kappa"]


def test_classify_dnbr_limits():
    d = np.array([-0.2, 0.05, 0.1, 0.2, 0.3, 0.7, np.nan])
    assert tv.classify_dnbr(d).tolist() == [0, 0, 1, 1, 2, 3, 0]


def test_fast_nbr_severity_fit_matches_brute_force(tmp_path):
    root = build_fake(tmp_path / "data")
    sev = tmp_path / "sev"
    _add_fake_severity_and_pre(root, sev, tmp_path / "temporal")
    pairs = bs.list_pairs(root / "training")[:4]
    fit = tv.fit_nbr_severity(pairs, sev, bins=8)
    # brute force over the same edges
    v_all, t_all = [], []
    for img, mask in pairs:
        x, y = bs.load_scene(img, mask)
        t = tv.load_severity(img, sev, y)
        v = bs.nbr(x)
        ok = (t >= 0) & np.isfinite(v)
        v_all.append(v[ok])
        t_all.append(t[ok])
    v, t = np.concatenate(v_all), np.concatenate(t_all)
    edges = np.quantile(v, np.linspace(0.01, 0.99, 8))
    best = max(tv.severity_scores(tv.severity_confusion(3 - np.digitize(v, [edges[i], edges[j], edges[k]]), t))["macro_f1"]
               for i in range(8) for j in range(i + 1, 8) for k in range(j + 1, 8))
    assert fit["train_macro_f1"] == pytest.approx(best)


def test_prepost_input_falls_back_to_post_where_pre_missing():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.02, 0.4, (6, 8, 8)).astype(np.float32)
    stats = {"mean": [0.1] * 6, "std": [0.05] * 6}
    pre = x.copy() + 0.05
    pre[:, :2, :2] = np.nan
    z = tv.make_input(x, stats, "prepost", pre)
    assert z.shape == (12, 8, 8)
    assert np.allclose(z[6:, :2, :2], z[:6, :2, :2])  # no pre value -> same as post (no change)
    assert not np.allclose(z[6:, 4:, 4:], z[:6, 4:, 4:])
    zd = tv.make_input(x, stats, "prepost+dnbr", pre)
    assert zd.shape == (14, 8, 8) and np.allclose(zd[13, :2, :2], 0.0)  # dNBR 0 where pre missing
    assert tv.make_input(x, stats, "prepost", None).shape == (12, 8, 8)


def test_siamese_forward_shape():
    torch = pytest.importorskip("torch")
    m = tv.build("siamese", "resnet18", 12, pretrained=False, classes=1)
    out = m(torch.zeros(2, 12, 64, 64))
    assert tuple(out.shape) == (2, 1, 64, 64)
    with pytest.raises(ValueError):
        tv.build("siamese", "resnet18", 6, pretrained=False)


@pytest.mark.parametrize("cfg", [
    dict(task="severity", features="bands6", arch="unet"),
    dict(task="severity", features="prepost+dnbr", arch="unet"),
    dict(task="burned", features="prepost", arch="siamese"),
    dict(task="burned", features="prepost+dnbr", arch="unet"),
])
def test_temporal_and_severity_runs(tmp_path, cfg):
    pytest.importorskip("segmentation_models_pytorch")
    root = build_fake(tmp_path / "data")
    sev, tem = tmp_path / "sev", tmp_path / "temporal"
    _add_fake_severity_and_pre(root, sev, tem)
    c = tv.Config(name="r", split="v1", epochs=1, batch_size=2, crop=32, encoder="resnet18", pretrained=False,
                  severity_dir=str(sev), temporal_dir=str(tem), **cfg)
    res = tv.run(c, root, tmp_path / "runs", device="cpu", workers=0, log=lambda *_: None)
    rows = [json.loads(l) for l in (tmp_path / "runs" / "r" / "test_rows.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    if cfg["task"] == "severity":
        assert 0 <= res["test_model"]["macro_f1"] <= 1 and res["test_dnbr_key_benson"] is not None
        assert res["test_scenes_with_prefire"] == 4
        assert np.array(rows[0]["model"]).shape == (4, 4)
    else:
        assert 0 <= res["test_unet"]["iou"] <= 1
    model, stats, feats = tv.load_model_v2(tmp_path / "runs" / "r" / "model.pt")
    assert feats == cfg["features"]


def test_grid_temporal_names_unique():
    g = tv.grid_temporal("s.json")
    assert len(g) == 15 and len({c.name for c in g}) == 15
    assert all(c.features.startswith("prepost") for c in g if c.name.startswith("M5"))
