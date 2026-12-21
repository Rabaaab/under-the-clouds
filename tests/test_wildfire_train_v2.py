"""End-to-end tests for the V2 experiment trainer on tiny synthetic scenes (offline, CPU)."""

import json

import numpy as np
import pytest

from test_burnscar import build_fake
from utc.wildfire import evaluate_v2 as ev
from utc.wildfire import train_v2 as tv


def test_make_input_adds_index_channels():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.02, 0.4, (6, 16, 16)).astype(np.float32)
    x[:, 0, 0] = np.nan
    stats = {"mean": [0.1] * 6, "std": [0.05] * 6}
    assert tv.make_input(x, stats, "bands6").shape == (6, 16, 16)
    z = tv.make_input(x, stats, "bands6+idx")
    assert z.shape == (8, 16, 16) and np.isfinite(z).all()
    assert np.abs(z[6:]).max() <= 2.0 + 1e-6


@pytest.mark.parametrize("cfg", [
    dict(features="bands6", loss="bce_dice", arch="unet", augment="basic"),
    dict(features="bands6+idx", loss="focal_dice", arch="unetplusplus", augment="strong"),
    dict(features="bands6", loss="bce_dice", arch="deeplabv3plus", augment="basic"),
])
def test_run_trains_scores_and_reloads(tmp_path, cfg):
    pytest.importorskip("segmentation_models_pytorch")
    root = build_fake(tmp_path / "data")
    c = tv.Config(name="t", split="v1", epochs=1, batch_size=2, crop=32, encoder="resnet18", pretrained=False, **cfg)
    res = tv.run(c, root, tmp_path / "runs", device="cpu", workers=0, log=lambda *_: None)
    d = tmp_path / "runs" / "t"
    assert (d / "model.pt").exists() and (d / "history.json").exists()
    assert res["n"]["test"] == 4 and 0.0 <= res["test_unet"]["iou"] <= 1.0
    rows = [json.loads(l) for l in (d / "test_rows.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and all("group" in r for r in rows)
    model, stats, feats = tv.load_model_v2(d / "model.pt")
    assert feats == cfg["features"]
    # the V2 evaluation accepts V2 checkpoints too
    img, mask = next(iter(zip(sorted((root / "validation").glob("*_merged.tif")),
                              sorted((root / "validation").glob("*.mask.tif")))))
    rec = ev.scene_record(model, stats, img, mask, -0.15, tta=True, features=feats)
    assert sum(rec["unc_count"]) == rec["valid_px"]


def test_compare_identical_runs_is_zero(tmp_path):
    d = tmp_path / "runs"
    for name in ("a", "b"):
        (d / name).mkdir(parents=True)
        rows = [{"scene": f"s{i}", "group": i, "ref_km2": 1.0, "unet": {"tp": 8 + i, "fp": 2, "fn": 2, "tn": 88}}
                for i in range(6)]
        (d / name / "test_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    res = tv.compare(d, "a", "b")
    assert res["n_scenes"] == 6 and res["iou_difference"] == pytest.approx(0.0)
    assert res["ci95"][0] == pytest.approx(0.0) and res["ci95"][1] == pytest.approx(0.0)


def test_grid_starts_with_leakage_experiment():
    g = tv.grid("datasets/wildfire_v2/splits_v2.json")
    assert g[0].name.startswith("M1") and len(g) == 18
    assert len({c.name for c in g}) == 18


def test_summarize_grid_pairs_seeds(tmp_path):
    d = tmp_path / "runs"
    for exp, bonus in (("M1_v2split", 0), ("M2_idx", 1)):
        for s in (0, 1):
            (d / f"{exp}_s{s}").mkdir(parents=True)
            rows = [{"scene": f"x{i}", "group": i, "ref_km2": 1.0,
                     "unet": {"tp": 8 + bonus, "fp": 2, "fn": 2 - bonus, "tn": 88}} for i in range(5)]
            (d / f"{exp}_s{s}" / "test_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            res = {"test_unet": ev.pooled(rows), "best_val_iou": 0.8,
                   "test_nbr": {"iou": 0.4}, "train_minutes": 10}
            (d / f"{exp}_s{s}" / "result.json").write_text(json.dumps(res))
    t = tv.summarize_grid(d)
    assert t["M1_v2split"]["seeds"] == 2 and "vs_baseline" not in t["M1_v2split"]
    assert t["M2_idx"]["vs_baseline"]["mean_iou_difference"] > 0
    assert (d / "grid_summary.json").exists()
