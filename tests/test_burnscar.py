import json

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from utc import burnscar as bs
from utc.burnscar_cli import main as cli_main
from utc.io import write_geotiff

CRS_UTM = CRS.from_epsg(32610)


def fake_scene(seed, size=64):
    """6-band reflectance with a burned disc (low NIR, high SWIR2) and a mask with 1 / 0 / -1, like the real files."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    burned = (yy - size / 2 + rng.integers(-8, 8)) ** 2 + (xx - size / 2) ** 2 < (size / 4) ** 2
    x = np.empty((6, size, size), np.float32)
    base = [0.05, 0.08, 0.07, 0.35, 0.20, 0.12]  # vegetation
    burn = [0.05, 0.06, 0.08, 0.15, 0.25, 0.25]  # burned: low NIR, high SWIR
    for b in range(6):
        x[b] = np.where(burned, burn[b], base[b]) + rng.normal(0, 0.01, (size, size))
    x = np.clip(x, 0.001, 1)
    x[:, :2, :2] = 0.0  # nodata pixels (nodata value is 0)
    y = burned.astype(np.int16)
    y[:2, :2] = -1
    return x, y


def build_fake(root, train_tiles=("T10SGE", "T11SKV", "T12SVC", "T13TCL", "T14SNB"), test_tiles=("T10SGE", "T99ZZZ")):
    k = 0
    for folder, tiles in (("training", train_tiles), ("validation", test_tiles)):
        d = root / folder
        d.mkdir(parents=True, exist_ok=True)
        for tile in tiles:
            for date in ("2019187", "2020247"):
                x, y = fake_scene(k)
                stem = f"subsetted_512x512_HLS.S30.{tile}.{date}.v1.4"
                tr = from_origin(500000, 4000000, 30, 30)
                write_geotiff(d / f"{stem}_merged.tif", x, tr, CRS_UTM, nodata=0.0)
                write_geotiff(d / f"{stem}.mask.tif", y, tr, CRS_UTM)
                k += 1
    return root


def test_tile_of_real_name():
    assert bs.tile_of("subsetted_512x512_HLS.S30.T10SGE.2019187.v1.4_merged.tif") == "T10SGE"


def test_splits_hold_out_whole_tiles(tmp_path):
    sp = bs.make_splits(build_fake(tmp_path), val_fraction=0.2)
    train_tiles = {bs.tile_of(p[0]) for p in sp["train"]}
    val_tiles = {bs.tile_of(p[0]) for p in sp["valid"]}
    assert sp["valid"] and sp["train"] and not (train_tiles & val_tiles)
    assert len(sp["train"]) + len(sp["valid"]) == 10
    assert len(sp["test"]) == 4
    assert {bs.tile_of(p[0]) for p in sp["test_new_tiles"]} == {"T99ZZZ"}


def test_load_scene_nodata_and_mask(tmp_path):
    sp = bs.make_splits(build_fake(tmp_path))
    x, y = bs.load_scene(*sp["test"][0])
    assert x.shape == (6, 64, 64) and np.isnan(x[:, 0, 0]).all()
    assert y.dtype == np.int8 and y[0, 0] == -1 and set(np.unique(y)) <= {-1, 0, 1}


def test_nbr_baseline_finds_the_burn(tmp_path):
    sp = bs.make_splits(build_fake(tmp_path))
    fit = bs.fit_nbr_threshold(sp["train"])
    assert -1 < fit["nbr_threshold"] < 1 and fit["train_iou"] > 0.9


def test_normalize_has_no_nan(tmp_path):
    sp = bs.make_splits(build_fake(tmp_path))
    stats = bs.band_stats(sp["train"])
    x, _ = bs.load_scene(*sp["train"][0])
    z = bs.normalize(x, stats)
    assert np.isfinite(z).all() and z.dtype == np.float32


def test_train_evaluate_predict_end_to_end(tmp_path):
    pytest.importorskip("segmentation_models_pytorch")
    root = build_fake(tmp_path / "data")
    ckpt = tmp_path / "m.pt"
    cli_main(["train", "--root", str(root), "--out", str(ckpt), "--epochs", "1", "--batch-size", "2",
              "--crop", "32", "--no-pretrained", "--encoder", "resnet18", "--workers", "0", "--device", "cpu"])
    assert ckpt.exists() and ckpt.with_suffix(".history.json").exists()

    out = tmp_path / "eval.json"
    fig = tmp_path / "ex.png"
    cli_main(["evaluate", "--root", str(root), "--checkpoint", str(ckpt), "--out", str(out), "--examples", str(fig)])
    res = json.loads(out.read_text())
    assert res["test"]["n_scenes"] == 4 and res["test_new_tiles"]["n_scenes"] == 2
    for key in ("baseline_nbr", "unet_0.5", "unet_tuned"):
        assert 0.0 <= res["test"][key]["iou"] <= 1.0
    assert fig.exists()

    img = next((root / "validation").glob("*_merged.tif"))
    info = bs.predict_file(ckpt, img, tmp_path / "burned.tif", tmp_path / "burned.geojson")
    assert (tmp_path / "burned.tif").exists() and info["input_scaled_by_10000"] is False
    assert info["burned_km2"] is not None


def test_export_web_writes_map_files(tmp_path):
    pytest.importorskip("segmentation_models_pytorch")
    root = build_fake(tmp_path / "data")
    ckpt = tmp_path / "m.pt"
    cli_main(["train", "--root", str(root), "--out", str(ckpt), "--epochs", "1", "--batch-size", "2",
              "--crop", "32", "--no-pretrained", "--encoder", "resnet18", "--workers", "0", "--device", "cpu"])
    out = tmp_path / "fire"
    doc = bs.export_web(root, ckpt, out, n=2, final=False, log=lambda *a: None)
    assert doc["model_status"] == "test-checkpoint" and len(doc["scenes"]) == 2
    for sid, e in doc["scenes"].items():
        for f in ("image.jpg", "truth.png", "model.png", "nbr.png"):
            assert (out / sid / f).exists()
        (s, w), (n, east) = e["bounds"]
        assert -90 <= s < n <= 90 and -180 <= w < east <= 180
        assert e["date"] in ("2019-07-06", "2020-09-03")
    assert json.loads((out / "fire.json").read_text())["scenes"]
