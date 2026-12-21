"""Tests for MTBS severity labels on a scene grid (synthetic rasters)."""

import numpy as np
from rasterio.transform import from_origin

from test_burnscar import CRS_UTM, build_fake
from utc.io import write_geotiff
from utc.wildfire import severity as sv


def test_map_mtbs_classes():
    a = np.array([0, 1, 2, 3, 4, 5, 6], np.uint8)
    assert sv.map_mtbs(a).tolist() == [0, 0, 1, 2, 3, 0, 255]


def test_scene_labels_align_and_respect_nodata(tmp_path):
    root = build_fake(tmp_path / "data")
    img = sorted((root / "training").glob("*2019187*_merged.tif"))[0]
    mask = img.with_name(img.name.replace("_merged.tif", ".mask.tif"))
    # a mosaic covering the scene (same CRS), shifted by 10 pixels: high severity in its top-left 20x20 block
    m = np.ones((100, 100), np.uint8)
    m[:20, :20] = 4
    m[50:, 50:] = 6
    write_geotiff(tmp_path / "mtbs_CONUS_2019.tif", m, from_origin(500000 - 300, 4000000 + 300, 30, 30), CRS_UTM)
    lab, st = sv.scene_labels(img, mask, {2019: tmp_path / "mtbs_CONUS_2019.tif"})
    assert lab.shape == (64, 64)
    # mosaic row 10..19 / col 10..19 = scene row 0..9 / col 0..9 -> high (3), except scene nodata corner -> 255
    assert lab[5, 5] == 3 and lab[0, 0] == 255
    assert lab[30, 30] == 0
    assert lab[45, 45] == 255  # non-processing area
    assert st["mtbs_year"] == 2019


def test_no_mtbs_burn_gives_all_ignored(tmp_path):
    root = build_fake(tmp_path / "data")
    img = sorted((root / "training").glob("*2019187*_merged.tif"))[0]
    mask = img.with_name(img.name.replace("_merged.tif", ".mask.tif"))
    write_geotiff(tmp_path / "m.tif", np.ones((100, 100), np.uint8), from_origin(499000, 4001000, 30, 30), CRS_UTM)
    lab, st = sv.scene_labels(img, mask, {2019: tmp_path / "m.tif"})
    assert (lab == 255).all() and st["mtbs_year"] is None
