"""Web-map layers for wildfire V2: no network, no model."""
import json
import math

import numpy as np
from PIL import Image

from utc.wildfire import web_v2 as w


def test_s2_offset_by_processing_baseline():
    assert w.s2_offset("02.12") == 0.0  # 2017-2021 archive
    assert w.s2_offset("03.00") == 0.0
    assert w.s2_offset("04.00") == -1000.0  # from 25 Jan 2022
    assert w.s2_offset("05.10") == -1000.0
    assert w.s2_offset(None) == 0.0 and w.s2_offset("n/a") == 0.0


def test_confidence_band_uses_both_cutoffs():
    ent = np.array([0.0, 0.2, 0.5, 0.9, 1.0])
    band = w.confidence_band(ent, {"high_below_bits": 0.3, "medium_below_bits": 0.8})
    assert band.tolist() == [0, 0, 1, 2, 2]


def test_control_ring_is_outside_the_burn_and_valid():
    truth = np.zeros((80, 80), bool)
    truth[35:45, 35:45] = True
    valid = np.ones_like(truth)
    valid[:, :5] = False
    ring = w.control_ring(truth, valid, inner_px=3, outer_px=10)
    assert ring.any()
    assert not (ring & truth).any() and not (ring & ~valid).any()
    assert not ring[33, 40]  # within 3 px of the burn: excluded
    assert ring[30, 40]  # 5 px out: included
    assert not ring[20, 40]  # 15 px out: beyond the ring


def test_zone_means_ignores_cloud():
    x = np.zeros((6, 8, 8), np.float32)
    x[2], x[3], x[5] = 0.05, 0.40, 0.10  # red, NIR, SWIR2: healthy vegetation
    clear = np.ones((8, 8), bool)
    x[3, 0, 0] = 0.0  # one cloudy pixel with odd values
    clear[0, 0] = False
    zone = np.ones((8, 8), bool)
    m = w.zone_means(x, clear, zone)
    assert m["pixels"] == 63
    assert math.isclose(m["ndvi"], (0.40 - 0.05) / 0.45, rel_tol=1e-5)
    assert math.isclose(m["nbr"], (0.40 - 0.10) / 0.50, rel_tol=1e-5)
    assert w.zone_means(x, clear, np.zeros((8, 8), bool)) is None  # too few pixels to average


def test_class_png_colours_and_transparency(tmp_path):
    lab = np.array([[0, 1], [2, 3]], np.uint8)
    w.class_png(lab, w.SEV_RGBA, tmp_path / "sev.png")
    im = np.array(Image.open(tmp_path / "sev.png").convert("RGBA"))
    assert im[0, 0, 3] == 0  # unburned: transparent
    assert tuple(im[0, 1]) == w.SEV_RGBA[1]
    assert tuple(im[1, 1]) == w.SEV_RGBA[3]


def test_json_safe_removes_nan_for_the_browser():
    doc = {"a": float("nan"), "b": [1.0, float("inf"), {"c": 2}], "d": "x"}
    out = json.dumps(w.json_safe(doc), allow_nan=False)
    assert json.loads(out) == {"a": None, "b": [1.0, None, {"c": 2}], "d": "x"}
