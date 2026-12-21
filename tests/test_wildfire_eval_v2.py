"""Tests for the wildfire V2 evaluation (no downloads, no model training)."""

import math

import numpy as np
import pytest

from utc.wildfire import evaluate_v2 as ev


def _row(tp, fp, fn, tn, group=0, ref=None, **kw):
    r = {"unet": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}, "nbr": {"tp": tp // 2, "fp": fp * 2, "fn": fn + tp - tp // 2,
                                                                   "tn": tn}, "group": group}
    r["ref_km2"] = (tp + fn) * ev.PIXEL_KM2 if ref is None else ref
    r["unet_km2"] = (tp + fp) * ev.PIXEL_KM2
    r["nbr_km2"] = (r["nbr"]["tp"] + r["nbr"]["fp"]) * ev.PIXEL_KM2
    r.update(kw)
    return r


def test_dihedral_round_trip():
    a = np.arange(2 * 4 * 5, dtype=float).reshape(2, 4, 5)
    for k in range(8):
        assert np.array_equal(ev._undihedral(ev._dihedral(a, k), k), a)


def test_location_groups_follow_chains_and_split_apart():
    # 0 overlaps 1, 1 overlaps 2 (so 0-1-2 is one group); 3 is far away; touching edges only is no overlap
    b = [[0, 0, 2, 2], [1, 1, 3, 3], [2.5, 2.5, 4, 4], [10, 10, 11, 11], [11, 10, 12, 11]]
    g = ev.location_groups(b)
    assert g[0] == g[1] == g[2]
    assert len({g[0], g[3], g[4]}) == 3


def test_overlaps_any_fraction():
    assert ev.overlaps_any([[0, 0, 2, 2]], [[1, 0, 3, 2]]) == [pytest.approx(0.5)]
    assert ev.overlaps_any([[0, 0, 1, 1]], [[5, 5, 6, 6]]) == [0.0]


def test_entropy_bits_range():
    assert ev.entropy_bits(np.array([0.5]))[0] == pytest.approx(1.0)
    assert ev.entropy_bits(np.array([0.0, 1.0])).max() < 1e-3


def test_pooled_scores_and_rates():
    s = ev.pooled([_row(8, 2, 2, 88)])
    assert s["iou"] == pytest.approx(8 / 12)
    assert s["dice"] == pytest.approx(16 / 20)
    assert s["fpr"] == pytest.approx(2 / 90)
    assert s["fnr"] == pytest.approx(2 / 10)
    assert s["area_error_pct"] == pytest.approx(0.0)


def test_scene_iou_undefined_without_burn():
    assert math.isnan(ev.scene_iou(_row(0, 5, 0, 95)))
    assert ev.scene_iou(_row(5, 0, 5, 90)) == pytest.approx(0.5)


def test_bootstrap_resamples_groups_and_brackets_value():
    rows = [_row(8, 2, 2, 88, group=i % 5) for i in range(10)]
    lo, hi = ev.bootstrap(rows, lambda s: ev.pooled(s)["iou"], n=200)
    assert lo == pytest.approx(8 / 12) and hi == pytest.approx(8 / 12)  # identical rows: no spread
    rows += [_row(1, 9, 9, 81, group=7)]
    lo, hi = ev.bootstrap(rows, lambda s: ev.pooled(s)["iou"], n=300)
    assert lo < ev.pooled(rows)["iou"] < hi


def test_calibration_perfect_is_zero_ece():
    p = np.repeat(np.linspace(0.025, 0.975, 20), 1000)
    rng = np.random.default_rng(0)
    t = rng.random(p.size) < p
    rows = [{"cal": ev._cal_hist(p, t)}]
    assert ev.calibration(rows, "cal")["ece"] < 0.02
    rows = [{"cal": ev._cal_hist(np.full(1000, 0.9), np.zeros(1000, bool))}]
    assert ev.calibration(rows, "cal")["ece"] == pytest.approx(0.9, abs=0.03)


def test_confidence_bands_and_auroc():
    cnt = np.full(ev.N_UNC_BINS, 10000)
    err = (np.linspace(0, 0.5, ev.N_UNC_BINS) * cnt).astype(int)  # error grows with entropy
    rows = [{"unc_count": cnt.tolist(), "unc_error": err.tolist()}]
    b = ev.confidence_bands(rows)
    assert 0 < b["high_below_bits"] < b["medium_below_bits"] < 1
    rep = ev.band_report(rows, b)
    assert rep["high"]["error_rate"] <= 0.05 < rep["medium"]["error_rate"] <= 0.30 < rep["low"]["error_rate"]
    assert sum(v["pixel_share"] for v in rep.values()) == pytest.approx(1.0)
    assert ev.uncertainty_auroc(rows) > 0.7
    flat = [{"unc_count": cnt.tolist(), "unc_error": (cnt // 10).tolist()}]
    assert ev.uncertainty_auroc(flat) == pytest.approx(0.5, abs=0.01)


def test_size_bins_and_season():
    assert ev.size_bin(0) == "no burn"
    assert ev.size_bin(0.5) == "< 1 km²"
    assert ev.size_bin(5.0) == "1-5 km²"
    assert ev.size_bin(300) == "> 20 km²"
    assert ev.season(7) == "summer" and ev.season(12) == "winter"


def test_summarise_subsets_and_failures():
    rows = []
    for i in range(12):
        good = i % 4 != 0
        r = _row(80 if good else 2, 10, 10 if good else 60, 900, group=i, sensor="S30" if i % 2 else "L30",
                 month=7, year=2019, lon=-110 + i, lat=40.0, scene=f"s{i}", split="test", date="2019-07-01",
                 new_tile=i < 6, leak_free=i % 3 != 0)
        rows.append(r)
    s = ev.summarise(rows, [], n_boot=50)
    assert s["test_all"]["unet"]["n_scenes"] == 12
    assert s["test_leak_free"]["unet"]["n_scenes"] == 8
    assert s["test_new_tiles"]["unet"]["n_scenes"] == 6
    assert len(s["failures"]) == 3 and all(f["unet_iou"] < 0.3 for f in s["failures"])
    assert set(s["by_sensor"]) == {"L30", "S30"}
