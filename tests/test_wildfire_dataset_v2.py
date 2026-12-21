"""Tests for the leak-free location-group splits (synthetic footprints, no downloads)."""

import random

from utc.wildfire import dataset_v2 as d


def _rows(n=120, seed=1):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        # clusters of overlapping footprints along a line, some isolated
        c = i // 3 if i % 5 else 1000 + i
        x0 = c * 2.0 + rng.random() * 0.3
        y0 = 30 + (c % 7)
        rows.append({"bounds": [x0, y0, x0 + 0.5, y0 + 0.5], "burned_km2": rng.choice([2.0, 8.0, 40.0]),
                     "lon": -120 + (c % 40), "lat": y0, "sensor": "S30", "year": 2019, "source_folder": "training"})
    return rows


def test_groups_never_cross_splits_and_no_overlap():
    rows = _rows()
    splits = d.assign_splits(rows, seed=0)
    leak = d.check_no_leak(splits)
    assert leak["groups_in_more_than_one_split"] == 0
    assert all(v == 0.0 for k, v in leak.items() if k.endswith("max_overlap"))
    assert sum(len(v) for v in splits.values()) == len(rows)


def test_split_shares_roughly_respected():
    rows = _rows(300)
    splits = d.assign_splits(rows, seed=0)
    n = len(rows)
    for s, share in d.SPLIT_SHARES.items():
        assert abs(len(splits[s]) / n - share) < 0.08


def test_same_seed_same_assignment():
    a = _rows(200)
    b = _rows(200)
    d.assign_splits(a, seed=3)
    d.assign_splits(b, seed=3)
    assert [r["split"] for r in a] == [r["split"] for r in b]
    c = _rows(200)
    d.assign_splits(c, seed=4)
    assert [r["split"] for r in a] != [r["split"] for r in c]


def test_split_stats_counts():
    rows = _rows(60)
    splits = d.assign_splits(rows, seed=0)
    st = d.split_stats(splits)
    assert sum(v["scenes"] for v in st.values()) == 60
