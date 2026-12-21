"""Tests for the HLS v2.0 pre-fire / recovery planner (no network: the catalogue is faked)."""

from datetime import date

import numpy as np
import pytest

from utc.wildfire import hls_v2 as h


def _item(gid, cloud, tile):
    base = f"https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/HLSS30.020/{gid}/{gid}"
    return {"umm": {"GranuleUR": gid,
                    "AdditionalAttributes": [{"Name": "CLOUD_COVERAGE", "Values": [str(cloud)]},
                                             {"Name": "MGRS_TILE_ID", "Values": [tile]},
                                             {"Name": "SPATIAL_COVERAGE", "Values": ["100"]}],
                    "RelatedUrls": [{"URL": f"{base}.{b}.tif"} for b in ("B02", "B03", "B04", "B8A", "B11", "B12", "Fmask")]
                    + [{"URL": f"s3://bucket/{gid}.B02.tif"}]}}


class FakeSession:
    def __init__(self, items):
        self.items = items

    def get(self, url, params, timeout):
        class R:
            def __init__(s, items):
                s._items = items

            def raise_for_status(s):
                pass

            def json(s):
                return {"items": s._items}

        return R(self.items)


def test_anniversary_handles_leap_day():
    assert h.anniversary(date(2019, 7, 9), -1) == date(2018, 7, 9)
    assert h.anniversary(date(2020, 2, 29), 1) == date(2021, 2, 28)


def test_search_keeps_same_tile_and_parses_dates_and_urls():
    items = [_item("HLS.S30.T13TBF.2017165T175911.v2.0", 14, "13TBF"),
             _item("HLS.S30.T12TYL.2017165T175911.v2.0", 1, "12TYL")]  # neighbouring tile: dropped
    g = h.search(-107.8, 40.8, date(2017, 1, 1), date(2017, 12, 31), "T13TBF", session=FakeSession(items))
    assert len(g) == 1 and g[0]["date"] == "2017-06-14" and g[0]["cloud"] == 14.0
    assert set(h.S30_BANDS.values()) | {"Fmask"} <= set(g[0]["urls"])
    assert all(u.startswith("https://") for u in g[0]["urls"].values())


def test_pick_prefers_clearest_inside_window():
    gr = [{"id": "a", "date": "2017-06-01", "cloud": 20.0}, {"id": "b", "date": "2017-07-20", "cloud": 5.0},
          {"id": "c", "date": "2017-07-10", "cloud": 5.0}, {"id": "far", "date": "2017-12-01", "cloud": 0.0},
          {"id": "cloudy", "date": "2017-07-09", "cloud": 80.0}]
    assert h.pick(gr, date(2017, 7, 9))["id"] == "c"  # tie on cloud -> closest date
    assert h.pick(gr, date(2017, 3, 1)) is None


def test_plan_scene_uses_previous_year_for_prefire():
    items = [_item(f"HLS.S30.T13TBF.{y}190T175911.v2.0", 3, "13TBF") for y in (2017, 2018, 2019, 2020, 2021)]
    meta = {"scene": "s", "date": "2018-07-09", "lon": -107.8, "lat": 40.8, "tile": "T13TBF"}
    p = h.plan_scene(meta, FakeSession(items))
    assert p["pre"]["date"].startswith("2017") and p["rec_1y"]["date"].startswith("2019")
    assert p["rec_3y"]["date"].startswith("2021")
    assert h.availability([p, {"scene": "x", "pre": None, "rec_1y": p["rec_1y"]}])["pre"]["scenes_with_image"] == 1


def test_decode_fmask_bits():
    fm = np.array([0b0, 0b10, 0b100, 0b1000, 0b10000, 0b100000], np.uint8)
    L = h.decode_fmask(fm)
    assert L["clear"].tolist() == [True, False, False, False, False, True]  # water alone is still clear
    assert L["cloud"][1] and L["adjacent"][2] and L["shadow"][3] and L["snow"][4] and L["water"][5]


def test_collect_downloads_onto_scene_grid_from_local_files(tmp_path):
    """The download path end to end, with local GeoTIFFs standing in for NASA's cloud files."""
    import json

    import rasterio
    from rasterio.transform import from_origin

    from test_burnscar import CRS_UTM, build_fake
    from utc.io import write_geotiff

    root = build_fake(tmp_path / "data")
    img = sorted((root / "training").glob("*_merged.tif"))[0]
    scene = img.name.replace("_merged.tif", "")
    # "HLS tile": larger, same CRS, origin 10 px up/left of the scene; values = band index * 1000 (+ fill corner)
    src_dir = tmp_path / "nasa"
    src_dir.mkdir()
    tr = from_origin(500000 - 300, 4000000 + 300, 30, 30)
    urls = {}
    for k, band in enumerate(["B02", "B03", "B04", "B8A", "B11", "B12"]):
        a = np.full((100, 100), (k + 1) * 1000, np.int16)
        a[10:12, 10:12] = -9999
        write_geotiff(src_dir / f"{band}.tif", a, tr, CRS_UTM)
        urls[band] = str(src_dir / f"{band}.tif")
    fm = np.zeros((100, 100), np.uint8)
    fm[10:20, 10:20] = 0b1000  # shadow in the scene's top-left 10x10
    write_geotiff(src_dir / "Fmask.tif", fm, tr, CRS_UTM)
    urls["Fmask"] = str(src_dir / "Fmask.tif")
    out = tmp_path / "temporal"
    out.mkdir()
    plan = {"scene": scene, "post_date": "2019-07-06", "n_candidates": 1,
            "pre": {"id": "g", "date": "2018-07-06", "cloud": 1.0, "urls": urls}, "rec_1y": None}
    (out / "plans.jsonl").write_text(json.dumps(plan) + "\n")
    res = h.collect(root, out, scenes=[scene], token="not-needed-for-local-files", log=lambda *_: None)
    assert res["pre"]["scenes_with_image"] == 1
    with rasterio.open(out / scene / "pre.tif") as s:
        x = s.read()
        assert s.shape == (64, 64) and s.count == 6
    assert np.isnan(x[:, 0, 0]).all() and np.isnan(x[:, 1, 1]).all()  # fill -> NaN, aligned to scene (0,0)
    assert x[3, 5, 5] == pytest.approx(0.4)  # B8A 4000 * 1e-4
    with rasterio.open(out / scene / "pre_fmask.tif") as s:
        m = s.read(1)
    assert m[5, 5] == 0b1000 and m[20, 20] == 0
    assert not list((out / scene).glob("*.part.tif"))
    before = (out / scene / "pre.tif").stat().st_mtime_ns
    h.collect(root, out, scenes=[scene], token="x", log=lambda *_: None)  # re-run: nothing re-downloaded
    assert (out / scene / "pre.tif").stat().st_mtime_ns == before
