"""Wildfire V2 command line.

    python scripts/wildfire.py evaluate-v2 --root <hls_burn_scars data> --checkpoint outputs/burnscar_unet.pt
    python scripts/wildfire.py figures-v2
    python scripts/wildfire.py web-v2 --root <hls_burn_scars data>
"""

from __future__ import annotations

import argparse


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="wildfire")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("evaluate-v2", help="per-scene, leak-free evaluation with intervals and uncertainty")
    e.add_argument("--root", required=True, help="folder holding training/ and validation/ of HLS Burn Scars")
    e.add_argument("--checkpoint", default="outputs/burnscar_unet.pt")
    e.add_argument("--out", default="experiments/burnscar_eval_v2")
    e.add_argument("--no-tta", action="store_true", help="skip test-time augmentation (4x faster, no uncertainty)")
    e.add_argument("--limit", type=int, default=None, help="only the first N scenes per split (quick check)")
    e.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    e.add_argument("--device", default="cpu")

    f = sub.add_parser("figures-v2", help="charts and failure gallery from an evaluate-v2 folder")
    f.add_argument("--eval-dir", default="experiments/burnscar_eval_v2")
    f.add_argument("--root", default=None, help="HLS Burn Scars data, needed for the failure gallery images")
    f.add_argument("--checkpoint", default="outputs/burnscar_unet.pt")

    s = sub.add_parser("splits-v2", help="leak-free location-group splits -> datasets/wildfire_v2/splits_v2.json")
    s.add_argument("--root", required=True)
    s.add_argument("--out", default="datasets/wildfire_v2")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--no-hash", action="store_true", help="skip SHA-256 checksums of every file")

    h = sub.add_parser("hls-collect", help="plan (no login) and, with EARTHDATA_TOKEN set, download pre-fire and "
                                           "recovery HLS v2.0 windows for every scene")
    h.add_argument("--root", required=True)
    h.add_argument("--out", default="datasets/wildfire_v2/temporal")
    h.add_argument("--scenes", nargs="*", default=None, help="only these scene names")
    h.add_argument("--keys", nargs="*", default=None, help="only these dates, e.g. pre (default: pre and recovery)")

    v = sub.add_parser("severity-labels", help="MTBS severity labels on every scene grid")
    v.add_argument("--root", required=True)
    v.add_argument("--mosaics", required=True, help="folder with mtbs_CONUS_<year>.tif (ScienceBase, ver. 9.0)")
    v.add_argument("--out", default="datasets/wildfire_v2/severity")

    m = sub.add_parser("web-v2", help="add confidence, severity, NDVI and Sentinel-2 recovery layers to the web map")
    m.add_argument("--root", required=True)
    m.add_argument("--checkpoint", default="outputs/burnscar_unet.pt")
    m.add_argument("--fire-dir", default="app/data/fire")
    m.add_argument("--eval-dir", default="experiments/burnscar_eval_v2")
    m.add_argument("--severity-dir", default="datasets/wildfire_v2/severity")
    m.add_argument("--no-timeline", action="store_true", help="skip the Sentinel-2 images (no network)")

    a = p.parse_args(argv)
    if a.cmd == "evaluate-v2":
        from .evaluate_v2 import run

        run(a.root, a.checkpoint, a.out, a.device, tta=not a.no_tta, limit=a.limit, n_boot=a.boot)
    elif a.cmd == "figures-v2":
        from .figures_v2 import make_all

        make_all(a.eval_dir, a.root, a.checkpoint)
    elif a.cmd == "splits-v2":
        from .dataset_v2 import build

        build(a.root, a.out, a.seed, hash_files=not a.no_hash)
    elif a.cmd == "hls-collect":
        import json

        from .hls_v2 import collect

        print(json.dumps(collect(a.root, a.out, a.scenes, keys=a.keys), indent=1))
    elif a.cmd == "severity-labels":
        from .severity import build as build_sev

        build_sev(a.root, a.mosaics, a.out)
    elif a.cmd == "web-v2":
        from .web_v2 import augment_fire

        augment_fire(a.root, a.checkpoint, a.fire_dir, a.eval_dir, a.severity_dir, with_timeline=not a.no_timeline)


if __name__ == "__main__":
    main()
