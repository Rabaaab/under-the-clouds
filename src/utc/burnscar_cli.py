"""Command line for the wildfire burn-scar model (NASA HLS Burn Scars).

    python scripts/burnscar.py download --root data/hls_burn_scars
    python scripts/burnscar.py train    --root data/hls_burn_scars --epochs 40 --out outputs/burnscar_unet.pt
    python scripts/burnscar.py evaluate --root data/hls_burn_scars --checkpoint outputs/burnscar_unet.pt \
        --out outputs/burnscar_eval.json --examples outputs/burnscar_examples.png
    python scripts/burnscar.py predict  --checkpoint outputs/burnscar_unet.pt --image scene.tif \
        --out burned.tif --geojson burned.geojson
    python scripts/burnscar.py export-web --root data/hls_burn_scars --checkpoint outputs/burnscar_unet.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import burnscar as bs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download and unpack the dataset (about 2.6 GB)")
    d.add_argument("--root", default="data/hls_burn_scars")

    s = sub.add_parser("splits", help="show how many scenes are in each split")
    s.add_argument("--root", default="data/hls_burn_scars")

    t = sub.add_parser("train", help="train the U-Net; best checkpoint by validation IoU")
    t.add_argument("--root", default="data/hls_burn_scars")
    t.add_argument("--out", default="outputs/burnscar_unet.pt")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--crop", type=int, default=256, help="random training crop size; 0 = whole 512 scene")
    t.add_argument("--device", default=None)
    t.add_argument("--encoder", default="resnet34")
    t.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights (works offline)")
    t.add_argument("--limit", type=int, default=None, help="only the first N scenes per split (quick test)")
    t.add_argument("--workers", type=int, default=2)

    e = sub.add_parser("evaluate", help="NBR baseline vs U-Net on the test scenes")
    e.add_argument("--root", default="data/hls_burn_scars")
    e.add_argument("--checkpoint", default=None)
    e.add_argument("--device", default="cpu")
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--out", default=None, help="JSON file for the results")
    e.add_argument("--examples", default=None, help="PNG figure of a few test scenes")

    pr = sub.add_parser("predict", help="burned-area map for any 6-band GeoTIFF in HLS band order")
    pr.add_argument("--checkpoint", required=True)
    pr.add_argument("--image", required=True)
    pr.add_argument("--out", required=True, help="output 0/1 GeoTIFF")
    pr.add_argument("--geojson", default=None, help="output burned polygons (EPSG:4326)")
    pr.add_argument("--cutoff", type=float, default=0.5)
    pr.add_argument("--device", default="cpu")

    w = sub.add_parser("export-web", help="write the wildfire layer of the web map (app/data/fire)")
    w.add_argument("--root", default="data/hls_burn_scars")
    w.add_argument("--checkpoint", required=True)
    w.add_argument("--eval", default="experiments/burnscar_run1/burnscar_eval.json", help="evaluation JSON for the summary")
    w.add_argument("--out", default="app/data/fire")
    w.add_argument("--n", type=int, default=8)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--test-checkpoint", action="store_true", help="mark as not the final model (the map shows a warning)")
    w.add_argument("--device", default="cpu")

    a = p.parse_args(argv)
    if a.cmd == "download":
        bs.download(a.root)
    elif a.cmd == "splits":
        sp = bs.make_splits(a.root)
        print(json.dumps({k: len(v) for k, v in sp.items()}, indent=2))
    elif a.cmd == "train":
        bs.train(
            a.root, a.out, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, crop=a.crop or None,
            device=a.device, encoder=a.encoder, pretrained=not a.no_pretrained, limit=a.limit, workers=a.workers,
        )
    elif a.cmd == "evaluate":
        res = bs.evaluate(a.root, a.checkpoint, a.device, a.limit)
        text = json.dumps(res, indent=2)
        print(text)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(text)
        if a.examples and a.checkpoint:
            print("figure:", bs.example_figure(a.root, a.checkpoint, a.examples, device=a.device))
    elif a.cmd == "export-web":
        bs.export_web(a.root, a.checkpoint, a.out, a.eval if Path(a.eval).exists() else None, a.n, a.seed,
                      final=not a.test_checkpoint, device=a.device)
    else:
        print(json.dumps(bs.predict_file(a.checkpoint, a.image, a.out, a.geojson, a.cutoff, a.device), indent=2))


if __name__ == "__main__":
    main()
