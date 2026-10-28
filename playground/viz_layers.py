"""Draw annotation layers over the prepared 1152×768 X-rays, for inspection and paper figures (spec §9).

Layers, in the annotator's style (``annotator/web/js/saved-layer.js``: a tint at 45% over the X-ray, which
stays visible underneath), drawn in this order:

* ``fill`` — the filled ground-truth boxes, i.e. exactly the training target, in amber ``#F5A623``;
* ``pred`` — a run's thresholded prediction (``pred_u8 >= ceil(threshold·255)``) in teal ``#2EC4B6``;
* ``outline`` — ground-truth box edges, opaque amber;
* ``labels`` — box ids (``b00``, ``b01``, …) above each box.

Nothing is modified: images and predictions are only read, PNGs are written to ``--out``.

Usage, from playground/:
    python viz_layers.py --split val --sample 20 --seed 0 [--layers fill,outline,labels]
    python viz_layers.py --split test --ids 000415 013400 --layers fill,pred --run runs/celo2/lr0.0001_seed0
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data import load_split

GT_RGB = (0xF5, 0xA6, 0x23)
PRED_RGB = (0x2E, 0xC4, 0xB6)
ALPHA = round(0.45 * 255)
LAYERS = ("fill", "pred", "outline", "labels")


def render(gray: np.ndarray, boxes: list[dict], layers: set[str], pred_u8: np.ndarray | None = None,
           threshold: float = 0.5) -> Image.Image:
    """RGB image of ``gray`` with the requested layers; boxes use exclusive max coordinates."""
    unknown = set(layers) - set(LAYERS)
    if unknown:
        raise ValueError(f"unknown layers {sorted(unknown)} (known: {', '.join(LAYERS)})")
    if "pred" in layers and pred_u8 is None:
        raise ValueError("the pred layer needs a prediction: pass --run RUN_DIR")
    img = Image.fromarray(np.asarray(gray, np.uint8)).convert("RGBA")
    if "fill" in layers:
        fill = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(fill)
        for b in boxes:
            draw.rectangle([b["xmin"], b["ymin"], b["xmax"] - 1, b["ymax"] - 1], fill=(*GT_RGB, ALPHA))
        img = Image.alpha_composite(img, fill)
    if "pred" in layers:
        rgba = np.zeros((*pred_u8.shape, 4), np.uint8)
        rgba[pred_u8 >= math.ceil(threshold * 255)] = (*PRED_RGB, ALPHA)
        img = Image.alpha_composite(img, Image.fromarray(rgba))
    draw = ImageDraw.Draw(img)
    if "outline" in layers:
        for b in boxes:
            draw.rectangle([b["xmin"], b["ymin"], b["xmax"] - 1, b["ymax"] - 1], outline=(*GT_RGB, 255), width=1)
    if "labels" in layers:
        font = ImageFont.load_default()
        for b in boxes:
            draw.text((b["xmin"], max(b["ymin"] - 12, 0)), b["box_id"].split("_", 1)[-1], fill=(*GT_RGB, 255), font=font)
    return img.convert("RGB")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--ids", nargs="+")
    which.add_argument("--sample", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", default="fill,outline,labels")
    parser.add_argument("--run", type=Path, help="run folder whose predictions_<split>/ feed the pred layer")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--data-dir", type=Path, default=Path("../data/cariesxrays_jax"))
    parser.add_argument("--out", type=Path, default=Path("outputs/layers"))
    args = parser.parse_args(argv)
    layers = {s.strip() for s in args.layers.split(",") if s.strip()}
    images, ids, boxes = load_split(args.data_dir, args.split)
    row = {image_id: i for i, image_id in enumerate(ids)}
    if args.ids:
        missing = [i for i in args.ids if i not in row]
        if missing:
            raise SystemExit(f"not in the {args.split} split: {', '.join(missing)}")
        chosen = args.ids
    else:
        chosen = sorted(np.random.default_rng(args.seed).choice(ids, size=min(args.sample, len(ids)), replace=False))
    args.out.mkdir(parents=True, exist_ok=True)
    for image_id in chosen:
        pred = None
        if "pred" in layers:
            if args.run is None:
                raise SystemExit("the pred layer needs --run RUN_DIR")
            with Image.open(args.run / f"predictions_{args.split}" / f"{image_id}.png") as im:
                pred = np.array(im)
        out = args.out / f"{args.split}_{image_id}.png"
        render(np.asarray(images[row[image_id]]), boxes[image_id], layers, pred, args.threshold).save(out)
        print(out)


if __name__ == "__main__":
    main()
