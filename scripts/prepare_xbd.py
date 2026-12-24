"""Index the extracted xBD archives for the building head (run once per machine).

    python scripts/prepare_xbd.py --root /path/to/xBD                    # every set found
    python scripts/prepare_xbd.py --root /path/to/xBD --sets train
    python scripts/prepare_xbd.py --root /path/to/xBD --check-polygons   # test the rasterizer

Reads only the *_pre_disaster files. If a set has no ready-made masks, they are drawn from the
building polygons in labels/ into targets/ (existing masks are never overwritten).
Writes <root>/<set>/index.csv.
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def draw_mask(label_json, size):
    """Rasterize the building polygons (pixel coordinates, 'xy') -> uint8 mask {0, 1}."""
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for feat in json.loads(Path(label_json).read_text())["features"]["xy"]:
        rings = re.findall(r"\(([^()]+)\)", feat["wkt"])
        for i, ring in enumerate(rings):  # first ring = outline, others = holes
            pts = [tuple(map(float, p.split()[:2])) for p in ring.split(",")]
            if len(pts) >= 3:
                draw.polygon(pts, fill=1 if i == 0 or feat["wkt"].startswith("MULTI") else 0)
    return np.array(mask)


def process(folder, check, image_path):
    name = image_path.stem  # <event>_<id>_pre_disaster
    target = folder / "targets" / f"{name}_target.png"
    label = folder / "labels" / f"{name}.json"
    drawn, iou = 0, None
    if target.exists():
        mask = np.array(Image.open(target)) > 0
        if check:
            d = draw_mask(label, mask.shape[::-1]) > 0
            union = (mask | d).sum()
            iou = 1.0 if union == 0 else float((mask & d).sum() / union)
    else:
        with Image.open(image_path) as im:
            mask = draw_mask(label, im.size)
        tmp = target.with_suffix(f".tmp{os.getpid()}")
        Image.fromarray(mask).save(tmp, format="PNG")
        os.replace(tmp, target)
        drawn = 1
    return name, re.sub(r"_\d+_pre_disaster$", "", name), float((mask > 0).mean()), drawn, iou


def main():
    p = argparse.ArgumentParser(description="Index xBD for the building head")
    p.add_argument("--root", required=True, help="folder holding train/ (and tier3/)")
    p.add_argument("--sets", nargs="+", help="default: every sub-folder that has images/")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--check-polygons", action="store_true",
                   help="compare masks drawn from polygons with the existing ones (IoU)")
    args = p.parse_args()
    root = Path(args.root).expanduser()
    sets = args.sets or sorted(d.parent.name for d in root.glob("*/images") if d.is_dir())
    if not sets:
        sys.exit(f"no <set>/images folder under {root}")

    for s in sets:
        folder = root / s
        images = sorted((folder / "images").glob("*_pre_disaster.png"))
        if not images:
            sys.exit(f"no *_pre_disaster.png in {folder / 'images'}")
        (folder / "targets").mkdir(exist_ok=True)
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(partial(process, folder, args.check_polygons), images, chunksize=16))
        with open(folder / "index.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "event", "building_frac"])
            w.writerows((n, e, f"{frac:.6f}") for n, e, frac, _, _ in rows)

        print(f"{s}: {len(rows)} tiles, {sum(r[3] for r in rows)} masks drawn from polygons -> {folder / 'index.csv'}")
        by_event = defaultdict(list)
        for _, e, frac, _, _ in rows:
            by_event[e].append(frac)
        for e, v in sorted(by_event.items()):
            print(f"  {e:22s} {len(v):5d} tiles  building {100 * np.mean(v):5.1f}%  without buildings {100 * np.mean(np.array(v) == 0):5.1f}%")
        ious = [r[4] for r in rows if r[4] is not None]
        if ious:
            print(f"  polygons vs existing masks: mean IoU {np.mean(ious):.4f}, 5th percentile {np.percentile(ious, 5):.4f}")


if __name__ == "__main__":
    main()
