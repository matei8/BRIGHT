"""Where does a model miss buildings: blurry edges or whole buildings?

    python scripts/analyze_misses.py --env cluster --runs unet_b_s42 b_aux_xbdfull_s42

Predicts one split (default: val, so that test is not used to choose improvements) with the
best checkpoint of each run and looks only at building vs background (damage level ignored).

Every missed building pixel goes to exactly one group:
  whole     its building is missed: less than 10% of the building's pixels were found
  edge      the building was found; the pixel is within EDGE pixels of the building's outline
  interior  the building was found; the pixel is further inside
False building pixels are split the same way: a separate false object (less than 10% of the
predicted object is real building), an edge pixel next to a real building, or other.

A "building" is a connected region of building pixels in the label, so buildings that touch
count as one. Writes results/<run>/misses_<split>.json and prints a summary.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # must precede `import torch` on Windows

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from architecture import build_model  # noqa: E402
from src.config import DataConfig, TrainConfig, load_config  # noqa: E402
from src.dataset import BrightDataset, build_loader  # noqa: E402
from src.engine import predict_tiled, use_channels_last  # noqa: E402
from src.utils import get_device, load_checkpoint  # noqa: E402

MISSED = 0.10                              # object coverage below this = not found at all
EDGES = (3, 5)                             # edge width in pixels (the first one is the main result)
SIZES = (0, 100, 400, 1600, 6400, np.inf)  # building area bins in pixels
CLASSES = {1: "intact", 2: "damaged", 3: "destroyed"}


def label_regions(mask):
    """4-connected components of a boolean (H, W) mask -> (int labels, 0 = background; count).
    Works on horizontal runs, numpy only (the cluster container has no scipy)."""
    H, W = mask.shape
    flat = np.zeros((H, W + 2), np.int8)
    flat[:, 1:-1] = mask
    d = np.diff(flat, axis=1)
    row, start = np.nonzero(d == 1)
    end = np.nonzero(d == -1)[1]  # exclusive
    n = len(row)
    if n == 0:
        return np.zeros((H, W), np.int32), 0
    # runs of row r+1 that overlap run i: start < end_i and end > start_i
    width = W + 1
    key_start, key_end = row * width + start, row * width + end
    lo = np.searchsorted(key_end, (row + 1) * width + start, side="right")
    hi = np.searchsorted(key_start, (row + 1) * width + end, side="left")
    count = np.maximum(hi - lo, 0)
    a = np.repeat(np.arange(n), count)
    b = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + np.repeat(lo, count)
    root = np.arange(n)
    while True:
        ra, rb = root[a], root[b]
        if np.array_equal(ra, rb):
            break
        low = np.minimum(ra, rb)
        np.minimum.at(root, ra, low)
        np.minimum.at(root, rb, low)
        while not np.array_equal(root, root[root]):
            root = root[root]
    ids = np.unique(root, return_inverse=True)[1] + 1
    out = np.zeros((H, W), np.int32)
    out[mask] = np.repeat(ids, end - start)
    return out, int(ids.max())


def near(mask, r):
    """Pixels at most r pixels (square neighbourhood) away from a True pixel."""
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    t = F.max_pool2d(t, (2 * r + 1, 1), stride=1, padding=(r, 0))  # rows, then columns: faster
    return F.max_pool2d(t, (1, 2 * r + 1), stride=1, padding=(0, r))[0, 0].numpy() > 0


def analyze_tile(clf, pred, total):
    """Add one tile to ``total``. clf: labels 0-3 / 255, pred: predicted classes 0-3."""
    valid = clf != 255
    gt, found = (clf > 0) & valid, (pred > 0) & valid
    background = (clf == 0)
    miss, false = gt & ~found, found & ~gt
    c = total["pixels"]
    c["tp"] += int((gt & found).sum())
    c["fn"] += int(miss.sum())
    c["fp"] += int(false.sum())

    regions, n = label_regions(gt)
    if n:
        area = np.bincount(regions.ravel(), minlength=n + 1)[1:]
        hit = np.bincount(regions[found].ravel(), minlength=n + 1)[1:]
        cover = hit / area
        whole = miss & np.concatenate([[False], cover < MISSED])[regions]
        c["miss_whole"] += int(whole.sum())
        for r in EDGES:
            edge = miss & ~whole & near(background, r)
            c[f"miss_edge{r}"] += int(edge.sum())
            c[f"miss_interior{r}"] += int((miss & ~whole & ~edge).sum())
            c[f"gt_edge{r}"] += int((gt & near(background, r)).sum())
        for k, name in CLASSES.items():
            total["class"][name] += np.array(
                [(clf == k).sum(), (miss & (clf == k)).sum(), (whole & (clf == k)).sum()], np.int64)
        size = np.digitize(area, SIZES[1:-1])
        for b in range(len(SIZES) - 1):
            s = size == b
            total["size"][b] += np.array([s.sum(), (cover[s] < MISSED).sum(), (cover[s] >= 0.5).sum(),
                                          area[s].sum(), (area[s] - hit[s]).sum()], np.int64)

    regions, n = label_regions(found)
    if n:
        area = np.bincount(regions.ravel(), minlength=n + 1)[1:]
        real = np.bincount(regions[gt].ravel(), minlength=n + 1)[1:]
        whole_false = false & np.concatenate([[False], real / area < MISSED])[regions]
        c["false_whole"] += int(whole_false.sum())
        for r in EDGES:
            edge = false & ~whole_false & near(gt, r)
            c[f"false_edge{r}"] += int(edge.sum())
            c[f"false_other{r}"] += int((false & ~whole_false & ~edge).sum())


def new_total():
    return {"pixels": defaultdict(int), "class": defaultdict(lambda: np.zeros(3, np.int64)),
            "size": defaultdict(lambda: np.zeros(5, np.int64))}


def add_up(parts):
    out = new_total()
    for t in parts:
        for group in out:
            for k, v in t[group].items():
                out[group][k] = out[group][k] + v
    return out


def f1(tp, fp, fn):
    return 100 * 2 * tp / max(2 * tp + fp + fn, 1)


def pct(a, b):
    return 100 * a / b if b else float("nan")


def report(run, split, total, events):
    c, r = total["pixels"], EDGES[0]
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    print(f"\n=== {run} | {split} | F1_loc {f1(tp, fp, fn):.2f}  "
          f"(missed {pct(fn, tp + fn):.1f}% of building pixels, {pct(fp, tp + fp):.1f}% of predicted are false)")
    print("missed building pixels             share   F1_loc if fixed")
    for name, key in (("whole building missed", "miss_whole"), (f"edge (<= {r} px) of a found building", f"miss_edge{r}"),
                      ("inside a found building", f"miss_interior{r}")):
        print(f"  {name:<36}{pct(c[key], fn):5.1f}%   {f1(tp + c[key], fp, fn - c[key]):.2f}")
    print(f"  (with a {EDGES[1]} px edge: edge {pct(c[f'miss_edge{EDGES[1]}'], fn):.1f}%, "
          f"inside {pct(c[f'miss_interior{EDGES[1]}'], fn):.1f}%; "
          f"{pct(c[f'gt_edge{r}'], tp + fn):.1f}% of ALL building pixels are within {r} px of an edge)")
    print("false building pixels")
    for name, key in (("separate false object", "false_whole"), (f"edge (<= {r} px) of a real building", f"false_edge{r}"),
                      ("other, next to a real building", f"false_other{r}")):
        print(f"  {name:<36}{pct(c[key], fp):5.1f}%   {f1(tp, fp - c[key], fn):.2f}")
    print("by building size (pixels)     buildings  not found  >=50% found  share of building px  share of missed px")
    for b in range(len(SIZES) - 1):
        n, lost, half, area, missed = total["size"][b]
        name = f"{SIZES[b]}-{SIZES[b + 1]}" if np.isfinite(SIZES[b + 1]) else f">= {SIZES[b]}"
        print(f"  {name:<26}{n:>9}  {pct(lost, n):8.1f}%  {pct(half, n):10.1f}%  {pct(area, tp + fn):19.1f}%  {pct(missed, fn):17.1f}%")
    print("by class        missed   of which whole buildings")
    for name, (n, missed, whole) in total["class"].items():
        print(f"  {name:<12}{pct(missed, n):6.1f}%   {pct(whole, missed):6.1f}%")
    print("by event                missed   of which whole buildings   share of all missed px")
    for e, t in sorted(events.items(), key=lambda kv: -kv[1]["pixels"]["fn"]):
        p = t["pixels"]
        print(f"  {e:<20}{pct(p['fn'], p['tp'] + p['fn']):7.1f}%   {pct(p['miss_whole'], p['fn']):18.1f}%   {pct(p['fn'], fn):18.1f}%")


def to_json(t):
    return {"pixels": dict(t["pixels"]), "class_total_missed_whole": {k: v.tolist() for k, v in t["class"].items()},
            "size_bins": [str(s) for s in SIZES],
            "size_count_notfound_half_area_missed": {str(k): v.tolist() for k, v in sorted(t["size"].items())}}


def main():
    p = argparse.ArgumentParser(description="Edges or whole buildings: what do the models miss?")
    p.add_argument("--config", default=str(ROOT / "config" / "baseline.toml"))
    p.add_argument("--runs", nargs="+", required=True, help="run names under checkpoints/")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--env")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()

    raw = load_config(args.config, args.env, args.overrides)
    base = TrainConfig.from_dict(raw)
    loader = build_loader(BrightDataset(DataConfig.from_dict(raw, args.split)), 1, shuffle=False,
                          num_workers=base.num_workers, pin_memory=base.pin_memory)
    device = get_device()
    for run in args.runs:
        path = ROOT / "checkpoints" / run / "best.pth"
        saved = torch.load(path, map_location="cpu", weights_only=False)
        trained = saved.get("extra", {}).get("train", {})
        epoch = saved.get("epoch")
        del saved
        cfg = replace(base, model=trained.get("model", base.model), building_head=trained.get("building_head", False),
                      distance=trained.get("distance", False),
                      distance_to_decoder=trained.get("distance_to_decoder", True))
        model, forward_fn = build_model(cfg)
        model = model.to(device)
        load_checkpoint(path, model, map_location=device)
        if cfg.channels_last and device.type == "cuda":
            use_channels_last(model)
        model.eval()

        events = defaultdict(new_total)
        for optical, sar, _loc, clf, names in loader:
            pred = predict_tiled(model, optical.to(device), sar.to(device), forward_fn, cfg.eval_tile_size).cpu().numpy()
            for y, q, name in zip(clf.numpy(), pred, names):
                analyze_tile(y, q, events[re.sub(r"_\d+$", "", name)])
        total = add_up(events.values())
        report(run, args.split, total, events)
        out = ROOT / "results" / run / f"misses_{args.split}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"run": run, "epoch": epoch, "split": args.split, "edge_px": EDGES,
                                   "total": to_json(total), "per_event": {k: to_json(v) for k, v in events.items()}}, indent=2))
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
