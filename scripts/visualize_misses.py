"""Figures for the building error analysis (companion of analyze_misses.py, same definitions).

    python scripts/visualize_misses.py --env cluster --runs unet_b_s42 b_aux_xbdfull_s42

Writes to results/miss_figures/:
  fig_error_examples.pdf/png   4 events with the most missed pixels, one typical crop each
  error_examples_all.png       the same for every event
  fig_error_distance.pdf/png   share of wrong pixels at each distance from a building outline
  shift_<split>.json           does moving the predictions by a few pixels raise F1_loc?

The crops are not hand-picked: per event, among crops with >= 10% building pixels, we take the
one with the median error rate of the FIRST run.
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
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from analyze_misses import EDGES, MISSED, f1, label_regions, near  # noqa: E402
from architecture import build_model  # noqa: E402
from src.config import DataConfig, TrainConfig, load_config  # noqa: E402
from src.dataset import BrightDataset, build_loader  # noqa: E402
from src.engine import predict_tiled, use_channels_last  # noqa: E402
from src.utils import get_device, load_checkpoint  # noqa: E402

CROP, SHIFT, FAR = 256, 6, 15
NAMES = {"unet_a": "A: U-Net", "unet_b": "B: two-stream", "b_aux_xbdfull": "B + building head"}
# code in the error map -> legend text, colour
KINDS = {1: ("missed edge", "#d7191c"), 2: ("other missed building", "#fdae61"),
         3: ("false edge", "#2c4fd8"), 4: ("other false building", "#56c5e8")}


def error_map(clf, found):
    """0 = correct, 1-4 = KINDS. Same rules as analyze_misses.analyze_tile."""
    valid = clf != 255
    gt, found, r = (clf > 0) & valid, found & valid, EDGES[0]
    miss, false = gt & ~found, found & ~gt
    out = np.zeros(clf.shape, np.uint8)
    out[miss], out[false] = 2, 4
    regions, n = label_regions(gt)
    cover = np.bincount(regions[found].ravel(), minlength=n + 1) / np.maximum(np.bincount(regions.ravel(), minlength=n + 1), 1)
    out[miss & (cover >= MISSED)[regions] & near(clf == 0, r)] = 1
    regions, n = label_regions(found)
    real = np.bincount(regions[gt].ravel(), minlength=n + 1) / np.maximum(np.bincount(regions.ravel(), minlength=n + 1), 1)
    out[false & (real >= MISSED)[regions] & near(gt, r)] = 3
    return out


def distance_counts(clf, founds):
    """[wrong, all] pixels per signed distance to the outline (-FAR..-1 inside, 1..FAR outside), for
    each prediction in ``founds``. Tensors on one device; grows the regions by 1 px at a time."""
    def grow(mask):
        return F.max_pool2d(mask[None, None].float(), 3, stride=1, padding=1)[0, 0] > 0

    gt, background = (clf > 0) & (clf != 255), clf == 0
    out = torch.zeros(len(founds), 2 * FAR + 1, 2, dtype=torch.long, device=clf.device)
    outside, inside = background, gt  # grown versions of background and gt
    for d in range(1, FAR + 1):
        next_outside, next_inside = grow(outside), grow(inside)
        ring_i, ring_o = gt & next_outside & ~outside, background & next_inside & ~inside
        for k, found in enumerate(founds):
            out[k, FAR - d, 0], out[k, FAR - d, 1] = (ring_i & ~found).sum(), ring_i.sum()
            out[k, FAR + d, 0], out[k, FAR + d, 1] = (ring_o & found).sum(), ring_o.sum()
        outside, inside = next_outside, next_inside
    return out.cpu().numpy()


def shift_counts(clf, found):
    """(2S+1, 2S+1, 3) = TP, predicted, labelled building pixels with the prediction moved by
    (dy, dx); always scored on the same central pixels, so the numbers are comparable."""
    s = SHIFT
    H, W = clf.shape
    y = clf[s:H - s, s:W - s]
    gt, valid = (y > 0) & (y != 255), y != 255
    out = torch.zeros(2 * s + 1, 2 * s + 1, 3, dtype=torch.long, device=clf.device)
    for i, dy in enumerate(range(-s, s + 1)):
        for j, dx in enumerate(range(-s, s + 1)):
            p = found[s - dy:H - s - dy, s - dx:W - s - dx] & valid
            out[i, j, 0], out[i, j, 1] = (p & gt).sum(), p.sum()
    out[..., 2] = gt.sum()
    return out.cpu().numpy()


def shift_report(per_event, run):
    def scores(c):
        return 200 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)

    def best(c):
        f = scores(c)
        i, j = np.unravel_index(f.argmax(), f.shape)
        return f[SHIFT, SHIFT], f[i, j], (int(j) - SHIFT, int(i) - SHIFT), (i, j)

    print(f"\n=== shift check | {run} | prediction moved by up to {SHIFT} px, one shift per event")
    print("event                 F1_loc   best    gain   shift (right, down)")
    total, moved, result = 0, 0, {}
    for e, c in sorted(per_event.items()):
        now, top, shift, ij = best(c)
        total, moved = total + c[SHIFT, SHIFT], moved + c[ij]
        result[e] = {"f1": now, "best_f1": top, "shift_right_down": shift}
        print(f"{e:<20}{now:7.2f} {top:7.2f}  {top - now:+6.2f}   {shift}")
    a, b = float(scores(total)), float(scores(moved))
    print(f"{'ALL TILES':<20}{a:7.2f} {b:7.2f}  {b - a:+6.2f}   (each event with its own best shift)")
    result["all"] = {"f1": a, "best_f1": b}
    return result


def title(run):
    return next((v for k, v in NAMES.items() if re.fullmatch(re.escape(k) + r"_s\d+", run)), run)


def stretch(img):
    lo, hi = np.percentile(img, (2, 98))
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def examples_figure(rows, runs, path, exts):
    n, m = len(rows), 1 + len(runs)
    fig, axes = plt.subplots(n, m, figsize=(5.5, 5.5 * n / m + 0.45), squeeze=False)
    for ax_row, (event, optical, clf, maps) in zip(axes, rows):
        rgb = stretch(optical)
        gray = np.repeat(rgb.mean(axis=2, keepdims=True), 3, axis=2) * 0.55 + 0.35
        ax_row[0].imshow(rgb, interpolation="nearest")
        ax_row[0].contour((clf > 0) & (clf != 255), [0.5], colors="yellow", linewidths=0.5)
        ax_row[0].set_ylabel(event.replace("-", " ").replace("_", " "), fontsize=7)
        for ax, k in zip(ax_row[1:], maps):
            view = gray.copy()
            for code, (_, color) in KINDS.items():
                view[k == code] = matplotlib.colors.to_rgb(color)
            ax.imshow(view, interpolation="nearest")
        for ax in ax_row:
            ax.set_xticks([]), ax.set_yticks([])
    for ax, t in zip(axes[0], ["optical + label outline"] + [title(r) for r in runs]):
        ax.set_title(t, fontsize=8)
    h = fig.get_figheight()
    fig.legend(handles=[Patch(color=c, label=t) for t, c in KINDS.values()], loc="lower center", ncol=4,
               fontsize=7, frameon=False)
    fig.subplots_adjust(left=0.04, right=0.995, top=1 - 0.2 / h, bottom=0.25 / h, wspace=0.03, hspace=0.03)
    for ext in exts:
        fig.savefig(f"{path}.{ext}", dpi=250)
    plt.close(fig)


def distance_figure(counts, runs, path):
    fig, ax = plt.subplots(figsize=(5.5, 2.5))
    x = np.arange(-FAR, FAR + 1)
    ax.axvspan(-EDGES[0] - 0.5, EDGES[0] + 0.5, color="#eeeeee", zorder=0)
    for run, color, marker in zip(runs, ("#4c72b0", "#dd8452", "#55a868"), "osD"):
        rate = 100 * counts[run][:, 0] / np.maximum(counts[run][:, 1], 1)
        for side in (x < 0, x > 0):
            ax.plot(x[side], rate[side], marker + "-", ms=3, lw=1.2, c=color, label=title(run) if side[0] else None)
    ax.axvline(0, c="black", lw=0.8, ls="--")
    ax.set(ylim=(0, None), xlabel=f"distance from the building outline (pixels; grey: the {EDGES[0]} px edge zone)",
           ylabel="wrong pixels (%)")
    ax.set_title("inside buildings: missed", loc="left", fontsize=8)
    ax.set_title("outside buildings: false", loc="right", fontsize=8)
    ax.xaxis.label.set_size(8), ax.yaxis.label.set_size(8)
    ax.tick_params(labelsize=7), ax.grid(alpha=0.3), ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Figures: where are the building errors?")
    p.add_argument("--config", default=str(ROOT / "config" / "baseline.toml"))
    p.add_argument("--runs", nargs="+", required=True, help="1-3 run names; the first one selects the crops")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--env")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()

    raw = load_config(args.config, args.env, args.overrides)
    base = TrainConfig.from_dict(raw)
    dataset = BrightDataset(DataConfig.from_dict(raw, args.split))
    loader = build_loader(dataset, 1, shuffle=False, num_workers=min(base.num_workers, 8), pin_memory=base.pin_memory)
    device = get_device()
    out = ROOT / "results" / "miss_figures"
    out.mkdir(parents=True, exist_ok=True)

    models = {}
    for run in args.runs:
        path = ROOT / "checkpoints" / run / "best.pth"
        trained = torch.load(path, map_location="cpu", weights_only=False).get("extra", {}).get("train", {})
        cfg = replace(base, model=trained.get("model", base.model), building_head=trained.get("building_head", False),
                      distance=trained.get("distance", False),
                      distance_to_decoder=trained.get("distance_to_decoder", True))
        model, forward_fn = build_model(cfg)
        model = model.to(device)
        load_checkpoint(path, model, map_location=device)
        if cfg.channels_last and device.type == "cuda":
            use_channels_last(model)
        models[run] = (model.eval(), forward_fn)

    distance = {r: np.zeros((2 * FAR + 1, 2), np.int64) for r in args.runs}
    shifts = {r: defaultdict(int) for r in args.runs}
    crops, missed = defaultdict(list), defaultdict(int)  # event -> [(error rate, name, y, x)], missed px
    saved = {}  # name -> bit-packed predictions of every run
    for optical, sar, _loc, clf, (name,) in loader:
        event = re.sub(r"_\d+$", "", name)
        y = clf[0].numpy()
        gt = (y > 0) & (y != 255)
        y_dev, found, preds = clf[0].to(device), {}, []
        for run, (model, forward_fn) in models.items():
            pred = predict_tiled(model, optical.to(device), sar.to(device), forward_fn, base.eval_tile_size)[0] > 0
            found[run] = pred.cpu().numpy()
            preds.append(pred)
            shifts[run][event] = shifts[run][event] + shift_counts(y_dev, pred)
        for run, counts in zip(args.runs, distance_counts(y_dev, preds)):
            distance[run] += counts
        saved[name] = {r: np.packbits(f) for r, f in found.items()}
        wrong = (found[args.runs[0]] != gt) & (y != 255)
        missed[event] += int((gt & ~found[args.runs[0]]).sum())
        for a in range(0, y.shape[0] - CROP + 1, CROP):
            for b in range(0, y.shape[1] - CROP + 1, CROP):
                w = (slice(a, a + CROP), slice(b, b + CROP))
                if gt[w].mean() >= 0.10 and (y[w] != 255).all():
                    crops[event].append((wrong[w].sum() / gt[w].sum(), name, a, b))

    rows = {}
    for event, c in crops.items():
        _, name, a, b = sorted(c)[len(c) // 2]
        w = (slice(a, a + CROP), slice(b, b + CROP))
        optical, _, clf = dataset._load(name)
        maps = [error_map(clf, np.unpackbits(saved[name][r]).reshape(clf.shape).astype(bool))[w] for r in args.runs]
        rows[event] = (event, optical[w], clf[w], maps)
        print(f"crop {event:<20} {name} row {a} col {b}  (median of {len(c)})")
    order = sorted(rows, key=lambda e: -missed[e])
    examples_figure([rows[e] for e in order[:4]], args.runs, out / "fig_error_examples", ("pdf", "png"))
    examples_figure([rows[e] for e in order], args.runs, out / "error_examples_all", ("png",))
    distance_figure(distance, args.runs, out / "fig_error_distance")

    print("\n% wrong by distance from the outline (negative = inside, missed; positive = outside, false)")
    print("px    " + "  ".join(f"{r:>20}" for r in args.runs))
    for i, d in enumerate(range(-FAR, FAR + 1)):
        if d and (abs(d) <= 6 or abs(d) % 5 == 0):
            print(f"{d:>4}  " + "  ".join(f"{100 * distance[r][i, 0] / max(distance[r][i, 1], 1):>20.1f}" for r in args.runs))
    result = {r: shift_report(shifts[r], r) for r in args.runs}
    (out / f"shift_{args.split}.json").write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
