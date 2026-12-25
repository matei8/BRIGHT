"""Evaluate a trained checkpoint on val or test with the full metric suite.

    python scripts/evaluate.py --run unet_a_smoke --split test
    python scripts/evaluate.py --run unet_a --split val --ckpt last
    python scripts/evaluate.py --env cluster --run unet_a_s42 --split test --save-preds

Writes results/<run>/eval_<split>_<ckpt>.json (overall, per-event, per-type, confusion
matrix) and, with --save-preds, uint8 class maps (0-3) to results/<run>/preds_<split>/.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # must precede `import torch` on Windows

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from architecture import build_model  # noqa: E402
from src.config import DataConfig, TrainConfig, load_config  # noqa: E402
from src.dataset import BrightDataset, build_loader  # noqa: E402
from src.engine import evaluate, use_channels_last  # noqa: E402
from src.utils import get_device, load_checkpoint  # noqa: E402

CLASS_NAMES = ["background", "intact", "damaged", "destroyed"]


def main():
    p = argparse.ArgumentParser(description="Evaluate a BRIGHT U-Net checkpoint")
    p.add_argument("--config", default=str(ROOT / "config" / "baseline.toml"))
    p.add_argument("--run", required=True, help="run name under checkpoints/")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--ckpt", default="best", help="best | last | path to a .pth")
    p.add_argument("--num-workers", type=int)
    p.add_argument("--env", help="machine profile: local | cluster | <name> | path/to.toml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--save-preds", action="store_true", help="write predicted class maps as PNG")
    p.add_argument("--blank", choices=["sar", "optical"],
                   help="modality ablation: replace this input by its normalization mean (all zeros after normalization)")
    args = p.parse_args()

    tag = f"_blank-{args.blank}" if args.blank else ""  # keeps ablation outputs separate
    raw = load_config(args.config, args.env, args.overrides)
    cfg = TrainConfig.from_dict(raw)
    dcfg = DataConfig.from_dict(raw, args.split)
    num_workers = cfg.num_workers if args.num_workers is None else args.num_workers

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.suffix:
        ckpt_path = ROOT / "checkpoints" / args.run / f"{args.ckpt}.pth"
    device = get_device()

    # use the architecture the checkpoint was trained with (older checkpoints: the config's)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved_train = saved.get("extra", {}).get("train", {})
    saved_model = saved_train.get("model")
    if saved_model and saved_model != cfg.model:
        print(f"checkpoint was trained with model={saved_model!r}; using it (config says {cfg.model!r})")
        cfg = replace(cfg, model=saved_model)
    cfg = replace(cfg, building_head=saved_train.get("building_head", False),
                  distance=saved_train.get("distance", False),
                  distance_to_decoder=saved_train.get("distance_to_decoder", True))
    del saved
    model, forward_fn = build_model(cfg)
    model = model.to(device)
    state = load_checkpoint(ckpt_path, model, map_location=device)
    if cfg.channels_last and device.type == "cuda":
        use_channels_last(model)
    print(f"loaded {ckpt_path} (epoch {state.get('epoch')})")

    loader = build_loader(BrightDataset(dcfg), cfg.eval_batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=cfg.pin_memory)
    on_batch = None
    if args.save_preds:
        pred_dir = ROOT / "results" / args.run / f"preds_{args.split}{tag}"
        pred_dir.mkdir(parents=True, exist_ok=True)

        def on_batch(pred, names):
            for pm, n in zip(pred, names):
                imageio.imwrite(pred_dir / f"{n}.png", pm.astype(np.uint8))

    fwd = forward_fn
    if args.blank == "sar":
        def fwd(model, optical, sar):
            return forward_fn(model, optical, torch.zeros_like(sar))
    elif args.blank == "optical":
        def fwd(model, optical, sar):
            return forward_fn(model, torch.zeros_like(optical), sar)
    if args.blank:
        print(f"modality ablation: {args.blank} input replaced by its normalization mean (zeros)")

    m = evaluate(model, loader, device, fwd, cfg.num_classes,
                 cfg.eval_tile_size, desc=args.split, on_batch=on_batch)

    print(f"\n=== {args.run} | {args.split} ({len(loader.dataset)} tiles) | {ckpt_path.name}"
          f"{f' | {args.blank} blanked' if args.blank else ''} ===")
    print(f"mIoU (set-level) : {100 * m['miou']:.2f}")
    print(f"mIoU (event-level): {100 * m['event_miou']:.2f}  (mean over {len(m['per_event'])} events)")
    for n, v in zip(CLASS_NAMES, m["iou_per_class"]):
        print(f"  IoU {n:<11}: {100 * v:.2f}")
    print(f"F1_loc           : {100 * m['loc_f1']:.2f}")
    print(f"F1_clf (harmonic): {100 * m['clf_f1']:.2f}")
    for n, v in zip(CLASS_NAMES[1:], m["damage_f1_per_class"]):
        print(f"  F1 {n:<12}: {100 * v:.2f}")
    print(f"OA               : {100 * m['oa']:.2f}")
    print("per event mIoU:")
    for e, v in m["per_event"].items():
        print(f"  {e:<20}: {100 * v['miou']:.2f}")

    out = ROOT / "results" / args.run / f"eval_{args.split}_{ckpt_path.stem}{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"checkpoint": str(ckpt_path), "epoch": state.get("epoch"), "split": args.split,
                   "blank": args.blank, "metrics": m}, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
