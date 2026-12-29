"""Checks for variant D (no dataset needed, a few seconds):  python scripts/test_model_d.py

For both fusions: output shapes, finite loss and gradients everywhere, the masking rule, and that the
weights shared with B / C start identical for the same seed. Plus the loss on tiles without buildings.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # must precede `import torch` on Windows

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from architecture import build_model  # noqa: E402
from architecture.decoupled import combine  # noqa: E402
from src.config import TrainConfig  # noqa: E402
from src.losses import make_loss  # noqa: E402

BASELINE = {"decoupled_concat": "two_stream", "decoupled_attention": "cross_attention"}


def test_combine():
    """Compare with the definition Y = Y_loc * Y_clf, pixel by pixel."""
    damage, building = torch.randn(2, 3, 32, 32), torch.randn(2, 2, 32, 32)
    expected = building.argmax(1) * (damage.argmax(1) + 1)
    assert torch.equal(combine(damage, building).argmax(1), expected)


def test_loss(cfg):
    loss_fn = make_loss(cfg)
    labels = torch.randint(0, 4, (2, 32, 32))
    labels[0, :4] = 255
    building = torch.randn(2, 2, 32, 32)
    damage = torch.randn(2, 3, 32, 32)
    base = loss_fn((damage, building), labels)
    changed = damage.clone()
    outside = (labels == 0) | (labels == 255)
    changed.permute(0, 2, 3, 1)[outside] += 5.0
    assert torch.equal(base, loss_fn((changed, building), labels)), "damage loss must ignore non-building pixels"

    # perfect outputs -> loss close to 0 (labels mapped to the right channels)
    loc = (labels > 0).long() * (labels != 255)
    clf = ((labels - 1).clamp(0, 2)) * loc
    perfect = tuple(20.0 * torch.nn.functional.one_hot(t, n).permute(0, 3, 1, 2).float() for t, n in ((clf, 3), (loc, 2)))
    assert loss_fn(perfect, labels) < 1e-3

    damage.requires_grad_()
    empty = loss_fn((damage, building), torch.zeros_like(labels))  # no building in the batch
    empty.backward()
    assert torch.isfinite(empty) and torch.isfinite(damage.grad).all()


def test_model(cfg, device):
    torch.manual_seed(0)
    model, forward_fn = build_model(cfg)
    torch.manual_seed(0)
    baseline, _ = build_model(replace(cfg, model=BASELINE[cfg.model]))
    ours = model.backbone.state_dict()
    differ = {k for k, v in baseline.state_dict().items() if v.shape != ours[k].shape or not torch.equal(v, ours[k])}
    assert differ == {"decoder.classifier.weight", "decoder.classifier.bias"}, differ

    model = model.to(device)
    optical, sar = torch.randn(2, 3, 128, 128, device=device), torch.randn(2, 1, 128, 128, device=device)
    labels = torch.randint(0, 4, (2, 128, 128), device=device)

    model.train()
    damage, building = forward_fn(model, optical, sar)
    assert damage.shape == (2, 3, 128, 128) and building.shape == (2, 2, 128, 128)
    loss = make_loss(cfg)((damage, building), labels)
    loss.backward()
    bad = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert torch.isfinite(loss) and not bad, bad

    model.eval()
    with torch.no_grad():
        scores = forward_fn(model, optical, sar)
    assert scores.shape == (2, 4, 128, 128)

    n, n_base = (sum(p.numel() for p in m.parameters()) for m in (model, baseline))
    print(f"{cfg.model:20s} ok: loss {loss.item():.3f}, {n:,} parameters ({n - n_base:+,} vs {BASELINE[cfg.model]})")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = TrainConfig.from_toml(ROOT / "config" / "baseline.toml")
    test_combine()
    for name in BASELINE:
        c = replace(cfg, model=name)
        test_loss(c)
        test_model(c, device)
    print(f"variant D: all checks passed on {device}")


if __name__ == "__main__":
    main()
