
import sys
from pathlib import Path

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from architecture import build_model


class TestConfig:
    model = "cross_attention"
    num_classes = 4
    in_channels = 4


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model, forward_fn = build_model(TestConfig())
    model = model.to(device)

    batch_size = 2
    height = 64
    width = 64

    optical = torch.randn(batch_size, 3, height, width, device=device)
    sar = torch.randn(batch_size, 1, height, width, device=device)

    model.train()
    logits = forward_fn(model, optical, sar)

    print("Output shape:", tuple(logits.shape))
    print("Output finite:", torch.isfinite(logits).all().item())

    assert logits.shape == (batch_size, 4, height, width)

    target = torch.randint(0, 4, (batch_size, height, width), device=device)
    loss = torch.nn.functional.cross_entropy(logits, target)
    loss.backward()

    gradients_ok = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model.parameters()
    )

    print("Loss:", loss.item())
    print("Gradients finite:", gradients_ok)

    n_params = sum(p.numel() for p in model.parameters())
    print("Parameters:", f"{n_params:,}")

    assert gradients_ok
    print("VARIANT C TEST PASSED")


if __name__ == "__main__":
    main()
