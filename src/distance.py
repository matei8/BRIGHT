"""Signed distance to the building outline, in pixels: the target of the head's distance output.

Positive inside buildings, negative outside, +-0.5 for the pixels touching the outline, cut off
at +-``radius``. Exact Euclidean distance, computed on the GPU per batch.
"""

import torch
import torch.nn.functional as F


def _distance_to(mask, r):
    """(B, H, W) bool -> distance to the nearest True pixel, at most r (r also if none is near)."""
    far = r * r
    d = torch.full(mask.shape, far, dtype=torch.int16, device=mask.device).masked_fill_(mask, 0)  # small ints: fast
    for dims in ((0, 0, r, r), (r, r, 0, 0)):  # squared distance: first along y, then along x
        p = F.pad(d, dims, value=far)
        out = d.clone()
        for k in range(1, r + 1):
            for s in (-k, k):
                q = p[:, r + s:r + s + d.shape[1]] if dims[2] else p[:, :, r + s:r + s + d.shape[2]]
                torch.minimum(out, q + k * k, out=out)
        d = out
    return d.float().sqrt()


@torch.no_grad()
def signed_distance(mask, radius=20, ignore_index=255):
    """mask: (B, H, W) with 0 background, 1 building, ignore_index -> (distance, valid).

    A pixel is valid only if its distance is certain: near the crop border or unlabelled pixels
    the true outline may be closer than the one we can see, and such pixels are left out."""
    unknown = mask == ignore_index
    building = (mask > 0) & ~unknown
    background = ~building & ~unknown
    d = torch.where(building, _distance_to(background, radius) - 0.5, 0.5 - _distance_to(building, radius))
    outside = F.pad(torch.zeros_like(unknown), (radius,) * 4, value=True)  # everything beyond the crop
    outside[:, radius:-radius, radius:-radius] = unknown
    limit = _distance_to(outside, radius)[:, radius:-radius, radius:-radius]
    return d, ~unknown & (d.abs() + 0.5 <= limit)


def distance_loss(pred, mask, radius=20, ignore_index=255):
    """Mean absolute error as a fraction of ``radius``; pred: (B, 1, H, W) in pixels."""
    target, valid = signed_distance(mask, radius, ignore_index)
    error = (pred[:, 0].float() - target).abs() * valid
    return error.sum() / valid.sum().clamp(min=1) / radius
