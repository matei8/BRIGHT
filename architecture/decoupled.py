"""Variant D: decoupled building localization and damage classification.

The network is variant B or C (``backbone_cls``) with its 4-class output replaced by two:

* building head: optical features only -> building / not building (2 classes). The same small
  head as the auxiliary one of variant B (~0.13M parameters), but here it is used at test time.
* damage head: B's / C's fusion and decoder -> intact / damaged / destroyed (3 classes). It has no
  background class and is trained on building pixels only (``src.losses.decoupled_loss``).

The final map keeps the damage prediction only where a building is detected, Y = Y_loc * Y_clf.

``forward`` returns the two outputs in training mode and the combined 4-class scores in eval mode,
so the shared training loop, evaluation and metrics are the same as for every other variant.
"""

import torch
import torch.nn as nn

from .two_stream import BuildingHead


def combine(damage_logits, building_logits):
    """(B,3,H,W) damage + (B,2,H,W) building logits -> (B,4,H,W) scores whose argmax is the masked
    map: 0 where no building is detected, otherwise 1 + the most likely damage class."""
    building = building_logits.argmax(dim=1, keepdim=True).bool()
    never = torch.finfo(damage_logits.dtype).min
    background = torch.zeros_like(damage_logits[:, :1]).masked_fill(building, never)
    return torch.cat([background, damage_logits.masked_fill(~building, never)], dim=1)


class DecoupledNet(nn.Module):
    def __init__(self, backbone_cls, num_classes=4):
        super().__init__()
        self.backbone = backbone_cls(num_classes=num_classes - 1)  # damage classes, no background
        # created last: with the same seed, encoders, fusion and decoder start identical to B / C
        # (all but the output layer, which has 3 classes instead of 4)
        self.building_head = BuildingHead()

    def forward(self, optical, sar):
        optical_features = self.backbone.optical_encoder(optical)
        sar_features = self.backbone.sar_encoder(sar)
        damage = self.backbone.decoder(self.backbone.fuse(optical_features, sar_features))
        building, _ = self.building_head(optical_features)
        if self.training:
            return damage, building
        return combine(damage, building)
