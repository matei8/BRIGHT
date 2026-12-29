"""Model registry: ``build_model(cfg)`` -> (model, forward_fn).

``forward_fn(model, optical, sar)`` hides how each architecture consumes the two
modalities, so the training loop, evaluation and metrics are identical for every
variant. Select with ``train.model`` in the config (``--set train.model=two_stream``).

    unet                 variant A: one U-Net on the 4-channel stack (optical RGB + SAR), early fusion
    two_stream           variant B: separate optical / SAR encoders, features concatenated per level
                         (+ auxiliary building head on the optical stream if aux.building_head,
                          + its distance-to-outline output if aux.distance)
    cross_attention      variant C: B with cross-attention between the streams at levels 4 and 5
    decoupled_concat     variant D on B's fusion: building head (mask) + 3-class damage head
    decoupled_attention  variant D on C's fusion: same heads
"""

from src.engine import early_fusion_forward, two_stream_forward

from .cross_attention import CrossAttentionFusionNet
from .decoupled import DecoupledNet
from .two_stream import TwoStreamFusionNet
from .unet import UNet

MODELS = ("unet", "two_stream", "cross_attention", "decoupled_concat", "decoupled_attention")


def build_model(cfg):
    if getattr(cfg, "building_head", False) and cfg.model != "two_stream":
        raise ValueError("aux.building_head is an extension of variant B: set train.model=two_stream "
                         "(variant D always has its own building head)")
    if cfg.model == "unet":
        return UNet(in_channels=cfg.in_channels, num_classes=cfg.num_classes), early_fusion_forward
    if cfg.model == "two_stream":
        return TwoStreamFusionNet(cfg.num_classes, building_head=getattr(cfg, "building_head", False),
                                  distance=getattr(cfg, "distance", False),
                                  distance_to_decoder=getattr(cfg, "distance_to_decoder", True)), two_stream_forward
    if cfg.model == "cross_attention":
        return CrossAttentionFusionNet(num_classes=cfg.num_classes), two_stream_forward
    if cfg.model == "decoupled_concat":
        return DecoupledNet(TwoStreamFusionNet, num_classes=cfg.num_classes), two_stream_forward
    if cfg.model == "decoupled_attention":
        return DecoupledNet(CrossAttentionFusionNet, num_classes=cfg.num_classes), two_stream_forward
    raise ValueError(f"train.model must be one of {MODELS}, got {cfg.model!r}")
