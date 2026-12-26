
"""Model registry: build_model(cfg) -> (model, forward_fn)."""

from src.engine import early_fusion_forward, two_stream_forward

from .cross_attention import CrossAttentionFusionNet
from .two_stream import TwoStreamFusionNet
from .unet import UNet


MODELS = ("unet", "two_stream", "cross_attention")


def build_model(cfg):
    if cfg.model == "unet":
        return UNet(
            in_channels=cfg.in_channels,
            num_classes=cfg.num_classes
        ), early_fusion_forward

    if cfg.model == "two_stream":
        return TwoStreamFusionNet(
            num_classes=cfg.num_classes
        ), two_stream_forward

    if cfg.model == "cross_attention":
        return CrossAttentionFusionNet(
            num_classes=cfg.num_classes
        ), two_stream_forward

    raise ValueError(
        f"train.model must be one of {MODELS}, got {cfg.model!r}"
    )
