"""
-- TWO STREAM U-Net with bidirectional windowed cross-attention (Variant C)

The first 3 encoder levels use feature concatenation, as in variant B.
The last 2 levels use bidirectional cross-attention:
        - optical queries attend to SAR keys/values
        - SAR queries attend to optical keys/values

The cross-attention is computed in local 8x8 window to limit memory use.
The resulting modality features are concatenated and passed to the same U Net decoder used by variant B
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .two_stream import Encoder, FusionDecoder

class WindowCrossAttention(nn.Module):
    """Windowed cross-attention from query features to context features."""

    def __init__(self, channels, num_heads=8, window_size=8):
        super().__init__()

        if channels % num_heads != 0:
            raise ValueError(
                f"channels ({channels}) must be divisible by num_heads ({num_heads})"
            )

        self.channels = channels
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = channels // num_heads

        self.norm_q = nn.LayerNorm(channels)
        self.norm_kv = nn.LayerNorm(channels)

        self.q_proj = nn.Linear(channels, channels)
        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels)
        self.out_proj = nn.Linear(channels, channels)

    def _partition(self, x):
        """Convert (B,H,W,C) into local windows."""
        B, H, W, C = x.shape
        ws = self.window_size

        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws

        # F.pad works on the last spatial dimensions in channel-first format.
        x = x.permute(0, 3, 1, 2)
        x = F.pad(x, (0, pad_w, 0, pad_h))
        x = x.permute(0, 2, 3, 1).contiguous()

        Hp, Wp = H + pad_h, W + pad_w

        windows = x.view(
            B, Hp // ws, ws, Wp // ws, ws, C
        )
        windows = windows.permute(0, 1, 3, 2, 4, 5).contiguous()
        windows = windows.view(-1, ws * ws, C)

        return windows, (B, H, W, Hp, Wp, pad_h, pad_w)

    def _reverse(self, windows, shape):
        """Restore windows to (B,H,W,C), removing any padding."""
        B, H, W, Hp, Wp, pad_h, pad_w = shape
        ws = self.window_size
        C = self.channels

        x = windows.view(
            B, Hp // ws, Wp // ws, ws, ws, C
        )
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, Hp, Wp, C)

        return x[:, :H, :W, :]

    def forward(self, query_features, context_features):
        """
        query_features attends to context_features.

        Both inputs have shape (B,C,H,W).
        """
        q_map = query_features.permute(0, 2, 3, 1).contiguous()
        kv_map = context_features.permute(0, 2, 3, 1).contiguous()

        q_windows, shape = self._partition(q_map)
        kv_windows, _ = self._partition(kv_map)

        q = self.q_proj(self.norm_q(q_windows))
        k = self.k_proj(self.norm_kv(kv_windows))
        v = self.v_proj(self.norm_kv(kv_windows))

        num_windows, num_tokens, _ = q.shape

        q = q.view(
            num_windows, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = k.view(
            num_windows, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = v.view(
            num_windows, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Scaled dot-product attention within each local window.
        attended = F.scaled_dot_product_attention(q, k, v)

        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(num_windows, num_tokens, self.channels)
        attended = self.out_proj(attended)

        attended = self._reverse(attended, shape)
        attended = attended.permute(0, 3, 1, 2).contiguous()

        # Residual connection preserves the original modality features.
        return query_features + attended

class CrossAttentionFusionNet(nn.Module):
    """Variant C: two encoders with deep bidirectional cross-attention."""

    def __init__(self, num_classes=4, window_size=8, num_heads=8):
        super().__init__()

        self.optical_encoder = Encoder(in_channels=3)
        self.sar_encoder = Encoder(in_channels=1)

        # Encoder channels: [48, 96, 192, 384, 768].
        # Cross-attention is applied at levels 4 and 5.
        self.optical_to_sar_4 = WindowCrossAttention(
            384, num_heads=num_heads, window_size=window_size
        )
        self.sar_to_optical_4 = WindowCrossAttention(
            384, num_heads=num_heads, window_size=window_size
        )

        self.optical_to_sar_5 = WindowCrossAttention(
            768, num_heads=num_heads, window_size=window_size
        )
        self.sar_to_optical_5 = WindowCrossAttention(
            768, num_heads=num_heads, window_size=window_size
        )

        # Reuse the exact decoder structure from variant B.
        self.decoder = FusionDecoder(num_classes=num_classes)

    def fuse(self, optical_features, sar_features):
        """Per-level features of the two encoders -> fused features for the decoder."""
        fused_features = []

        # Levels 1-3: ordinary concatenation, as in variant B.
        for i in range(3):
            fused_features.append(
                torch.cat(
                    [optical_features[i], sar_features[i]], dim=1
                )
            )

        # Level 4: bidirectional cross-attention.
        optical_4 = self.optical_to_sar_4(
            optical_features[3], sar_features[3]
        )
        sar_4 = self.sar_to_optical_4(
            sar_features[3], optical_features[3]
        )
        fused_features.append(torch.cat([optical_4, sar_4], dim=1))

        # Level 5: bidirectional cross-attention.
        optical_5 = self.optical_to_sar_5(
            optical_features[4], sar_features[4]
        )
        sar_5 = self.sar_to_optical_5(
            sar_features[4], optical_features[4]
        )
        fused_features.append(torch.cat([optical_5, sar_5], dim=1))

        return fused_features

    def forward(self, optical, sar):
        optical_features = self.optical_encoder(optical)
        sar_features = self.sar_encoder(sar)
        return self.decoder(self.fuse(optical_features, sar_features))
