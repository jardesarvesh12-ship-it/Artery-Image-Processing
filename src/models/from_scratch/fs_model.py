"""From-Scratch (FS) Tiny Residual-Attention U-Net — zero pretrained weights."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSepBlock(nn.Module):
    """Depthwise-separable Conv-BN-ReLU for lightweight real-time decoding."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.bn_dw = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn_pw = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn_pw(self.pw(self.act(self.bn_dw(self.dw(x))))))


class ResidualBlock(nn.Module):
    """Lightweight residual block using depthwise-separable convolutions."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = DepthwiseSepBlock(ch, ch)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class SpatialChannelAttention(nn.Module):
    """Lightweight attention gate on skip connections: suppresses non-vascular features."""

    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(ch // reduction, 4)
        # Channel attention
        self.ca_pool = nn.AdaptiveAvgPool2d(1)
        self.ca = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, ch, bias=False),
            nn.Sigmoid(),
        )
        # Spatial attention
        self.sa = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ca_w = self.ca(self.ca_pool(x)).view(b, c, 1, 1)
        x = x * ca_w
        sa_w = self.sa(x.mean(dim=1, keepdim=True))
        return x * sa_w


class EncoderStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            DepthwiseSepBlock(in_ch, out_ch),
            ResidualBlock(out_ch),
        )
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x: torch.Tensor):
        skip = self.conv(x)
        return self.pool(skip), skip


class DecoderStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.attn = SpatialChannelAttention(skip_ch)
        self.conv = nn.Sequential(
            DepthwiseSepBlock(in_ch + skip_ch, out_ch),
            ResidualBlock(out_ch),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        skip = self.attn(skip)
        return self.conv(torch.cat([x, skip], dim=1))


class TinyRAUNet(nn.Module):
    """Tiny Residual-Attention U-Net trained from scratch (zero pretrained weights).

    Architecture:
        Input: (B, 3, H, W) normalized float32 multicue tensor [0, 1].
        Encoder: 4 depthwise-separable residual stages (16→32→48→64 ch).
        Bottleneck: 2 residual blocks @ 64 ch.
        Decoder: 4 attention-gated skip-connection upsample stages.
        Head: 1×1 conv → (B, 1, H, W) logits.
        Parameters: ~0.55M (CPU-inference-friendly).
    """

    def __init__(self, in_channels: int = 3, base_ch: int = 16) -> None:
        super().__init__()
        # Stem: 1×1 projection + full-res skip
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )
        b = base_ch
        self.enc1 = EncoderStage(b, b)        # → b ch, 1/2
        self.enc2 = EncoderStage(b, b * 2)    # → 2b ch, 1/4
        self.enc3 = EncoderStage(b * 2, b * 3)  # → 3b ch, 1/8
        self.enc4 = EncoderStage(b * 3, b * 4)  # → 4b ch, 1/16

        self.bottleneck = nn.Sequential(
            DepthwiseSepBlock(b * 4, b * 4),
            ResidualBlock(b * 4),
            ResidualBlock(b * 4),
        )

        self.dec4 = DecoderStage(b * 4, b * 4, b * 3)
        self.dec3 = DecoderStage(b * 3, b * 3, b * 2)
        self.dec2 = DecoderStage(b * 2, b * 2, b)
        self.dec1 = DecoderStage(b, b, b)

        self.head = nn.Conv2d(b, 1, kernel_size=1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x1, s1 = self.enc1(x)
        x2, s2 = self.enc2(x1)
        x3, s3 = self.enc3(x2)
        x4, s4 = self.enc4(x3)
        b = self.bottleneck(x4)
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        return self.head(d1)
