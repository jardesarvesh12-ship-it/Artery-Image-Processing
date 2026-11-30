"""Pre-Trained (PT) MobileNetV3-Small U-Net for coronary artery vessel attention."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class DepthwiseSeparableConv(nn.Module):
    """Lightweight depthwise-separable Conv-BN-Hardswish block for real-time CPU decoding."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderStage(nn.Module):
    """Bilinear upsample + skip concatenation + lightweight refinement block."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = DepthwiseSeparableConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class MobileNetV3CoronaryUNet(nn.Module):
    """Pre-trained MobileNetV3-Small encoder paired with a fast multi-scale skip decoder.

    Uses a full-resolution stem skip connection so fine 1-2 px distal coronary branches
    are preserved despite the encoder's stride-2 entry layer.
    """

    def __init__(self, pretrained: bool = True, freeze_encoder_stages: int = 0) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.pretrained_weights_name = (
            "MobileNet_V3_Small_Weights.IMAGENET1K_V1" if pretrained else "none"
        )

        if freeze_encoder_stages > 0:
            for idx, layer in enumerate(self.features):
                if idx < freeze_encoder_stages:
                    for p in layer.parameters():
                        p.requires_grad = False

        # ImageNet normalization buffers registered as non-persistent/exportable tensors.
        self.register_buffer(
            "im_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "im_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

        # Full-resolution high-frequency skip branch (captures sub-2px vessels).
        self.fullres_skip = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        # Project bottleneck features[12] (576ch @ 1/32) -> 64ch.
        self.bottleneck_proj = nn.Sequential(
            nn.Conv2d(576, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.dec4 = DecoderStage(64, 48, 48)   # 1/32 -> 1/16 (features[8]: 48ch)
        self.dec3 = DecoderStage(48, 24, 32)   # 1/16 -> 1/8  (features[3]: 24ch)
        self.dec2 = DecoderStage(32, 16, 24)   # 1/8  -> 1/4  (features[1]: 16ch)
        self.dec1 = DecoderStage(24, 16, 16)   # 1/4  -> 1/2  (features[0]: 16ch)
        self.dec0 = DecoderStage(16, 16, 16)   # 1/2  -> 1/1  (fullres_skip: 16ch)

        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, cues_chw: torch.Tensor) -> torch.Tensor:
        """Return raw vessel logits of shape (B, 1, H, W) from [0, 1] 3-channel cues."""
        s0 = self.fullres_skip(cues_chw)
        x = (cues_chw - self.im_mean) / self.im_std

        skips: List[Optional[torch.Tensor]] = [None, None, None, None]
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx == 0:
                skips[0] = x  # 1/2, 16ch
            elif idx == 1:
                skips[1] = x  # 1/4, 16ch
            elif idx == 3:
                skips[2] = x  # 1/8, 24ch
            elif idx == 8:
                skips[3] = x  # 1/16, 48ch

        b = self.bottleneck_proj(x)
        d4 = self.dec4(b, skips[3])   # type: ignore[arg-type]
        d3 = self.dec3(d4, skips[2])  # type: ignore[arg-type]
        d2 = self.dec2(d3, skips[1])  # type: ignore[arg-type]
        d1 = self.dec1(d2, skips[0])  # type: ignore[arg-type]
        d0 = self.dec0(d1, s0)
        return self.head(d0)
