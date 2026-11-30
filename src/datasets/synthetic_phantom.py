"""Deterministic 16-bit physics-inspired synthetic coronary angiography phantom generator.

Clearly labeled as synthetic data for controlled 16-bit bit-depth testing, paired
PSNR/SSIM/Dice verification, and classical vs. deep-learning ablation studies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class SyntheticPhantom16Bit:
    """Paired synthetic 16-bit angiography sample (MONOCHROME2 polarity)."""

    raw_noisy_16bit: np.ndarray
    clean_vessel_16bit: np.ndarray
    vessel_mask: np.ndarray
    background_only_16bit: np.ndarray


def generate_coronary_phantom_16bit(
    height: int = 512,
    width: int = 512,
    seed: int = 42,
    noise_sigma: float = 0.025,
    bits: int = 16,
) -> SyntheticPhantom16Bit:
    """Generate a calibrated 16-bit synthetic coronary angiogram with ribs, spine, and noise."""
    rng = np.random.default_rng(seed)
    scale_max = float((1 << bits) - 1)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / max(width - 1, 1)
    yn = yy / max(height - 1, 1)

    # 1. Lung field shading + broad thoracic spine column + oblique rib shadows.
    lung_field = 0.78 - 0.10 * np.square(yn - 0.45) - 0.06 * np.square(xn - 0.50)
    spine = -0.18 * np.exp(-np.square((xn - 0.28) / 0.09))
    rib_coord = 0.25 * xn + yn
    ribs = -0.09 * np.maximum(0.0, np.sin(2.0 * np.pi * rib_coord * 5.0))
    background = np.clip(lung_field + spine + ribs, 0.20, 0.95).astype(np.float32)

    # 2. Branching coronary arterial tree (dark iodine absorption in MONOCHROME2).
    vessel_absorption = np.zeros((height, width), dtype=np.float32)
    vessel_mask = np.zeros((height, width), dtype=np.uint8)

    def draw_curved_branch(
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        radius_px: float,
        depth: float,
    ) -> None:
        ts = np.linspace(0.0, 1.0, 40)
        pts = []
        for t in ts:
            x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]
            y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]
            pts.append((int(round(x * (width - 1))), int(round(y * (height - 1)))))

        branch_mask = np.zeros((height, width), dtype=np.uint8)
        thickness = max(1, int(round(2.0 * radius_px)))
        for i in range(len(pts) - 1):
            cv2.line(branch_mask, pts[i], pts[i + 1], 1, thickness=thickness, lineType=cv2.LINE_AA)
        vessel_mask[branch_mask > 0] = 1
        blurred = cv2.GaussianBlur(branch_mask.astype(np.float32), (0, 0), sigmaX=max(0.8, radius_px * 0.45))
        np.maximum(vessel_absorption, blurred * depth, out=vessel_absorption)

    # Main LAD-like trunk + diagonal + distal branches
    draw_curved_branch((0.46, 0.14), (0.60, 0.44), (0.68, 0.88), radius_px=3.6, depth=0.34)
    draw_curved_branch((0.55, 0.34), (0.74, 0.48), (0.86, 0.66), radius_px=2.2, depth=0.25)
    draw_curved_branch((0.61, 0.56), (0.48, 0.70), (0.40, 0.86), radius_px=1.6, depth=0.20)
    # LCX-like branch
    draw_curved_branch((0.46, 0.16), (0.28, 0.35), (0.22, 0.72), radius_px=2.8, depth=0.29)
    draw_curved_branch((0.28, 0.40), (0.16, 0.52), (0.12, 0.68), radius_px=1.4, depth=0.18)

    # Clean vessel-only reference (uniform soft background without rib/spine/noise clutter).
    clean_vessel = np.clip(0.78 - vessel_absorption, 0.05, 0.95)

    # Observed angiogram = anatomical background + vessel contrast + quantum Poisson-Gaussian noise.
    clean_composite = np.clip(background - vessel_absorption, 0.05, 0.98)
    quantum_noise = rng.normal(0.0, noise_sigma, size=(height, width)).astype(np.float32)
    noisy = np.clip(clean_composite + quantum_noise, 0.0, 1.0)

    return SyntheticPhantom16Bit(
        raw_noisy_16bit=np.rint(noisy * scale_max).astype(np.uint16),
        clean_vessel_16bit=np.rint(clean_vessel * scale_max).astype(np.uint16),
        vessel_mask=vessel_mask,
        background_only_16bit=np.rint(background * scale_max).astype(np.uint16),
    )
