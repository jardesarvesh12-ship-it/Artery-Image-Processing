"""Anti-hallucination bounded residual fusion and fast 3-channel cue builder."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from src.classical.contrast_and_bg import apply_clahe_16bit, suppress_anatomical_background
from src.classical.denoising import bilateral_denoise


def build_multicue_tensor_and_intermediates(
    norm_f32: np.ndarray,
    bg_kernel_size: int = 31,
    bg_strength: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 3-channel normalized cue tensor [raw, bg_suppressed, soft_clahe] in float32.

    Returns:
        cues_chw: float32 array of shape (3, H, W) normalized in [0, 1].
        processed_f32: float32 denoised + background-suppressed intermediate image.
        blackhat_f32: float32 non-negative dark vascular contrast signal.
        denoised_f32: float32 edge-preserving denoised frame.
    """
    denoised_f32 = bilateral_denoise(norm_f32, diameter=5, sigma_color=0.08, sigma_space=2.0)
    bg_suppressed_f32, _, blackhat_f32 = suppress_anatomical_background(
        denoised_f32,
        kernel_size=bg_kernel_size,
        strength=bg_strength,
        downsample_factor=2,
    )
    clahe_f32 = apply_clahe_16bit(bg_suppressed_f32, clip_limit=1.2, tile_grid_size=(8, 8))
    processed_f32 = (0.85 * bg_suppressed_f32 + 0.15 * clahe_f32).astype(np.float32, copy=False)

    # 3-channel input for pretrained & from-scratch networks preserves full dynamic cues.
    cues_chw = np.stack([norm_f32, bg_suppressed_f32, clahe_f32], axis=0).astype(np.float32, copy=False)
    return cues_chw, processed_f32, blackhat_f32, denoised_f32


def bounded_vessel_fusion(
    processed_f32: np.ndarray,
    blackhat_f32: np.ndarray,
    vessel_prob_map: np.ndarray,
    alpha: float = 0.55,
    gain_cap: float = 0.65,
) -> np.ndarray:
    """Enhance real coronary contrast strictly bounded by observed black-hat absorption.

    Because the enhancement term multiplies ``vessel_prob_map`` by ``blackhat_f32``
    (derived directly from the real input frame), no false vessels can be synthesized
    in uniform regions even if a network activates spuriously.
    """
    eff_alpha = min(float(alpha), float(gain_cap))
    prob = np.clip(vessel_prob_map, 0.0, 1.0)
    # Softly suppress isolated sub-threshold speckle while keeping continuous vessels.
    gated_prob = np.where(prob > 0.15, prob, prob * 0.25)
    residual = np.sqrt(np.maximum(gated_prob * blackhat_f32, 0.0))
    return np.clip(processed_f32 - eff_alpha * residual, 0.0, 1.0).astype(np.float32, copy=False)
