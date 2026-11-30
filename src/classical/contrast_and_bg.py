"""16-bit local contrast enhancement, anatomical background suppression, and adaptive thresholding."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def apply_clahe_16bit(
    image_f32: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply OpenCV CLAHE natively in 16-bit (uint16) space and return float32 [0, 1]."""
    u16 = np.rint(np.clip(image_f32, 0.0, 1.0) * 65535.0).astype(np.uint16)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    enhanced_u16 = clahe.apply(u16)
    return (enhanced_u16.astype(np.float32) / 65535.0).astype(np.float32, copy=False)


def estimate_background_morphological(
    image_f32: np.ndarray,
    kernel_size: int = 31,
    downsample_factor: int = 2,
) -> np.ndarray:
    """Estimate smooth thoracic/rib/spine background envelope via morphological closing.

    In MONOCHROME2 X-ray angiography, contrast-filled vessels are narrow dark structures.
    Morphological closing removes narrow dark arteries while tracking broad lung, rib,
    and spine intensity variations. Downsampling by 2x keeps latency low on CPU.
    """
    h, w = image_f32.shape
    ds = max(1, int(downsample_factor))
    if ds > 1 and min(h, w) >= ds * 16:
        small = cv2.resize(image_f32, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
        k = max(5, (kernel_size // ds) | 1)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se)
        smooth_small = cv2.GaussianBlur(closed_small, (0, 0), sigmaX=max(1.5, k / 6.0))
        return cv2.resize(smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)

    k = max(5, int(kernel_size) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(image_f32, cv2.MORPH_CLOSE, se)
    return cv2.GaussianBlur(closed, (0, 0), sigmaX=max(2.0, k / 6.0))


def suppress_anatomical_background(
    image_f32: np.ndarray,
    kernel_size: int = 31,
    strength: float = 0.85,
    downsample_factor: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Suppress broad rib, spine, and lung background shading while keeping dark vessel signals.

    Returns:
        bg_suppressed_f32: Background-flattened image in [0, 1] (MONOCHROME2 polarity).
        background_f32: Estimated smooth anatomical background.
        blackhat_f32: Positive non-negative response on narrow dark vascular structures.
    """
    bg = estimate_background_morphological(
        image_f32,
        kernel_size=kernel_size,
        downsample_factor=downsample_factor,
    )
    # Dark narrow structures produce positive (bg - image) values (morphological black-hat).
    blackhat = np.maximum(bg - image_f32, 0.0).astype(np.float32, copy=False)
    # Center suppressed image smoothly around an anchor level while blending residual structure.
    anchor = float(np.median(bg))
    flattened = np.clip(anchor - blackhat + (1.0 - float(strength)) * (bg - anchor), 0.0, 1.0)
    return flattened.astype(np.float32, copy=False), bg, blackhat


def adaptive_vessel_threshold(
    image_f32: np.ndarray,
    block_size: int = 25,
    c_offset: float = 0.03,
) -> np.ndarray:
    """Fast local adaptive thresholding for dark coronary vessels against local mean."""
    k = max(3, int(block_size) | 1)
    local_mean = cv2.boxFilter(image_f32, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REFLECT)
    mask = (image_f32 < (local_mean - float(c_offset))).astype(np.float32)
    return mask
