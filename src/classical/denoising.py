"""Edge-preserving and linear denoising operators for float32 angiography frames."""

from __future__ import annotations

import cv2
import numpy as np


def gaussian_denoise(image_f32: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Fast isotropic Gaussian smoothing (blurs fine vessel edges at larger sigmas)."""
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(image_f32, (ksize, ksize), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)


def bilateral_denoise(
    image_f32: np.ndarray,
    diameter: int = 5,
    sigma_color: float = 0.08,
    sigma_space: float = 2.0,
) -> np.ndarray:
    """Edge-preserving bilateral filter operating directly on float32 [0, 1] intensities."""
    return cv2.bilateralFilter(
        image_f32.astype(np.float32, copy=False),
        d=diameter,
        sigmaColor=sigma_color,
        sigmaSpace=sigma_space,
        borderType=cv2.BORDER_REFLECT,
    )


def guided_denoise(image_f32: np.ndarray, radius: int = 3, eps: float = 1e-3) -> np.ndarray:
    """O(N) edge-preserving Guided Image Filter (He et al.) via OpenCV box filters.

    Preserves thin coronary vessel boundaries significantly faster than large-kernel bilateral filters.
    """
    src = image_f32.astype(np.float32, copy=False)
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(src, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    mean_ii = cv2.boxFilter(src * src, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    var_i = np.maximum(mean_ii - mean_i * mean_i, 0.0)
    a = var_i / (var_i + float(eps))
    b = (1.0 - a) * mean_i
    mean_a = cv2.boxFilter(a, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    return np.clip(mean_a * src + mean_b, 0.0, 1.0).astype(np.float32, copy=False)


def denoise_frame(image_f32: np.ndarray, method: str = "guided") -> np.ndarray:
    """Dispatch denoising method by name."""
    method_norm = method.strip().lower()
    if method_norm == "none":
        return image_f32.astype(np.float32, copy=False)
    if method_norm == "gaussian":
        return gaussian_denoise(image_f32)
    if method_norm == "bilateral":
        return bilateral_denoise(image_f32)
    if method_norm == "guided":
        return guided_denoise(image_f32)
    raise ValueError(f"Unknown denoising method: {method}")
