"""Multi-scale Hessian / Frangi ridge enhancement for coronary artery extraction."""

from __future__ import annotations

from typing import Iterable, Tuple

import cv2
import numpy as np
from skimage.filters import frangi as skimage_frangi


def fast_hessian_frangi_2d(
    image_f32: np.ndarray,
    sigmas: Iterable[float] = (1.0, 2.0, 3.5),
    black_ridges: bool = True,
    beta: float = 0.5,
) -> np.ndarray:
    """Vectorized 2D multi-scale Frangi vesselness using OpenCV derivatives.

    Runs scales >= 2.0 at 2x downsampled resolution for CPU speed and normalizes
    the Frobenius-norm threshold ``c`` adaptively from the response energy.
    """
    src = (1.0 - image_f32) if black_ridges else image_f32
    src = src.astype(np.float32, copy=False)
    h, w = src.shape

    vesselness = np.zeros((h, w), dtype=np.float32)
    two_beta_sq = 2.0 * (float(beta) ** 2)
    half_src = (
        cv2.resize(src, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        if min(h, w) >= 128
        else None
    )

    for sigma in sigmas:
        s = float(sigma)
        use_half = half_src is not None and s >= 2.0
        work = half_src if use_half else src
        s_eff = s * 0.5 if use_half else s

        k = max(3, int(round(s_eff * 5.0)) | 1)
        smoothed = cv2.GaussianBlur(work, (k, k), sigmaX=s_eff, sigmaY=s_eff, borderType=cv2.BORDER_REFLECT)

        gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3, scale=0.5, borderType=cv2.BORDER_REFLECT)
        gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3, scale=0.5, borderType=cv2.BORDER_REFLECT)
        scale_f = s_eff * s_eff
        hxx = cv2.Sobel(gx, cv2.CV_32F, 1, 0, ksize=3, scale=0.5, borderType=cv2.BORDER_REFLECT) * scale_f
        hyy = cv2.Sobel(gy, cv2.CV_32F, 0, 1, ksize=3, scale=0.5, borderType=cv2.BORDER_REFLECT) * scale_f
        hxy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3, scale=0.5, borderType=cv2.BORDER_REFLECT) * scale_f

        trace = hxx + hyy
        diff = hxx - hyy
        disc = np.sqrt(diff * diff + 4.0 * hxy * hxy)
        e1 = 0.5 * (trace + disc)
        e2 = 0.5 * (trace - disc)

        swap = np.abs(e1) > np.abs(e2)
        lambda1 = np.where(swap, e2, e1)
        lambda2 = np.where(swap, e1, e2)

        ridge_mask = lambda2 < -1e-6
        rb_sq = np.square(lambda1 / np.where(ridge_mask, lambda2, -1.0))
        s_sq = lambda1 * lambda1 + lambda2 * lambda2

        s_max = float(np.max(s_sq))
        two_c_sq = max(0.08 * s_max, 1e-6)
        resp = np.exp(-rb_sq / two_beta_sq) * (1.0 - np.exp(-s_sq / two_c_sq))
        resp = np.where(ridge_mask, resp, 0.0).astype(np.float32, copy=False)

        if use_half:
            resp = cv2.resize(resp, (w, h), interpolation=cv2.INTER_LINEAR)
        np.maximum(vesselness, resp, out=vesselness)

    peak = float(np.max(vesselness))
    if peak > 1e-6:
        vesselness = np.clip(vesselness / peak, 0.0, 1.0)
    return vesselness.astype(np.float32, copy=False)


def skimage_frangi_reference(
    image_f32: np.ndarray,
    sigmas: Tuple[float, ...] = (1.0, 2.0, 3.5),
    black_ridges: bool = True,
) -> np.ndarray:
    """Reference scikit-image Frangi filter for offline quality/speed comparison."""
    out = skimage_frangi(
        image_f32.astype(np.float64, copy=False),
        sigmas=sigmas,
        black_ridges=black_ridges,
    )
    peak = float(np.max(out))
    if peak > 1e-8:
        out = out / peak
    return np.clip(out, 0.0, 1.0).astype(np.float32)
