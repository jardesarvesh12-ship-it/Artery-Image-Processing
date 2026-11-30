"""Classical 16-bit coronary angiography enhancement baseline."""

from .contrast_and_bg import (
    adaptive_vessel_threshold,
    apply_clahe_16bit,
    estimate_background_morphological,
    suppress_anatomical_background,
)
from .denoising import bilateral_denoise, denoise_frame, gaussian_denoise, guided_denoise
from .pipeline import ClassicalAngiographyEnhancer
from .vessels import fast_hessian_frangi_2d, skimage_frangi_reference

__all__ = [
    "ClassicalAngiographyEnhancer",
    "adaptive_vessel_threshold",
    "apply_clahe_16bit",
    "bilateral_denoise",
    "denoise_frame",
    "estimate_background_morphological",
    "fast_hessian_frangi_2d",
    "gaussian_denoise",
    "guided_denoise",
    "skimage_frangi_reference",
    "suppress_anatomical_background",
]
