"""Classical 16-bit coronary angiography enhancement pipeline."""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import numpy as np

from src.pipeline.contracts import FrameMetadata, ModelBackend, PipelineResult
from src.pipeline.interfaces import FrameEnhancer
from src.preprocessing.normalize import (
    build_bit_depth_audit,
    ensure_uint16,
    float32_to_uint16,
    normalize_frame_to_float32,
)

from .contrast_and_bg import apply_clahe_16bit, suppress_anatomical_background
from .denoising import denoise_frame
from .vessels import fast_hessian_frangi_2d


class ClassicalAngiographyEnhancer(FrameEnhancer):
    """Modular classical baseline combining edge-preserving denoising, background
    suppression, 16-bit CLAHE, and bounded Hessian/Frangi vessel enhancement.
    """

    backend = ModelBackend.CLASSICAL

    def __init__(
        self,
        denoise_method: str = "bilateral",
        clahe_clip_limit: float = 1.2,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8),
        clahe_blend: float = 0.20,
        background_kernel_size: int = 31,
        bg_suppression_strength: float = 0.85,
        frangi_sigmas: Tuple[float, ...] = (1.0, 2.0, 3.5),
        enhancement_alpha: float = 0.55,
        invert_monochrome1: bool = True,
        apply_dicom_rescale: bool = True,
    ) -> None:
        self.denoise_method = denoise_method
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.clahe_blend = float(clahe_blend)
        self.background_kernel_size = int(background_kernel_size)
        self.bg_suppression_strength = float(bg_suppression_strength)
        self.frangi_sigmas = tuple(float(s) for s in frangi_sigmas)
        self.enhancement_alpha = float(enhancement_alpha)
        self.invert_monochrome1 = invert_monochrome1
        self.apply_dicom_rescale = apply_dicom_rescale

    def warmup(self, height: int = 512, width: int = 512) -> None:
        """Warm up OpenCV/NumPy kernels on a synthetic 16-bit frame."""
        dummy = np.zeros((height, width), dtype=np.uint16)
        meta = FrameMetadata(
            source_path=None,
            format_name="WARMUP",
            height=height,
            width=width,
            source_bit_depth=16,
            source_dtype="uint16",
        )
        self.enhance_frame(dummy, meta)

    def enhance_frame(
        self,
        raw_16bit: np.ndarray,
        metadata: FrameMetadata,
    ) -> PipelineResult:
        """Execute end-to-end classical enhancement on a single frame (batch size = 1)."""
        t_start = time.perf_counter()
        timings: Dict[str, float] = {}

        raw_u16 = ensure_uint16(raw_16bit, source_bit_depth=metadata.source_bit_depth)
        t0 = time.perf_counter()
        norm_f32, _, _ = normalize_frame_to_float32(
            raw_16bit,
            metadata,
            invert_monochrome1=self.invert_monochrome1,
            apply_dicom_rescale=self.apply_dicom_rescale,
        )
        timings["normalize_ms"] = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        denoised_f32 = denoise_frame(norm_f32, method=self.denoise_method)
        timings["denoise_ms"] = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        bg_suppressed_f32, _, blackhat_f32 = suppress_anatomical_background(
            denoised_f32,
            kernel_size=self.background_kernel_size,
            strength=self.bg_suppression_strength,
        )
        # Empirical ablation showed aggressive post-BG CLAHE amplifies flat-field noise;
        # blend gentle 16-bit CLAHE softly so local vessel contrast improves without lowering CNR.
        if self.clahe_blend > 0.0:
            clahe_f32 = apply_clahe_16bit(
                bg_suppressed_f32,
                clip_limit=self.clahe_clip_limit,
                tile_grid_size=self.clahe_tile_grid_size,
            )
            processed_f32 = (1.0 - self.clahe_blend) * bg_suppressed_f32 + self.clahe_blend * clahe_f32
        else:
            processed_f32 = bg_suppressed_f32
        timings["bg_suppress_clahe_ms"] = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        vessel_map = fast_hessian_frangi_2d(
            bg_suppressed_f32,
            sigmas=self.frangi_sigmas,
            black_ridges=True,
        )
        timings["vessel_extract_ms"] = (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        # Bounded residual enhancement: deepen dark coronary arteries strictly where
        # both ridge vesselness AND real black-hat absorption contrast exist.
        residual_signal = np.sqrt(np.maximum(vessel_map * blackhat_f32, 0.0))
        enhanced_f32 = np.clip(processed_f32 - self.enhancement_alpha * residual_signal, 0.0, 1.0)
        # Preserve original MONOCHROME1 polarity on export if input was MONOCHROME1.
        export_proc_f32 = (
            1.0 - processed_f32
            if (self.invert_monochrome1 and metadata.photometric_interpretation.upper() == "MONOCHROME1")
            else processed_f32
        )
        export_enh_f32 = (
            1.0 - enhanced_f32
            if (self.invert_monochrome1 and metadata.photometric_interpretation.upper() == "MONOCHROME1")
            else enhanced_f32
        )
        processed_u16 = float32_to_uint16(export_proc_f32)
        enhanced_u16 = float32_to_uint16(export_enh_f32)
        timings["fusion_export_ms"] = (time.perf_counter() - t4) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        audit = build_bit_depth_audit(raw_16bit, metadata, enhanced_f32, enhanced_u16)

        warnings = []
        if metadata.source_bit_depth < 16:
            warnings.append(
                f"Source bit depth is {metadata.source_bit_depth}-bit; promoted cleanly to uint16 container."
            )

        result = PipelineResult(
            backend=self.backend,
            metadata=metadata,
            raw_16bit=raw_u16,
            processed_16bit=processed_u16,
            enhanced_16bit=enhanced_u16,
            vessel_attention_map=vessel_map,
            bit_depth_audit=audit,
            latency_ms=total_ms,
            stage_timings_ms=timings,
            warnings=warnings,
        )
        result.validate_shapes_and_dtypes()
        return result
