"""16-bit intensity normalization, photometric handling, and bit-depth auditing."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from src.pipeline.contracts import BitDepthAudit, FrameMetadata


def infer_max_intensity(raw: np.ndarray, metadata: Optional[FrameMetadata] = None) -> float:
    """Infer nominal full-scale positive value from array dtype and DICOM BitsStored."""
    if metadata is not None and metadata.source_bit_depth in (8, 10, 12, 14, 16):
        bits = metadata.source_bit_depth
        nominal_max = float((1 << bits) - 1)
        observed_max = float(np.max(raw)) if raw.size else nominal_max
        # Respect actual range if pixel values exceed nominal BitsStored (e.g., rescaled data).
        if observed_max > nominal_max:
            return 65535.0 if raw.dtype == np.uint16 else observed_max
        return nominal_max
    if raw.dtype == np.uint8:
        return 255.0
    if raw.dtype == np.uint16:
        return 65535.0
    observed_max = float(np.max(raw)) if raw.size else 1.0
    return observed_max if observed_max > 0 else 1.0


def ensure_uint16(raw: np.ndarray, source_bit_depth: Optional[int] = None) -> np.ndarray:
    """Promote 2D grayscale image to uint16 without losing existing dynamic range."""
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {raw.shape}")
    if raw.dtype == np.uint16:
        return raw
    if raw.dtype == np.uint8:
        # Scale 8-bit [0..255] cleanly into 16-bit container [0..65535] (x * 257).
        return raw.astype(np.uint16) * np.uint16(257)
    if np.issubdtype(raw.dtype, np.signedinteger):
        shifted = raw.astype(np.float32) - float(np.min(raw))
        peak = float(np.max(shifted))
        if peak <= 0.0:
            return np.zeros_like(raw, dtype=np.uint16)
        scale = 65535.0 / peak if (source_bit_depth or 16) >= 16 else float((1 << (source_bit_depth or 16)) - 1) / peak
        return np.clip(np.rint(shifted * scale), 0, 65535).astype(np.uint16)
    if np.issubdtype(raw.dtype, np.floating):
        arr = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0)
        if float(np.max(arr)) <= 1.0 and float(np.min(arr)) >= 0.0:
            return np.clip(np.rint(arr * 65535.0), 0, 65535).astype(np.uint16)
        return np.clip(np.rint(arr), 0, 65535).astype(np.uint16)
    raise TypeError(f"Unsupported image dtype: {raw.dtype}")


def normalize_frame_to_float32(
    raw: np.ndarray,
    metadata: FrameMetadata,
    invert_monochrome1: bool = True,
    apply_dicom_rescale: bool = True,
) -> Tuple[np.ndarray, float, float]:
    """Normalize a grayscale frame to float32 [0, 1] without 8-bit truncation.

    Normalizes into MONOCHROME2 polarity (contrast-filled coronary vessels are dark)
    when ``invert_monochrome1`` is enabled.
    """
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D grayscale frame, got shape {raw.shape}")

    arr = raw.astype(np.float32, copy=True)
    input_min = float(np.min(arr))
    input_max = float(np.max(arr))

    if apply_dicom_rescale and (metadata.rescale_slope != 1.0 or metadata.rescale_intercept != 0.0):
        arr = arr * float(metadata.rescale_slope) + float(metadata.rescale_intercept)
        arr_min = float(np.min(arr))
        arr_max = float(np.max(arr))
        denom = arr_max - arr_min
        norm = (arr - arr_min) / denom if denom > 1e-6 else np.zeros_like(arr, dtype=np.float32)
    else:
        scale_max = infer_max_intensity(raw, metadata)
        norm = np.clip(arr / max(scale_max, 1e-6), 0.0, 1.0)

    if invert_monochrome1 and metadata.photometric_interpretation.upper() == "MONOCHROME1":
        norm = 1.0 - norm

    return norm.astype(np.float32, copy=False), input_min, input_max


def float32_to_uint16(image_f32: np.ndarray, max_val: int = 65535) -> np.ndarray:
    """Convert normalized float32 [0, 1] back to lossless uint16."""
    clipped = np.clip(image_f32, 0.0, 1.0)
    return np.rint(clipped * float(max_val)).astype(np.uint16)


def uint16_to_display_uint8(
    image_u16: np.ndarray,
    low_percentile: float = 0.5,
    high_percentile: float = 99.5,
) -> np.ndarray:
    """Tone-map a 16-bit image to 8-bit strictly for browser/UI visualization."""
    if image_u16.size == 0:
        return image_u16.astype(np.uint8)
    lo, hi = np.percentile(image_u16, (low_percentile, high_percentile))
    if hi <= lo:
        return np.clip(image_u16 >> 8, 0, 255).astype(np.uint8)
    scaled = (image_u16.astype(np.float32) - float(lo)) * (255.0 / float(hi - lo))
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def build_bit_depth_audit(
    raw: np.ndarray,
    metadata: FrameMetadata,
    processed_f32: np.ndarray,
    exported_u16: np.ndarray,
) -> BitDepthAudit:
    """Audit intensity ranges and dtype integrity across input, compute, and export stages."""
    return BitDepthAudit(
        source_dtype=str(raw.dtype),
        source_bit_depth=metadata.source_bit_depth,
        bits_stored=metadata.source_bit_depth,
        input_min=float(np.min(raw)),
        input_max=float(np.max(raw)),
        processed_dtype=str(processed_f32.dtype),
        processed_min=float(np.min(processed_f32)),
        processed_max=float(np.max(processed_f32)),
        export_dtype=str(exported_u16.dtype),
        export_min=int(np.min(exported_u16)),
        export_max=int(np.max(exported_u16)),
        preserved_16bit=(exported_u16.dtype == np.uint16),
    )
