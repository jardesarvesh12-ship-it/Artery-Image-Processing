"""16-bit grayscale image and multi-frame DICOM cine loader."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import cv2
import numpy as np


@dataclass
class LoadedImage16Bit:
    """Container for a loaded 16-bit grayscale image or multi-frame cine."""

    frames: np.ndarray  # Shape: (N, H, W), dtype: uint16
    bit_depth: int = 16
    photometric_interpretation: str = "MONOCHROME2"
    fps: float = 15.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_cine(self) -> bool:
        return self.frames.shape[0] > 1

    @property
    def num_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def single_frame(self) -> np.ndarray:
        """Return first frame as (H, W) uint16."""
        return self.frames[0]


def _to_uint16(arr: np.ndarray, bit_depth: int | None = None) -> np.ndarray:
    """Convert an integer or float array to uint16 preserving full dynamic range."""
    if arr.dtype == np.uint16:
        if bit_depth is not None and 8 < bit_depth < 16:
            shift = 16 - bit_depth
            return (arr << shift).astype(np.uint16)
        return arr
    if arr.dtype == np.uint8:
        return (arr.astype(np.uint16) * 257).astype(np.uint16)
    if np.issubdtype(arr.dtype, np.signedinteger):
        arr_f = arr.astype(np.float32)
        min_v, max_v = float(arr_f.min()), float(arr_f.max())
        if max_v > min_v:
            norm = (arr_f - min_v) / (max_v - min_v)
        else:
            norm = np.zeros_like(arr_f)
        return np.clip(np.round(norm * 65535.0), 0, 65535).astype(np.uint16)
    if np.issubdtype(arr.dtype, np.floating):
        max_v = float(arr.max()) if arr.size else 1.0
        scale = 65535.0 if max_v <= 1.0 + 1e-6 else 1.0
        return np.clip(np.round(arr * scale), 0, 65535).astype(np.uint16)
    return arr.astype(np.uint16)


def _ensure_grayscale(arr: np.ndarray) -> np.ndarray:
    """Convert (H, W, C) to (H, W) grayscale if needed."""
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        if arr.dtype == np.uint16:
            # Luminance weighting in float32 to preserve 16-bit precision
            b, g, r = arr[..., 0], arr[..., 1], arr[..., 2]
            gray = 0.114 * b + 0.587 * g + 0.299 * r
            return np.clip(np.round(gray), 0, 65535).astype(np.uint16)
        return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return arr


def load_dicom_16bit(source: Union[str, Path, bytes]) -> LoadedImage16Bit:
    """Load a single-frame or multi-frame DICOM angiography/cine file."""
    import pydicom

    if isinstance(source, (str, Path)):
        ds = pydicom.dcmread(str(source))
    else:
        ds = pydicom.dcmread(io.BytesIO(source))

    pixels = ds.pixel_array
    bits_stored = int(getattr(ds, "BitsStored", 16))
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    if slope != 1.0 or intercept != 0.0:
        pixels = pixels.astype(np.float32) * slope + intercept

    # Normalize shape to (N, H, W)
    if pixels.ndim == 2:
        pixels = pixels[np.newaxis, ...]
    elif pixels.ndim == 4:
        # (N, H, W, C) -> (N, H, W)
        pixels = np.stack([_ensure_grayscale(f) for f in pixels], axis=0)
    elif pixels.ndim == 3 and pixels.shape[2] in (3, 4) and not hasattr(ds, "NumberOfFrames"):
        pixels = _ensure_grayscale(pixels)[np.newaxis, ...]

    frames_u16 = np.stack([_to_uint16(f, bit_depth=bits_stored) for f in pixels], axis=0)

    if photometric == "MONOCHROME1":
        frames_u16 = (65535 - frames_u16).astype(np.uint16)

    fps = 15.0
    if hasattr(ds, "RecommendedDisplayFrameRate"):
        fps = float(ds.RecommendedDisplayFrameRate)
    elif hasattr(ds, "FrameTime") and float(ds.FrameTime) > 0:
        fps = 1000.0 / float(ds.FrameTime)

    metadata = {
        "modality": str(getattr(ds, "Modality", "XA")),
        "rows": int(getattr(ds, "Rows", frames_u16.shape[1])),
        "columns": int(getattr(ds, "Columns", frames_u16.shape[2])),
        "bits_stored": bits_stored,
        "photometric_interpretation": photometric,
    }
    return LoadedImage16Bit(
        frames=frames_u16,
        bit_depth=bits_stored,
        photometric_interpretation=photometric,
        fps=fps,
        metadata=metadata,
    )


def load_image_16bit(source: Union[str, Path, bytes], filename: str = "") -> LoadedImage16Bit:
    """Load a 16-bit (or 8-bit) PNG, TIFF, JPEG, BMP, or DICOM file."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix in (".dcm", ".dicom"):
            return load_dicom_16bit(path)
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"Failed to read image from {path}")
    else:
        suffix = Path(filename).suffix.lower() if filename else ""
        if suffix in (".dcm", ".dicom") or (len(source) > 132 and source[128:132] == b"DICM"):
            return load_dicom_16bit(source)
        buf = np.frombuffer(source, dtype=np.uint8)
        raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError("Failed to decode image bytes")

    bit_depth = 16 if raw.dtype == np.uint16 else 8
    gray = _ensure_grayscale(raw)
    u16 = _to_uint16(gray)
    return LoadedImage16Bit(
        frames=u16[np.newaxis, ...],
        bit_depth=bit_depth,
        photometric_interpretation="MONOCHROME2",
        fps=15.0,
        metadata={"rows": int(u16.shape[0]), "columns": int(u16.shape[1]), "bit_depth": bit_depth},
    )
