"""16-bit grayscale image exporter (PNG / TIFF)."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np


def to_uint16(image: np.ndarray) -> np.ndarray:
    """Convert a float32 [0, 1] or uint8/uint16 image to uint16."""
    if image.dtype == np.uint16:
        return image
    if image.dtype == np.uint8:
        return (image.astype(np.uint16) * 257).astype(np.uint16)
    arr = np.clip(image.astype(np.float32), 0.0, 1.0)
    return np.round(arr * 65535.0).astype(np.uint16)


def save_image_16bit(image: np.ndarray, path: Union[str, Path]) -> Path:
    """Save a 2D grayscale image as 16-bit PNG or TIFF."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    u16 = to_uint16(image)
    if u16.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {u16.shape}")
    ok = cv2.imwrite(str(out_path), u16)
    if not ok:
        raise IOError(f"Failed to write 16-bit image to {out_path}")
    return out_path
