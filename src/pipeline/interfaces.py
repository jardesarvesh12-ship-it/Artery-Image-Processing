"""Abstract interfaces separating I/O, preprocessing, enhancement models, and evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .contracts import FrameMetadata, ModelBackend, PipelineResult


class ImageLoader(ABC):
    """Loads single 16-bit frames or multi-frame DICOM/cine sequences without bit-depth loss."""

    @abstractmethod
    def load_frame(self, path: Path, frame_index: int = 0) -> Tuple[np.ndarray, FrameMetadata]:
        """Return (uint16_2d_array, FrameMetadata)."""

    @abstractmethod
    def load_cine(self, path: Path) -> Tuple[np.ndarray, List[FrameMetadata]]:
        """Return (uint16_3d_array_T_H_W, list_of_FrameMetadata)."""


class FrameEnhancer(ABC):
    """Common contract for Classical, Pre-Trained (PT), and From-Scratch (FS) enhancers."""

    backend: ModelBackend

    @abstractmethod
    def warmup(self, height: int = 512, width: int = 512) -> None:
        """Warm up runtime buffers / execution graph before latency benchmarking."""

    @abstractmethod
    def enhance_frame(
        self,
        raw_16bit: np.ndarray,
        metadata: FrameMetadata,
    ) -> PipelineResult:
        """Process a single 16-bit grayscale frame end-to-end (batch size = 1)."""


class EvaluationSuite(ABC):
    """Contract for reproducible quantitative comparison across Classical, PT, and FS models."""

    @abstractmethod
    def evaluate_frame(
        self,
        raw_16bit: np.ndarray,
        enhanced_16bit: np.ndarray,
        vessel_mask: Optional[np.ndarray] = None,
        clean_reference_16bit: Optional[np.ndarray] = None,
    ) -> Dict[str, Optional[float]]:
        """Compute applicable reference and no-reference coronary image quality metrics."""
