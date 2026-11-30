"""Shared data contracts for 16-bit angiography processing, inference, and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class ModelBackend(str, Enum):
    """Supported enhancement backends in the modular pipeline."""

    CLASSICAL = "classical"
    PRETRAINED = "pretrained"
    FROM_SCRATCH = "from_scratch"


@dataclass(frozen=True)
class BitDepthAudit:
    """Tracks intensity range and bit-depth integrity across pipeline stages."""

    source_dtype: str
    source_bit_depth: int
    bits_stored: Optional[int]
    input_min: float
    input_max: float
    processed_dtype: str
    processed_min: float
    processed_max: float
    export_dtype: str
    export_min: int
    export_max: int
    preserved_16bit: bool


@dataclass(frozen=True)
class FrameMetadata:
    """Metadata preserved for each loaded angiography frame or DICOM cine slice."""

    source_path: Optional[str]
    format_name: str
    height: int
    width: int
    source_bit_depth: int
    source_dtype: str
    photometric_interpretation: str = "MONOCHROME2"
    rescale_slope: float = 1.0
    rescale_intercept: float = 0.0
    frame_index: int = 0
    total_frames: int = 1
    fps_nominal: Optional[float] = None
    patient_id_hash: Optional[str] = None
    dicom_tags: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Complete output of processing one angiography frame."""

    backend: ModelBackend
    metadata: FrameMetadata
    raw_16bit: np.ndarray
    processed_16bit: np.ndarray
    enhanced_16bit: np.ndarray
    vessel_attention_map: Optional[np.ndarray]
    bit_depth_audit: BitDepthAudit
    latency_ms: float
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def validate_shapes_and_dtypes(self) -> None:
        """Ensure 16-bit grayscale integrity across all three image panels."""
        expected_shape = (self.metadata.height, self.metadata.width)
        for name, arr in (
            ("raw_16bit", self.raw_16bit),
            ("processed_16bit", self.processed_16bit),
            ("enhanced_16bit", self.enhanced_16bit),
        ):
            if arr.ndim != 2:
                raise ValueError(f"{name} must be 2D grayscale, got shape {arr.shape}")
            if arr.shape != expected_shape:
                raise ValueError(f"{name} shape {arr.shape} != expected {expected_shape}")
            if arr.dtype != np.uint16:
                raise TypeError(f"{name} must have dtype uint16, got {arr.dtype}")


@dataclass
class CineSequenceResult:
    """Aggregated output for a multi-frame coronary cine sequence."""

    backend: ModelBackend
    frame_results: List[PipelineResult]
    total_frames: int
    total_latency_ms: float
    mean_latency_ms: float
    p95_latency_ms: float
    effective_fps: float
    resolution: Tuple[int, int]


@dataclass(frozen=True)
class BenchmarkReport:
    """Hardware-verified latency and throughput report."""

    backend: str
    runtime_provider: str
    resolution: Tuple[int, int]
    bit_depth: int
    warmup_runs: int
    measured_runs: int
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    fps: float
    meets_36ms_target: bool
    cpu_percent: Optional[float]
    memory_rss_mb: Optional[float]
    gpu_info: Optional[str]
    hardware_summary: Dict[str, Any] = field(default_factory=dict)
