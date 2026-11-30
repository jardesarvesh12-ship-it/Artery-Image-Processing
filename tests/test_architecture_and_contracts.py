"""Phase 3 tests: verify modular architecture, YAML configs, and 16-bit contracts."""

import numpy as np
import pytest

from src.pipeline import (
    BitDepthAudit,
    FrameMetadata,
    ModelBackend,
    PipelineResult,
    load_benchmark_config,
    load_pipeline_config,
)


def test_pipeline_and_benchmark_configs_load_cleanly() -> None:
    p_cfg = load_pipeline_config()
    b_cfg = load_benchmark_config()

    assert p_cfg["normalization"]["compute_dtype"] == "float32"
    assert p_cfg["image_io"]["preserve_16bit_export"] is True
    assert p_cfg["models"]["batch_size"] == 1
    assert b_cfg["latency_budget"]["max_frame_latency_ms"] == 36.0
    assert b_cfg["latency_budget"]["min_target_fps"] == pytest.approx(27.78)


def test_pipeline_result_validates_16bit_integrity() -> None:
    meta = FrameMetadata(
        source_path=None,
        format_name="DICOM",
        height=64,
        width=64,
        source_bit_depth=12,
        source_dtype="uint16",
    )
    audit = BitDepthAudit(
        source_dtype="uint16",
        source_bit_depth=12,
        bits_stored=12,
        input_min=0.0,
        input_max=4095.0,
        processed_dtype="float32",
        processed_min=0.0,
        processed_max=1.0,
        export_dtype="uint16",
        export_min=0,
        export_max=65535,
        preserved_16bit=True,
    )
    frame = np.zeros((64, 64), dtype=np.uint16)
    result = PipelineResult(
        backend=ModelBackend.CLASSICAL,
        metadata=meta,
        raw_16bit=frame,
        processed_16bit=frame.copy(),
        enhanced_16bit=frame.copy(),
        vessel_attention_map=np.zeros((64, 64), dtype=np.float32),
        bit_depth_audit=audit,
        latency_ms=1.25,
    )
    result.validate_shapes_and_dtypes()


def test_core_dependencies_importable() -> None:
    import cv2
    import fastapi
    import onnx
    import onnxruntime
    import pydicom
    import skimage
    import torch

    assert hasattr(torch, "onnx")
    assert cv2.__version__
    assert fastapi.__version__
    assert onnx.__version__
    assert onnxruntime.__version__
    assert pydicom.__version__
    assert skimage.__version__


def test_pipeline_result_rejects_8bit_downgrade() -> None:
    meta = FrameMetadata(
        source_path=None,
        format_name="PNG",
        height=32,
        width=32,
        source_bit_depth=16,
        source_dtype="uint16",
    )
    audit = BitDepthAudit(
        source_dtype="uint16",
        source_bit_depth=16,
        bits_stored=16,
        input_min=0.0,
        input_max=65535.0,
        processed_dtype="float32",
        processed_min=0.0,
        processed_max=1.0,
        export_dtype="uint8",
        export_min=0,
        export_max=255,
        preserved_16bit=False,
    )
    bad_8bit = np.zeros((32, 32), dtype=np.uint8)
    ok_16bit = np.zeros((32, 32), dtype=np.uint16)
    result = PipelineResult(
        backend=ModelBackend.PRETRAINED,
        metadata=meta,
        raw_16bit=ok_16bit,
        processed_16bit=bad_8bit,
        enhanced_16bit=ok_16bit,
        vessel_attention_map=None,
        bit_depth_audit=audit,
        latency_ms=2.0,
    )
    with pytest.raises(TypeError, match="uint16"):
        result.validate_shapes_and_dtypes()
