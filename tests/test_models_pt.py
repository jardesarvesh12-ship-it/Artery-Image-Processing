"""Phase 5 tests for the Pre-Trained (PT) MobileNetV3-Small model and inference pipeline."""

from pathlib import Path

import numpy as np
import torch

from scripts.train_pt import export_model_to_onnx
from src.datasets.synthetic_phantom import generate_coronary_phantom_16bit
from src.models.common.losses import VesselSegmentationLoss
from src.models.pretrained import MobileNetV3CoronaryUNet, PretrainedCoronaryEnhancer
from src.pipeline.contracts import FrameMetadata, ModelBackend


def test_pt_model_forward_and_onnx_parity(tmp_path: Path) -> None:
    model = MobileNetV3CoronaryUNet(pretrained=False)
    model.eval()
    x = torch.rand(1, 3, 256, 256, dtype=torch.float32)
    with torch.inference_mode():
        y = model(x)
    assert y.shape == (1, 1, 256, 256)

    loss_fn = VesselSegmentationLoss()
    target = (torch.rand(1, 1, 256, 256) > 0.9).float()
    loss = loss_fn(y, target)
    assert float(loss.item()) > 0.0

    onnx_path = tmp_path / "pt_test.onnx"
    max_diff = export_model_to_onnx(model, onnx_path=onnx_path, image_size=256)
    assert onnx_path.exists()
    assert max_diff < 1e-4

    enhancer = PretrainedCoronaryEnhancer(weights_path=None, onnx_path=onnx_path, use_onnx=True)
    assert enhancer.runtime_provider == "ONNXRuntime-CPU"
    phantom = generate_coronary_phantom_16bit(height=256, width=256, seed=3)
    meta = FrameMetadata(
        source_path=None,
        format_name="SYNTH16",
        height=256,
        width=256,
        source_bit_depth=16,
        source_dtype="uint16",
    )
    result = enhancer.enhance_frame(phantom.raw_noisy_16bit, meta)
    result.validate_shapes_and_dtypes()
    assert result.backend == ModelBackend.PRETRAINED
    assert result.bit_depth_audit.preserved_16bit is True
    assert result.vessel_attention_map is not None
    assert 0.0 <= float(result.vessel_attention_map.min()) <= float(result.vessel_attention_map.max()) <= 1.0


def test_pt_enhancer_does_not_hallucinate_on_flat_frame(tmp_path: Path) -> None:
    model = MobileNetV3CoronaryUNet(pretrained=False)
    onnx_path = tmp_path / "pt_flat.onnx"
    export_model_to_onnx(model, onnx_path=onnx_path, image_size=128)
    enhancer = PretrainedCoronaryEnhancer(weights_path=None, onnx_path=onnx_path, use_onnx=True)

    rng = np.random.default_rng(9)
    flat_noisy = np.rint(np.clip(0.75 + rng.normal(0.0, 0.01, (128, 128)), 0.0, 1.0) * 65535.0).astype(np.uint16)
    meta = FrameMetadata(
        source_path=None,
        format_name="SYNTH16",
        height=128,
        width=128,
        source_bit_depth=16,
        source_dtype="uint16",
    )
    res = enhancer.enhance_frame(flat_noisy, meta)
    diff = np.abs(res.enhanced_16bit.astype(np.float32) - res.processed_16bit.astype(np.float32)) / 65535.0
    assert float(diff.mean()) < 0.03
