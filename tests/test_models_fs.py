"""Phase 6 tests for the From-Scratch (FS) TinyRAUNet model and inference pipeline."""

from pathlib import Path

import numpy as np
import torch

from scripts.train_fs import export_fs_to_onnx
from src.datasets.synthetic_phantom import generate_coronary_phantom_16bit
from src.models.common.losses import DiceLoss, FocalTverskyLoss, VesselSegmentationLoss
from src.models.from_scratch import FromScratchCoronaryEnhancer, TinyRAUNet
from src.pipeline.contracts import FrameMetadata, ModelBackend


def test_tinyaunet_architecture_and_kaiming_init() -> None:
    model = TinyRAUNet(in_channels=3, base_ch=16)
    param_count = sum(p.numel() for p in model.parameters())
    # Must be a compact model (<1.5M params)
    assert param_count < 1_500_000, f"Model too large: {param_count:,} params"
    model.eval()
    x = torch.rand(2, 3, 256, 256, dtype=torch.float32)
    with torch.inference_mode():
        y = model(x)
    assert y.shape == (2, 1, 256, 256)
    # Kaiming init: not all-zero or all-identical
    first_w = list(model.stem.children())[0].weight
    assert float(first_w.detach().std()) > 1e-4


def test_loss_functions_produce_valid_gradients() -> None:
    logits = torch.randn(2, 1, 64, 64, requires_grad=True)
    targets = (torch.rand(2, 1, 64, 64) > 0.9).float()
    for LossCls in (DiceLoss, FocalTverskyLoss, VesselSegmentationLoss):
        loss = LossCls()(logits, targets)
        assert float(loss.item()) > 0.0
        loss.backward(retain_graph=True)
        assert logits.grad is not None
        logits.grad = None


def test_fs_onnx_export_and_inference(tmp_path: Path) -> None:
    model = TinyRAUNet()
    onnx_path = tmp_path / "fs_test.onnx"
    max_diff = export_fs_to_onnx(model, onnx_path=onnx_path, image_size=256)
    assert onnx_path.exists()
    assert max_diff < 1e-4

    enhancer = FromScratchCoronaryEnhancer(weights_path=None, onnx_path=onnx_path, use_onnx=True)
    assert enhancer.runtime_provider == "ONNXRuntime-CPU"
    phantom = generate_coronary_phantom_16bit(height=256, width=256, seed=5)
    meta = FrameMetadata(
        source_path=None, format_name="SYNTH16",
        height=256, width=256, source_bit_depth=16, source_dtype="uint16",
    )
    result = enhancer.enhance_frame(phantom.raw_noisy_16bit, meta)
    result.validate_shapes_and_dtypes()
    assert result.backend == ModelBackend.FROM_SCRATCH
    assert result.bit_depth_audit.preserved_16bit is True
    assert result.vessel_attention_map is not None


def test_fs_does_not_hallucinate_on_flat_frame(tmp_path: Path) -> None:
    model = TinyRAUNet()
    onnx_path = tmp_path / "fs_flat.onnx"
    export_fs_to_onnx(model, onnx_path=onnx_path, image_size=128)
    enhancer = FromScratchCoronaryEnhancer(weights_path=None, onnx_path=onnx_path, use_onnx=True)
    rng = np.random.default_rng(55)
    flat = np.rint(np.clip(0.72 + rng.normal(0.0, 0.01, (128, 128)), 0.0, 1.0) * 65535.0).astype(np.uint16)
    meta = FrameMetadata(
        source_path=None, format_name="SYNTH16",
        height=128, width=128, source_bit_depth=16, source_dtype="uint16",
    )
    res = enhancer.enhance_frame(flat, meta)
    diff = np.abs(res.enhanced_16bit.astype(np.float32) - res.processed_16bit.astype(np.float32)) / 65535.0
    assert float(diff.mean()) < 0.03


def test_arcade_loader_with_real_data() -> None:
    from pathlib import Path
    from src.datasets.arcade_loader import ArcadeVesselDataset, audit_split_leakage, load_arcade_split
    arcade_root = Path("data/raw/arcade/arcade")
    if not arcade_root.exists():
        import pytest; pytest.skip("ARCADE dataset not available")
    train_s = load_arcade_split(arcade_root, "train", compute_hashes=False)
    val_s = load_arcade_split(arcade_root, "val", compute_hashes=False)
    test_s = load_arcade_split(arcade_root, "test", compute_hashes=False)
    assert len(train_s) == 1000
    assert len(val_s) == 200
    assert len(test_s) == 300
    # Quick dataloader test: load 2 samples at 128×128
    ds = ArcadeVesselDataset(train_s[:4], image_size=128, augment=False)
    cues, mask = ds[0]
    assert cues.shape == (3, 128, 128)
    assert mask.shape == (1, 128, 128)
    assert float(cues.min()) >= 0.0 and float(cues.max()) <= 1.0
    assert float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0
