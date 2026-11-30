"""Phase 4 verification tests for 16-bit preprocessing and classical enhancement baseline."""

import numpy as np

from src.classical import (
    ClassicalAngiographyEnhancer,
    adaptive_vessel_threshold,
    apply_clahe_16bit,
    denoise_frame,
    fast_hessian_frangi_2d,
    suppress_anatomical_background,
)
from src.datasets.synthetic_phantom import generate_coronary_phantom_16bit
from src.pipeline.contracts import FrameMetadata, ModelBackend
from src.preprocessing import normalize_frame_to_float32


def test_16bit_normalization_and_monochrome1_inversion() -> None:
    arr = np.array([[0, 2048], [4095, 1024]], dtype=np.uint16)
    m2 = FrameMetadata(
        source_path=None,
        format_name="DICOM",
        height=2,
        width=2,
        source_bit_depth=12,
        source_dtype="uint16",
        photometric_interpretation="MONOCHROME2",
    )
    m1 = FrameMetadata(
        source_path=None,
        format_name="DICOM",
        height=2,
        width=2,
        source_bit_depth=12,
        source_dtype="uint16",
        photometric_interpretation="MONOCHROME1",
    )
    n2, lo, hi = normalize_frame_to_float32(arr, m2)
    n1, _, _ = normalize_frame_to_float32(arr, m1)

    assert lo == 0.0 and hi == 4095.0
    assert n2.dtype == np.float32
    assert np.allclose(n1, 1.0 - n2, atol=1e-5)


def test_classical_operators_preserve_shapes_and_ranges() -> None:
    phantom = generate_coronary_phantom_16bit(height=256, width=256, seed=7)
    meta = FrameMetadata(
        source_path=None,
        format_name="SYNTH16",
        height=256,
        width=256,
        source_bit_depth=16,
        source_dtype="uint16",
    )
    norm, _, _ = normalize_frame_to_float32(phantom.raw_noisy_16bit, meta)

    for method in ("gaussian", "bilateral", "guided"):
        denoised = denoise_frame(norm, method=method)
        assert denoised.shape == (256, 256)
        assert denoised.dtype == np.float32
        assert 0.0 <= float(denoised.min()) <= float(denoised.max()) <= 1.0

    bg_suppressed, bg_est, blackhat = suppress_anatomical_background(norm, kernel_size=25)
    assert bg_suppressed.shape == bg_est.shape == blackhat.shape == (256, 256)
    assert float(np.std(bg_suppressed[phantom.vessel_mask == 0])) < float(np.std(norm[phantom.vessel_mask == 0]))

    clahe = apply_clahe_16bit(bg_suppressed)
    assert clahe.shape == (256, 256) and clahe.dtype == np.float32

    vesselness = fast_hessian_frangi_2d(bg_suppressed, sigmas=(1.0, 2.0))
    adapt = adaptive_vessel_threshold(bg_suppressed)
    assert float(vesselness[phantom.vessel_mask > 0].mean()) > float(vesselness[phantom.vessel_mask == 0].mean())
    assert adapt.shape == (256, 256)


def test_classical_enhancer_improves_cnr_and_avoids_hallucination() -> None:
    phantom = generate_coronary_phantom_16bit(height=256, width=256, seed=11, noise_sigma=0.025)
    meta = FrameMetadata(
        source_path=None,
        format_name="SYNTH16",
        height=256,
        width=256,
        source_bit_depth=16,
        source_dtype="uint16",
    )
    enhancer = ClassicalAngiographyEnhancer(denoise_method="bilateral")
    result = enhancer.enhance_frame(phantom.raw_noisy_16bit, meta)
    result.validate_shapes_and_dtypes()

    assert result.backend == ModelBackend.CLASSICAL
    assert result.bit_depth_audit.preserved_16bit is True
    assert result.vessel_attention_map is not None

    raw_f = result.raw_16bit.astype(np.float32) / 65535.0
    enh_f = result.enhanced_16bit.astype(np.float32) / 65535.0
    m = phantom.vessel_mask > 0
    raw_cnr = abs(float(raw_f[~m].mean() - raw_f[m].mean())) / float(raw_f[~m].std())
    enh_cnr = abs(float(enh_f[~m].mean() - enh_f[m].mean())) / float(enh_f[~m].std())
    assert enh_cnr > raw_cnr

    # Anti-hallucination check: flat image with tiny noise should not produce large artificial vessels
    rng = np.random.default_rng(123)
    flat_noisy = np.rint(np.clip(0.75 + rng.normal(0.0, 0.01, (128, 128)), 0.0, 1.0) * 65535.0).astype(np.uint16)
    flat_meta = FrameMetadata(
        source_path=None,
        format_name="SYNTH16",
        height=128,
        width=128,
        source_bit_depth=16,
        source_dtype="uint16",
    )
    flat_res = enhancer.enhance_frame(flat_noisy, flat_meta)
    diff = np.abs(flat_res.enhanced_16bit.astype(np.float32) - flat_res.processed_16bit.astype(np.float32)) / 65535.0
    assert float(diff.mean()) < 0.03
