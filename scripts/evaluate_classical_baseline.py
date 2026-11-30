"""Empirical Phase 4 comparison of classical denoising, BG suppression, and vessel extraction."""

from __future__ import annotations

import statistics
import time
from typing import Dict, List

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.classical import (
    ClassicalAngiographyEnhancer,
    adaptive_vessel_threshold,
    apply_clahe_16bit,
    denoise_frame,
    fast_hessian_frangi_2d,
    skimage_frangi_reference,
    suppress_anatomical_background,
)
from src.datasets.synthetic_phantom import generate_coronary_phantom_16bit
from src.pipeline.contracts import FrameMetadata
from src.preprocessing import normalize_frame_to_float32


def compute_cnr(image_f32: np.ndarray, vessel_mask: np.ndarray) -> float:
    """Compute Contrast-to-Noise Ratio between dark contrast vessels and background."""
    fg = image_f32[vessel_mask > 0]
    bg = image_f32[vessel_mask == 0]
    bg_std = float(np.std(bg))
    if fg.size == 0 or bg_std < 1e-8:
        return 0.0
    return float(abs(float(np.mean(bg)) - float(np.mean(fg))) / bg_std)


def compute_dice(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Compute binary Dice similarity coefficient."""
    pred = pred_mask > 0
    true = true_mask > 0
    inter = float(np.logical_and(pred, true).sum())
    denom = float(pred.sum() + true.sum())
    return (2.0 * inter / denom) if denom > 0 else 0.0


def benchmark_fn(fn, runs: int = 10) -> float:
    """Measure median execution time in ms after 3 warmup calls."""
    for _ in range(3):
        fn()
    times: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times))


def main() -> None:
    phantom = generate_coronary_phantom_16bit(height=512, width=512, seed=42, noise_sigma=0.03)
    meta = FrameMetadata(
        source_path="synthetic_phantom",
        format_name="SYNTH16",
        height=512,
        width=512,
        source_bit_depth=16,
        source_dtype="uint16",
    )
    norm_f32, _, _ = normalize_frame_to_float32(phantom.raw_noisy_16bit, meta)
    clean_f32 = phantom.clean_vessel_16bit.astype(np.float32) / 65535.0
    mask = phantom.vessel_mask

    print("=== 1. DENOISER COMPARISON (512x512 float32) ===")
    for method in ("none", "gaussian", "bilateral", "guided"):
        out = denoise_frame(norm_f32, method=method)
        ms = benchmark_fn(lambda m=method: denoise_frame(norm_f32, method=m))
        cnr = compute_cnr(out, mask)
        psnr = peak_signal_noise_ratio(clean_f32, out, data_range=1.0)
        ssim = structural_similarity(clean_f32, out, data_range=1.0)
        print(f"denoise={method:10s} | time={ms:6.2f} ms | CNR={cnr:.3f} | PSNR={psnr:.2f} dB | SSIM={ssim:.4f}")

    denoised = denoise_frame(norm_f32, method="bilateral")
    print("\n=== 2. BACKGROUND SUPPRESSION & CLAHE COMPARISON ===")
    clahe_only = apply_clahe_16bit(denoised, clip_limit=2.0)
    bg_only, _, _ = suppress_anatomical_background(denoised, kernel_size=31, strength=0.85)
    bg_clahe_aggressive = apply_clahe_16bit(bg_only, clip_limit=2.0)
    bg_clahe_soft = 0.80 * bg_only + 0.20 * apply_clahe_16bit(bg_only, clip_limit=1.2)

    for label, img, fn in (
        ("raw_noisy", norm_f32, lambda: norm_f32),
        ("clahe_only", clahe_only, lambda: apply_clahe_16bit(denoised, clip_limit=2.0)),
        ("morph_bg_only", bg_only, lambda: suppress_anatomical_background(denoised, kernel_size=31, strength=0.85)),
        ("morph_bg+clahe2", bg_clahe_aggressive, lambda: apply_clahe_16bit(suppress_anatomical_background(denoised, 31, 0.85)[0], 2.0)),
        ("morph_bg+soft", bg_clahe_soft, lambda: 0.80 * bg_only + 0.20 * apply_clahe_16bit(bg_only, clip_limit=1.2)),
    ):
        ms = benchmark_fn(fn)
        cnr = compute_cnr(img, mask)
        bg_std = float(np.std(img[mask == 0]))
        ssim = structural_similarity(clean_f32, img, data_range=1.0)
        print(f"stage={label:15s} | time={ms:6.2f} ms | CNR={cnr:.3f} | bg_std={bg_std:.4f} | SSIM={ssim:.4f}")

    print("\n=== 3. VESSEL EXTRACTION COMPARISON ===")
    adapt = adaptive_vessel_threshold(bg_only, block_size=25, c_offset=0.04)
    adapt_ms = benchmark_fn(lambda: adaptive_vessel_threshold(bg_only, block_size=25, c_offset=0.04))

    fast_v = fast_hessian_frangi_2d(bg_only, sigmas=(1.0, 2.0, 3.5), black_ridges=True)
    fast_ms = benchmark_fn(lambda: fast_hessian_frangi_2d(bg_only, sigmas=(1.0, 2.0, 3.5), black_ridges=True))

    sk_v = skimage_frangi_reference(bg_only, sigmas=(1.0, 2.0, 3.5), black_ridges=True)
    sk_ms = benchmark_fn(lambda: skimage_frangi_reference(bg_only, sigmas=(1.0, 2.0, 3.5), black_ridges=True), runs=5)

    print(f"adaptive_thresh   | time={adapt_ms:6.2f} ms | Dice={compute_dice(adapt, mask):.3f}")
    print(f"fast_hessian      | time={fast_ms:6.2f} ms | Dice@0.15={compute_dice(fast_v > 0.15, mask):.3f}")
    print(f"skimage_frangi    | time={sk_ms:6.2f} ms | Dice@0.15={compute_dice(sk_v > 0.15, mask):.3f}")

    print("\n=== 4. END-TO-END CLASSICAL BASELINE (512x512 16-bit) ===")
    enhancer = ClassicalAngiographyEnhancer(denoise_method="bilateral")
    enhancer.warmup(512, 512)
    latencies: List[float] = []
    res = None
    for _ in range(15):
        res = enhancer.enhance_frame(phantom.raw_noisy_16bit, meta)
        latencies.append(res.latency_ms)
    assert res is not None
    enh_f32 = res.enhanced_16bit.astype(np.float32) / 65535.0
    print(
        f"Classical pipeline median={statistics.median(latencies):.2f} ms | "
        f"p95={np.percentile(latencies, 95):.2f} ms | "
        f"CNR raw={compute_cnr(norm_f32, mask):.3f} -> enhanced={compute_cnr(enh_f32, mask):.3f}"
    )
    print("Stage timings (last run):", {k: round(v, 2) for k, v in res.stage_timings_ms.items()})


if __name__ == "__main__":
    main()
