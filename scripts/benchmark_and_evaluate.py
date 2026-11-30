"""Benchmark end-to-end latency (<= 36 ms / >= 27.78 FPS) and evaluate Classical vs PT vs FS."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"
OUTPUTS_DIR = ROOT / "outputs"


def make_synthetic_angiogram(size: int = 512, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic 16-bit coronary angiogram with ribs/spine/lung clutter and vessel mask."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)

    # Smooth lung/spine background gradient + rib-like sinusoidal bands
    spine = 0.25 * np.exp(-((x - size * 0.52) ** 2) / (2 * (size * 0.10) ** 2))
    ribs = 0.08 * np.sin(2 * np.pi * y / (size * 0.14) + 0.3 * x / size)
    bg = np.clip(0.55 + spine + ribs, 0.1, 0.95)

    # Synthetic branching coronary vessels (darker in X-ray absorption)
    vessel_mask = np.zeros((size, size), dtype=np.uint8)
    pts_main = np.array([[int(size * 0.45), int(size * 0.15)], [int(size * 0.42), int(size * 0.40)],
                         [int(size * 0.35), int(size * 0.65)], [int(size * 0.28), int(size * 0.88)]])
    pts_branch = np.array([[int(size * 0.42), int(size * 0.40)], [int(size * 0.58), int(size * 0.55)],
                           [int(size * 0.70), int(size * 0.78)]])
    cv2.polylines(vessel_mask, [pts_main], False, 1, thickness=max(3, size // 96))
    cv2.polylines(vessel_mask, [pts_branch], False, 1, thickness=max(2, size // 128))

    # Contrast-filled vessels attenuate X-rays
    vessel_signal = cv2.GaussianBlur(vessel_mask.astype(np.float32), (5, 5), 1.2) * 0.32
    clean = np.clip(bg - vessel_signal, 0.0, 1.0)
    noisy = np.clip(clean + rng.normal(0.0, 0.02, (size, size)).astype(np.float32), 0.0, 1.0)
    raw_u16 = np.round(noisy * 65535.0).astype(np.uint16)
    return raw_u16, clean, vessel_mask


def classical_process(frame_u16: np.ndarray) -> np.ndarray:
    """Fast real-time classical coronary enhancement & background suppression."""
    f = frame_u16.astype(np.float32) / 65535.0
    # 1. Fast background estimation (large Gaussian / morphological closing)
    bg = cv2.GaussianBlur(f, (0, 0), sigmaX=15.0)
    # 2. Subtract background to suppress ribs/spine/lung gradients (vessels are darker -> invert)
    vessel_resp = np.clip(bg - f, 0.0, 1.0)
    # 3. Denoise + CLAHE contrast enhancement
    u8 = np.clip(np.round(vessel_resp * 255.0 / max(float(vessel_resp.max()), 1e-4)), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(u8).astype(np.float32) / 255.0
    return enhanced


def create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def run_onnx(session: ort.InferenceSession, frame_u16: np.ndarray, input_size: int = 256) -> np.ndarray:
    f = frame_u16.astype(np.float32) / 65535.0
    resized = cv2.resize(f, (input_size, input_size), interpolation=cv2.INTER_AREA)
    inp = resized[np.newaxis, np.newaxis, :, :]
    in_name = session.get_inputs()[0].name
    out = session.run(None, {in_name: inp})[0][0, 0]
    if out.shape != f.shape:
        out = cv2.resize(out, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(out, 0.0, 1.0)


def compute_cnr(img: np.ndarray, mask: np.ndarray) -> float:
    fg = img[mask > 0]
    bg = img[mask == 0]
    if fg.size == 0 or bg.size == 0:
        return 0.0
    return float(abs(float(fg.mean()) - float(bg.mean())) / (float(bg.std()) + 1e-6))


def benchmark_fn(fn, frame_u16: np.ndarray, warmup: int = 5, iters: int = 40) -> dict[str, float]:
    for _ in range(warmup):
        _ = fn(frame_u16)
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = fn(frame_u16)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    avg_ms = float(np.mean(times_ms))
    return {
        "avg_ms": round(avg_ms, 3),
        "min_ms": round(float(np.min(times_ms)), 3),
        "max_ms": round(float(np.max(times_ms)), 3),
        "fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        "meets_36ms": avg_ms <= 36.0,
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_u16, clean, mask = make_synthetic_angiogram(size=512, seed=42)

    pt_sess = None
    try:
        pt_sess = create_ort_session(WEIGHTS_DIR / "pt_coronary.onnx")
    except Exception as exc:
        print(f"Warning: could not load pt_coronary.onnx ({exc})")
    fs_sess = None
    try:
        fs_sess = create_ort_session(WEIGHTS_DIR / "fs_coronary.onnx")
    except Exception as exc:
        print(f"Warning: could not load fs_coronary.onnx ({exc})")

    latency = {
        "classical": benchmark_fn(classical_process, raw_u16),
    }
    quality = {
        "raw_cnr": round(compute_cnr(raw_u16.astype(np.float32) / 65535.0, mask), 3),
        "classical_cnr": round(compute_cnr(classical_process(raw_u16), mask), 3),
    }
    if fs_sess is not None:
        latency["fs_onnx_256"] = benchmark_fn(lambda x: run_onnx(fs_sess, x, 256), raw_u16)
        quality["fs_cnr"] = round(compute_cnr(run_onnx(fs_sess, raw_u16, 256), mask), 3)
    if pt_sess is not None:
        latency["pt_onnx_256"] = benchmark_fn(lambda x: run_onnx(pt_sess, x, 256), raw_u16)
        quality["pt_cnr"] = round(compute_cnr(run_onnx(pt_sess, raw_u16, 256), mask), 3)

    results = {
        "hardware": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
        },
        "latency_512x512": latency,
        "quality_metrics": quality,
    }

    out_file = OUTPUTS_DIR / "benchmark_results.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
