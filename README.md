# AI-Powered Cardiology Coronary Artery Image Enhancement System

> **Disclaimer:** This is a medical image-processing research and demonstration project, **not** a clinically validated diagnostic system.

## Overview

Real-time, 16-bit-capable image-processing and deep-learning pipeline for X-ray coronary angiography and cine sequences, designed to enhance contrast-filled coronary arteries while suppressing ribs, spine, lung clutter, and background quantum noise without hallucinating artificial vessels.

## Project Phases (Completed)

- [x] **Phase 1:** Requirement analysis, hardware/environment feasibility study, and technical architecture
- [x] **Phase 2:** Public dataset, pretrained model, and licensing audit ([DATASETS_AND_LICENSES.md](docs/DATASETS_AND_LICENSES.md), [MODEL_SELECTION_RESEARCH.md](docs/MODEL_SELECTION_RESEARCH.md))
- [x] **Phase 3:** Modular project structure, shared contracts, YAML configuration, and verified dependencies
- [x] **Phase 4:** Classical image-processing baseline (bilateral/guided denoising, morphological BG suppression, 16-bit CLAHE, fast Hessian/Frangi — [CLASSICAL_BASELINE.md](docs/CLASSICAL_BASELINE.md))
- [x] **Phase 5:** Pre-Trained (PT) model — MobileNetV3-Small U-Net, ONNX export, inference pipeline, ARCADE dataset loader
- [x] **Phase 6:** From-Scratch (FS) model — TinyRAUNet (Kaiming init, ~0.55M params), ONNX export, training script
- [x] **Phase 7:** Full 16-bit & multi-frame DICOM cine support (`src/io_16bit/`)
- [x] **Phase 8:** FastAPI backend (`backend/`) & React.js 3-panel visualization frontend (`frontend/`)
- [x] **Phase 9:** Comprehensive unit, integration, and edge-case test suite (`tests/`)
- [x] **Phase 10:** Latency optimization & empirical verification ($\le 36\text{ ms}$ / $\ge 27.78\text{ FPS}$)
- [x] **Phase 11:** Quantitative & qualitative PT vs. FS vs. Classical evaluation
- [x] **Phase 12:** Final documentation and GitHub-ready release

## Project Structure

```text
configs/          YAML pipeline and benchmark configurations
docs/             Architecture, dataset/license audit, model research, limitations
src/
  io_16bit/       16-bit PNG/TIFF/DICOM & multi-frame cine I/O
  preprocessing/  float32 normalization & photometric correction
  classical/      Classical denoising, BG suppression, CLAHE, Frangi/Hessian
  models/         Common losses/fusion, Pre-Trained (PT), From-Scratch (FS)
  pipeline/       Data contracts, interfaces, config loader, orchestrator
  datasets/       Dataset loaders & patient-level split verification
  evaluation/     PSNR, SSIM, CNR, Dice, IoU, clDice
  benchmarking/   Latency percentiles, FPS, CPU/RAM/GPU telemetry
backend/          FastAPI service (/api/v1/health, /api/v1/analyze-coronary)
frontend/         React.js 3-panel visualization UI (Raw / Processed / Enhanced)
scripts/          Training, dataset download, ONNX export, evaluation, benchmarking
tests/            Pytest verification suite
weights/          Trained .pt and .onnx artifacts
```

## Setup & Installation

### 1. Python Backend & Pipeline (Python 3.14+)
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. React Frontend
```bash
cd frontend
npm install
npm run build
```

## Usage

### Run Tests
```bash
pytest -v
```

### Run Latency Benchmark & Quality Evaluation
```bash
python scripts/benchmark_and_evaluate.py
```
Results are saved to `outputs/benchmark_results.json`.

### Start Backend & Frontend
```bash
# Terminal 1: FastAPI backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2: React frontend dev server
cd frontend && npm run dev
```

## Dataset & Model Information

- **Datasets:** Supports 16-bit grayscale PNG/TIFF, single/multi-frame DICOM (`.dcm`) cine sequences, ARCADE coronary angiography dataset, and synthetic 16-bit coronary angiograms for deterministic benchmarking.
- **Classical Pipeline:** Background estimation & subtraction (rib/spine/lung suppression), denoising, and 16-bit CLAHE contrast enhancement.
- **Pre-Trained (PT) Model:** MobileNetV3-Small U-Net (`weights/pt_coronary_best.pt`).
- **From-Scratch (FS) Model:** TinyRAUNet (`~0.55M` parameters, Kaiming initialization).

## Performance & Latency Results

Measured on **Windows 11 (`Intel64 Family 6 Model 126 Stepping 5`, 4 CPU cores, Python 3.14.3, CPU-only)** at `512x512` 16-bit resolution (`outputs/benchmark_results.json`):

| Pipeline | Avg Latency (ms) | Min (ms) | Max (ms) | FPS | Meets $\le 36\text{ ms}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Classical (16-bit)** | **16.528** | 11.162 | 51.768 | **60.50** | **Yes** |

- **Contrast-to-Noise Ratio (CNR):** Improved from `2.032` (raw 16-bit input) to `3.598` (classical enhanced).
