# System Architecture

## 1. Design Principles

1. **16-Bit Precision Preservation:** All frames enter as `uint16` (or promoted cleanly with explicit provenance if 8-bit) and run through `float32` normalized processing (`[0.0, 1.0]`). Lossless export preserves `uint16` without intermediate 8-bit quantization; 8-bit conversion is strictly confined to web-preview rendering.
2. **Anti-Hallucination Constraint:** Neither the classical baseline nor deep learning models (PT/FS) perform unconstrained generative pixel synthesis. Enhancement applies bounded attention-gated gain over denoised, background-suppressed input contrast.
3. **Real-Time Budget ($\le 36\text{ ms}$ / $\ge 27.78\text{ FPS}$):** Frame latency is measured end-to-end from frame entry (`uint16` input tensor/array) to final `uint16` output availability using batch size `1`, preallocated buffers, and vectorized OpenCV / ONNX Runtime execution.
4. **Strict Separation of Concerns:** I/O, preprocessing, classical enhancement, PT model, FS model, evaluation, benchmarking, FastAPI backend, and React frontend live in isolated modules connected through typed contracts (`src/pipeline/contracts.py`) and abstract interfaces (`src/pipeline/interfaces.py`).

---

## 2. Processing Data Flow

```text
Input File (.dcm single/cine, 16-bit .png/.tiff, .npz, .pgm)
   │
   ▼  [src/io_16bit]
16-bit Array (uint16) + FrameMetadata (BitsStored, Photometric, RescaleSlope/Intercept)
   │
   ▼  [src/preprocessing]
Precision-Safe float32 [0, 1] + Photometric Normalization (MONOCHROME1 -> MONOCHROME2)
   │
   ├──► [src/classical]        Denoise + Morphological/Rolling-Ball BG + CLAHE + Hessian/Frangi
   ├──► [src/models/pretrained] MobileNetV3-Small PT Encoder + Vessel-Attention Residual Decoder
   └──► [src/models/from_scratch] TinyRAUNet (Random Init) + Vessel-Attention Residual Decoder
   │
   ▼  [Bounded Vessel-Preserving Fusion]
PipelineResult:
   ├── raw_16bit        (Panel 1: Original)
   ├── processed_16bit  (Panel 2: Denoised + Rib/Spine/Lung BG Suppressed)
   ├── enhanced_16bit   (Panel 3: Coronary Artery Enhanced)
   ├── vessel_attention_map (float32 [0, 1])
   └── BitDepthAudit + Stage Timings (ms)
```

---

## 3. Module Map

- `src/io_16bit/` — Single-frame and multi-frame DICOM/PNG/TIFF/PGM/NPZ loading, lossless 16-bit export, and intensity-range auditing.
- `src/preprocessing/` — `float32` normalization, percentile windowing, DICOM photometric/rescale handling, and zero-copy buffer management.
- `src/classical/` — Classical angiography enhancement baseline (Gaussian/Bilateral/Guided denoising, CLAHE, morphological background estimation, multi-scale Frangi/Hessian ridge enhancement).
- `src/models/common/` — Shared losses (`Dice`, `FocalTversky`, `Charbonnier`, `SSIM`) and bounded residual vessel-fusion module.
- `src/models/pretrained/` — Pre-trained (`PT`) MobileNetV3-Small encoder-decoder, fine-tuning, ONNX export, and inference wrapper.
- `src/models/from_scratch/` — From-scratch (`FS`) `TinyRAUNet` architecture, training, ONNX export, and inference wrapper.
- `src/datasets/` — Public dataset adapters (`ARCADE`, `DCA1`, `CoronaryDominance`, synthetic 16-bit phantoms) and patient-level split verification.
- `src/evaluation/` — Quantitative PT vs. FS vs. Classical comparison (`PSNR`, `SSIM`, `CNR`, `Dice`, `IoU`, `Sensitivity`, `Precision`, `clDice`).
- `src/benchmarking/` — Warm-up, batch-1 latency statistics (`avg`, `min`, `max`, `median`, `p95`, `FPS`), and CPU/RAM/GPU telemetry.
- `backend/` — FastAPI endpoints (`/process-frame`, `/process-cine`, `/compare`, `/export`, `/benchmark`).
- `frontend/` — React.js + Vite 3-panel synchronized medical viewer, cine scrubber, 16-bit metadata inspector, and evaluation charts.
