# Phase 2: Pre-Trained (PT) vs. From-Scratch (FS) Model & Dependency Research

> **Environment Note:** Verified locally on Windows 11 (`AMD64`, 4 logical CPU cores), Python `3.14.3`, `torch 2.12.0+cpu`, `torchvision 0.27.0`, `onnxruntime 1.26.0`, and `NVIDIA GeForce MX130` (2048 MiB VRAM).

---

## 1. Pre-Trained (PT) Model Evaluation

### 1.1 Candidate Architectures Evaluated

| Model / Backbone | Weight Source & License | Approx. Params | Suitability for X-Ray Angiography | Real-Time Feasibility ($\le 36\text{ ms}$ on 4-Core CPU @ `512×512`) | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MobileNetV3-Small** (`torchvision.models.MobileNet_V3_Small_Weights`) | `torchvision` (`BSD-3-Clause` code; ImageNet weights) | ~1.5M–2.5M (with tiny U-Net decoder) | Depthwise-separable inverted residuals; lightweight multi-scale skip features preserve thin vessels when paired with high-res skip connections | **Highest** — lowest FLOPs; strong candidate for `<36 ms` via ONNX Runtime (`fp32`/`int8`) | **Selected Primary PT Backbone** |
| **LRASPP MobileNetV3-Large** (`torchvision.models.segmentation.LRASPP_MobileNet_V3_Large_Weights`) | `torchvision` (`BSD-3-Clause`) | ~3.2M | Built-in Lite R-ASPP segmentation decoder, trained on COCO | Moderate — `MobileNetV3-Large` + `512×512` may sit near/above 36 ms on 4 CPU cores without INT8 quantization | **Secondary PT Benchmark** |
| **ResNet18 U-Net** (`ResNet18_Weights` / `smp.Unet`) | `torchvision` / `segmentation-models-pytorch` (`MIT`) | ~11M–14M | Strong feature representation for vessels & catheter boundaries | Low on CPU — standard `3×3` convs at `512×512` typically exceed 36 ms on 4-core CPU | **Excluded for real-time CPU target** (documented baseline only) |
| **EfficientNet-B0 U-Net** (`EfficientNet_B0_Weights`) | `torchvision` / `timm` (`Apache-2.0`) | ~5M–6M | Fine spatial scaling, good distal branch sensitivity | Moderate-Low on CPU — Squeeze-and-Excitation + SiLU adds CPU overhead | **Benchmark Candidate if quantized** |
| **DnCNN / NAFNet** (Image Restoration) | Research repos (`MIT` / `BSD`) | 0.5M–17M | Designed for natural-image AWGN/blur denoising; **not** bone/spine-aware without domain retraining | Varies; JSRT chest-X-ray bone-suppression weights carry non-commercial / dataset restrictions | **Not selected as drop-in PT weights** |

### 1.2 Adapting 3-Channel ImageNet Weights to 16-Bit Grayscale Angiography
1. **Never truncate 16-bit input to 8-bit:** All incoming images are converted to `float32` normalized in `[0, 1]` using DICOM `BitsStored` / percentile-preserving scaling.
2. **Multi-Cue 3-Channel Input Tensor (Recommended for PT):** Instead of duplicating a single grayscale channel 3 times, feed the pretrained RGB encoder a 3-channel `float32` tensor built from:
   - Channel 0: Full-range normalized 16-bit intensity `[0, 1]`
   - Channel 1: Local contrast-enhanced (16-bit CLAHE) normalized intensity
   - Channel 2: Background-suppressed (large-scale morphological/Gaussian high-pass) intensity
   This leverages all 3 pretrained ImageNet first-layer filters meaningfully while remaining deterministic and fast (`<3 ms` in OpenCV).
3. **Vessel-Preserving Enhancement Head (Anti-Hallucination):**
   The PT network predicts a **vessel probability / attention map** $M \in [0, 1]$ and a **bounded residual gain map** $G \in [0, 1]$. The enhanced output is strictly grounded in the real denoised, background-suppressed image $I_{\text{proc}}$:
   $$I_{\text{enh}} = \text{clip}\Big(I_{\text{proc}} + \alpha \cdot M \odot (I_{\text{clahe}} - I_{\text{bg}}),\ 0,\ 1\Big)$$
   Because enhancement only modulates real local contrast differences where $M$ is active, the model **cannot invent vessels in uniform background noise**.

---

## 2. From-Scratch (FS) Model Design Strategy

- **Strict Separation from PT:** Initialized purely with random weights (Kaiming normal initialization, **zero pretrained encoder weights**), trained end-to-end on the exact same patient-level data split.
- **Architecture:** **Tiny Residual-Attention U-Net (Depthwise-Separable `TinyRAUNet`)**:
  - Encoder/decoder with depthwise-separable `3×3` + `1×1` convolutions and lightweight spatial-channel attention gates on skip connections (~0.35M–0.8M parameters).
  - Designed explicitly for low FLOPs on `512×512` frames to meet the $\le 36\text{ ms}$ ONNX Runtime budget on 4-core CPU.
- **Loss Function:** Composite loss addressing severe foreground-background class imbalance (coronary arteries occupy ~3–8% of pixels):
  - Segmentation / vessel-attention branch: **Dice Loss + Focal Tversky Loss** (penalizes missed fine distal branches while controlling false positives).
  - Enhancement / denoising branch (when paired synthetic targets are included): **Charbonnier (smooth L1) + Edge/Gradient Loss + SSIM Loss**.

---

## 3. Verified Python & Frontend Dependency License Audit

| Library | Role | License | Verified Local Status (`Python 3.14.3`) |
| :--- | :--- | :--- | :--- |
| `torch` (`2.12.0+cpu`), `torchvision` (`0.27.0`) | DL training & ONNX export | `BSD-3-Clause` | Installed (`torch.onnx` available; CPU mode) |
| `onnxruntime` (`1.26.0`) | Real-time Batch=1 inference | `MIT` | Installed |
| `opencv-python-headless` (`4.13.0.92`) | Fast C++ 16-bit & float32 image ops | `Apache-2.0` | Installed |
| `numpy` (`2.3.5`), `scipy` (`1.16.3`) | Array math & offline evaluation | `BSD-3-Clause` | Installed |
| `scikit-image` (`0.26.0`), `scikit-learn` (`1.7.2`) | Frangi baseline verification, SSIM/PSNR/AUC metrics | `BSD-3-Clause` | Installed |
| `fastapi` (`0.136.3`), `uvicorn` | Backend REST API server | `MIT` | Installed |
| `matplotlib` (`3.10.7`), `pytest` (`9.1.0`), `psutil` | Plots, test suite, CPU/memory profiling | `PSF` / `MIT` / `BSD-3-Clause` | Installed |
| `pydicom` | 16-bit & multi-frame DICOM I/O | `MIT` | To be installed in Phase 3/7 (requires unsandboxed `pip`) |
| `onnx`, `python-multipart`, `pyyaml` | ONNX graph export/checking, FastAPI uploads, configs | `Apache-2.0` / `Apache-2.0` / `MIT` | To be installed in Phase 3 (`pip`) |
| `segmentation-models-pytorch` (`MIT`), `timm` (`Apache-2.0`) | Optional additional PT encoders | `MIT` / `Apache-2.0` | Optional — verify Python 3.14 wheel compatibility during Phase 3 setup; `torchvision` already provides `MobileNetV3` / `ResNet18` / `EfficientNet-B0` natively with zero extra build risk |
| React.js + Vite (Node `24.21.0`, `npm 11.19.0`) | Interactive 3-panel medical viewer UI | `MIT` | Ready for Phase 8 |
