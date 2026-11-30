"""Standalone inference pipeline for the Pre-Trained (PT) coronary enhancement model."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import onnxruntime as ort
import torch

from src.models.common.fusion import bounded_vessel_fusion, build_multicue_tensor_and_intermediates
from src.pipeline.contracts import FrameMetadata, ModelBackend, PipelineResult
from src.pipeline.interfaces import FrameEnhancer
from src.preprocessing.normalize import (
    build_bit_depth_audit,
    ensure_uint16,
    float32_to_uint16,
    normalize_frame_to_float32,
)

from .pt_model import MobileNetV3CoronaryUNet


class PretrainedCoronaryEnhancer(FrameEnhancer):
    """End-to-end 16-bit inference wrapper for the fine-tuned PT MobileNetV3-Small U-Net."""

    backend = ModelBackend.PRETRAINED

    def __init__(
        self,
        weights_path: Optional[Path] = Path("weights/pt_coronary_best.pt"),
        onnx_path: Optional[Path] = Path("weights/pt_coronary.onnx"),
        use_onnx: bool = True,
        onnx_threads: int = 4,
        enhancement_alpha: float = 0.55,
        gain_cap: float = 0.65,
        invert_monochrome1: bool = True,
        apply_dicom_rescale: bool = True,
    ) -> None:
        self.enhancement_alpha = float(enhancement_alpha)
        self.gain_cap = float(gain_cap)
        self.invert_monochrome1 = invert_monochrome1
        self.apply_dicom_rescale = apply_dicom_rescale
        self.runtime_provider = "PyTorchCPU"
        self.ort_session: Optional[ort.InferenceSession] = None
        self.torch_model: Optional[MobileNetV3CoronaryUNet] = None
        self.is_finetuned = False

        if use_onnx and onnx_path is not None and onnx_path.exists():
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = onnx_threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.ort_session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self.runtime_provider = "ONNXRuntime-CPU"
            self.is_finetuned = True
        else:
            if weights_path is not None and weights_path.exists():
                model = MobileNetV3CoronaryUNet(pretrained=False)
                ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
                state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
                model.load_state_dict(state)
                self.is_finetuned = True
            else:
                model = MobileNetV3CoronaryUNet(pretrained=True)
                self.is_finetuned = False
            model.eval()
            self.torch_model = model

    def warmup(self, height: int = 512, width: int = 512) -> None:
        dummy = np.zeros((height, width), dtype=np.uint16)
        meta = FrameMetadata(
            source_path=None,
            format_name="WARMUP",
            height=height,
            width=width,
            source_bit_depth=16,
            source_dtype="uint16",
        )
        self.enhance_frame(dummy, meta)

    def _predict_vessel_prob(self, cues_chw: np.ndarray) -> np.ndarray:
        batch = cues_chw[np.newaxis, ...]  # (1, 3, H, W)
        if self.ort_session is not None:
            input_name = self.ort_session.get_inputs()[0].name
            logits = self.ort_session.run(None, {input_name: batch})[0]
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits[0, 0], -30.0, 30.0)))
            return probs.astype(np.float32, copy=False)

        assert self.torch_model is not None
        with torch.inference_mode():
            tensor = torch.from_numpy(batch)
            logits = self.torch_model(tensor)
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        return probs.astype(np.float32, copy=False)

    def enhance_frame(
        self,
        raw_16bit: np.ndarray,
        metadata: FrameMetadata,
    ) -> PipelineResult:
        t_start = time.perf_counter()
        timings: Dict[str, float] = {}

        raw_u16 = ensure_uint16(raw_16bit, source_bit_depth=metadata.source_bit_depth)
        t0 = time.perf_counter()
        norm_f32, _, _ = normalize_frame_to_float32(
            raw_16bit,
            metadata,
            invert_monochrome1=self.invert_monochrome1,
            apply_dicom_rescale=self.apply_dicom_rescale,
        )
        cues_chw, processed_f32, blackhat_f32, _ = build_multicue_tensor_and_intermediates(norm_f32)
        timings["preprocess_cues_ms"] = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        vessel_prob = self._predict_vessel_prob(cues_chw)
        timings["inference_ms"] = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        enhanced_f32 = bounded_vessel_fusion(
            processed_f32,
            blackhat_f32,
            vessel_prob,
            alpha=self.enhancement_alpha,
            gain_cap=self.gain_cap,
        )
        invert_back = (
            self.invert_monochrome1 and metadata.photometric_interpretation.upper() == "MONOCHROME1"
        )
        processed_u16 = float32_to_uint16(1.0 - processed_f32 if invert_back else processed_f32)
        enhanced_u16 = float32_to_uint16(1.0 - enhanced_f32 if invert_back else enhanced_f32)
        timings["fusion_export_ms"] = (time.perf_counter() - t2) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        audit = build_bit_depth_audit(raw_16bit, metadata, enhanced_f32, enhanced_u16)

        warnings = []
        if not self.is_finetuned:
            warnings.append("PT decoder is un-finetuned; run scripts/train_pt.py for fine-tuned weights.")
        if metadata.source_bit_depth < 16:
            warnings.append(
                f"Source bit depth is {metadata.source_bit_depth}-bit; promoted cleanly to uint16 container."
            )

        result = PipelineResult(
            backend=self.backend,
            metadata=metadata,
            raw_16bit=raw_u16,
            processed_16bit=processed_u16,
            enhanced_16bit=enhanced_u16,
            vessel_attention_map=vessel_prob,
            bit_depth_audit=audit,
            latency_ms=total_ms,
            stage_timings_ms=timings,
            warnings=warnings,
        )
        result.validate_shapes_and_dtypes()
        return result
