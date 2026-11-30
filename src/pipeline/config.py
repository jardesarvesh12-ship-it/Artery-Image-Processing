"""YAML configuration loader and validation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PIPELINE_CONFIG = PROJECT_ROOT / "configs" / "pipeline.yaml"
DEFAULT_BENCHMARK_CONFIG = PROJECT_ROOT / "configs" / "benchmark.yaml"


def load_yaml_config(path: Path) -> Dict[str, Any]:
    """Load and validate a YAML configuration file."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {path}, got {type(data).__name__}")
    return data


def load_pipeline_config(path: Path = DEFAULT_PIPELINE_CONFIG) -> Dict[str, Any]:
    """Load the core pipeline configuration."""
    cfg = load_yaml_config(path)
    if "image_io" not in cfg or "normalization" not in cfg or "models" not in cfg:
        raise ValueError(f"Incomplete pipeline config in {path}")
    return cfg


def load_benchmark_config(path: Path = DEFAULT_BENCHMARK_CONFIG) -> Dict[str, Any]:
    """Load the latency and throughput benchmark configuration."""
    cfg = load_yaml_config(path)
    budget = cfg.get("latency_budget", {})
    if budget.get("max_frame_latency_ms", 0) <= 0:
        raise ValueError(f"Invalid max_frame_latency_ms in {path}")
    return cfg
