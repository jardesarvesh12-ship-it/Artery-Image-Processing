"""ARCADE coronary angiography dataset loader, COCO mask rasterizer, and leakage auditor."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.models.common.fusion import build_multicue_tensor_and_intermediates


@dataclass(frozen=True)
class ArcadeSample:
    """Single image + polygon segmentation record from ARCADE."""

    image_path: Path
    polygons: List[List[float]]
    split: str
    image_id: int
    dhash: int


def compute_dhash(image_gray: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash for near-duplicate frame detection across splits."""
    resized = cv2.resize(image_gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def rasterize_coco_polygons(
    polygons: Sequence[Sequence[float]],
    height: int,
    width: int,
) -> np.ndarray:
    """Convert COCO segmentation polygons into a binary vessel mask (float32, 0 or 1)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        if len(poly) < 6:
            continue
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 1)
    return mask.astype(np.float32)


def discover_arcade_task_dir(arcade_root: Path, task: str = "syntax") -> Path:
    """Locate the ARCADE task folder (handles zip extraction nesting automatically)."""
    candidates = [
        p
        for p in arcade_root.rglob("*")
        if p.is_dir() and task.lower() in p.name.lower() and (p / "train").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"Could not find ARCADE '{task}' directory under {arcade_root}")
    return sorted(candidates, key=lambda p: len(str(p)))[0]


def load_arcade_split(
    arcade_root: Path,
    split: str,
    task: str = "syntax",
    compute_hashes: bool = True,
) -> List[ArcadeSample]:
    """Load an ARCADE split ('train', 'val', or 'test') with verified paths and annotations."""
    task_dir = discover_arcade_task_dir(arcade_root, task=task)
    split_dir = task_dir / split
    img_dir = split_dir / "images"
    ann_dir = split_dir / "annotations"
    json_files = sorted(ann_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No COCO annotation JSON found in {ann_dir}")

    with json_files[0].open("r", encoding="utf-8") as f:
        coco = json.load(f)

    polys_by_img: Dict[int, List[List[float]]] = {}
    for ann in coco.get("annotations", []):
        img_id = int(ann["image_id"])
        for seg in ann.get("segmentation", []):
            if isinstance(seg, list):
                polys_by_img.setdefault(img_id, []).append(seg)

    samples: List[ArcadeSample] = []
    for img_info in coco.get("images", []):
        img_id = int(img_info["id"])
        img_path = img_dir / str(img_info["file_name"])
        if not img_path.exists():
            continue
        dhash = 0
        if compute_hashes:
            gray = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if gray is not None:
                if gray.ndim == 3:
                    gray = gray[:, :, 0]
                dhash = compute_dhash(gray)
        samples.append(
            ArcadeSample(
                image_path=img_path,
                polygons=polys_by_img.get(img_id, []),
                split=split,
                image_id=img_id,
                dhash=dhash,
            )
        )
    return samples


def audit_split_leakage(
    train_samples: Sequence[ArcadeSample],
    val_samples: Sequence[ArcadeSample],
    test_samples: Sequence[ArcadeSample],
    max_hamming: int = 4,
) -> Dict[str, int]:
    """Check for exact or near-identical frames across train/val/test via dHash distance."""
    def count_close(a: Sequence[ArcadeSample], b: Sequence[ArcadeSample]) -> int:
        b_hashes = [x.dhash for x in b if x.dhash != 0]
        hits = 0
        for item in a:
            if item.dhash == 0:
                continue
            if any((item.dhash ^ bh).bit_count() <= max_hamming for bh in b_hashes):
                hits += 1
        return hits

    return {
        "train_vs_val_near_dups": count_close(train_samples, val_samples),
        "train_vs_test_near_dups": count_close(train_samples, test_samples),
        "val_vs_test_near_dups": count_close(val_samples, test_samples),
    }


class ArcadeVesselDataset(Dataset):
    """PyTorch Dataset yielding 3-channel normalized cues and binary vessel masks."""

    def __init__(
        self,
        samples: Sequence[ArcadeSample],
        image_size: int = 512,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.image_size = int(image_size)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        raw = cv2.imread(str(sample.image_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise IOError(f"Failed to read image: {sample.image_path}")
        if raw.ndim == 3:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)

        h, w = raw.shape
        mask = rasterize_coco_polygons(sample.polygons, height=h, width=w)

        if raw.dtype == np.uint16:
            norm = (raw.astype(np.float32) / 65535.0)
        else:
            norm = (raw.astype(np.float32) / 255.0)

        if h != self.image_size or w != self.image_size:
            norm = cv2.resize(norm, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            norm, mask = self._apply_augmentations(norm, mask)

        cues_chw, _, _, _ = build_multicue_tensor_and_intermediates(norm)
        return torch.from_numpy(cues_chw), torch.from_numpy(mask[np.newaxis, ...].astype(np.float32))

    def _apply_augmentations(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.rng.random() < 0.5:
            img = np.fliplr(img).copy()
            mask = np.fliplr(mask).copy()
        if self.rng.random() < 0.7:
            angle = float(self.rng.uniform(-12.0, 12.0))
            scale = float(self.rng.uniform(0.92, 1.08))
            h, w = img.shape
            m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
            img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        if self.rng.random() < 0.5:
            gamma = float(self.rng.uniform(0.88, 1.12))
            img = np.clip(np.power(np.clip(img, 1e-5, 1.0), gamma), 0.0, 1.0)
        return img.astype(np.float32, copy=False), (mask > 0.5).astype(np.float32, copy=False)
