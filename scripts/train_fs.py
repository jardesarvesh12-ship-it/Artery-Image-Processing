"""From-Scratch (FS) TinyRAUNet fine-tuning script on ARCADE dataset.
Config: configs/train_fs.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, Subset

from src.datasets.arcade_loader import (
    ArcadeVesselDataset,
    audit_split_leakage,
    load_arcade_split,
)
from src.models.common.losses import VesselSegmentationLoss
from src.models.from_scratch.fs_model import TinyRAUNet


def export_fs_to_onnx(model: torch.nn.Module, onnx_path: Path, image_size: int = 512) -> float:
    model.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    model.eval()
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["cues_chw"], output_names=["vessel_logits"],
        dynamo=True,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    with torch.inference_mode():
        pt_out = model(dummy).numpy()
    ort_out = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(
        None, {"cues_chw": dummy.numpy()}
    )[0]
    return float(np.max(np.abs(pt_out - ort_out)))


def _batch_metrics(logits: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5):
    probs = (torch.sigmoid(logits) > thresh).float()
    inter = torch.sum(probs * targets, dim=(1, 2, 3))
    ps = torch.sum(probs, dim=(1, 2, 3))
    ts = torch.sum(targets, dim=(1, 2, 3))
    dice = ((2.0 * inter + 1e-6) / (ps + ts + 1e-6)).mean().item()
    iou = ((inter + 1e-6) / (ps + ts - inter + 1e-6)).mean().item()
    return float(dice), float(iou)


def train_fs(
    arcade_root: Path,
    epochs: int = 10,
    batch_size: int = 8,
    image_size: int = 512,
    lr: float = 8e-4,
    max_train_samples: int = 0,
    max_val_samples: int = 0,
    checkpoint_path: Path = Path("weights/fs_coronary_best.pt"),
    onnx_path: Path = Path("weights/fs_coronary.onnx"),
    metadata_path: Path = Path("weights/fs_coronary_meta.json"),
    seed: int = 42,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_samples = load_arcade_split(arcade_root, split="train", task="syntax")
    val_samples = load_arcade_split(arcade_root, split="val", task="syntax")
    test_samples = load_arcade_split(arcade_root, split="test", task="syntax")
    leakage = audit_split_leakage(train_samples, val_samples, test_samples)
    print(f"ARCADE: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")
    print(f"Leakage audit: {leakage}")

    train_ds = ArcadeVesselDataset(train_samples, image_size=image_size, augment=True, seed=seed)
    val_ds = ArcadeVesselDataset(val_samples, image_size=image_size, augment=False, seed=seed)
    if max_train_samples > 0:
        train_ds = Subset(train_ds, range(min(max_train_samples, len(train_ds))))
    if max_val_samples > 0:
        val_ds = Subset(val_ds, range(min(max_val_samples, len(val_ds))))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = TinyRAUNet()
    param_count = sum(p.numel() for p in model.parameters())
    print(f"TinyRAUNet initialized from SCRATCH — params={param_count:,} (pretrained_weights=NONE)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = VesselSegmentationLoss()

    best_val_dice, history = -1.0, []
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tr_loss, tr_dice, nb = 0.0, 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            d, _ = _batch_metrics(logits.detach(), y)
            tr_loss += float(loss.item()); tr_dice += d; nb += 1
        scheduler.step()

        model.eval()
        va_loss, va_dice, va_iou, vb = 0.0, 0.0, 0.0, 0
        with torch.inference_mode():
            for x, y in val_loader:
                logits = model(x)
                va_loss += float(criterion(logits, y).item())
                d, iou = _batch_metrics(logits, y)
                va_dice += d; va_iou += iou; vb += 1

        ep = {
            "epoch": epoch,
            "train_loss": round(tr_loss / max(nb, 1), 4),
            "train_dice": round(tr_dice / max(nb, 1), 4),
            "val_loss": round(va_loss / max(vb, 1), 4),
            "val_dice": round(va_dice / max(vb, 1), 4),
            "val_iou": round(va_iou / max(vb, 1), 4),
            "epoch_sec": round(time.perf_counter() - t_ep, 2),
        }
        history.append(ep)
        print(
            f"[FS] Epoch {epoch:02d}/{epochs:02d} | "
            f"tr_loss={ep['train_loss']:.4f} tr_dice={ep['train_dice']:.4f} | "
            f"val_loss={ep['val_loss']:.4f} val_dice={ep['val_dice']:.4f} val_iou={ep['val_iou']:.4f} "
            f"({ep['epoch_sec']:.1f}s)",
            flush=True,
        )
        if ep["val_dice"] > best_val_dice:
            best_val_dice = ep["val_dice"]
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "best_val_dice": best_val_dice, "image_size": image_size,
                        "pretrained_weights": "NONE"}, checkpoint_path)

    best_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    onnx_diff = export_fs_to_onnx(model, onnx_path, image_size=image_size)

    summary = {
        "model": "TinyRAUNet", "pretrained_weights": "NONE",
        "params": param_count, "dataset": "ARCADE-syntax",
        "image_size": image_size, "train_count": len(train_ds), "val_count": len(val_ds),
        "leakage_audit": leakage, "best_val_dice": best_val_dice,
        "onnx_max_abs_diff": onnx_diff,
        "total_train_sec": round(time.perf_counter() - t0, 2), "history": history,
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved FS weights to {checkpoint_path} (best_val_dice={best_val_dice:.4f}), ONNX max_diff={onnx_diff:.2e}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arcade-root", type=Path, default=Path("data/raw/arcade/arcade"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-val", type=int, default=0)
    args = parser.parse_args()
    train_fs(
        arcade_root=args.arcade_root, epochs=args.epochs,
        batch_size=args.batch_size, image_size=args.image_size,
        max_train_samples=args.max_train, max_val_samples=args.max_val,
    )


if __name__ == "__main__":
    main()
