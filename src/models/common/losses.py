"""Shared loss functions for coronary artery segmentation and vessel-preserving enhancement."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft binary Dice loss computed from raw logits."""

    def __init__(self, smooth: float = 1e-5) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = torch.sum(probs * targets, dim=dims)
        union = torch.sum(probs, dim=dims) + torch.sum(targets, dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class FocalTverskyLoss(nn.Module):
    """Focal Tversky loss emphasizing thin distal vessel recall while penalizing false positives."""

    def __init__(
        self,
        alpha: float = 0.35,
        beta: float = 0.65,
        gamma: float = 1.33,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        tp = torch.sum(probs * targets, dim=dims)
        fp = torch.sum(probs * (1.0 - targets), dim=dims)
        fn = torch.sum((1.0 - probs) * targets, dim=dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return torch.pow(1.0 - tversky, self.gamma).mean()


class VesselSegmentationLoss(nn.Module):
    """Balanced BCE + Dice + Focal-Tversky composite loss for sparse coronary trees."""

    def __init__(self, bce_weight: float = 0.35, dice_weight: float = 0.40, ft_weight: float = 0.25) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.focal_tversky = FocalTverskyLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.ft_weight = ft_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_bce = self.bce(logits, targets)
        loss_dice = self.dice(logits, targets)
        loss_ft = self.focal_tversky(logits, targets)
        return self.bce_weight * loss_bce + self.dice_weight * loss_dice + self.ft_weight * loss_ft


def charbonnier_edge_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Smooth L1 (Charbonnier) + spatial gradient preservation loss."""
    diff = pred - target
    charb = torch.mean(torch.sqrt(diff * diff + eps * eps))
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    grad = F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)
    return charb + 0.5 * grad
