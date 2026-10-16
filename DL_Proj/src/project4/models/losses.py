"""Losses for CycleGAN, CUT and SP-CUT."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GANLoss(nn.Module):
    """LSGAN (default), vanilla BCE-with-logits, or WGAN."""

    def __init__(self, mode: str = "lsgan"):
        super().__init__()
        self.mode = mode

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target = torch.ones_like(prediction) if target_is_real else torch.zeros_like(prediction)
        if self.mode == "lsgan":
            return F.mse_loss(prediction, target)
        if self.mode == "vanilla":
            return F.binary_cross_entropy_with_logits(prediction, target)
        if self.mode == "wgan":
            return -prediction.mean() if target_is_real else prediction.mean()
        raise ValueError(f"unknown GAN mode: {self.mode!r}")


class PatchNCELoss(nn.Module):
    """Contrastive PatchNCE loss (Park et al., CUT).

    ``query`` and ``positive`` are ``(B, N, C)`` L2-normalised patch features at
    matching spatial locations; ``negatives`` are ``(B, M, C)`` other patches.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss(reduction="mean")

    def forward(self, query, positive, negatives) -> torch.Tensor:
        # query/positive/negatives are (B, N, C) / (B, N, C) / (B, M, C).
        # The positive is the *same patch* as the query, so score them
        # element-wise: (B, N, 1).  (A bmm would give the full (B, N, N) grid.)
        logits_pos = (query * positive).sum(dim=2, keepdim=True) / self.temperature  # (B,N,1)
        logits_neg = torch.bmm(query, negatives.transpose(1, 2)) / self.temperature  # (B,N,M)
        logits = torch.cat([logits_pos, logits_neg], dim=2)
        batch, count = logits.shape[0], logits.shape[1]
        labels = torch.zeros(batch * count, dtype=torch.long, device=logits.device)
        return self.cross_entropy(logits.reshape(-1, logits.shape[2]), labels)


def _gradient_magnitude(image: torch.Tensor) -> torch.Tensor:
    gx = image[..., :, 1:] - image[..., :, :-1]
    gy = image[..., 1:, :] - image[..., :-1, :]
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def luminance(image: torch.Tensor) -> torch.Tensor:
    """Rec.709 luminance of a ``(B,3,H,W)`` tensor in ``[-1,1]``."""
    rgb = (image + 1.0) * 0.5
    return 0.2126 * rgb[:, 0:1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3]


def structure_loss(source_gray: torch.Tensor, generated_rgb: torch.Tensor) -> torch.Tensor:
    """Gradient-magnitude L1: the colourised image must keep the source edges."""
    fake_gray = luminance(generated_rgb)
    return F.l1_loss(_gradient_magnitude(fake_gray), _gradient_magnitude(source_gray))


def masked_structure_loss(
    source_gray: torch.Tensor, generated_rgb: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """SP-CUT: structure loss weighted to the threat region (mask in [0,1])."""
    fake_gray = luminance(generated_rgb)
    diff = (_gradient_magnitude(fake_gray) - _gradient_magnitude(source_gray)).abs()
    weight = mask if mask.ndim == diff.ndim else mask.unsqueeze(1)
    weight = F.interpolate(weight, size=diff.shape[-2:], mode="nearest")
    return (diff * weight).sum() / (weight.sum() + 1e-6)
