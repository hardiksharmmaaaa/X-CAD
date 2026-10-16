"""Neural network building blocks shared by CycleGAN, CUT and SP-CUT.

* :class:`ResnetGenerator` -- 9-block ResNet generator whose encoder exposes
  intermediate feature maps (used by the CUT PatchNCE loss).
* :class:`PatchDiscriminator` -- 70x70 PatchGAN.
* :class:`PatchSampleMLP` -- per-layer projection heads used by PatchNCE.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_norm(norm: str, channels: int) -> nn.Module:
    if norm == "instance":
        return nn.InstanceNorm2d(channels, affine=True, track_running_stats=False)
    if norm == "batch":
        return nn.BatchNorm2d(channels, affine=True)
    if norm in ("none", "identity"):
        return nn.Identity()
    raise ValueError(f"unknown norm: {norm!r}")


def init_weights(module: nn.Module, gain: float = 0.02) -> None:
    """CycleGAN-style init: normal(0, 0.02) convs, zeros for norm bias."""
    classname = module.__class__.__name__
    if hasattr(module, "weight") and "Conv" in classname:
        nn.init.normal_(module.weight.data, 0.0, gain)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif "Norm" in classname:
        if getattr(module, "weight", None) is not None:
            nn.init.normal_(module.weight.data, 1.0, gain)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias.data, 0.0)


class ResnetBlock(nn.Module):
    def __init__(self, dim: int, norm: str, use_dropout: bool):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            build_norm(norm, dim),
            nn.ReLU(inplace=True),
        ]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        layers += [
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            build_norm(norm, dim),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    """Encoder/decoder generator with five encoder feature taps for PatchNCE."""

    def __init__(
        self,
        input_nc: int = 1,
        output_nc: int = 3,
        ngf: int = 64,
        n_blocks: int = 9,
        norm: str = "instance",
        use_dropout: bool = False,
    ):
        super().__init__()
        self.pad = nn.ReflectionPad2d(3)
        self.conv1 = nn.Conv2d(input_nc, ngf, kernel_size=7)
        self.norm1 = build_norm(norm, ngf)

        self.down1 = nn.Conv2d(ngf, ngf * 2, kernel_size=3, stride=2, padding=1)
        self.norm2 = build_norm(norm, ngf * 2)
        self.down2 = nn.Conv2d(ngf * 2, ngf * 4, kernel_size=3, stride=2, padding=1)
        self.norm3 = build_norm(norm, ngf * 4)
        self.act = nn.ReLU(inplace=True)

        self.blocks = nn.ModuleList(
            [ResnetBlock(ngf * 4, norm, use_dropout) for _ in range(n_blocks)]
        )

        self.up1 = nn.ConvTranspose2d(
            ngf * 4, ngf * 2, kernel_size=3, stride=2, padding=1, output_padding=1
        )
        self.norm4 = build_norm(norm, ngf * 2)
        self.up2 = nn.ConvTranspose2d(
            ngf * 2, ngf, kernel_size=3, stride=2, padding=1, output_padding=1
        )
        self.norm5 = build_norm(norm, ngf)
        self.conv_out = nn.Conv2d(ngf, output_nc, kernel_size=7)

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return five feature maps (increasing depth, decreasing resolution)."""
        feats: list[torch.Tensor] = []
        x = self.act(self.norm1(self.conv1(self.pad(x))))
        feats.append(x)
        x = self.act(self.norm2(self.down1(x)))
        feats.append(x)
        x = self.act(self.norm3(self.down2(x)))
        feats.append(x)
        midpoint = max(1, len(self.blocks) // 2)
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index == midpoint - 1:
                feats.append(x)
        feats.append(x)
        return feats

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        x = self.act(self.norm4(self.up1(features)))
        x = self.act(self.norm5(self.up2(x)))
        return torch.tanh(self.conv_out(self.pad(x)))

    @property
    def feature_channels(self) -> list[int]:
        # ngf, ngf*2, ngf*4, ngf*4 (mid), ngf*4 (final)
        base = self.conv1.out_channels
        return [base, base * 2, base * 4, base * 4, base * 4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x)[-1])


class PatchDiscriminator(nn.Module):
    """70x70 receptive-field PatchGAN discriminator."""

    def __init__(self, input_nc: int = 3, ndf: int = 64, n_layers: int = 3, norm: str = "instance"):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        mult = 1
        for index in range(1, n_layers):
            prev, mult = mult, min(2**index, 8)
            layers += [
                nn.Conv2d(ndf * prev, ndf * mult, kernel_size=4, stride=2, padding=1),
                build_norm(norm, ndf * mult),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        prev, mult = mult, min(2**n_layers, 8)
        layers += [
            nn.Conv2d(ndf * prev, ndf * mult, kernel_size=4, stride=1, padding=1),
            build_norm(norm, ndf * mult),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * mult, 1, kernel_size=4, stride=1, padding=1),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class PatchSampleMLP(nn.Module):
    """Per-layer 2-layer MLP projection + L2 normalisation for PatchNCE."""

    def __init__(self, feature_channels: list[int], nce_dim: int = 256, hidden: int = 256):
        super().__init__()
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, hidden, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(hidden, nce_dim, kernel_size=1),
                )
                for channels in feature_channels
            ]
        )

    def forward(self, feats: list[torch.Tensor], n_patches: int, sample_ids=None):
        """Return normalised sampled features and the sampled spatial indices."""
        outputs: list[torch.Tensor] = []
        all_ids: list[torch.Tensor] = []
        for index, (feature, mlp) in enumerate(zip(feats, self.mlps)):
            projected = mlp(feature)
            batch, channels, height, width = projected.shape
            flat = projected.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
            total = height * width
            count = min(n_patches, total)
            if sample_ids is not None and sample_ids[index] is not None:
                ids = sample_ids[index]
            else:
                ids = torch.randperm(total, device=flat.device)[:count]
            ids = ids[:count]
            outputs.append(F.normalize(flat[:, ids, :], dim=2))
            all_ids.append(ids)
        return outputs, all_ids

    def forward_all(self, feats: list[torch.Tensor], max_patches: int | None = 2048):
        """Return every (optionally subsampled) normalised patch per layer."""
        outputs: list[torch.Tensor] = []
        for feature, mlp in zip(feats, self.mlps):
            projected = mlp(feature)
            batch, channels, height, width = projected.shape
            flat = projected.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
            flat = F.normalize(flat, dim=2)
            if max_patches is not None and flat.shape[1] > max_patches:
                ids = torch.randperm(flat.shape[1], device=flat.device)[:max_patches]
                flat = flat[:, ids, :]
            outputs.append(flat)
        return outputs
