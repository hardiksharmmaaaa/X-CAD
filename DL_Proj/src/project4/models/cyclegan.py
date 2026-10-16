"""CycleGAN: unpaired translation with two generators, two discriminators,
cycle-consistency and identity losses."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..training.buffer import ImagePool
from .base import BaseTranslationModel
from .losses import GANLoss
from .networks import PatchDiscriminator, ResnetGenerator


class CycleGANModel(BaseTranslationModel):
    name = "cyclegan"

    def __init__(self, cfg, device: str | None = None):
        device = device or cfg.get_path("project.device", "cuda")
        super().__init__(device=device)
        model_cfg = cfg.model
        input_nc = int(model_cfg.get("input_nc", 1))
        output_nc = int(model_cfg.get("output_nc", 3))
        self.input_nc = input_nc
        self.output_nc = output_nc
        ngf = int(model_cfg.get("ngf", 64))
        ndf = int(model_cfg.get("ndf", 64))
        n_blocks = int(model_cfg.get("n_blocks", 9))
        norm = model_cfg.get("norm", "instance")
        dropout = bool(model_cfg.get("use_dropout", False))

        self.G_A = ResnetGenerator(input_nc, output_nc, ngf, n_blocks, norm, dropout)
        self.G_B = ResnetGenerator(output_nc, input_nc, ngf, n_blocks, norm, dropout)
        # D_A discriminates domain A (input_nc channels); D_B discriminates domain B.
        self.D_A = PatchDiscriminator(input_nc, ndf, norm=norm)
        self.D_B = PatchDiscriminator(output_nc, ndf, norm=norm)

        self.crit_gan = GANLoss(model_cfg.get("gan_mode", "lsgan"))
        self.crit_cycle = nn.L1Loss()
        self.crit_identity = nn.L1Loss()

        self.lambda_gan = float(model_cfg.get("lambda_gan", 1.0))
        self.lambda_cyc = float(model_cfg.get("lambda_cyc", 10.0))
        self.lambda_id = float(model_cfg.get("lambda_id", 5.0))

        lr = float(cfg.train.get("lr", 2e-4))
        betas = tuple(cfg.train.get("betas", [0.5, 0.999]))
        self.register_optimizer(
            torch.optim.Adam(
                list(self.G_A.parameters()) + list(self.G_B.parameters()), lr=lr, betas=betas
            ),
            "G",
        )
        self.register_optimizer(
            torch.optim.Adam(
                list(self.D_A.parameters()) + list(self.D_B.parameters()), lr=lr, betas=betas
            ),
            "D",
        )
        pool_size = int(cfg.train.get("pool_size", 50))
        self.pool_A = ImagePool(pool_size)
        self.pool_B = ImagePool(pool_size)

        # Identity loss is only defined when the two domains share a channel count.
        if self.lambda_id > 0 and input_nc != output_nc:
            from ..utils.logging import get_logger

            get_logger("cyclegan").warning(
                "identity loss requires equal channel counts (input_nc=%d, output_nc=%d); "
                "disabling it", input_nc, output_nc,
            )
            self.lambda_id = 0.0

    def translate(self, source: torch.Tensor) -> torch.Tensor:
        return self.G_A(source)

    def _identity_loss(self, real_A: torch.Tensor, real_B: torch.Tensor) -> torch.Tensor:
        """Standard CycleGAN identity loss (requires equal channel counts)."""
        return self.crit_identity(self.G_B(real_A), real_A) + self.crit_identity(
            self.G_A(real_B), real_B
        )

    def train_step(self, batch: dict, *, scaler=None, amp: bool = False) -> dict:
        real_A = batch["A"].to(self.device)
        real_B = batch["B"].to(self.device)
        gen_opt, dis_opt = self.optimizers()

        self.set_requires_grad([self.D_A, self.D_B], False)
        with self.autocast(amp):
            fake_B = self.G_A(real_A)
            rec_A = self.G_B(fake_B)
            fake_A = self.G_B(real_B)
            rec_B = self.G_A(fake_A)
            loss_gan = self.crit_gan(self.D_A(fake_A), True) + self.crit_gan(
                self.D_B(fake_B), True
            )
            loss_cyc = self.crit_cycle(rec_A, real_A) + self.crit_cycle(rec_B, real_B)
            loss_idt = real_A.new_zeros(1)
            if self.lambda_id > 0:
                loss_idt = self._identity_loss(real_A, real_B)
            loss_G = (
                self.lambda_gan * loss_gan
                + self.lambda_cyc * loss_cyc
                + self.lambda_id * loss_idt
            )
        self._step(loss_G, [gen_opt], scaler, amp)

        self.set_requires_grad([self.D_A, self.D_B], True)
        with self.autocast(amp):
            pred_real_A = self.D_A(real_A)
            pred_fake_A = self.D_A(self.pool_A.query(fake_A.detach()))
            loss_D_A = 0.5 * (
                self.crit_gan(pred_real_A, True) + self.crit_gan(pred_fake_A, False)
            )
            pred_real_B = self.D_B(real_B)
            pred_fake_B = self.D_B(self.pool_B.query(fake_B.detach()))
            loss_D_B = 0.5 * (
                self.crit_gan(pred_real_B, True) + self.crit_gan(pred_fake_B, False)
            )
            loss_D = loss_D_A + loss_D_B
        self._step(loss_D, [dis_opt], scaler, amp)

        return {
            "G": float(loss_G.detach()),
            "D": float(loss_D.detach()),
            "gan": float(loss_gan.detach()),
            "cycle": float(loss_cyc.detach()),
            "identity": float(loss_idt.detach()),
        }
