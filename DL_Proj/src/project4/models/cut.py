"""CUT (Contrastive Unpaired Translation) and SP-CUT (structure-preserving CUT).

Both share one generator/discriminator pair and a PatchNCE contrastive loss.
SP-CUT additionally penalises divergence of the gradient field between the input
projection and the generated colour image.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseTranslationModel
from .losses import GANLoss, PatchNCELoss, masked_structure_loss, structure_loss
from .networks import PatchDiscriminator, PatchSampleMLP, ResnetGenerator


class CUTModel(BaseTranslationModel):
    name = "cut"

    def __init__(self, cfg, device: str | None = None):
        device = device or cfg.get_path("project.device", "cuda")
        super().__init__(device=device)
        model_cfg = cfg.model
        self.name = "sp_cut" if float(model_cfg.get("lambda_struct", 0.0)) > 0 else "cut"

        input_nc = int(model_cfg.get("input_nc", 1))
        output_nc = int(model_cfg.get("output_nc", 3))
        ngf = int(model_cfg.get("ngf", 64))
        ndf = int(model_cfg.get("ndf", 64))
        n_blocks = int(model_cfg.get("n_blocks", 9))
        norm = model_cfg.get("norm", "instance")
        dropout = bool(model_cfg.get("use_dropout", False))

        self.G = ResnetGenerator(input_nc, output_nc, ngf, n_blocks, norm, dropout)
        self.D = PatchDiscriminator(output_nc, ndf, norm=norm)
        # PatchNCE is applied to the first ``nce_layers`` encoder taps (CUT's
        # default is all five); the projector is built only for those taps.
        self.nce_layers = max(1, min(int(model_cfg.get("nce_layers", 5)), len(self.G.feature_channels)))
        self.sample = PatchSampleMLP(
            self.G.feature_channels[: self.nce_layers],
            nce_dim=int(model_cfg.get("nce_dim", 256)),
            hidden=int(model_cfg.get("nce_hidden", 256)),
        )
        # The generator encodes 1-channel input but produces 3-channel output.
        # PatchNCE needs to encode the produced image with the same encoder, so a
        # 1x1 "re-embedding" maps RGB back to the input domain.  It is initialised
        # to the luminance operator, so the keys start meaningful.
        self.reembed = nn.Conv2d(output_nc, input_nc, kernel_size=1)
        with torch.no_grad():
            weights = torch.tensor([0.299, 0.587, 0.114])[:output_nc]
            self.reembed.weight.copy_(weights.view(1, output_nc, 1, 1))
            self.reembed.bias.zero_()

        self.crit_gan = GANLoss(model_cfg.get("gan_mode", "lsgan"))
        self.crit_nce = PatchNCELoss(float(model_cfg.get("nce_temperature", 0.07)))

        self.lambda_gan = float(model_cfg.get("lambda_gan", 1.0))
        self.lambda_nce = float(model_cfg.get("lambda_nce", 1.0))
        self.lambda_struct = float(model_cfg.get("lambda_struct", 0.0))
        self.nce_patches = int(model_cfg.get("nce_patches", 256))
        self.nce_negatives = int(model_cfg.get("nce_negatives", 2048))

        lr = float(cfg.train.get("lr", 2e-4))
        betas = tuple(cfg.train.get("betas", [0.5, 0.999]))
        self.register_optimizer(
            torch.optim.Adam(
                list(self.G.parameters())
                + list(self.sample.parameters())
                + list(self.reembed.parameters()),
                lr=lr,
                betas=betas,
            ),
            "G",
        )
        self.register_optimizer(
            torch.optim.Adam(self.D.parameters(), lr=lr, betas=betas), "D"
        )

    def translate(self, source: torch.Tensor) -> torch.Tensor:
        return self.G(source)

    def _nce(self, real_A: torch.Tensor, fake_B: torch.Tensor) -> torch.Tensor:
        feats_q = self.G.encode(real_A)[: self.nce_layers]
        feats_k = self.G.encode(self.reembed(fake_B))[: self.nce_layers]
        query, ids = self.sample(feats_q, self.nce_patches)
        positive, _ = self.sample(feats_k, self.nce_patches, sample_ids=ids)
        negatives = self.sample.forward_all(feats_k, max_patches=self.nce_negatives)
        total = torch.zeros((), device=real_A.device)
        for q_layer, pos_layer, neg_layer in zip(query, positive, negatives):
            total = total + self.crit_nce(q_layer, pos_layer, neg_layer)
        return total / max(1, len(query))

    def train_step(self, batch: dict, *, scaler=None, amp: bool = False) -> dict:
        real_A = batch["A"].to(self.device)
        real_B = batch["B"].to(self.device)
        mask = batch.get("A_mask")
        if mask is not None:
            mask = mask.to(self.device)
        gen_opt, dis_opt = self.optimizers()

        self.set_requires_grad([self.D], True)
        with self.autocast(amp):
            fake_B_detached = self.G(real_A).detach()
            pred_real = self.D(real_B)
            pred_fake = self.D(fake_B_detached)
            loss_D = 0.5 * (
                self.crit_gan(pred_real, True) + self.crit_gan(pred_fake, False)
            )
        self._step(loss_D, [dis_opt], scaler, amp)

        self.set_requires_grad([self.D], False)
        with self.autocast(amp):
            fake_B = self.G(real_A)
            loss_gan = self.crit_gan(self.D(fake_B), True)
            loss_nce = self._nce(real_A, fake_B)
            loss_struct = real_A.new_zeros(1)
            if self.lambda_struct > 0:
                if mask is not None:
                    loss_struct = masked_structure_loss(real_A, fake_B, mask)
                else:
                    loss_struct = structure_loss(real_A, fake_B)
            loss_G = (
                self.lambda_gan * loss_gan
                + self.lambda_nce * loss_nce
                + self.lambda_struct * loss_struct
            )
        self._step(loss_G, [gen_opt], scaler, amp)

        return {
            "G": float(loss_G.detach()),
            "D": float(loss_D.detach()),
            "gan": float(loss_gan.detach()),
            "nce": float(loss_nce.detach()),
            "struct": float(loss_struct.detach()),
        }
