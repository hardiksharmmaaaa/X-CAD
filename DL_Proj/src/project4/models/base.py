"""Common translation-model interface plus AMP-aware optimisation helpers."""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn


class BaseTranslationModel(nn.Module):
    """Shared plumbing: device, AMP-aware step, optimizers, checkpointing."""

    name = "base"

    def __init__(self, device: str = "cuda"):
        super().__init__()
        self.device = device
        self._optimizers: list[torch.optim.Optimizer] = []
        self._names: list[str] = []

    # -- registration -------------------------------------------------------
    def register_optimizer(self, optimizer: torch.optim.Optimizer, name: str) -> None:
        self._optimizers.append(optimizer)
        self._names.append(name)

    def optimizers(self):
        return list(self._optimizers)

    def optimizer_state(self) -> list[dict]:
        return [optimizer.state_dict() for optimizer in self._optimizers]

    def load_optimizer_state(self, states) -> None:
        for optimizer, state in zip(self._optimizers, states or []):
            optimizer.load_state_dict(state)

    # -- AMP ----------------------------------------------------------------
    @contextlib.contextmanager
    def autocast(self, enabled: bool):
        if enabled and self.device.startswith("cuda") and torch.cuda.is_available():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                yield
        else:
            yield

    def _step(self, loss, optimizers, scaler, amp: bool) -> None:
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        if scaler is not None and amp:
            scaler.scale(loss).backward()
            for optimizer in optimizers:
                scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            for optimizer in optimizers:
                optimizer.step()

    @staticmethod
    def set_requires_grad(nets, flag: bool) -> None:
        for net in nets:
            if net is None:
                continue
            for parameter in net.parameters():
                parameter.requires_grad_(flag)

    # -- interface ----------------------------------------------------------
    def train_step(self, batch: dict, *, scaler=None, amp: bool = False) -> dict:
        raise NotImplementedError

    def translate(self, source: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def checkpoint(self) -> dict:
        return {
            "name": self.name,
            "model": self.state_dict(),
            "optimizers": self.optimizer_state(),
        }

    def load_checkpoint(self, payload: dict, *, load_optimizers: bool = True) -> None:
        self.load_state_dict(payload["model"])
        if load_optimizers and payload.get("optimizers"):
            self.load_optimizer_state(payload["optimizers"])
