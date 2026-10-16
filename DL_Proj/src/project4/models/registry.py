"""Model registry: ``build_model(cfg)`` returns an untrained translation model."""

from __future__ import annotations

from .base import BaseTranslationModel
from .cut import CUTModel
from .cyclegan import CycleGANModel

MODELS = {
    "cyclegan": CycleGANModel,
    "cut": CUTModel,
    "sp_cut": CUTModel,
}


def build_model(cfg, device: str | None = None) -> BaseTranslationModel:
    name = str(cfg.get_path("model.name", "cut")).lower()
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    device = device or cfg.get_path("project.device", "cuda")
    model = MODELS[name](cfg, device=device)
    return model
