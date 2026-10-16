"""Deterministic seeding helpers for Python / NumPy / PyTorch.

Reproducibility rule (docs/07): seed Python, NumPy, PyTorch, samplers, and
workers consistently, and record the seed alongside every run.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int = 0, *, deterministic: bool = False) -> None:
    """Seed python, numpy, and (optionally) torch for reproducibility.

    ``torch`` is imported lazily so this module remains usable in CPU-only
    environments where torch is not installed (see environment baseline).
    """

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# Backwards/forwards-friendly alias.
set_seed = seed_everything
