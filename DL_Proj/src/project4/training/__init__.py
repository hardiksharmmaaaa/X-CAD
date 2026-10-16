"""Training utilities: translation-model loop and detector loop.

Kept import-light to avoid a cycle with :mod:`project4.models`.
"""

from __future__ import annotations

from .buffer import ImagePool  # noqa: F401

__all__ = ["ImagePool", "train_translation"]


def train_translation(*args, **kwargs):
    """Lazy proxy to :func:`project4.training.translation.train_translation`."""
    from .translation import train_translation as _impl

    return _impl(*args, **kwargs)
