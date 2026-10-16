"""Composition of generated threats into detection-ready images."""

from __future__ import annotations

from .compose import (  # noqa: F401
    compose_manifest,
    paste_threat,
    procedural_background,
    tight_box,
)

__all__ = ["compose_manifest", "paste_threat", "procedural_background", "tight_box"]
