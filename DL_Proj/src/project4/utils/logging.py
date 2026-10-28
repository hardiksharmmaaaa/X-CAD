"""Minimal logging helper so every script prints consistent, readable output."""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def get_logger(name: str = "project4", level: int = logging.INFO) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        root = logging.getLogger("project4")
        root.handlers[:] = [handler]
        root.setLevel(level)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger("project4" if name == "project4" else f"project4.{name}")
