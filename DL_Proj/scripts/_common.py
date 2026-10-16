"""Shared CLI bootstrap: puts ``src`` on ``sys.path`` and loads configuration.

Every script under ``scripts/`` starts with ``from _common import ...`` so that
``python scripts/<name>.py`` works without installing the package.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import yaml  # noqa: E402

from project4.config import load_config, resolve  # noqa: E402
from project4.utils.io import ensure_dir  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted config override, e.g. --override model.name=cyclegan (repeatable)",
    )
    return parser


def _nested(pairs) -> dict:
    result: dict = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        node = result
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return result


def get_config(args):
    return load_config(args.config, _nested(getattr(args, "override", []) or []))


def work_dir(cfg, *parts) -> Path:
    path = resolve(cfg.paths.work)
    for part in parts:
        path = path / part
    return ensure_dir(path)
