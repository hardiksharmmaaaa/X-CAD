"""Project 4 configuration: defaults + YAML overrides with attribute access.

Usage:
    from project4.config import load_config, PROJECT_ROOT, resolve
    cfg = load_config("configs/default.yaml")
    print(cfg.train.epochs)
    print(cfg.get_path("model.lambda_nce", 1.0))
"""

from __future__ import annotations

import copy
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

# src/project4/config.py -> parents[0]=project4, [1]=src, [2]=DL_Proj
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class Namespace(dict):
    """A dict with attribute access, e.g. ``cfg.train.epochs``."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value

    def get_path(self, dotted: str, default=None):
        current = self
        for part in dotted.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return default
        return current


def _to_namespace(obj):
    if isinstance(obj, dict):
        return Namespace({k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


def _read_yaml(path: Path) -> dict:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load configuration files.")
    text = Path(path).read_text(encoding="utf-8")
    return yaml.safe_load(text) or {}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def resolve(path) -> Path:
    """Resolve a path relative to the DL_Proj project root."""
    p = Path(str(path))
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def load_config(path=None, overrides: dict | None = None) -> Namespace:
    base: dict = {}
    if DEFAULT_CONFIG_PATH.exists():
        base = _read_yaml(DEFAULT_CONFIG_PATH)
    if path:
        base = deep_merge(base, _read_yaml(Path(path)))
    if overrides:
        base = deep_merge(base, overrides)
    cfg = _to_namespace(base)
    cfg["_root"] = str(PROJECT_ROOT)
    return cfg
