"""Phase 0 -- environment and data presence check (read-only)."""

from __future__ import annotations

import importlib.util
import sys

from _common import base_parser, get_config

PACKAGES = [
    "numpy", "PIL", "SimpleITK", "tifffile", "scipy", "skimage", "cv2",
    "torch", "torchvision", "yaml", "tqdm", "matplotlib",
]


def main() -> int:
    args = base_parser("Check the Project 4 environment and data availability.").parse_args()
    cfg = get_config(args)

    print(f"python {sys.version.split()[0]}")
    for name in PACKAGES:
        if importlib.util.find_spec(name) is None:
            print(f"  {name:12s} MISSING")
            continue
        module = __import__(name)
        print(f"  {name:12s} {getattr(module, '__version__', 'ok')}")

    try:
        import torch

        print(f"  cuda        available={torch.cuda.is_available()}"
              + (f" device={torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    except ImportError:
        pass

    from project4.data.ct import discover_volumes
    from project4.utils.io import list_images

    volumes = discover_volumes(cfg.paths.source_volumes)
    print(f"\nsource volumes discovered: {len(volumes)}")
    for spec in volumes:
        print(f"  {spec.object_id:16s} {spec.kind:5s} {spec.path}")
    total_target = 0
    for folder in cfg.paths.target_xray:
        found = list_images(folder)
        total_target += len(found)
        print(f"target folder: {folder} -> {len(found)} image(s)")
    print(f"total target images: {total_target}")
    print(f"work directory: {cfg.paths.work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
