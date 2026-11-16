#!/usr/bin/env python3
"""Create a paired manifest from CT projections, real X-rays, and masks.

Usage:
    python scripts/create_paired_manifest.py \
        --projections-dir paired_data/projections \
        --xrays-dir paired_data/xrays \
        --masks-dir paired_data/masks \
        --output data/knife_paired_manifest.json \
        --threat-name knife \
        --object-id knife_01

Directory structure expected:
    paired_data/
        projections/    # CT DRR projections (grayscale PNG)
        xrays/          # Real X-ray photos (color PNG)
        masks/          # Binary threat masks (PNG, 0/255)

All three directories must have matching filenames (e.g., view_001.png in each).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def pixel_hash(rgb_array: np.ndarray) -> str:
    """Hash decoded pixels including array shape."""
    digest = hashlib.sha256(str(rgb_array.shape).encode("ascii"))
    digest.update(rgb_array.tobytes())
    return digest.hexdigest()


def read_rgb_image(path: Path) -> np.ndarray:
    """Read image as RGB uint8 array."""
    with Image.open(path) as img:
        if img.mode not in ("L", "RGB"):
            raise ValueError(f"{path}: expected L or RGB image, got {img.mode}")
        return np.asarray(img.convert("RGB")).copy()


def read_mask_image(path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    """Read mask as boolean array (True = threat)."""
    with Image.open(path) as img:
        if img.mode != "L":
            raise ValueError(f"{path}: mask must be grayscale (L mode)")
        arr = np.asarray(img)
        if arr.shape != expected_shape:
            raise ValueError(f"{path}: mask shape {arr.shape} != image shape {expected_shape}")
        if not np.isin(arr, [0, 255]).all():
            raise ValueError(f"{path}: mask must contain only 0 and 255 values")
        mask = arr == 255
        if not mask.any() or mask.all():
            raise ValueError(f"{path}: mask must contain both threat and background")
        return mask


def main():
    parser = argparse.ArgumentParser(description="Create paired manifest for RegionUNet fine-tuning")
    parser.add_argument("--projections-dir", type=Path, required=True, help="Directory with CT projection PNGs")
    parser.add_argument("--xrays-dir", type=Path, required=True, help="Directory with real X-ray color PNGs")
    parser.add_argument("--masks-dir", type=Path, required=True, help="Directory with binary mask PNGs")
    parser.add_argument("--output", type=Path, required=True, help="Output manifest JSON path")
    parser.add_argument("--threat-name", type=str, default="knife", help="Threat class name")
    parser.add_argument("--object-id", type=str, default="knife_01", help="Physical object identifier")
    parser.add_argument("--split-ratio", type=float, nargs=3, default=[0.7, 0.15, 0.15], help="Train/val/test split ratios")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")
    args = parser.parse_args()

    # Find matching files
    proj_files = sorted(args.projections_dir.glob("*.png"))
    xray_files = {f.stem: f for f in args.xrays_dir.glob("*.png")}
    mask_files = {f.stem: f for f in args.masks_dir.glob("*.png")}

    records = []
    for proj_path in proj_files:
        stem = proj_path.stem
        if stem not in xray_files:
            print(f"Warning: No X-ray for {stem}, skipping")
            continue
        if stem not in mask_files:
            print(f"Warning: No mask for {stem}, skipping")
            continue

        xray_path = xray_files[stem]
        mask_path = mask_files[stem]

        # Read and validate
        xray_rgb = read_rgb_image(xray_path)
        proj_rgb = read_rgb_image(proj_path)
        mask = read_mask_image(mask_path, xray_rgb.shape[:2])

        # Note: projection and X-ray can have different resolutions.
        # The training pipeline (pack_region) handles resizing via mask-weighted crop.

        xray_hash = pixel_hash(xray_rgb)
        mask_bytes = mask.astype(np.uint8).tobytes()
        mask_hash = hashlib.sha256(mask_bytes).hexdigest()

        records.append({
            "id": stem,
            "ct_projection": str(proj_path.relative_to(args.projections_dir.parent)),
            "xray_color": str(xray_path.relative_to(args.xrays_dir.parent)),
            "mask": str(mask_path.relative_to(args.masks_dir.parent)),
            "threat": args.threat_name,
            "object_id": args.object_id,
            "xray_sha256": xray_hash,
            "mask_sha256": mask_hash,
            "width": xray_rgb.shape[1],
            "height": xray_rgb.shape[0],
        })

    if not records:
        raise ValueError("No valid triplets found!")

    # Shuffle and split
    import random
    random.seed(args.seed)
    random.shuffle(records)

    n = len(records)
    train_end = int(n * args.split_ratio[0])
    val_end = train_end + int(n * args.split_ratio[1])

    for i, r in enumerate(records):
        if i < train_end:
            r["split"] = "train"
        elif i < val_end:
            r["split"] = "val"
        else:
            r["split"] = "test"

    manifest = {
        "version": 1,
        "purpose": "paired_fine_tune",
        "threat": args.threat_name,
        "object_id": args.object_id,
        "split_ratios": args.split_ratio,
        "seed": args.seed,
        "records": records,
        "counts": {
            "train": sum(1 for r in records if r["split"] == "train"),
            "val": sum(1 for r in records if r["split"] == "val"),
            "test": sum(1 for r in records if r["split"] == "test"),
            "total": len(records),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Created manifest: {args.output}")
    print(f"  Total: {manifest['counts']['total']}")
    print(f"  Train: {manifest['counts']['train']}")
    print(f"  Val:   {manifest['counts']['val']}")
    print(f"  Test:  {manifest['counts']['test']}")


if __name__ == "__main__":
    main()