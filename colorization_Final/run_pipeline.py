#!/usr/bin/env python3
"""
colorization_Final - Complete Knife Colorization Pipeline
==========================================================

This is the main entry point for the knife threat colorization pipeline.
It orchestrates the full workflow:

1. Generate CT projections from volume (DRR)
2. Create paired manifest from CT projections + real X-rays + masks
3. Fine-tune STCRay-pretrained RegionUNet on paired data
4. Generate synthetic colorized dataset for new CT views

Usage:
    python run_pipeline.py --step all
    python run_pipeline.py --step project   # Generate CT projections only
    python run_pipeline.py --step manifest  # Create paired manifest only
    python run_pipeline.py --step train     # Fine-tune model only
    python run_pipeline.py --step generate  # Generate synthetic data only

Prerequisites:
- CT volume file (.nii, .nii.gz, .mha, .mhd, .nrrd)
- 3D mask volume (optional, for support mask projection)
- Real X-ray photos of the same knife (50+ orientations)
- Binary threat masks for X-rays (reviewed, 0/255 PNG)

Directory structure created:
    colorization_Final/
        data/                    # Manifests
        models/                  # Checkpoints (copy STCRay pretrained here)
        projections/             # Generated CT projections
        masks/                   # Projected threat masks
        paired_data/             # Your paired training data
            projections/         # CT projections (subset for training)
            xrays/               # Real X-ray color images
            masks/               # Binary threat masks
        outputs/                 # Training outputs
        synthetic_outputs/       # Generated synthetic dataset
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_cmd(cmd, description):
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"CMD:  {' '.join(str(c) for c in cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        print(f"FAILED: {description}")
        sys.exit(result.returncode)
    print(f"SUCCESS: {description}\n")


def step_project(args):
    """Generate CT projections from volume using DRR."""
    if not args.volume:
        raise ValueError("--volume required for project step")
    if not args.volume.exists():
        raise ValueError(f"Volume not found: {args.volume}")

    cmd = [
        sys.executable, "scripts/drr_projection.py",
        str(args.volume),
        "--output-dir", "projections/knife_views",
        "--views", str(args.views),
        "--intensity-kind", args.intensity_kind,
        "--method", args.method,
    ]
    if args.mask_volume:
        cmd.extend(["--mask", str(args.mask_volume)])
    if args.spacing_mm:
        cmd.extend(["--spacing-mm", str(args.spacing_mm)])
    if args.mu_water_mm:
        cmd.extend(["--mu-water-mm", str(args.mu_water_mm)])

    run_cmd(cmd, f"Generate {args.views} CT projections from volume")


def step_manifest(args):
    """Create paired manifest from your data."""
    proj_dir = ROOT / "paired_data" / "projections"
    xray_dir = ROOT / "paired_data" / "xrays"
    mask_dir = ROOT / "paired_data" / "masks"

    for d, name in [(proj_dir, "projections"), (xray_dir, "xrays"), (mask_dir, "masks")]:
        if not d.exists():
            raise ValueError(f"Directory not found: {d} (put your {name} here)")

    cmd = [
        sys.executable, "scripts/create_paired_manifest.py",
        "--projections-dir", str(proj_dir),
        "--xrays-dir", str(xray_dir),
        "--masks-dir", str(mask_dir),
        "--output", "data/knife_paired_manifest.json",
        "--threat-name", "knife",
        "--object-id", "knife_01",
        "--split-ratio", "0.7", "0.15", "0.15",
        "--seed", "42",
    ]
    run_cmd(cmd, "Create paired manifest")


def step_train(args):
    """Fine-tune STCRay model on paired data."""
    pretrained = ROOT / "models" / "stcray_pretrain_best.pt"
    manifest = ROOT / "data" / "knife_paired_manifest.json"

    if not pretrained.exists():
        raise ValueError(f"Pretrained checkpoint not found: {pretrained}\n"
                         f"Copy UNET_exp/runs/stcray_v1/models/stcray_pretrain/best.pt to {pretrained}")
    if not manifest.exists():
        raise ValueError(f"Manifest not found: {manifest}\nRun 'python run_pipeline.py --step manifest' first")

    cmd = [
        sys.executable, "scripts/finetune_knife.py",
        "--pretrained", str(pretrained),
        "--manifest", str(manifest),
        "--output", "outputs/knife_finetune",
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.lr),
        "--patience", str(args.patience),
        "--seed", "42",
        "--device", args.device,
    ]
    run_cmd(cmd, "Fine-tune RegionUNet on paired knife data")


def step_generate(args):
    """Generate synthetic colorized dataset."""
    checkpoint = ROOT / "outputs" / "knife_finetune" / "best.pt"
    proj_dir = ROOT / "paired_data" / "projections"
    mask_dir = ROOT / "paired_data" / "masks"

    if not checkpoint.exists():
        raise ValueError(f"Checkpoint not found: {checkpoint}\nRun training first")
    if not proj_dir.exists():
        raise ValueError(f"Projections not found: {proj_dir}\nRun projection step first")

    cmd = [
        sys.executable, "scripts/generate_synthetic.py",
        "--checkpoint", str(checkpoint),
        "--projections-dir", str(proj_dir),
        "--masks-dir", str(mask_dir),
        "--output", "outputs/synthetic_knife_dataset",
        "--device", args.device,
    ]
    run_cmd(cmd, "Generate synthetic colorized dataset")


def main():
    parser = argparse.ArgumentParser(description="Knife Colorization Pipeline")
    parser.add_argument("--step", choices=["all", "project", "manifest", "train", "generate"], default="all",
                        help="Pipeline step to run")

    # Projection args
    parser.add_argument("--volume", type=Path, help="CT volume file (.nii/.nii.gz/.mha/.mhd/.nrrd)")
    parser.add_argument("--mask-volume", type=Path, help="Optional 3D mask volume")
    parser.add_argument("--views", type=int, default=50, help="Number of yaw views to generate")
    parser.add_argument("--intensity-kind", choices=["hu", "linear_attenuation", "arbitrary"], default="arbitrary")
    parser.add_argument("--method", choices=["line_integral", "mip"], default="line_integral")
    parser.add_argument("--spacing-mm", type=float, help="Isotropic spacing in mm")
    parser.add_argument("--mu-water-mm", type=float, default=0.02, help="Water attenuation for HU")

    # Training args
    parser.add_argument("--epochs", type=int, default=50, help="Max fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")

    args = parser.parse_args()

    if args.step in ("all", "project"):
        step_project(args)
    if args.step in ("all", "manifest"):
        step_manifest(args)
    if args.step in ("all", "train"):
        step_train(args)
    if args.step in ("all", "generate"):
        step_generate(args)

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print("Next steps:")
    print("  1. Review outputs/synthetic_knife_dataset/ for quality")
    print("  2. For next threat: copy this folder, replace paired_data/ with new threat data")
    print("  3. Re-run with --step all (will reuse pretrained model)")


if __name__ == "__main__":
    main()