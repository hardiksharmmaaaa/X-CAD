#!/usr/bin/env python3
"""
Evaluation script for X-CLAD v2.

Computes FID, LPIPS, and detection metrics comparing
synthetic and real X-ray threat images.

Usage:
    python scripts/evaluate.py \
        --real_dir /path/to/real/ \
        --synthetic_dir /path/to/synthetic/ \
        --output ./eval_results/
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.metrics import compute_fid, compute_lpips


def main():
    parser = argparse.ArgumentParser(description="X-CLAD v2 Evaluation")
    parser.add_argument("--real_dir", type=str, required=True,
                        help="Directory of real X-ray threat images")
    parser.add_argument("--synthetic_dir", type=str, required=True,
                        help="Directory of synthetic X-ray threat images")
    parser.add_argument("--output", type=str, default="./eval_results",
                        help="Output directory for evaluation results")
    parser.add_argument("--fid", action="store_true", default=True,
                        help="Compute FID score")
    parser.add_argument("--lpips", action="store_true", default=True,
                        help="Compute LPIPS score")
    parser.add_argument("--fid_dims", type=int, default=2048,
                        help="FID feature dimensions")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    results = {}

    if args.fid:
        print("Computing FID...")
        fid_score = compute_fid(
            real_dir=args.real_dir,
            fake_dir=args.synthetic_dir,
            dims=args.fid_dims,
        )
        results["fid"] = fid_score
        print(f"  FID: {fid_score:.4f}")

    if args.lpips:
        print("Computing LPIPS...")
        lpips_score = compute_lpips(
            real_dir=args.real_dir,
            fake_dir=args.synthetic_dir,
        )
        results["lpips"] = lpips_score
        print(f"  LPIPS: {lpips_score:.4f}")

    output_path = os.path.join(args.output, "eval_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
