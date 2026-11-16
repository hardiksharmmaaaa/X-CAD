#!/usr/bin/env python3
"""Generate synthetic colorized CT projections using fine-tuned RegionUNet.

Usage:
    python scripts/generate_synthetic.py \
        --checkpoint outputs/knife_finetune/best.pt \
        --projections-dir projections/knife_views \
        --masks-dir masks/knife_views \
        --output outputs/synthetic_knife_dataset

This processes each CT projection + mask pair through the model and saves:
- colorized_white.png  (white background, only threat colorized)
- colorized_rgba.png   (RGBA with alpha mask)
- metadata.json        (provenance info)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

# Add threat_colorization to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from threat_colorization.color_space import read_image, rgb_to_lab, lab_to_rgb
from threat_colorization.data import pack_region, read_mask, resize_plane
from threat_colorization.model import RegionUNet

FORMAT = "region_lab_unet_v1"


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    return torch.device(name)


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != FORMAT:
        raise ValueError(f"Expected format {FORMAT}, got {ckpt.get('format')}")
    config = ckpt["config"]
    model = RegionUNet(config["base_channels"]).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, config


def infer(model, rgb, mask, size, device):
    """Run inference on one image; return colorized result + meta."""
    inputs, _, meta = pack_region(rgb, mask, size)
    with torch.inference_mode():
        predicted = model(torch.from_numpy(inputs)[None].to(device))[0].cpu().numpy()
    left, top, w, h = meta["packed"]
    x0, y0, x1, y1 = meta["box"]
    support = inputs[1, top:top+h, left:left+w]
    coverage = resize_plane(support, x1-x0, y1-y0)
    ab = np.stack([
        resize_plane(predicted[c, top:top+h, left:left+w] * support, x1-x0, y1-y0)
        / np.maximum(coverage, 1e-8) for c in range(2)
    ], axis=-1) * 128
    lab = rgb_to_lab(rgb[y0:y1, x0:x1])
    lab[..., 1:] = ab
    color = np.rint(lab_to_rgb(lab) * 255).astype(np.uint8)
    # Composite: only threat region changes; background stays original
    result = rgb.copy()
    local_mask = mask[y0:y1, x0:x1]
    result[y0:y1, x0:x1][local_mask] = color[local_mask]
    return result, meta


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic colorized dataset")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Fine-tuned checkpoint (best.pt)")
    parser.add_argument("--projections-dir", type=Path, required=True, help="Directory with CT projection PNGs")
    parser.add_argument("--masks-dir", type=Path, required=True, help="Directory with binary mask PNGs")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--pattern", type=str, default="*.png", help="File pattern for projections")
    args = parser.parse_args()

    device = device_for(args.device)
    model, config = load_model(args.checkpoint, device)
    size = config["size"]

    proj_files = sorted(args.projections_dir.glob(args.pattern))
    if not proj_files:
        raise ValueError(f"No projection files found in {args.projections_dir}")

    args.output.mkdir(parents=True, exist_ok=True)

    for proj_path in proj_files:
        stem = proj_path.stem
        mask_path = args.masks_dir / f"{stem}.png"
        if not mask_path.exists():
            # Try common variations
            for suffix in ["_mask", "_masked", ""]:
                alt = args.masks_dir / f"{stem}{suffix}.png"
                if alt.exists():
                    mask_path = alt
                    break
            else:
                print(f"  Skipping {stem}: no matching mask found")
                continue

        # Load
        rgb = read_image(proj_path)
        # Load mask and resize to match projection
        with Image.open(mask_path) as m:
            mask_img = m.convert("L")
            if mask_img.size != (rgb.shape[1], rgb.shape[0]):
                mask_img = mask_img.resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)
            mask_arr = np.asarray(mask_img)
            if not np.isin(mask_arr, [0, 255]).all():
                raise ValueError(f"{mask_path}: mask must contain only 0 and 255 values")
            mask = mask_arr == 255
            if not mask.any() or mask.all():
                raise ValueError(f"{mask_path}: mask must contain both threat and background")

        # Inference
        result, meta = infer(model, rgb, mask, size, device)

        # Save outputs
        out_dir = args.output / stem
        out_dir.mkdir(parents=True, exist_ok=True)

        # White background version (only threat colored)
        white_bg = np.full_like(rgb, 255)
        white_bg[mask] = result[mask]
        Image.fromarray(white_bg).save(out_dir / "colorized_white.png")

        # RGBA version
        rgba = np.dstack((result, mask.astype(np.uint8) * 255))
        Image.fromarray(rgba).save(out_dir / "colorized_rgba.png")

        # Original for reference
        Image.fromarray(rgb).save(out_dir / "original_ct.png")

        # Metadata
        metadata = {
            "input_projection": str(proj_path.resolve()),
            "input_mask": str(mask_path.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "config": config,
            "roi_box": meta["box"],
            "packed_roi": meta["packed"],
            "note": "Only masked threat region is colorized. Background preserved from original CT.",
        }
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

        print(f"  {stem}: saved to {out_dir}")

    print(f"\nDone. Synthetic dataset in: {args.output}")


if __name__ == "__main__":
    main()