#!/usr/bin/env python3
"""
Batch synthetic X-ray dataset generator using X-CLAD v2 pipeline.

Usage:
    python scripts/generate_dataset.py \
        --config config.yaml \
        --backgrounds /path/to/bag_images/ \
        --output /path/to/synthetic_dataset/ \
        --num_samples 10000 \
        --threats knife bomb scissors
"""

import argparse
import json
import os
import random
import sys
import yaml
from pathlib import Path
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import XRayInpainter


def load_backgrounds(background_dir: str, max_images: int = None):
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    paths = sorted([
        p for p in Path(background_dir).rglob("*")
        if p.suffix.lower() in exts
    ])
    if max_images:
        paths = random.sample(paths, min(max_images, len(paths)))
    return paths


def sample_bbox(
    img_size: tuple,
    min_ratio: float = 0.05,
    max_ratio: float = 0.35,
    placement: str = "random",
):
    w, h = img_size
    bw = int(w * random.uniform(min_ratio, max_ratio))
    bh = int(bh := h * random.uniform(min_ratio, max_ratio))

    if placement == "center":
        cx, cy = w // 2, h // 2
    elif placement == "clutter-biased":
        cx = int(w * random.uniform(0.2, 0.8))
        cy = int(h * random.uniform(0.2, 0.8))
    else:
        cx = random.randint(bw // 2, w - bw // 2)
        cy = random.randint(bh // 2, h - bh // 2)

    x1 = max(0, cx - bw // 2)
    y1 = max(0, cy - bh // 2)
    x2 = min(w, x1 + bw)
    y2 = min(h, y1 + bh)
    return [x1, y1, x2, y2]


def main():
    parser = argparse.ArgumentParser(description="X-CLAD v2 Batch Dataset Generator")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config YAML")
    parser.add_argument("--backgrounds", type=str, required=True, help="Directory of background X-ray images")
    parser.add_argument("--output", type=str, required=True, help="Output directory for synthetic dataset")
    parser.add_argument("--num_samples", type=int, default=1000, help="Number of synthetic images to generate")
    parser.add_argument("--threats", type=str, nargs="+", default=None, help="Threat classes to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    gen_cfg = config.get("generation", {})
    strengths = gen_cfg.get("strengths", [0.6])
    threats_cfg = gen_cfg.get("threats", {})

    if args.threats:
        selected_threats = {t: threats_cfg[t] for t in args.threats if t in threats_cfg}
    else:
        selected_threats = threats_cfg

    weights = [v.get("weight", 1.0) for v in selected_threats.values()]
    threat_names = list(selected_threats.keys())

    output_dir = Path(args.output)
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    background_paths = load_backgrounds(args.backgrounds)
    print(f"Loaded {len(background_paths)} background images")

    inpainter = XRayInpainter(
        model_id=config["pipeline"]["model"]["model_id"],
        device=config["pipeline"]["model"].get("device", "cuda"),
        dtype=config["pipeline"]["model"].get("dtype", "auto"),
        enable_cpu_offload=config["pipeline"]["model"].get("enable_cpu_offload", True),
        lora_weights=config["pipeline"]["model"].get("lora_weights"),
    )

    metadata = []
    class_id_map = {name: i for i, name in enumerate(threat_names)}

    for i in tqdm(range(args.num_samples), desc="Generating"):
        bg_path = random.choice(background_paths)
        bg = Image.open(bg_path).convert("RGB")

        threat_name = random.choices(threat_names, weights=weights, k=1)[0]
        threat_prompt = random.choice(selected_threats[threat_name]["prompts"])
        strength = random.choice(strengths)
        box_coords = sample_bbox(
            bg.size,
            min_ratio=gen_cfg.get("bbox_strategy", {}).get("min_size_ratio", 0.05),
            max_ratio=gen_cfg.get("bbox_strategy", {}).get("max_size_ratio", 0.35),
            placement=gen_cfg.get("bbox_strategy", {}).get("placement", "random"),
        )

        use_car = config["pipeline"].get("car", {}).get("enabled", True)
        use_bom = config["pipeline"].get("bom", {}).get("enabled", True) and (
            random.random() < gen_cfg.get("bbox_strategy", {}).get("occlusion_ratio", 0.4)
        )

        try:
            result = inpainter(
                background=bg,
                threat_prompt=threat_prompt,
                box_coords=box_coords,
                strength=strength,
                steps=config["pipeline"]["inpaint"].get("num_inference_steps", 40),
                guidance=config["pipeline"]["inpaint"].get("guidance_scale", 7.5),
                max_sequence_length=config["pipeline"]["inpaint"].get("max_sequence_length", 512),
                feather_px=config["pipeline"]["composite"].get("feather_px", 25),
                use_car=use_car,
                use_bom=use_bom,
            )
        except Exception as e:
            print(f"Error generating sample {i}: {e}")
            continue

        refined_bbox = result.refined_bbox or box_coords
        filename = f"synth_{i:06d}"
        img_save_path = images_dir / f"{filename}.png"
        result.image.save(img_save_path)

        if config.get("dataset", {}).get("save_annotations", True):
            fmt = config.get("dataset", {}).get("annotation_format", "yolo")
            if fmt == "yolo":
                w, h = bg.size
                dw, dh = 1.0 / w, 1.0 / h
                cx = (refined_bbox[0] + refined_bbox[2]) / 2.0 * dw
                cy = (refined_bbox[1] + refined_bbox[3]) / 2.0 * dh
                bw = (refined_bbox[2] - refined_bbox[0]) * dw
                bh = (refined_bbox[3] - refined_bbox[1]) * dh
                label_line = f"{class_id_map[threat_name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
                with open(labels_dir / f"{filename}.txt", "w") as f:
                    f.write(label_line)
            elif fmt == "json":
                metadata.append({
                    "filename": f"{filename}.png",
                    "class": threat_name,
                    "class_id": class_id_map[threat_name],
                    "bbox": refined_bbox,
                    "prompt": threat_prompt,
                    "strength": strength,
                    "background": str(bg_path),
                })

    if metadata:
        with open(output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

    print(f"Generated {args.num_samples} synthetic images in {output_dir}")
    print(f"Classes: {threat_names}")


if __name__ == "__main__":
    main()
