"""Prepare threat data manifests for the UNET transfer learning experiment.

Usage:
    python prepare_threat_data.py --threat wrench --xray-dir ../CT_Volumes/wrench-images --manifest-out data/threat_manifests/wrench.json
    python prepare_threat_data.py --threat threat_3 --xray-dir ../CT_Volumes/threat3-images --manifest-out data/threat_manifests/threat_3.json --generate-masks
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent


def pixel_hash(rgb):
    """Hash decoded pixels, including the array shape."""
    digest = hashlib.sha256(str(rgb.shape).encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def mask_hash(mask):
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def read_image(path):
    """Read a single-frame 8-bit grayscale/RGB image as RGB."""
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1 or image.mode not in ("L", "RGB"):
            raise ValueError(f"{path}: expected a single 8-bit L/RGB image without transparency.")
        if image.getexif().get(274, 1) != 1:
            raise ValueError(f"{path}: normalize EXIF orientation before indexing.")
        rgb = np.asarray(image.convert("RGB")).copy()
    return rgb


def read_mask(path, shape):
    with Image.open(path) as image:
        array = np.asarray(image)
        if image.mode != 'L' or array.shape != shape or not np.isin(array, [0, 255]).all():
            raise ValueError(f'{path}: expected an original-size grayscale PNG with only 0/255 values.')
    mask = array == 255
    if not mask.any() or mask.all():
        raise ValueError(f'{path}: mask must contain threat AND background; full-image masks are forbidden.')
    return mask


def generate_masks_sam(image_dir, mask_dir, checkpoint_path=None):
    """Generate binary masks: uniform-background threshold first, SAM fallback.

    The threat must be foreground and the background must remain in the mask
    (full-image masks are rejected by read_mask), so every strategy keeps both.
    """
    image_files = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png")) + sorted(image_dir.glob("*.jpeg"))
    mask_dir.mkdir(parents=True, exist_ok=True)

    def threshold_mask(rgb):
        """Uniform-background mask: background sampled from the image corners."""
        gray = rgb.astype(np.float32).mean(axis=2)
        corners = np.array([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]], dtype=np.float32)
        bg = np.median(corners, axis=0)
        corner_gray = corners.mean(axis=1)
        # Background must be uniform (low spread) for thresholding to be valid.
        if float(np.std(corner_gray)) > 12.0:
            return None
        dist = np.linalg.norm(rgb.astype(np.float32) - bg[None, None, :], axis=2)
        mask = dist > 30.0
        coverage = float(mask.mean())
        if not 0.001 < coverage < 0.85:
            return None
        return mask

    def sam_mask(rgb):
        if checkpoint_path is None:
            checkpoint = ROOT.parent / "threat_colorization" / "weights" / "sam_vit_b_01ec64.pth"
        else:
            checkpoint = checkpoint_path
        if not Path(checkpoint).exists():
            return None
        try:
            from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
        except ImportError:
            return None
        import torch
        sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
        sam.to(device="cuda" if torch.cuda.is_available() else "cpu")
        generator = SamAutomaticMaskGenerator(sam)
        found = generator.generate(rgb)
        del sam
        if not found:
            return None
        # Largest mask that is not background-sized (background covers most pixels).
        total = rgb.shape[0] * rgb.shape[1]
        candidates = [m for m in found if 0.001 < m["area"] / total < 0.85]
        if not candidates:
            return None
        return max(candidates, key=lambda m: m["area"])["segmentation"]

    generated = 0
    source = 'existing masks reused'
    for img_path in image_files:
        mask_path = mask_dir / f"{img_path.stem}.png"
        if mask_path.exists():
            generated += 1
            continue
        rgb = read_image(img_path)
        mask = threshold_mask(rgb)
        source = "threshold strategy"
        if mask is None:
            mask = sam_mask(rgb)
            source = "sam strategy"
        if mask is None:
            print(f"WARNING: could not generate a mask for {img_path.name}; create it manually.")
            continue
        mask_img = Image.fromarray((np.asarray(mask, dtype=bool) * 255).astype(np.uint8))
        mask_img.save(mask_path)
        generated += 1
        if generated % 10 == 0:
            print(f"  masks generated: {generated}/{len(image_files)}")

    print(f"Generated/verified {generated} masks in {mask_dir} ({source})")


def auto_group_images(records, threat_name):
    """Heuristically group images by visual similarity / session.
    For now, group sequentially every N images as a simple heuristic.
    User should review and adjust groups manually for proper split integrity.
    """
    # Simple heuristic: group every 4-6 images (simulating view bursts)
    group_size = 5
    groups = []
    for i in range(0, len(records), group_size):
        group = records[i:i+group_size]
        # Keep even a trailing singleton: every record must belong to a group so
        # every record receives an explicit split (dropping it would silently
        # leave that record on its default 'train' split).
        if len(group) >= 1:
            groups.append(group)
    return groups


def assign_splits_by_group(groups, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Assign whole groups to train/val/test splits."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    random.seed(seed)
    group_indices = list(range(len(groups)))
    random.shuffle(group_indices)

    n_train = int(len(groups) * train_ratio)
    n_val = int(len(groups) * val_ratio)
    # Remainder goes to test

    split_assignments = {}
    for idx, g_idx in enumerate(group_indices):
        if idx < n_train:
            split_assignments[g_idx] = 'train'
        elif idx < n_train + n_val:
            split_assignments[g_idx] = 'val'
        else:
            split_assignments[g_idx] = 'test'

    return split_assignments


def prepare_threat_data(threat_name, xray_dir, manifest_out, mask_dir=None, generate_masks=False,
                        sam_checkpoint=None, assume_reviewed=False, all_test=False,
                        near_dup_threshold=0.5):
    """Prepare a frozen manifest for a single threat class.

    all_test=True marks every record as split=test: the directory is an
    inference-only test set (e.g. CT volume slices) that must never be trained on.

    near_dedup: images whose mean pixel difference vs an already-kept image
    (on a 1/8-resolution copy) is below near_dup_threshold are dropped as
    re-exports/annotation-only variants. 0 disables the check.
    """
    xray_dir = Path(xray_dir).resolve()
    manifest_out = Path(manifest_out).resolve()

    if not xray_dir.exists():
        raise ValueError(f"X-ray directory not found: {xray_dir}")

    # Find image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')
    image_files = sorted([f for f in xray_dir.iterdir() if f.suffix.lower() in image_extensions])

    if not image_files:
        raise ValueError(f"No images found in {xray_dir}")

    print(f"Found {len(image_files)} images for threat '{threat_name}'")

    # Determine mask directory
    if mask_dir is None:
        mask_dir = ROOT / "data" / "masks" / threat_name
    else:
        mask_dir = Path(mask_dir).resolve()

    if generate_masks:
        print("Generating masks with SAM...")
        generate_masks_sam(xray_dir, mask_dir, sam_checkpoint)

    # Ensure mask directory exists
    mask_dir.mkdir(parents=True, exist_ok=True)

    records = []
    seen_hashes = set()
    kept_sigs = []  # (id, path, 1/8-res pixels) of every kept image, for near-dup check
    problems = []

    for i, img_path in enumerate(image_files):
        try:
            rgb = read_image(img_path)
            img_hash = pixel_hash(rgb)

            if img_hash in seen_hashes:
                problems.append(f"Duplicate image hash: {img_path.name}")
                continue
            seen_hashes.add(img_hash)

            # Near-duplicate content: re-exported CT slices often repeat the same
            # slice with only a burned-in annotation differing (~1000 px of 5M).
            # Keep the first occurrence of each visually unique image.
            if near_dup_threshold > 0:
                sig = rgb[::8, ::8]
                near_dup_of = None
                for kept_id, kept_path, kept_sig in kept_sigs:
                    if kept_sig.shape != sig.shape:
                        continue
                    diff = float(np.abs(kept_sig.astype(np.int16) - sig.astype(np.int16)).mean())
                    if diff < near_dup_threshold:
                        near_dup_of = (kept_path.name, kept_id, diff)
                        break
                if near_dup_of is not None:
                    problems.append(
                        f"Near-duplicate of {near_dup_of[0]} (kept id {near_dup_of[1]}): "
                        f"mean pixel diff {near_dup_of[2]:.3f} < {near_dup_threshold}"
                    )
                    continue
                kept_sigs.append((f"{i:03d}", img_path, sig))

            # Expected mask path
            mask_path = mask_dir / f"{img_path.stem}.png"
            if not mask_path.exists():
                problems.append(f"Missing mask for {img_path.name} (expected {mask_path})")
                continue

            mask = read_mask(mask_path, rgb.shape[:2])
            mask_digest = mask_hash(mask)

            # Relative paths are stored against the X-CAD workspace root so both
            # UNET_exp and threat_colorization consumers can resolve them.
            rel_image = os.path.relpath(img_path, ROOT.parent).replace('\\', '/')
            rel_mask = os.path.relpath(mask_path, ROOT.parent).replace('\\', '/')

            records.append({
                "id": f"{i:03d}",
                "threat": threat_name,
                "image": rel_image,
                "mask": rel_mask,
                "image_sha256": img_hash,
                "mask_sha256": mask_digest,
                "status": "reviewed" if assume_reviewed else "pending",
                "group_id": f"{threat_name}_group_{i//5:02d}",  # Temporary, will be reassigned
                "split": "train",     # Will be reassigned
                "width": rgb.shape[1],
                "height": rgb.shape[0],
                "reviewer": ("imported masks; previously reviewed upstream" if assume_reviewed
                             else "auto-generated; requires manual review")
            })

        except Exception as e:
            problems.append(f"{img_path.name}: {e}")

    if problems:
        print(f"WARNING: {len(problems)} issues found:")
        for p in problems[:10]:
            print(f"  - {p}")
        if len(problems) > 10:
            print(f"  ... and {len(problems) - 10} more")

    if not records:
        raise ValueError("No valid image/mask pairs found. Check your data.")

    # Auto-group and assign splits (or mark everything as held-out test)
    groups = auto_group_images(records, threat_name)
    if all_test:
        split_assignments = {i: 'test' for i in range(len(groups))}
    else:
        split_assignments = assign_splits_by_group(groups)

    # Reassign group_ids and splits
    for group_idx, group_records in enumerate(groups):
        split = split_assignments[group_idx]
        group_id = f"{threat_name}_session_{group_idx:02d}"
        for rec in group_records:
            rec["group_id"] = group_id
            rec["split"] = split

    # Inference-only test sets: every record is held out, no exceptions.
    if all_test:
        for rec in records:
            rec["split"] = "test"

    # Sort by image path for reproducibility
    records.sort(key=lambda r: r["image"])

    # Count splits
    split_counts = {"train": 0, "val": 0, "test": 0}
    for r in records:
        split_counts[r["split"]] += 1

    manifest = {
        "version": 2,
        "purpose": "multi_threat_transfer_experiment",
        "threat": threat_name,
        "expected_count": len(records),
        "split_policy": ("Inference-only test set: every record is split=test; these images are "
                         "never used for training or validation."
                         if all_test else
                         "Group-based (heuristic view bursts); whole groups assigned to splits. Review groups manually."),
        "split_counts": split_counts,
        "records": records
    }

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open('w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)

    print(f"\nManifest written: {manifest_out}")
    print(f"Total records: {len(records)}")
    print(f"Splits: train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']}")
    print(f"Groups: {len(groups)}")

    if any(r["status"] == "pending" for r in records):
        print("\nWARNING: masks are marked 'pending' review. Please:")
        print("  1. Visually verify each mask matches the threat region")
        print("  2. Update status to 'reviewed' in the manifest")
        print("  3. Adjust group_ids if images from same physical session are split across groups")

    return manifest


def validate_manifest(manifest_path):
    """Validate an existing manifest - check hashes, mask integrity."""
    manifest_path = Path(manifest_path).resolve()
    with manifest_path.open('r', encoding='utf-8') as f:
        manifest = json.load(f)

    records = manifest.get('records', [])
    problems = []

    for row in records:
        # Manifest paths are relative to the X-CAD workspace root (UNET_exp/..).
        img_path = (ROOT.parent / row['image']).resolve() if not Path(row['image']).is_absolute() else Path(row['image'])
        mask_path = (ROOT.parent / row['mask']).resolve() if not Path(row['mask']).is_absolute() else Path(row['mask'])

        if not img_path.exists():
            problems.append(f"Missing image: {img_path}")
            continue

        rgb = read_image(img_path)
        img_hash = pixel_hash(rgb)

        if img_hash != row['image_sha256']:
            problems.append(f"Image changed: {row['image']}")

        if not mask_path.exists():
            problems.append(f"Missing mask: {mask_path}")
            continue

        mask = read_mask(mask_path, rgb.shape[:2])
        mask_digest = mask_hash(mask)

        if mask_digest != row.get('mask_sha256'):
            problems.append(f"Mask changed: {row['mask']}")

        if row['status'] != 'reviewed':
            problems.append(f"Mask not reviewed: {row['id']} ({row['image']})")

    if problems:
        print(f"VALIDATION FAILED: {len(problems)} issues")
        for p in problems:
            print(f"  - {p}")
        return False
    else:
        print(f"VALIDATION PASSED: {len(records)} records, all hashes match, all masks reviewed")
        split_counts = {}
        for r in records:
            split_counts[r['split']] = split_counts.get(r['split'], 0) + 1
        print(f"Splits: {split_counts}")
        return True


def main():
    parser = argparse.ArgumentParser(description="Prepare threat data manifests for UNET transfer experiment")
    subparsers = parser.add_subparsers(dest='command', required=True)

    # Prepare command
    prep = subparsers.add_parser('prepare', help='Create new manifest from X-ray images')
    prep.add_argument('--threat', required=True, help='Threat class name (e.g., wrench, threat_3)')
    prep.add_argument('--xray-dir', required=True, type=Path, help='Directory containing X-ray images')
    prep.add_argument('--manifest-out', required=True, type=Path, help='Output manifest JSON path')
    prep.add_argument('--mask-dir', type=Path, help='Directory containing binary masks (default: data/masks/<threat>)')
    prep.add_argument('--generate-masks', action='store_true', help='Auto-generate masks using SAM')
    prep.add_argument('--sam-checkpoint', type=Path, help='Path to SAM checkpoint (default: ../threat_colorization/weights/sam_vit_b_01ec64.pth)')
    prep.add_argument('--assume-reviewed', action='store_true',
                      help='Mark imported pre-reviewed masks as reviewed instead of pending')
    prep.add_argument('--all-test', action='store_true',
                      help='Mark every record split=test: inference-only test set (e.g. CT volume slices), never trained on')
    prep.add_argument('--near-dup-threshold', type=float, default=0.5,
                      help='Drop images whose mean pixel diff vs an already-kept image (1/8 resolution) is below '
                           'this value; catches re-exported CT slices that differ only in an annotation. 0 disables. '
                           'Default: 0.5')

    # Validate command
    val = subparsers.add_parser('validate', help='Validate existing manifest')
    val.add_argument('--manifest', required=True, type=Path, help='Manifest JSON to validate')

    args = parser.parse_args()

    if args.command == 'prepare':
        prepare_threat_data(
            threat_name=args.threat,
            xray_dir=args.xray_dir,
            manifest_out=args.manifest_out,
            mask_dir=args.mask_dir,
            generate_masks=args.generate_masks,
            sam_checkpoint=args.sam_checkpoint,
            assume_reviewed=args.assume_reviewed,
            all_test=args.all_test,
            near_dup_threshold=args.near_dup_threshold
        )
    elif args.command == 'validate':
        validate_manifest(args.manifest)


if __name__ == '__main__':
    main()