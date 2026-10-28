"""Frozen training manifest and strictly foreground-only preprocessing."""
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]

from .color_space import lab_to_rgb, pixel_hash, read_image, rgb_to_lab


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def mask_hash(mask):
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def read_mask(path, shape):
    with Image.open(path) as image:
        array = np.asarray(image)
        if image.mode != 'L' or array.shape != shape or not np.isin(array, [0, 255]).all():
            raise ValueError(f'{path}: expected an original-size grayscale PNG with only 0/255 values.')
    mask = array == 255
    if not mask.any() or mask.all():
        raise ValueError(f'{path}: mask must contain threat AND background; full-image masks are forbidden.')
    return mask


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Manifest already exists; it is not overwritten.')
    with source.open(newline='', encoding='utf-8-sig') as handle:
        original = list(csv.DictReader(handle))
    if len(original) != 52:
        raise ValueError(f'Expected the original 52 images, got {len(original)}.')
    records, seen = [], set()
    for i, old in enumerate(original):
        image = (source.parent / old['image']).resolve()
        rgb = read_image(image, color_target=True)
        digest = pixel_hash(rgb)
        if digest != old['sha256'] or digest in seen:
            raise ValueError(f'Changed or duplicated original: {image}')
        seen.add(digest)
        import os
        records.append(dict(id=f'{i:03d}', image=os.path.relpath(image, ROOT).replace('\\', '/'),
                            mask=f'masks/{image.stem}.png', image_sha256=digest,
                            mask_sha256=None, status='pending', width=rgb.shape[1], height=rgb.shape[0]))
    write_json(output, dict(version=1, purpose='training_only', expected_count=52,
                            split_policy='All original 52 images train. No validation/test split.',
                            records=records))
    return records


def load_records(manifest, require_masks=True):
    payload = json.loads(Path(manifest).read_text(encoding='utf-8'))
    records = payload['records']
    if payload.get('purpose') != 'training_only' or len(records) != 52 or payload.get('expected_count') != 52:
        raise ValueError('Training requires the frozen 52-image training-only manifest.')
    seen, problems = set(), []
    for row in records:
        rgb = read_image(ROOT / row['image'], color_target=True)
        digest = pixel_hash(rgb)
        if digest != row['image_sha256'] or digest in seen:
            raise ValueError(f'Changed or duplicated training image: {row["image"]}')
        seen.add(digest)
        if require_masks:
            try:
                mask = read_mask(ROOT / row['mask'], rgb.shape[:2])
                if row['status'] != 'reviewed' or row.get('mask_sha256') != mask_hash(mask):
                    raise ValueError('Mask is unreviewed or changed since review.')
            except (ValueError, FileNotFoundError) as exc:
                problems.append(f'{row["id"]}: {exc}')
    if problems:
        raise ValueError(f'{len(problems)}/52 threat masks need creation/review. Training cannot use whole images.\n'
                         + '\n'.join(problems[:6]))
    return records


def resize_plane(array, width, height):
    return np.asarray(Image.fromarray(np.asarray(array, np.float32)).resize(
        (width, height), Image.Resampling.BILINEAR)).copy()


def pack_region(rgb, mask, size=256):
    """Crop first. Mask-weighted resampling prevents outside colors leaking in."""
    if size < 32 or mask.shape != rgb.shape[:2] or not mask.any() or mask.all():
        raise ValueError('Need size >=32 and a nonempty, non-full-image mask matching the image.')
    ys, xs = np.where(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)
    local = mask[y0:y1, x0:x1].astype(np.float32)
    lab = rgb_to_lab(rgb[y0:y1, x0:x1])
    scale = min(size / local.shape[0], size / local.shape[1])
    h, w = max(1, round(local.shape[0]*scale)), max(1, round(local.shape[1]*scale))
    top, left = (size-h)//2, (size-w)//2
    coverage = resize_plane(local, w, h)
    valid = coverage >= 0.5
    if not valid.any():
        raise ValueError('Threat disappears at this training resolution.')
    resized = np.stack([resize_plane(lab[..., c] * local, w, h) / np.maximum(coverage, 1e-8)
                        for c in range(3)], axis=-1)
    inputs = np.zeros((2, size, size), np.float32)
    inputs[0] = 1  # Neutral white outside the threat, including holes and padding.
    target = np.zeros((2, size, size), np.float32)
    inputs[0, top:top+h, left:left+w] = np.where(valid, resized[..., 0]/50-1, 1)
    inputs[1, top:top+h, left:left+w] = valid
    target[:, top:top+h, left:left+w] = np.where(valid[None], resized[..., 1:].transpose(2, 0, 1)/128, 0)
    return inputs, target, dict(box=[x0, y0, x1, y1], packed=[left, top, w, h])


class RegionDataset(Dataset):
    def __init__(self, records, size=256, augment=True):
        self.augment = augment
        self.samples = []
        for row in records:
            rgb = read_image(ROOT / row['image'], color_target=True)
            mask = read_mask(ROOT / row['mask'], rgb.shape[:2])
            inputs, target, _ = pack_region(rgb, mask, size)
            self.samples.append((inputs, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        inputs, target = self.samples[index]
        if self.augment:
            for axis in (1, 2):
                if random.random() < 0.5:
                    inputs, target = np.flip(inputs, axis), np.flip(target, axis)
        return torch.from_numpy(inputs.copy()), torch.from_numpy(target.copy())
