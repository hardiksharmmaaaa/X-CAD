"""Color-space conversion, source indexing and paired colorization datasets."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
FIELDS = ['image', 'dataset', 'group_id', 'split', 'sha256']
RGB_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                    [0.2126729, 0.7151522, 0.0721750],
                    [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
WHITE = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb):
    """sRGB uint8 HWC -> physical CIE Lab float32, D65 white."""
    value = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ RGB_XYZ.T) / WHITE
    delta = 6 / 29
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3 * delta ** 2) + 4 / 29)
    return np.stack((116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])), axis=-1).astype(np.float32)


def lab_to_rgb(lab):
    """Physical CIE Lab -> clipped sRGB float32 in [0, 1]."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    f = np.stack((fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200), axis=-1)
    delta = 6 / 29
    xyz = np.where(f > delta, f ** 3, 3 * delta ** 2 * (f - 4 / 29)) * WHITE
    linear = xyz @ np.linalg.inv(RGB_XYZ).T
    srgb = np.where(linear <= 0.0031308, 12.92 * linear,
                    1.055 * np.maximum(linear, 0) ** (1 / 2.4) - 0.055)
    return np.clip(srgb, 0, 1).astype(np.float32)


def read_image(path, color_target=False):
    with Image.open(path) as image:
        if getattr(image, 'n_frames', 1) != 1 or image.mode not in ('L', 'RGB'):
            raise ValueError(f'{path}: expected a single 8-bit L/RGB image without transparency.')
        # Reject orientation tags rather than silently pairing rotated pixels incorrectly.
        if image.getexif().get(274, 1) != 1:
            raise ValueError(f'{path}: normalize EXIF orientation before indexing.')
        rgb = np.asarray(image.convert('RGB')).copy()
    if color_target and np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2]):
        raise ValueError(f'{path}: grayscale target has no colors to learn; use original color scans.')
    return rgb


def pixel_hash(rgb):
    digest = hashlib.sha256(str(rgb.shape).encode('ascii'))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def image_files(root):
    root = Path(root).resolve()
    if not root.exists():
        raise ValueError(f'Input does not exist: {root}')
    files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS) if root.is_dir() else [root]
    if not files:
        raise ValueError(f'No supported images in {root}')
    return files


def audit_records(records, require_training=True):
    groups, paths, hashes = {}, set(), {}
    counts = defaultdict(Counter)
    for index, record in enumerate(records, 1):
        if any(not str(record.get(key, '')).strip() for key in FIELDS[:-1]):
            raise ValueError(f'Row {index}: image, dataset, group_id and split must be filled.')
        split, dataset = record['split'], record['dataset']
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Row {index}: split must be train, val or test.')
        path = Path(record['image']).resolve()
        if path in paths:
            raise ValueError(f'Duplicate image path: {path}')
        paths.add(path)
        group = (dataset, record['group_id'])
        if group in groups and groups[group] != split:
            raise ValueError(f'Group leakage across splits: {group}')
        groups[group] = split
        rgb = read_image(path, color_target=True)
        digest = pixel_hash(rgb)
        if record.get('sha256') and record['sha256'] != digest:
            raise ValueError(f'Image content changed since indexing: {path}')
        if digest in hashes:
            raise ValueError(f'Duplicate decoded image: {path} and {hashes[digest]}')
        hashes[digest] = str(path)
        record.update(image=str(path), sha256=digest)
        counts[dataset][split] += 1
        if index % 1000 == 0:
            print(f'Audited {index} color images', flush=True)
    if not records:
        raise ValueError('Manifest contains no images.')
    if require_training:
        for dataset, splits in counts.items():
            if not splits['train'] or not splits['val']:
                raise ValueError(f'{dataset}: independent train and val groups are required.')
    fingerprint = hashlib.sha256(json.dumps(sorted(records, key=lambda r: r['image']),
                                            sort_keys=True).encode('utf-8')).hexdigest()
    return {'records': records, 'counts': dict(counts), 'styles': sorted(counts),
            'fingerprint': fingerprint, 'group_count': len(groups),
            'note': 'Exact duplicates checked. Related acquisitions need reviewed group metadata.'}


def load_manifest(path, require_training=True):
    path = Path(path).resolve()
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS[:-1]).issubset(reader.fieldnames or []):
            raise ValueError('Manifest needs image,dataset,group_id,split columns.')
        records = [{key: (row.get(key) or '').strip() for key in FIELDS} for row in reader]
    for record in records:
        if record['image']:
            record['image'] = str((path.parent / record['image']).resolve())
    return audit_records(records, require_training)


def prepare(args):
    target = args.output.resolve()
    audit_path = target.with_suffix('.audit.json')
    if target.exists() or audit_path.exists():
        raise ValueError('Choose a new manifest filename; existing files are not overwritten.')
    mapping = {}
    if args.groups:
        with args.groups.open(newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            if not {'dataset', 'image', 'group_id'}.issubset(reader.fieldnames or []):
                raise ValueError('Group CSV needs dataset,image,group_id.')
            for row in reader:
                key = (row['dataset'].strip(), row['image'].strip().replace('\\', '/'))
                if key in mapping or not row['group_id'].strip():
                    raise ValueError(f'Duplicate or blank group mapping: {key}')
                mapping[key] = row['group_id'].strip()
    records = []
    for dataset, split, directory in args.source:
        if split not in ('train', 'val', 'test'):
            raise ValueError('Source split must be train, val or test.')
        root = Path(directory).resolve()
        if not root.is_dir():
            raise ValueError(f'Source must be an extracted image directory: {root}')
        for path in image_files(root):
            relative = path.relative_to(root).as_posix()
            group = mapping.get((dataset, path.as_posix()), mapping.get((dataset, relative)))
            if args.independent_images:
                group = hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:24]
            if not group:
                raise ValueError(f'No reviewed group mapping for {dataset}: {relative}')
            records.append(dict(image=str(path), dataset=dataset, group_id=group, split=split, sha256=''))
    # Check original source split isolation before assigning training groups to validation.
    source_groups = {}
    for row in records:
        key = (row['dataset'], row['group_id'])
        if key in source_groups and source_groups[key] != row['split']:
            raise ValueError(f'Group leakage in supplied source splits: {key}')
        source_groups[key] = row['split']
    if args.val_fraction:
        for dataset in sorted({row['dataset'] for row in records}):
            if any(row['dataset'] == dataset and row['split'] == 'val' for row in records):
                continue
            groups = sorted({row['group_id'] for row in records if row['dataset'] == dataset and row['split'] == 'train'})
            if len(groups) < 2:
                raise ValueError(f'{dataset}: at least two independent training groups are required.')
            random.Random(f'{args.seed}:{dataset}').shuffle(groups)
            selected = set(groups[:max(1, min(len(groups) - 1, round(len(groups) * args.val_fraction)))])
            for row in records:
                if row['dataset'] == dataset and row['split'] == 'train' and row['group_id'] in selected:
                    row['split'] = 'val'
    audit = audit_records(records)
    audit['grouping'] = 'reviewed independent images' if args.independent_images else str(args.groups.resolve())
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    audit_path.write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(f'Prepared {len(records)} images: {target}', flush=True)


def pack_image(rgb, size):
    height, width = rgb.shape[:2]
    scale = min(size / height, size / width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    top, left = (size - h) // 2, (size - w) // 2
    resized = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR))
    lab = rgb_to_lab(resized)
    light = np.ones((1, size, size), np.float32)
    chroma = np.zeros((2, size, size), np.float32)
    valid = np.zeros((1, size, size), np.float32)
    light[0, top:top+h, left:left+w] = lab[..., 0] / 50 - 1
    chroma[:, top:top+h, left:left+w] = lab[..., 1:].transpose(2, 0, 1) / 128
    valid[:, top:top+h, left:left+w] = 1
    return light, chroma, valid, (top, left, h, w)


class ColorDataset(Dataset):
    def __init__(self, records, styles, size, augment=False):
        self.records, self.styles, self.size, self.augment = records, styles, size, augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        light, chroma, valid, _ = pack_image(read_image(row['image'], color_target=True), self.size)
        if self.augment:
            for axis in (1, 2):
                if random.random() < 0.5:
                    light, chroma, valid = [np.flip(a, axis) for a in (light, chroma, valid)]
        return (torch.from_numpy(light.copy()), torch.from_numpy(chroma.copy()),
                torch.from_numpy(valid.copy()), self.styles.index(row['dataset']))


def seed_worker(worker_id):
    random.seed(torch.initial_seed() % (2 ** 32))
