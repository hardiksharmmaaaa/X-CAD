"""Conservative, reproducible preparation of the extracted STCray release."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image, ImageDraw

from .color_data import FIELDS, audit_records, pixel_hash, read_image


def acquisition_group(path, split):
    # Retain object and bag tokens; group ALL clutter/pose/repeat variations.
    match = re.match(r'(.+?)_L\d', path.stem, re.IGNORECASE)
    if match:
        prefix = match[1].casefold()
        prefix = re.sub(r'\d+', lambda m: str(int(m[0])), prefix)
        return 'sequence:' + prefix
    if split == 'test' and re.match(r'\d{4}-\d{2}-\d{2}-', path.stem):
        return 'test-session:' + path.parent.name.casefold() + ':' + path.stem[:10]
    if split == 'test':
        # Some official explosive test files use free-text names. Keep them
        # held out as one conservative class group; do not discard valid scans.
        return 'test-unresolved:' + path.parent.name.casefold()
    raise ValueError('Unrecognized acquisition filename: ' + str(path))


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def inspect_file(item):
    path, split, root = item
    row = dict(image=path.resolve().as_posix(), relative=path.relative_to(root).as_posix(),
               source_split=split, category=path.parent.name, error='')
    try:
        row['original_group'] = acquisition_group(path, split)
        rgb = read_image(path, color_target=True)
        row.update(width=rgb.shape[1], height=rgb.shape[0], mode='RGB', sha256=pixel_hash(rgb))
        thumb = np.asarray(Image.fromarray(rgb).resize((16, 16), Image.Resampling.BILINEAR))
        gray = np.asarray(Image.fromarray(rgb).convert('L').resize((9, 8), Image.Resampling.BILINEAR))
        row['_thumb'] = thumb
        row['_dhash'] = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), 'big')
    except (ValueError, OSError) as exc:
        row['error'] = str(exc)
    return row


def isolate_and_deduplicate(rows, components):
    """Hold out entire connected groups and prefer test copies for duplicates."""
    good = [r for r in rows if not r['error']]
    for row in good:
        row['group_id'] = components.find(row['original_group'])
    test_groups = {r['group_id'] for r in good if r['source_split'] == 'test'}
    kept, excluded, seen = [], [], {}
    for row in sorted(good, key=lambda r: (r['source_split'] != 'test', r['image'])):
        reason = ''
        if row['source_split'] == 'train' and row['group_id'] in test_groups:
            reason = 'training group overlaps held-out test by filename/hash/near-copy'
        elif row['sha256'] in seen:
            reason = 'exact decoded duplicate of ' + seen[row['sha256']]
        if reason:
            excluded.append(dict(image=row['image'], reason=reason))
        else:
            seen[row['sha256']] = row['image']
            kept.append(row)
    excluded.extend(dict(image=r['image'], reason=r['error']) for r in rows if r['error'])
    return kept, excluded


def assign_splits(rows, seed):
    by_class = defaultdict(set)
    for row in rows:
        if row['source_split'] == 'train':
            by_class[row['category']].add(row['group_id'])
    selected = set()
    reserved = {next(iter(groups)) for groups in by_class.values() if len(groups) == 1}
    for category, groups in sorted(by_class.items()):
        groups = sorted(groups)
        if len(groups) < 2:
            continue  # Keep singleton classes in training; report absent validation.
        random.Random(f'{seed}:{category}').shuffle(groups)
        for group in groups:
            if group in reserved:
                continue
            candidate = selected | {group}
            if all(available - candidate for available in by_class.values()):
                selected.add(group)
            if len(selected.intersection(groups)) >= max(1, round(len(groups) * 0.1)):
                break
    for row in rows:
        row['split'] = ('test' if row['source_split'] == 'test' else
                        'val' if row['group_id'] in selected else 'train')
    for category in by_class:
        if 'train' not in {r['split'] for r in rows if r['category'] == category}:
            raise ValueError(f'{category}: grouping removed training coverage')


def write_csv(path, rows, fields):
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def contact_sheet(rows, path):
    canvas = Image.new('RGB', (1000, 180 * len(rows)), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(rows):
        with Image.open(row['image']) as image:
            image.thumbnail((350, 155))
            canvas.paste(image, (0, i * 180 + 20))
        draw.text((365, i * 180 + 35), row['category'] + ' / ' + row['split'], fill='black')
        draw.text((365, i * 180 + 55), Path(row['image']).name, fill='black')
        draw.text((365, i * 180 + 75), row['group_id'], fill='black')
    canvas.save(path)


def prepare(args):
    if any(p.exists() and any(p.iterdir()) for p in (args.output, args.analysis)):
        raise ValueError('Preparation requires new/empty output and analysis directories.')
    args.output.mkdir(parents=True, exist_ok=True)
    args.analysis.mkdir(parents=True, exist_ok=True)
    items = [(p, split, args.source) for split in ('train', 'test')
             for p in sorted((args.source / split).rglob('*.jpg'))]
    if not items or not all((args.source / s).is_dir() for s in ('train', 'test')):
        raise ValueError('Expected nonempty STCray train/ and test/ directories.')
    rows = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        for i, row in enumerate(executor.map(inspect_file, items), 1):
            rows.append(row)
            if i % 2000 == 0:
                print(f'Decoded {i}/{len(items)} images', flush=True)
    components, hashes = Components(), {}
    for row in rows:
        if not row['error']:
            components.find(row['original_group'])
            if row['sha256'] in hashes:
                components.union(row['original_group'], hashes[row['sha256']])
            hashes[row['sha256']] = row['original_group']
    # Candidate retrieval guarantees coverage for dHash Hamming distance <= 3.
    # Tight RGB-thumbnail and aspect-ratio checks reduce unrelated-image matches.
    bands, pairs = defaultdict(list), []
    for i, row in enumerate(rows):
        if row['error']:
            continue
        value = row['_dhash']
        keys = [(band, (value >> (16 * band)) & 65535) for band in range(4)]
        candidates = {j for key in keys for j in bands[key]}
        for j in sorted(candidates):
            other = rows[j]
            if row['original_group'] == other['original_group']:
                continue
            if bin(value ^ other['_dhash']).count('1') > 3:
                continue
            ratio = (row['width'] / row['height']) / (other['width'] / other['height'])
            if not 0.98 < ratio < 1.02:
                continue
            error = float(np.abs(row['_thumb'].astype(float) - other['_thumb']).mean())
            if error <= 3.0:
                components.union(row['original_group'], other['original_group'])
                pairs.append(dict(image=row['image'], other=other['image'], thumbnail_mae=error))
        for key in keys:
            bands[key].append(i)
        if (i + 1) % 5000 == 0:
            print(f'Near-copy screen {i + 1}/{len(rows)}; {len(pairs)} links', flush=True)
    kept, excluded = isolate_and_deduplicate(rows, components)
    # Preserve expensive audit results even if later validation fails.
    write_csv(args.analysis / 'exclusions.csv', excluded, ['image', 'reason'])
    write_csv(args.analysis / 'near_copy_links.csv', pairs, ['image', 'other', 'thumbnail_mae'])
    write_csv(args.analysis / 'decoded_inventory.csv', rows,
              ['image', 'relative', 'source_split', 'category', 'width', 'height', 'mode',
               'sha256', 'original_group', 'group_id', 'error'])
    assign_splits(kept, args.seed)
    records = [dict(image=r['image'], dataset='stcray', group_id=r['group_id'],
                    split=r['split'], sha256=r['sha256']) for r in sorted(kept, key=lambda r: r['image'])]
    audit = audit_records(records)
    write_csv(args.output / 'manifest.csv', records, FIELDS)
    write_csv(args.output / 'groups.csv', records, ['dataset', 'image', 'group_id'])
    (args.output / 'manifest.audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    write_csv(args.analysis / 'data_inventory.csv', rows,
              ['image', 'relative', 'source_split', 'category', 'width', 'height', 'mode',
               'sha256', 'original_group', 'group_id', 'split', 'error'])
    coverage = defaultdict(Counter)
    for row in kept:
        coverage[row['category']][row['split']] += 1
    summary = dict(source_counts=dict(Counter(r['source_split'] for r in rows)),
                   retained_counts=dict(Counter(r['split'] for r in kept)),
                   retained_groups={s: len({r['group_id'] for r in kept if r['split'] == s})
                                    for s in ('train', 'val', 'test')},
                   excluded=len(excluded), invalid=sum(bool(r['error']) for r in rows),
                   near_copy_links=len(pairs), coverage=dict(coverage), seed=args.seed,
                   categories_without_validation=[c for c in coverage if not coverage[c]['val']],
                   fingerprint=audit['fingerprint'],
                   limitation='Filename-derived sequence groups; not verified physical object identity. '
                   'Tight near-copy screen is not exhaustive acquisition matching.')
    (args.analysis / 'data_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    # Small complete groups, covering three different categories for a quick run.
    smoke_groups = set()
    for split in ('train', 'val'):
        grouped = defaultdict(list)
        for row in kept:
            if row['split'] == split:
                grouped[row['group_id']].append(row)
        categories = set()
        for group, members in sorted(grouped.items(), key=lambda x: (len(x[1]), x[0])):
            category = members[0]['category']
            if category not in categories:
                smoke_groups.add(group)
                categories.add(category)
            if len(categories) == 3:
                break
    smoke = [r for r in records if r['group_id'] in smoke_groups and r['split'] != 'test']
    write_csv(args.output / 'smoke_manifest.csv', smoke, FIELDS)
    for split in ('train', 'val'):
        examples = [next(r for r in kept if r['category'] == c and r['split'] == split)
                    for c in sorted(coverage) if coverage[c][split]]
        for start in range(0, len(examples), 6):
            contact_sheet(examples[start:start+6], args.analysis / f'{split}_contact_{start//6:02d}.png')
    print(json.dumps(summary, indent=2), flush=True)
    print('Smoke counts:', dict(Counter(r['split'] for r in smoke)), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('STCray_data'))
    parser.add_argument('--output', type=Path, default=Path('color_dataset/stcray'))
    parser.add_argument('--analysis', type=Path, default=Path('analysis/stcray'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    prepare(args)
    return 0
