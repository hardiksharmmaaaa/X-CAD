"""Read-only comparison of an app result with independent shared-model inference.

Run from app/: python -B tests/audit_colorization.py --source-id <asset UUID>
Prints JSON; does not change images, checkpoints, the database or the website.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[2] / '2D_colorization'))
from backend.imaging import decode
from colorization.color_data import read_image, pack_image, pixel_hash, lab_to_rgb
from colorization.learned_colors import load_checkpoint, infer_image


def difference(a, b):
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {'identical': bool(np.array_equal(a, b)), 'max_channel_difference_0_255': int(delta.max()),
            'mean_absolute_channel_difference': float(delta.mean()),
            'different_pixels': int(np.any(delta, axis=-1).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-id', required=True)
    args = parser.parse_args()
    db = sqlite3.connect(f'{(ROOT / "storage/studio.sqlite3").as_uri()}?mode=ro', uri=True)
    assets = [json.loads(row[0]) for row in db.execute('SELECT data FROM assets')]
    db.close()
    source = next(a for a in assets if a['id'] == args.source_id and a['role'] == 'threat')
    outputs = [a for a in assets if a['role'] == 'colorized' and a['source_id'] == source['id']]
    output = outputs[-1]
    source_dir = ROOT / 'storage' / source['id']
    normalized = read_image(source_dir / 'normalized.png')
    with Image.open(source_dir / 'original.bin') as image:
        original_metadata = dict(mode=image.mode, size=list(image.size),
                                 orientation=image.getexif().get(274, 1),
                                 has_icc=bool(image.info.get('icc_profile')))
        raw_rgb = np.asarray(image.convert('RGB')).copy()
    decoded, alpha = decode((source_dir / 'original.bin').read_bytes())
    checkpoint_path = ROOT.parents[1] / 'outputs/knife_scratch_256_seed42/best.pt'
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, checkpoint = load_checkpoint(checkpoint_path)
    model.to(device).eval()
    config = checkpoint['config']
    style_id = config['styles'].index('knife_xray')
    direct = infer_image(model, normalized, config['size'], style_id, device)
    saved = read_image(ROOT / 'storage' / output['id'] / 'image.png')
    manifest_path = ROOT.parents[1] / 'color_dataset/knife_manifest.csv'
    with manifest_path.open(newline='', encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    actual_hash = pixel_hash(normalized)
    exact_matches = [r['image'] for r in records if r['sha256'] == actual_hash]
    checks = []
    metrics_dir = ROOT.parents[1] / 'outputs/knife_scratch_test'
    metrics = json.loads((metrics_dir / 'metrics.json').read_text())
    # Reproduce evaluation at its original model resolution, avoiding a misleading
    # comparison to full-resolution infer_image's upsampled chroma.
    for example in metrics['examples']:
        filename = example['image'].replace('\\', '/').split('/')[-1]
        path = ROOT.parents[1] / 'knife-xray' / filename
        rgb = read_image(path)
        light, _, _, (top, left, h, w) = pack_image(rgb, config['size'])
        with torch.inference_mode():
            ab = model(torch.from_numpy(light)[None].to(device), torch.tensor([style_id], device=device))[0].cpu().numpy()
        luminance = (light[0] + 1) * 50
        prediction = np.rint(lab_to_rgb(np.dstack([luminance, ab.transpose(1, 2, 0) * 128])) * 255).astype(np.uint8)
        prediction = prediction[top:top+h, left:left+w]
        comparison = read_image(metrics_dir / example['file'])
        saved_prediction = comparison[:, w:2*w]
        checks.append({'image': filename, **difference(prediction, saved_prediction)})
    report = dict(source=source, output=output, original_image=original_metadata,
                  checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                  checkpoint_epoch=checkpoint.get('epoch'), device=device,
                  original_vs_normalized=difference(raw_rgb, normalized),
                  upload_adapter_vs_saved_normalized=difference(decoded, normalized),
                  website_output_vs_independent_inference=difference(saved, direct),
                  exact_matches_in_52_image_dataset=exact_matches,
                  stored_analysis_reproduction=checks)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
