"""Compare live knife inference to every frozen HTML preview, pixel for pixel."""
import base64
import argparse
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from threat_colorization.knife_demo import cleaned_ct_mask, predict, preview
from threat_colorization.color_space import read_image, pixel_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'],
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    text = (ROOT / 'knife_four_way_comparison.htm').read_text(encoding='utf-8')
    data = json.loads(re.search(
        r'<script id="comparison-data" type="application/json">(.*?)</script>', text, re.S).group(1))
    maximum_error = 0
    for row in data['ct']:
        rgb = read_image(ROOT.parent / row['source'])
        assert pixel_hash(rgb) == row['pixel_sha256'], row['name']
        mask = cleaned_ct_mask(rgb)
        for key in ('scratch', 'transfer'):
            result, meta = predict(rgb, mask, data['provenance'][key], args.device)
            assert meta['box'] == row['roi'], row['name']
            assert np.array_equal(result[~mask], rgb[~mask])
            expected = np.asarray(Image.open(io.BytesIO(base64.b64decode(row[key].split(',')[1]))))
            actual = np.asarray(preview(result, meta['box']))
            error = int(np.abs(actual.astype(int) - expected.astype(int)).max())
            maximum_error = max(maximum_error, error)
            # Backend floating-point differences can move a quantized RGB value.
            mean_error = float(np.abs(actual.astype(float) - expected).mean())
            assert error <= 2 and mean_error < 0.01, (row['name'], key, error, mean_error)
        print(f"Verified {row['name']}", flush=True)
    print(f"PASS: {len(data['ct'])} views, both models; maximum RGB difference {maximum_error}/255")


if __name__ == '__main__':
    main()
