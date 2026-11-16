"""Reproduce the original wrench CT gallery and verify the demo's live outputs."""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from threat_colorization.color_space import read_image, pixel_hash
from threat_colorization.knife_demo import cleaned_ct_mask, predict
from threat_colorization.wrench_demo import comparison_data, reference_preview, RUN, WORKSPACE, workspace_source


def main():
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = comparison_data()
    locked = json.loads((RUN / 'locked_checkpoints.json').read_text())['source']
    source = dict(checkpoint=workspace_source(locked['path']), sha256=locked['sha256'])
    largest_mean = 0
    largest_pixel = 0
    for row in data['ct']:
        rgb = read_image(WORKSPACE / row['source'])
        assert pixel_hash(rgb) == row['pixel_sha256']
        mask = cleaned_ct_mask(rgb)
        outputs = [rgb]
        boxes = []
        for provenance in (source, data['provenance']['transfer'], data['provenance']['scratch']):
            color, meta = predict(rgb, mask, provenance, device)
            assert np.array_equal(color[~mask], rgb[~mask])
            outputs.append(color)
            boxes.append(meta['box'])
        assert boxes[0] == boxes[1] == boxes[2]
        x0, y0, x1, y1 = boxes[0]
        # Same board layout and JPEG encoding as stcray_experiment.panel_board.
        board = Image.new('RGB', (1280, 350), 'white')
        draw = ImageDraw.Draw(board)
        for i, (array, label) in enumerate(zip(outputs, ['CT rendering', 'STCray only', 'STCray + fine-tune', 'Fresh'])):
            image = Image.fromarray(array[y0:y1, x0:x1])
            image.thumbnail((310, 310))
            board.paste(image, (320*i+(320-image.width)//2, 35+(310-image.height)//2))
            draw.text((320*i+8, 8), label, fill='black')
        buffer = io.BytesIO()
        board.save(buffer, format='JPEG', quality=92)
        actual = np.asarray(Image.open(io.BytesIO(buffer.getvalue())))
        expected = np.asarray(Image.open(RUN / 'report' / f"wrench_ct_{row['id']}.jpg"))
        # Text rasterization varies with Pillow versions; compare image areas.
        error = np.abs(actual[35:].astype(float) - expected[35:])
        largest_mean = max(largest_mean, float(error.mean()))
        largest_pixel = max(largest_pixel, int(error.max()))
        # Saved boards are lossy JPEG; permit <1 intensity level mean error.
        assert error.mean() < 1.0, (row['name'], error.mean(), error.max())
        print(f"Verified {row['name']}: mean RGB difference {error.mean():.6f}", flush=True)
    for row in data['references']:
        assert pixel_hash(read_image(WORKSPACE / row['source'])) == row['pixel_sha256']
        assert min(reference_preview(row['source'], row['mask']).size) > 0
    print(f"PASS: {len(data['ct'])} CT gallery boards; {len(data['references'])} scanner references; "
          f"largest mean RGB difference {largest_mean:.6f}/255, maximum {largest_pixel}/255")


if __name__ == '__main__':
    main()
