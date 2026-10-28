#!/usr/bin/env python
"""Generate 3-panel CT colorization report: CT Image | Mask | STCray Colorization."""

import json
import html
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'threat_colorization' / 'src'))

from threat_colorization.color_space import read_image, rgb_to_lab, lab_to_rgb
from threat_colorization.data import pack_region, read_mask, resize_plane
from threat_colorization.model import RegionUNet


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load STCray pretrained model
CKPT_PATH = ROOT / 'runs/stcray_v1/models/stcray_pretrain/best.pt'
ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=True)
model = RegionUNet(ckpt['config']['base_channels']).to(device)
model.load_state_dict(ckpt['state_dict'], strict=True)
model.eval()
SIZE = ckpt['config']['size']


def infer(model, rgb, mask, size, device):
    inputs, _, meta = pack_region(rgb, mask, size)
    with torch.inference_mode():
        predicted = model(torch.from_numpy(inputs)[None].to(device))[0].cpu().numpy()
    left, top, w, h = meta['packed']
    x0, y0, x1, y1 = meta['box']
    support = inputs[1, top:top+h, left:left+w]
    coverage = resize_plane(support, x1 - x0, y1 - y0)
    ab = np.stack([
        resize_plane(predicted[c, top:top+h, left:left+w] * support, x1 - x0, y1 - y0)
        / np.maximum(coverage, 1e-8) for c in range(2)
    ], axis=-1) * 128
    lab = rgb_to_lab(rgb[y0:y1, x0:x1])
    lab[..., 1:] = ab
    color = np.rint(lab_to_rgb(lab) * 255).astype(np.uint8)
    result = rgb.copy()
    local_mask = mask[y0:y1, x0:x1]
    result[y0:y1, x0:x1][local_mask] = color[local_mask]
    return result, meta['box']


def save_panel(array, path, panel_max=1024, quality=90):
    img = Image.fromarray(array)
    if panel_max and max(img.size) > panel_max:
        ratio = panel_max / max(img.size)
        img = img.resize((max(1, round(img.width * ratio)), max(1, round(img.height * ratio))), Image.LANCZOS)
    img.save(path, 'JPEG', quality=quality)
    return img


def build_threat_section(threat, manifest_path, output_dir, images_dir, html_dir):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    records = [r for r in manifest['records'] if r['threat'] == threat and r['split'] == 'test']

    # Resolve paths
    for r in records:
        for key in ('image', 'mask'):
            path = Path(r[key])
            if not path.is_absolute():
                path = (WORKSPACE / path).resolve()
            r[key] = str(path)

    parts = [f'<section class="threat"><h2>{html.escape(threat.replace("_", " ").title())}</h2>']
    parts.append(f'<p class="detail">{len(records)} CT test images. Three panels per image: '
                 f'<strong>CT slice (input)</strong>, <strong>Threat mask</strong>, '
                 f'<strong>STCray U-Net colorization</strong>.</p>')

    for rec in records:
        rgb = read_image(Path(rec['image']))
        mask = read_mask(Path(rec['mask']), rgb.shape[:2])

        colorized, box = infer(model, rgb, mask, SIZE, device)
        x0, y0, x1, y1 = box

        # Three panels cropped to threat box
        ct_crop = rgb[y0:y1, x0:x1]
        mask_crop = (mask[y0:y1, x0:x1, None] * 255).astype(np.uint8).repeat(3, axis=2)
        color_crop = colorized[y0:y1, x0:x1]

        # Save individual panels
        base = f'{rec["id"]}'
        ct_path = images_dir / f'{base}_ct.jpg'
        mask_path = images_dir / f'{base}_mask.jpg'
        color_path = images_dir / f'{base}_color.jpg'

        save_panel(ct_crop, ct_path)
        save_panel(mask_crop, mask_path)
        save_panel(color_crop, color_path)

        # Combined triptych
        panel_imgs = [Image.open(p) for p in (ct_path, mask_path, color_path)]
        w = max(im.width for im in panel_imgs)
        h = max(im.height for im in panel_imgs)
        board = Image.new('RGB', (w * 3 + 32, h + 44), 'white')
        draw = ImageDraw.Draw(board)
        labels = ['CT slice (input)', 'Threat mask', 'STCray U-Net colorization']
        for i, (im, label) in enumerate(zip(panel_imgs, labels)):
            x = i * (w + 16)
            board.paste(im, (x, 36))
            draw.text((x, 10), label, fill='black')
        triptych_path = images_dir / f'{base}_triptych.jpg'
        board.save(triptych_path, 'JPEG', quality=90)

        # Relative paths for HTML
        def rel(p):
            try:
                return Path(os.path.relpath(p, html_dir)).as_posix()
            except ValueError:
                return p.as_posix()

        import os
        ct_rel = rel(ct_path)
        mask_rel = rel(mask_path)
        color_rel = rel(color_path)
        triptych_rel = rel(triptych_path)

        parts.append(
            f'<figure class="triptych">'
            f'<figcaption>{html.escape(rec["id"])} · {html.escape(Path(rec["image"]).name)}</figcaption>'
            f'<div class="panels">'
            f'<div class="panel"><img src="{html.escape(ct_rel)}"><span>CT slice (input)</span></div>'
            f'<div class="panel"><img src="{html.escape(mask_rel)}"><span>Threat mask</span></div>'
            f'<div class="panel"><img src="{html.escape(color_rel)}"><span>STCray colorization</span></div>'
            f'</div></figure>')

    parts.append('</section>')
    return '\n'.join(parts)


def main():
    output_dir = ROOT / 'reports' / 'ct_colorization_stcray'
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / 'images'
    images_dir.mkdir(exist_ok=True)
    html_path = output_dir / 'result.html'

    html_dir = html_path.resolve().parent

    sections = []
    for threat in ('pocket_knife', 'wrench'):
        manifest = ROOT / 'data' / 'threat_manifests' / f'{threat}_ct.json'
        print(f'Processing {threat}...')
        sections.append(build_threat_section(threat, manifest, output_dir, images_dir, html_dir))

    doc = f'''<!doctype html>
<meta charset="utf-8">
<title>STCray U-Net — CT Colorization</title>
<style>
  body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 1200px; margin: 30px auto;
         background: #eef1f4; color: #14181d; padding: 0 16px 60px; }}
  h1 {{ font-size: 26px; }} h2 {{ font-size: 20px; margin-top: 40px; border-bottom: 2px solid #ccd3da; padding-bottom: 6px; }}
  .detail {{ color: #4a5560; font-size: 13px; margin-bottom: 16px; }}
  .triptych {{ background: white; border: 1px solid #ccd3da; border-radius: 8px;
               padding: 14px; margin: 18px 0; }}
  .triptych figcaption {{ font-size: 13px; color: #4a5560; margin-bottom: 10px; }}
  .panels {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .panel {{ display: flex; flex-direction: column; align-items: center; gap: 6px; padding: 6px;
            border: 2px solid #ccd3da; border-radius: 6px; background: #f6f8fa; }}
  .panel span {{ font-size: 12px; font-weight: 600; }}
  .panel img {{ max-width: 100%; height: auto; border-radius: 4px; }}
  .note {{ font-size: 13px; color: #4a5560; background: #fff8e6; border: 1px solid #f0e0b0;
           border-radius: 6px; padding: 10px 14px; margin-top: 30px; }}
</style>
<h1>STCray U-Net — CT Colorization</h1>
<p>Each test image shows three panels: <strong>CT slice (input)</strong> → <strong>Threat mask</strong> → <strong>STCray pretrained U-Net colorization</strong>.
The model was trained on STCray colored X-rays only and has never seen CT data.
Colorization is learned appearance, not verified material identification.</p>
{"".join(sections)}
<p class="note">STCray pretrained checkpoint: <code>{CKPT_PATH.relative_to(ROOT)}</code> (epoch 59, val MAE 0.02276).
Panels are cropped to the threat bounding box and downscaled to 1024px max dimension for display.</p>
'''

    html_path.write_text(doc, encoding='utf-8')
    print(f'\nResult written: {html_path.resolve()}')


if __name__ == '__main__':
    main()