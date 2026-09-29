"""Verify a completed predict-colors batch and make a local comparison gallery."""
import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / '2D_colorization'))
from colorization.color_data import pixel_hash, read_image


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def natural_key(value):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r'(\d+)', value)]


def relative_url(path, root):
    return quote(os.path.relpath(path, root).replace('\\', '/'), safe='/')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    if not manifest.get('completed'):
        raise ValueError('Inference is not complete.')
    if (root / 'test_report.json').exists():
        raise ValueError('Report already exists; choose a new run instead of overwriting.')
    with (HERE.parent / 'color_dataset/knife_manifest.csv').open(newline='', encoding='utf-8-sig') as handle:
        known = {r['sha256']: r for r in csv.DictReader(handle)}
    entries = sorted(manifest['images'], key=lambda row: natural_key(Path(row['input']).name))
    previews = root / 'previews'
    previews.mkdir(exist_ok=True)
    rows, cards, pairs, overlaps = [], [], [], []
    for index, entry in enumerate(entries, 1):
        source = Path(entry['input'])
        output = root / entry['output']
        rgb, prediction = read_image(source), read_image(output)
        if rgb.shape != prediction.shape:
            raise ValueError(f'Dimensions changed: {source.name}')
        source_pixel_hash = pixel_hash(rgb)
        if source_pixel_hash in known:
            overlaps.append({'input': source.name, 'existing_split': known[source_pixel_hash]['split']})
        rows.append(dict(image=os.path.relpath(source, root).replace('\\', '/'), dataset='pocketknife_render_test',
                         group_id='pocketknife2_same_object_views', split='test', sha256=source_pixel_hash,
                         file_sha256=sha(source), output=entry['output'], output_sha256=sha(output),
                         width=rgb.shape[1], height=rgb.shape[0]))
        thumbs = []
        for label, image in [('input', rgb), ('colorized', prediction)]:
            thumb = Image.fromarray(image)
            thumb.thumbnail((600, 365), Image.Resampling.LANCZOS)
            path = previews / f'{index:03d}_{label}.png'
            thumb.save(path)
            thumbs.append(thumb)
        pair = Image.new('RGB', (640, 242), '#101714')
        draw = ImageDraw.Draw(pair)
        draw.text((12, 9), source.name, fill='#ebf0ed')
        draw.text((12, 29), 'ORIGINAL', fill='#b7c6bc')
        draw.text((332, 29), 'U-NET PREDICTION', fill='#b7c6bc')
        for j, thumb in enumerate(thumbs):
            small = thumb.copy()
            small.thumbnail((310, 188), Image.Resampling.LANCZOS)
            pair.paste(small, (j * 320 + (320 - small.width) // 2, 48 + (188 - small.height) // 2))
        pairs.append(pair)
        cards.append(f'''<article id="image-{index}"><h2>{html.escape(source.name)}</h2><div class="pair">
<a href="{relative_url(source, root)}"><span>Original</span><img loading="lazy" src="previews/{index:03d}_input.png" alt="Original {html.escape(source.name)}"></a>
<a href="{relative_url(output, root)}"><span>U-Net prediction</span><img loading="lazy" src="previews/{index:03d}_colorized.png" alt="Colorized {html.escape(source.name)}"></a>
</div><footer>{rgb.shape[1]} × {rgb.shape[0]} · <a href="{relative_url(output, root)}" download>Download full-resolution PNG</a></footer></article>''')
    fields = list(rows[0])
    with (root / 'test_manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    sheets = []
    for start in range(0, len(pairs), 10):
        batch = pairs[start:start+10]
        sheet = Image.new('RGB', (1280, 46 + 242 * ((len(batch) + 1) // 2)), '#0a100d')
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 15), f'Pocketknife test | Images {start+1}-{start+len(batch)} | Original / trained U-Net', fill='#e7efe9')
        for index, pair in enumerate(batch):
            sheet.paste(pair, ((index % 2) * 640, 46 + (index // 2) * 242))
        filename = f'contact_{start//10+1:02d}.jpg'
        sheet.save(root / filename, quality=94)
        sheets.append(filename)
    report = dict(completed=True, task='Inference-only test batch; no training or checkpoint selection',
                  image_count=len(rows), checkpoint=manifest['checkpoint'],
                  checkpoint_sha256=sha(Path(manifest['checkpoint'])), style=manifest['style'],
                  network_input_size=manifest['size'], full_resolution_preserved=True,
                  exact_overlap_with_original_experiment=overlaps,
                  unique_decoded_inputs=len({r['sha256'] for r in rows}),
                  target_colors_available=False, accuracy_metrics=None,
                  limitation='Views of the same physical object; independent acquisition generalization is not established. No paired target colors provided.',
                  contact_sheets=sheets, files=rows)
    (root / 'test_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    links = ' · '.join(f'<a href="{name}">Contact sheet {i+1}</a>' for i, name in enumerate(sheets))
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pocketknife U-Net test results</title><style>
*{box-sizing:border-box}body{margin:0;background:#0c1510;color:#e4eee7;font:15px system-ui,sans-serif}header,main{max-width:1300px;margin:auto;padding:28px}h1{font-size:30px;font-weight:500;margin:12px 0}p{line-height:1.7;color:#a9bfb0;max-width:1000px}a{color:#b8ebc8}nav{display:flex;gap:16px;flex-wrap:wrap;margin-top:20px}main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;padding-top:0}article{border:1px solid #334b3b;border-radius:9px;overflow:hidden;background:#131f17}h2{font-size:15px;font-weight:500;padding:16px;margin:0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:#354c3c}.pair a{display:block;text-decoration:none;background:#050a07}.pair span{display:block;padding:8px 12px;font-size:11px;color:#a8c9b2}.pair img{width:100%;display:block}footer{font-size:11px;color:#9ab4a2;padding:14px}label{display:block;margin:18px 0 0;color:#a9bfb0;font-size:12px}input{background:#17291d;color:#e8f7ec;border:1px solid #52755e;border-radius:5px;padding:9px 12px;margin-left:8px}small{color:#b8ebc8;font-size:11px;letter-spacing:2px}@media(max-width:850px){main{grid-template-columns:1fr}header,main{padding:18px}}@media print{body{background:white;color:black}header p,footer{color:#333}article{break-inside:avoid;background:white}.pair{background:white}.pair a{background:white}input,label{display:none}}
</style></head><body><header><small>INFERENCE-ONLY TEST BATCH</small><h1>Pocketknife · trained U-Net predictions</h1>'''
    page += f'<p>{len(rows)} images · knife_xray · existing best.pt checkpoint · full-resolution output. Original images are unchanged. Click an image to inspect it at full size.</p>'
    page += '<p>These are the model’s direct predictions, without masking, background replacement, baggage blending or manual color correction. No paired target colors were supplied, so this is a visual test rather than an accuracy benchmark.</p>'
    page += f'<nav>{links}<a href="test_report.json">Run report</a><a href="test_manifest.csv">Test manifest</a></nav>'
    page += '<label>Find an image <input id="search" type="search" placeholder="e.g. PocketKnife2 11" aria-label="Find an image"></label></header><main>'
    page += '\n'.join(cards)
    page += '</main><script>document.getElementById("search").addEventListener("input",e=>{const q=e.target.value.toLowerCase();document.querySelectorAll("article").forEach(card=>card.hidden=!card.querySelector("h2").textContent.toLowerCase().includes(q));});</script></body></html>'
    (root / 'index.html').write_text(page, encoding='utf-8')
    (root / 'README.md').write_text(f'''# Pocketknife test colorization

Completed inference on {len(rows)} test images using the existing trained knife U-Net.

- Open `index.html` for original/prediction comparisons and downloads.
- `PocketKnife2 N.png_color.png`: full-resolution direct predictions.
- `contact_01.jpg` through `contact_{len(sheets):02d}.jpg`: compact visual review pages.
- `manifest.json`: the shared inference command's original completion record.
- `test_manifest.csv`: source/output hashes and a separate test assignment.
- `test_report.json`: verification and checkpoint provenance.

Style: `knife_xray`; model input: {manifest['size']} × {manifest['size']}; source/output: 1562 × 951.
Checkpoint SHA-256: `{report['checkpoint_sha256']}`.
Exact input overlaps with the original 52-image experiment: {len(overlaps)}.

This run used existing weights without training, fine-tuning, model selection, masking, color correction or baggage blending. `.vol` and `.vgl` files were not processed by this 2D image test. Original files are untouched.

These images are assigned to this separate test batch; the existing training/validation/test manifest is unchanged. The views depict the same physical knife and do not establish independent-object generalization. No paired target colors were provided, so MAE, PSNR and color accuracy are not reported.
''', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}, indent=2))
    print(f'Gallery: {root / "index.html"}')


if __name__ == '__main__':
    main()
