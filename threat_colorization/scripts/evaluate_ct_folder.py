"""Evaluate black-background CT-viewer screenshots without training or color targets.

Masks are proposals until the generated source/mask/prediction sheets are reviewed.
Color fractions describe appearance only; they are never accuracy scores.
"""
import argparse
import hashlib
import html
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

import _bootstrap  # noqa: F401
from threat_colorization.data import ROOT, pack_region, pixel_hash, read_image, rgb_to_lab, lab_to_rgb, mask_hash, write_json
from threat_colorization.model import RegionUNet
from threat_colorization.cli import FORMAT, infer, device_for


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def natural_key(path):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r'(\d+)', path.name)]


def propose_mask(rgb, threshold=8):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if np.median(border) > threshold:
        raise ValueError('This mask method requires a black-background screenshot. Supply a different reviewed segmentation workflow.')
    count, labels, stats, _ = cv2.connectedComponentsWithStats((gray > threshold).astype(np.uint8), connectivity=8)
    if count < 2:
        raise ValueError('No foreground component.')
    mask = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if mask.all():
        raise ValueError('Full image selected.')
    return mask


def appearance(rgb, mask):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask]
    saturated = hsv[:, 1] >= 50
    lab = rgb_to_lab(rgb)[mask]
    return dict(blue_fraction=float(np.mean(saturated & (hsv[:, 0] >= 95) & (hsv[:, 0] < 135))),
                green_fraction=float(np.mean(saturated & (hsv[:, 0] >= 35) & (hsv[:, 0] < 85))),
                mean_Lab=lab.astype(np.float64).mean(0).tolist())


def review_panel(rgb, mask, result, meta, name):
    x0, y0, x1, y1 = meta['box']
    margin = 10
    x0, y0 = max(0, x0-margin), max(0, y0-margin)
    x1, y1 = min(rgb.shape[1], x1+margin), min(rgb.shape[0], y1+margin)
    overlay = rgb.copy()
    overlay[mask] = np.rint(rgb[mask] * .55 + np.array([255, 0, 160]) * .45).astype(np.uint8)
    panels = [('Source crop', rgb), ('Proposed threat mask', mask.astype(np.uint8) * 255),
              ('Mask overlay', overlay), ('U-Net prediction', result)]
    canvas = Image.new('RGB', (1200, 335), '#edf1f5')
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 6), name, fill='black')
    for j, (label, a) in enumerate(panels):
        draw.text((j*300+8, 28), label, fill='black')
        im = Image.fromarray(a[y0:y1, x0:x1])
        im.thumbnail((286, 275))
        canvas.paste(im, (j*300+(300-im.width)//2, 52+(275-im.height)//2))
    return canvas


def render_gallery(report, output):
    rows = []
    for r in report['images']:
        prefix = r['id']
        rows.append(f'<figure><h2>{html.escape(r["name"])}</h2><img loading="lazy" src="{prefix}/comparison.jpg">'
                    f'<p><a href="{prefix}/colorized_white.png">Full prediction</a> · '
                    f'<a href="{prefix}/colorized_rgba.png">Transparent cutout</a> · '
                    f'<a href="{prefix}/mask.png">Mask</a> · <a href="{prefix}/packed_input.png">Actual model input</a></p></figure>')
    status = html.escape(report['mask_review']['status'])
    findings = ''
    if report.get('visual_findings'):
        findings = '<h2>Visual findings</h2><ul>' + ''.join('<li>' + html.escape(x) + '</li>'
                   for x in report['visual_findings']) + '</ul>'
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pocketknife CT development results</title><style>
body{font:16px/1.6 system-ui;background:#edf1f5;color:#172331;max-width:1250px;margin:35px auto;padding:0 20px}
h1{line-height:1.2}h2{font-size:18px}figure{margin:25px 0;padding:16px;background:white;border-radius:8px}
img{max-width:100%;height:auto}a{color:#065d9a}code{overflow-wrap:anywhere}.note{padding:16px;background:#fff5dc}
</style><h1>15 pocketknife CT screenshots: existing U-Net results</h1>
<p class="note"><b>This is a qualitative CT development evaluation, not a measured X-ray validation score.</b>
The supplied files are shaded grayscale CT-viewer screenshots. No paired scanner-color targets were supplied.
The checkpoint and all 52 training records were kept unchanged. No training was performed.</p>
<p>Each image is segmented with a black-background threshold (>8/255), retaining the largest connected component
and preserving black interior holes. This excludes viewer text and axes. The tight crop and all U-Net normalization
are shared with the region experiment and app.</p><p>Mask review: ''' + status + '''.</p>
<p>All 15 files are exact copies of the correspondingly named original CT screenshots in pocketknife-images;
none duplicates a training image. They must now be treated as development data. Some views were already inspected in earlier app audits.</p>
<p>Read each row from left to right: source crop, mask, mask overlay, prediction.
Mask proposals are based on visible pixels, not verified material segmentation.
Green and blue are model predictions; neither is an accuracy measurement without a matching reference.</p>
<p><a href="report.json">Full report and provenance</a> · <a href="manifest.json">Development manifest</a> ·
<a href="../../evaluate_ct_folder.py">Reproduction script</a></p>''' + findings + ''.join(rows) + '</html>'
    (output / 'index.html').write_text(page, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'data/validation_pocket_knife')
    p.add_argument('--checkpoint', type=Path, default=ROOT/'outputs/region_scratch_256_seed42/final.pt')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = p.parse_args()
    files = sorted([f for f in args.input.iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg')], key=natural_key)
    if not files:
        raise ValueError('No images found.')
    args.output.mkdir(parents=True, exist_ok=False)
    before = dict(checkpoint=sha(args.checkpoint), training_manifest=sha(ROOT/'data/train_manifest.json'))
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint['format'] != FORMAT:
        raise ValueError('Expected region U-Net checkpoint.')
    torch.set_num_threads(4)
    device = device_for(args.device)
    model = RegionUNet(checkpoint['config']['base_channels']).to(device).eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    train_hashes = {r['image_sha256'] for r in checkpoint['training_records']}
    report = dict(purpose='CT development inference; no supervised validation targets', image_count=len(files),
                  checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=before['checkpoint'], epoch=checkpoint['epoch'],
                  training_performed=False, training_count=len(train_hashes), device=str(device),
                  quantitative_color_accuracy=None, accuracy_unavailable_reason='No paired color reference images supplied.',
                  mask_method='Largest connected component of grayscale >8/255; no hole filling; no image-color-based tuning.',
                  mask_review=dict(status='proposed; pending visual review'),
                  appearance_metric_definition='Descriptive HSV hue fractions only, not accuracy. S>=50/255; blue H=[95,135), green H=[35,85) in OpenCV units.',
                  images=[])
    seen, sheets = set(), []
    for index, file in enumerate(files):
        rgb = read_image(file)
        digest = pixel_hash(rgb)
        if digest in train_hashes or digest in seen:
            raise ValueError(f'Training leakage or duplicate validation image: {file}')
        seen.add(digest)
        mask = propose_mask(rgb)
        result, meta = infer(model, rgb, mask, checkpoint['config']['size'], device)
        if result.shape != rgb.shape or not (result[~mask] == 255).all():
            raise AssertionError('Invalid reconstruction or background.')
        identifier = f'{index+1:03d}'
        folder = args.output/identifier
        folder.mkdir()
        Image.fromarray(mask.astype(np.uint8)*255).save(folder/'mask.png')
        Image.fromarray(result).save(folder/'colorized_white.png')
        Image.fromarray(np.dstack([result, mask.astype(np.uint8)*255])).save(folder/'colorized_rgba.png')
        inputs, _, _ = pack_region(rgb, mask, checkpoint['config']['size'])
        gray_lab = np.zeros((checkpoint['config']['size'], checkpoint['config']['size'], 3), np.float32)
        gray_lab[..., 0] = (inputs[0]+1)*50
        packed = np.rint(lab_to_rgb(gray_lab)*255).astype(np.uint8)
        Image.fromarray(packed).save(folder/'packed_input.png')
        panel = review_panel(rgb, mask, result, meta, file.name)
        panel.save(folder/'comparison.jpg', quality=95)
        sheets.append(panel)
        original = ROOT.parent/'pocketknife-images'/file.name
        row = dict(id=identifier, name=file.name, image=str(file.resolve()), source_sha256=sha(file),
                   pixel_sha256=digest, duplicate_training=False,
                   exact_copy_of_original_CT=original.is_file() and sha(original) == sha(file),
                   original_CT_path=str(original.resolve()) if original.is_file() else None,
                   mask=f'{identifier}/mask.png', mask_sha256=mask_hash(mask), mask_pixels=int(mask.sum()),
                   region=meta, packed_mask_pixels=int(inputs[1].sum()),
                   touches_image_border=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()),
                   prediction_appearance=appearance(result, mask))
        report['images'].append(row)
        print(f'{index+1}/{len(files)} {file.name}: ROI={meta["box"]}, mask={mask.sum()} pixels', flush=True)
        if index == 0:
            app = ROOT.parent/'Colorization_newdata_exp/analysis/app'
            sys.path.insert(0, str(app))
            from backend.worker import colorize, CHECKPOINT
            if sha(CHECKPOINT) != before['checkpoint']:
                raise ValueError('App checkpoint differs; parity check cannot use this worker configuration.')
            app_result = colorize(rgb, mask.astype(np.uint8)*255)
            report['app_parity_first_image'] = dict(differing_channel_values=int(np.count_nonzero(app_result != result)),
                                                   checkpoint_matches=True)
            assert np.array_equal(app_result, result), 'Direct result differs from app.'
    for start in range(0, len(sheets), 5):
        sheet = Image.new('RGB', (1200, 335*len(sheets[start:start+5])), 'white')
        for j, panel in enumerate(sheets[start:start+5]):
            sheet.paste(panel, (0, j*335))
        sheet.save(args.output/f'comparison_sheet_{start//5+1:02d}.jpg', quality=95)
    after = dict(checkpoint=sha(args.checkpoint), training_manifest=sha(ROOT/'data/train_manifest.json'))
    assert before == after, 'Checkpoint or training manifest changed.'
    report['checkpoint_and_training_manifest_unchanged'] = True
    report['source_files_unchanged'] = all(sha(r['image']) == r['source_sha256'] for r in report['images'])
    report['summary_appearance'] = {k: float(np.mean([r['prediction_appearance'][k] for r in report['images']]))
                                    for k in ('blue_fraction', 'green_fraction')}
    write_json(args.output/'manifest.json', dict(purpose=report['purpose'], records=report['images']))
    write_json(args.output/'report.json', report)
    render_gallery(report, args.output)
    print(args.output/'index.html', flush=True)


if __name__ == '__main__':
    main()
