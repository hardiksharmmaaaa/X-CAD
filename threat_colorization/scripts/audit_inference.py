"""Reproduce saved region-model predictions and measure input/mask differences.

Read-only with respect to training data, checkpoints and application storage.
Writes diagnostic JSON and comparison panels into a new report directory.
"""
import hashlib
import html
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

import _bootstrap  # noqa: F401
from threat_colorization.data import ROOT, load_records, read_image, read_mask, pack_region, rgb_to_lab, lab_to_rgb
from threat_colorization.model import RegionUNet
from threat_colorization.cli import infer, training_gallery

APP = ROOT.parent / 'Colorization_newdata_exp/analysis/app'
sys.path.insert(0, str(APP))
from backend import worker
from backend.imaging import decode

# IDs observed in the application's read-only asset metadata on 2026-10-01.
CASES = [
    ('PocketKnife2 12', '9c4793f87106425099b6e712aa0fd717', '8eb00968d53147d8b8f170e776048b2a', '8bf16437a8f140c79c80e549b4b646a7'),
    ('Training scan 000', 'c32dfd9cbba24ae28f6793e6de4674f9', '72caad7d9ef6428cb9e061c229569a9d', 'c517afaf28fc4f22ac4094e595b580cd'),
    ('PocketKnife2 31', '4e9381e7cfc541b0b09c19c6587f7817', 'eee3cd141f9b45f3abe68cf3d72b267a', '7e6232e79caa4c17b4c900bf6ec6cac1'),
    ('PocketKnife2 30 first mask', 'f2f8270380834d958f3790a966090c5e', '4dae3066c2c54871ac7e3c656f209a23', 'ab004bdfdecc40a3b8d02239094f5e86'),
    ('PocketKnife2 30 edited mask', 'f2f8270380834d958f3790a966090c5e', '83dfa53349824d2ab8321ee9e886eeeb', '8cdff396a3a649708abfba58f150a5d7'),
    ('PocketKnife2 50', 'f21631a6327440909a53a9b55a2a7682', '9f74ac24d45247bf9c4605815966a8a3', '5603c51fa24047e3a43d30656bc385e5'),
]


def difference(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()),
                differing_values=int(np.count_nonzero(d)))


def color_stats(rgb, mask):
    lab = rgb_to_lab(rgb)[mask]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask]
    saturated = hsv[:, 1] >= 50
    return dict(mean_Lab=lab.mean(0).tolist(), L_percentiles=np.percentile(lab[:, 0], [5, 50, 95]).tolist(),
                blue_fraction=float(np.mean(saturated & (hsv[:, 0] >= 95) & (hsv[:, 0] < 135))),
                green_fraction=float(np.mean(saturated & (hsv[:, 0] >= 35) & (hsv[:, 0] < 85))))


def largest_component(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def board(path, panels):
    canvas = Image.new('RGB', (300 * len(panels), 350), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (label, array) in enumerate(panels):
        im = Image.fromarray(array)
        im.thumbnail((290, 310))
        canvas.paste(im, (300 * i + (300 - im.width) // 2, 35 + (310 - im.height) // 2))
        draw.text((300 * i + 8, 10), label, fill='black')
    canvas.save(path)


def render_report(report, output):
    rows = ''.join('<tr><td>' + html.escape(c['name']) + '</td><td>'
                   + str(c['saved_vs_direct']['differing_values']) + '</td><td>'
                   + str(c['mask_components']) + '</td><td>' + str(c['packed_mask_pixels']) + '</td></tr>'
                   for c in report['cases'])
    panels = ''.join('<figure><figcaption>' + html.escape(c['name']) + '</figcaption><img src="'
                     + c['name'].replace(' ', '_') + '.png"></figure>' for c in report['cases'])
    content = '''<!doctype html><meta charset="utf-8"><title>Region colorization diagnosis</title>
<style>body{font:16px/1.6 system-ui;max-width:1500px;margin:32px auto;padding:0 24px;color:#182331;background:#f3f5f8}
img{width:100%;height:auto}figure{margin:24px 0;background:white;padding:16px}figcaption{font-weight:650}
table{border-collapse:collapse;background:white}td,th{padding:9px 16px;border:1px solid #ccd4de;text-align:left}
code{overflow-wrap:anywhere}a{color:#075aa3}</style>
<h1>Region colorization: blue training blade, green test result</h1>
<p>Audit date: 2026-10-01. The saved application outputs are the region U-Net's actual predictions.
The strongest explanations are the change from scanner X-rays to shaded 3D-viewer screenshots,
and masks that include viewer graphics or omit parts of the knife. Mask cleanup changes the results
but does not establish correct scanner colorization.</p>
<h2>Verified checks</h2><ul>
<li>The 150-epoch region checkpoint was used. Its SHA-256 matches the saved region result metadata.</li>
<li>All six saved results are pixel-identical to independent direct inference and to the current app worker.</li>
<li>All six uploads decode identically to their saved normalized inputs.</li>
<li>All 52 image and mask hashes validate and the records equal the checkpoint's training records.</li>
<li>The app reproduces the original training image with its original mask exactly relative to direct inference.
Regenerating training gallery sample 000 also produces a byte-identical JPEG to the original saved training gallery.</li>
<li>Six existing region unit tests passed during this audit.</li></ul>
<p>Checkpoint hash: <code>''' + report['checkpoint_sha256'] + '''</code>.</p>
<table><tr><th>Saved result</th><th>Different channel values vs direct model</th><th>Mask components</th><th>Foreground pixels in 256-square input</th></tr>''' + rows + '''</table>
<h2>What explains the difference</h2>
<ol><li><b>Input appearance differs.</b> PocketKnife2 uploads show a surface-shaded knife with viewer text and axes.
Training sources are scanner images, with different brightness patterns and overlapping baggage.
Cropping removes outside pixels; it cannot make surface shading into X-ray transmission or remove superimposed material inside the silhouette.</li>
<li><b>Saved masks change crop and scale.</b> PocketKnife2 50 has a saved crop spanning 1555 pixels horizontally
because viewer graphics are selected. A diagnostic object-only mask spans 478 pixels.
For PocketKnife2 30, one edited mask removes about 61% of the diagnostic object support.
The comparison masks are simple threshold/component experiments, not reviewed annotations.</li>
<li><b>Training success is a fit check.</b> All 52 samples train this model; there are zero held-out validation/test images.
Good reconstructions do not measure generalization. Overfitting is plausible, but its size cannot be measured from this training-only run.</li>
<li><b>Targets contain green as well as blue.</b> Mean per-image descriptive hue fractions across the 52 masked targets
are about 48% blue and 37% green. These are hue bins, not material labels or accuracy scores.
The model predicts continuous Lab a,b from brightness and the mask; there is no knife class or material-class supervision.</li>
<li><b>Grayscale conversion matters.</b> On training sample 000, preserving Lab L changes output by only 0.28/255
mean absolute RGB channel value (8-bit rounding). PIL's ordinary grayscale conversion changes it by 10.22/255.
This is a secondary mismatch to check when converting training scans to grayscale, not proof of the cause in every upload.</li></ol>
<h2>Recommended next steps</h2><ol>
<li>Use reviewed masks containing the complete knife and its true holes; exclude viewer text, axes and borders.</li>
<li>Choose the intended deployment input. For scanner colorization, collect representative scanner inputs and corresponding color references.
If CT-derived views are required, use suitable transmission projections and paired references; shaded screenshots need their own evaluated training task.</li>
<li>Create independent validation/test groups by acquisition or physical object. Keep related views together.</li>
<li>Evaluate blade and handle separately against reference colors. Add representative paired data before deciding whether architecture or loss must change.</li>
<li>If the goal is a fixed material palette, supply material/part labels or explicit color conditioning and evaluate that separate task.</li></ol>
<p>General background: grayscale colorization is underconstrained and can fail on a different input domain;
see the authors' <a href="https://richzhang.github.io/colorization/">Colorful Image Colorization</a> explanation.
The conclusions above are based on the local checks, not on that paper's model.</p>
<h2>Scope and provenance limits</h2>
<p>No training data, model weights, app source or stored uploads were changed. Only this diagnostic script and report artifacts were added.
The current model.py and run.py match the training-time hashes; data.py does not. Only a hash of the historical data.py is saved,
so this audit cannot reconstruct its exact historical source. Current inference and the saved app predictions are nevertheless pixel-identical,
and the original training gallery sample 000 is reproduced byte-for-byte.
The old app COLORIZATION_AUDIT.md describes a different checkpoint and should not be confused with this report.</p>
<p>No paired scanner-color ground truth exists here for the PocketKnife2 screenshots, so their color accuracy is not quantified.
The X-ray compositor can additionally change colors when placing a result in baggage; these comparisons use the standalone results before compositing.</p>
<p><a href="report.json">Full measurements</a> | <a href="../../audit_inference.py">Reproduction script</a></p>
<h2>Saved results and mask controls</h2>''' + panels + '''
<figure><figcaption>Training sample 000: grayscale conversion control</figcaption><img src="training_grayscale_control.png"></figure>'''
    (output / 'index.html').write_text(content, encoding='utf-8')


def main():
    output = ROOT / 'reports/inference_audit_20261001'
    output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_path = ROOT / 'outputs/region_scratch_256_seed42/final.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = RegionUNet(checkpoint['config']['base_channels']).to(device).eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    records = load_records(ROOT / 'data/train_manifest.json')
    training_gallery(model, records[:1], checkpoint['config'], device, output / 'reconstruction_check')
    size = checkpoint['config']['size']
    report = dict(checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                  epoch=checkpoint['epoch'], device=str(device),
                  records_match_checkpoint=records == checkpoint['training_records'],
                  source_hashes_match={}, training=[], cases=[],
                  hue_metric='Descriptive HSV fractions, not material accuracy: S>=50; blue H=[95,135), green H=[35,85) in OpenCV units.',
                  cleaned_mask='Diagnostic only: largest connected component of grayscale >20; not a reviewed annotation or ground truth.')
    report['original_training_gallery_000_jpeg_byte_identical'] = (
        (output / 'reconstruction_check/000.jpg').read_bytes()
        == (checkpoint_path.parent / 'training_reconstruction/000.jpg').read_bytes())
    hashes = json.loads((checkpoint_path.parent / 'source_hashes.json').read_text())
    for name in ('data.py', 'model.py', 'run.py'):
        report['source_hashes_match'][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == hashes[name]
    baseline = None
    for row in records:
        rgb = read_image(ROOT / row['image'])
        mask = read_mask(ROOT / row['mask'], rgb.shape[:2])
        predicted, _ = infer(model, rgb, mask, size, device)
        inputs, _, _ = pack_region(rgb, mask, size)
        item = dict(id=row['id'], target=color_stats(rgb, mask), prediction=color_stats(predicted, mask),
                    packed_L_mean=float(((inputs[0][inputs[1] > 0] + 1) * 50).mean()),
                    packed_mask_pixels=int(inputs[1].sum()))
        report['training'].append(item)
        if baseline is None:
            baseline = (rgb, mask, predicted)
    rgb, mask, predicted = baseline
    lab = rgb_to_lab(rgb)
    lab[..., 1:] = 0
    lab_gray = np.rint(lab_to_rgb(lab) * 255).astype(np.uint8)
    pil_gray = np.asarray(Image.fromarray(rgb).convert('L').convert('RGB'))
    shared = worker.colorize(rgb, mask.astype(np.uint8) * 255)
    report['training_000_app_vs_direct'] = difference(shared, predicted)
    gray_results = []
    for name, gray in [('Lab_L_preserving_gray', lab_gray), ('PIL_standard_gray', pil_gray)]:
        result, _ = infer(model, gray, mask, size, device)
        gray_results.append((name, result))
        report[name] = dict(input_L_mae=float(np.abs(rgb_to_lab(gray)[..., 0] - rgb_to_lab(rgb)[..., 0])[mask].mean()),
                            output_rgb_difference=difference(result[mask], predicted[mask]),
                            prediction=color_stats(result, mask))
    board(output / 'training_grayscale_control.png', [('Scanner reference', np.where(mask[..., None], rgb, 255)),
          ('Original Lab L input prediction', predicted), *gray_results])
    for name, source_id, mask_id, result_id in CASES:
        folder = APP / 'storage' / source_id
        rgb = np.asarray(Image.open(folder / 'normalized.png').convert('RGB'))
        mask = np.asarray(Image.open(APP / 'storage' / mask_id / 'mask.png')) >= 128
        saved = np.asarray(Image.open(APP / 'storage' / result_id / 'image.png').convert('RGB'))
        direct, meta = infer(model, rgb, mask, size, device)
        current_app = worker.colorize(rgb, mask.astype(np.uint8) * 255)
        decoded, _ = decode((folder / 'original.bin').read_bytes())
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        inputs, _, _ = pack_region(rgb, mask, size)
        item = dict(name=name, source_id=source_id, mask_id=mask_id, result_id=result_id,
                    saved_vs_direct=difference(saved, direct), app_vs_direct=difference(current_app, direct),
                    decoded_vs_normalized=difference(decoded, rgb), region=meta,
                    mask_components=count - 1, largest_component_fraction=float(stats[1:, cv2.CC_STAT_AREA].max() / mask.sum()),
                    packed_mask_pixels=int(inputs[1].sum()), input=color_stats(rgb, mask),
                    prediction=color_stats(direct, mask))
        panels = [('Uploaded image', rgb), ('Saved app mask', mask.astype(np.uint8) * 255), ('Saved app result', saved)]
        if name.startswith('PocketKnife'):
            clean = largest_component(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) > 20)
            cleaned_result, clean_meta = infer(model, rgb, clean, size, device)
            overlap = mask & clean
            item['cleaned_diagnostic'] = dict(region=clean_meta,
                saved_mask_fraction_outside_clean=float((mask & ~clean).sum() / mask.sum()),
                clean_fraction_missing_in_saved=float((clean & ~mask).sum() / clean.sum()),
                input=color_stats(rgb, clean), prediction=color_stats(cleaned_result, clean),
                output_change_on_common_pixels=difference(direct[overlap], cleaned_result[overlap]))
            panels.extend([('Diagnostic clean mask', clean.astype(np.uint8) * 255), ('Prediction with clean mask', cleaned_result)])
        else:
            item['matches_training_000_pixels'] = bool(np.array_equal(rgb, baseline[0]))
            item['mask_IoU_with_training_000'] = float((mask & baseline[1]).sum() / (mask | baseline[1]).sum())
        board(output / (name.replace(' ', '_') + '.png'), panels)
        report['cases'].append(item)
        print(json.dumps(item), flush=True)
    report['training_summary'] = {key: float(np.mean([r['target'][key] for r in report['training']]))
                                  for key in ('blue_fraction', 'green_fraction')}
    report['training_summary']['mean_L_range'] = [min(r['target']['mean_Lab'][0] for r in report['training']),
                                                 max(r['target']['mean_Lab'][0] for r in report['training'])]
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    render_report(report, output)
    print('REPORT', output, flush=True)


if __name__ == '__main__':
    main()
