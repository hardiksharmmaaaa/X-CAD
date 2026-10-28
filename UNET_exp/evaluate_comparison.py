"""Compare pretrained vs fresh U-Net colorization and generate result.html.

Testing runs on CT volume slices (inference-only, grayscale inputs): each figure shows
the CT slice, colorization from the pretrained U-Net, and colorization from the fresh
U-Net. With no color reference on grayscale CT inputs the comparison is qualitative
(output chroma + model disagreement are reported); held-out colored X-rays still get
the quantitative Lab ab MAE treatment (reference=color).

Usage (single threat, CT test set):
    python evaluate_comparison.py --threat wrench --manifest data/threat_manifests/wrench_ct.json \
        --pretrained outputs/pretrained/wrench/final.pt \
        --fresh outputs/fresh/wrench/final.pt \
        --output reports/comparison/wrench

Usage (all threats with fixed layout, prefers <threat>_ct.json test manifests):
    python evaluate_comparison.py --all-threats
"""

import argparse
import html
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parent
THREAT_COLORIZATION_ROOT = ROOT.parent / "threat_colorization"

import sys
sys.path.insert(0, str(THREAT_COLORIZATION_ROOT / "src"))

from threat_colorization.color_space import lab_to_rgb, rgb_to_lab
from threat_colorization.data import pack_region, read_image, read_mask, resize_plane
from threat_colorization.model import RegionUNet

FORMAT = 'region_lab_unet_v1'
# Manifest paths are relative to the X-CAD workspace root (UNET_exp/..).
WORKSPACE = ROOT.parent


def resolve_records(records):
    """Resolve manifest-relative image/mask paths to absolute paths."""
    resolved = []
    for row in records:
        row = dict(row)
        for key in ('image', 'mask'):
            path = Path(row[key])
            if not path.is_absolute():
                path = (WORKSPACE / path).resolve()
            row[key] = str(path)
        resolved.append(row)
    return resolved


def device_for(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is unavailable in this Python environment.')
    return torch.device(name)


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != FORMAT:
        raise ValueError(f'{checkpoint_path}: expected format {FORMAT}, got {checkpoint.get("format")}.')
    config = checkpoint['config']
    model = RegionUNet(config['base_channels']).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    return model, config


def infer(model, rgb, mask, size, device):
    """Run inference on one image; return colorized result + meta."""
    inputs, _, meta = pack_region(rgb, mask, size)
    with torch.inference_mode():
        predicted = model(torch.from_numpy(inputs)[None].to(device))[0].cpu().numpy()
    left, top, w, h = meta['packed']
    x0, y0, x1, y1 = meta['box']
    support = inputs[1, top:top+h, left:left+w]
    coverage = resize_plane(support, x1-x0, y1-y0)
    ab = np.stack([resize_plane(predicted[c, top:top+h, left:left+w]*support, x1-x0, y1-y0)
                   / np.maximum(coverage, 1e-8) for c in range(2)], axis=-1)*128
    lab = rgb_to_lab(rgb[y0:y1, x0:x1])
    lab[..., 1:] = ab
    color = np.rint(lab_to_rgb(lab)*255).astype(np.uint8)
    # Composite: only the threat region changes; everything else stays original.
    result = rgb.copy()
    local_mask = mask[y0:y1, x0:x1]
    result[y0:y1, x0:x1][local_mask] = color[local_mask]
    return result, meta


def grayscale_panel(rgb, mask, box):
    """Brightness-only panel cropped to the threat box."""
    gray_lab = rgb_to_lab(rgb)
    gray_lab[..., 1:] = 0
    gray = np.rint(lab_to_rgb(gray_lab)*255).astype(np.uint8)
    gray[~mask] = 255
    x0, y0, x1, y1 = box
    return gray[y0:y1, x0:x1]


def roi_crop(array, box):
    x0, y0, x1, y1 = box
    return array[y0:y1, x0:x1]


def roi_ab_mae(result, reference, mask):
    """Masked Lab ab MAE normalized to [0,1]."""
    return float(np.abs(rgb_to_lab(result)[..., 1:] - rgb_to_lab(reference)[..., 1:])[mask].mean() / 128)


def mask_box(mask):
    """Tight bounding box (x0, y0, x1, y1) of the threat mask."""
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def roi_chroma(result, box, mask):
    """Mean |ab| magnitude inside the threat mask (Lab units, 0-128)."""
    x0, y0, x1, y1 = box
    lab = rgb_to_lab(result[y0:y1, x0:x1])
    local = mask[y0:y1, x0:x1]
    return float(np.linalg.norm(lab[..., 1:][local], axis=1).mean())


def roi_disagreement(result_a, result_b, box, mask):
    """Mean per-channel |ab_a - ab_b| inside the threat mask (Lab units, 0-128)."""
    x0, y0, x1, y1 = box
    ab_a = rgb_to_lab(result_a[y0:y1, x0:x1])[..., 1:]
    ab_b = rgb_to_lab(result_b[y0:y1, x0:x1])[..., 1:]
    local = mask[y0:y1, x0:x1]
    return float(np.abs(ab_a - ab_b)[local].mean())


def detect_color_reference(records, reference):
    """Decide whether the test inputs carry color ground truth.

    Grayscale inputs (CT volume slices) have no color reference, so accuracy metrics
    are impossible; sampled ROI chroma separates colored X-rays (~10-20) from CT (~0).
    """
    if reference in ('color', 'none'):
        return reference
    chromas = []
    for rec in records[:3]:
        rgb = read_image(Path(rec['image']))
        mask = read_mask(Path(rec['mask']), rgb.shape[:2])
        chromas.append(roi_chroma(rgb, mask_box(mask), mask))
    mode = 'color' if float(np.mean(chromas)) >= 2.0 else 'none'
    print(f'Color reference detection: mean input ROI chroma {float(np.mean(chromas)):.3f} -> reference={mode}',
          flush=True)
    return mode


def save_panel(array, path, panel_max, quality):
    """Save one panel as JPEG, downscaled to panel_max on its longest side."""
    img = Image.fromarray(array)
    if panel_max and max(img.size) > panel_max:
        ratio = panel_max / max(img.size)
        img = img.resize((max(1, round(img.width * ratio)), max(1, round(img.height * ratio))), Image.LANCZOS)
    img.save(path, 'JPEG', quality=quality)
    return img


def evaluate_threat(threat, manifest_path, pretrained_ckpt, fresh_ckpt, output_dir, device,
                    split='test', reference='auto', panel_max=1024, panel_quality=90):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    records = resolve_records([r for r in manifest['records'] if r['threat'] == threat and r['split'] == split])
    if not records:
        # Fall back to all records when no held-out split exists.
        records = resolve_records([r for r in manifest['records'] if r['threat'] == threat])
        if not records:
            raise ValueError(f'No records for threat {threat!r} in {manifest_path}.')
        split = 'all'

    # Grayscale CT inputs have no color reference -> qualitative comparison only.
    gt_mode = detect_color_reference(records, reference) == 'color'
    input_label = 'Threat (ground truth)' if gt_mode else 'CT slice (input)'
    board_labels = [input_label, 'Pretrained U-Net', 'Fresh U-Net']

    pretrained_model, p_config = load_model(pretrained_ckpt, device)
    fresh_model, f_config = load_model(fresh_ckpt, device)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / 'images'
    images_dir.mkdir(exist_ok=True)

    rows = []
    pre_errors, fresh_errors, gray_errors = [], [], []
    input_chromas, pre_chromas, fresh_chromas, disagreements = [], [], [], []

    for rec in records:
        rgb = read_image(Path(rec['image']))
        mask = read_mask(Path(rec['mask']), rgb.shape[:2])

        pre_result, pre_meta = infer(pretrained_model, rgb, mask, p_config['size'], device)
        fresh_result, fresh_meta = infer(fresh_model, rgb, mask, f_config['size'], device)
        box = pre_meta['box']

        if gt_mode:
            pre_err = roi_ab_mae(pre_result, rgb, mask)
            fresh_err = roi_ab_mae(fresh_result, rgb, mask)
            # Grayscale baseline: zero chroma inside the mask.
            gray_lab = rgb_to_lab(rgb)
            gray_lab[..., 1:] = 0
            gray = np.rint(lab_to_rgb(gray_lab)*255).astype(np.uint8)
            gray[~mask] = rgb[~mask]
            gray_err = roi_ab_mae(gray, rgb, mask)

            pre_errors.append(pre_err)
            fresh_errors.append(fresh_err)
            gray_errors.append(gray_err)
            winner = 'pretrained' if pre_err < fresh_err else 'fresh' if fresh_err < pre_err else 'tie'
            stats = dict(pretrained_ab_mae=pre_err, fresh_ab_mae=fresh_err,
                         grayscale_ab_mae=gray_err, winner=winner)
            print(f'  {rec["id"]}: pretrained={pre_err:.5f} fresh={fresh_err:.5f} gray={gray_err:.5f} -> {winner}',
                  flush=True)
        else:
            input_chromas.append(roi_chroma(rgb, box, mask))
            pre_c = roi_chroma(pre_result, box, mask)
            fresh_c = roi_chroma(fresh_result, box, mask)
            delta = roi_disagreement(pre_result, fresh_result, box, mask)
            pre_chromas.append(pre_c)
            fresh_chromas.append(fresh_c)
            disagreements.append(delta)
            stats = dict(pretrained_chroma=pre_c, fresh_chroma=fresh_c,
                         disagreement=delta, winner=None)
            print(f'  {rec["id"]}: chroma pre={pre_c:.1f} fresh={fresh_c:.1f} delta={delta:.1f}', flush=True)

        # Three panels cropped to the threat ROI; absolute paths, relativized by the
        # HTML writer. JPEG keeps the large CT test set manageable on disk.
        panels = {
            'threat': roi_crop(rgb, box),
            'pretrained': roi_crop(pre_result, box),
            'fresh': roi_crop(fresh_result, box),
        }
        files = {}
        board_imgs = []
        for key in ('threat', 'pretrained', 'fresh'):
            path = images_dir / f'{rec["id"]}_{key}.jpg'
            board_imgs.append(save_panel(panels[key], path, panel_max, panel_quality))
            files[key] = str(path.resolve())

        # Combined triptych board for direct side-by-side viewing outside the HTML.
        w = max(im.width for im in board_imgs)
        h = max(im.height for im in board_imgs)
        board = Image.new('RGB', (w * 3 + 32, h + 44), 'white')
        draw = ImageDraw.Draw(board)
        for i, (im, label) in enumerate(zip(board_imgs, board_labels)):
            x = i * (w + 16)
            board.paste(im, (x, 36))
            draw.text((x, 10), label, fill='black')
        triptych = f'{rec["id"]}_triptych.jpg'
        board.save(images_dir / triptych, 'JPEG', quality=panel_quality)
        files['triptych'] = str((images_dir / triptych).resolve())

        rows.append(dict(id=rec['id'], image=rec['image'], split=rec['split'], files=files, **stats))

    if gt_mode:
        metrics = dict(
            threat=threat,
            split=split,
            images=len(rows),
            reference='color',
            pretrained_mean_ab_mae=float(np.mean(pre_errors)),
            fresh_mean_ab_mae=float(np.mean(fresh_errors)),
            grayscale_mean_ab_mae=float(np.mean(gray_errors)),
            pretrained_wins=sum(1 for r in rows if r['winner'] == 'pretrained'),
            fresh_wins=sum(1 for r in rows if r['winner'] == 'fresh'),
            ties=sum(1 for r in rows if r['winner'] == 'tie'),
            best_model='pretrained' if np.mean(pre_errors) < np.mean(fresh_errors) else 'fresh',
            pretrained_checkpoint=str(Path(pretrained_ckpt).resolve()),
            fresh_checkpoint=str(Path(fresh_ckpt).resolve()),
            note='Masked ROI Lab ab MAE on the held-out split; lower is better. Scanner-color reconstruction, not material/CT color accuracy.',
            generated=time.strftime('%Y-%m-%d %H:%M:%S'),
        )
    else:
        metrics = dict(
            threat=threat,
            split=split,
            images=len(rows),
            reference='none',
            input_mean_chroma=float(np.mean(input_chromas)),
            pretrained_mean_chroma=float(np.mean(pre_chromas)),
            fresh_mean_chroma=float(np.mean(fresh_chromas)),
            mean_disagreement=float(np.mean(disagreements)),
            best_model='visual',
            pretrained_checkpoint=str(Path(pretrained_ckpt).resolve()),
            fresh_checkpoint=str(Path(fresh_ckpt).resolve()),
            note=('CT-volume inference test: inputs are grayscale so no color accuracy metric exists. '
                  'Chroma (mean |ab| in mask, Lab 0-128) and model disagreement are descriptive only; '
                  'the visual panels are the comparison.'),
            generated=time.strftime('%Y-%m-%d %H:%M:%S'),
        )
    (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    return metrics, rows


def _src(path, html_dir):
    """Path for an <img src>: relative to the HTML file when possible."""
    p = Path(path)
    try:
        return Path(os.path.relpath(p, html_dir)).as_posix()
    except ValueError:
        return p.as_posix()


def build_threat_section(threat, metrics, rows, html_dir):
    """HTML for one threat: metrics header + per-image 3-panel comparisons."""
    parts = [f'<section class="threat"><h2>{html.escape(threat)}</h2>']
    gt = metrics.get('reference', 'color') == 'color'
    if gt:
        winner = metrics['best_model']
        parts.append(
            f'<div class="summary">'
            f'<span>Images: <b>{metrics["images"]}</b> ({html.escape(metrics["split"])} split)</span>'
            f'<span>Pretrained MAE: <b>{metrics["pretrained_mean_ab_mae"]:.5f}</b></span>'
            f'<span>Fresh MAE: <b>{metrics["fresh_mean_ab_mae"]:.5f}</b></span>'
            f'<span>Grayscale baseline: <b>{metrics["grayscale_mean_ab_mae"]:.5f}</b></span>'
            f'<span class="badge winner-{html.escape(winner)}">Best: {html.escape(winner.upper())}</span>'
            f'</div>')
        parts.append(f'<p class="detail">Per-image wins &mdash; pretrained: {metrics["pretrained_wins"]}, '
                     f'fresh: {metrics["fresh_wins"]}, ties: {metrics["ties"]}</p>')
    else:
        parts.append(
            f'<div class="summary">'
            f'<span>Test images: <b>{metrics["images"]}</b> ({html.escape(metrics["split"])} split)</span>'
            f'<span>Input: <b>grayscale CT slices</b> (no color reference)</span>'
            f'<span>Pretrained chroma: <b>{metrics["pretrained_mean_chroma"]:.1f}</b></span>'
            f'<span>Fresh chroma: <b>{metrics["fresh_mean_chroma"]:.1f}</b></span>'
            f'<span>Disagreement: <b>{metrics["mean_disagreement"]:.1f}</b></span>'
            f'<span class="badge winner-visual">Compare visually</span>'
            f'</div>')
        parts.append('<p class="detail">Chroma = mean |ab| inside the threat mask (Lab units, 0&ndash;128); '
                     'disagreement = mean |ab| difference between the two colorizations. The CT input carries '
                     'no color, so there is no accuracy metric &mdash; judge the panels by eye.</p>')
    input_label = 'Threat (ground truth)' if gt else 'CT slice (input)'
    for row in rows:
        pre_cls = 'best' if row.get('winner') == 'pretrained' else ''
        fresh_cls = 'best' if row.get('winner') == 'fresh' else ''
        if gt:
            stats_text = (f' &middot; pretrained {row["pretrained_ab_mae"]:.5f} / fresh {row["fresh_ab_mae"]:.5f}'
                          f' / gray {row["grayscale_ab_mae"]:.5f}')
        else:
            stats_text = (f' &middot; chroma: pretrained {row["pretrained_chroma"]:.1f}'
                          f' / fresh {row["fresh_chroma"]:.1f} / &Delta; {row["disagreement"]:.1f}')
        parts.append(
            f'<figure class="triptych">'
            f'<figcaption>{html.escape(row["id"])} &middot; {html.escape(Path(row["image"]).name)}'
            f'{stats_text}</figcaption>'
            f'<div class="panels">'
            f'<div class="panel"><img src="{html.escape(_src(row["files"]["threat"], html_dir))}"><span>{html.escape(input_label)}</span></div>'
            f'<div class="panel {pre_cls}"><img src="{html.escape(_src(row["files"]["pretrained"], html_dir))}"><span>Pretrained U-Net</span></div>'
            f'<div class="panel {fresh_cls}"><img src="{html.escape(_src(row["files"]["fresh"], html_dir))}"><span>Fresh U-Net</span></div>'
            f'</div></figure>')
    parts.append('</section>')
    return '\n'.join(parts)


def write_result_html(output_path, all_results):
    """Master result.html: three images per test image (threat, pretrained, fresh)."""
    output_path = Path(output_path)
    html_dir = output_path.resolve().parent
    sections = [build_threat_section(t, m, r, html_dir) for t, m, r in all_results]
    overview_rows = []
    for threat, metrics, _ in all_results:
        if metrics.get('reference') == 'none':
            pre_cell = f'{metrics["pretrained_mean_chroma"]:.1f} chroma'
            fresh_cell = f'{metrics["fresh_mean_chroma"]:.1f} chroma'
            gray_cell = '&mdash;'
            best_cell = 'visual'
        else:
            pre_cell = f'{metrics["pretrained_mean_ab_mae"]:.5f} MAE'
            fresh_cell = f'{metrics["fresh_mean_ab_mae"]:.5f} MAE'
            gray_cell = f'{metrics["grayscale_mean_ab_mae"]:.5f} MAE'
            best_cell = metrics['best_model']
        overview_rows.append(
            f'<tr><td>{html.escape(threat)}</td><td>{metrics["images"]}</td>'
            f'<td>{pre_cell}</td>'
            f'<td>{fresh_cell}</td>'
            f'<td>{gray_cell}</td>'
            f'<td><b>{html.escape(best_cell)}</b></td></tr>')

    doc = f'''<!doctype html>
<meta charset="utf-8">
<title>UNET Transfer Experiment — Colorization Comparison</title>
<style>
  body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 1200px; margin: 30px auto;
         background: #eef1f4; color: #14181d; padding: 0 16px 60px; }}
  h1 {{ font-size: 26px; }} h2 {{ font-size: 20px; margin-top: 40px; border-bottom: 2px solid #ccd3da; padding-bottom: 6px; }}
  table {{ border-collapse: collapse; background: white; margin: 16px 0; width: 100%; }}
  th, td {{ border: 1px solid #ccd3da; padding: 8px 12px; text-align: left; }}
  th {{ background: #dde3e9; }}
  .summary {{ display: flex; flex-wrap: wrap; gap: 16px; background: white; border: 1px solid #ccd3da;
              border-radius: 8px; padding: 12px 16px; margin: 12px 0; }}
  .badge {{ padding: 2px 10px; border-radius: 12px; font-weight: 600; }}
  .winner-pretrained {{ background: #cfe8ff; }} .winner-fresh {{ background: #d7f5db; }}
  .winner-visual {{ background: #fff3bf; }}
  .detail {{ color: #4a5560; font-size: 13px; }}
  .triptych {{ background: white; border: 1px solid #ccd3da; border-radius: 8px;
               padding: 14px; margin: 18px 0; }}
  .triptych figcaption {{ font-size: 13px; color: #4a5560; margin-bottom: 10px; }}
  .panels {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .panel {{ display: flex; flex-direction: column; align-items: center; gap: 6px; padding: 6px;
            border: 2px solid transparent; border-radius: 6px; background: #f6f8fa; }}
  .panel.best {{ border-color: #2f9e44; background: #ebfbee; }}
  .panel span {{ font-size: 12px; font-weight: 600; }}
  .panel img {{ max-width: 100%; height: auto; border-radius: 4px; }}
  .note {{ font-size: 13px; color: #4a5560; background: #fff8e6; border: 1px solid #f0e0b0;
           border-radius: 6px; padding: 10px 14px; }}
</style>
<h1>UNET Transfer Experiment &mdash; Colorization Comparison</h1>
<p>Three panels per test image, left to right: the threat input (a <strong>CT volume slice</strong>),
colorization from the <strong>pretrained</strong> (pocket-knife fine-tuned) U-Net, and colorization
from the <strong>fresh</strong> (from-scratch) U-Net. Both U-Nets are trained only on colored threat
X-rays; testing runs on the grayscale CT volume. Since CT inputs carry no color, the comparison is
visual (yellow badge) &mdash; where a test set does have color ground truth, a green border marks the
lower-ab-MAE model.</p>
<table>
<tr><th>Threat</th><th>Test images</th><th>Pretrained</th><th>Fresh</th><th>Grayscale baseline</th><th>Best</th></tr>
{"".join(overview_rows)}
</table>
{"".join(sections)}
<p class="note">CT-volume tests report mean output chroma (Lab 0&ndash;128) and model disagreement
inside the threat mask; these are descriptive, not material/CT color accuracy &mdash; the panels are
the comparison. Color-ground-truth tests report masked ROI Lab ab MAE vs the grayscale baseline
(lower is better), measuring scanner-color reconstruction on training-family data.</p>
'''
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding='utf-8')
    print(f'\nResult written: {output_path.resolve()}')


def main():
    parser = argparse.ArgumentParser(description="Compare pretrained vs fresh U-Net and build result.html")
    parser.add_argument('--threat', help='Threat class name')
    parser.add_argument('--manifest', type=Path, help='Threat manifest JSON')
    parser.add_argument('--pretrained', type=Path, help='Pretrained fine-tuned checkpoint')
    parser.add_argument('--fresh', type=Path, help='Fresh from-scratch checkpoint')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/comparison/single',
                        help='Output directory for this threat comparison')
    parser.add_argument('--split', choices=['test', 'val', 'train', 'all'], default='test')
    parser.add_argument('--reference', choices=['auto', 'color', 'none'], default='auto',
                        help="Color ground truth: auto-detect from inputs (default), force color MAE metrics, "
                             "or force the no-reference (grayscale CT) qualitative mode")
    parser.add_argument('--panel-max', type=int, default=1024,
                        help='Downscale panels to this longest side in pixels (0 = keep original)')
    parser.add_argument('--panel-quality', type=int, default=90, help='JPEG quality for saved panels')
    parser.add_argument('--result-html', type=Path, default=ROOT / 'result.html',
                        help='Path for the final result.html (single-threat mode)')
    parser.add_argument('--all-threats', action='store_true',
                        help='Evaluate every threat that has pretrained+fresh checkpoints and write one result.html')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')

    args = parser.parse_args()
    device = device_for(args.device)

    if args.all_threats:
        # Scan outputs/pretrained and outputs/fresh for matching threat folders.
        pre_dir = ROOT / 'outputs' / 'pretrained'
        fresh_dir = ROOT / 'outputs' / 'fresh'
        all_results = []
        threats = sorted({p.name for p in pre_dir.iterdir() if p.is_dir()} &
                         {p.name for p in fresh_dir.iterdir() if p.is_dir()})
        if not threats:
            raise SystemExit('No threats found with both pretrained and fresh checkpoints in outputs/.')
        for threat in threats:
            # Prefer the inference-only CT test manifest (<threat>_ct.json) when present.
            manifest = ROOT / 'data' / 'threat_manifests' / f'{threat}_ct.json'
            if not manifest.exists():
                manifest = ROOT / 'data' / 'threat_manifests' / f'{threat}.json'
            if not manifest.exists():
                print(f'Skipping {threat}: manifest not found at {manifest}')
                continue
            pre_ckpt = pre_dir / threat / 'final.pt'
            fresh_ckpt = fresh_dir / threat / 'final.pt'
            if not pre_ckpt.exists():
                pre_ckpt = pre_dir / threat / 'best.pt'
            if not fresh_ckpt.exists():
                fresh_ckpt = fresh_dir / threat / 'best.pt'
            if not pre_ckpt.exists() or not fresh_ckpt.exists():
                print(f'Skipping {threat}: missing checkpoint(s).')
                continue
            print(f'Evaluating {threat} on {manifest.name}...')
            metrics, rows = evaluate_threat(threat, manifest, pre_ckpt, fresh_ckpt,
                                            ROOT / 'reports' / 'comparison' / threat, device,
                                            split=args.split, reference=args.reference,
                                            panel_max=args.panel_max, panel_quality=args.panel_quality)
            all_results.append((threat, metrics, rows))
        write_result_html(args.result_html, all_results)
        return

    if not (args.threat and args.manifest and args.pretrained and args.fresh):
        parser.error('Provide --threat, --manifest, --pretrained and --fresh, or use --all-threats.')

    metrics, rows = evaluate_threat(args.threat, args.manifest, args.pretrained, args.fresh,
                                    args.output, device, split=args.split, reference=args.reference,
                                    panel_max=args.panel_max, panel_quality=args.panel_quality)
    write_result_html(args.result_html, [(args.threat, metrics, rows)])


if __name__ == '__main__':
    main()