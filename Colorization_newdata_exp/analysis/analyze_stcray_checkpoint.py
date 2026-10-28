"""Read-only checkpoint inspection and knife validation comparison; no fitting."""
import hashlib
import json
from pathlib import Path
import sys
import argparse

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / '2D_colorization'))
from colorization.color_data import ColorDataset, lab_to_rgb, load_manifest
from colorization.learned_colors import load_checkpoint

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, default=ROOT.parent / '2D_colorization/outputs/stcray_unet_256_01',
                    help='Directory containing the original STCray checkpoint (not bundled here).')
SOURCE = parser.parse_args().source.resolve()
OUT = ROOT / 'analysis/stcray_checkpoint_review'
OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

pretrained, checkpoint = load_checkpoint(SOURCE / 'best.pt')
scratch, scratch_checkpoint = load_checkpoint(ROOT / 'outputs/knife_scratch_256_seed42/best.pt')
report = {'source': str(SOURCE), 'device': device, 'config': checkpoint['config'],
          'checkpoint_keys': list(checkpoint),
          'parameters': sum(p.numel() for p in pretrained.parameters()),
          'best_epoch': checkpoint.get('epoch'), 'best_score': checkpoint.get('best_score'),
          'val_metrics': checkpoint.get('val_metrics'),
          'checkpoint_sha256': hashlib.sha256((SOURCE / 'best.pt').read_bytes()).hexdigest()}
print(json.dumps(report, indent=2), flush=True)
try:
    last = torch.load(SOURCE / 'last.pt', map_location='cpu', weights_only=True)
    report['last_checkpoint'] = {'loadable': True, 'epoch': last.get('epoch'), 'best_score': last.get('best_score'),
                                 'has_optimizer': 'optimizer' in last}
    del last
except Exception as exc:
    report['last_checkpoint'] = {'loadable': False, 'error': str(exc)}
history = json.loads((SOURCE / 'history.json').read_text())
report['history_length'] = len(history)
report['history_first'] = history[0]
report['history_last'] = history[-1]
report['run_status'] = json.loads((SOURCE / 'run_status.json').read_text())
source_audit = json.loads((SOURCE / 'data_audit.json').read_text())
report['source_counts'] = source_audit['counts']
report['source_group_count'] = source_audit.get('group_count')
knife_audit = load_manifest(ROOT / 'color_dataset/knife_manifest.csv')
source_hashes = set(checkpoint.get('data_splits', {}))
report['knife_exact_hash_overlaps_with_source_checkpoint'] = [r['image'] for r in knife_audit['records'] if r['sha256'] in source_hashes]
ps, ss = pretrained.state_dict(), scratch.state_dict()
report['same_state_keys_and_shapes'] = set(ps) == set(ss) and all(ps[k].shape == ss[k].shape for k in ps)
report['all_pretrained_weights_finite'] = all(bool(torch.isfinite(v).all()) for v in ps.values())
report['source_code_matches'] = {}
for name in ('learned_colors.py', 'materials.py', 'color_data.py'):
    other = ROOT.parent / '2D_colorization/colorization' / name
    report['source_code_matches'][name] = {'shared_source': str(other),
                                          'sha256': hashlib.sha256(other.read_bytes()).hexdigest()}

rows = [r for r in knife_audit['records'] if r['split'] == 'val']
dataset = ColorDataset(rows, ['knife_xray'], 256)
models = {'stcray_without_finetuning': pretrained.to(device).eval(), 'knife_from_scratch': scratch.to(device).eval()}
errors = {name: 0.0 for name in (*models, 'grayscale')}
denominator = 0.0
visual_rows = []
per_image = []
with torch.inference_mode():
    for index, (light, target, valid, _) in enumerate(dataset):
        denominator += float(2 * valid.sum())
        predictions = {name: model(light[None].to(device), torch.zeros(1, dtype=torch.long, device=device))[0].cpu() for name, model in models.items()}
        predictions['grayscale'] = torch.zeros_like(target)
        row_metrics = {'image': rows[index]['image']}
        for name, prediction in predictions.items():
            numerator = float(((prediction - target).abs() * valid).sum())
            errors[name] += numerator
            row_metrics[name] = numerator / float(2 * valid.sum())
        per_image.append(row_metrics)
        light_lab = (light[0].numpy() + 1) * 50
        ys, xs = np.where(valid[0].numpy() > 0)
        panels = []
        for chroma in (predictions['grayscale'], predictions['stcray_without_finetuning'], predictions['knife_from_scratch'], target):
            rgb = lab_to_rgb(np.dstack((light_lab, chroma.numpy().transpose(1, 2, 0) * 128)))
            rgb = rgb[ys.min():ys.max()+1, xs.min():xs.max()+1]
            panels.append(Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).resize((256, 192)))
        strip = Image.new('RGB', (1024, 218), 'white')
        draw = ImageDraw.Draw(strip)
        for col, (panel, label) in enumerate(zip(panels, ('Grayscale', 'STCray: no fine-tuning', 'Knife: from scratch', 'Reference'))):
            strip.paste(panel, (col * 256, 26))
            draw.text((col * 256 + 5, 6), f'{index+1}. {label}', fill='black')
        visual_rows.append(strip)
report['knife_validation'] = {'images': len(rows), 'normalized_ab_mae': {k: v / denominator for k, v in errors.items()},
                              'per_image': per_image,
                              'note': 'Validation only; no training or test-set inference. Source style index 0 is stcray; knife model index 0 is knife_xray. Scores include background.'}
sheet = Image.new('RGB', (1024, 218 * len(visual_rows)), 'white')
for index, strip in enumerate(visual_rows):
    sheet.paste(strip, (0, index * 218))
sheet.save(OUT / 'knife_validation_comparison.jpg', quality=92)
(OUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in report.items() if k not in ('config', 'checkpoint_keys', 'knife_validation')}, indent=2), flush=True)
print(json.dumps(report['knife_validation']['normalized_ab_mae'], indent=2), flush=True)
