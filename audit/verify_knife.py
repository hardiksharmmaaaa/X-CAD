"""Inspect saved knife weights and validate local data without training or changing manifests."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'Colorization_newdata_exp'
sys.path.insert(0, str(ROOT / '2D_colorization'))
from colorization.color_data import load_manifest, read_image, pixel_hash, ColorDataset
from colorization.learned_colors import load_checkpoint, ColorUNet, infer_image

torch.set_num_threads(2)
model, best = load_checkpoint(EXP / 'outputs/knife_scratch_256_seed42/best.pt')
model.eval()
last = torch.load(EXP / 'outputs/knife_scratch_256_seed42/last.pt', map_location='cpu', weights_only=True)
with (EXP / 'color_dataset/knife_manifest.csv').open(newline='') as handle:
    rows = list(csv.DictReader(handle))
report = {'best_epoch': best['epoch'], 'last_epoch': last['epoch'],
          'best_score': best['best_score'], 'config': best['config'],
          'trainable_parameters': sum(p.numel() for p in model.parameters()),
          'weights_finite': all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()),
          'manifest_paths_missing': sum(not (EXP / 'color_dataset' / r['image']).exists() for r in rows),
          'split_counts': dict(Counter(r['split'] for r in rows))}
try:
    load_manifest(EXP / 'color_dataset/knife_manifest.csv')
    report['original_manifest_loadable'] = True
except (OSError, ValueError) as error:
    report['original_manifest_loadable'] = False
    report['original_manifest_error'] = str(error)
report['local_hash_mismatches'] = []
for row in rows:
    path = EXP / 'knife-xray' / Path(row['image']).name
    if pixel_hash(read_image(path, color_target=True)) != row['sha256']:
        report['local_hash_mismatches'].append(str(path))
    row['image'] = str(path)
report['unique_decoded_hashes'] = len({r['sha256'] for r in rows})
report['split_groups_disjoint'] = all(len({r['split'] for r in rows if r['group_id']==g})==1
                                      for g in {r['group_id'] for r in rows})
report['checkpoint_split_records_match'] = all(best['data_splits'].get(r['sha256']) ==
                                              [r['dataset'], r['group_id'], r['split']] for r in rows)
saved_hash = json.loads((EXP / 'analysis/code_sha256.json').read_text())
report['recorded_source_hash_matches'] = {name: hashlib.sha256((ROOT/'2D_colorization'/name).read_bytes()).hexdigest()==digest
                                         for name,digest in saved_hash.items()}
report['source_note'] = 'Shared source now includes path-relocation support for resume; original hash record is preserved.'
torch.manual_seed(best['config']['seed'])
fresh = ColorUNet(len(best['config']['styles']), best['config']['base_channels']).eval()
report['state_tensors_different_from_seeded_initialization'] = sum(
    not torch.equal(v, fresh.state_dict()[k]) for k,v in model.state_dict().items())
report['state_tensor_count'] = len(model.state_dict())
dataset = ColorDataset([r for r in rows if r['split']=='val'], best['config']['styles'], best['config']['size'])
errors = Counter()
denominator = 0.0
with torch.inference_mode():
    for light, target, valid, style in dataset:
        identifier = torch.tensor([style])
        for name, net in [('trained', model), ('random_initialization', fresh)]:
            predicted = net(light[None], identifier)[0]
            errors[name] += float(((predicted-target).abs()*valid).sum())
        errors['grayscale'] += float((target.abs()*valid).sum())
        denominator += float(2*valid.sum())
report['validation_ab_mae_cpu'] = {k:v/denominator for k,v in errors.items()}
# A zero-color model must produce grayscale even when supplied an RGB reference.
class ZeroChroma(torch.nn.Module):
    def forward(self, light, style):
        return torch.zeros(light.shape[0], 2, *light.shape[-2:], device=light.device)
rgb = read_image(Path(rows[0]['image']))
gray = infer_image(ZeroChroma(), rgb, best['config']['size'], 0, 'cpu')
report['zero_model_output_max_channel_spread_uint8'] = int(np.ptp(gray.astype(np.int16), axis=-1).max())
report['scope'] = 'CPU validation and zero-chroma inference probe; no training, no test-set tuning, no manifest changes.'
(ROOT / 'audit/knife_verification.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
print(json.dumps(report, indent=2))
