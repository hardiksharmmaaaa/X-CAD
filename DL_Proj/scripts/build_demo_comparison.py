"""Frozen-checkpoint inference on common CT projections; never trains models.

Run with the existing ML interpreter from any working directory.
Outputs DL_Proj/results.html and work_comparison_v1/ (keep together).
Use --render-only to refresh HTML without running inference again.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path[:0] = [str(ROOT / 'src'), str(WORKSPACE / 'UNET_exp'),
                str(WORKSPACE / 'threat_colorization/src')]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def resolve_record(path):
    p = Path(path)
    if p.is_file():
        return p
    # Historical manifests may refer to the previous checkout location.
    normalized = str(path).replace('\\', '/')
    if '/DL_Proj/' in normalized:
        p = ROOT / normalized.split('/DL_Proj/', 1)[1]
    if not p.is_file():
        raise FileNotFoundError(path)
    return p


def candidates():
    base = WORKSPACE / 'UNET_exp/runs/stcray_v1'
    locked = json.loads((base / 'locked_checkpoints.json').read_text())
    models = []
    for key, row in locked.items():
        tag = 'stcray_pretrain' if key == 'source' else key
        p = base / 'models' / tag / 'best.pt'
        source = key == 'source'
        transfer = '_transfer_' in tag
        seed = 42 if source else int(tag.rsplit('_', 1)[1])
        title = 'STCRay U-Net' if source else tag.replace('pocket_knife', 'Knife').replace('wrench', 'Wrench').replace('_', ' ')
        training = ('STCRay full image support, not segmented threats' if source else
                    ('STCRay pretraining + local masked ' if transfer else 'Local masked ') +
                    ('knife X-rays' if tag.startswith('pocket') else 'wrench X-rays'))
        models.append(dict(id=tag, title=title, family='RegionUNet', seed=seed,
                           training=training, checkpoint=p, expected_hash=row['sha256'],
                           adapter='new_region', scope='general' if source else ('knife' if tag.startswith('pocket') else 'wrench')))
    models.append(dict(id='region_pilot', title='Knife region pilot', family='RegionUNet', seed=42,
                       training='All 52 local knife views; training-only pilot; live app default',
                       checkpoint=WORKSPACE / 'threat_colorization/outputs/region_scratch_256_seed42/final.pt',
                       adapter='original_region', scope='knife'))
    for tag, folder, name in [('cut', 'work', 'CUT'), ('cyclegan', 'work_cyclegan', 'CycleGAN'), ('sp_cut', 'work_sp_cut', 'SP-CUT')]:
        models.append(dict(id=tag, title=name, family='Unpaired translation', seed=42,
                           training='CT training projections + 105 local X-ray crops; no STCRay target',
                           checkpoint=ROOT / folder / 'checkpoints' / tag / 'best.pt',
                           adapter='translation', scope='mixed'))
    return models


def render(out):
    data = json.loads((out / 'manifest.json').read_text())
    live_path = out / 'live_check/verification.json'
    data['live'] = json.loads(live_path.read_text()) if live_path.exists() else None
    template = (Path(__file__).parent / 'demo_results_template.html').read_text(encoding='utf-8')
    text = template.replace('__DATA__', json.dumps(data, ensure_ascii=True).replace('</', '<\\/'))
    (ROOT / 'results.html').write_text(text, encoding='utf-8')
    print('Wrote', ROOT / 'results.html', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    out = ROOT / 'work_comparison_v1'
    if args.render_only:
        render(out)
        return
    if out.exists():
        raise SystemExit(f'{out} already exists. Preserve the frozen run; use --render-only for HTML changes.')
    import numpy as np
    from PIL import Image
    import torch
    from evaluate_comparison import load_model, infer as new_infer
    from threat_colorization.cli import infer as original_infer
    from project4.config import load_config
    from project4.models import build_model
    from project4.evaluation.structure import structure_preservation

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable; choose --device cpu explicitly.')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    models = candidates()
    for m in models:
        if not m['checkpoint'].is_file():
            raise FileNotFoundError(m['checkpoint'])
        m['sha256'] = digest(m['checkpoint'])
        if m.get('expected_hash') and m['sha256'] != m['expected_hash']:
            raise ValueError(f'Locked checkpoint hash mismatch: {m["id"]}')
    records = json.loads((ROOT / 'work/manifests/all.json').read_text())
    selected = sorted([r for r in records if r['domain'] == 'source' and int(r['id'].rsplit('_v', 1)[1]) % 4 == 0], key=lambda r: r['id'])
    if len(selected) != 84:
        raise ValueError(f'Expected 84 fixed views from the audited dataset; got {len(selected)}. Review selection before running.')
    out.mkdir()
    (out / 'inputs').mkdir()
    (out / 'predictions').mkdir()
    samples = []
    for r in selected:
        uid = r['id']
        src, mask_path = resolve_record(r['path']), resolve_record(r['mask_path'])
        gray = np.array(Image.open(src).convert('L'))
        mask = np.array(Image.open(mask_path).convert('L')) > 127
        if gray.shape != (256, 256) or mask.shape != gray.shape or not mask.any() or mask.all():
            raise ValueError(f'Invalid common input/mask: {uid}')
        rgb = np.repeat(gray[..., None], 3, axis=2)
        Image.fromarray(gray).save(out / 'inputs' / f'{uid}.png')
        Image.fromarray(mask.astype('uint8') * 255).save(out / 'inputs' / f'{uid}_mask.png')
        Image.fromarray(np.dstack([rgb, mask.astype('uint8')*255])).save(out / 'inputs' / f'{uid}_upload.png')
        Image.fromarray(np.where(mask[..., None], rgb, 255).astype('uint8')).save(out / 'inputs' / f'{uid}_white.png')
        samples.append(dict(id=uid, object=r['group_id'].split(':')[-1], split=r['split'],
                            yaw=int(uid.rsplit('_v', 1)[1])*15,
                            source_sha256=digest(src), mask_sha256=digest(mask_path),
                            source=str(src.relative_to(ROOT)).replace('\\','/'),
                            input=f'work_comparison_v1/inputs/{uid}.png', mask=f'work_comparison_v1/inputs/{uid}_mask.png',
                            white=f'work_comparison_v1/inputs/{uid}_white.png', upload=f'work_comparison_v1/inputs/{uid}_upload.png',
                            outputs={}))
    protocol = dict(created=datetime.now(timezone.utc).isoformat(),
                    input_kind='Actual CT-derived grayscale projections, not shaded viewer screenshots',
                    selection='All 14 available CT objects; views 0,4,8,12,16,20 (0,60,120,180,240,300 degrees). No output-based selection.',
                    count=len(samples), split_counts=dict(Counter(s['split'] for s in samples)),
                    preprocessing='Original 256x256 CT projection bytes, unchanged polarity/brightness. No blur, histogram match or retouching.',
                    adapters='U-Net uses its own trained Lab/mask packing; GAN/CUT uses original grayscale /127.5-1. Same input geometry and source pixels.',
                    seed_policy='All three saved fresh/transfer seeds included; 42 is the predetermined display default, not selected by results.',
                    limits=['No paired CT color ground truth; no color accuracy or winner claimed.',
                            'GAN/CUT source split is shown; train objects were seen by those translators. Cross-repository physical-object identity is not fully verified.',
                            'These examples are a development/demo comparison, not a new blind test.',
                            'Specialist knife/wrench U-Nets are applied to every object; outputs on other categories are out-of-domain probes.',
                            'White-background cutouts are postprocessing using the supplied mask; inspect raw mode to see generated background artifacts.',
                            'SP-CUT checkpoint comes from the historical unmasked, scale-mismatched structure-loss implementation.',
                            'The training data and losses differ across methods, so this is a practical checkpoint comparison, not an architecture-only controlled trial.'],
                    missing=['Older 2D_colorization STCRay ColorUNet checkpoint not found at its recorded output location; excluded rather than substituted.'],
                    device=args.device, torch=str(torch.__version__))
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'inputs.json', samples)
    all_metrics = {}
    for m in models:
        started = time.perf_counter()
        print('Generating', m['id'], 'on', len(samples), 'common inputs', flush=True)
        dest = out / 'predictions' / m['id']; dest.mkdir()
        if m['adapter'] == 'translation':
            cfg = load_config(ROOT / 'configs/default.yaml', {'model': {'name': m['id'], 'lambda_struct': 1.0 if m['id']=='sp_cut' else 0.0}})
            model = build_model(cfg, device=args.device).to(args.device)
            payload = torch.load(m['checkpoint'], map_location='cpu', weights_only=True)
            model.load_state_dict(payload['model'], strict=True); model.eval()
            m['epoch'] = int(payload['epoch']) + 1
            m['normalization'] = '1x256x256 grayscale /127.5-1 -> RGB [-1,1]; no mask supplied to generator'
        else:
            model, cfg = load_model(m['checkpoint'], torch.device(args.device))
            payload = torch.load(m['checkpoint'], map_location='cpu', weights_only=True)
            m['epoch'] = int(payload['epoch'])
            m['normalization'] = 'Lab L/50-1 + binary mask, tight ROI and mask-weighted resize -> a,b/128; original lightness retained'
        del payload
        rows = []
        for s in samples:
            gray = np.array(Image.open(ROOT / s['input']).convert('L'))
            rgb = np.repeat(gray[...,None],3,axis=2)
            mask = np.array(Image.open(ROOT / s['mask']).convert('L')) > 127
            if m['adapter'] == 'translation':
                x = torch.from_numpy(gray.copy()).float().div(127.5).sub(1)[None,None].to(args.device)
                with torch.inference_mode():
                    y = model.translate(x)[0]
                if not bool(torch.isfinite(y).all()):
                    raise ValueError('Nonfinite output: '+m['id']+'/'+s['id'])
                result = np.clip((y.float().cpu().numpy().transpose(1,2,0)+1)*127.5,0,255).astype('uint8')
            else:
                fn = original_infer if m['adapter']=='original_region' else new_infer
                result, _ = fn(model, rgb, mask, cfg['size'], torch.device(args.device))
            if result.shape != rgb.shape:
                raise ValueError('Output geometry changed')
            raw = dest / f'{s["id"]}.png'
            cutout = dest / f'{s["id"]}_white.png'
            Image.fromarray(result).save(raw)
            Image.fromarray(np.where(mask[...,None], result,255).astype('uint8')).save(cutout)
            metric = structure_preservation(gray,result,mask=mask)
            metric['outside_mask_rgb_mae'] = float(np.abs(result.astype(float)-rgb.astype(float))[~mask].mean())
            metric['id']=s['id']
            rows.append(metric)
            s['outputs'][m['id']] = dict(raw=raw.relative_to(ROOT).as_posix(),white=cutout.relative_to(ROOT).as_posix(),
                                         sha256=digest(raw),metrics=metric)
        m['checkpoint'] = m['checkpoint'].relative_to(WORKSPACE).as_posix()
        m['inference_seconds_total'] = round(time.perf_counter()-started,3)
        all_metrics[m['id']] = rows
        del model
        if args.device=='cuda': torch.cuda.empty_cache()
        print('Completed',m['id'],flush=True)
    refs = [r for r in records if r['domain']=='target' and r['split']=='test'][:8]
    references = [dict(id=r['id'],path=resolve_record(r['path']).relative_to(ROOT).as_posix()) for r in refs]
    data = dict(protocol=protocol,models=models,samples=samples,references=references)
    write_json(out / 'checkpoint_inventory.json', models)
    write_json(out / 'metrics.json', all_metrics)
    write_json(out / 'manifest.json', data)
    render(out)
    write_json(out / 'completed.json',dict(completed=True,samples=len(samples),models=len(models),predictions=len(samples)*len(models)))
    print('DONE:',len(samples)*len(models),'actual checkpoint predictions',flush=True)


if __name__ == '__main__':
    main()
