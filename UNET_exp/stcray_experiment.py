"""Audited STCray -> RegionUNet experiment, isolated from the historical run.

python stcray_experiment.py prepare --output runs/stcray_v1
python stcray_experiment.py run --output runs/stcray_v1

Only validation selects checkpoints. Test scoring runs after all training finishes.
Local target evaluation is explicitly same-object view generalization.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import html
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(WORKSPACE / 'threat_colorization' / 'src'))
from threat_colorization.color_space import pixel_hash, read_image, rgb_to_lab, lab_to_rgb
from threat_colorization.data import pack_region, read_mask
from threat_colorization.model import RegionUNet, region_l1
from evaluate_comparison import infer, roi_ab_mae


def replace_with_retry(temporary, path):
    # Windows readers/antivirus can briefly deny replacement of an open file.
    for attempt in range(40):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(.1)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    replace_with_retry(temporary,path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def object_group(group):
    """Retain original duplicate components, merge bag variants of named objects."""
    return re.sub(r'_b\d+(?=\b|[^0-9])', '', group.casefold())


def verify_isolation(records):
    groups, hashes = {}, {}
    for r in records:
        for index, key in ((groups, r['group_id']), (hashes, r['sha256'])):
            if key in index and index[key] != r['split']:
                raise ValueError(f'Cross-split leakage: {key}')
            index[key] = r['split']
    if not all(any(r['split'] == s for r in records) for s in ('train', 'val', 'test')):
        raise ValueError('Independent train, validation, and test partitions required.')


def prepare_source():
    with (WORKSPACE / '2D_colorization/color_dataset/stcray/manifest.csv').open() as f:
        rows = list(csv.DictReader(f))
    priority = {'train': 0, 'val': 1, 'test': 2}
    assignments = {}
    excluded = []
    for r in rows:
        r['original_split'] = r['split']
        r['group_id'] = object_group(r['group_id'])
        g = r['group_id']
        assignments[g] = max(assignments.get(g, 'train'), r['split'], key=priority.get)
    kept = []
    for r in rows:
        if r['original_split'] != 'test' and assignments[r['group_id']] == 'test':
            excluded.append(dict(image=r['image'], reason='named object overlaps official test'))
            continue
        # Mixed objects with ambiguous identities cannot support object-disjoint validation.
        if r['original_split'] != 'test' and '+' in r['group_id']:
            excluded.append(dict(image=r['image'], reason='ambiguous multi-object identity'))
            continue
        r['split'] = assignments[r['group_id']]
        r['category'] = Path(r['image']).parent.name
        r['kind'] = 'stcray'
        kept.append(r)
    verify_isolation(kept)
    return kept, excluded


def cleaned_ct_mask(rgb):
    """Largest connected grayscale foreground excludes burned-in viewer labels."""
    gray = rgb.astype(np.float32).mean(2)
    corners = np.array([gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1]])
    mask = np.abs(gray - np.median(corners)) > 18
    labels, n = ndimage.label(mask)
    if not n:
        raise ValueError('Empty CT foreground')
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    return labels == sizes.argmax()


def prepare_targets(output):
    targets = {}
    for threat in ('pocket_knife', 'wrench'):
        old = json.loads((ROOT / 'data/threat_manifests' / f'{threat}.json').read_text())
        rows = sorted(old['records'], key=lambda r: Path(r['image']).name)
        n = len(rows)
        # Contiguous chronology with unused boundary views; no invented sessions.
        train_end, val_end = int(n * .60), int(n * .80)
        records = []
        for i, r in enumerate(rows):
            r = dict(r)
            r['image'] = str((WORKSPACE / r['image']).resolve())
            r['mask'] = str((WORKSPACE / r['mask']).resolve())
            r['sha256'] = r['image_sha256']
            r['kind'] = 'target'
            r['category'] = threat
            r['split'] = ('train' if i < train_end else 'gap' if i < train_end+2 else
                          'val' if i < val_end else 'gap' if i < val_end+2 else 'test')
            r['group_id'] = f'{threat}:chronological_{r["split"]}'
            records.append(r)
        verify_isolation([r for r in records if r['split'] != 'gap'])
        targets[threat] = records
    return targets


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    source, excluded = prepare_source()
    targets = prepare_targets(output)
    target_hashes = {r['sha256'] for rs in targets.values() for r in rs}
    overlap = [r for r in source if r['sha256'] in target_hashes]
    if overlap:
        raise ValueError('STCray/target exact duplicate: requires whole-group exclusion')
    protocol = dict(
        version=1, size=256, base_channels=32, source_epochs=60, source_patience=10,
        source_lr=3e-4, source_batch=32, target_epochs=200, target_patience=25,
        target_lr=1e-4, target_batch=8, seeds=[42, 123, 2026], weight_decay=1e-4,
        source_initialization='random; no historical checkpoint reused',
        source_split='Inherited decoded/near-copy exclusions; merge named objects across bags; '
                     'validation takes priority; exclude development objects overlapping test and ambiguous mixed objects.',
        source_identity_limit='Filename identities are proxies, not verified physical-object annotations; '
                              'official test uses unresolved timestamps. Unknown identity overlap cannot be ruled out.',
        target_split='Chronological 60/20/20 with two unused boundary views at each boundary; '
                     'same physical object/session; NOT independent-object accuracy. Previously inspected data, not a blind benchmark.',
        input='L/50-1 plus support mask; no reference a/b channels in model input',
        source_mask='Image support rectangle excluding padding, not a threat/material annotation',
        target_mask='Existing object masks; wrench automatic and unreviewed; CT largest component excludes annotations',
        selection='Lowest full-validation mean per-image masked ab MAE; tests only after all models locked',
        optimization='AdamW; flips; ReduceLROnPlateau; early stopping; gradient clipping; finite-loss checks',
        fairness='Same target learning rate, maximum epochs, patience, architecture, masks and seed-specific data order',
        ct='Qualitative CT viewer renderings only; no material-color accuracy claim',
        baseline='Grayscale, train-median constant ab, and train-only brightness-to-ab lookup',
        source_counts=dict(Counter(r['split'] for r in source)),
        target_counts={t: dict(Counter(r['split'] for r in rs)) for t, rs in targets.items()},
        inherited_manifest_sha256=hashlib.sha256((WORKSPACE/'2D_colorization/color_dataset/stcray/manifest.csv').read_bytes()).hexdigest(),
    )
    write_json(output / 'protocol.json', protocol)
    write_json(output / 'source_manifest.json', source)
    write_json(output / 'target_manifests.json', targets)
    write_json(output / 'source_exclusions.json', excluded)
    print(json.dumps(protocol, indent=2), flush=True)


def packed_record(r, size):
    rgb = read_image(Path(r['image']), color_target=True)
    if pixel_hash(rgb) != r['sha256']:
        raise ValueError(f'Changed pixels: {r["image"]}')
    if r['kind'] == 'target':
        mask = read_mask(Path(r['mask']), rgb.shape[:2])
        if hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest() != r['mask_sha256']:
            raise ValueError('Changed target mask')
        inputs, target, _ = pack_region(rgb, mask, size)
    else:
        h0, w0 = rgb.shape[:2]
        scale = min(size/h0, size/w0)
        h, w = max(1, round(h0*scale)), max(1, round(w0*scale))
        top, left = (size-h)//2, (size-w)//2
        lab = rgb_to_lab(np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR)))
        inputs = np.zeros((2, size, size), np.float32); inputs[0] = 1
        target = np.zeros((2, size, size), np.float32)
        inputs[0, top:top+h, left:left+w] = lab[..., 0]/50-1
        inputs[1, top:top+h, left:left+w] = 1
        target[:, top:top+h, left:left+w] = lab[..., 1:].transpose(2, 0, 1)/128
    return np.concatenate((inputs, target)).astype(np.float16)


def cache_records(records, path, size):
    meta_path = path.with_suffix('.json')
    identity = fingerprint(dict(records=records, size=size, packing_version=1))
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta['fingerprint'] != identity:
            raise ValueError('Cache does not match frozen manifest')
        return np.load(path, mmap_mode='r')
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16,
                                     shape=(len(records), 4, size, size))
    # Bounded map batches avoid buffering the entire dataset in worker futures.
    with ThreadPoolExecutor(max_workers=8) as executor:
        for start in range(0, len(records), 64):
            batch = records[start:start+64]
            for i, value in enumerate(executor.map(lambda r: packed_record(r, size), batch)):
                array[start+i] = value
            if start % 1024 == 0:
                print(f'Cache {path.stem}: {start+len(batch)}/{len(records)}', flush=True)
    array.flush()
    write_json(meta_path, dict(fingerprint=identity, images=len(records), verified_pixel_hashes=True))
    return array


class PackedDataset(Dataset):
    def __init__(self, array, indices, augment=False, seed=42):
        self.array, self.indices, self.augment = array, list(indices), augment
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        value = np.array(self.array[self.indices[i]], dtype=np.float32)
        if self.augment:
            rng = random.Random(f'{self.seed}:{self.epoch}:{i}')
            for axis in (1, 2):
                if rng.random() < .5:
                    value = np.flip(value, axis)
        value = torch.from_numpy(value.copy())
        return value[:2], value[2:]


def per_image_error(pred, target, mask):
    return ((pred-target).abs()*mask).sum((1, 2, 3))/(2*mask.sum((1, 2, 3))).clamp_min(1)


def score(model, loader, device, baselines=None):
    model.eval(); errors=[]; gray=[]; foreground=[]; baseline_errors=defaultdict(list)
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                p = model(x).float()
            errors.extend(per_image_error(p, y, x[:, 1:2]).cpu().tolist())
            gray.extend(per_image_error(torch.zeros_like(y), y, x[:, 1:2]).cpu().tolist())
            fg = x[:, 1:2] * (x[:, :1] < .96)
            foreground.extend(per_image_error(p, y, fg).cpu().tolist())
            if baselines:
                for name, baseline in baselines.items():
                    table = torch.as_tensor(baseline, device=device, dtype=torch.float32)
                    bins = ((x[:, 0]+1)*.5*255).round().long().clamp(0, 255)
                    bp = table[bins].permute(0, 3, 1, 2)
                    baseline_errors[name].extend(per_image_error(bp, y, x[:, 1:2]).cpu().tolist())
    result = dict(ab_mae=float(np.mean(errors)), grayscale_ab_mae=float(np.mean(gray)),
                  nonwhite_ab_mae=float(np.mean(foreground)), per_image=errors)
    result.update({k: float(np.mean(v)) for k, v in baseline_errors.items()})
    return result


def loader(array, indices, batch, augment=False, seed=42):
    ds = PackedDataset(array, indices, augment, seed)
    return DataLoader(ds, batch_size=batch, shuffle=augment, num_workers=0,
                      generator=torch.Generator().manual_seed(seed), pin_memory=True)


def save_checkpoint(path, state):
    tmp = path.with_suffix('.tmp'); torch.save(state, tmp); replace_with_retry(tmp,path)


def train(array, records, output, protocol, seed=42, pretrained=None, source=False):
    output.mkdir(parents=True, exist_ok=True)
    config = dict(format='region_lab_unet_v1', size=protocol['size'], base_channels=protocol['base_channels'],
                  seed=seed, source=source, initialization=str(pretrained) if pretrained else 'random',
                  manifest_fingerprint=fingerprint(records), protocol_fingerprint=fingerprint(protocol),
                  selection='minimum full validation mean per-image ab MAE')
    if (output/'completed.json').exists():
        if json.loads((output/'config.json').read_text()) != config:
            raise ValueError('Completed run configuration mismatch')
        return output/'best.pt'
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=RegionUNet(protocol['base_channels']).to(device)
    if pretrained:
        ck=torch.load(pretrained,map_location='cpu',weights_only=True)
        model.load_state_dict(ck['state_dict'],strict=True)
    batch=protocol['source_batch' if source else 'target_batch']
    lr=protocol['source_lr' if source else 'target_lr']
    epochs=protocol['source_epochs' if source else 'target_epochs']
    patience=protocol['source_patience' if source else 'target_patience']
    indices={s:[i for i,r in enumerate(records) if r['split']==s] for s in ('train','val')}
    if not indices['train'] or not indices['val']: raise ValueError('No train/val data')
    tr=loader(array,indices['train'],batch,True,seed)
    va=loader(array,indices['val'],batch*2)
    monitor_indices=indices['train'][::max(1,len(indices['train'])//1024)][:1024]
    monitor=loader(array,monitor_indices,batch*2)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=protocol['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=3 if source else 7,min_lr=1e-6)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    history=[]; best=float('inf'); stale=0; start=1; best_epoch=0
    if (output/'last.pt').exists():
        ck=torch.load(output/'last.pt',map_location='cpu',weights_only=True)
        if ck['config'] != config: raise ValueError('Resume configuration mismatch')
        model.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        history=ck['history'];best=ck['best'];stale=ck['stale'];start=ck['epoch']+1;best_epoch=ck['best_epoch']
        torch.set_rng_state(ck['torch_rng']);tr.generator.set_state(ck['loader_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(ck['cuda_rng'])
    write_json(output/'config.json',config)
    for epoch in range(start,epochs+1):
        begun=time.perf_counter();model.train();tr.dataset.epoch=epoch;total=0.;count=0
        for step,(x,y) in enumerate(tr):
            x,y=x.to(device),y.to(device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                pred=model(x);loss=region_l1(pred.float(),y,x[:,1:2])
            if not torch.isfinite(loss):raise ValueError('Non-finite loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer);scaler.update()
            total+=loss.item()*len(x);count+=len(x)
            if step%100==0:
                write_json(output/'status.json',dict(phase='train',epoch=epoch,batch=step,batches=len(tr),train_mae=total/count))
        val=score(model,va,device);fit=score(model,monitor,device)
        scheduler.step(val['ab_mae'])
        improved=val['ab_mae'] < best
        if improved: best=val['ab_mae'];best_epoch=epoch;stale=0
        else: stale+=1
        row=dict(epoch=epoch,train_augmented_mae=total/count,train_monitor_mae=fit['ab_mae'],
                 val_mae=val['ab_mae'],val_nonwhite_mae=val['nonwhite_ab_mae'],
                 grayscale_val_mae=val['grayscale_ab_mae'],lr=optimizer.param_groups[0]['lr'],
                 seconds=time.perf_counter()-begun,best_epoch=best_epoch)
        history.append(row)
        state=dict(format='region_lab_unet_v1',config=config,state_dict=model.state_dict(),epoch=epoch,
                   optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
                   history=history,best=best,best_epoch=best_epoch,stale=stale,torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],loader_rng=tr.generator.get_state())
        if improved:save_checkpoint(output/'best.pt',state)
        save_checkpoint(output/'last.pt',state)
        write_json(output/'history.json',history);write_json(output/'status.json',dict(phase='epoch_complete',**row))
        print(f'{output.name}: '+json.dumps(row),flush=True)
        if stale>=patience:break
    write_json(output/'completed.json',dict(best_epoch=best_epoch,best_val_mae=best,epochs_completed=len(history),
                                          stop='early_stopping' if stale>=patience else 'epoch_budget',
                                          limitation='No guarantee against over/underfitting; inspect validation curves and held-out scores.'))
    return output/'best.pt'


def fit_baselines(array, indices):
    samples=[];bins=[]
    for i in indices:
        a=np.asarray(array[i],dtype=np.float32);m=a[1]>.5
        # Fixed deterministic subsample per image, using training pixels only.
        values=a[2:,m].T[::16];b=np.rint((a[0,m][::16]+1)*127.5).clip(0,255).astype(int)
        samples.append(values);bins.append(b)
    y=np.concatenate(samples);b=np.concatenate(bins);median=np.median(y,axis=0)
    order=np.argsort(b,kind='stable');b=b[order];y=y[order]
    lut=np.tile(median,(256,1))
    for k in range(256):
        selected=y[np.searchsorted(b,k-2):np.searchsorted(b,k+2,side='right')]
        if len(selected):lut[k]=np.median(selected,axis=0)
    return {'constant_train_ab_mae':np.tile(median,(256,1)), 'brightness_lut_ab_mae':lut}


def load_model(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    m=RegionUNet(ck['config']['base_channels']).to(device);m.load_state_dict(ck['state_dict']);m.eval()
    return m


def panel_board(panels, labels, path):
    board=Image.new('RGB',(320*len(panels),350),'white');draw=ImageDraw.Draw(board)
    for i,(a,label) in enumerate(zip(panels,labels)):
        im=Image.fromarray(a);im.thumbnail((310,310))
        board.paste(im,(320*i+(320-im.width)//2,35+(310-im.height)//2))
        draw.text((320*i+8,8),label,fill='black')
    board.save(path,quality=92)


def evaluate_all(output,protocol,source,source_array,targets,target_arrays,checkpoints):
    report=output/'report';report.mkdir(exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    metrics={};sections=[]
    source_test=[r for r in source if r['split']=='test']
    test_array=cache_records(source_test,output/'cache/source_test.npy',protocol['size'])
    development=[r for r in source if r['split']!='test']
    baselines=fit_baselines(source_array,[i for i,r in enumerate(development) if r['split']=='train'])
    model=load_model(checkpoints['source'],device)
    metrics['stcray_test']=score(model,loader(test_array,range(len(source_test)),64),device,baselines)
    metrics['stcray_test']['images']=len(source_test)
    sections.append('<h2>STCray held-out test</h2><pre>'+html.escape(json.dumps({k:v for k,v in metrics['stcray_test'].items() if k!='per_image'},indent=2))+'</pre>')
    for threat,records in targets.items():
        a=target_arrays[threat];ti=[i for i,r in enumerate(records) if r['split']=='test']
        baselines=fit_baselines(a,[i for i,r in enumerate(records) if r['split']=='train'])
        results={};models={}
        for seed in protocol['seeds']:
            for kind in ('transfer','fresh'):
                key=f'{kind}_{seed}';m=load_model(checkpoints[f'{threat}_{key}'],device)
                results[key]=score(m,loader(a,ti,16),device,baselines)
                if seed==protocol['seeds'][0]:models[kind]=m
        results['stcray_only']=score(model,loader(a,ti,16),device,baselines)
        metrics[threat]=results
        sections.append(f'<h2>{threat}: same-object X-ray test views</h2><p>Previously inspected acquisition; not independent-object or blind test accuracy.</p>')
        sections.append('<pre>'+html.escape(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='per_image'} for k,v in results.items()},indent=2))+'</pre>')
        for i in ti:
            r=records[i];rgb=read_image(Path(r['image']));mask=read_mask(Path(r['mask']),rgb.shape[:2])
            lab=rgb_to_lab(rgb);lab[...,1:]=0;gray=np.rint(lab_to_rgb(lab)*255).astype(np.uint8)
            p,meta=infer(models['transfer'],rgb,mask,protocol['size'],device)
            f,_=infer(models['fresh'],rgb,mask,protocol['size'],device)
            x0,y0,x1,y1=meta['box'];path=report/f'{threat}_xray_{r["id"]}.jpg'
            panel_board([v[y0:y1,x0:x1] for v in (gray,p,f,rgb)],['Brightness','STCray + fine-tune','Fresh','Scanner reference'],path)
            sections.append(f'<figure><figcaption>{html.escape(Path(r["image"]).name)}</figcaption><img src="{path.name}"></figure>')
        ct=json.loads((ROOT/'data/threat_manifests'/f'{threat}_ct.json').read_text())['records']
        sections.append(f'<h2>{threat}: CT viewer renderings (qualitative only)</h2><p>No color ground truth. Seed {protocol["seeds"][0]} fixed before evaluation, not selected by test results.</p>')
        for r in ct:
            rgb=read_image(WORKSPACE/r['image']);mask=cleaned_ct_mask(rgb)
            p,meta=infer(models['transfer'],rgb,mask,protocol['size'],device)
            f,_=infer(models['fresh'],rgb,mask,protocol['size'],device)
            z,_=infer(model,rgb,mask,protocol['size'],device)
            x0,y0,x1,y1=meta['box'];path=report/f'{threat}_ct_{r["id"]}.jpg'
            panel_board([v[y0:y1,x0:x1] for v in (rgb,z,p,f)],['CT rendering','STCray only','STCray + fine-tune','Fresh'],path)
            sections.append(f'<figure><figcaption>{html.escape(Path(r["image"]).name)}</figcaption><img src="{path.name}"></figure>')
    write_json(report/'metrics.json',metrics)
    document='<!doctype html><meta charset="utf-8"><title>STCray U-Net experiment</title><style>body{font:16px system-ui;max-width:1320px;margin:30px auto;background:#eef1f4}img{max-width:100%}figure,pre{background:white;padding:16px}pre{white-space:pre-wrap}</style><h1>STCray-pretrained U-Net: audited comparison</h1><p>New STCray training from random initialization. Validation-selected checkpoints; no test-driven tuning. CT output is learned appearance, not verified material identification.</p>'+''.join(sections)
    (report/'result.html').write_text(document,encoding='utf-8')


def run(output):
    protocol=json.loads((output/'protocol.json').read_text())
    source=json.loads((output/'source_manifest.json').read_text())
    target_path=output/'target_manifests_reviewed.json'
    if not target_path.exists():target_path=output/'target_manifests.json'
    targets=json.loads(target_path.read_text())
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    development=[r for r in source if r['split']!='test']
    write_json(output/'split_audit.json',dict(
        by_category={c:dict(Counter(r['split'] for r in source if r['category']==c))
                     for c in sorted({r['category'] for r in source})},
        groups={s:len({r['group_id'] for r in source if r['split']==s}) for s in ('train','val','test')},
        known_group_overlap=0,known_exact_hash_overlap=0,
        target_evaluation='same-object views only; no independent-object claim'))
    a=cache_records(development,output/'cache/source_development.npy',protocol['size'])
    checkpoint=train(a,development,output/'models/stcray_pretrain',protocol,source=True)
    checkpoints={'source':checkpoint};arrays={}
    for threat,records in targets.items():
        arrays[threat]=cache_records(records,output/f'cache/{threat}.npy',protocol['size'])
        for seed in protocol['seeds']:
            for kind in ('transfer','fresh'):
                key=f'{threat}_{kind}_{seed}'
                checkpoints[key]=train(arrays[threat],records,output/'models'/key,protocol,seed,
                                       checkpoint if kind=='transfer' else None)
    write_json(output/'locked_checkpoints.json',{k:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for k,p in checkpoints.items()})
    # Full source contains test indices; development array is indexed separately in evaluation.
    evaluate_all(output,protocol,source,a,targets,arrays,checkpoints)
    from summarize_stcray import summarize
    summarize(output)
    write_json(output/'completed.json',dict(completed=True,report=str(output/'report/result_with_analysis.html')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','run'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='run':
        class Tee:
            def __init__(self,stream,file):self.stream,self.file=stream,file
            def write(self,value):self.stream.write(value);self.file.write(value);self.file.flush()
            def flush(self):self.stream.flush();self.file.flush()
        log=(args.output/'run.log').open('a',encoding='utf-8')
        sys.stdout=Tee(sys.stdout,log);sys.stderr=Tee(sys.stderr,log)
    (prepare if args.command=='prepare' else run)(args.output.resolve())
