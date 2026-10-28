"""Read a completed STCray experiment and add curves, class scores, and provenance."""
import argparse
from collections import defaultdict
import hashlib
import html
import json
import os
from pathlib import Path

import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'runs/.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def source_gallery(root, records, errors, limit=12):
    """Fixed evenly spaced cases plus worst errors, selected transparently after scoring."""
    import torch
    from stcray_experiment import load_model, panel_board, lab_to_rgb
    a=np.load(root/'cache/source_test.npy',mmap_mode='r')
    torch.set_num_threads(4)
    model=load_model(root/'models/stcray_pretrain/best.pt',torch.device('cpu'))
    chosen=list(dict.fromkeys(np.linspace(0,len(records)-1,limit,dtype=int).tolist()+np.argsort(errors)[-4:].tolist()))
    files=[]
    for i in chosen:
        v=np.array(a[i],dtype=np.float32)
        with torch.inference_mode():p=model(torch.from_numpy(v[:2])[None])[0].numpy()
        panels=[]
        for ab in (np.zeros_like(v[2:]),p,v[2:]):
            lab=np.concatenate(((v[:1]+1)*50,ab*128)).transpose(1,2,0)
            rgb=np.rint(lab_to_rgb(lab)*255).astype(np.uint8);rgb[v[1]<.5]=255;panels.append(rgb)
        path=root/'report'/f'stcray_test_{i:05d}.jpg'
        panel_board(panels,['Brightness','STCray U-Net','Scanner reference'],path)
        files.append((path.name,records[i]['image'],float(errors[i])))
    return files


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validation_preview(root):
    import torch
    from PIL import Image
    from stcray_experiment import RegionUNet, panel_board, lab_to_rgb
    torch.set_num_threads(2)
    ck=torch.load(root/'models/stcray_pretrain/best.pt',map_location='cpu',weights_only=True)
    model=RegionUNet(ck['config']['base_channels']);model.load_state_dict(ck['state_dict']);model.eval()
    records=[r for r in read(root/'source_manifest.json') if r['split']!='test']
    indices=[i for i,r in enumerate(records) if r['split']=='val']
    chosen=[indices[i] for i in np.linspace(0,len(indices)-1,6,dtype=int)]
    a=np.load(root/'cache/source_development.npy',mmap_mode='r')
    out=root/'validation_previews';out.mkdir(exist_ok=True)
    board=Image.new('RGB',(960,350*len(chosen)),'white')
    for j,i in enumerate(chosen):
        v=np.array(a[i],dtype=np.float32)
        with torch.inference_mode():pred=model(torch.from_numpy(v[:2])[None])[0].numpy()
        panels=[]
        for ab in (np.zeros_like(v[2:]),pred,v[2:]):
            lab=np.concatenate(((v[:1]+1)*50,ab*128)).transpose(1,2,0)
            rgb=np.rint(lab_to_rgb(lab)*255).astype(np.uint8);rgb[v[1]<.5]=255;panels.append(rgb)
        path=out/f'epoch_{ck["epoch"]}_{j}.jpg'
        panel_board(panels,['Brightness',f'Prediction epoch {ck["epoch"]}','Validation reference'],path)
        with Image.open(path) as im:board.paste(im,(0,350*j))
    path=out/f'epoch_{ck["epoch"]}_contact.jpg';board.save(path,quality=92)
    print(path)


def summarize(root):
    protocol=read(root/'protocol.json')
    if (root/'protocol_amendment_masks.json').exists():
        protocol['target_mask']=read(root/'protocol_amendment_masks.json')['target_mask']
    metrics=read(root/'report/metrics.json')
    manifest=read(root/'source_manifest.json')
    groups=defaultdict(list);categories=defaultdict(list)
    test=[r for r in manifest if r['split']=='test']
    for row,error in zip(test,metrics['stcray_test']['per_image']):
        groups[row['group_id']].append(error)
        categories[row['category']].append(error)
    summary=dict(
        metric_definition='Mean per-image masked absolute a,b error divided by 128, at the 256x256 packed model resolution, before RGB gamut clipping. Nonwhite source diagnostic excludes L>=98. Not directly comparable to historical original-resolution RGB-roundtrip scores.',
        source_test={k:v for k,v in metrics['stcray_test'].items() if k!='per_image'},
        source_category_mae={k:dict(images=len(v),ab_mae=float(np.mean(v))) for k,v in categories.items()},
        source_group_macro_mae=float(np.mean([np.mean(v) for v in groups.values()])),
        target_runs={},fit_diagnostics={},
        limitations=[protocol['source_identity_limit'],protocol['target_split'],protocol['target_mask'],protocol['ct']],
    )
    for threat in ('pocket_knife','wrench'):
        result=metrics[threat];part={}
        for kind in ('transfer','fresh'):
            vals=[result[f'{kind}_{s}']['ab_mae'] for s in protocol['seeds']]
            part[kind]=dict(mean_ab_mae=float(np.mean(vals)),seed_sd=float(np.std(vals,ddof=1)),seeds=protocol['seeds'],values=vals)
        part['relative_transfer_improvement']=1-part['transfer']['mean_ab_mae']/part['fresh']['mean_ab_mae']
        part['stcray_only_ab_mae']=result['stcray_only']['ab_mae']
        for name in ('grayscale_ab_mae','constant_train_ab_mae','brightness_lut_ab_mae'):
            part[name]=result['stcray_only'][name]
        summary['target_runs'][threat]=part
    curve_paths=[]
    for folder in sorted((root/'models').iterdir()):
        if not (folder/'completed.json').exists():continue
        history=read(folder/'history.json');completion=read(folder/'completed.json')
        selected=next(r for r in history if r['epoch']==completion['best_epoch'])
        delta=selected['val_mae']-selected['train_monitor_mae']
        summary['fit_diagnostics'][folder.name]=dict(
            **completion,selected_train_monitor_mae=selected['train_monitor_mae'],
            selected_val_mae=selected['val_mae'],selected_val_minus_train_gap=delta,
            val_reduction_vs_grayscale=1-selected['val_mae']/selected['grayscale_val_mae'],
            last_epoch_val_mae=history[-1]['val_mae'],
            best_at_final_epoch=completion['best_epoch']==history[-1]['epoch'],
            interpretation='Training monitor is unaugmented; source monitor is a fixed subset. '
                           'Train/validation distributions differ, so gap alone is not proof of overfitting. '
                           'Best-at-final may indicate an insufficient epoch budget. No guarantee of absent underfitting.')
        epochs=[r['epoch'] for r in history]
        fig,ax=plt.subplots(figsize=(8,4.3))
        for key,label in [('train_monitor_mae','Train monitor (no augmentation)'),('val_mae','Validation')]:
            ax.plot(epochs,[r[key] for r in history],label=label)
        ax.axvline(completion['best_epoch'],color='black',ls='--',alpha=.5,label='Selected checkpoint')
        ax.set(title=folder.name,xlabel='Epoch',ylabel='Mean per-image masked ab MAE')
        ax.grid(alpha=.2);ax.legend();fig.tight_layout()
        path=root/'report'/f'curve_{folder.name}.png';fig.savefig(path,dpi=140);plt.close(fig)
        curve_paths.append(path.name)
    summary['source_code_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'code').glob('*.py')}
    gallery=source_gallery(root,test,metrics['stcray_test']['per_image'])
    (root/'report/summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    rows=[]
    for threat,part in summary['target_runs'].items():
        rows.append(f'<tr><td>{threat}</td><td>{part["transfer"]["mean_ab_mae"]:.5f} ± {part["transfer"]["seed_sd"]:.5f}</td>'
                    f'<td>{part["fresh"]["mean_ab_mae"]:.5f} ± {part["fresh"]["seed_sd"]:.5f}</td>'
                    f'<td>{part["stcray_only_ab_mae"]:.5f}</td><td>{part["brightness_lut_ab_mae"]:.5f}</td>'
                    f'<td>{100*part["relative_transfer_improvement"]:.1f}%</td></tr>')
    intro='<h2>Three-seed target comparison</h2><p>Lower is better. ± is the sample SD across training seeds, not uncertainty across independent objects.</p>'
    intro+='<p>'+html.escape(summary['metric_definition'])+'</p>'
    intro+='<table border="1" cellpadding="8"><tr><th>Threat</th><th>STCray + fine-tune</th><th>Fresh</th><th>STCray only</th><th>Brightness lookup</th><th>Transfer error reduction</th></tr>'+''.join(rows)+'</table>'
    intro+='<h2>Limits of the evidence</h2><ul>'+''.join('<li>'+html.escape(v)+'</li>' for v in summary['limitations'])+'</ul>'
    intro+='<h2>Training and validation curves</h2>'+''.join(f'<img src="{p}" alt="Training curve">' for p in curve_paths)
    intro+='<h2>STCray reconstruction examples</h2><p>12 evenly spaced test records plus the four largest test errors; these examples do not select or tune the model.</p>'
    intro+=''.join(f'<figure><figcaption>{html.escape(name)} — ab MAE {error:.5f}</figcaption><img src="{path}"></figure>' for path,name,error in gallery)
    original=(root/'report/result.html').read_text(encoding='utf-8')
    original=original.replace('</h1>','</h1>'+intro,1)
    (root/'report/result_with_analysis.html').write_text(original,encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('source_code_sha256','fit_diagnostics')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--validation-preview',action='store_true')
    args=p.parse_args();(validation_preview if args.validation_preview else summarize)(args.run.resolve())
