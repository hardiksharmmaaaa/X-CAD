"""Propose brightness-only wrench masks and contact sheets for visual review.

Proposals are never marked reviewed automatically. This does not train or score a model.
"""
import argparse
import json
from pathlib import Path
import sys
import hashlib

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'threat_colorization/src'))
from threat_colorization.color_space import rgb_to_lab,read_image

# Image-space geometry reviewed against the originals, not model predictions.
# (ring centre, open-jaw centre, shaft radius, ring radius, jaw radius).
CORRECTIONS={
    '006':((47,352),(38,224),6,11,13),
    '008':((34,242),(126,183),6,10,16),
    '009':((30,309),(32,214),6,10,13),
    '011':((190,87),(225,149),7,13,16),
    '012':((255,65),(271,194),7,12,17),
    '017':((130,226),(193,330),8,12,16),
    '020':((176,90),(66,97),7,12,16),
    '021':((124,118),(232,133),7,12,16),
    '036':((24,538),(8,413),6,11,15),
    '048':((35,330),(25,207),6,12,16),
    '051':((367,523),(398,416),7,12,16),
}


def corrected(rgb,key):
    ring,jaw,radius,rr,rj=CORRECTIONS[key]
    yy,xx=np.indices(rgb.shape[:2]);p=np.stack((xx,yy),axis=-1)
    a,b=np.asarray(ring),np.asarray(jaw);d=b-a
    t=np.clip(((p-a)*d).sum(-1)/float((d*d).sum()),0,1)
    distance=np.linalg.norm(p-(a+t[...,None]*d),axis=-1)
    region=(distance<=radius)|(np.linalg.norm(p-a,axis=-1)<=rr)|(np.linalg.norm(p-b,axis=-1)<=rj)
    if key=='051':region&=xx<=410
    dark=rgb_to_lab(rgb)[...,0]<60
    mask=ndimage.binary_closing(dark&region)
    labels,n=ndimage.label(mask);sizes=np.bincount(labels.ravel());sizes[0]=0
    mask=labels==sizes.argmax()
    return ndimage.binary_dilation(mask)&ndimage.binary_dilation(region)


def propose(rgb):
    light=rgb_to_lab(rgb)[...,0]
    dark=light<60
    # Join antialiased edges, without using reference chroma as a mask cue.
    dark=ndimage.binary_closing(dark,iterations=1)
    labels,n=ndimage.label(dark)
    candidates=[]
    h,w=dark.shape
    for label in range(1,n+1):
        yy,xx=np.where(labels==label)
        if len(xx)<40:continue
        bw,bh=xx.max()-xx.min()+1,yy.max()-yy.min()+1
        if bw>.8*w or bh>.8*h:continue
        distance=((xx.mean()/w-.5)**2+(yy.mean()/h-.52)**2)
        candidates.append((len(xx)*np.exp(-12*distance),label))
    if not candidates:raise ValueError('No wrench candidate')
    mask=labels==max(candidates)[1]
    # Include the one-pixel antialiased edge; preserve open jaws and ring holes.
    mask=ndimage.binary_dilation(mask,iterations=1)
    return mask


def main(root):
    rows=json.loads((root/'target_manifests.json').read_text())['wrench']
    out=root/'wrench_mask_review';out.mkdir(exist_ok=True)
    proposed=[];cards=[]
    for r in rows:
        rgb=read_image(Path(r['image']));mask=corrected(rgb,r['id']) if r['id'] in CORRECTIONS else propose(rgb)
        path=out/f'{r["id"]}.png';Image.fromarray(mask.astype(np.uint8)*255).save(path)
        overlay=rgb.copy();overlay[mask]=(overlay[mask]*.45+np.array([255,0,180])*.55).astype(np.uint8)
        card=Image.new('RGB',(480,260),'white');d=ImageDraw.Draw(card)
        for j,arr in enumerate((rgb,overlay,(np.repeat(mask[...,None],3,2)*255).astype(np.uint8))):
            im=Image.fromarray(arr);im.thumbnail((156,228));card.paste(im,(j*160+(160-im.width)//2,28))
        d.text((5,5),f'{r["id"]} {Path(r["image"]).name}',fill='black');cards.append(card)
        proposed.append(dict(id=r['id'],image=r['image'],mask=str(path.resolve()),
                             mask_sha256=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
                             status='pending_visual_review',pixels=int(mask.sum())))
    for start in range(0,len(cards),10):
        sheet=Image.new('RGB',(960,1300),'#dddddd')
        for j,card in enumerate(cards[start:start+10]):sheet.paste(card,((j%2)*480,(j//2)*260))
        sheet.save(out/f'contact_{start//10:02d}.jpg',quality=93)
    (out/'proposals.json').write_text(json.dumps(proposed,indent=2)+'\n')
    print(out)


def accept(root):
    """Only invoke after a person or agent has inspected all 50 contact-sheet masks."""
    if any((root/'models').glob('wrench_*')):
        raise ValueError('Masks must be frozen before wrench training starts')
    original=json.loads((root/'target_manifests.json').read_text())
    proposals=json.loads((root/'wrench_mask_review/proposals.json').read_text())
    by_id={r['id']:r for r in proposals}
    for r in original['wrench']:
        new=by_id[r['id']]
        r.update(mask=new['mask'],mask_sha256=new['mask_sha256'],status='agent_visually_reviewed',
                 reviewer='Codex: all 50 overlays/masks inspected; 11 geometric corrections reviewed. Not expert pixel-perfect annotation.')
    amendment=dict(reason='Old wrench masks included the suitcase; replace with object-only masks before target training.',
                   source_training_changed=False,source_splits_changed=False,target_splits_changed=False,
                   target_mask='Knife: upstream reviewed object masks. Wrench: brightness-only proposals with '
                               '11 image-geometry corrections; all 50 reviewed by Codex, not certified pixel-perfect. '
                               'CT: largest-component foreground removes viewer labels.',
                   model_predictions_used=False,target_error_metrics_used=False,
                   reviewed_ids=sorted(by_id),corrected_ids=sorted(CORRECTIONS),
                   original_target_manifest_sha256=hashlib.sha256((root/'target_manifests.json').read_bytes()).hexdigest())
    (root/'target_manifests_reviewed.json').write_text(json.dumps(original,indent=2)+'\n',encoding='utf-8')
    (root/'protocol_amendment_masks.json').write_text(json.dumps(amendment,indent=2)+'\n',encoding='utf-8')
    print('Accepted visually reviewed object masks; original manifest preserved.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--accept-reviewed',action='store_true')
    a=p.parse_args();(accept if a.accept_reviewed else main)(a.run.resolve())
