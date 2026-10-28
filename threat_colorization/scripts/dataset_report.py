"""Export the actual packed training tensors for visual inspection."""
import html
import json
import numpy as np
from PIL import Image, ImageDraw
import _bootstrap  # noqa: F401
from threat_colorization.data import ROOT, lab_to_rgb, load_records, pack_region, read_image, read_mask, write_json


def main():
    records = load_records(ROOT/'data/train_manifest.json')
    output = ROOT/'reports/training_regions'
    output.mkdir(parents=True,exist_ok=True)
    rows, statistics = [], []
    for row in records:
        rgb = read_image(ROOT/row['image'])
        mask = read_mask(ROOT/row['mask'],rgb.shape[:2])
        inputs,target,meta = pack_region(rgb,mask,256)
        gray_lab = np.zeros((256,256,3),np.float32)
        gray_lab[...,0] = (inputs[0]+1)*50
        color_lab = gray_lab.copy()
        color_lab[...,1:] = target.transpose(1,2,0)*128
        panels = [np.rint(lab_to_rgb(gray_lab)*255).astype(np.uint8),
                  np.repeat((inputs[1]*255).astype(np.uint8)[...,None],3,axis=-1),
                  np.rint(lab_to_rgb(color_lab)*255).astype(np.uint8)]
        board = Image.new('RGB',(768,286),'white')
        draw = ImageDraw.Draw(board)
        for i,(panel,title) in enumerate(zip(panels,['Actual brightness input','Threat mask / loss region','Scanner color target'])):
            board.paste(Image.fromarray(panel),(256*i,30))
            draw.text((256*i+8,8),title,fill='black')
        board.save(output/f'{row["id"]}.png')
        statistics.append(dict(id=row['id'],source_shape=list(rgb.shape[:2]),
                               source_mask_pixels=int(mask.sum()),source_mask_fraction=float(mask.mean()),
                               training_mask_pixels=int(inputs[1].sum()),region=meta))
        rows.append(f'<figure><figcaption>{row["id"]} · {html.escape(row["image"].split("/")[-1])}</figcaption>'
                    f'<img loading="lazy" src="{row["id"]}.png"></figure>')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>52 threat training regions</title>'
        '<style>body{font:16px system-ui;background:#eef1f4;max-width:1000px;margin:30px auto}figure{background:white;padding:15px}img{max-width:100%}</style>'
        '<h1>All 52 training regions</h1><p>Actual 256 × 256 model inputs and targets. '
        'White pixels in the middle panel are the only supervised pixels. '
        'No complete baggage image enters the U-Net. All 52 images train; there is no validation/test split.</p>'
        '<p>Masks: pretrained SAM ViT-B with Codex visual prompts and corrections. '
        'These are pilot pseudo-labels, not independent expert annotations.</p>'+''.join(rows),encoding='utf-8')
    write_json(ROOT/'reports/dataset_summary.json',dict(training_images=len(records),validation_images=0,test_images=0,
        mean_source_mask_fraction=float(np.mean([r['source_mask_fraction'] for r in statistics])),images=statistics))
    (ROOT/'reports/index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Region-only experiment</title>
<style>body{font:18px system-ui;max-width:900px;margin:50px auto;background:#eef1f4;line-height:1.6}a{color:#075a96}li{margin:15px 0}</style>
<h1>Region-only knife colorization</h1>
<p>52 training images. A fresh U-Net. No validation or test split.</p>
<ul><li><a href="training_regions/index.html">Inspect all 52 actual training inputs, masks, and color targets</a></li>
<li><a href="../outputs/region_scratch_256_seed42/training_reconstruction/index.html">View training reconstructions after the run completes</a></li>
<li><a href="../README.md">Commands and experiment notes</a></li></ul>
<p>Training reconstruction is a fit check, not held-out evaluation. New test images will be supplied separately.</p>
<p>Masks were generated with pretrained SAM, then visually reviewed and corrected by Codex.
Only the colorization U-Net is trained from random initialization.</p>''',encoding='utf-8')
    print(output/'index.html')


if __name__=='__main__':
    main()
