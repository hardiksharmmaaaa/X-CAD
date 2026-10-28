from pathlib import Path
from collections import Counter
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '2D_colorization'))
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import torch
from colorization.color_data import read_image, pixel_hash
root=Path(__file__).resolve().parent
rows=[]
for i,p in enumerate(sorted((root/'knife-xray').glob('*.jpg'))):
    rgb=read_image(p,color_target=True)
    rows.append({'index':i,'name':p.name,'width':rgb.shape[1],'height':rgb.shape[0],'sha256':pixel_hash(rgb)})
for start in range(0,len(rows),18):
    sheet=Image.new('RGB',(1200,6*180),'#dddddd'); draw=ImageDraw.Draw(sheet)
    for slot,row in enumerate(rows[start:start+18]):
        x=(slot%3)*400; y=(slot//3)*180
        with Image.open(root/'knife-xray'/row['name']) as im:
            thumb=ImageOps.contain(im.convert('RGB'),(394,150))
            sheet.paste(thumb,(x+(394-thumb.width)//2,y))
        draw.text((x+4,y+153),f"{row['index']:02d} {row['name']}",fill='black')
    sheet.save(root/'analysis'/f'contact_{start//18:02d}.png')
report={'images':rows,'count':len(rows),'unique_decoded_images':len(set(r['sha256'] for r in rows)),'sizes':dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
(root/'analysis'/'inventory.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='images'},indent=2))
