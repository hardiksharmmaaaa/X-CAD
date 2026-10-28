"""Reproducible visual corrections; coordinates refer to source detail sheets."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from threat_colorization.data import ROOT, load_records, write_json

edits = json.loads((ROOT/'annotations/detail_polygon_corrections.json').read_text())
for index,row in enumerate(load_records(ROOT/'data/train_manifest.json',False)):
    if row['id'] not in edits:
        continue
    annotation_path = ROOT/'annotations'/f'{row["id"]}.json'
    annotation = json.loads(annotation_path.read_text())
    box = annotation['prompt']['box']
    x0,y0,x1,y1 = max(0,int(box[0])-5),max(0,int(box[1])-5),min(row['width'],int(box[2])+6),min(row['height'],int(box[3])+6)
    factor = min(280/(x1-x0),350/(y1-y0))
    w,h = round((x1-x0)*factor),round((y1-y0)*factor)
    k = index%12
    ox,oy = k%4*300+(300-w)//2,k//4*400+35
    mask = Image.open(ROOT/row['mask']).convert('L')
    if 'replace' in edits[row['id']]:
        mask = Image.new('L',mask.size,0)
    draw = ImageDraw.Draw(mask)
    for key,fill in [('replace',255),('paint',255),('erase',0)]:
        for polygon in edits[row['id']].get(key,[]):
            points = [(round(x0+(x-ox)*(x1-x0)/w),round(y0+(y-oy)*(y1-y0)/h)) for x,y in polygon]
            draw.polygon(points,fill=fill)
    mask.save(ROOT/row['mask'])
    annotation['visual_corrections'] = dict(reviewer='Codex visual review of original source and enlarged mask overlay',
        recipe='annotations/detail_polygon_corrections.json',
        note='Assisted pilot annotations, not independent expert ground truth; some projected overlap remains ambiguous.')
    write_json(annotation_path,annotation)
