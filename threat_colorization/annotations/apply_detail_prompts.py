import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from threat_colorization.data import ROOT, load_records, write_json

boxes = json.loads((ROOT/'annotations/boxes.json').read_text())
edits = json.loads((ROOT/'annotations/detail_prompt_corrections.json').read_text())
for index,row in enumerate(load_records(ROOT/'data/train_manifest.json',False)):
    if row['id'] not in edits:
        continue
    box = boxes[row['id']]['box']
    x0,y0,x1,y1 = max(0,int(box[0])-5),max(0,int(box[1])-5),min(row['width'],int(box[2])+6),min(row['height'],int(box[3])+6)
    factor = min(280/(x1-x0),350/(y1-y0))
    w,h = round((x1-x0)*factor),round((y1-y0)*factor)
    k = index%12
    ox,oy = k%4*300+(300-w)//2,k//4*400+35
    annotation = boxes[row['id']]
    for key,label in [('positive',1),('negative',0)]:
        for x,y in edits[row['id']].get(key,[]):
            annotation.setdefault('points',[]).append([round(x0+(x-ox)*(x1-x0)/w,2),round(y0+(y-oy)*(y1-y0)/h,2)])
            annotation.setdefault('labels',[]).append(label)
write_json(ROOT/'annotations/boxes_refined.json',boxes)
