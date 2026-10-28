"""Convert visually specified source-sheet boxes to original-image coordinates."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from threat_colorization.data import ROOT, load_records, write_json
from PIL import Image

boxes = json.loads((ROOT/'annotations/source_sheet_boxes.json').read_text())
negative_path = ROOT/'annotations/source_sheet_negative_points.json'
negatives = json.loads(negative_path.read_text()) if negative_path.exists() else {}
converted = {}
for index, row in enumerate(load_records(ROOT/'data/train_manifest.json', False)):
    image = Image.open(ROOT/row['image'])
    width, height = image.size
    image.thumbnail((280,350))
    k = index % 12
    ox, oy = k%4*300+(300-image.width)//2, k//4*400+35
    x0,y0,x1,y1 = boxes[row['id']]
    coords = [max(0, (x0-ox)*width/image.width), max(0, (y0-oy)*height/image.height),
              min(width,(x1-ox)*width/image.width), min(height,(y1-oy)*height/image.height)]
    converted[row['id']] = dict(box=[round(v,2) for v in coords],
        provenance='Codex visual localization on source contact sheets; SAM supplies the pixel mask.')
    if row['id'] in negatives:
        points = [[round((x-ox)*width/image.width,2),round((y-oy)*height/image.height,2)]
                  for x,y in negatives[row['id']]]
        converted[row['id']].update(points=points,labels=[0]*len(points))
write_json(ROOT/'annotations/boxes.json', converted)
