from pathlib import Path
from collections import Counter
import csv,json,random,hashlib
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '2D_colorization'))
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from colorization.color_data import FIELDS,load_manifest
root=Path(__file__).resolve().parent
inventory=json.loads((root/'analysis/inventory.json').read_text())['images']
# Reviewed chronological view bursts, with repeated poses merged across bursts.
groups=[[0,1,2],[3,4,5,6,7,8],[9,10,11,12],[13,14,15,16,21,22,23,24,50,51],[17,18,19,20],[25,26,27],[28,29,30],[31,32,33,34],[35,36,37,38],[39,40,41,42,43],[44,45,46],[47,48,49]]
# Fixed seeded assignment of whole view groups, seeking 36/8/8 without using predictions.
order=list(range(len(groups))); random.Random(42).shuffle(order)
import itertools
allocation=None
for test_ids in itertools.combinations(order,2):
    if sum(len(groups[i]) for i in test_ids)!=8: continue
    remaining=[i for i in order if i not in test_ids]
    for val_ids in itertools.combinations(remaining,2):
        if sum(len(groups[i]) for i in val_ids)==8:
            allocation=(set(test_ids),set(val_ids)); break
    if allocation:break
assert allocation
records=[]
for gid,indices in enumerate(groups):
    split='test' if gid in allocation[0] else 'val' if gid in allocation[1] else 'train'
    for idx in indices:
        r=inventory[idx]
        records.append(dict(image='../knife-xray/'+r['name'],dataset='knife_xray',group_id=f'knife01_viewgroup_{gid:02d}',split=split,sha256=r['sha256']))
records.sort(key=lambda r:r['image'])
assert len(records)==52 and len({r['image'] for r in records})==52
manifest=root/'color_dataset/knife_manifest.csv'
with manifest.open('x',newline='') as handle:
    writer=csv.DictWriter(handle,fieldnames=FIELDS);writer.writeheader();writer.writerows(records)
audit=load_manifest(manifest)
(root/'analysis/split_audit.json').write_text(json.dumps(audit,indent=2))
notes={'claim':'Held-out views of the same physical knife and baggage scene; NOT unseen-object or independent-session generalization.','grouping':'Chronological short view bursts, with visually similar repeated poses merged (4/8,14/50,24/51,31/32,33/34,39-41,45/46,47-49). Group identities are heuristic, not verified independent acquisitions.','assignment':'Whole groups, deterministic seed 42; 36 train / 8 validation / 8 test; frozen before training.','counts':audit['counts'],'groups':{str(i):{'indices':g,'split':next(r['split'] for r in records if r['group_id']==f'knife01_viewgroup_{i:02d}')} for i,g in enumerate(groups)},'initialization':'Random weights; no pretrained checkpoint; original ColorUNet architecture unchanged.','training_plan':{'epochs':150,'size':256,'base_channels':32,'batch_size':8,'learning_rate':0.0003,'weight_decay':0.0001,'seed':42,'augmentation':'joint horizontal/vertical flips','selection':'lowest validation normalized ab MAE','test_policy':'Evaluate best.pt once after the planned training run; do not choose settings from test results.'},'limitations':['One knife and one baggage scene across all splits.','52 unique files are not 52 independent objects.','Related appearance may remain across heuristic view groups.','No paired CT projection ground truth; reconstruction accuracy does not establish CT color accuracy.']}
(root/'analysis/experiment_protocol.json').write_text(json.dumps(notes,indent=2))
source=root.parent/'2D_colorization/colorization/learned_colors.py'
(root/'analysis/code_sha256.json').write_text(json.dumps({'../2D_colorization/colorization/learned_colors.py':hashlib.sha256(source.read_bytes()).hexdigest()},indent=2))
print(json.dumps({'counts':audit['counts'],'groups':notes['groups']},indent=2))
