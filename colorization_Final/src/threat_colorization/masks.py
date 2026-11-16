"""Box-prompted SAM annotations, review sheets, and explicit mask review records."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import ROOT, load_records, mask_hash, read_image, read_mask, write_json

MANIFEST = ROOT/'data/train_manifest.json'


def make_sheets(records, output, overlay=False, detail=False):
    output.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(records), 12):
        board = Image.new('RGB', (1200, 1200), '#e9edf0')
        draw = ImageDraw.Draw(board)
        for k, row in enumerate(records[start:start+12]):
            rgb = read_image(ROOT/row['image'])
            if overlay and (ROOT/row['mask']).exists():
                mask = read_mask(ROOT/row['mask'], rgb.shape[:2])
                tinted = rgb.astype(float)
                tinted[mask] = tinted[mask]*.5 + np.array([255,0,160])*.5
                rgb = tinted.astype(np.uint8)
            if detail:
                annotation = json.loads((ROOT/'annotations'/f'{row["id"]}.json').read_text())
                x0,y0,x1,y1 = annotation['prompt']['box']
                rgb = rgb[max(0,int(y0)-5):min(len(rgb),int(y1)+6),
                          max(0,int(x0)-5):min(rgb.shape[1],int(x1)+6)]
            image = Image.fromarray(rgb)
            if detail:
                factor = min(280/image.width,350/image.height)
                image = image.resize((round(image.width*factor),round(image.height*factor)))
            image.thumbnail((280,350))
            x, y = k%4*300, k//4*400
            board.paste(image, (x+(300-image.width)//2,y+35))
            draw.text((x+8,y+5),f'{row["id"]}   {row["width"]} x {row["height"]}',fill='black')
            draw.text((x+8,y+382),Path(row['image']).name,fill='black')
        board.save(output/f'{start//12:02d}.jpg', quality=95)


def sam_predictor(checkpoint, model_type='vit_b', device='cuda'):
    from segment_anything import SamPredictor, sam_model_registry
    return SamPredictor(sam_model_registry[model_type](checkpoint=str(checkpoint)).to(device))


def propose(args):
    records = load_records(MANIFEST, require_masks=False)
    boxes = json.loads(args.boxes.read_text())
    predictor = sam_predictor(args.checkpoint, args.model_type, args.device)
    payload = json.loads(MANIFEST.read_text())
    for row in payload['records']:
        if row['id'] not in boxes or (args.ids and row['id'] not in args.ids):
            continue
        if row['status'] == 'reviewed':
            raise ValueError(f'{row["id"]}: already reviewed; use the annotation editor for revisions.')
        rgb = read_image(ROOT/row['image'])
        annotation = boxes[row['id']]
        box = np.array(annotation['box'], np.float32)
        if box.shape != (4,) or not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= rgb.shape[1] and 0 <= box[1] < box[3] <= rgb.shape[0]):
            raise ValueError(f'Invalid pixel-coordinate box for {row["id"]}')
        predictor.set_image(rgb)
        points = np.array(annotation['points'], np.float32) if annotation.get('points') else None
        labels = np.array(annotation['labels'], np.int32) if points is not None else None
        masks, scores, _ = predictor.predict(box=box, point_coords=points, point_labels=labels, multimask_output=True)
        chosen = int(annotation.get('candidate', np.argmax(scores)))
        mask = masks[chosen]
        # Remove separate baggage fittings; the single knife is connected.
        import cv2
        components, labels_cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if components > 1:
            mask = labels_cc == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
        Image.fromarray(mask.astype(np.uint8)*255).save(ROOT/row['mask'])
        row.update(status='proposed', mask_sha256=None)
        write_json(ROOT/'annotations'/f'{row["id"]}.json', dict(
            method='SAM ViT-B prompted by image-reviewed box/points', prompt=annotation,
            checkpoint=str(args.checkpoint), sam_scores=scores.tolist(), selected_candidate=chosen,
            postprocessing='largest connected component for this single connected knife',
            review='pending; predicted SAM score is not calibrated X-ray accuracy'))
        write_json(MANIFEST, payload)
        print(f'{row["id"]}: {int(mask.sum())} pixels; SAM score {scores[chosen]:.3f}', flush=True)
    make_sheets(payload['records'], ROOT/'reports/mask_sheets', overlay=True)


def review(ids, reviewer):
    payload = json.loads(MANIFEST.read_text())
    known = {row['id'] for row in payload['records']}
    if not set(ids).issubset(known):
        raise ValueError('Unknown image ID.')
    for row in payload['records']:
        if row['id'] in ids:
            rgb = read_image(ROOT/row['image'])
            mask = read_mask(ROOT/row['mask'], rgb.shape[:2])
            row.update(status='reviewed', mask_sha256=mask_hash(mask), reviewer=reviewer)
    write_json(MANIFEST, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('sheets')
    p.add_argument('--overlay', action='store_true')
    p.add_argument('--detail', action='store_true')
    p = sub.add_parser('propose')
    p.add_argument('--boxes', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=ROOT/'weights/sam_vit_b_01ec64.pth')
    p.add_argument('--model-type', default='vit_b', choices=['vit_b','vit_l','vit_h'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--ids', nargs='+')
    p = sub.add_parser('review')
    p.add_argument('--ids', nargs='+', required=True)
    p.add_argument('--reviewer', required=True)
    args = parser.parse_args()
    if args.command == 'sheets':
        name = ('mask' if args.overlay else 'source') + ('_detail' if args.detail else '') + '_sheets'
        make_sheets(load_records(MANIFEST, False), ROOT/'reports'/name,args.overlay,args.detail)
    elif args.command == 'propose':
        propose(args)
    else:
        review(args.ids, args.reviewer)


if __name__ == '__main__':
    main()
