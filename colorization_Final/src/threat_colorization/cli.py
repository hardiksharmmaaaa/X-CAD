"""Prepare data, validate manifests, train, and run threat colorization."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from .data import (ROOT, RegionDataset, lab_to_rgb, load_records, pack_region,
                   prepare, read_image, read_mask, resize_plane, rgb_to_lab, write_json)
from .model import RegionUNet, region_l1

FORMAT = 'region_lab_unet_v1'
MANIFEST = ROOT / 'data/train_manifest.json'


def device_for(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is unavailable in this Python environment.')
    return torch.device(name)


def fresh_output(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_checkpoint(path, model, config, epoch, history, records):
    temporary = path.with_suffix('.tmp')
    torch.save(dict(format=FORMAT, config=config, state_dict=model.state_dict(),
                    epoch=epoch, history=history, training_records=records), temporary)
    temporary.replace(path)


def train(args):
    records = load_records(args.manifest)
    device = device_for(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    dataset = RegionDataset(records, args.size, augment=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed),
                        num_workers=0, pin_memory=device.type == 'cuda', drop_last=False)
    # Deliberately no checkpoint/pretrained encoder argument. Every run is fresh.
    model = RegionUNet(args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    output = fresh_output(args.output)
    config = dict(format=FORMAT, initialization='random; no pretrained U-Net weights',
                  size=args.size, base_channels=args.base_channels, batch_size=args.batch_size,
                  epochs=args.epochs, seed=args.seed, learning_rate=args.learning_rate,
                  weight_decay=1e-4, augmentation='joint horizontal/vertical flips',
                  input_channels=['L/50-1, background neutralized', 'binary threat mask'],
                  output_channels=['a/128', 'b/128'], training_images=len(records),
                  validation_images=0, test_images=0, selection='fixed final epoch; no validation selection',
                  loss='mean per-image threat-pixel Lab ab L1',
                  preprocessing='tight ROI; mask-weighted resize; aspect-preserving padding',
                  torch_version=str(torch.__version__), device=str(device), amp=amp)
    write_json(output/'config.json', config)
    write_json(output/'training_manifest.json', json.loads(Path(args.manifest).read_text()))
    source_root = Path(__file__).resolve().parent
    write_json(output/'source_hashes.json', {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in source_root.glob('*.py')})
    history = []
    write_json(output/'status.json', dict(completed=False, epoch=0, requested_epochs=args.epochs))
    for epoch in range(1, args.epochs+1):
        start, total, count = time.perf_counter(), 0., 0
        model.train()
        for inputs, target in loader:
            inputs, target = inputs.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                predicted = model(inputs)
                loss = region_l1(predicted.float(), target, inputs[:, 1:2])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss.')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(inputs)
            count += len(inputs)
        row = dict(epoch=epoch, train_region_ab_mae=total/count, seconds=time.perf_counter()-start)
        history.append(row)
        write_json(output/'history.json', history)
        write_json(output/'status.json', dict(completed=False, epoch=epoch, requested_epochs=args.epochs))
        print(f'Epoch {epoch:03d}/{args.epochs}: training ROI a,b MAE={total/count:.6f} ({row["seconds"]:.1f}s)', flush=True)
        if epoch % 10 == 0:
            save_checkpoint(output/'last.pt', model, config, epoch, history, records)
    save_checkpoint(output/'final.pt', model, config, args.epochs, history, records)
    write_json(output/'status.json', dict(completed=True, epoch=args.epochs, requested_epochs=args.epochs,
                                         checkpoint='final.pt', evaluation='Training reconstruction only. No held-out test yet.'))
    training_gallery(model, records, config, device, output/'training_reconstruction')
    print(f'Finished from-scratch training on all {len(records)} threat regions: {output}', flush=True)


def infer(model, rgb, mask, size, device):
    inputs, _, meta = pack_region(rgb, mask, size)
    with torch.inference_mode():
        predicted = model(torch.from_numpy(inputs)[None].to(device))[0].cpu().numpy()
    left, top, w, h = meta['packed']
    x0, y0, x1, y1 = meta['box']
    # Mask-weighted reconstruction prevents padded/background predictions bleeding in.
    support = inputs[1, top:top+h, left:left+w]
    coverage = resize_plane(support, x1-x0, y1-y0)
    ab = np.stack([resize_plane(predicted[c, top:top+h, left:left+w]*support, x1-x0, y1-y0)
                   / np.maximum(coverage, 1e-8) for c in range(2)], axis=-1)*128
    lab = rgb_to_lab(rgb[y0:y1, x0:x1])
    lab[..., 1:] = ab
    color = np.rint(lab_to_rgb(lab)*255).astype(np.uint8)
    result = np.full_like(rgb, 255)
    local_mask = mask[y0:y1, x0:x1]
    result[y0:y1, x0:x1][local_mask] = color[local_mask]
    return result, meta


def training_gallery(model, records, config, device, output):
    output.mkdir(parents=True, exist_ok=True)
    model.eval()
    links, errors = [], []
    for row in records:
        rgb = read_image(ROOT/row['image'])
        mask = read_mask(ROOT/row['mask'], rgb.shape[:2])
        result, meta = infer(model, rgb, mask, config['size'], device)
        x0,y0,x1,y1 = meta['box']
        gray_lab = rgb_to_lab(rgb)
        gray_lab[..., 1:] = 0
        gray = np.rint(lab_to_rgb(gray_lab)*255).astype(np.uint8)
        target = np.where(mask[...,None], rgb, 255).astype(np.uint8)
        gray[~mask] = 255
        panels = [Image.fromarray(a[y0:y1,x0:x1]) for a in (gray, result, target)]
        board = Image.new('RGB', (768, 300), 'white')
        draw = ImageDraw.Draw(board)
        for i,(im,label) in enumerate(zip(panels, ['Brightness input', 'U-Net prediction', 'Scanner reference'])):
            im.thumbnail((244,260))
            board.paste(im,(i*256+(256-im.width)//2,30+(260-im.height)//2))
            draw.text((i*256+10,8),label,fill='black')
        board.save(output/f'{row["id"]}.jpg', quality=92)
        links.append(f'<figure><figcaption>{row["id"]} — {Path(row["image"]).name}</figcaption><img src="{row["id"]}.jpg"></figure>')
        err = np.abs(rgb_to_lab(result)[...,1:]-rgb_to_lab(rgb)[...,1:])[mask].mean()/128
        errors.append(float(err))
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Training reconstruction</title>'
        '<style>body{font:16px system-ui;max-width:1000px;margin:30px auto;background:#eef1f4}figure{background:white;padding:15px}img{max-width:100%}</style>'
        '<h1>Training reconstruction — all 52 training images</h1><p>These images trained this model. '
        'This is a fit check, not held-out performance. No test images have been used.</p>'+''.join(links),encoding='utf-8')
    write_json(output/'metrics.json', dict(training_images=len(records),
        training_reconstruction_roi_ab_mae_after_rgb_conversion=float(np.mean(errors)),
        note='Training-only reconstruction at original ROI resolution; not validation/test accuracy.'))


def predict(args):
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != FORMAT:
        raise ValueError('Use a checkpoint from this region-only experiment.')
    config = checkpoint['config']
    device = device_for(args.device)
    model = RegionUNet(config['base_channels']).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    rgb = read_image(args.input)
    mask = read_mask(args.mask, rgb.shape[:2])
    result, meta = infer(model, rgb, mask, config['size'], device)
    output = fresh_output(args.output)
    Image.fromarray(result).save(output/'colorized_white.png')
    Image.fromarray(np.dstack((result, mask.astype(np.uint8)*255))).save(output/'colorized_rgba.png')
    write_json(output/'prediction.json', dict(input=str(Path(args.input).resolve()), mask=str(Path(args.mask).resolve()),
               checkpoint=str(Path(args.checkpoint).resolve()), region=meta,
               note='Only the masked threat is colorized. No training occurs during prediction.'))
    print(output)


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('Must be positive.')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--source', type=Path, default=ROOT.parent/'Colorization_newdata_exp/color_dataset/knife_manifest.csv')
    p.add_argument('--manifest', type=Path, default=MANIFEST)
    p = commands.add_parser('validate')
    p.add_argument('--manifest', type=Path, default=MANIFEST)
    p = commands.add_parser('train')
    p.add_argument('--manifest', type=Path, default=MANIFEST)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=positive, default=150)
    p.add_argument('--size', type=positive, default=256)
    p.add_argument('--base-channels', type=positive, default=32)
    p.add_argument('--batch-size', type=positive, default=8)
    p.add_argument('--learning-rate', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    p = commands.add_parser('predict')
    for option in ('checkpoint','input','mask','output'):
        p.add_argument('--'+option, type=Path, required=True)
    p.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    args = parser.parse_args()
    if args.command == 'prepare':
        print(f'Prepared {len(prepare(args.source, args.manifest))} training images; no split.')
    elif args.command == 'validate':
        print(f'Valid: {len(load_records(args.manifest))} reviewed threat regions, all training.')
    elif args.command == 'train':
        if args.size < 32 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error('size must be >=32 and learning rate must be finite and positive.')
        train(args)
    else:
        predict(args)


if __name__ == '__main__':
    main()
