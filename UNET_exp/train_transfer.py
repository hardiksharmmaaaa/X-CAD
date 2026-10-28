"""Fine-tune pretrained RegionUNet on new threat data (transfer learning).

Usage:
    python train_transfer.py --threat wrench --manifest data/threat_manifests/wrench.json \
        --pretrained ../threat_colorization/outputs/region_scratch_256_seed42/final.pt \
        --output outputs/pretrained/wrench --epochs 100 --freeze-encoder false
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

# Import from threat_colorization package
THREAT_COLORIZATION_ROOT = Path(__file__).resolve().parent.parent / "threat_colorization"
import sys
sys.path.insert(0, str(THREAT_COLORIZATION_ROOT / "src"))

from threat_colorization.data import (ROOT, RegionDataset, lab_to_rgb, load_records, pack_region,
                                       read_image, read_mask, resize_plane, rgb_to_lab, write_json)
from threat_colorization.model import RegionUNet, region_l1


FORMAT = 'region_lab_unet_v1'
# Manifest paths are relative to the X-CAD workspace root (UNET_exp/..).
WORKSPACE = ROOT.parent


def resolve_records(records):
    """Resolve manifest-relative image/mask paths to absolute paths.

    RegionDataset resolves paths against the threat_colorization package root,
    so records from this experiment must carry absolute paths to be portable.
    """
    resolved = []
    for row in records:
        row = dict(row)
        for key in ('image', 'mask'):
            path = Path(row[key])
            if not path.is_absolute():
                path = (WORKSPACE / path).resolve()
            row[key] = str(path)
        resolved.append(row)
    return resolved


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


def save_checkpoint(path, model, config, epoch, history, records, optimizer=None, scaler=None, rng_states=None):
    temporary = path.with_suffix('.tmp')
    state = dict(
        format=FORMAT,
        config=config,
        state_dict=model.state_dict(),
        epoch=epoch,
        history=history,
        training_records=records
    )
    if optimizer is not None:
        state['optimizer'] = optimizer.state_dict()
    if scaler is not None:
        state['scaler'] = scaler.state_dict()
    if rng_states is not None:
        state['rng'] = rng_states
    torch.save(state, temporary)
    temporary.replace(path)


def load_pretrained(checkpoint_path, base_channels=32, device='cpu'):
    """Load pretrained RegionUNet checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get('format') != FORMAT:
        raise ValueError(f'Checkpoint format mismatch: expected {FORMAT}, got {checkpoint.get("format")}')

    config = checkpoint['config']
    model = RegionUNet(config.get('base_channels', base_channels)).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model, config


def train_transfer(args):
    # Load threat manifest
    with open(args.manifest, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    records = manifest['records']
    # Filter for this threat and training split only
    train_records = resolve_records(
        [r for r in records if r['threat'] == args.threat and r['split'] == 'train'])

    if not train_records:
        raise ValueError(f"No training records found for threat '{args.threat}' in manifest")

    print(f"Training on {len(train_records)} images for threat '{args.threat}'")

    device = device_for(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset = RegionDataset(train_records, args.size, augment=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed),
                        num_workers=0, pin_memory=device.type == 'cuda', drop_last=False)

    # Load pretrained model
    print(f"Loading pretrained checkpoint: {args.pretrained}")
    model, pretrained_config = load_pretrained(args.pretrained, args.base_channels, device)

    # Optionally freeze encoder
    if args.freeze_encoder:
        print("Freezing encoder (down blocks)...")
        for param in model.down.parameters():
            param.requires_grad = False
        # Keep decoder and head trainable
        trainable_params = list(model.up.parameters()) + list(model.head.parameters())
        print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    else:
        print("Full fine-tuning (all parameters trainable)")
        trainable_params = model.parameters()

    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, weight_decay=1e-4)
    amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    output = fresh_output(args.output)

    config = dict(
        format=FORMAT,
        initialization=f'pretrained from {args.pretrained}; freeze_encoder={args.freeze_encoder}',
        size=args.size,
        base_channels=args.base_channels,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
        learning_rate=args.learning_rate,
        weight_decay=1e-4,
        augmentation='joint horizontal/vertical flips',
        input_channels=['L/50-1, background neutralized', 'binary threat mask'],
        output_channels=['a/128', 'b/128'],
        training_images=len(train_records),
        validation_images=0,
        test_images=0,
        selection='fixed final epoch; no validation selection',
        loss='mean per-image threat-pixel Lab ab L1',
        preprocessing='tight ROI; mask-weighted resize; aspect-preserving padding',
        pretrained_source=str(args.pretrained),
        freeze_encoder=args.freeze_encoder,
        threat=args.threat,
        torch_version=str(torch.__version__),
        device=str(device),
        amp=amp
    )

    write_json(output / 'config.json', config)
    write_json(output / 'training_manifest.json', manifest)

    source_root = THREAT_COLORIZATION_ROOT / 'src' / 'threat_colorization'
    write_json(output / 'source_hashes.json', {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                               for p in source_root.glob('*.py')})

    history = []
    write_json(output / 'status.json', dict(completed=False, epoch=0, requested_epochs=args.epochs))

    for epoch in range(1, args.epochs + 1):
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

        write_json(output / 'history.json', history)
        write_json(output / 'status.json', dict(completed=False, epoch=epoch, requested_epochs=args.epochs))

        print(f'Epoch {epoch:03d}/{args.epochs}: training ROI a,b MAE={total/count:.6f} ({row["seconds"]:.1f}s)', flush=True)

        if epoch % 10 == 0:
            # Save rng states for resume capability
            rng_states = {
                'python': random.getstate(),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []
            }
            save_checkpoint(output / 'last.pt', model, config, epoch, history, train_records,
                           optimizer, scaler, rng_states)

    # Save final checkpoint
    rng_states = {
        'python': random.getstate(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []
    }
    save_checkpoint(output / 'final.pt', model, config, args.epochs, history, train_records,
                   optimizer, scaler, rng_states)

    write_json(output / 'status.json', dict(completed=True, epoch=args.epochs, requested_epochs=args.epochs,
                                           checkpoint='final.pt', evaluation='Training reconstruction only. No held-out test yet.'))

    # Generate training reconstruction gallery
    training_gallery(model, train_records, config, device, output / 'training_reconstruction')

    print(f'Finished transfer training on {len(train_records)} threat regions: {output}', flush=True)


def training_gallery(model, records, config, device, output):
    output.mkdir(parents=True, exist_ok=True)
    model.eval()
    links, errors = [], []

    for row in records:
        rgb = read_image(ROOT / row['image'])
        mask = read_mask(ROOT / row['mask'], rgb.shape[:2])
        result, meta = infer(model, rgb, mask, config['size'], device)

        x0, y0, x1, y1 = meta['box']
        gray_lab = rgb_to_lab(rgb)
        gray_lab[..., 1:] = 0
        gray = np.rint(lab_to_rgb(gray_lab) * 255).astype(np.uint8)
        target = np.where(mask[..., None], rgb, 255).astype(np.uint8)
        gray[~mask] = 255

        panels = [Image.fromarray(a[y0:y1, x0:x1]) for a in (gray, result, target)]
        board = Image.new('RGB', (768, 300), 'white')
        from PIL import ImageDraw
        draw = ImageDraw.Draw(board)

        for i, (im, label) in enumerate(zip(panels, ['Brightness input', 'U-Net prediction', 'Scanner reference'])):
            im.thumbnail((244, 260))
            board.paste(im, (i * 256 + (256 - im.width) // 2, 30 + (260 - im.height) // 2))
            draw.text((i * 256 + 10, 8), label, fill='black')

        board.save(output / f'{row["id"]}.jpg', quality=92)
        links.append(f'<figure><figcaption>{row["id"]} — {Path(row["image"]).name}</figcaption><img src="{row["id"]}.jpg"></figure>')

        err = np.abs(rgb_to_lab(result)[..., 1:] - rgb_to_lab(rgb)[..., 1:])[mask].mean() / 128
        errors.append(float(err))

    (output / 'index.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>Transfer Training Reconstruction</title>'
        '<style>body{font:16px system-ui;max-width:1000px;margin:30px auto;background:#eef1f4}figure{background:white;padding:15px}img{max-width:100%}</style>'
        f'<h1>Transfer Training Reconstruction — {config["threat"]} ({len(records)} training images)</h1>'
        '<p>These images trained this model. This is a fit check, not held-out performance.</p>' + ''.join(links),
        encoding='utf-8'
    )

    write_json(output / 'metrics.json', dict(
        training_images=len(records),
        training_reconstruction_roi_ab_mae_after_rgb_conversion=float(np.mean(errors)),
        note='Training-only reconstruction at original ROI resolution; not validation/test accuracy.'
    ))


def infer(model, rgb, mask, size, device):
    """Run inference on a single image with mask."""
    inputs, _, meta = pack_region(rgb, mask, size)
    with torch.inference_mode():
        predicted = model(torch.from_numpy(inputs)[None].to(device))[0].cpu().numpy()

    left, top, w, h = meta['packed']
    x0, y0, x1, y1 = meta['box']

    support = inputs[1, top:top+h, left:left+w]
    coverage = resize_plane(support, x1-x0, y1-y0)
    ab = np.stack([resize_plane(predicted[c, top:top+h, left:left+w] * support, x1-x0, y1-y0)
                   / np.maximum(coverage, 1e-8) for c in range(2)], axis=-1) * 128

    lab = rgb_to_lab(rgb[y0:y1, x0:x1])
    lab[..., 1:] = ab
    color = np.rint(lab_to_rgb(lab) * 255).astype(np.uint8)

    result = np.full_like(rgb, 255)
    local_mask = mask[y0:y1, x0:x1]
    result[y0:y1, x0:x1][local_mask] = color[local_mask]

    return result, meta


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('Must be positive.')
    return value


def main():
    parser = argparse.ArgumentParser(description="Fine-tune pretrained RegionUNet on new threat (transfer learning)")
    parser.add_argument('--threat', required=True, help='Threat class name (must match manifest)')
    parser.add_argument('--manifest', type=Path, required=True, help='Threat manifest JSON')
    parser.add_argument('--pretrained', type=Path, required=True, help='Pretrained checkpoint path')
    parser.add_argument('--output', type=Path, required=True, help='Output directory (must not exist)')
    parser.add_argument('--epochs', type=positive, default=100)
    parser.add_argument('--size', type=positive, default=256)
    parser.add_argument('--base-channels', type=positive, default=32)
    parser.add_argument('--batch-size', type=positive, default=8)
    parser.add_argument('--learning-rate', type=float, default=1e-4)  # Lower LR for fine-tuning
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--freeze-encoder', action='store_true', help='Freeze encoder, train only decoder+head')

    args = parser.parse_args()

    if args.size < 32 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('size must be >=32 and learning rate must be finite and positive.')

    train_transfer(args)


if __name__ == '__main__':
    main()
