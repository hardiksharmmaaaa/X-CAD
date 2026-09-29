"""Learn scanner colors from RGB references, without material masks or palettes."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .color_data import (ColorDataset, image_files, lab_to_rgb, load_manifest,
                         pack_image, prepare, read_image, rgb_to_lab, seed_worker)
from .materials import ConvBlock, choose_device, positive_integer, prepare_output

FORMAT = 'learned_lab_unet_v1'
NORMALIZATION = 'srgb_d65_L/50-1_ab/128'


class ColorUNet(nn.Module):
    def __init__(self, style_count, base_channels=32):
        super().__init__()
        self.style_count = style_count
        widths = [base_channels * 2 ** i for i in range(5)]
        self.down = nn.ModuleList([ConvBlock(1 + style_count if i == 0 else widths[i-1], w)
                                   for i, w in enumerate(widths)])
        self.up = nn.ModuleList([ConvBlock(widths[i] + widths[i-1], widths[i-1])
                                 for i in range(4, 0, -1)])
        self.head = nn.Conv2d(widths[0], 2, 1)
        # Keep a direct style signal after normalization; constant input planes
        # alone can lose their distinction in GroupNorm on uniform regions.
        self.style_bias = nn.Embedding(style_count, widths[0])
        nn.init.normal_(self.style_bias.weight, std=0.02)

    def forward(self, light, style):
        conditioning = F.one_hot(style, self.style_count).to(light.dtype)
        conditioning = conditioning[:, :, None, None].expand(-1, -1, *light.shape[-2:])
        value = torch.cat((light, conditioning), dim=1)
        skips = []
        for i, block in enumerate(self.down):
            value = block(F.max_pool2d(value, 2) if i else value)
            skips.append(value)
        for block, skip in zip(self.up, reversed(skips[:-1])):
            value = F.interpolate(value, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            value = block(torch.cat((value, skip), dim=1))
        value = value + self.style_bias(style)[:, :, None, None]
        return self.head(value).tanh()


def masked_l1(predicted, target, valid):
    return ((predicted - target).abs() * valid).sum() / (2 * valid.sum()).clamp_min(1)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def save_checkpoint(path, value):
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError('Expected a learned-colorization checkpoint dictionary.')
    config = checkpoint.get('config', {})
    styles = config.get('styles') if isinstance(config, dict) else None
    if (not isinstance(config, dict) or config.get('format') != FORMAT
            or config.get('normalization') != NORMALIZATION
            or not isinstance(styles, list) or not styles
            or any(not isinstance(s, str) or not s for s in styles)
            or len(set(styles)) != len(styles)
            or type(config.get('size')) is not int or config['size'] < 32
            or type(config.get('base_channels')) is not int or config['base_channels'] < 1
            or not isinstance(checkpoint.get('state_dict'), dict)):
        raise ValueError('Incompatible learned-colorization checkpoint or preprocessing.')
    model = ColorUNet(len(styles), config['base_channels'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model, checkpoint


def validation(model, loader, device, styles):
    model.eval()
    totals = defaultdict(lambda: [0.0, 0.0])
    with torch.inference_mode():
        for light, target, valid, style in loader:
            light, target, valid, style = [x.to(device) for x in (light, target, valid, style)]
            predicted = model(light, style)
            error = ((predicted - target).abs() * valid).sum((1, 2, 3)).cpu().tolist()
            count = (2 * valid.sum((1, 2, 3))).cpu().tolist()
            for identifier, numerator, denominator in zip(style.cpu().tolist(), error, count):
                totals[styles[identifier]][0] += numerator
                totals[styles[identifier]][1] += denominator
    per_style = {name: a / b for name, (a, b) in totals.items()}
    return {'ab_mae': sum(per_style.values()) / len(per_style), 'per_dataset_ab_mae': per_style}


def train(args):
    audit = load_manifest(args.manifest)
    split_index = {r['sha256']: [r['dataset'], r['group_id'], r['split']] for r in audit['records']}
    device = choose_device(args.device)
    checkpoint = None
    if args.resume:
        model, checkpoint = load_checkpoint(args.resume)
        config = checkpoint['config']
        if checkpoint.get('audit_fingerprint') != audit['fingerprint']:
            # Relocation changes paths; hashes and split identities must still match exactly.
            if checkpoint.get('data_splits') != split_index:
                raise ValueError('Resume data differ from the saved manifest/content/groups.')
            print('Dataset paths changed; verified identical image hashes, styles, groups and splits.', flush=True)
        if not all(key in checkpoint for key in ('optimizer', 'rng', 'sampler_rng', 'loader_rng', 'history', 'scaler')):
            raise ValueError('Resume requires last.pt with optimizer and random states.')
        if args.output.resolve() != args.resume.resolve().parent:
            raise ValueError('Resume must use the original run output directory.')
        if args.epochs <= checkpoint['epoch']:
            raise ValueError('--epochs must exceed the completed checkpoint epoch.')
        if (args.output / 'last.pt').exists() and args.resume.resolve() != (args.output / 'last.pt').resolve():
            raise ValueError('Resume the current last.pt to avoid overwriting a newer run.')
    else:
        config = dict(format=FORMAT, normalization=NORMALIZATION, styles=audit['styles'],
                      size=args.size, base_channels=args.base_channels, batch_size=args.batch_size,
                      learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                      augment=args.augment, amp=args.amp, workers=args.workers, seed=args.seed,
                      selection='macro_dataset_val_ab_mae', torch_version=str(torch.__version__),
                      limitation='Learned scanner appearance; not a physical material measurement.')
    random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    if checkpoint is None:
        model = ColorUNet(len(config['styles']), config['base_channels'])
    model = model.to(device)
    datasets = {split: ColorDataset([r for r in audit['records'] if r['split'] == split],
                                    config['styles'], config['size'], config['augment'] and split == 'train')
                for split in ('train', 'val')}
    counts = Counter(r['dataset'] for r in datasets['train'].records)
    sampler_rng = torch.Generator().manual_seed(config['seed'])
    loader_rng = torch.Generator().manual_seed(config['seed'] + 1)
    sampler = WeightedRandomSampler([1 / counts[r['dataset']] for r in datasets['train'].records],
                                    len(datasets['train']), replacement=True, generator=sampler_rng)
    loaders = {split: DataLoader(dataset, batch_size=config['batch_size'],
                                 sampler=sampler if split == 'train' else None,
                                 num_workers=config['workers'], worker_init_fn=seed_worker,
                                 generator=loader_rng, pin_memory=device.type == 'cuda')
               for split, dataset in datasets.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    use_amp = config['amp'] and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    history, best, start = [], math.inf, 1
    if checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        scaler.load_state_dict(checkpoint['scaler'])
        random.setstate(checkpoint['rng']['python'])
        torch.set_rng_state(checkpoint['rng']['torch'])
        if device.type == 'cuda' and checkpoint['rng']['cuda']:
            torch.cuda.set_rng_state_all(checkpoint['rng']['cuda'])
        sampler_rng.set_state(checkpoint['sampler_rng'])
        loader_rng.set_state(checkpoint['loader_rng'])
        history, best, start = checkpoint['history'], checkpoint['best_score'], checkpoint['epoch'] + 1
        output = args.output.resolve()
    else:
        output = prepare_output(args.output, [Path(r['image']).parent for r in audit['records']] + [args.manifest.resolve()])
        write_json(output / 'config.json', config)
        write_json(output / 'data_audit.json', audit)
    write_json(output / 'run_status.json', {'completed': False, 'requested_epochs': args.epochs,
                                          'device': str(device), 'amp_active': use_amp})
    for epoch in range(start, args.epochs + 1):
        epoch_started = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        numerator, denominator = 0.0, 0.0
        for batch_index, (light, target, valid, style) in enumerate(loaders['train'], 1):
            light, target, valid, style = [x.to(device) for x in (light, target, valid, style)]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                predicted = model(light, style)
                loss = masked_l1(predicted, target, valid)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite colorization loss; inspect data and training settings.')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            pixels = float(2 * valid.sum())
            numerator += loss.item() * pixels
            denominator += pixels
            if batch_index % 100 == 0:
                print(f'Epoch {epoch}, batch {batch_index}/{len(loaders["train"])}: ab MAE {numerator / denominator:.5f}', flush=True)
                write_json(output / 'run_status.json', {
                    'completed': False, 'requested_epochs': args.epochs, 'device': str(device),
                    'amp_active': use_amp, 'epoch': epoch, 'phase': 'train',
                    'batch': batch_index, 'batches': len(loaders['train']),
                    'epoch_elapsed_seconds': time.perf_counter() - epoch_started})
        write_json(output / 'run_status.json', {
            'completed': False, 'requested_epochs': args.epochs, 'device': str(device),
            'amp_active': use_amp, 'epoch': epoch, 'phase': 'validation'})
        val = validation(model, loaders['val'], device, config['styles'])
        if not math.isfinite(val['ab_mae']):
            raise ValueError('Validation produced nonfinite color error.')
        entry = {'epoch': epoch, 'train_ab_mae': numerator / denominator, 'val': val,
                 'epoch_seconds': time.perf_counter() - epoch_started,
                 'peak_cuda_memory_mb': torch.cuda.max_memory_allocated(device) / 2**20
                 if device.type == 'cuda' else 0.0}
        history.append(entry)
        improved = val['ab_mae'] < best
        best = min(best, val['ab_mae'])
        state = {'config': config, 'epoch': epoch, 'best_score': best,
                 'audit_fingerprint': audit['fingerprint'], 'val_metrics': val,
                 'data_splits': split_index,
                 'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()}}
        if improved:
            save_checkpoint(output / 'best.pt', state)
        state.update(optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), history=history,
                     rng={'python': random.getstate(), 'torch': torch.get_rng_state(),
                          'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []},
                     sampler_rng=sampler_rng.get_state(), loader_rng=loader_rng.get_state())
        save_checkpoint(output / 'last.pt', state)
        write_json(output / 'history.json', history)
        print(f'Epoch {epoch}/{args.epochs}: train ab MAE {entry["train_ab_mae"]:.5f}; val {val["ab_mae"]:.5f}', flush=True)
    write_json(output / 'run_status.json', {'completed': True, 'completed_epochs': args.epochs,
                                          'device': str(device), 'amp_active': use_amp})
    print(f'Training complete: {output / "best.pt"}', flush=True)


def infer_image(model, rgb, size, style_id, device):
    light, _, _, (top, left, h, w) = pack_image(rgb, size)
    with torch.inference_mode():
        chroma = model(torch.from_numpy(light).unsqueeze(0).to(device),
                       torch.tensor([style_id], device=device))
        chroma = chroma[:, :, top:top+h, left:left+w]
        chroma = F.interpolate(chroma, size=rgb.shape[:2], mode='bilinear', align_corners=False)
    lab = rgb_to_lab(rgb)
    lab[..., 1:] = chroma[0].cpu().numpy().transpose(1, 2, 0) * 128
    return np.rint(lab_to_rgb(lab) * 255).astype(np.uint8)


def predict(args):
    device = choose_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint['config']
    if args.style not in config['styles']:
        raise ValueError(f'Unknown style {args.style!r}; choose one of {config["styles"]}.')
    source = args.input.resolve()
    files = image_files(source)
    output = prepare_output(args.output, [source, args.checkpoint.resolve()])
    model.to(device).eval()
    manifest = {'completed': False, 'checkpoint': str(args.checkpoint.resolve()),
                'style': args.style, 'size': config['size'], 'images': [],
                'limitation': config['limitation']}
    write_json(output / 'manifest.json', manifest)
    for index, path in enumerate(files, 1):
        rgb = read_image(path)
        colored = infer_image(model, rgb, config['size'], config['styles'].index(args.style), device)
        relative = path.relative_to(source) if source.is_dir() else Path(path.name)
        destination = output / (relative.as_posix() + '_color.png')
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(colored).save(destination)
        manifest['images'].append({'input': str(path), 'output': destination.relative_to(output).as_posix(),
                                   'size_wh': [rgb.shape[1], rgb.shape[0]]})
        print(f'[{index}/{len(files)}] {relative}', flush=True)
    manifest['completed'] = True
    write_json(output / 'manifest.json', manifest)
    print(f'Predictions: {output}', flush=True)


def evaluate(args):
    device = choose_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint['config']
    audit = load_manifest(args.manifest, require_training=False)
    records = [r for r in audit['records'] if r['split'] == args.split]
    if not records:
        raise ValueError(f'No {args.split} images in manifest.')
    unknown = {r['dataset'] for r in records} - set(config['styles'])
    if unknown:
        raise ValueError(f'Evaluation contains styles absent from training: {sorted(unknown)}')
    # Compare against the training checkpoint, including separately supplied manifests.
    original = checkpoint.get('data_splits', {})
    original_groups = {(v[0], v[1]): v[2] for v in original.values()}
    for row in records:
        source_split = original.get(row['sha256'], [None, None, None])[2]
        group_split = original_groups.get((row['dataset'], row['group_id']))
        forbidden = {'train', 'val'} if args.split == 'test' else {'train'}
        if source_split in forbidden or group_split in forbidden:
            raise ValueError(f'Evaluation leakage: {row["image"]} was part of a {source_split or group_split} group.')
    output = prepare_output(args.output, [Path(r['image']).parent for r in records] + [args.manifest.resolve(), args.checkpoint.resolve()])
    model.to(device).eval()
    totals = defaultdict(Counter)
    examples = []
    dataset = ColorDataset(records, config['styles'], config['size'])
    with torch.inference_mode():
        for index, row in enumerate(records):
            light, target, valid, style = dataset[index]
            predicted = model(light[None].to(device), torch.tensor([style], device=device))[0].cpu().numpy()
            a, b = predicted.transpose(1, 2, 0) * 128, target.numpy().transpose(1, 2, 0) * 128
            mask = valid[0].numpy().astype(bool)
            luminance = (light[0].numpy() + 1) * 50
            reference = lab_to_rgb(np.dstack((luminance, b)))
            color = lab_to_rgb(np.dstack((luminance, a)))
            gray = lab_to_rgb(np.dstack((luminance, np.zeros_like(a))))
            total = totals[row['dataset']]
            total['images'] += 1
            total['pixels'] += int(mask.sum())
            total['ab_error'] += float(np.abs(a - b)[mask].sum() / 128)
            total['baseline_ab_error'] += float(np.abs(b)[mask].sum() / 128)
            total['chroma_distance'] += float(np.linalg.norm(a - b, axis=-1)[mask].sum())
            total['rgb_error'] += float(np.abs(color - reference)[mask].sum())
            mse = float(np.square(color - reference)[mask].mean())
            total['psnr'] += -10 * math.log10(max(mse, 1e-12))
            if total['images'] <= args.examples:
                ys, xs = np.where(mask)
                panels = [x[ys.min():ys.max()+1, xs.min():xs.max()+1] for x in (gray, color, reference)]
                name = f'comparison_{index:06d}.png'
                Image.fromarray(np.rint(np.concatenate(panels, axis=1) * 255).astype(np.uint8)).save(output / name)
                examples.append({'image': row['image'], 'dataset': row['dataset'], 'file': name,
                                 'panels_left_to_right': ['grayscale', 'prediction', 'reference']})
            if (index + 1) % 100 == 0:
                print(f'Evaluated {index + 1}/{len(records)}', flush=True)
    per_dataset = {}
    for name, total in totals.items():
        n = total['pixels']
        error, baseline = total['ab_error'] / (2 * n), total['baseline_ab_error'] / (2 * n)
        per_dataset[name] = dict(images=total['images'], ab_mae=error, grayscale_baseline_ab_mae=baseline,
                                 improvement_over_grayscale=baseline - error,
                                 mean_chroma_distance_lab=total['chroma_distance'] / n,
                                 rgb_mae=total['rgb_error'] / (3 * n),
                                 mean_image_rgb_psnr_db=total['psnr'] / total['images'])
    report = {'split': args.split, 'checkpoint': str(args.checkpoint.resolve()),
              'manifest': str(args.manifest.resolve()), 'fingerprint': audit['fingerprint'],
              'size': config['size'], 'per_dataset': per_dataset, 'examples': examples,
              'macro_ab_mae': sum(r['ab_mae'] for r in per_dataset.values()) / len(per_dataset),
              'note': 'Valid pixels at network resolution. PSNR capped at 120 dB. Not material/CT accuracy.'}
    write_json(output / 'metrics.json', report)
    print(json.dumps(per_dataset, indent=2), flush=True)


def finite_positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('Must be finite and greater than zero.')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare-colors', help='Index original RGB targets and preserve group splits')
    prep.add_argument('--source', nargs=3, action='append', required=True, metavar=('DATASET', 'SPLIT', 'DIRECTORY'))
    group = prep.add_mutually_exclusive_group(required=True)
    group.add_argument('--groups', type=Path)
    group.add_argument('--independent-images', action='store_true', help='Assert that each source image is an independent acquisition')
    prep.add_argument('--val-fraction', type=float, default=0.1)
    prep.add_argument('--seed', type=int, default=42)
    prep.add_argument('--output', type=Path, required=True)
    audit = commands.add_parser('validate-colors', help='Audit RGB references, groups and splits')
    training = commands.add_parser('train-colors', help='Learn L-to-ab colorization from original RGB scans')
    prediction = commands.add_parser('predict-colors', help='Generate learned colors with a trained checkpoint')
    evaluation = commands.add_parser('evaluate-colors', help='Measure held-out color reconstruction')
    for command in (audit, training, evaluation):
        command.add_argument('--manifest', type=Path, required=True)
    for command in (training, prediction, evaluation):
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    for command in (prediction, evaluation):
        command.add_argument('--checkpoint', type=Path, required=True)
    for name, default in (('epochs', 50), ('size', 256), ('batch-size', 8), ('base-channels', 32)):
        training.add_argument('--' + name, type=positive_integer, default=default)
    training.add_argument('--learning-rate', type=finite_positive, default=3e-4)
    training.add_argument('--weight-decay', type=finite_positive, default=1e-4)
    training.add_argument('--workers', type=int, default=0)
    training.add_argument('--seed', type=int, default=42)
    training.add_argument('--augment', action='store_true')
    training.add_argument('--amp', action='store_true')
    training.add_argument('--resume', type=Path)
    prediction.add_argument('--input', type=Path, required=True)
    prediction.add_argument('--style', required=True)
    evaluation.add_argument('--split', choices=('val', 'test'), default='test')
    evaluation.add_argument('--examples', type=int, default=4, help='Comparison images per dataset')
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare-colors':
            if not math.isfinite(args.val_fraction) or not 0 <= args.val_fraction < 1:
                raise ValueError('--val-fraction must be in [0, 1).')
            prepare(args)
        elif args.command == 'validate-colors':
            report = load_manifest(args.manifest)
            print(json.dumps({k: v for k, v in report.items() if k != 'records'}, indent=2))
        elif args.command == 'train-colors':
            if args.size < 32 or args.workers < 0:
                raise ValueError('--size must be at least 32 and --workers nonnegative.')
            train(args)
        elif args.command == 'predict-colors':
            predict(args)
        else:
            if args.examples < 0:
                raise ValueError('--examples must be nonnegative.')
            evaluate(args)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        print(f'Learned colorization failed: {exc}', file=sys.stderr)
        return 2
    return 0
