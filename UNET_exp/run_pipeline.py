"""End-to-end pipeline: prepare data -> train pretrained + fresh -> compare -> result.html.

Training uses colored threat X-rays; testing uses the CT volume slices (inference-only,
grayscale inputs, judged visually in result.html).

Usage:
    python run_pipeline.py --threat wrench --xray-dir wrench_Xray/wrench \
        --test-dir ../CT_Volumes/wrench-images --generate-masks
    python run_pipeline.py --threat wrench --skip-prepare --skip-train   # re-evaluate only
    Options: --epochs-pretrained 100 --epochs-fresh 150 --freeze-encoder --device cuda

Steps executed:
    1. prepare_threat_data.py prepare   (train manifest + masks from --xray-dir)
    1b.prepare_threat_data.py prepare   (CT test manifest, --all-test, from --test-dir)
    2. train_transfer.py                (pretrained fine-tune)
    3. train_fresh.py                   (from scratch)
    4. evaluate_comparison.py --all-threats (CT test sets -> master result.html, 3 panels per slice)
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRETRAINED_POCKET = (ROOT.parent / 'threat_colorization' / 'outputs' /
                     'region_scratch_256_seed42' / 'final.pt')


def run(label, cmd):
    print(f'\n=== {label} ===')
    print(' '.join(str(c) for c in cmd))
    started = time.perf_counter()
    result = subprocess.run([str(c) for c in cmd], cwd=str(ROOT))
    if result.returncode != 0:
        print(f'\nFAILED: {label} (exit code {result.returncode})')
        sys.exit(result.returncode)
    print(f'OK: {label} ({time.perf_counter()-started:.1f}s)')


def checkpoint_exists(threat, kind):
    d = ROOT / 'outputs' / kind / threat
    return (d / 'final.pt').exists() or (d / 'best.pt').exists()


def main():
    parser = argparse.ArgumentParser(description='Full UNET transfer experiment pipeline')
    parser.add_argument('--threat', required=True, help='Threat class name (e.g. wrench)')
    parser.add_argument('--xray-dir', type=Path, help='Directory with colored threat X-ray images (training)')
    parser.add_argument('--test-dir', type=Path,
                        help='Directory with CT volume slices for testing (inference-only, never trained on)')
    parser.add_argument('--mask-dir', type=Path, help='Directory with binary masks (default: data/masks/<threat>)')
    parser.add_argument('--pretrained', type=Path, default=PRETRAINED_POCKET,
                        help='Base pretrained checkpoint (default: pocket knife final.pt)')
    parser.add_argument('--epochs-pretrained', type=int, default=100)
    parser.add_argument('--epochs-fresh', type=int, default=150)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--learning-rate-pretrained', type=float, default=1e-4)
    parser.add_argument('--learning-rate-fresh', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--generate-masks', action='store_true',
                        help='Generate masks with SAM during prepare step')
    parser.add_argument('--assume-reviewed', action='store_true',
                        help='Imported masks are already reviewed upstream; mark them reviewed')
    parser.add_argument('--freeze-encoder', action='store_true',
                        help='Freeze encoder during transfer fine-tuning')
    parser.add_argument('--skip-prepare', action='store_true', help='Reuse existing manifest')
    parser.add_argument('--skip-train', action='store_true', help='Reuse existing checkpoints')
    parser.add_argument('--split', choices=['test', 'val', 'all'], default='test')
    args = parser.parse_args()

    threat = args.threat
    manifest = ROOT / 'data' / 'threat_manifests' / f'{threat}.json'
    ct_manifest = ROOT / 'data' / 'threat_manifests' / f'{threat}_ct.json'
    pre_out = ROOT / 'outputs' / 'pretrained' / threat
    fresh_out = ROOT / 'outputs' / 'fresh' / threat

    # --- Step 1: prepare data -------------------------------------------------
    if not args.skip_prepare:
        if args.xray_dir is None:
            parser.error('--xray-dir is required unless --skip-prepare is set.')
        cmd = [sys.executable, ROOT / 'prepare_threat_data.py', 'prepare',
               '--threat', threat,
               '--xray-dir', args.xray_dir,
               '--manifest-out', manifest]
        if args.mask_dir:
            cmd += ['--mask-dir', args.mask_dir]
        if args.generate_masks:
            cmd += ['--generate-masks']
        if args.assume_reviewed:
            cmd += ['--assume-reviewed']
        run(f'Prepare data for {threat}', cmd)
    else:
        print(f'Skipping prepare; using existing manifest {manifest}')

    if not manifest.exists():
        print(f'ERROR: manifest not found: {manifest}')
        sys.exit(1)

    # Quick manifest sanity report
    data = json.loads(manifest.read_text(encoding='utf-8'))
    splits = {}
    for r in data['records']:
        splits[r['split']] = splits.get(r['split'], 0) + 1
    print(f'Manifest: {len(data["records"])} records, splits={splits}')

    # --- Step 1b: prepare the CT-volume test set (inference-only) ------------
    if args.test_dir:
        if not args.skip_prepare:
            cmd = [sys.executable, ROOT / 'prepare_threat_data.py', 'prepare',
                   '--threat', threat,
                   '--xray-dir', args.test_dir,
                   '--manifest-out', ct_manifest,
                   '--mask-dir', ROOT / 'data' / 'masks' / f'{threat}_ct',
                   '--generate-masks',
                   '--all-test']
            run(f'Prepare CT test set for {threat}', cmd)
        if not ct_manifest.exists():
            print(f'ERROR: CT test manifest not found: {ct_manifest}')
            sys.exit(1)

    # --- Step 2: train pretrained (transfer) ---------------------------------
    if args.skip_train and checkpoint_exists(threat, 'pretrained'):
        print(f'Skipping pretrained training; checkpoint exists at {pre_out}')
    else:
        if not args.pretrained.exists():
            print(f'ERROR: base pretrained checkpoint not found: {args.pretrained}')
            sys.exit(1)
        cmd = [sys.executable, ROOT / 'train_transfer.py',
               '--threat', threat,
               '--manifest', manifest,
               '--pretrained', args.pretrained,
               '--output', pre_out,
               '--epochs', args.epochs_pretrained,
               '--size', args.size,
               '--batch-size', args.batch_size,
               '--learning-rate', args.learning_rate_pretrained,
               '--seed', args.seed,
               '--device', args.device]
        if args.freeze_encoder:
            cmd.append('--freeze-encoder')
        run(f'Train pretrained (transfer) U-Net for {threat}', cmd)

    # --- Step 3: train fresh --------------------------------------------------
    if args.skip_train and checkpoint_exists(threat, 'fresh'):
        print(f'Skipping fresh training; checkpoint exists at {fresh_out}')
    else:
        cmd = [sys.executable, ROOT / 'train_fresh.py',
               '--threat', threat,
               '--manifest', manifest,
               '--output', fresh_out,
               '--epochs', args.epochs_fresh,
               '--size', args.size,
               '--batch-size', args.batch_size,
               '--learning-rate', args.learning_rate_fresh,
               '--seed', args.seed,
               '--device', args.device]
        run(f'Train fresh U-Net for {threat}', cmd)

    # --- Step 4: evaluate + result.html --------------------------------------
    pre_ckpt = pre_out / 'final.pt'
    fresh_ckpt = fresh_out / 'final.pt'
    if not pre_ckpt.exists():
        pre_ckpt = pre_out / 'best.pt'
    if not fresh_ckpt.exists():
        fresh_ckpt = fresh_out / 'best.pt'
    if not pre_ckpt.exists() or not fresh_ckpt.exists():
        print(f'ERROR: missing trained checkpoints for {threat} in {pre_out} / {fresh_out}')
        sys.exit(1)

    # Testing happens on the CT volume when a CT test manifest exists.
    eval_manifest = ct_manifest if ct_manifest.exists() else manifest
    print(f'Test manifest: {eval_manifest.name}')

    # Always rebuild via --all-threats so result.html keeps every threat section
    # (all-threats prefers <threat>_ct.json test manifests, writes
    # reports/comparison/<threat>/ per threat, then the master page).
    cmd = [sys.executable, ROOT / 'evaluate_comparison.py',
           '--all-threats',
           '--split', args.split,
           '--result-html', ROOT / 'result.html',
           '--device', args.device]
    run('Evaluate all threats on their CT test sets and write result.html', cmd)

    # --- Summary --------------------------------------------------------------
    metrics_path = ROOT / 'reports' / 'comparison' / threat / 'metrics.json'
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding='utf-8'))
        print('\n===== PIPELINE COMPLETE =====')
        print(f'  Threat:                {threat}')
        print(f'  Test manifest:         {eval_manifest.name}')
        print(f'  Images evaluated:      {m["images"]} ({m["split"]})')
        if m.get('reference') == 'none':
            print(f'  Input:                 grayscale CT slices (no color reference)')
            print(f'  Pretrained mean chroma:{m["pretrained_mean_chroma"]:6.1f} (Lab 0-128)')
            print(f'  Fresh mean chroma:     {m["fresh_mean_chroma"]:6.1f} (Lab 0-128)')
            print(f'  Model disagreement:    {m["mean_disagreement"]:6.1f}')
            print(f'  COMPARISON:            VISUAL - inspect the panels in result.html')
        else:
            print(f'  Pretrained mean MAE:   {m["pretrained_mean_ab_mae"]:.5f}')
            print(f'  Fresh mean MAE:        {m["fresh_mean_ab_mae"]:.5f}')
            print(f'  Grayscale baseline:    {m["grayscale_mean_ab_mae"]:.5f}')
            print(f'  Per-image wins:        pretrained {m["pretrained_wins"]} / fresh {m["fresh_wins"]} / ties {m["ties"]}')
            print(f'  BEST MODEL:            {m["best_model"].upper()}')
        print(f'  Result:                {ROOT / "result.html"}')


if __name__ == '__main__':
    main()