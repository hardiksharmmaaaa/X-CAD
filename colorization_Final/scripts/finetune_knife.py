#!/usr/bin/env python3
"""Fine-tune STCRay-pretrained RegionUNet on paired CT↔X-ray data.

This script loads the STCRay pretrained checkpoint and continues training
on your paired knife data (CT projections + real X-rays + masks).

Usage:
    python scripts/finetune_knife.py \
        --pretrained models/stcray_pretrain_best.pt \
        --manifest data/knife_paired_manifest.json \
        --output outputs/knife_finetune \
        --epochs 50 --batch-size 8 --device cuda

The STCRay pretrained model provides the "scanner blue" appearance prior.
Your 50 paired samples adapt it to your specific knife's exact colors.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

# Add threat_colorization to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from threat_colorization.color_space import pixel_hash, read_image, rgb_to_lab, lab_to_rgb
from threat_colorization.data import pack_region, read_mask
from threat_colorization.model import RegionUNet, region_l1

FORMAT = "region_lab_unet_v1"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_paired_manifest(manifest_path):
    """Load and validate paired manifest."""
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if payload.get("purpose") != "paired_fine_tune":
        raise ValueError(f"Manifest purpose must be 'paired_fine_tune', got {payload.get('purpose')}")
    records = payload["records"]
    if not records:
        raise ValueError("Manifest has no records")

    # Resolve paths relative to paired_data directory (parent of projections/xrays/masks)
    paired_data_root = Path(manifest_path).resolve().parent.parent / "paired_data"
    for r in records:
        for key in ("ct_projection", "xray_color", "mask"):
            r[key] = str(paired_data_root / r[key])
    return records, payload


class PairedDataset(Dataset):
    """Dataset for paired CT projection + X-ray color + mask training."""
    def __init__(self, records, size=256, augment=True):
        self.size = size
        self.augment = augment
        self.samples = []
        for row in records:
            # Load X-ray (color target) and mask
            rgb = read_image(Path(row["xray_color"]), color_target=True)
            mask = read_mask(Path(row["mask"]), rgb.shape[:2])
            # Verify hash
            if pixel_hash(rgb) != row["xray_sha256"]:
                raise ValueError(f"X-ray pixels changed: {row['xray_color']}")
            # Pack region: brightness + mask -> Lab a,b
            inputs, target, _ = pack_region(rgb, mask, size)
            self.samples.append((inputs, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        inputs, target = self.samples[index]
        if self.augment:
            for axis in (1, 2):
                if random.random() < 0.5:
                    inputs, target = np.flip(inputs, axis), np.flip(target, axis)
        return torch.from_numpy(inputs.copy()), torch.from_numpy(target.copy())


def save_checkpoint(path, model, config, epoch, history, records, optimizer, scheduler, scaler, device, best, stale, best_epoch):
    state = dict(
        format=FORMAT,
        config=config,
        state_dict=model.state_dict(),
        epoch=epoch,
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        scaler=scaler.state_dict(),
        history=history,
        best=best,
        best_epoch=best_epoch,
        stale=stale,
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        loader_rng=None,  # Not using persistent loader
    )
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(args):
    records, manifest_meta = load_paired_manifest(args.manifest)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    # Split records
    train_records = [r for r in records if r["split"] == "train"]
    val_records = [r for r in records if r["split"] == "val"]
    if not train_records or not val_records:
        raise ValueError("Manifest must have both train and val splits")

    train_ds = PairedDataset(train_records, args.size, augment=True)
    val_ds = PairedDataset(val_records, args.size, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=0, pin_memory=device.type == "cuda", drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=0, pin_memory=device.type == "cuda"
    )

    # Load pretrained model
    print(f"Loading pretrained checkpoint: {args.pretrained}")
    ckpt = torch.load(args.pretrained, map_location="cpu", weights_only=True)
    if ckpt.get("format") != FORMAT:
        raise ValueError(f"Expected format {FORMAT}, got {ckpt.get('format')}")

    model = RegionUNet(ckpt["config"]["base_channels"]).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)

    # Training config
    config = dict(
        format=FORMAT,
        initialization=f"transfer from {args.pretrained}",
        size=args.size,
        base_channels=ckpt["config"]["base_channels"],
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
        learning_rate=args.learning_rate,
        weight_decay=1e-4,
        augmentation="joint horizontal/vertical flips",
        input_channels=["L/50-1, background neutralized", "binary threat mask"],
        output_channels=["a/128", "b/128"],
        training_images=len(train_records),
        validation_images=len(val_records),
        selection="minimum full validation mean per-image ab MAE",
        loss="mean per-image threat-pixel Lab ab L1",
        preprocessing="tight ROI; mask-weighted resize; aspect-preserving padding",
        torch_version=str(torch.__version__),
        device=str(device),
        amp=device.type == "cuda",
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    write_json(output / "training_manifest.json", manifest_meta)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = []
    best = float("inf")
    best_epoch = 0
    stale = 0

    write_json(output / "status.json", dict(completed=False, epoch=0, requested_epochs=args.epochs))

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        total_loss = 0.0
        count = 0

        for inputs, target in train_loader:
            inputs, target = inputs.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = model(inputs)
                loss = region_l1(pred.float(), target, inputs[:, 1:2])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(inputs)
            count += len(inputs)

        train_mae = total_loss / count

        # Validation
        model.eval()
        val_errors = []
        with torch.inference_mode():
            for inputs, target in val_loader:
                inputs, target = inputs.to(device), target.to(device)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    pred = model(inputs).float()
                # Per-image masked MAE
                mask = inputs[:, 1:2]
                per_img = ((pred - target).abs() * mask).sum((1, 2, 3)) / (2 * mask.sum((1, 2, 3)).clamp_min(1))
                val_errors.extend(per_img.cpu().tolist())

        val_mae = float(np.mean(val_errors))
        scheduler.step(val_mae)

        improved = val_mae < best
        if improved:
            best = val_mae
            best_epoch = epoch
            stale = 0
        else:
            stale += 1

        row = dict(
            epoch=epoch,
            train_mae=train_mae,
            val_mae=val_mae,
            lr=optimizer.param_groups[0]["lr"],
            seconds=time.perf_counter() - started,
            best_epoch=best_epoch,
        )
        history.append(row)

        # Save checkpoints
        save_checkpoint(output / "last.pt", model, config, epoch, history, records, optimizer, scheduler, scaler, device, best, stale, best_epoch)
        if improved:
            save_checkpoint(output / "best.pt", model, config, epoch, history, records, optimizer, scheduler, scaler, device, best, stale, best_epoch)

        write_json(output / "history.json", history)
        write_json(output / "status.json", dict(phase="epoch_complete", **row))

        print(f"Epoch {epoch:03d}/{args.epochs}: train_mae={train_mae:.6f} val_mae={val_mae:.6f} lr={row['lr']:.2e} ({row['seconds']:.1f}s)", flush=True)

        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch} (patience={args.patience})", flush=True)
            break

    write_json(output / "completed.json", dict(
        completed=True,
        best_epoch=best_epoch,
        best_val_mae=best,
        epochs_completed=len(history),
        stop="early_stopping" if stale >= args.patience else "epoch_budget",
    ))
    print(f"Fine-tuning complete. Best model: {output / 'best.pt'} (epoch {best_epoch}, val MAE={best:.6f})")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune STCRay RegionUNet on paired knife data")
    parser.add_argument("--pretrained", type=Path, required=True, help="Path to STCRay pretrained checkpoint (best.pt)")
    parser.add_argument("--manifest", type=Path, required=True, help="Paired manifest JSON")
    parser.add_argument("--output", type=Path, required=True, help="Output directory (must not exist)")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--size", type=int, default=256, help="Input size")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate (lower for fine-tuning)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Device")
    args = parser.parse_args()

    if args.output.exists():
        raise ValueError(f"Output directory already exists: {args.output}")

    train(args)


if __name__ == "__main__":
    main()
