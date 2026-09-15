"""Train supervised material/part segmentation, then apply a fixed display palette.

This compact U-Net starts from random weights. It needs reviewed pixel labels;
it does not measure material composition or infer hidden contents from screenshots.
Run python run.py train/predict using the environment with PyTorch, NumPy and Pillow.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

# Dataset labels and image preparation.
CLASSES = [
    {"id": 0, "name": "background", "color": [255, 255, 255]},
    {"id": 1, "name": "metal", "color": [45, 70, 175]},
    {"id": 2, "name": "plastic_or_other_organic", "color": [235, 135, 35]},
    {"id": 3, "name": "other_inorganic", "color": [65, 160, 85]},
]
IGNORE = 255
EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def read_rgb(path):
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1 or image.mode not in ("L", "RGB", "RGBA"):
            raise ValueError(f"{path}: expected one 8-bit image, not a scalar volume or image stack.")
        return np.asarray(image.convert("RGB")).copy()


def read_mask(path, shape):
    with Image.open(path) as image:
        mask = np.asarray(image).copy()
        if getattr(image, "n_frames", 1) != 1 or mask.dtype != np.uint8 or mask.ndim != 2:
            raise ValueError(f"{path}: mask must be a single-channel uint8 image of class IDs.")
    if mask.shape != shape or not np.isin(mask, [0, 1, 2, 3, IGNORE]).all():
        raise ValueError(f"{path}: mask must match image dimensions and contain only 0,1,2,3,255.")
    if not np.any(mask != IGNORE):
        raise ValueError(f"{path}: mask has no annotated pixels.")
    return mask


def validate_manifest(path, require_training=False):
    """Read CSV and validate actual images, labels, object groups and split isolation."""
    path = Path(path).resolve()
    records, groups, seen = [], {}, set()
    histograms = {split: np.zeros(4, np.int64) for split in ("train", "val", "test")}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "mask", "group_id", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Manifest columns must include image,mask,group_id,split.")
        for line, row in enumerate(reader, 2):
            if any(not str(row.get(key) or "").strip() for key in required):
                raise ValueError(f"Manifest row {line}: all required fields must be filled.")
            split, group = row["split"].strip(), row["group_id"].strip()
            if split not in histograms:
                raise ValueError(f"Manifest row {line}: split must be train, val or test.")
            if group in groups and groups[group] != split:
                raise ValueError(f"Group {group!r} overlaps splits; keep every view of one object together.")
            groups[group] = split
            image_path = (path.parent / row["image"].strip()).resolve()
            mask_path = (path.parent / row["mask"].strip()).resolve()
            image_key = os.path.normcase(str(image_path))
            if image_key in seen:
                raise ValueError(f"Duplicate image path: {image_path}; each image belongs to one row/split.")
            seen.add(image_key)
            rgb = read_rgb(image_path)
            mask = read_mask(mask_path, rgb.shape[:2])
            counts = np.bincount(mask[mask != IGNORE], minlength=4)
            histograms[split] += counts
            records.append({"image": str(image_path), "mask": str(mask_path),
                            "group_id": group, "split": split, "class_pixels": counts.tolist()})
    if not records:
        raise ValueError("Manifest is empty; add image/mask pairs with reviewed material labels.")
    if require_training:
        if not all(any(record["split"] == split for record in records) for split in ("train", "val")):
            raise ValueError("Training requires separate train and val groups.")
        for split in ("train", "val"):
            if any(histograms[split][class_id] == 0 for class_id in (1, 2)):
                raise ValueError(f"{split} requires reviewed metal (1) and plastic/organic (2) pixels.")
    warnings = []
    if histograms["train"][3] == 0:
        warnings.append("No training pixels for class 3 (other_inorganic); that class is not trained.")
    return {"manifest": str(path), "classes": CLASSES, "records": records,
            "histograms": {key: value.tolist() for key, value in histograms.items()}, "warnings": warnings}


# Neural network: image features down, pixel predictions back up.
class ConvBlock(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        groups = min(8, outgoing)
        while outgoing % groups:
            groups -= 1
        self.layers = nn.Sequential(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False), nn.GroupNorm(groups, outgoing), nn.ReLU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False), nn.GroupNorm(groups, outgoing), nn.ReLU())

    def forward(self, value):
        return self.layers(value)


class UNet(nn.Module):
    def __init__(self, base_channels=16):
        super().__init__()
        widths = [base_channels * 2 ** index for index in range(5)]
        self.down = nn.ModuleList([ConvBlock(3 if index == 0 else widths[index - 1], width)
                                   for index, width in enumerate(widths)])
        self.up = nn.ModuleList([ConvBlock(widths[index] + widths[index - 1], widths[index - 1])
                                 for index in range(4, 0, -1)])
        self.head = nn.Conv2d(widths[0], len(CLASSES), 1)

    def forward(self, value):
        skips = []
        for index, block in enumerate(self.down):
            if index:
                value = F.max_pool2d(value, 2)
            value = block(value)
            skips.append(value)
        for block, skip in zip(self.up, reversed(skips[:-1])):
            value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            value = block(torch.cat((value, skip), dim=1))
        return self.head(value)


def build_model(base_channels=16):
    if not isinstance(base_channels, int) or isinstance(base_channels, bool) or base_channels < 1:
        raise ValueError("base_channels must be a positive integer.")
    return UNet(base_channels)


def letterbox(rgb, size, mask=None):
    """Resize preserving aspect ratio; unlabelled padding never contributes to loss."""
    height, width = rgb.shape[:2]
    scale = min(size / width, size / height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - new_w) // 2, (size - new_h) // 2
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[top:top + new_h, left:left + new_w] = np.asarray(
        Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.BILINEAR))
    label = None
    if mask is not None:
        label = np.full((size, size), IGNORE, dtype=np.uint8)
        label[top:top + new_h, left:left + new_w] = np.asarray(
            Image.fromarray(mask).resize((new_w, new_h), Image.Resampling.NEAREST))
    metadata = {"original_hw": [height, width], "resized_hw": [new_h, new_w],
                "padding_ltrb": [left, top, size - new_w - left, size - new_h - top]}
    return image.astype(np.float32).transpose(2, 0, 1) / 255.0, label, metadata


def restore_logits(logits, metadata):
    height, width = metadata["resized_hw"]
    left, top, _, _ = metadata["padding_ltrb"]
    cropped = logits[..., top:top + height, left:left + width]
    return F.interpolate(cropped.unsqueeze(0), size=metadata["original_hw"],
                         mode="bilinear", align_corners=False).squeeze(0)


class MaterialDataset(Dataset):
    def __init__(self, records, size, augment=False):
        self.records, self.size, self.augment = records, size, augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        rgb = read_rgb(record["image"])
        mask = read_mask(record["mask"], rgb.shape[:2])
        image, mask, _ = letterbox(rgb, self.size, mask)
        if not np.any(mask != IGNORE):
            raise ValueError(f"Labels disappeared at training size: {record['mask']}; increase --size.")
        if self.augment:
            for axis in (0, 1):
                if random.random() < 0.5:
                    image, mask = np.flip(image, axis + 1), np.flip(mask, axis)
        return torch.from_numpy(image.copy()), torch.from_numpy(mask.astype(np.int64).copy())


def metrics_from_confusion(confusion):
    confusion = np.asarray(confusion, dtype=np.float64)
    intersection = confusion.diagonal()
    union = confusion.sum(0) + confusion.sum(1) - intersection
    iou = [float(intersection[i] / union[i]) if union[i] else None for i in range(4)]
    foreground = [value for value in iou[1:] if value is not None]
    return {"per_class_iou": {item["name"]: value for item, value in zip(CLASSES, iou)},
            "foreground_miou": float(np.mean(foreground)) if foreground else None,
            "confusion": confusion.astype(np.int64).tolist()}


def choose_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this Python environment.")
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name)


def prepare_output(path, input_paths):
    path = Path(path).resolve()
    for source in input_paths:
        source = Path(source).resolve()
        if path == source or (source.is_dir() and source in path.parents):
            raise ValueError("Output must be outside the input directory/files.")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Choose a new or empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


# Training: validate labels, optimize the network, and save the best checkpoint.
def train(args):
    audit = validate_manifest(args.manifest, require_training=True)
    device = choose_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    datasets = {split: MaterialDataset([row for row in audit["records"] if row["split"] == split],
                                       args.size, augment=split == "train" and args.augment)
                for split in ("train", "val")}
    # Check that resizing preserves supervised material pixels before authoring run files.
    resized_counts = {split: np.zeros(4, np.int64) for split in datasets}
    for split, dataset in datasets.items():
        for index in range(len(dataset)):
            _, target = dataset[index]
            valid = target != IGNORE
            resized_counts[split] += torch.bincount(target[valid], minlength=4).numpy()
    for split in ("train", "val"):
        if any(resized_counts[split][class_id] == 0 for class_id in (1, 2)):
            raise ValueError(f"{split}: metal or plastic labels disappear after resizing; increase --size.")
    loaders = {split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                                num_workers=0, generator=torch.Generator().manual_seed(args.seed))
               for split, dataset in datasets.items()}
    model = build_model(args.base_channels).to(device)
    counts = resized_counts["train"].astype(np.float64)
    weights = np.zeros(4, dtype=np.float32)
    present = counts > 0
    weights[present] = 1.0 / np.sqrt(counts[present])
    weights[present] /= weights[present].mean()
    loss_function = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device), ignore_index=IGNORE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    output = prepare_output(args.output, [Path(row[key]).parent for row in audit["records"]
                                          for key in ("image", "mask")])
    config = {"format_version": 1, "architecture": "compact_unet_from_scratch", "classes": CLASSES,
              "base_channels": args.base_channels, "size": args.size, "seed": args.seed,
              "epochs": args.epochs, "batch_size": args.batch_size, "augment": args.augment,
              "device": str(device), "class_weights": weights.tolist(), "manifest": audit["manifest"],
              "trained_class_ids": [int(class_id) for class_id in np.flatnonzero(counts)],
              "torch_version": str(torch.__version__), "python_version": sys.version.split()[0],
              "cuda_runtime_version": torch.version.cuda,
              "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
              "resized_class_pixels": {key: value.tolist() for key, value in resized_counts.items()},
              "checkpoint_selection": "val_foreground_miou",
              "limitations": "Learned appearance/part labels; not a physical material measurement."}
    write_json(output / "config.json", config)
    write_json(output / "data_audit.json", audit)
    for warning in audit["warnings"]:
        print("Warning:", warning, flush=True)
    history, best = [], -math.inf
    for epoch in range(1, args.epochs + 1):
        epoch_record = {"epoch": epoch}
        for split, loader in loaders.items():
            model.train(split == "train")
            total_loss, total_weight = 0.0, 0.0
            confusion = np.zeros((4, 4), dtype=np.int64)
            with torch.set_grad_enabled(split == "train"):
                for images, targets in loader:
                    images, targets = images.to(device), targets.to(device)
                    logits = model(images)
                    valid = targets != IGNORE
                    batch_weight = loss_function.weight[targets[valid]].sum()
                    if batch_weight.item() > 0:
                        loss = loss_function(logits, targets)
                        if not torch.isfinite(loss):
                            raise ValueError("Training produced a nonfinite loss; inspect inputs/settings.")
                        if split == "train":
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()
                        total_loss += loss.item() * batch_weight.item()
                        total_weight += batch_weight.item()
                    encoded = 4 * targets[valid] + logits.argmax(1)[valid]
                    confusion += torch.bincount(encoded, minlength=16).reshape(4, 4).cpu().numpy()
            if not total_weight:
                raise ValueError(f"{split} has no supervised pixels represented in training classes.")
            epoch_record[split] = {"loss": total_loss / total_weight, **metrics_from_confusion(confusion)}
        history.append(epoch_record)
        score = epoch_record["val"]["foreground_miou"]
        if score > best:
            best = score
            torch.save({"config": config, "epoch": epoch, "val_metrics": epoch_record["val"],
                        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()}},
                       output / "best.pt")
        write_json(output / "history.json", history)
        print(f"Epoch {epoch}/{args.epochs}: train loss {epoch_record['train']['loss']:.4f}, "
              f"val loss {epoch_record['val']['loss']:.4f}, foreground mIoU "
              f"{epoch_record['val']['foreground_miou']}", flush=True)
    print(f"Training complete: {output / 'best.pt'}", flush=True)
    return output


# Prediction: restore original dimensions and color the predicted regions.
def predict(args):
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise ValueError("Checkpoint must contain a model state dictionary and config.")
    config = checkpoint.get("config", {})
    trained_ids = config.get("trained_class_ids")
    if (config.get("format_version") != 1 or config.get("architecture") != "compact_unet_from_scratch"
            or config.get("classes") != CLASSES or not isinstance(config.get("size"), int)
            or config["size"] < 32 or not isinstance(trained_ids, list) or not trained_ids
            or any(type(class_id) is not int or class_id not in range(4) for class_id in trained_ids)):
        raise ValueError("Checkpoint has an incompatible architecture, class palette or input size.")
    unsupported_ids = sorted(set(range(4)) - set(trained_ids))
    model = build_model(config.get("base_channels")).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    source = Path(args.input).resolve()
    files = sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in EXTENSIONS) if source.is_dir() else [source]
    if not files:
        raise ValueError("Input contains no supported images.")
    for path in files:
        read_rgb(path)
    output = prepare_output(args.output, [source, Path(args.checkpoint).resolve()])
    manifest = {"completed": False, "checkpoint": str(Path(args.checkpoint).resolve()),
                "input": str(source), "classes": CLASSES, "unknown_id": IGNORE,
                "trained_class_ids": trained_ids, "unsupported_class_ids": unsupported_ids,
                "confidence_threshold": args.confidence_threshold,
                "confidence_note": "Maximum softmax score is not calibrated probability of correctness.",
                "images": []}
    write_json(output / "manifest.json", manifest)
    palette = np.asarray([item["color"] for item in CLASSES], dtype=np.float32)
    for index, path in enumerate(files):
        rgb = read_rgb(path)
        image, _, metadata = letterbox(rgb, config["size"])
        with torch.inference_mode():
            logits = model(torch.from_numpy(image).unsqueeze(0).to(device))[0]
            probabilities = restore_logits(logits, metadata).softmax(0)
            confidence, labels = probabilities.max(0)
        labels = labels.cpu().numpy().astype(np.uint8)
        confidence = confidence.cpu().numpy().astype(np.float32)
        gray = rgb.astype(np.float32) @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
        colored = np.rint(palette[labels] * (0.25 + 0.75 * gray[..., None] / 255.0)).astype(np.uint8)
        colored[labels == 0] = 255
        unsupported = np.isin(labels, unsupported_ids)
        unknown = (confidence < args.confidence_threshold) | unsupported
        labels[unknown] = IGNORE
        colored[unknown] = np.rint(gray[unknown, None]).astype(np.uint8)
        relative = path.relative_to(source) if source.is_dir() else Path(path.name)
        names = {kind: relative.as_posix() + suffix for kind, suffix in
                 (("mask", "_classes.png"), ("color", "_color.png"), ("confidence", "_confidence.npz"))}
        (output / names["mask"]).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(labels).save(output / names["mask"])
        Image.fromarray(colored).save(output / names["color"])
        np.savez_compressed(output / names["confidence"], confidence=confidence)
        manifest["images"].append({"source": str(path), "size_wh": [rgb.shape[1], rgb.shape[0]],
                                   "unknown_fraction": float(unknown.mean()),
                                   "unsupported_fraction": float(unsupported.mean()), "outputs": names})
        write_json(output / "manifest.json", manifest)
        print(f"[{index + 1}/{len(files)}] {relative}", flush=True)
    manifest["completed"] = True
    write_json(output / "manifest.json", manifest)
    print(f"Prediction complete: {output}", flush=True)
    return output


def positive_integer(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


# Arguments received from the shared run.py entry point.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate_parser = commands.add_parser("validate", help="Check reviewed image/mask pairs and split isolation")
    validate_parser.add_argument("--manifest", type=Path, required=True)
    validate_parser.add_argument("--require-training", action="store_true")
    train_parser = commands.add_parser("train", help="Train a new model from reviewed material masks")
    train_parser.add_argument("--manifest", type=Path, required=True)
    for name, default in (("epochs", 30), ("size", 256), ("batch-size", 2), ("base-channels", 16)):
        train_parser.add_argument("--" + name, type=positive_integer, default=default)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--augment", action="store_true", help="Use joint random horizontal/vertical flips")
    predict_parser = commands.add_parser("predict", help="Colorize image regions using a trained checkpoint")
    predict_parser.add_argument("--checkpoint", type=Path, required=True)
    predict_parser.add_argument("--input", type=Path, required=True)
    predict_parser.add_argument("--confidence-threshold", type=float, default=0.6)
    for command in (train_parser, predict_parser):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            print(json.dumps(validate_manifest(args.manifest, args.require_training), indent=2))
        elif args.command == "train":
            if args.size < 32 or not 0 <= args.seed < 2 ** 32:
                raise ValueError("Training --size must be at least 32; --seed must be in [0, 2**32).")
            train(args)
        else:
            if not math.isfinite(args.confidence_threshold) or not 0 <= args.confidence_threshold <= 1:
                raise ValueError("--confidence-threshold must be in [0,1].")
            predict(args)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0
