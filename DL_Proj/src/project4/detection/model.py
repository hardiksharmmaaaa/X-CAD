"""Torchvision Faster R-CNN wrapper for the single-class threat detector.

The detector is a stock ``fasterrcnn_resnet50_fpn`` with a fresh box predictor
sized to the single foreground class.  Training follows the standard torchvision
detection loop (SGD + step decay, AMP guarded by CUDA availability).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from ..utils.io import ensure_dir
from ..utils.logging import get_logger

LOGGER = get_logger("detection")


def _build_rcnn(*, weights, num_classes: int, min_size: int, max_size: int):
    model = fasterrcnn_resnet50_fpn(weights=weights, min_size=min_size, max_size=max_size)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def build_detector(
    *,
    num_classes: int = 2,
    pretrained: bool = True,
    min_size: int = 512,
    max_size: int = 512,
    device: str = "cuda",
):
    """Build a Faster R-CNN R50-FPN detector with a fresh single-class head.

    Offline safety: if the pretrained backbone cannot be downloaded the model is
    rebuilt from random weights and a warning is logged instead of crashing.
    """

    if pretrained:
        try:
            model = _build_rcnn(
                weights="DEFAULT", num_classes=num_classes, min_size=min_size, max_size=max_size
            )
        except Exception as exc:  # noqa: BLE001 - any download/IO failure must not crash
            LOGGER.warning(
                "Could not load pretrained detector weights (%s); "
                "falling back to randomly initialised backbone.",
                exc,
            )
            model = _build_rcnn(
                weights=None, num_classes=num_classes, min_size=min_size, max_size=max_size
            )
    else:
        model = _build_rcnn(
            weights=None, num_classes=num_classes, min_size=min_size, max_size=max_size
        )
    return model.to(device)


def _move_targets(targets, device):
    return [
        {
            key: (value.to(device) if torch.is_tensor(value) else value)
            for key, value in target.items()
        }
        for target in targets
    ]


def _detection_loss(model, images, targets) -> float | None:
    """Sum of the detector losses; returns ``None`` if the batch is degenerated."""

    loss_dict = model(images, targets)
    if not loss_dict:
        return None
    total = sum(loss_dict.values())
    if not torch.isfinite(total):
        return None
    return total


def train_detector(
    model,
    train_records,
    val_records,
    *,
    output_dir,
    device: str = "cuda",
    epochs: int = 30,
    batch_size: int = 4,
    lr: float = 0.005,
    momentum: float = 0.9,
    weight_decay: float = 0.0005,
    size: int = 512,
    max_images: int = 0,
    log_every: int = 20,
) -> dict:
    """Train the detector and save ``last.pt`` / ``best.pt`` (by validation loss).

    Returns a history dict with per-epoch ``train_loss`` and ``val_loss``.
    """

    from .dataset import DetectionDataset, detection_collate

    output_dir = ensure_dir(output_dir)
    train_records = list(train_records)
    val_records = list(val_records)
    if max_images > 0:
        train_records = train_records[:max_images]
        val_records = val_records[:max_images]

    train_dataset = DetectionDataset(train_records, size=size, train=True)
    val_dataset = DetectionDataset(val_records, size=size, train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=detection_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate,
    )

    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, epochs // 3), gamma=0.1
    )

    use_amp = device.type == "cuda" and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"epochs": [], "train_loss": [], "val_loss": []}
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for step, (images, targets) in enumerate(train_loader, start=1):
            images = [image.to(device) for image in images]
            targets = _move_targets(targets, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = _detection_loss(model, images, targets)
            if loss is None:
                continue
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            seen += 1
            if log_every > 0 and step % log_every == 0:
                LOGGER.info("epoch %d step %d train_loss=%.4f", epoch, step, running / max(seen, 1))
        scheduler.step()

        train_loss = running / seen if seen else float("nan")
        val_loss = _validation_loss(model, val_loader, device, use_amp)
        if not np.isfinite(val_loss):
            val_loss = train_loss

        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        LOGGER.info("epoch %d: train=%.4f val=%.4f", epoch, train_loss, val_loss)

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "history": copy.deepcopy(history),
            "num_classes": int(num_classes_of(model)),
            "size": int(size),
        }
        torch.save(checkpoint, Path(output_dir) / "last.pt")
        if val_loss <= best_loss:
            best_loss = val_loss
            torch.save(checkpoint, Path(output_dir) / "best.pt")

    return history


def _validation_loss(model, loader, device, use_amp: bool) -> float:
    """Detector losses are only produced in train mode, so keep the model as-is."""

    model.train()
    total = 0.0
    seen = 0
    with torch.no_grad():
        for images, targets in loader:
            images = [image.to(device) for image in images]
            targets = _move_targets(targets, device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = _detection_loss(model, images, targets)
            if loss is None:
                continue
            total += float(loss.detach())
            seen += 1
    return total / seen if seen else float("nan")


def num_classes_of(model) -> int:
    """Return the detector's number of classes (including background)."""

    return int(model.roi_heads.box_predictor.cls_score.out_features)


def load_detector(path, *, num_classes: int = 2, device: str = "cuda"):
    """Load a detector checkpoint saved by :func:`train_detector`."""

    model = build_detector(num_classes=num_classes, pretrained=False, device=device)
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except Exception:  # noqa: BLE001 - older/other checkpoints may need full pickle
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model.eval()
    return model


def predict(
    model,
    image_tensor,
    *,
    score_threshold: float = 0.05,
    device: str = "cuda",
) -> dict:
    """Run the detector on one ``(3, H, W)`` tensor and return numpy arrays."""

    model.eval()
    with torch.no_grad():
        outputs = model([image_tensor.to(device)])
    output = outputs[0]
    boxes = output["boxes"].detach().cpu().numpy()
    scores = output["scores"].detach().cpu().numpy()
    labels = output["labels"].detach().cpu().numpy()
    keep = scores >= score_threshold
    return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}
