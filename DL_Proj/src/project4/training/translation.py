"""Training loop for the unpaired translation models (CycleGAN / CUT / SP-CUT)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import UnpairedTranslationDataset, unpaired_collate
from ..data.manifests import load_manifest, subset
from ..seeding import seed_everything
from ..utils.io import ensure_dir, save_json
from ..utils.logging import get_logger
from ..utils.viz import save_grid

LOGGER = get_logger("train")


def _gradient_magnitude(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    gx = np.zeros_like(image)
    gy = np.zeros_like(image)
    gx[:, :-1] = image[:, 1:] - image[:, :-1]
    gy[:-1, :] = image[1:, :] - image[:-1, :]
    return np.sqrt(gx * gx + gy * gy + 1e-6)


def gradient_correlation(source_gray: np.ndarray, generated_rgb: np.ndarray) -> float:
    """Pearson correlation between source edges and generated-image luminance edges."""
    from ..utils.color import luminance

    luminance_map = luminance(generated_rgb.astype(np.float32) / 255.0)
    a = _gradient_magnitude(source_gray).ravel()
    b = _gradient_magnitude(luminance_map * 255.0).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 1e-8 else 0.0


def _tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    array = tensor.detach().float().cpu().numpy()
    if array.ndim == 4:
        array = array[0]
    array = np.transpose(array, (1, 2, 0))
    array = (array + 1.0) * 127.5
    return np.clip(array, 0, 255).astype(np.uint8)


@torch.no_grad()
def generate(model, sources, *, size, device, max_images=64):
    """Generate a colour image for each source tensor; returns uint8 arrays."""
    model.eval()
    outputs = []
    for index in range(0, len(sources), 4):
        batch = sources[index : index + 4].to(device)
        fake = model.translate(batch)
        for item in range(fake.shape[0]):
            outputs.append(_tensor_to_uint8(fake[item : item + 1]))
    model.train()
    return outputs


def build_loaders(cfg, records, *, train=True):
    size = int(cfg.get_path("model.size", 256))
    source = subset(records, domain="source", split="train" if train else "val")
    target = subset(records, domain="target", split="train" if train else "val")
    if not source or not target:
        raise ValueError(
            f"translation {'train' if train else 'val'} split needs both a source and a "
            f"target domain (got source={len(source)}, target={len(target)})"
        )
    dataset = UnpairedTranslationDataset(
        source, target, size=size, augment=train, seed=int(cfg.get_path("project.seed", 42))
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(cfg.get_path("train.batch_size", 1)),
        shuffle=train,
        num_workers=int(cfg.get_path("train.num_workers", 0)),
        collate_fn=unpaired_collate,
        drop_last=False,
    )
    return loader, source, target


def _validation(model, val_source_paths, val_target_paths, *, size, device):
    from ..utils.io import load_image

    model.eval()
    score_sum = 0.0
    count = 0
    generated = []
    sources = []
    with torch.no_grad():
        for record in val_source_paths:
            gray = load_image(record["path"], mode="L")
            tensor = (
                torch.from_numpy(np.ascontiguousarray(gray))
                .float()
                .div(127.5)
                .sub(1.0)
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device)
            )
            fake = _tensor_to_uint8(model.translate(tensor))
            score_sum += gradient_correlation(gray, fake)
            count += 1
            generated.append(fake)
            sources.append(gray)
    model.train()
    structure = score_sum / max(1, count)

    colour_term = 0.0
    try:
        from ..evaluation.color import colour_report

        if val_target_paths:
            targets = [load_image(r["path"], mode="RGB") for r in val_target_paths]
            report = colour_report(targets, generated, bins=32)
            colour_term = -float(report.get("lab_mean_delta", 0.0))
    except Exception:  # evaluation package optional at train time
        colour_term = 0.0

    composite = structure + 0.05 * colour_term
    return {"structure": float(structure), "colour_term": float(colour_term), "score": float(composite)}


def train_translation(cfg, manifest_path, output_dir, *, max_epochs=None):
    """Train one translation model and write ``last.pt`` / ``best.pt`` checkpoints."""
    from ..models import build_model

    seed = int(cfg.get_path("project.seed", 42))
    seed_everything(seed)
    device = cfg.get_path("project.device", "cuda")
    if not torch.cuda.is_available() and str(device).startswith("cuda"):
        LOGGER.warning("CUDA unavailable; falling back to CPU")
        device = "cpu"

    records = load_manifest(manifest_path)
    if int(cfg.get_path("train.max_train_images", 0)) > 0:
        limit = int(cfg.get_path("train.max_train_images"))
        records = subset(records, split="train")[: limit * 2] + [
            r for r in records if r["split"] != "train"
        ]
    train_loader, train_source, train_target = build_loaders(cfg, records, train=True)
    try:
        _, val_source, val_target = build_loaders(cfg, records, train=False)
    except ValueError:
        LOGGER.warning("no validation split found; reusing training records for validation")
        val_source, val_target = train_source[: min(8, len(train_source))], train_target[: min(16, len(train_target))]

    model = build_model(cfg, device=device).to(device)
    model.train()
    LOGGER.info("model=%s device=%s params=%d", model.name, device, sum(p.numel() for p in model.parameters()))

    epochs = int(max_epochs or cfg.get_path("train.epochs", 60))
    decay_epoch = int(cfg.get_path("train.decay_epoch", epochs // 2))
    amp = bool(cfg.get_path("train.amp", True)) and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if amp else None

    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: 1.0
            - max(0, epoch - decay_epoch) / float(max(1, epochs - decay_epoch)),
        )
        for optimizer in model.optimizers()
    ]

    out = ensure_dir(output_dir)
    samples_dir = ensure_dir(Path(out) / "samples")
    history: list[dict] = []
    best_score = -1e9
    max_steps = int(cfg.get_path("train.max_steps_per_epoch", 0))
    sample_every = int(cfg.get_path("train.sample_every", 5))
    val_every = int(cfg.get_path("train.val_every", 5))
    size = int(cfg.get_path("model.size", 256))

    for epoch in range(epochs):
        epoch_start = time.time()
        totals: dict[str, float] = {}
        steps = 0
        for step, batch in enumerate(train_loader):
            if max_steps and step >= max_steps:
                break
            losses = model.train_step(batch, scaler=scaler, amp=amp)
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value
            steps += 1
        for scheduler in schedulers:
            scheduler.step()
        averaged = {key: value / max(1, steps) for key, value in totals.items()}
        entry = {"epoch": epoch, "steps": steps, "seconds": round(time.time() - epoch_start, 1), **averaged}
        history.append(entry)
        LOGGER.info("epoch %d/%d %s", epoch + 1, epochs, {k: round(v, 4) for k, v in averaged.items()})

        if sample_every and (epoch % sample_every == 0 or epoch == epochs - 1):
            sample_tensors = torch.stack(
                [
                    torch.from_numpy(np.ascontiguousarray(_load_gray(r["path"], size)))
                    .float()
                    .div(127.5)
                    .sub(1.0)
                    .unsqueeze(0)
                    for r in val_source[:4]
                ]
            )
            fakes = generate(model, sample_tensors, size=size, device=device)
            tiles = []
            labels = []
            for index, fake in enumerate(fakes):
                tiles.append(sample_tensors[index, 0].numpy() * 127.5 + 127.5)
                tiles.append(fake)
                labels += [f"src{index}", f"fake{index}"]
            save_grid(tiles, samples_dir / f"epoch_{epoch:03d}.png", labels=labels, cols=4, cell=size)

        if val_every and (epoch % val_every == 0 or epoch == epochs - 1):
            metrics = _validation(model, val_source, val_target, size=size, device=device)
            entry["val"] = metrics
            LOGGER.info("  val score=%.4f structure=%.4f", metrics["score"], metrics["structure"])
            torch.save({"name": model.name, "epoch": epoch, "model": model.state_dict()}, Path(out) / "last.pt")
            if metrics["score"] > best_score:
                best_score = metrics["score"]
                torch.save(
                    {"name": model.name, "epoch": epoch, "model": model.state_dict(), "val": metrics},
                    Path(out) / "best.pt",
                )
                LOGGER.info("  new best checkpoint (score=%.4f)", best_score)

    torch.save({"name": model.name, "epoch": epochs - 1, "model": model.state_dict()}, Path(out) / "last.pt")
    if best_score < -1e8:
        torch.save({"name": model.name, "epoch": epochs - 1, "model": model.state_dict()}, Path(out) / "best.pt")
    save_json({"history": history, "best_score": best_score}, Path(out) / "history.json")
    return {"history": history, "best_score": best_score, "output_dir": str(out), "model": model.name}


def _load_gray(path, size):
    from ..utils.io import load_image

    image = load_image(path, mode="L")
    if image.shape[0] != size or image.shape[1] != size:
        import cv2

        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image
