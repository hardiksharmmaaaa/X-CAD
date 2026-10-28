"""Phase 7 -- train/evaluate the downstream detector (D0 real-only vs D1 real+synthetic)."""

from __future__ import annotations

from pathlib import Path

from _common import base_parser, get_config, work_dir


def _real_detection_records(records, split, boxes_from_mask, load_image):
    out = []
    for record in records:
        if record.get("split") != split:
            continue
        boxes = record.get("boxes")
        if not boxes and record.get("mask_path"):
            mask = load_image(record["mask_path"], mode="L")
            boxes = boxes_from_mask(mask)
        if not boxes:
            continue
        out.append(
            {
                "id": record["id"],
                "path": record["path"],
                "boxes": boxes,
                "labels": [1] * len(boxes),
                "group_id": record.get("group_id", record["id"]),
                "split": split,
            }
        )
    return out


def main() -> int:
    parser = base_parser("Train a detector on real data only vs real + synthetic.")
    parser.add_argument("--manifest", default=None, help="combined manifest (default work/manifests/all.json)")
    parser.add_argument("--composed", default=None, help="composed synthetic manifest (default work/composed/detection_manifest.json)")
    parser.add_argument("--output", default=None)
    parser.add_argument("--ratios", nargs="*", type=float, default=None,
                        help="synthetic:real ratios to sweep, e.g. 0.0 0.5")
    args = parser.parse_args()
    cfg = get_config(args)

    import torch

    from project4.data.manifests import load_manifest
    from project4.detection.dataset import boxes_from_mask
    from project4.detection.evaluate import evaluate_detector
    from project4.detection.model import build_detector, train_detector
    from project4.utils.io import load_image, save_json
    from project4.utils.logging import get_logger

    logger = get_logger("detector")
    work = work_dir(cfg)
    manifest_path = args.manifest or str(work / "manifests" / "all.json")
    records = load_manifest(manifest_path)
    target = [r for r in records if r["domain"] == "target"]

    real_test = _real_detection_records(target, "test", boxes_from_mask, load_image)
    real_val = _real_detection_records(target, "val", boxes_from_mask, load_image)
    real_train = _real_detection_records(target, "train", boxes_from_mask, load_image)
    if not real_val:
        real_val = real_test
    if not real_test:
        logger.error("no real detection test records; run the target builder first")
        return 1

    composed_path = args.composed or str(work / "composed" / "detection_manifest.json")
    synthetic_train: list[dict] = []
    if Path(composed_path).exists():
        synthetic = load_manifest(composed_path)
        synthetic_train = [r for r in synthetic if r.get("split") == "train" and r.get("boxes")]
        logger.info("synthetic train images: %d", len(synthetic_train))
    else:
        logger.warning("no composed synthetic manifest at %s; D1 will equal D0", composed_path)

    device = cfg.get_path("project.device", "cuda")
    if not torch.cuda.is_available() and str(device).startswith("cuda"):
        device = "cpu"
    out_root = Path(args.output or (work / "detections"))
    out_root.mkdir(parents=True, exist_ok=True)

    ratios = args.ratios or list(cfg.get_path("detection.synthetic_ratios", [0.0, 0.5]))
    results = {}
    for ratio in ratios:
        tag = f"D_{int(round(ratio * 100)):03d}"
        added = 0
        train_records = list(real_train)
        if ratio > 0 and synthetic_train:
            target_extra = int(round(ratio * len(real_train)))
            import random

            rng = random.Random(int(cfg.get_path("project.seed", 42)))
            chosen = rng.sample(synthetic_train, min(target_extra, len(synthetic_train)))
            train_records += chosen
            added = len(chosen)
        logger.info("[%s] training with %d real + %d synthetic", tag, len(real_train), added)

        model = build_detector(
            num_classes=2,
            pretrained=bool(cfg.get_path("detection.pretrained", True)),
            min_size=int(cfg.get_path("detection.min_size", 512)),
            device=device,
        ).to(device)
        train_detector(
            model,
            train_records,
            real_val,
            output_dir=str(out_root / tag),
            device=device,
            epochs=int(cfg.get_path("detection.epochs", 30)),
            batch_size=int(cfg.get_path("detection.images_per_batch", 4)),
            lr=float(cfg.get_path("detection.lr", 0.005)),
            momentum=float(cfg.get_path("detection.momentum", 0.9)),
            weight_decay=float(cfg.get_path("detection.weight_decay", 0.0005)),
            size=int(cfg.get_path("detection.size", 512)),
            max_images=int(cfg.get_path("detection.max_images", 0)),
        )
        metrics = evaluate_detector(
            model,
            real_test,
            size=int(cfg.get_path("detection.size", 512)),
            device=device,
            score_threshold=float(cfg.get_path("detection.score_threshold", 0.05)),
            iou_thresholds=tuple(cfg.get_path("detection.iou_thresholds", [0.5, 0.75])),
        )
        metrics["synthetic_ratio"] = ratio
        metrics["n_train_real"] = len(real_train)
        metrics["n_train_synthetic"] = added
        results[tag] = metrics
        logger.info("[%s] %s", tag, {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})

    save_json(results, out_root / "detector_results.json")
    logger.info("wrote %s", out_root / "detector_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
