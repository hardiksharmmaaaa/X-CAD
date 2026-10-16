"""Phase 8b -- evaluate a trained detector on the real held-out test set."""

from __future__ import annotations

from pathlib import Path

from _common import base_parser, get_config, work_dir


def main() -> int:
    parser = base_parser("Evaluate a detector checkpoint (AP/mAP/precision/recall).")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = get_config(args)

    import torch

    from project4.data.manifests import load_manifest
    from project4.detection.dataset import boxes_from_mask
    from project4.detection.evaluate import evaluate_detector
    from project4.detection.model import load_detector
    from project4.utils.io import load_image, save_json
    from project4.utils.logging import get_logger

    logger = get_logger("eval_detector")
    work = work_dir(cfg)
    records = load_manifest(args.manifest or str(work / "manifests" / "all.json"))
    test = []
    for record in records:
        if record["domain"] != "target" or record.get("split") != "test":
            continue
        boxes = record.get("boxes")
        if not boxes and record.get("mask_path"):
            boxes = boxes_from_mask(load_image(record["mask_path"], mode="L"))
        if boxes:
            test.append({"id": record["id"], "path": record["path"], "boxes": boxes, "labels": [1] * len(boxes)})
    if not test:
        logger.error("no real test records with boxes")
        return 1

    device = cfg.get_path("project.device", "cuda")
    if not torch.cuda.is_available() and str(device).startswith("cuda"):
        device = "cpu"
    model = load_detector(args.checkpoint, num_classes=2, device=device).to(device)
    metrics = evaluate_detector(
        model,
        test,
        size=int(cfg.get_path("detection.size", 512)),
        device=device,
        score_threshold=float(cfg.get_path("detection.score_threshold", 0.05)),
        iou_thresholds=tuple(cfg.get_path("detection.iou_thresholds", [0.5, 0.75])),
    )
    logger.info("%s", metrics)
    out = Path(args.output or (work / "detections" / "eval_report.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(metrics, out)
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
