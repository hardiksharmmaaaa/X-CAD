"""Phase 5 -- run a frozen checkpoint over held-out source projections."""

from __future__ import annotations

from _common import base_parser, get_config, work_dir


def main() -> int:
    parser = base_parser("Generate colourised images from a trained checkpoint.")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--checkpoint", default=None, help="explicit .pt path")
    parser.add_argument("--checkpoint-kind", default=None, choices=["best", "last"])
    parser.add_argument("--split", default=None, help="defaults to generate.split (test)")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = get_config(args)

    import numpy as np
    import torch

    from project4.data.dataset import to_tensor
    from project4.data.manifests import load_manifest, make_record, save_manifest, subset
    from project4.models import build_model
    from project4.utils.io import load_image, save_image
    from project4.utils.logging import get_logger

    logger = get_logger("generate")
    work = work_dir(cfg)
    manifest_path = args.manifest or str(work / "manifests" / "all.json")
    records = load_manifest(manifest_path)

    split = args.split or str(cfg.get_path("generate.split", "test"))
    if split == "all":
        selection = subset(records, domain="source")
    else:
        selection = subset(records, domain="source", split=split)
        if not selection:
            logger.warning("no source records for split %r; using all source records", split)
            selection = subset(records, domain="source")
    max_images = int(cfg.get_path("generate.max_images", 0))
    if max_images:
        selection = selection[:max_images]
    if not selection:
        logger.error("no source records to generate from")
        return 1

    device = cfg.get_path("project.device", "cuda")
    if not torch.cuda.is_available() and str(device).startswith("cuda"):
        device = "cpu"
    model = build_model(cfg, device=device).to(device)

    model_name = str(cfg.get_path("model.name", "cut"))
    checkpoint = args.checkpoint
    if not checkpoint:
        kind = args.checkpoint_kind or str(cfg.get_path("generate.checkpoint", "best"))
        checkpoint = str(work / "checkpoints" / model_name / f"{kind}.pt")
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if payload.get("name") and payload["name"] != model.name:
        logger.warning("checkpoint is %s but model is %s", payload["name"], model.name)
    model.load_checkpoint(payload, load_optimizers=False)
    model.eval()
    logger.info("loaded %s (epoch %s) from %s", payload.get("name"), payload.get("epoch"), checkpoint)

    out = work_dir(cfg, "generated", model_name)
    (out / "images").mkdir(exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    size = int(cfg.get_path("model.size", 256))

    generated: list[dict] = []
    with torch.no_grad():
        for record in selection:
            gray = load_image(record["path"], mode="L")
            tensor = to_tensor(gray, channels=1).unsqueeze(0).to(device)
            fake = model.translate(tensor)[0]
            rgb = fake.detach().float().cpu().numpy().transpose(1, 2, 0)
            rgb = np.clip((rgb + 1.0) * 127.5, 0, 255).astype(np.uint8)
            record_id = record["id"]
            image_path = out / "images" / f"{record_id}.png"
            save_image(rgb, image_path)
            mask_path = None
            if record.get("mask_path"):
                from project4.utils.io import ensure_dir

                mask = load_image(record["mask_path"], mode="L")
                mask_path = str(out / "masks" / f"{record_id}.png")
                ensure_dir(out / "masks")
                save_image(mask, mask_path)
            generated.append(
                make_record(
                    record_id=record_id,
                    domain="generated",
                    path=str(image_path),
                    mask_path=mask_path,
                    group_id=record["group_id"],
                    split=record["split"],
                    kind="generated",
                    source_id=record_id,
                    source_path=record["path"],
                )
            )

    save_manifest(generated, out / "manifest.json")
    logger.info("generated %d image(s) -> %s", len(generated), out / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
