"""Phase 2b -- build the TARGET domain: real scanner X-ray instances + alpha."""

from __future__ import annotations

import re

from _common import base_parser, get_config, work_dir


def main() -> int:
    parser = base_parser("Extract isolated threat instances from real X-ray images.")
    parser.add_argument("--limit-per-folder", type=int, default=0)
    args = parser.parse_args()
    cfg = get_config(args)

    from project4.data.crops import square_pad, tight_bbox
    from project4.data.manifests import make_record, save_manifest
    from project4.data.xray import load_target_instance
    from project4.utils.io import list_images, save_image
    from project4.utils.logging import get_logger

    logger = get_logger("build_target")
    out = work_dir(cfg, "target")
    (out / "images").mkdir(exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)

    size = int(cfg.get_path("target.crop_size", 256))
    margin = float(cfg.get_path("target.margin_frac", 0.12))
    tolerance = float(cfg.get_path("target.background_tolerance", 30.0))
    min_area = float(cfg.get_path("target.min_area_frac", 0.005))
    use_masks = bool(cfg.get_path("target.use_provided_masks", True))
    mask_dirs = [str(folder) for folder in cfg.paths.get("target_masks", [])]

    def find_mask(stem: str) -> str | None:
        if not use_masks:
            return None
        from pathlib import Path

        for folder in mask_dirs:
            for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
                candidate = Path(folder) / f"{stem}{ext}"
                if candidate.exists():
                    return str(candidate)
        return None

    def group_of(name: str) -> str:
        match = re.match(r"^(\d{8})", name)
        return f"target:{match.group(1) if match else name}"

    records: list[dict] = []
    for folder in cfg.paths.target_xray:
        images = list_images(folder)
        if args.limit_per_folder:
            images = images[: args.limit_per_folder]
        if not images:
            logger.warning("no images in %s", folder)
            continue
        kept = 0
        for image_path in images:
            stem = image_path.stem
            try:
                rgb, alpha = load_target_instance(
                    image_path,
                    mask_path=find_mask(stem),
                    tolerance=tolerance,
                    min_area_frac=min_area,
                )
                frac = float((alpha > 0).mean())
                if frac < min_area:
                    logger.warning("%s: alpha too small (%.4f); skipping", stem, frac)
                    continue
                bbox = tight_bbox(alpha, margin_frac=margin)
                crop, crop_mask, meta = square_pad(
                    rgb, alpha, size=size, margin_frac=margin, fill_image=255, bbox=bbox
                )
                record_id = f"tgt_{re.sub(r'[^0-9A-Za-z]+', '_', stem)}"
                image_out = out / "images" / f"{record_id}.png"
                mask_out = out / "masks" / f"{record_id}.png"
                save_image(crop, image_out)
                save_image(crop_mask if crop_mask is not None else alpha, mask_out)
                records.append(
                    make_record(
                        record_id=record_id,
                        domain="target",
                        path=str(image_out),
                        mask_path=str(mask_out),
                        group_id=group_of(stem),
                        kind="xray_instance",
                        source_path=str(image_path),
                        mask_fraction=round(frac, 4),
                        used_mask=find_mask(stem) is not None,
                        bbox=meta["bbox_xyxy"],
                    )
                )
                kept += 1
            except Exception as exc:
                logger.warning("failed on %s: %s", image_path.name, exc)
        logger.info("%s: kept %d/%d", folder, kept, len(images))

    save_manifest(records, out / "manifest.json")
    logger.info("wrote %d target records -> %s", len(records), out / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
