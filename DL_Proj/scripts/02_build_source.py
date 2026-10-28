"""Phase 2a -- build the SOURCE domain: CT volumes -> grayscale projection crops."""

from __future__ import annotations

import numpy as np

from _common import base_parser, get_config, work_dir


def main() -> int:
    parser = base_parser("Project CT volumes into grayscale projection crops.")
    parser.add_argument("--limit", type=int, default=0, help="max volumes to process (0 = all)")
    parser.add_argument("--min-foreground", type=float, default=0.0005)
    args = parser.parse_args()
    cfg = get_config(args)

    from project4.data.ct import discover_volumes, load_volume_array
    from project4.data.manifests import make_record, save_manifest
    from project4.data.projections import project_volume
    from project4.utils.io import save_image
    from project4.utils.logging import get_logger

    logger = get_logger("build_source")
    out = work_dir(cfg, "source")
    (out / "images").mkdir(exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)

    specs = discover_volumes(cfg.paths.source_volumes)
    if args.limit:
        specs = specs[: args.limit]
    if not specs:
        logger.error("no source volumes found; check paths.source_volumes")
        return 1

    views = int(cfg.get_path("source.views", 24))
    records: list[dict] = []
    for spec in specs:
        try:
            array = load_volume_array(spec.path)
            sample = array[::4, ::4, ::4].ravel()
            signal = float(np.percentile(sample, 99.9) - np.median(sample))
            if signal < 1e-3:
                logger.warning("skipping %s: no signal (p99.9-median=%.5f)", spec.object_id, signal)
                continue
            crops = project_volume(
                spec,
                views=views,
                method=str(cfg.get_path("source.method", "line_integral")),
                intensity_kind=str(cfg.get_path("source.intensity_kind", "arbitrary")),
                isotropic_spacing_mm=float(cfg.get_path("source.isotropic_spacing_mm", 2.0)),
                mask_rel_eps=float(cfg.get_path("source.mask_rel_eps", 0.10)),
                crop_size=int(cfg.get_path("source.crop_size", 256)),
                margin_frac=float(cfg.get_path("source.margin_frac", 0.12)),
            )
            kept = 0
            for crop in crops:
                frac = float((crop.mask > 0).mean())
                if frac < args.min_foreground:
                    continue
                record_id = f"src_{spec.object_id}_v{crop.view_index:03d}"
                image_path = out / "images" / f"{record_id}.png"
                mask_path = out / "masks" / f"{record_id}.png"
                save_image(crop.image_gray, image_path)
                save_image(crop.mask, mask_path)
                records.append(
                    make_record(
                        record_id=record_id,
                        domain="source",
                        path=str(image_path),
                        mask_path=str(mask_path),
                        group_id=f"source:{spec.object_id}",
                        kind="ct_projection",
                        object_id=spec.object_id,
                        view_index=int(crop.view_index),
                        yaw_deg=float(crop.yaw_deg),
                        source_path=spec.path,
                        mask_fraction=round(frac, 4),
                    )
                )
                kept += 1
            logger.info("%s: kept %d/%d views", spec.object_id, kept, len(crops))
        except Exception as exc:  # keep going: one bad volume must not kill the run
            logger.warning("failed on %s: %s", spec.path, exc)

    save_manifest(records, out / "manifest.json")
    logger.info("wrote %d source records -> %s", len(records), out / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
