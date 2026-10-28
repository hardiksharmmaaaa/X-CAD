"""Phase 8a -- appearance evaluation: FID/KID, colour distributions, structure."""

from __future__ import annotations

from _common import base_parser, get_config, work_dir


def main() -> int:
    parser = base_parser("Evaluate appearance of generated vs real target images.")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--generated", default=None, help="generated manifest")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-kid", action="store_true")
    args = parser.parse_args()
    cfg = get_config(args)

    from project4.data.manifests import load_manifest
    from project4.evaluation.appearance import evaluate_appearance
    from project4.evaluation.color import colour_report
    from project4.evaluation.structure import structure_report
    from project4.utils.io import load_image, save_json
    from project4.utils.logging import get_logger
    from project4.utils.viz import save_grid

    logger = get_logger("eval_appearance")
    work = work_dir(cfg)
    records = load_manifest(args.manifest or str(work / "manifests" / "all.json"))
    model_name = str(cfg.get_path("model.name", "cut"))
    generated = load_manifest(
        args.generated or str(work / "generated" / model_name / "manifest.json")
    )

    gen_split = [r for r in generated if r.get("split") == args.split] or generated
    real_split = [r for r in records if r["domain"] == "target" and r.get("split") == args.split]
    if not real_split:
        real_split = [r for r in records if r["domain"] == "target"]
    if not gen_split or not real_split:
        logger.error("need generated (%d) and real target (%d) records", len(gen_split), len(real_split))
        return 1

    device = cfg.get_path("project.device", "cuda")
    appearance = evaluate_appearance(
        [r["path"] for r in real_split],
        [r["path"] for r in gen_split],
        name=str(cfg.get_path("evaluation.fid_feature", "inception")),
        device=device,
        batch_size=int(cfg.get_path("evaluation.fid_batch", 32)),
        dims=int(cfg.get_path("evaluation.fid_dims", 2048)),
        compute_kid=not args.no_kid,
    )
    logger.info("FID=%.4f KID=%.5f", appearance["fid"], appearance.get("kid_mean", float("nan")))

    real_images = [load_image(r["path"], mode="RGB") for r in real_split]
    gen_images = [load_image(r["path"], mode="RGB") for r in gen_split]
    colour = colour_report(
        real_images, gen_images, bins=int(cfg.get_path("evaluation.color_bins", 64))
    )

    sources = [load_image(r["source_path"], mode="L") for r in gen_split if r.get("source_path")]
    gens = [load_image(r["path"], mode="RGB") for r in gen_split if r.get("source_path")]
    structure = structure_report(sources, gens) if sources else {}

    report = {"appearance": appearance, "colour": colour, "structure": structure,
              "n_real": len(real_split), "n_generated": len(gen_split), "split": args.split}
    out = work_dir(cfg, "reports")
    save_json(report, out / "appearance_report.json")

    tiles, labels = [], []
    for record, gen in list(zip(gen_split, gen_images))[:4]:
        if record.get("source_path"):
            tiles.append(load_image(record["source_path"], mode="L"))
            labels.append("source")
        tiles.append(gen)
        labels.append("generated")
    if real_images:
        tiles.append(real_images[0])
        labels.append("real target")
    save_grid(tiles, out / "appearance_grid.png", labels=labels, cols=3,
              cell=int(cfg.get_path("model.size", 256)), title="source / generated / real")
    logger.info("wrote %s", out / "appearance_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
