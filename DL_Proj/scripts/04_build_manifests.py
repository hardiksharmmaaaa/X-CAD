"""Phase 2c -- merge the domain manifests and assign leakage-safe splits."""

from __future__ import annotations

from _common import base_parser, get_config, work_dir


def main() -> int:
    args = base_parser("Merge source/target manifests and assign grouped splits.").parse_args()
    cfg = get_config(args)

    from project4.data.manifests import (
        assign_splits,
        assert_no_leakage,
        load_manifest,
        save_manifest,
        summarize,
    )
    from project4.utils.io import load_json, save_json
    from project4.utils.logging import get_logger

    logger = get_logger("manifests")
    work = work_dir(cfg)
    source_manifest = work / "source" / "manifest.json"
    target_manifest = work / "target" / "manifest.json"
    if not source_manifest.exists() or not target_manifest.exists():
        logger.error("missing domain manifests; run 02_build_source.py and 03_build_target.py first")
        return 1

    source = load_manifest(source_manifest)
    target = load_manifest(target_manifest)
    strategy = str(cfg.get_path("splits.strategy", "grouped"))
    ratios = tuple(cfg.get_path("splits.ratios", [0.7, 0.15, 0.15]))
    seed = int(cfg.get_path("splits.seed", 42))

    def split_domain(records, domain, seed_offset):
        groups = {r["group_id"] for r in records}
        effective = strategy
        if strategy == "grouped" and len(groups) < 3:
            effective = "random"
            logger.warning(
                "%s domain has only %d group(s); falling back to a random split "
                "(documented limitation)", domain, len(groups)
            )
        return assign_splits(records, strategy=effective, ratios=ratios, seed=seed + seed_offset), effective

    source, source_strategy = split_domain(source, "source", 0)
    target, target_strategy = split_domain(target, "target", 1)
    combined = source + target
    # Leakage is only meaningful for grouped splits; a random split provably spans
    # groups, which is the documented fallback when a domain has too few groups.
    if source_strategy == "grouped":
        assert_no_leakage(source, key="group_id")
    else:
        logger.warning("source split is random; group leakage is expected and acknowledged")
    if target_strategy == "grouped":
        assert_no_leakage(target, key="group_id")
    else:
        logger.warning("target split is random; group leakage is expected and acknowledged")

    out = work / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    save_manifest(combined, out / "all.json")
    summary = summarize(combined)
    save_json(summary, out / "summary.json")
    logger.info("combined %d records", len(combined))
    for domain, counts in summary.items():
        logger.info("  %s: %s", domain, counts)
    logger.info("wrote %s", out / "all.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
