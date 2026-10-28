"""Phase 6 -- compose generated threats into detection-ready images."""

from __future__ import annotations

from _common import base_parser, get_config, work_dir


def main() -> int:
    parser = base_parser("Compose generated threats onto benign backgrounds.")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--mode", default=None, choices=["isolated", "scene"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = get_config(args)

    from project4.composition import compose_manifest
    from project4.data.manifests import load_manifest
    from project4.utils.logging import get_logger

    logger = get_logger("compose")
    work = work_dir(cfg)
    manifest_path = args.manifest or str(work / "generated" / str(cfg.get_path("model.name", "cut")) / "manifest.json")
    records = load_manifest(manifest_path)
    if not records:
        logger.error("generated manifest is empty: %s", manifest_path)
        return 1

    out = args.output or str(work / "composed")
    result = compose_manifest(
        records,
        out,
        mode=args.mode or str(cfg.get_path("compose.mode", "scene")),
        background=str(cfg.get_path("compose.background", "procedural")),
        canvas=int(cfg.get_path("compose.canvas", 512)),
        scale_range=tuple(cfg.get_path("compose.scale_range", [0.15, 0.35])),
        count=int(cfg.get_path("compose.count", 0)),
        seed=int(cfg.get_path("project.seed", 42)),
    )
    print(f"composed {result['n']} image(s) -> {result['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
