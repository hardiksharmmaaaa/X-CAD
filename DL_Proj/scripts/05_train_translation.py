"""Phase 4 -- train an unpaired translation model (CycleGAN / CUT / SP-CUT)."""

from __future__ import annotations

from _common import base_parser, get_config, work_dir


def main() -> int:
    parser = base_parser("Train the colourisation model.")
    parser.add_argument("--manifest", default=None, help="defaults to work/manifests/all.json")
    parser.add_argument("--output", default=None, help="defaults to work/checkpoints/<model>")
    parser.add_argument("--epochs", type=int, default=0, help="override train.epochs")
    args = parser.parse_args()
    cfg = get_config(args)

    from project4.training.translation import train_translation

    work = work_dir(cfg)
    manifest = args.manifest or str(work / "manifests" / "all.json")
    model_name = str(cfg.get_path("model.name", "cut"))
    output = args.output or str(work / "checkpoints" / model_name)

    result = train_translation(
        cfg, manifest, output, max_epochs=(args.epochs or None)
    )
    print(f"trained {result['model']} -> {result['output_dir']} (best score {result['best_score']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
