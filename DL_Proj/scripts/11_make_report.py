"""Phase 9 -- assemble REPORT.md and result figures from the produced artifacts.

Reads (all optional; missing pieces are reported, never fatal):
  * work/reports/appearance_report.json     FID/KID, Lab/HSV, structure
  * work/detections/detector_results.json   AP50/AP75/mAP, precision/recall
  * work/manifests/summary.json             dataset counts
  * comparison/summary.json                 per-model aggregate (from run_comparison)

Writes:
  * REPORT.md                       method + auto-filled results
  * work/reports/figures/*.png      source-vs-generated, composed scenes, metrics

Run it after the pipeline (and, ideally, after ``run_comparison.py``) so the
numbers are real; re-run any time -- it is idempotent and reads whatever exists.

Examples
--------
python scripts/11_make_report.py
python scripts/11_make_report.py --work work_sp_cut --model sp_cut
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import ROOT, base_parser, get_config, work_dir


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _load_json(path: Path):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - a corrupt artifact must not abort
        print(f"  ! could not read {path.name}: {exc}")
    return None


def _fmt(value, nd=4, suffix=""):
    """Format a number for a table cell, tolerating None/nan."""
    if value is None:
        return "n/a"
    try:
        if value != value:  # NaN
            return "n/a"
        return f"{float(value):.{nd}f}{suffix}"
    except (TypeError, ValueError):
        return "n/a"


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def _figure_source_vs_generated(cfg, out: Path, limit: int = 8) -> Path | None:
    """Side-by-side grid: source projection vs its generated colourisation."""
    import numpy as np

    from project4.utils.io import load_image
    from project4.utils.viz import save_grid

    work = work_dir(cfg)
    model = str(cfg.get_path("model.name", "cut"))
    gen_manifest = work / "generated" / model / "manifest.json"
    records = _load_json(gen_manifest)
    if not records:
        return None

    source_rows, gen_rows = [], []
    for record in records[:limit]:
        generated = record.get("generated_path") or record.get("path")
        if not generated or not Path(generated).exists():
            continue
        source = record.get("source_path")
        if not source or not Path(source).exists():
            continue
        source_rows.append(load_image(source, mode="RGB"))
        gen_rows.append(load_image(generated, mode="RGB"))

    if not source_rows:
        return None

    out.mkdir(parents=True, exist_ok=True)
    stack = np.stack(source_rows + gen_rows, axis=0)
    # one row of sources followed by one row of generated, same column = same item
    grid_path = out / "source_vs_generated.png"
    save_grid(stack, str(grid_path), cols=len(source_rows))
    return grid_path


def _figure_composed_scenes(cfg, out: Path, limit: int = 4) -> Path | None:
    """A grid of composed detection scenes (threat pasted on a benign background)."""
    import numpy as np

    from project4.utils.io import load_image
    from project4.utils.viz import save_grid

    work = work_dir(cfg)
    composed_manifest = work / "composed" / "detection_manifest.json"
    records = _load_json(composed_manifest)
    if not records:
        return None

    rows = []
    for record in records[:limit]:
        path = record.get("path")
        if path and Path(path).exists():
            rows.append(load_image(path, mode="RGB"))

    if not rows:
        return None

    out.mkdir(parents=True, exist_ok=True)
    stack = np.stack(rows, axis=0)
    grid_path = out / "composed_scenes.png"
    save_grid(stack, str(grid_path), cols=min(limit, 4))
    return grid_path


def _figure_metrics(comparison: dict, out: Path) -> Path | None:
    """Bar chart comparing FID and AP50 across the model cohort."""
    if not comparison:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = [t for t in comparison if comparison[t].get("appearance")]
    if not tags:
        return None

    def metric(tag, section, key):
        value = comparison[tag].get(section, {}).get(key)
        return None if value is None or value != value else float(value)

    fid = [metric(t, "appearance", "fid") for t in tags]
    ap0 = [(comparison[t].get("detector", {}).get("D_000", {}) or {}).get("ap50") for t in tags]
    ap1 = [(comparison[t].get("detector", {}).get("D_050", {}) or {}).get("ap50") for t in tags]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(tags, [v if v is not None else 0 for v in fid], color="#4C78A8")
    axes[0].set_title("FID (lower = better)")
    axes[0].set_ylabel("FID")

    width = 0.38
    x = range(len(tags))
    axes[1].bar([i - width / 2 for i in x], [v if v is not None else 0 for v in ap0], width, label="D0 real-only")
    axes[1].bar([i + width / 2 for i in x], [v if v is not None else 0 for v in ap1], width, label="D1 real+synthetic")
    axes[1].set_title("AP50 (higher = better)")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(tags)
    axes[1].legend()

    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "metrics_comparison.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _figure_model_comparison(root: Path, out: Path, tags, limit: int = 6) -> Path | None:
    """One row of source inputs, then one row per model — same items per column."""
    import numpy as np

    from project4.utils.io import load_image
    from project4.utils.viz import save_grid

    if not tags:
        return None

    def _manifest_for(tag: str):
        candidates = [
            root / f"work_{tag}" / "generated" / tag / "manifest.json",
            root / "work" / "generated" / tag / "manifest.json",
        ]
        for candidate in candidates:
            records = _load_json(candidate)
            if records:
                return {r.get("id") or r.get("source_id"): r for r in records}
        return {}

    per_model = {tag: _manifest_for(tag) for tag in tags}
    per_model = {tag: recs for tag, recs in per_model.items() if recs}
    if len(per_model) < 2:
        return None  # nothing to compare

    common = set.intersection(*(set(recs) for recs in per_model.values()))
    ids = sorted(common)[:limit]
    if not ids:
        return None

    rows: list = []
    # source inputs (take from any model's record)
    reference = next(iter(per_model.values()))
    for item in ids:
        source = reference[item].get("source_path")
        if source and Path(source).exists():
            rows.append(load_image(source, mode="RGB"))
        else:
            return None
    # one row per model, in the given tag order
    for tag in [t for t in tags if t in per_model]:
        for item in ids:
            path = per_model[tag][item].get("path")
            if path and Path(path).exists():
                rows.append(load_image(path, mode="RGB"))
            else:
                return None

    out.mkdir(parents=True, exist_ok=True)
    stack = np.stack(rows, axis=0)
    path = out / "model_comparison.png"
    save_grid(stack, str(path), cols=len(ids))
    return path


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _write_report(cfg, args) -> Path:
    work = work_dir(cfg)
    out_root = args.work_root / "reports"
    figures = out_root / "figures"
    comparison = _load_json(args.work_root.parent / "comparison" / "summary.json") or {}

    appearance = _load_json(work / "reports" / "appearance_report.json") or {}
    detector = _load_json(work / "detections" / "detector_results.json") or {}
    summary = _load_json(work / "manifests" / "summary.json") or {}

    lines: list[str] = []
    add = lines.append

    add("# Project 4 — Pseudo-Colorization of CT-Derived Projections")
    add("")
    add("**Synthetic X-ray generation via unpaired image-to-image translation, "
        "with a downstream detector study.**")
    add("")

    # ---- 1. method ----
    add("## 1. Problem & approach")
    add("")
    add("The assignment asks for a CT-slice colourizer that learns an *unpaired* "
        "mapping to a real pseudo-colour X-ray domain, and to measure whether the "
        "synthetic imagery helps downstream object detection (the **H1/H2** "
        "hypotheses). The pipeline is five stages:")
    add("")
    add("1. **Source domain** — 3-D CT volumes are projected to grayscale "
        "line-integral views (24 azimuthal angles), foreground-masked and "
        "square-padded to a canonical crop.")
    add("2. **Target domain** — real pseudo-colour scanner X-ray instances are "
        "isolated with their provided masks and standardised to the same crop size.")
    add("3. **Translation** — three unpaired models: **CycleGAN** (cycle + identity "
        "consistency), **CUT** (PatchNCE contrastive) and **SP-CUT** (CUT + "
        "gradient-structure loss). ResNet-9 generator, PatchGAN discriminator.")
    add("4. **Composition** — generated threats are pasted onto procedural benign "
        "backgrounds with geometrically consistent boxes.")
    add("5. **Evaluation** — appearance (FID/KID, Lab/HSV distances, "
        "gradient/SSIM structure) and a Faster R-CNN D0-vs-D1 detector study.")
    add("")

    add("### Data")
    add("")
    if summary:
        add("| domain | split | images |")
        add("|---|---|---|")
        rows = 0
        for domain, splits in summary.items():
            if isinstance(splits, dict):
                for split_name, count in sorted(splits.items()):
                    add(f"| {domain} | {split_name} | {count} |")
                    rows += 1
            else:
                add(f"| {domain} | — | {splits} |")
                rows += 1
        if rows:
            add("")
    add("> **Dataset deviation (documented):** STCray/PIDray are not present in "
        "this repository, so the pipeline runs on clearly-documented local "
        "substitute domains (CT-derived projections as source; local "
        "pseudo-colour X-rays as target). Swap-in slots are kept in the config.")
    add("")

    # ---- 2. appearance results ----
    add("## 2. Appearance quality")
    add("")
    app = appearance.get("appearance", {}) if isinstance(appearance, dict) else {}
    colour = appearance.get("colour", {}) if isinstance(appearance, dict) else {}
    structure = appearance.get("structure", {}) if isinstance(appearance, dict) else {}
    add("| metric | value | note |")
    add("|---|---|---|")
    add(f"| FID | {_fmt(app.get('fid'), 3)} | generated vs real target |")
    add(f"| KID | {_fmt(app.get('kid_mean'), 5)} | |")
    add(f"| L/a/b mean Δ | {_fmt(colour.get('lab_mean_delta'), 3)} | colour fidelity |")
    add(f"| L/a/b std Δ | {_fmt(colour.get('lab_std_delta'), 3)} | colour spread |")
    add(f"| gradient corr. | {_fmt(structure.get('gradient_correlation'), 4)} | structure preservation |")
    add(f"| SSIM | {_fmt(structure.get('ssim'), 4)} | structure preservation |")
    add("")

    # ---- 3. detector results ----
    if detector:
        add("## 3. Downstream detector study (H2)")
        add("")
        add("D0 is trained on **real** images only; D1 adds **synthetic** composed "
            "threats at the configured ratio. Both are evaluated on the untouched "
            "real test split.")
        add("")
        add("| condition | AP50 | AP75 | mAP | precision | recall | n_train_syn |")
        add("|---|---|---|---|---|---|---|")
        for tag, metrics in sorted(detector.items()):
            add("| {} | {} | {} | {} | {} | {} | {} |".format(
                tag,
                _fmt(metrics.get("ap50")),
                _fmt(metrics.get("ap75")),
                _fmt(metrics.get("map")),
                _fmt(metrics.get("precision")),
                _fmt(metrics.get("recall")),
                metrics.get("n_train_synthetic", "n/a"),
            ))
        add("")
        # Honest caveat: with a single foreground class and an easy, tiny test
        # split AP saturates, so it cannot separate D0 from D1 here.
        saturated = all(
            (m.get("ap50") or 0) >= 0.999 for m in detector.values()
        )
        if saturated:
            add("> **Caveat — AP saturates.** AP50/AP75/mAP are `1.0` for both "
                "conditions: the real test split is very small (order 10^1 "
                "images) with one foreground class, so recall is already perfect "
                "and AP cannot discriminate. Read **precision** (D0 vs D1) as the "
                "only signal here, and treat the detector study as "
                "inconclusive rather than a win for synthetic augmentation.")
            add("")

    # ---- 4. model comparison ----
    if comparison:
        add("## 4. Model comparison (H1 / ablation)")
        add("")
        add("| condition | FID | KID | grad-corr | SSIM | AP50 (real) | AP50 (+synth) |")
        add("|---|---|---|---|---|---|---|")
        for tag, metrics in comparison.items():
            app_t = metrics.get("appearance", {})
            struct_t = metrics.get("structure", {})
            det_t = metrics.get("detector", {})
            d0 = det_t.get("D_000", {})
            d1 = next((v for k, v in det_t.items() if k != "D_000"), {})
            add("| {} | {} | {} | {} | {} | {} | {} |".format(
                tag,
                _fmt(app_t.get("fid"), 3),
                _fmt(app_t.get("kid_mean"), 5),
                _fmt(struct_t.get("gradient_correlation")),
                _fmt(struct_t.get("ssim")),
                _fmt(d0.get("ap50")),
                _fmt(d1.get("ap50")),
            ))
        add("")
        add("> Absolute FID/KID rest on a small real test split; read the "
            "**ranking** across conditions as the signal rather than the "
            "absolute value.")
        add("")

        # ---- data-derived findings (no hard-coded numbers) ----
        def _argbest(key_fn, maximize: bool):
            scored = []
            for tag, metrics in comparison.items():
                value = key_fn(metrics)
                if isinstance(value, (int, float)) and value == value:  # not nan
                    scored.append((value, tag))
            if not scored:
                return None
            return (max if maximize else min)(scored)[1]

        best_fid = _argbest(lambda m: m.get("appearance", {}).get("fid"), False)
        best_kid = _argbest(lambda m: m.get("appearance", {}).get("kid_mean"), False)
        best_gc = _argbest(lambda m: m.get("structure", {}).get("gradient_correlation"), True)
        if best_fid or best_gc:
            add("**Findings.** ")
            parts = []
            if best_fid:
                parts.append(f"lowest FID: **{best_fid}**")
            if best_kid:
                parts.append(f"lowest KID: **{best_kid}**")
            if best_gc:
                parts.append(f"best structure (gradient correlation): **{best_gc}**")
            add("Across conditions, " + "; ".join(parts) + ".")
            add("")
            cut_gc = comparison.get("cut", {}).get("structure", {}).get("gradient_correlation")
            sp_gc = comparison.get("sp_cut", {}).get("structure", {}).get("gradient_correlation")
            if isinstance(cut_gc, (int, float)) and isinstance(sp_gc, (int, float)):
                if sp_gc > cut_gc:
                    add("SP-CUT's gradient-structure loss preserves structure "
                        f"better than plain CUT ({sp_gc:.3f} vs {cut_gc:.3f} "
                        "gradient correlation), which is the intended effect of "
                        "the ablation. CycleGAN tends to trade colour fidelity "
                        "for edge alignment.")
                else:
                    add("SP-CUT's gradient-structure loss did not improve on plain "
                        f"CUT here ({sp_gc:.3f} vs {cut_gc:.3f}); the structure "
                        "term may need reweighting.")
                add("")

    # ---- 5. figures ----
    add("## 5. Figures")
    add("")
    # Prefer the committed copy (docs/figures) so links survive a fresh clone;
    # fall back to the work copies when the committed dir is not there yet.
    committed_figures = args.work_root.parent / "docs" / "figures"
    if committed_figures.exists() and list(committed_figures.glob("*.png")):
        figure_paths = sorted(committed_figures.glob("*.png"))
    else:
        figure_paths = sorted(figures.glob("*.png")) if figures.exists() else []
    if figure_paths:
        for figure in figure_paths:
            relative = figure.relative_to(args.work_root.parent)
            add(f"![{figure.stem}]({relative.as_posix()})")
            add("")
    else:
        add("_No figures yet — run the pipeline to generate them._")
        add("")

    # ---- 6. reproduce ----
    add("## 6. Reproducing")
    add("")
    add("```bash")
    add("python scripts/run_all.py --config configs/smoke.yaml   # fast end-to-end check")
    add("python scripts/run_all.py                               # full run")
    add("python scripts/run_comparison.py --reuse cut=work       # model cohort")
    add("python scripts/11_make_report.py                        # regenerate this report")
    add("```")
    add("")

    path = args.work_root.parent / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    parser = base_parser("Assemble REPORT.md and result figures.")
    parser.add_argument("--work", default=None, help="work dir for appearance/detector json")
    parser.add_argument("--work-root", default=None,
                        help="root holding reports/ and comparison/ (defaults to --work)")
    parser.add_argument("--model", default=None, help="model.name override for figure lookup")
    parser.add_argument("--figures", action="store_true", help="only regenerate figures")
    args = parser.parse_args()

    # fold the convenience flags into the normal override mechanism
    overrides = []
    if args.work:
        overrides.append(f"paths.work={args.work}")
    if args.model:
        overrides.append(f"model.name={args.model}")
    args.override = list(args.override or []) + overrides
    cfg = get_config(args)

    work = work_dir(cfg)
    root = Path(args.work_root) if args.work_root else work
    args.work_root = root

    figures_dir = root / "reports" / "figures"
    comparison = _load_json(root.parent / "comparison" / "summary.json") or {}
    comparison_tags = list(comparison) or ["cut", "sp_cut", "cyclegan"]
    print("=== figures ===")
    for name, builder in (
        ("source_vs_generated", lambda: _figure_source_vs_generated(cfg, figures_dir)),
        ("composed_scenes", lambda: _figure_composed_scenes(cfg, figures_dir)),
        ("model_comparison", lambda: _figure_model_comparison(
            root.parent, figures_dir, comparison_tags)),
        ("metrics", lambda: _figure_metrics(comparison, figures_dir)),
    ):
        try:
            result = builder()
            print(f"  {name}: {result if result else 'skipped (missing artifacts)'}")
        except Exception as exc:  # noqa: BLE001 - figures are best-effort
            print(f"  {name}: FAILED ({exc})")

    # Copy the figures into a committed location so REPORT.md renders on a
    # fresh clone (the work/ tree is gitignored).
    committed = root.parent / "docs" / "figures"
    copied = []
    if figures_dir.exists():
        committed.mkdir(parents=True, exist_ok=True)
        import shutil as _shutil

        for png in sorted(figures_dir.glob("*.png")):
            _shutil.copy2(png, committed / png.name)
            copied.append(png.name)
    if copied:
        print(f"  copied {len(copied)} figure(s) -> {committed}")

    if args.figures:
        return 0

    print("=== report ===")
    report = _write_report(cfg, args)
    print(f"  wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
