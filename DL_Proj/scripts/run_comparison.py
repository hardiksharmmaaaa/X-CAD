"""Run the model cohort (CycleGAN / CUT / SP-CUT) and aggregate the metrics.

Each condition gets its **own work directory** (``work_<tag>``) so no two runs
overwrite each other's checkpoints, generated images, composed scenes, reports
or detector results.  The already-built data (``source/``, ``target/``,
``manifests/``) is copied from a base work dir instead of being rebuilt.

Every step is **resumable**: a step is skipped when its expected output already
exists, so an interrupted overnight run can simply be restarted.

Examples
--------
python scripts/run_comparison.py                       # all three conditions
python scripts/run_comparison.py --reuse cut=work      # reuse an existing CUT run
python scripts/run_comparison.py --tags cut sp_cut     # a subset
python scripts/run_comparison.py --skip-detector       # appearance only
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# tag -> {config overrides}. Keep CycleGAN/CUT/SP-CUT otherwise identical so the
# comparison isolates the model/loss change (the SP-CUT ablation adds structure).
CONDITIONS: dict[str, dict[str, object]] = {
    "cut": {},
    "sp_cut": {"model.lambda_struct": 1.0},
    "cyclegan": {},
}

# (step id, script, extra args, callable(work_dir, model) -> output path)
STEPS = [
    ("05", "05_train_translation.py", []),
    ("06", "06_generate.py", ["--split", "all"]),
    ("07", "07_compose.py", []),
    ("08", "08_train_detector.py", []),
    ("09", "09_eval_appearance.py", []),
]


def _expected(step: str, work: Path, model: str) -> Path:
    return {
        "05": work / "checkpoints" / model / "best.pt",
        "06": work / "generated" / model / "manifest.json",
        "07": work / "composed" / "detection_manifest.json",
        "08": work / "detections" / "detector_results.json",
        "09": work / "reports" / "appearance_report.json",
    }[step]


def _copy_data(base: Path, dest: Path) -> None:
    """Copy the built domains/manifests into a per-condition work dir."""
    for name in ("source", "target", "manifests"):
        src, dst = base / name, dest / name
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst)
            print(f"  copied {name}/ -> {dst}")


def _collect(work: Path) -> dict:
    """Gather the metrics a comparison table needs, tolerating missing files."""
    out: dict = {}
    detector = work / "detections" / "detector_results.json"
    if detector.exists():
        out["detector"] = json.loads(detector.read_text())
    appearance = work / "reports" / "appearance_report.json"
    if appearance.exists():
        report = json.loads(appearance.read_text())
        out["appearance"] = report.get("appearance", {})
        out["colour"] = report.get("colour", {})
        out["structure"] = report.get("structure", {})
    return out


def _markdown(summary: dict) -> str:
    lines = ["# Model comparison", "",
             "| condition | FID | KID | grad-corr | SSIM | AP50 (real) | AP50 (+synth) | mAP (real) | mAP (+synth) |",
             "|---|---|---|---|---|---|---|---|---|"]

    def fmt(value, nd=4):
        return "n/a" if value is None else f"{value:.{nd}f}"

    for tag, metrics in summary.items():
        appearance = metrics.get("appearance", {})
        structure = metrics.get("structure", {})
        detector = metrics.get("detector", {})
        d0 = detector.get("D_000", {})
        d1 = next((v for k, v in detector.items() if k != "D_000"), {})
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            tag,
            fmt(appearance.get("fid"), 3),
            fmt(appearance.get("kid_mean"), 5),
            fmt(structure.get("gradient_correlation"), 4),
            fmt(structure.get("ssim"), 4),
            fmt(d0.get("ap50"), 4),
            fmt(d1.get("ap50"), 4),
            fmt(d0.get("map"), 4),
            fmt(d1.get("map"), 4),
        ))
    lines += ["", "_AP/mAP are on the untouched **real** target test split; "
              "'(real)' trains on real only, '(+synth)' adds composed synthetic "
              "threats from that condition._",
              "",
              "_FID/KID compare generated source projections against the real "
              "target **test** split. That split is small (order 10^1 images), "
              "so treat absolute FID as indicative and read the **ranking** "
              "across conditions as the signal; gradient-correlation/SSIM "
              "measure how well structure is preserved._"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and compare the model cohort.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--base-work", default=str(ROOT / "work"),
                        help="work dir holding the built data (source/target/manifests)")
    parser.add_argument("--tags", nargs="*", default=list(CONDITIONS))
    parser.add_argument("--reuse", action="append", default=[], metavar="TAG=DIR",
                        help="reuse an existing work dir for a condition "
                             "(e.g. --reuse cut=work); repeatable")
    parser.add_argument("--skip-detector", action="store_true", help="skip step 08")
    parser.add_argument("--force", action="store_true", help="re-run steps even if outputs exist")
    args = parser.parse_args()

    reuse = {}
    for pair in args.reuse:
        tag, _, directory = pair.partition("=")
        reuse[tag] = (ROOT / directory) if not Path(directory).is_absolute() else Path(directory)

    base = Path(args.base_work)
    if not (base / "manifests" / "all.json").exists():
        print(f"error: built data not found in {base}. Run stages 02-04 first.")
        return 1

    for tag in args.tags:
        if tag not in CONDITIONS:
            print(f"error: unknown condition {tag!r}; choose from {list(CONDITIONS)}")
            return 1

    out_dir = base.parent / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    for tag in args.tags:
        model = tag
        work = reuse.get(tag, base.parent / f"work_{tag}")
        work.mkdir(parents=True, exist_ok=True)
        overrides = {"model.name": model, **CONDITIONS[tag]}
        print(f"\n===== condition {tag} -> {work} =====")
        _copy_data(base, work)
        for step, script, extra in STEPS:
            if args.skip_detector and step == "08":
                continue
            target = _expected(step, work, model)
            if target.exists() and not args.force:
                print(f"  [{step}] {script}: output exists, skipping")
                continue
            command = [sys.executable, str(ROOT / "scripts" / script), "--config", args.config,
                       "--override", f"paths.work={work}"]
            for key, value in overrides.items():
                command += ["--override", f"{key}={value}"]
            command += extra
            print(f"  [{step}] {script}")
            code = subprocess.run(command, cwd=str(ROOT)).returncode
            if code != 0:
                print(f"  step {step} ({script}) failed with exit code {code}; aborting {tag}")
                break
        summary[tag] = _collect(work)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    markdown = _markdown(summary)
    (out_dir / "COMPARISON.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)
    print(f"wrote {out_dir/'summary.json'} and {out_dir/'COMPARISON.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
