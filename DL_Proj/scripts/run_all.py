"""Run the whole Project 4 pipeline end to end.

Examples
--------
python scripts/run_all.py --config configs/smoke.yaml          # fast end-to-end check
python scripts/run_all.py                                     # full run on local data
python scripts/run_all.py --from 05 --to 07                   # a slice of the pipeline
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS = [
    ("00", "00_check_env.py", []),
    ("02", "02_build_source.py", []),
    ("03", "03_build_target.py", []),
    ("04", "04_build_manifests.py", []),
    ("05", "05_train_translation.py", []),
    ("06", "06_generate.py", ["--split", "all"]),
    ("07", "07_compose.py", []),
    ("08", "08_train_detector.py", []),
    ("09", "09_eval_appearance.py", []),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Project 4 pipeline end to end.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--from", dest="start", default=None, help="first step id, e.g. 05")
    parser.add_argument("--to", dest="stop", default=None, help="last step id, e.g. 07")
    parser.add_argument("--skip", nargs="*", default=[], help="step ids to skip")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    selected = []
    started = args.start is None
    for step_id, script, extra in STEPS:
        if args.start and step_id == args.start:
            started = True
        if not started or step_id in args.skip:
            continue
        selected.append((step_id, script, extra))
        if args.stop and step_id == args.stop:
            break

    print(f"running {len(selected)} step(s): {[s[0] for s in selected]}")
    for step_id, script, extra in selected:
        command = [sys.executable, str(ROOT / "scripts" / script), "--config", args.config]
        for override in args.override:
            command += ["--override", override]
        command += extra
        print(f"\n=== [{step_id}] {script} ===")
        result = subprocess.run(command, cwd=str(ROOT))
        if result.returncode != 0:
            print(f"step {step_id} ({script}) failed with exit code {result.returncode}")
            return result.returncode
    print("\nall steps completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
