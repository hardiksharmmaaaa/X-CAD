# Configs

Two files are **authoritative** and are the only configs the pipeline loads:

| File | Purpose |
|------|---------|
| `default.yaml` | the single source of truth for every stage (full runs) |
| `smoke.yaml`  | a tiny subset for a fast end-to-end check (`run_all.py --config configs/smoke.yaml`) |

Everything is loaded by `project4.config.load_config` (plain YAML with attribute
access) and can be overridden on any script with repeated
`--override key.sub=value` (e.g. `--override model.name=cyclegan`).

## Subdirectories (historical, not loaded)

`data/`, `detector/`, `experiment/` and `model/` hold the split config sketches
from the proposal phase (see `docs/03_ARCHITECTURE_PLAN.md` and
`docs/04_TRAINING_AND_EXPERIMENT_PLAN.md`). They are **kept for design
provenance only** — the code does not read them; their settings were folded into
`default.yaml`. If you change behaviour, change `default.yaml`.
