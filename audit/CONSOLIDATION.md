# Workspace consolidation — 25 September 2026

The canonical project and Git root is now `D:/2D_Colorization/X-CAD`.

## What moved and what was removed

- Merged the active outer `2D_colorization/` into `X-CAD/2D_colorization/`. Retained the newer README and CLI, all unique files, data, and outputs. Removed byte-identical older copies.
- Merged both demo folders into `X-CAD/brag-output/`, retaining all unique assets and the existing `.gitignore`.
- Kept `X-CAD/brag-output/brag.mp4` as the final video; removed its verified-identical outer `pitch-demo.mp4` and `brag-output/brag.mp4` copies. `brag-render.mp4` is a separate render intermediate and remains.
- Moved `Colorization_newdata_exp`, `archive`, `audit`, `model_training_Unet.md`, `run_training.cmd`, and `skills-lock.json` inside X-CAD.
- Removed the knife experiment's nine hash-identical package modules and bytecode cache. Its small launcher imports `../2D_colorization/colorization`; its requirements files reference the shared requirements.
- Removed the obsolete `copy_to_repo.py` demo-copy script so it cannot recreate a nested duplicate.
- Retained the outer README as a pointer. The outer `.agents/` is protected workspace tooling metadata, not application source.

The original X-CAD Git directory/index was preserved. No staging, reset, commit, or publication was performed. `v1`, `v2`, and `project4_pseudo_colorization` were already absent before this move and were not restored or removed by this consolidation.

## Paths and compatibility

The knife manifest now points to `../knife-xray/<filename>` relative to its CSV. All 52 images retain their hashes, groups, and splits. Launch/preparation/inspection scripts resolve the shared package relative to their own location. The STCray comparison script accepts `--source` for a separately stored STCray checkpoint. Root requirements now refer to the shared colorization requirements instead of the absent v2 project.

Checkpoint resume now accepts changed absolute paths only when every decoded-image hash, dataset style, group, and split matches the saved checkpoint index exactly. A regression test checks successful relocation and rejection of changed group identities. Model architecture, training objective, and inference color computation are unchanged. Saved checkpoints were not rewritten.

Original recorded metrics, histories, logs, and experiment source hashes remain historical provenance and can contain old paths. `learned_colors.py` now includes the small resume-path compatibility change, so its current file hash differs from the original run's source hash. The pre-change source and manifest are preserved in the recovery record; validation predictions are unchanged.

## Verification

- 34 automated tests passed after consolidation, including the new relocation check.
- Knife data manifest loads successfully; all 52 source images match recorded hashes.
- Best checkpoint remains epoch 144 and last checkpoint epoch 150.
- CPU validation a/b MAE remains `0.01828607550967556`, equal to the pre-move check.
- `consolidation_protected_hashes.json` records checkpoint/image hashes for integrity verification.
- `consolidation_actions.json` records folder merges and duplicate removals.
- `../archive/consolidation_previous_files.json` preserves replaced README/CLI text.
- `../archive/consolidation_path_recovery.json` preserves files before import/path/resume updates.

`CODEBASE_REVIEW.md` is the earlier audit, not the current folder map. The current map is in `../README.md`. Do not rerun `consolidate_workspace.ps1`; it records a one-time migration of the former outer folders.

## Final checks

The post-consolidation scan found no duplicate application Python files or duplicate final videos. The only byte-identical pair outside excluded caches/audit is `brag-output/composition/AGENTS.md` and `CLAUDE.md`; these are instructions for different agent tools and were retained intentionally. Recovery archives remain intentional historical copies.

All 60 protected image/checkpoint/run files passed SHA-256 verification. Both CLI entry points work, a real grayscale image was successfully colorized with the saved checkpoint, and the demo HTML's local assets are present. See `consolidation_verification.json` and `consolidation_tests.txt`.

Git integrity limitation: `git diff --stat` and `git cat-file` cannot read object `f4726fda8d1d9b484975ea02c982737bef5ebde4`, which the existing index references for `.gitignore`. The working files are present. This consolidation did not edit `.git`, reset the index, or try to reconstruct missing Git objects; Git integrity requires separate repair.
