# Codebase structure and cleanup record

## Canonical code

`threat_colorization/src/threat_colorization` is the only code that should be changed when developing the mask-guided U-Net for multiple threat items.

- `model.py` defines the network and foreground-only loss.
- `data.py` validates manifests and prepares training tensors.
- `color_space.py` owns image loading, hashing, and Lab conversion.
- `cli.py` owns training, checkpoint writing, inference, and command parsing.
- `masks.py` contains optional SAM-assisted annotation utilities.

The root-level `threat_colorization/run.py` only makes the `src` package importable and calls the CLI. One-off reporting and annotation programs live in `threat_colorization/scripts`.

## Kept for provenance

- `Colorization_newdata_exp` is the earlier full-image learned-color experiment and contains its selected checkpoint and frozen split.
- `2D_colorization` contains older workflows. It is not imported by the active model.
- `experiment-blur` contains CT projection experiments and refers to the canonical volume and checkpoints elsewhere in this repository.
- `audit` and `archive` preserve earlier consolidation and recovery information.

These folders should not be used as locations for new multi-threat implementation code.

## Removed or archived

The cleanup removed generated Python bytecode, npm caches, vendored `pydeps`/wheel copies, and the generated `.publish-2d-color-20260929` checkout. These are reproducible and are not project source.

The two launch-video projects, standalone app notes, RWSC notes, and `skills-lock.json` were moved to `archive/non_model`. They are unrelated to model training and remain locally recoverable.

## Storage duplication

The duplicate volume, VGStudio file, and two copied checkpoints under `experiment-blur` were SHA-256 matched to their canonical files before removal. The experiment scripts now point to `pocketknife-images`, `threat_colorization/outputs`, and `Colorization_newdata_exp/outputs`.

Several CT TIFFs under `2D_colorization/Data/Threats_Volumes*` also share names and sizes. They were retained because filename/size alone is insufficient evidence that their acquisition data and intended roles are identical.

## Git condition

This branch has no commits and began with roughly a thousand staged files. Treat the working directory itself as the source of truth until a clean baseline commit is created. Review the staged state carefully before committing because historical generated assets were previously staged.
