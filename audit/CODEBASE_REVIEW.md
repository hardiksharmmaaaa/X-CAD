# Colorization codebase review — 25 September 2026

**The fresh knife experiment learns its color channels from training. The workspace as a whole also contains fixed-color workflows.** There are substantial duplicate files, an older Git copy that lacks the learned-color workflow, and broken absolute paths after the experiment was moved.

No application source, original images, trained checkpoints, manifests, or Git state were intentionally edited by this review. New audit files and existing automated tests were used for verification.

## Scope and changing workspace

Reviewed the available colorization packages, command routing, preprocessing, both U-Nets, training, checkpoint loading, prediction, evaluation, experiment scripts, dataset grouping, tests, documentation, and supporting research/demo code. Hashed files to identify exact duplicates and parsed Python definitions to identify shared implementation. Inspected notebook code without executing notebook installations or model downloads.

The workspace changed externally during the review: `X-CAD/project4_pseudo_colorization`, followed by `X-CAD/v1` and `X-CAD/v2`, disappeared. I did not remove these folders. Their initial presence and some source contents were observed, but a complete stable review of these disappearing projects was not possible. Historical observations below are labeled accordingly. The first and latest inventory snapshots are both preserved.

Latest completed scan: **377 files, 59 source/config/UI files, 50 groups of byte-identical files, 61 extra copies, 18,358,550 redundant logical bytes (~17.5 MiB)**. Of these, **17 duplicate Python-file groups account for 23 extra Python copies**. Counts describe the scan snapshot and can change if files continue to move.

Excluded from source/duplicate inspection: Git internals, agent/skill bundles, installed dependencies, Python caches, runtime temporary directories, and this audit directory. Archives were treated as files, not unpacked. Exact file duplication does not detect near-identical images or guarantee physical disk savings. See `scan_summary.json` for exact exclusions; `duplicates.json` lists every confirmed group.

## 1. Which commands learn colors?

| Command | Implementation | How the output gets its colors | Meets learned-color requirement? |
|---|---|---|---|
| `train-colors`, `predict-colors`, `evaluate-colors` | `colorization/learned_colors.py`, `color_data.py` | U-Net predicts continuous Lab a/b color channels from brightness and a learned style condition | **Yes**, for chroma; brightness is retained and normal color conversion/resizing remains |
| `colorize` | `colorization/screenshots.py` | Foreground extraction followed by a chosen RGB tint | **No** |
| `project` | `colorization/ct_colorization.py` | CT projection values mapped through fixed anchors and an RGB palette | **No** |
| `train`, `predict` | `colorization/materials.py` | U-Net predicts material classes; code maps classes to fixed colors | **No** for learning colors; only the region classifications are learned |
| `ct` | `colorization/ct_projection.py` | Numerical CT projection and grayscale visualization | Produces geometry/brightness, not learned color |

The routing is explicit in `2D_colorization/colorization/cli.py:6`. The experiment's `run_experiment.ps1:13` invokes **`train-colors` without `--resume`**, followed by `evaluate-colors` using its own best checkpoint.

### The knife experiment's data flow

```text
Original scanner RGB image
  -> resize/letterbox and convert RGB to Lab
  -> model input: L brightness + knife_xray style ID
  -> model target: original a/b color channels
  -> randomly initialized ColorUNet learns with masked L1 loss
  -> best validation checkpoint
  -> predicted a/b + input L -> RGB output
```

Relevant source in `Colorization_newdata_exp/colorization/`:

- `color_data.py:190`: `pack_image` separates brightness, target chroma, and valid image area.
- `color_data.py:206`: dataset returns those separately; augmentations flip input and target together.
- `learned_colors.py:26`: `ColorUNet` produces two continuous channels, with a trainable style embedding.
- `learned_colors.py:109`: fresh training constructs the model; checkpoint weights are loaded only through the explicit resume branch.
- `learned_colors.py:180`: training calls the model with brightness and style, then compares predictions with target chroma.
- `learned_colors.py:233`: inference replaces **both** original a/b channels with model predictions and retains L.
- `learned_colors.py:274`: evaluation obtains model predictions separately from reference colors.

There is no knife filename-to-color mapping, material palette lookup, threshold-to-hue rule, or reference-a/b blending in this path. Although `learned_colors.py` imports helpers from `materials.py`, it imports `ConvBlock`, device selection, integer validation, and output-directory validation; it does not use that module's class palette to render learned predictions.

`knife_xray` is a style label, not a hardcoded RGB value. With only one style, it acts as a learned dataset-wide condition. Both the convolutions and embedding are trained.

### Verification against actual saved weights

Results in `knife_verification.json`:

- Best checkpoint: epoch **144**; last checkpoint: **150**.
- Model: **7,849,378 trainable parameters**, all saved tensors finite.
- All **57 state tensors** differ from a model initialized with the recorded seed.
- On the eight validation images, CPU normalized a/b MAE was **0.0182861** for trained weights, **0.2604877** for seeded random weights, and **0.0647272** for grayscale.
- A substitute model returning zero chroma produced grayscale even when supplied an RGB image; maximum channel difference was one 8-bit level, consistent with conversion/rounding.
- All 52 local images matched the manifest's decoded-pixel hashes; recorded groups were disjoint across splits and matched the checkpoint's split records.
- The current `learned_colors.py` matches its recorded training-source hash.

These checks corroborate the implemented learned-color path and the saved results. They are not a forensic proof of every historical action: the stored source-hash record covers only `learned_colors.py`, not every dependency.

Saved test results: a/b MAE **0.0234018**, versus grayscale **0.0686394**; **65.9% lower color error**, not 65.9% classification accuracy. I did not retrain the experiment or tune it against the test images.

All splits contain views of the same physical knife and baggage scene. The 12 view groups are heuristic. Exact duplicate checks do not establish independence of similar poses. Scores include the image background, exclude letterbox padding, and are computed at network resolution. These results demonstrate scanner-color reconstruction for held-out views, not unseen-object, independent-session, material-identification, or CT-transfer accuracy.

## 2. Fixed rules that really do determine colors

### Screenshot tint — `screenshots.py`

- Line 43: default tint `(45, 70, 175)` and foreground threshold `8`.
- Lines 58–74: viewer-specific gray canvas `[48,48,48]`, black-panel detection, and a bottom-24-pixel exclusion rule.
- Lines 83–88: brightness modulation `0.25 + 0.75 * gray / 255`, fixed tint, white background.

This is explicit heuristic visualization, with no neural network.

### CT false color — `ct_colorization.py`

- Lines 24–26: six fixed view angles, proxy anchors `[0.1, 0.5, 1.5]`, and palette `[[235,135,35], [65,160,85], [45,70,175]]`.
- Lines 67–93: palette interpolation, gamma `0.65`, and darkening `exp(-0.15 * integral)`.
- Batch projection uses threshold `0.1`, assumes unit spacing if none is supplied, and estimates display exposure using a target integral of `3` at foreground percentile `99`.

`analysis/run_threats_colorization.py:21` additionally lists specific filenames and assigns normalization divisors `1` or `255` to those groups. Its thresholds and palette anchors change accordingly. This is a dataset-specific display assumption and is unrelated to the knife learned-color experiment.

### Material segmentation — `materials.py`

- Lines 26–31: fixed background/metal/organic/inorganic colors.
- Lines 355–372: predicted labels select those colors; fixed brightness shading is added, background is forced white, and low-confidence/unsupported classes fall back to grayscale.
- Default confidence threshold is `0.6`.

The network learns where classes are; it does not learn the output RGB palette. `UNet` here and `ColorUNet` in `learned_colors.py` are **different models for different tasks**, not interchangeable duplicate classes.

### Other research projects observed before removal

The initial `X-CAD/v1` notebook and `v2/pipeline/inpaint.py` explicitly prompted colors such as organic orange and inorganic blue/green. They used pretrained diffusion models plus manual color-statistics matching, noise, and compositing. `v2/augmentation/mix.py` contained fixed hue/saturation material ranges. `v2/pipeline/car.py` generated a Gaussian from the bounding box in `_extract_attention_map`; that function did not read model attention. These projects should not be described as the fresh knife U-Net workflow.

## 3. Constants that are appropriate

Having numbers in source code is not itself a colorization shortcut:

- RGB/Lab matrices, white-point values, gamma conversion, and scales `255`, `50`, and `128` define the input/output representation.
- Channel widths, convolution sizes, normalization groups, pooling, and `tanh` define model architecture and output range.
- Learning rate, batch size, seed, epoch count, resolution, and augmentation probability are experiment settings.
- Padding masks distinguish real pixels from letterbox padding; they are not hand-labeled knife/material masks.

Keep mathematical conversion constants in documented code. Put variable experiment settings in a config. Moving a fixed palette into YAML would make it configurable, but would **not** make its colors learned.

## 4. Confirmed duplication and version drift

### Active code versus knife experiment

All **nine Python files** under these two packages are byte-identical:

```text
2D_colorization/colorization/
Colorization_newdata_exp/colorization/
```

They are `__init__.py`, `cli.py`, `color_data.py`, `learned_colors.py`, `materials.py`, `screenshots.py`, `ct_projection.py`, `ct_colorization.py`, and `stcray.py`.

The two `run.py` files and both requirements files are also identical: **12 exact duplicated code/dependency files** between the active project and the experiment. The experiment has copied unrelated screenshot, CT, and material workflows along with its learned-color implementation.

### The Git copy is older

`X-CAD/2D_colorization` duplicates six of the older package files plus the launcher, requirements, tests, analysis helpers, and documentation. Its `cli.py` differs: it only exposes the older six commands. It lacks `learned_colors.py`, `color_data.py`, `stcray.py`, and the learned-color/STCray tests.

The outer `D:/2D_Colorization` folder is not a Git repository. `X-CAD` contains the Git repository, but its copy is not the current learned-color implementation. The Git working tree already had many staged additions and missing files; this review did not alter that state. Preserve and reconcile the current work before treating the nested copy as the source of truth.

### Demo copies

`brag-output` and `X-CAD/brag-output` share builders, HTML, reports, images, and the video. `pitch-demo.mp4`, `brag-output/brag.mp4`, and `X-CAD/brag-output/brag.mp4` are byte-identical, each **8,490,703 bytes**. The script `brag-output/copy_to_repo.py` explicitly creates a second demo tree; duplication can recur unless that publishing workflow is changed.

Some duplication is intentional: backups, delivered media, and empty package markers are not automatically mistakes. `best.pt` and `last.pt` are also **not redundant**: one is the selected model and the other includes final training/resume state. Do not delete datasets or checkpoints just because folder names look similar.

## 5. Structure and reproducibility issues to fix first

1. **Broken knife manifest paths.** All 52 entries in `Colorization_newdata_exp/color_dataset/knife_manifest.csv` still use `D:/2D_Colorization_Knife_Experiment/knife-xray/...`. Those paths do not exist. The current images are under `Colorization_newdata_exp/knife-xray`. Loading the manifest fails before training/evaluation. Verification rebased paths only in memory; the original manifest is unchanged.
2. **Moving paths changes resume identity.** `color_data.py:111` fingerprints serialized records including absolute resolved paths, and `learned_colors.py:117` requires that fingerprint on resume. Simply fixing the CSV can make a previous checkpoint refuse resume. A migration should verify hashes/groups, preserve the original provenance, and explicitly handle the fingerprint; do not casually disable the guard.
3. **Machine-specific scripts.** `inspect_knife.py:8` still uses the old experiment root. `analysis/analyze_stcray_checkpoint.py:16` points to a C-drive Desktop checkpoint. `run_experiment.ps1:12` hardcodes a user's Python executable. `run_training.cmd` has machine-specific interpreter choices, a fixed STCray run directory, and 50 epochs. It resumes STCray; it does not launch the knife experiment.
4. **Three runnable package copies.** Launching from a different folder can select different command support. Fixes in one copy do not propagate to another.
5. **Mixed responsibilities.** `learned_colors.py` combines model, training, checkpoint I/O, prediction, metrics, and arguments. `materials.py` also supplies shared utilities to the learned model. Extract common model blocks and runtime helpers without changing checkpoint parameter names.
6. **Experiment bookkeeping embedded in scripts.** `prepare_experiment.py:11` encodes view groups using list indices; `summarize_experiment.py` embeds run names and an eight-image layout. Keep the reviewed split frozen, but record group membership by stable filename/hash and parameterize future experiments.
7. **Documentation drift.** The top-level README points to old C-drive locations and omits the new experiment. The active README's cloning instructions point to the older nested copy. Existing recorded runs/checkpoints also make some 'no checkpoint supplied' wording confusing.
8. **Environment reproducibility.** Requirements use version ranges rather than a complete lock for the actual experiment environment. The run saved PyTorch version `2.13.0+cu130`; the requirements comment references a different older environment. Record the runtime used for each run without overwriting its original metadata.

## 6. Recommended single-package structure

This is a proposed migration, not a filesystem change already applied:

```text
colorization-project/             # one chosen Git root
  README.md
  pyproject.toml
  src/colorization/
    cli.py
    models/
      blocks.py                  # shared ConvBlock
      color_unet.py              # L + style -> a/b
    data/
      color_space.py
      dataset.py
      manifests.py
      stcray.py
    training/
      train.py
      checkpoints.py
    inference.py
    evaluation.py
    projection/                  # grayscale CT geometry, if still needed
    legacy/                      # explicitly named heuristic/material workflows
  configs/
    knife_scratch_256_seed42.yaml
    stcray.yaml
  experiments/knife_scratch_256_seed42/
    manifest.csv
    protocol.json
    metrics.json
    source_version.json
  scripts/
    prepare_knife.py
    summarize_run.py
  tests/
  docs/
  data/                          # raw inputs; separately managed
  runs/                          # checkpoints and generated predictions
  demos/                         # presentation/video assets
  archive/                       # historical recovery copies
```

Choose one canonical implementation based on the current `2D_colorization` code, place it under the intended Git root, and have experiments import that package. Preserve the knife run's data, checkpoint, split, and provenance independently of source layout. Keep legacy workflows separately named (for example, `tint-screenshot`, `falsecolor-ct`, and `segment-materials`) so users cannot mistake them for learned colorization.

Migration order: preserve existing source/Git state and run provenance; repair portable dataset resolution with resume compatibility; consolidate the identical code; separate shared utilities and model/training/inference modules; update the CLI/docs; rerun the existing tests and compare checkpoint predictions before/after. Remove redundant copies only after their callers and historical artifacts are accounted for.

## 7. Verification and reading order

**33 existing tests passed**, including learned-color training/resume/prediction/evaluation, style conditioning, split isolation, material segmentation, screenshot processing, and CT projection checks. See `test_results.txt`. These are software checks, not proof of real-world accuracy. The separately observed diffusion projects were not executed.

For understanding the current learned workflow, read in this order:

1. `2D_colorization/run.py` and `colorization/cli.py` — where execution starts.
2. `colorization/color_data.py` — what goes into the model and what it learns against.
3. `colorization/learned_colors.py`, starting at `ColorUNet` — architecture, then `train`, `infer_image`, `evaluate`.
4. `Colorization_newdata_exp/run_experiment.ps1` and `analysis/experiment_protocol.json` — actual experiment settings and split assumptions.
5. `outputs/knife_scratch_256_seed42/config.json`, `history.json`, and `outputs/knife_scratch_test/metrics.json` — what the saved run did.

Audit evidence: `inventory.json`, `duplicates.json`, `duplicate_definitions.json`, `scan_summary.json`, `initial_*` snapshots, `knife_verification.json`, and `test_results.txt`. The two audit scripts make the inventory and checkpoint checks repeatable; they are audit utilities, not additional application entry points.
