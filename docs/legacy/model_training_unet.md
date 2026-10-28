# STCray U-Net training plan

Date: 17 September 2026  
Status: Background training stopped at the user's request after 25 completed epochs. Resume from `last.pt` to rerun epoch 26 with visible terminal logs.

## Execution update — 17 September 2026

- Frozen split: **19,028 train / 9,708 validation / 16,555 test** images.
- Excluded from the index: 463 exact duplicate images and 888 training images in
  test-overlapping groups. Original images are unchanged. All source images were
  decoded successfully, including 149 test images with alternate filenames.
- Validation is 33.8% of retained development images because complete sequences
  and category coverage take priority over the proposed 10% target. The wrench
  class has one retained training group and no separate validation group.
- Groups are derived conservatively from filename sequences and image similarity;
  physical-object independence remains unverified.
- All 33 project tests passed. The GPU trial trained for two epochs, resumed to
  epoch three, and evaluated successfully. Its validation chroma MAE was 0.05881
  versus a grayscale baseline of 0.08496 on 671 trial validation images.
- Full run: `2D_colorization/outputs/stcray_unet_256_01/`, 50 epochs, 256 x 256,
  batch 8, base channels 32, AdamW, joint flips, CUDA AMP, seed 42, workers 0.
- See the [execution report](2D_colorization/analysis/stcray/training_report.md),
  [grouping notes](2D_colorization/analysis/stcray/grouping_notes.md), and
  [training log](2D_colorization/analysis/stcray/full_train.stdout.log).

The sections below retain the original implementation plan. This execution
update records the actual split and the adjustments made after inspecting data.

## 1. Goal and scope

Train the existing `ColorUNet` on the local STCray RGB scans, then apply it to grayscale images of our parts. The model will learn to predict spatially varying scanner colors while retaining input brightness and shape.

Use the existing learned-color workflow: `prepare-colors`, `validate-colors`, `train-colors`, `evaluate-colors`, and `predict-colors`. The separate `train` / `predict` workflow predicts material classes and requires material masks; it is not the workflow for this plan.

STCray RGB images provide their own color targets. No hand-painted colors, detection boxes, or material masks are needed for the initial training run. Object-category folders are useful for auditing coverage, but their names are not pixel-level material labels.

Success has two separate parts:

1. Reconstruct STCray colors on unseen scans better than the grayscale baseline.
2. Produce useful, consistent colorizations of our part projections within a measured inference budget.

Scanner reconstruction scores do not establish material identification accuracy or accurate CT colors. Transfer to our parts must be evaluated separately; quantitative color accuracy on parts requires corresponding reference colors.

## 2. What is already available

All project-relative paths below refer to `X-CAD/2D_colorization/`, the single shared implementation.

| Item | Verified local state |
|---|---|
| Training source | `STCray_data/train/`: 30,044 `.jpg` files, recursively counted |
| Test source | `STCray_data/test/`: 16,598 `.jpg` files, recursively counted |
| Total | 46,642 images before exclusions or duplicate review |
| Organization | Nested class folders; the training source has 22 class folders |
| Sample image check | Five images per source opened as single-frame RGB; dimensions vary |
| Copy provenance | `STCray_data/copy_report.json` records source/destination SHA-256 verification; this is an existing report, not a fresh full integrity audit |
| Model | `colorization/learned_colors.py`, class `ColorUNet` |
| Pair generation and validation | `colorization/color_data.py` |
| Entry point | `run.py`, routed by `colorization/cli.py` |
| ML interpreter | `C:\Users\Anigma_PC\anaconda3\envs\qwen_VL\python.exe` exists |
| Runtime checked for this plan | PyTorch `2.5.1+cu118`; CUDA available; NVIDIA GeForce RTX 4090 |
| Existing part views | PNG images under `material_dataset/threats_unet/images/` |

The sample checks are not a full audit. All files still need decoding, content checks, grouping, and split validation. No STCray checkpoint was trained as part of writing this plan.

## 3. Model and training pairs

Keep the implemented architecture for the baseline:

```text
Original STCray RGB scan
          |
  Resize with aspect ratio preserved; convert to CIE Lab
          |
          +--> L / 50 - 1 + stcray style --> ColorUNet --> predicted a,b / 128
          |                                                   |
          +--> reference a,b / 128 ------------------> masked L1 loss

Prediction: input brightness + predicted a,b --> RGB colorized image
```

- Four downsampling stages, skip connections, and bilinear decoder upsampling.
- Default channel widths: 32, 64, 128, 256, 512.
- Two output chroma channels with `tanh`; GroupNorm and ReLU in convolution blocks.
- One dataset style, `stcray`, using the existing style-conditioning interface.
- Square letterboxing; the validity mask excludes padding from loss and metrics.
- AdamW and mean absolute error on normalized chroma.
- At inference, predicted chroma is resized to the original image dimensions and combined with original luminance. Fine color boundaries remain limited by network resolution.

Generate pairs during loading. Do not create a second full grayscale dataset. Keep the original JPEG sources unchanged, and do not train against our heuristic color outputs.

## 4. Step 1 — Audit images and establish acquisition groups

### Work to implement

1. Create an inventory with relative path, source split, class folder, dimensions, mode, decoded-pixel hash, and decoding status for every image.
2. Record corrupt, grayscale-only, unsupported, or visibly annotated images. Review representative contact sheets across classes, including wrench, pliers, scissors, non-threat, and multilabel scenes.
3. Find exact duplicates within and across sources. Review near duplicates and related views separately; exact hashes cannot establish independence.
4. Establish grouping from acquisition metadata and reviewed naming conventions. Example observed training filename:

   `Wrench1_B1_L3_C6_Loc1_phi1_th1_1.jpg`

   The tokens suggest structured acquisitions, but their meanings and the correct grouping level are not yet verified. Test filenames include both structured names and timestamp-like names. Do not assume a unique filename is an independent scene, or split by removing an arbitrary suffix.
5. Keep all related views, crops, and variants of one acquisition together. If the desired claim is generalization to unseen physical objects, group at physical-object identity as well and report that protocol explicitly.
6. Build `color_dataset/stcray/groups.csv` with `dataset,image,group_id`. Use absolute image paths with forward slashes to avoid ambiguity between source roots. Cover every retained image with dataset name `stcray`.
7. Record exclusions and the reason for every split conflict. Preserve the original test membership. If a group overlaps train and test, exclude the related training group from development rather than moving test images into training. Record resulting counts and any remaining evaluation limitations.

The current indexer rejects exact duplicates even within one split and rejects groups spanning supplied source splits. It has no exclusion-list option. If exclusions are needed, implement a reviewed manifest builder that selects retained records, assigns grouped splits, and passes the existing validator. Do not alter originals or change hashes to bypass these checks.

Use `--independent-images` only if evidence establishes independent acquisitions. It is not the default for this dataset layout. If acquisition identity cannot be resolved, document the residual leakage risk and avoid claiming object-independent performance.

**Outputs:** `analysis/stcray/data_inventory.csv`, `data_audit.json`, contact sheets, `exclusions.csv`, `grouping_notes.md`, and `color_dataset/stcray/groups.csv`.

**Completion check:** Every retained image decodes, supplies a color target, has a reviewed group, and has no unresolved exact-duplicate or cross-split group conflict.

## 5. Step 2 — Freeze training, validation, and test manifests

Reserve approximately 10% of the original training **groups** for validation with seed 42. Retain the supplied test source for final evaluation. Group sizes vary, so 10% of groups does not guarantee 10% of images.

If all 30,044 training files were independent and retained, the approximate image counts would be 27,040 train and 3,004 validation; these are illustrative, not the required split sizes. Test remains 16,598 only if every test image is valid and retained.

Check class-folder coverage after splitting, especially classes relevant to our parts. The current splitter is deterministic but does not stratify by class. If coverage is inadequate, implement a group-preserving stratified assignment and document it before freezing the manifests. Never move individual images out of their groups to balance counts.

Run all commands in PowerShell from the active project:

```powershell
Set-Location "D:\2D_Colorization\X-CAD\2D_colorization"
$mlPython = "C:\Users\Anigma_PC\anaconda3\envs\qwen_VL\python.exe"
& $mlPython run.py train-colors --help
```

After Step 1, if no exclusions or custom split assignment are needed, the existing command is:

```powershell
& $mlPython run.py prepare-colors --source stcray train STCray_data/train --source stcray test STCray_data/test --groups color_dataset/stcray/groups.csv --val-fraction 0.1 --seed 42 --output color_dataset/stcray/manifest.csv
& $mlPython run.py validate-colors --manifest color_dataset/stcray/manifest.csv
```

Otherwise, produce the same manifest schema through the reviewed builder described above and run `validate-colors` on it. The schema is `image,dataset,group_id,split,sha256`; splits are `train`, `val`, and `test`. Relative image paths are resolved against the manifest directory.

Preparation writes `manifest.audit.json` next to the manifest. The training loader audits all manifest entries, including test integrity, but optimization uses only `train` and model selection uses only `val`. Do not use test targets or scores to choose settings.

**Completion check:** Record actual image/group counts and category coverage by split. Freeze the manifest, grouping notes, exclusions, and fingerprint before training.

## 6. Step 3 — Verify the code and run a small real-data trial

Run the existing focused tests in the verified ML environment:

```powershell
& $mlPython -m unittest discover -s tests -p "test_learned_colors.py" -v
```

Create `color_dataset/stcray/smoke_manifest.csv` from a small selection of complete groups in the frozen train and validation partitions. Aim for roughly 128–512 training images and 32–128 validation images, adjusting counts to preserve groups and category diversity. Do not include test images or reassign validation images to training. Implement this subset preparation during this step; the file does not exist yet.

```powershell
& $mlPython run.py validate-colors --manifest color_dataset/stcray/smoke_manifest.csv
& $mlPython run.py train-colors --manifest color_dataset/stcray/smoke_manifest.csv --output outputs/stcray_unet_smoke_01 --epochs 2 --size 256 --batch-size 8 --base-channels 32 --workers 0 --seed 42 --amp --device cuda
& $mlPython run.py train-colors --manifest color_dataset/stcray/smoke_manifest.csv --output outputs/stcray_unet_smoke_01 --resume outputs/stcray_unet_smoke_01/last.pt --epochs 3 --device cuda
& $mlPython run.py evaluate-colors --manifest color_dataset/stcray/smoke_manifest.csv --checkpoint outputs/stcray_unet_smoke_01/best.pt --split val --examples 12 --output outputs/stcray_unet_smoke_val_01 --device cuda
```

**Completion check:** Finite losses, saved checkpoints and history, successful resume, valid comparison images, and measured GPU memory/epoch duration. A short trial verifies the workflow; it does not establish convergence. If learning appears broken, add a tiny fixed-training-batch overfit diagnostic without contaminating validation.

## 7. Step 4 — Train the full STCray baseline

| Setting | Initial value | Reason |
|---|---|---|
| Initialization | Random weights | No STCray pretrained checkpoint is supplied |
| Input canvas | 256 x 256 | Establish a manageable baseline before increasing resolution |
| Base channels | 32 | Existing architecture default |
| Batch size | 8 | Starting point; measure actual VRAM use |
| Optimizer | AdamW | Already implemented |
| Learning rate | 0.0003 | Existing default |
| Weight decay | 0.0001 | Existing default |
| Epochs | 50 initially | Review validation trend before extending |
| Workers | 0 initially | Establish reliable Windows loading before tuning |
| Precision | CUDA AMP | Existing mixed-precision training support |
| Seed | 42 | Reproducible split and initialization settings |
| Augmentation | Joint horizontal/vertical flips | Enable after confirming these preserve valid scanner appearance |
| Checkpoint selection | Lowest validation normalized a,b MAE | Existing selection criterion |

```powershell
& $mlPython run.py train-colors --manifest color_dataset/stcray/manifest.csv --output outputs/stcray_unet_256_01 --epochs 50 --size 256 --batch-size 8 --base-channels 32 --learning-rate 0.0003 --weight-decay 0.0001 --workers 0 --seed 42 --augment --amp --device cuda
```

If flips fail the augmentation review, omit `--augment` and record that decision. Do not add hue or saturation augmentation to the baseline because these change the color convention being learned.

Monitor training/validation loss, representative validation predictions, epoch duration, and peak GPU memory. The validity mask removes letterbox padding; it does not remove white background inside the source image. Background-dominated scores can hide poor part colors.

The current sampler draws with replacement. For STCray alone, image weights are equal, but an epoch does not guarantee seeing every training image exactly once. Record this behavior when comparing experiments.

There is currently no automatic early stopping, learning-rate scheduler, foreground weighting, or inference batching. These are possible later changes, not available flags. Use `best.pt` for model comparisons even if later epochs overfit.

Resume an interrupted run or extend its total epoch count:

```powershell
& $mlPython run.py train-colors --manifest color_dataset/stcray/manifest.csv --output outputs/stcray_unet_256_01 --resume outputs/stcray_unet_256_01/last.pt --epochs 100 --device cuda
```

`--epochs` is the desired total, not an additional count. Resume restores saved settings and requires the same manifest/content fingerprint and original output directory. Changed settings require a new run; the current CLI does not provide a general fine-tuning initialization flag. New runs and evaluation/prediction outputs must use new or empty directories.

**Completion check:** An auditable run with `config.json`, `data_audit.json`, `history.json`, `run_status.json`, `best.pt`, and `last.pt`; no unresolved nonfinite loss or checkpoint failures.

## 8. Step 5 — Measure validation quality and efficiency

```powershell
& $mlPython run.py evaluate-colors --manifest color_dataset/stcray/manifest.csv --checkpoint outputs/stcray_unet_256_01/best.pt --split val --examples 24 --output outputs/stcray_unet_256_val_01 --device cuda
```

The current evaluator reports normalized a,b MAE, mean chroma distance in Lab units, RGB MAE, mean per-image RGB PSNR, and improvement over a zero-chroma grayscale baseline. Metrics exclude padding and use network resolution. The chroma distance is not CIEDE2000. Existing example selection takes the first images in manifest order; add a fixed, representative validation gallery across class folders instead of relying on those examples alone.

Review part edges, small handles, thin shafts, overlapping objects, background color casts, oversaturation, and muted colors. Add class-folder summaries and foreground/ROI color error if reviewed ROIs can be established. Do not treat category-level color reconstruction as material classification.

For efficiency, add a small benchmark that records preprocessing, model inference, and complete image-to-file latency separately. Use warm-up iterations and CUDA synchronization, and report median/p95 latency, images per second, input sizes, device, precision, and peak VRAM. Set an acceptable latency target for the intended part workflow before selecting the final model; no runtime target has been provided yet.

Tune only after measuring the baseline:

1. Compare worker counts 0, 2, and 4 to identify input-loading overhead.
2. Try a larger batch if VRAM permits; compare validation quality as well as throughput.
3. Compare a separate 512 x 512 run if small part boundaries lose color detail. Reduce batch size as needed. The current CLI starts this as a new run.
4. If latency is too high, compare base channels 16 against 32, and consider implementing batched inference or inference AMP with output-quality checks.
5. If foreground quality remains poor, investigate data balance, foreground-weighted loss, or targeted training crops. Implement and test these only after measuring the failure; they are not present in the baseline.

**Completion check:** Select the configuration using validation quality and measured efficiency. Retain an experiment table containing settings, best epoch, validation metrics, latency, and observed failures.

## 9. Step 6 — Final held-out STCray evaluation

Freeze model choices first. If a later experiment wins, substitute its checkpoint in this command:

```powershell
& $mlPython run.py evaluate-colors --manifest color_dataset/stcray/manifest.csv --checkpoint outputs/stcray_unet_256_01/best.pt --split test --examples 24 --output outputs/stcray_unet_test_01 --device cuda
```

Report exact retained test counts, grouped-split protocol, aggregate and category results where implemented, grayscale-baseline improvement, representative successes/failures, and any exclusions. Do not select another model using the test report.

**Completion check:** Positive color reconstruction improvement over grayscale, acceptable validation-defined visual quality, and a reproducible final report. Do not invent an accuracy percentage or a PSNR threshold before establishing the baseline.

## 10. Step 7 — Colorize and assess our parts

1. Review the existing PNGs under `material_dataset/threats_unet/images/` and select confirmed grayscale 2D projections. If the directory contains unsuitable images, create a separate curated input directory and change the command below.
2. Check polarity, background, contrast normalization, orientation, object scale, and edge detail against the training inputs. Fix a documented preprocessing recipe using development examples before judging final part results.
3. Supply ordinary single-frame 8-bit grayscale/RGB images. The learned-color loader rejects raw 3D CT stacks and 16-bit measurements; project and normalize these separately first.
4. Run the selected checkpoint with `--style stcray`:

```powershell
& $mlPython run.py predict-colors --checkpoint outputs/stcray_unet_256_01/best.pt --input material_dataset/threats_unet/images --style stcray --output outputs/parts_stcray_unet_01 --device cuda
```

5. Review input/prediction galleries across parts and viewing angles. Measure output dimensions, background color casts, edge spill, repeatability, and latency. Use reviewed foreground masks for optional background cleanup only after checking that thin part boundaries survive.
6. Record consistency between views without assuming independent 2D predictions are geometrically consistent. Do not force the same color onto different regions just to make a gallery look uniform.

The inference code converts incoming grayscale to Lab brightness; preprocessing must follow this exact path. Do not externally normalize grayscale to a different numeric convention and assume it matches training L.

If scanner validation is good but our parts look wrong, investigate the scanner-to-CT input difference before changing the network. Collect matched target-domain references for later adaptation where possible. Without such references, label the results as qualitative learned STCray-style colorization, not verified physical material colors.

**Completion check:** Original-sized color PNGs, completed prediction `manifest.json`, a reviewed parts gallery, timing results, and documented limitations or required adaptation.

## 11. Implementation order and deliverables

| Order | Work | Existing support / work remaining | Status |
|---|---|---|---|
| 1 | Full data inventory and grouping review | `prepare-stcray` audit, similarity screening, grouping notes | Complete; identity limitations documented |
| 2 | Frozen manifests | Exclusions applied; complete sequence groups retained | Complete |
| 3 | Small real-data trial | Three GPU epochs, resume, and validation evaluation | Complete |
| 4 | Full baseline training | `train-colors`, 50 epochs | Stopped by user after epoch 25; resume epoch 26 in foreground |
| 5 | Validation and performance comparison | Existing aggregate evaluator; add representative galleries and timing | Pending |
| 6 | Final test report | Existing `evaluate-colors`; add report summaries | Pending |
| 7 | Part colorization | Existing `predict-colors`; review inputs and results | Pending |

Keep new user-facing commands behind `run.py` if audit/subset/benchmark utilities are added. Extend `color_data.py`, `learned_colors.py`, or focused helper modules as appropriate. Add meaningful checks for any new split, preprocessing, loss, or inference behavior; a new architecture is not required to start.

Proposed outputs:

```text
2D_colorization/
  STCray_data/                         original sources, preserved
  color_dataset/stcray/
    groups.csv
    manifest.csv
    manifest.audit.json
    smoke_manifest.csv
  analysis/stcray/
    data_inventory.csv
    data_audit.json
    exclusions.csv
    grouping_notes.md
    experiment_results.csv
    training_report.md
  outputs/
    stcray_unet_smoke_01/
    stcray_unet_256_01/
    stcray_unet_256_val_01/
    stcray_unet_test_01/
    parts_stcray_unet_01/
```

Start implementation with Step 1. Training begins after the data and split checks pass.

## 12. Local implementation references

- [Active project README](2D_colorization/README.md)
- [Existing learned-color operating guide](2D_colorization/docs/Learned_Colorization_Guide.md)
- [Color dataset, indexing, and Lab conversion](2D_colorization/colorization/color_data.py)
- [U-Net, training, resume, prediction, and evaluation](2D_colorization/colorization/learned_colors.py)
- [Existing learned-color tests](2D_colorization/tests/test_learned_colors.py)
- [Dataset copy report](2D_colorization/STCray_data/copy_report.json)

This plan uses the local files and runtime inspected on the date above. Older documentation saying that STCray is not yet downloaded predates the dataset now present in this workspace.
