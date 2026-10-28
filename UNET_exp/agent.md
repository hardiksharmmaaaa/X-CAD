# UNET Transfer Learning Experiment for Multi-Threat X-Ray Colorization

## Current STCray rerun (12 October 2026)

The new experiment is isolated in `runs/stcray_v1/`. It trains **RegionUNet from
random initialization on STCray**, then compares STCray initialization against
fresh initialization on the local knife and wrench data. The historical experiment
below used a knife checkpoint, **not STCray**, and its results must not be attributed
to the new run.

- Entry point: `stcray_experiment.py`; resume with
  `python UNET_exp/stcray_experiment.py run --output UNET_exp/runs/stcray_v1`
  from the workspace root, using a Python environment with PyTorch/CUDA.
- Frozen settings and split counts: `runs/stcray_v1/protocol.json` and
  `split_audit.json`. Source pretraining has 10,389 train, 6,556 validation, and
  16,555 official-test images after the additional exclusions. Named object
  bag variants stay together; timestamp identities remain unresolved. Some
  classes have no train or validation coverage, explicitly listed in the audit.
- Validation selects `models/stcray_pretrain/best.pt`; early stopping and a
  plateau learning-rate scheduler monitor fitting. `last.pt` includes optimizer,
  scheduler, scaler and RNG state for resume. Source pretraining uses seed 42;
  each target comparison uses seeds 42, 123 and 2026 with equal training settings.
- Local splits are chronological with unused boundary views. They measure
  **same-object views**, not independent-object performance, and have previously
  been inspected. They are not a new blind benchmark.
- **Mask correction:** the historical wrench masks included the suitcase.
  `review_wrench_masks.py` generated brightness-only proposals; all 50 were
  visually reviewed by Codex, with 11 geometry corrections. The accepted masks
  and their provenance are in `target_manifests_reviewed.json` and
  `protocol_amendment_masks.json`. Original masks/manifests remain untouched.
  These are reviewed research masks, not certified pixel-perfect annotations.
- Quantitative test scoring happens after all checkpoints are locked. Baselines
  include grayscale, training-median color, and a training-only brightness/color
  lookup. Test results must not select model settings or the displayed seed.
- Final report, when complete: `runs/stcray_v1/report/result_with_analysis.html`.
  This includes all local test views, CT rendering comparisons, learning curves,
  and evenly spaced plus worst-error STCray examples. CT inputs are **viewer
  renderings with no color reference**; their colors do not establish material
  accuracy. Training status is in each model's `status.json`; completion is
  recorded only after evaluation/reporting in the run's `completed.json`.

The prior claim that the knife test confirmed a transfer advantage is invalid:
all 12 historical knife test images were already in the source checkpoint's
training set. The historical wrench scores also include suitcase pixels because
of the old masks. They are not comparable to the corrected object-only rerun.

## Historical knife-pretrained experiment

## Experiment Overview

This experiment evaluates **transfer learning vs. from-scratch training** for U-Net based threat colorization on 4 threat classes. We compare:

1. **Pretrained U-Net**: Initialize from the pocket knife checkpoint (trained on 52 views), fine-tune on new threat data
2. **Fresh U-Net**: Random initialization, train from scratch on new threat data only

**Protocol:** both U-Nets are *trained* only on **colored threat X-rays**; *testing* runs on the
**CT volume slices** of the same threat (inference-only, never trained on). CT slices are
grayscale, so they carry no color reference — `result.html` therefore compares the two
colorizations visually (three panels per slice: CT input → pretrained → fresh).

## Threat Classes (4 Total)

| Threat Class | Training data (colored X-rays) | Test data (CT volume) | Status |
|--------------|-------------------------------|------------------------|--------|
| Pocket Knife | `Colorization_newdata_exp/knife-xray` (52 views) | `CT_Volumes/pocketknife-images/` (50 slices) | **Baseline source + Threat 1 — fully tested** |
| Wrench | `UNET_exp/wrench_Xray/wrench/` (50 colored X-rays) | `CT_Volumes/wrench-images/` (24 unique slices) | **New Threat 2 — pipeline tested end-to-end** |
| Threat 3 | User-provided colored X-rays | User-provided CT volume | **New Threat 3 — pending data** |
| Threat 4 | User-provided colored X-rays | User-provided CT volume | **New Threat 4 — pending data** |

## Data Structure

```
UNET_exp/
├── agent.md                    # This file
├── prepare_threat_data.py      # Step 1: manifests + auto-masks (+ CT test manifests)
├── train_transfer.py           # Step 2: fine-tune pretrained U-Net
├── train_fresh.py              # Step 3: train fresh U-Net from scratch
├── evaluate_comparison.py      # Step 4: metrics + 3-panel result.html (CT test sets)
├── run_pipeline.py / .ps1      # One-command orchestration of steps 1-4
├── test_html_builder.py        # Smoke test for the HTML writer (both reference modes)
├── check_outputs.py            # Sanity checker for result.html + metrics
├── result.html                 # Output: 3-panel comparison per threat
├── wrench_Xray/wrench/         # Colored wrench X-ray training images
├── data/
│   ├── threat_manifests/       # wrench.json, pocket_knife.json (train/val/test)
│   │                           # wrench_ct.json, pocket_knife_ct.json (CT test, all split=test)
│   └── masks/                  # Per-set masks: wrench/, wrench_ct/, pocket_knife_ct/, ...
├── outputs/
│   ├── pretrained/             # Fine-tuned checkpoints per threat (pocket_knife/, wrench/)
│   └── fresh/                  # From-scratch checkpoints per threat
└── reports/
    └── comparison/             # Per-threat metrics.json + panel/triptych images
```

## Pipeline Steps

### 1. Prepare Threat Data (`prepare_threat_data.py`)
- **Training set** (`--xray-dir <colored X-rays>`): frozen manifest with image/mask paths,
  SHA-256 hashes, threat label, session groups, and **group-based train/val/test splits**
- **CT test set** (`--xray-dir <CT volume dir> --all-test`): same manifest format but every
  record is `split=test` — an inference-only set that is never trained on; written to a
  separate `<threat>_ct.json` manifest with its own mask directory
- Masks: user-provided, or auto-generated (uniform-background threshold first, SAM fallback)
- **Data hygiene**: exact pixel-hash duplicates are dropped, and so are *near*-duplicates —
  images whose mean pixel diff vs an already-kept image (on a 1/8-resolution copy) is below
  `--near-dup-threshold` (default 0.5, `0` disables). This catches re-exported CT slices that
  differ only in a burned-in annotation (verified to drop nothing on either X-ray training set)

### 2. Train Pretrained U-Net (`train_transfer.py`)
- Load pocket knife checkpoint (`threat_colorization/outputs/region_scratch_256_seed42/final.pt`)
- Replace final head if needed, freeze encoder optionally
- Fine-tune on new threat training data
- Save checkpoint per threat in `outputs/pretrained/<threat>/`

### 3. Train Fresh U-Net (`train_fresh.py`)
- Random initialization (same architecture: RegionUNet, base_channels=32)
- Train from scratch on new threat training data only
- Save checkpoint per threat in `outputs/fresh/<threat>/`

### 4. Evaluate & Compare (`evaluate_comparison.py`)
- For every threat with both checkpoints, run inference on its **CT test set**
  (`--all-threats` prefers `<threat>_ct.json`, falls back to `<threat>.json`)
- Generate `result.html` with 3 panels per test slice:
  1. **CT slice (input)** — original grayscale slice, cropped to threat ROI
  2. **Pretrained U-Net colorization**
  3. **Fresh U-Net colorization**
- Because grayscale inputs have **no color reference**, the metrics are descriptive, not
  accuracy scores: mean output chroma per model (mean |ab| inside the threat mask, Lab 0–128)
  and model disagreement; the winner badge reads **"Compare visually"** (yellow)
- Panels are saved as JPEG (`--panel-max 1024`, `--panel-quality 90`) plus a combined
  triptych board per image — large CT slices stay manageable on disk
- `--reference color` restores the quantitative mode (masked Lab ab MAE vs a grayscale
  baseline, per-image win counts, green winner border) for test sets that *do* have color
  ground truth; `--reference auto` (default) picks the mode by sampling input ROI chroma
  (< 2.0 → no color reference)

## Key Design Decisions

### Manifest Schema (Extended from threat_colorization)
```json
{
  "version": 2,
  "purpose": "multi_threat_transfer_experiment",
  "threat": "wrench",
  "split_policy": "Group-based (heuristic view bursts); whole groups assigned to splits...",
  "split_counts": {"train": 35, "val": 5, "test": 10},
  "records": [
    {
      "id": "000",
      "threat": "wrench",
      "image": "UNET_exp/wrench_Xray/wrench/20261006_104321_039_1.jpg",
      "mask": "UNET_exp/data/masks/wrench/20261006_104321_039_1.png",
      "image_sha256": "...",
      "mask_sha256": "...",
      "status": "pending",
      "group_id": "wrench_session_01",
      "split": "train",
      "width": 512,
      "height": 512
    }
  ]
}
```

> **Path resolution:** every `image`/`mask` path in a v2 manifest is relative to the
> **X-CAD workspace root** (the parent of both `UNET_exp/` and `threat_colorization/`),
> e.g. `UNET_exp/wrench_Xray/wrench/...`. Consumers call `resolve_records()` to convert
> them to absolute paths before touching `RegionDataset`, which otherwise resolves
> paths against the `threat_colorization/` package root.

> **CT test manifests** (`<threat>_ct.json`) use the same schema with `--all-test`:
> `split_policy` says "Inference-only test set" and every record is `split=test`.

### Training Configuration (Shared)
- **Architecture**: RegionUNet (2 input channels: L/50-1 + binary mask → 2 output: a/128, b/128)
- **Resolution**: 256×256 (mask-weighted resize, aspect-preserving padding)
- **Loss**: Mean per-image threat-pixel Lab ab L1
- **Optimizer**: AdamW, lr=3e-4 fresh / 1e-4 transfer, weight_decay=1e-4
- **Batch size**: 8
- **Augmentation**: Joint horizontal/vertical flips
- **Seed**: 42 (reproducible)
- **Device**: CUDA (AMP enabled)

### Transfer Learning Specifics
- Load pretrained `RegionUNet` weights
- **Option A**: Freeze encoder (down blocks), train only decoder + head
- **Option B**: Full fine-tune with lower LR (1e-4)
- Default: **Option B** (full fine-tune) for maximum adaptation

### Evaluation Protocol
- **Primary test (the deliverable)**: CT volume slices, prepared with `--all-test`
  (`split=test`, never seen in training/validation). Grayscale inputs → no color accuracy
  metric exists → three panels judged visually, with output chroma and model disagreement
  shown for reference.
- **Training-time validation (held-out colored X-rays)**: group-based split, masked ROI
  Lab ab MAE vs the grayscale baseline, per-image win counts. This is what validated the
  harness (see test log); it is not part of the current deliverable.
- **Baseline** (color mode only): grayscale (ab=0) reconstruction error.

## Usage

One command per threat — prepare both sets, train both U-Nets, evaluate on the CT volume,
and write `result.html`:

```bash
# New threat: colored X-rays for training + CT volume slices for testing:
python run_pipeline.py --threat <name> --xray-dir <colored-xray-folder> \
    --test-dir ../CT_Volumes/<name>-images --generate-masks

# The wrench data that ships here:
python run_pipeline.py --threat wrench --xray-dir wrench_Xray/wrench \
    --test-dir ../CT_Volumes/wrench-images --generate-masks

# Imported masks that were already reviewed upstream:
python run_pipeline.py --threat <name> --xray-dir <dir> --mask-dir <dir> --assume-reviewed

# Options: --epochs-pretrained 100 --epochs-fresh 150 --skip-prepare --skip-train
#          --freeze-encoder --device cuda
```

Step 4 always rebuilds the **master** `result.html` via `--all-threats`, so running a new
threat adds its section without dropping the others.

Individual steps (also available separately):

```bash
# Training manifest (colored X-rays, group splits):
python prepare_threat_data.py prepare --threat wrench --xray-dir wrench_Xray/wrench \
    --manifest-out data/threat_manifests/wrench.json --generate-masks
python prepare_threat_data.py validate --manifest data/threat_manifests/wrench.json

# CT test manifest (inference-only, every record split=test):
python prepare_threat_data.py prepare --threat wrench --xray-dir ../CT_Volumes/wrench-images \
    --manifest-out data/threat_manifests/wrench_ct.json --mask-dir data/masks/wrench_ct \
    --generate-masks --all-test

python train_transfer.py --threat wrench --manifest data/threat_manifests/wrench.json \
    --pretrained ../threat_colorization/outputs/region_scratch_256_seed42/final.pt \
    --output outputs/pretrained/wrench --epochs 100
python train_fresh.py --threat wrench --manifest data/threat_manifests/wrench.json \
    --output outputs/fresh/wrench --epochs 150

# Single-threat evaluation on the CT test set (auto-detects "no color reference"):
python evaluate_comparison.py --threat wrench --manifest data/threat_manifests/wrench_ct.json \
    --pretrained outputs/pretrained/wrench/final.pt --fresh outputs/fresh/wrench/final.pt \
    --output reports/comparison/wrench --result-html result.html

# Rebuild one master result.html from every threat that has both checkpoints:
python evaluate_comparison.py --all-threats --result-html result.html
```

PowerShell wrapper (defaults: `..\<threat>_Xray\<threat>` for training data and
`..\CT_Volumes\<threat>-images` for the CT test set — pass `-XrayDir`/`-TestDir` otherwise):

```powershell
run_pipeline.ps1 -Threat wrench -GenerateMasks
run_pipeline.ps1 -Threat wrench -XrayDir wrench_Xray\wrench -TestDir ..\CT_Volumes\wrench-images
```

## Test log (pipeline verified end-to-end)

| Stage | Command | Result |
|-------|---------|--------|
| Prepare (train) | `prepare_threat_data.py prepare` on `wrench_Xray/wrench` (53 colored X-rays) | 50 records (3 duplicates skipped), threshold auto-masks, 35/5/10 split |
| Prepare (train) | same on the 52 colored knife X-rays + reviewed masks | 52 records; `validate` passed all hashes/status |
| Train transfer | 100 epochs each (wrench / pocket_knife) | final ROI ab MAE 0.03180 / 0.0419 |
| Train fresh | 150 epochs each (wrench / pocket_knife) | final ROI ab MAE 0.04346 / 0.0580 |
| Validate harness | held-out X-ray test splits (`--reference color`) | wrench: pre 0.03753 / fresh 0.03977 / gray 0.11953 (pretrained 9/10); pocket_knife: pre 0.06039 / fresh 0.07248 / gray 0.19947 (pretrained 12/12) |
| Prepare (CT) | `prepare ... --all-test` on `CT_Volumes/wrench-images` (99 files) | **24 unique records** — 72 near-dup re-exports + 2 exact duplicates + 1 maskless `.tif` dropped; all `split=test` |
| Prepare (CT) | same on `CT_Volumes/pocketknife-images` (50 files) | 50 records, all unique, all `split=test` (near-dup check drops nothing here) |
| Evaluate (CT) | `--all-threats --split test`, `--reference auto` | detection: input ROI chroma 0.53 / 0.26 → `reference=none` for both. **wrench**: pre chroma 37.8 / fresh 33.4 / disagreement 11.2. **pocket_knife**: pre 35.9 / fresh 36.6 / disagreement 7.3 |
| result.html | master rebuild (run_pipeline step 4 = `--all-threats`) | 2 threats, 74 figures × 3 panels, all 222 image links resolve |
| Tests | `test_html_builder.py` (both reference modes), `check_outputs.py result.html` ×2 | PASSED |

**wrench outcome:** the two models diverge noticeably on CT slices (disagreement 11.2, and
per-slice chroma gaps up to 29) — the panels are the judgment; the fresh model is generally
less chromatic than the pretrained one (33.4 vs 37.8 mean).

**pocket_knife outcome:** the models agree closely (disagreement 7.3, mean chroma 35.9 vs
36.6) — visually near-equivalent colorization on knife CT slices.

**Training-time validation (superseded as the deliverable test):** on held-out colored
X-rays the pretrained model won 9/10 wrench and 12/12 pocket_knife images (both ~3× better
than the grayscale baseline). The knife margin is expected — the base checkpoint was
originally trained on those same 52 views — and confirms the harness detects a real
transfer advantage when one exists.

**wrench CT-volume note:** `CT_Volumes/wrench-images/` ships 99 files but only **24 unique
slices** — the export contains each slice ~4×, differing solely in a sparse burned-in
annotation (~1000 of 5.5M pixels). The near-duplicate filter keeps the first occurrence of
each; `prepare` reports every dropped file in its warning list.

## Expected Outcomes

| Scenario | Hypothesis |
|----------|------------|
| Pretrained > Fresh | Transfer helps when new threat data is limited (<50 views) |
| Fresh > Pretrained | Fresh wins when new threat has ample data (>100 views) or very different appearance |
| Similar | Both converge to similar performance with sufficient data |

On CT-volume tests there is no ground truth, so "better" is a visual judgment of which
colorization looks more plausible/consistent — the yellow badge never claims a winner.

## Limitations & Notes

- Pocket knife checkpoint trained on **single object, single baggage scene** — not diverse
- CT slices are **grayscale**: testing on them is qualitative by construction (no color
  reference) — chroma/disagreement numbers are descriptive, not accuracy
- Only **colored** X-rays belong in `--xray-dir` for training; grayscale CT slices would
  make the model learn to output nothing
- Masks are **threshold/SAM-assisted + manual review**, not pixel-perfect; CT test masks
  are `pending` (training does not enforce `reviewed`; `validate` reports it)
- Evaluation measures **scanner color reconstruction** on X-rays, not material/CT color accuracy
- Group-based splits mitigate but don't eliminate view similarity leakage

## Artifacts to Preserve

- All manifests (frozen, hashed): training manifests **and** `<threat>_ct.json` test manifests
- Checkpoints (best.pt, final.pt, config.json, history.json)
- Per-threat comparison reports (`reports/comparison/<threat>/metrics.json` + panels)
- Master `result.html` for side-by-side visual inspection
