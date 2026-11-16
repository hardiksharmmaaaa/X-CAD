# colorization_Final — Knife Threat Colorization Pipeline

> **Current demo:** Use [README_STREAMIT.md](README_STREAMIT.md) for the knife/wrench
> UI, laptop setup, model provenance, and local asset transfer. The sections below
> describe an older training workflow. Despite its historical "paired" terminology,
> that trainer learns from X-ray brightness and masks, not registered CT-to-X-ray
> pairs. Its descriptions of exact CT colors are not validated accuracy claims.

**Goal**: Generate synthetic CT projections colorized to match your real X-ray appearance ("scanner blue" style).

**Approach**: Supervised RegionUNet fine-tuning — NOT unpaired CycleGAN/CUT.

```
Your Data                          Pipeline                          Output
─────────────────────────────────────────────────────────────────────────────
CT Volume (.nii/.mha)        →  DRR Projection (50 views)    →  Grayscale CT projections
                                                                      ↓
Your 50+ Real X-rays  ──────→  Paired Manifest (CT↔X-ray↔Mask)  →  RegionUNet fine-tune
(color photos)                (same threat, diff orientations)     (from STCRay pretrained)
                                                                      ↓
Binary Threat Masks    ─────→  Mask-weighted Lab a,b loss       →  Synthetic colorized
(0/255 PNG, reviewed)                                                      dataset
```

---

## Why This Works (and CycleGAN Doesn't)

| Your Data | Method | Result |
|-----------|--------|--------|
| **Paired**: Same knife in CT + X-ray | **RegionUNet (supervised)** ✅ | Learns exact brightness→color mapping |
| Unpaired: Different objects | CycleGAN/CUT ❌ | Learns distribution, not your knife's colors |

**STCRay pretrained model** (`models/stcray_pretrain_best.pt`) provides the "scanner blue" prior.
Your **50 paired samples** adapt it to **your specific knife's exact colors**.

---

## Directory Structure

```
colorization_Final/
├── run_pipeline.py              # Main entry point (run this)
├── requirements.txt
├── README.md                    # This file
├── src/
│   └── threat_colorization/     # Core RegionUNet code (copied from threat_colorization/)
│       ├── __init__.py
│       ├── cli.py               # Original prepare/validate/train/predict
│       ├── data.py              # Manifest + mask-weighted preprocessing
│       ├── model.py             # RegionUNet + masked Lab L1 loss
│       ├── color_space.py       # RGB↔Lab conversion
│       └── masks.py             # SAM utilities
├── scripts/
│   ├── drr_projection.py        # CT volume → DRR projections (from DL_Proj)
│   ├── create_paired_manifest.py # Build paired manifest from your data
│   ├── finetune_knife.py        # Fine-tune STCRay model on your 50 pairs
│   └── generate_synthetic.py    # Colorize new CT views with fine-tuned model
├── data/                        # Manifests (auto-created)
├── models/                      # Checkpoints (PUT STCRay PRETRAINED HERE)
├── projections/                 # Generated CT projections (auto-created)
├── masks/                       # Projected support masks (auto-created)
├── paired_data/                 # YOUR TRAINING DATA (YOU POPULATE THIS)
│   ├── projections/             # 50 CT projection PNGs (grayscale)
│   ├── xrays/                   # 50 real X-ray PNGs (color, same names)
│   └── masks/                   # 50 binary mask PNGs (0/255, same names)
├── outputs/                     # Training outputs (auto-created)
└── synthetic_outputs/           # Generated synthetic dataset (auto-created)
```

---

## Quick Start

### 1. Install Dependencies
```bash
cd colorization_Final
pip install -r requirements.txt
# Ensure PyTorch with CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 2. Copy STCRay Pretrained Checkpoint
```bash
# From the completed UNET_exp run:
cp ../UNET_exp/runs/stcray_v1/models/stcray_pretrain/best.pt models/stcray_pretrain_best.pt
```

### 3. Prepare Your Paired Data
Place your 50+ samples in `paired_data/` with **matching filenames**:

```
paired_data/
├── projections/    # view_001.png, view_002.png, ... (CT DRR, grayscale)
├── xrays/          # view_001.png, view_002.png, ... (real X-ray, color)
└── masks/          # view_001.png, view_002.png, ... (binary 0/255)
```
- All three folders: **same stem names** (e.g., `view_001.png` in each)
- Masks: **reviewed**, binary (0=background, 255=threat), same resolution as X-rays
- X-rays: color photos of the **same physical knife** at matching orientations

### 4. Run Full Pipeline
```bash
# If you have CT volume and want to generate projections:
python run_pipeline.py --step all --volume path/to/knife.nii.gz --views 50

# If you already have projections in paired_data/projections/:
python run_pipeline.py --step manifest
python run_pipeline.py --step train
python run_pipeline.py --step generate
```

### 5. Results
- **Synthetic dataset**: `outputs/synthetic_knife_dataset/view_XXX/`
  - `colorized_white.png` — white background, only threat colorized
  - `colorized_rgba.png` — RGBA with alpha mask
  - `original_ct.png` — input CT projection
  - `metadata.json` — provenance

---

## Step-by-Step Breakdown

### Step 1: Generate CT Projections (if you have volume)
```bash
python run_pipeline.py --step project \
    --volume ../CT_Volumes/pocketknife-images/PocketKnife2.vol \
    --views 50 \
    --intensity-kind arbitrary \
    --method line_integral
```
- Outputs: `projections/knife_views/proj_view_XXX_yaw_YYdeg_preview.png`
- Also generates `_support_mask.png` (projected 3D mask if provided)

### Step 2: Create Paired Manifest
```bash
python run_pipeline.py --step manifest
```
- Reads `paired_data/{projections,xrays,masks}/`
- Validates matching filenames, dimensions, mask correctness
- Creates `data/knife_paired_manifest.json` with train/val/test split (70/15/15)

### Step 3: Fine-Tune Model
```bash
python run_pipeline.py --step train \
    --epochs 50 --batch-size 8 --lr 1e-4 --patience 15
```
- Loads `models/stcray_pretrain_best.pt` (STCRay pretrained)
- Trains on paired data with masked Lab a,b L1 loss
- Saves best checkpoint: `outputs/knife_finetune/best.pt`
- Early stopping on validation MAE

### Step 4: Generate Synthetic Dataset
```bash
python run_pipeline.py --step generate
```
- Runs fine-tuned model on all projections in `projections/knife_views/`
- Uses corresponding masks from `masks/knife_views/`
- Outputs colorized images to `outputs/synthetic_knife_dataset/`

---

## Key Technical Details

### RegionUNet Input/Output
- **Input**: 2 channels — [L/50 - 1, binary_mask] at 256×256
- **Output**: 2 channels — [a/128, b/128] (tanh activated)
- **Loss**: Per-image masked L1 on threat pixels only

### Mask-Weighted Preprocessing (`pack_region`)
1. Crop to tight threat bounding box
2. Resize preserving aspect ratio (mask-weighted → no background leakage)
3. Pad to 256×256 with neutral L=50 (white), mask=0
4. Target: Lab a,b normalized to [-1, 1] range

### Why STCRay Pretrained?
- 10K+ STCRay threat crops with masks + color
- Learns "scanner appearance" (blue/dark-blue) as prior
- Your 50 samples only need to adapt colors, not learn from scratch

### Transfer Learning Config
- LR: 1e-4 (10× lower than STCRay pretraining LR of 3e-4)
- Frozen: Nothing — full fine-tune (your data is paired, strong signal)
- Early stopping: 15 epochs patience on validation MAE

---

## For Next Threat (Wrench, Gun, etc.)

1. **Copy this entire folder**:
   ```bash
   cp -r colorization_Final colorization_Final_wrench
   cd colorization_Final_wrench
   ```

2. **Replace paired_data/** with wrench data:
   ```
   paired_data/
       projections/    # wrench CT views
       xrays/          # wrench real X-rays (same names)
       masks/          # wrench masks (reviewed)
   ```

3. **Run pipeline** (reuses STCRay pretrained):
   ```bash
   python run_pipeline.py --step all --volume path/to/wrench.nii.gz
   ```

4. **Model checkpoint**: `outputs/wrench_finetune/best.pt`

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| "No matching mask for X" | Ensure `paired_data/masks/` has same stem names as `xrays/` |
| "Mask must contain threat AND background" | Re-create mask — must not be all 0 or all 255 |
| "CUDA out of memory" | Reduce `--batch-size` to 4 or 2 |
| "Validation MAE not improving" | Check mask alignment; increase `--patience` |
| "Projection preview looks wrong" | PNGs are contrast-stretched; use `.npy` for quantitative work |

---

## Files You Must Provide

| File | Location | Description |
|------|----------|-------------|
| CT volume | `--volume` arg | .nii/.nii.gz/.mha/.mhd/.nrrd |
| 3D mask (optional) | `--mask-volume` arg | Same grid as CT, for support mask projection |
| Real X-rays | `paired_data/xrays/` | 50+ color PNGs, same knife, diff orientations |
| Binary masks | `paired_data/masks/` | 50+ reviewed 0/255 PNGs, same names as X-rays |

---

## References

- **RegionUNet**: `src/threat_colorization/model.py`
- **Preprocessing**: `src/threat_colorization/data.py` (`pack_region`)
- **STCRay Experiment**: `../UNET_exp/stcray_experiment.py` (source of pretrained model)
- **DRR Projection**: `scripts/drr_projection.py` (from `DL_Proj/src/project4/projection/drr.py`)
- **Lab Color Space**: `src/threat_colorization/color_space.py` (D65 white point)

---

## License / Provenance

This pipeline assembles components from X-CAD:
- `threat_colorization/` — RegionUNet, masked Lab loss, preprocessing
- `UNET_exp/` — STCRay pretraining, transfer learning protocol
- `DL_Proj/` — DRR projection, CT volume handling

All code is research/experimental. No medical/regulatory claims.
