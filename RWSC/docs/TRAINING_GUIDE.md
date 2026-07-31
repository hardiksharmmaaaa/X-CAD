# Training Guide: RWSC-Fusion Reproduction (Paper Section 4.2)

## Prerequisites

- Python 3.10+
- PyTorch 2.0+
- GPU with 8GB+ VRAM (recommended: RTX 3080 or better)
- 12,000+ baggage X-ray images (e.g., SIXray, OPIXray)
- 60+ isolated prohibited item images (15 categories)

## Data Preparation

### Step 1: Collect Images

The paper uses a private dataset. For reproduction, use public datasets:

- **SIXray**: 10,000+ baggage X-ray images with prohibited items
- **OPIXray**: X-ray images with occluded prohibited items
- **GDXray**: X-ray images for security

Place images in:
```
data/
├── raw/
│   ├── baggage/         # 12,000+ baggage X-ray images
│   └── items/           # 60+ isolated item images (per category folders)
```

### Step 2: Generate Training Pairs

```bash
python RWSC/scripts/prepare_data/generate_pairs.py \
    --baggage_dir data/raw/baggage \
    --item_dir data/raw/items \
    --output_dir data/processed \
    --num_pairs 12000 \
    --image_size 256
```

This implements the paper protocol:
- Resize baggage images to 256×256
- Pad items to 256×256 with white [255,255,255]
- Place items using activation-map-guided locations
- Generate binary masks
- Create train/val/test split (80/10/10)

## Training

### Single GPU

```bash
cd RWSC
python -m scripts.training.train_rwsc \
    --baggage_dir data/processed/baggage \
    --item_dir data/processed/threat \
    --pairs_file data/processed/pairs.json \
    --output_dir model/checkpoints \
    --batch_size 8 \
    --epochs 100 \
    --lr 1e-4 \
    --image_size 256
```

### Multi-GPU (DDP)

```bash
torchrun --nproc_per_node=4 -m scripts.training.train_rwsc \
    --baggage_dir data/processed/baggage \
    --item_dir data/processed/threat \
    --pairs_file data/processed/pairs.json \
    --output_dir model/checkpoints \
    --batch_size 8 \
    --epochs 100 \
    --lr 1e-4
```

### Resume Training

```bash
python -m scripts.training.train_rwsc \
    ... (same args) \
    --resume model/checkpoints/checkpoint_epoch_50.pth
```

## Validation

During training, validation metrics (QE, Qabf, EI, PSNR) are computed every epoch.

Manual evaluation:
```bash
python -m scripts.evaluation.compute_metrics \
    --pairs data/processed/test_pairs.json \
    --results data/processed \
    --output evaluation_results.json
```

## Expected Training Time

| GPU | Resolution | Batch Size | Time/Epoch | Total (100 epochs) |
|-----|-----------|------------|------------|-------------------|
| RTX 3090 | 256×256 | 8 | ~3 min | ~5 hours |
| RTX 4090 | 256×256 | 16 | ~1.5 min | ~2.5 hours |
| A100 80GB | 256×256 | 32 | ~45 sec | ~1.25 hours |

## Loss Monitoring

Monitor via TensorBoard:
```bash
tensorboard --logdir model/checkpoints/runs
```

Expected loss trajectory:
- L_total: starts ~3-4, converges to ~0.5-1.0
- L_LL: starts ~0.8, converges to ~0.1-0.2
- L_CSD: starts ~0.6, converges to ~0.05-0.1
- L_recon: starts ~2.0, converges to ~0.3-0.5

## Export for Inference

```bash
# Export to TorchScript
python -c "from rwsc_fusion.inference import export_torchscript; export_torchscript('model/checkpoints/best_model.pth', 'model/checkpoints/model.ts')"

# Export to ONNX
python -c "from rwsc_fusion.inference import export_onnx; export_onnx('model/checkpoints/best_model.pth', 'model/checkpoints/model.onnx')"
```