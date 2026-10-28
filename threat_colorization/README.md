# Threat colorization

This is the active X-CAD project. It trains a U-Net from random initialization to predict CIE Lab `a,b` color channels for a masked threat region. Its two inputs are brightness and a binary threat mask.

The saved pilot checkpoint was trained for 150 epochs on all 52 views of one hand knife. It is useful for pipeline verification, but it does not measure performance on unseen objects because that run has no validation or test split.

## Layout

```text
threat_colorization/
  run.py                         local CLI entry point
  pyproject.toml                 installable package metadata
  src/threat_colorization/
    cli.py                       prepare, validate, train, and predict
    data.py                      manifest checks and foreground preprocessing
    model.py                     RegionUNet and masked Lab loss
    color_space.py               image loading and RGB/Lab conversion
    masks.py                     SAM-assisted mask utilities
  scripts/                       annotation, audit, and report tools
  tests/                         model and preprocessing tests
  data/train_manifest.json       frozen 52-image knife manifest
  annotations/                   mask provenance and corrections
  masks/                         reviewed binary masks
  outputs/                       checkpoints and predictions
  reports/                       generated experiment reports
  weights/                       external annotation-model weights
  docs/                          research notes
```

Source code belongs in `src/threat_colorization`. Training data, model weights, outputs, and reports should never be added to that folder.

## Commands

Use a Python environment with the dependencies in `requirements.txt`.

```powershell
# Check every image/mask hash and review status
python threat_colorization/run.py validate

# Start a new run; the output directory must not exist
python threat_colorization/run.py train `
  --manifest threat_colorization/data/train_manifest.json `
  --output threat_colorization/outputs/my_run `
  --epochs 150 --size 256 --batch-size 8 --device cuda

# Apply a checkpoint to one image and reviewed mask
python threat_colorization/run.py predict `
  --checkpoint threat_colorization/outputs/region_scratch_256_seed42/final.pt `
  --input path/to/image.png `
  --mask path/to/mask.png `
  --output threat_colorization/outputs/my_prediction `
  --device cuda

python -m unittest discover -s threat_colorization/tests -v
```

`run_training.ps1` is a convenience wrapper for a fresh CUDA training run. It refuses to overwrite an existing output directory.

## Current data contract

Each manifest record binds an image and reviewed binary mask to decoded-pixel hashes. Training crops the tight mask box, performs a mask-weighted resize, pads to the requested square size, and computes loss only over threat pixels. Background pixels cannot contribute to the model input chroma or loss.

The current `train_manifest.json` is deliberately training-only. For four threats, extend the schema and loader together so every record includes a threat class, physical object/session group, and split. The split must operate on groups rather than individual views.

Historical reports can contain the former folder name `Region_Colorization_exp` in provenance strings. Those strings describe the original run and are not runtime paths.

The detailed CT research notes are in [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md).
