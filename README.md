# X-CLAD — X-ray Concealed-item Localization and Detection

Synthetic data generation for airport security X-ray baggage screening.

## Structure

| Directory | Description |
|---|---|
| [`v1/`](./v1) | Original SDXL-based inpainting pipeline (Gradio app, notebook) |
| [`v2/`](./v2) | **SOTA pipeline** with FLUX.1 Fill / SD 3.5, CAR, BOM, LoRA fine-tuning, MIX augmentation, evaluation suite |

## Quick Start (v2)

```bash
cd v2
pip install -r requirements.txt
python gradio_app.py
```

See [`v2/README.md`](./v2/README.md) for full documentation.

## Baggage Studio and learned U-Net colorization

The interactive React/Python application lives in
[`Colorization_newdata_exp/analysis/app/`](Colorization_newdata_exp/analysis/app/README.md).
It uploads a threat and baggage scan, runs the existing learned-color U-Net,
provides editable cutouts and placement, and exports a synthetic composite.

From that app folder in PowerShell, run `./start.ps1 -Python <your-ML-python>`
and open `http://127.0.0.1:8000`. See its README for dependencies, development,
tests, and model configuration.

The shared model source, training, inference and evaluation commands live in
[`2D_colorization/`](2D_colorization/README.md). The knife experiment and frozen
split are documented in [`Colorization_newdata_exp/`](Colorization_newdata_exp/README.md).

**Model weights and image datasets are local inputs, not included in this branch.**
Supply the trained `best.pt` at
`Colorization_newdata_exp/outputs/knife_scratch_256_seed42/best.pt`, or configure
`COLORIZATION_CHECKPOINT`. The checkpoint must contain the `knife_xray` style.
The pocketknife test runner generates local predictions and comparison galleries;
generated images, raw volumes, application storage, and installed dependencies
are excluded from source control.
