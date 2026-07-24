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
