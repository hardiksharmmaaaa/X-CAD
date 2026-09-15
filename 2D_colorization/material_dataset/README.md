# Material annotation workspace

The CSV template indexes the existing 52 viewer screenshots. It contains **no material labels**, and is intentionally rejected by training until completed.

1. Read `../docs/Deep_Learning_Colorization_Guide.md`.
2. Add varied images with verified materials, including plastic/organic examples.
3. Make one aligned single-channel uint8 PNG class mask per image: 0 background, 1 metal, 2 plastic/organic, 3 other inorganic, 255 unlabeled.
4. Copy `manifest_template.csv` to `manifest.csv`, supply mask paths, confirm object group IDs, and assign train/val/test splits by physical object or scan.
5. Validate the manifest from the project folder using the documented PyTorch interpreter:

   ```powershell
   & $mlPython run.py validate --manifest "material_dataset\manifest.csv" --require-training
   ```

The [deep-learning guide](../docs/Deep_Learning_Colorization_Guide.md) shows how to set `$mlPython`, train a model with `run.py train`, and colorize new images with `run.py predict`. The implementation is in `colorization/materials.py`; all commands start from `run.py`.

All current spanner views have one conservative provisional group. Do not divide these related views randomly between train and validation to manufacture apparent generalization. Add separate objects instead.

Do not use the prior blue color images or binary foreground masks as material ground truth.
