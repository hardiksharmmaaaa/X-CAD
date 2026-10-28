# Knife U-Net from-scratch experiment

This experiment now lives inside the main `X-CAD` repository. Its `run.py` uses the single shared package in `../2D_colorization/colorization/`; no private package copy is needed. The frozen image manifest uses relative paths and keeps the original hashes and splits. Historical logs and checkpoint metadata retain their original locations.

From `X-CAD`, validate the data with `python Colorization_newdata_exp/run.py validate-colors --manifest Colorization_newdata_exp/color_dataset/knife_manifest.csv`. Use a Python environment with PyTorch. The existing run is complete; `run_experiment.ps1` is the original training recipe, not a results viewer, and intentionally refuses to overwrite existing outputs. Its interpreter can be selected with `-Python` or `COLORIZATION_PYTHON`.

The knife dataset and this experiment were moved to D: because C: was full. All 52 source JPEGs were verified by SHA-256 before the C: knife folder was removed. Existing STCray data and checkpoints were left in place.

## Protocol

- One physical knife, different views; the baggage scene is shared.
- 36 training / 8 validation / 8 test images; 12 heuristic view groups, no group crosses splits.
- Repeated poses were grouped from visual review and chronological bursts. Grouping does not establish independent sessions; residual similarity across splits remains.
- Original ColorUNet unchanged, random initialization; no pretrained weights or STCray data.
- 150 epochs, 256 x 256, base channels 32, batch 8, AdamW learning rate 0.0003, weight decay 0.0001, seed 42, joint flips, CUDA AMP.
- Best checkpoint selected by validation normalized a,b MAE. Test evaluated after the planned run.

## Results

- Completed epochs: 150
- Selected epoch: 144
- Validation a,b MAE: 0.018286
- Test a,b MAE: 0.023402
- Grayscale baseline a,b MAE: 0.068639
- Relative test color-error reduction over grayscale: 65.9%; this is not an accuracy percentage.
- Recorded training and validation time: 2.22 minutes; excludes startup and checkpoint writing.

Same physical knife and baggage scene. Heuristically grouped held-out views, not unseen-object or independent-session performance. Scores include image background and measure scanner-color reconstruction, not material or CT color accuracy.

## Files

- `outputs/knife_scratch_256_seed42/best.pt`: selected checkpoint
- `outputs/knife_scratch_256_seed42/last.pt`: final checkpoint with resume state
- `color_dataset/knife_manifest.csv`: frozen split
- `analysis/experiment_protocol.json`: grouping, settings, limitations
- `analysis/train_scratch.log`: training log
- `analysis/results.html`: all eight test comparisons
- `analysis/test_comparisons.jpg`: comparison contact sheet
- `outputs/knife_scratch_test/metrics.json`: held-out reconstruction metrics

Inference style: `knife_xray`. This checkpoint only knows the knife dataset style.
