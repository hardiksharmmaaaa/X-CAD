# STCray U-Net execution report

Date: 17 September 2026

The background trainer was stopped at the user's request during epoch 26 so
training can be resumed with visible terminal logs. `last.pt` was loaded and
verified after stopping: 25 completed epochs, with optimizer and random state
available for resume. Best validation a,b MAE is 0.02087883 at epoch 24. Resume
from epoch 26; the interrupted partial epoch is rerun. The saved process is no
longer running. The launch details below describe the original background run.

Startup validation of all
45,291 retained images passed. Epoch 1 reached batch 100 of 2,379 with finite
training a,b MAE 0.07019, active GPU use, and an empty error log. This is a launch
verification snapshot; use the live status/logs below for current progress.
Completion and full-dataset accuracy have not yet been established.

## Data

| Partition | Images | Groups |
|---|---:|---:|
| Train | 19,028 | 47 |
| Validation | 9,708 | 20 |
| Test, held out from optimization and model selection | 16,555 | 90 |

The input has 46,642 JPEG images. The index excludes 463 exact duplicates and
888 training images in groups overlapping test data, for 45,291 retained images.
All images decoded successfully. No source files were changed.

See [audit summary](preparation_01/data_audit.json),
[inventory](preparation_01/data_inventory.csv),
[exclusions](preparation_01/exclusions.csv), and [grouping notes](grouping_notes.md).
The conservative split reserves whole sequences, giving 33.8% validation among
retained development images. Wrench has no independent validation group; 3D-gun
validation has only 12 images. Groups do not establish physical-object identity.

Frozen manifest fingerprint:

```text
0cc8194211a7f49aacc043dae2f632838f300b40850f2c8ac4fa0f5b143d1bac
```

## Preflight and real-data trial

All 33 project tests passed, covering color conversion, padding, split isolation,
checkpoint compatibility, CPU/GPU training, and resume. The final filename-parser
adjustment also passed all four STCray-specific tests. See [test log](preflight_tests.log).

The real-data trial used 334 training images and 671 validation images in whole
groups drawn from the frozen development partitions. No test images were used.

| Epoch | Train a,b MAE | Validation a,b MAE | Epoch seconds |
|---|---:|---:|---:|
| 1 | 0.07507 | 0.06403 | 12.17 |
| 2 | 0.05856 | 0.06224 | 12.83 |
| 3, resumed | 0.05533 | 0.05881 | 11.79 |

Peak allocated CUDA memory was approximately 1,860 MiB during the trial; this
excludes other processes and reserved GPU memory. The trial evaluation reported
normalized a,b MAE 0.05881 versus grayscale 0.08496 (30.8% lower error), RGB MAE
0.04229, and mean image RGB PSNR 22.67 dB. These are trial-subset results only.
The inspected comparison preserves structure and predicts colors, with muted
and inaccurate regions still visible after this short run.

Artifacts: [trial history](../../outputs/stcray_unet_smoke_01/history.json),
[trial metrics](../../outputs/stcray_unet_smoke_val_01/metrics.json), and
[comparison: grayscale / prediction / reference](../../outputs/stcray_unet_smoke_val_01/comparison_000000.png).

## Full run and monitoring

Interpreter: `C:\Users\Anigma_PC\anaconda3\envs\qwen_VL\python.exe`  
Device: NVIDIA GeForce RTX 4090; PyTorch 2.5.1+cu118  
Architecture: ColorUNet, 7,849,378 parameters  
Output: `outputs/stcray_unet_256_01/`

Settings: 50 epochs, 256 x 256 letterboxed input, batch size 8, base channels 32,
AdamW at learning rate 0.0003 and weight decay 0.0001, joint horizontal/vertical
flips, CUDA AMP, seed 42, workers 0. The smoke run did not use flips; representative
source contact sheets support geometric flip augmentation for this baseline.
OMP/MKL thread counts are 4; OpenBLAS threads are 1.

The process is hidden and independent of the interactive command. Read its PID,
start time, exact arguments, and log locations in [launch record](training_launch.json).
An initial PowerShell launcher failed due to duplicate `Path`/`PATH` environment
keys; it did not start a trainer. The successful Python launcher normalized the
environment keys and created a hidden process. This did not change training settings.

From the active `2D_colorization` folder, monitor:

```powershell
Get-Content analysis/stcray/full_train.stdout.log -Tail 20 -Wait
Get-Content outputs/stcray_unet_256_01/run_status.json
Get-Content analysis/stcray/full_train.stderr.log -Tail 20
```

`run_status.json` is created after startup auditing; it updates every 100 training
batches and before validation. `history.json`, `best.pt`, and `last.pt` are written
after completed epochs. History includes epoch seconds and peak allocated GPU
memory. Select `best.pt` using validation error; reserve test scoring until model
choices are fixed. An empty error log alone is not proof of successful completion.

If the process has stopped before 50 epochs and `last.pt` exists, resume in the
same directory. Do not start a second trainer while the current one is active:

```powershell
$mlPython = "C:\Users\Anigma_PC\anaconda3\envs\qwen_VL\python.exe"
& $mlPython run.py train-colors --manifest color_dataset/stcray/manifest.csv --output outputs/stcray_unet_256_01 --resume outputs/stcray_unet_256_01/last.pt --epochs 50 --device cuda
```

Next: confirm sustained full-run progress and completed checkpoints, inspect
full validation results, then perform final held-out evaluation and apply the
selected model to the 54 existing grayscale part projections. Scanner color
reconstruction does not establish physical material or target-domain CT accuracy.
