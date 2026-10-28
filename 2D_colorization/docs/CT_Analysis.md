# CT method and initial-run analysis

This is the report for the original CT experiment. The notebooks mentioned in its history are now in the workspace cleanup archive. Use the current commands below and the project README to run the reorganized code.


The original two-volume run contains **12 projections and 12 colorized counterparts**, six views per volume, in `outputs/initial_run`. Open the overview PNGs in that folder to see its results. Run `python run.py project --data Data/CT_input` to process a selected CT-only folder with the current code.

## What the original notebook did

`Step1_TIFF_Projections.ipynb` embedded a standalone projection script and defaulted to a synthetic phantom with an unrelated Colab path. It produced line integrals, transmission, masks, bounding boxes, and metadata, but did not implement colorization or batch the real data.

Its main projection method was suitable as a baseline: attenuation is integrated through the volume, rotated views use centered physical-coordinate resampling, and each view starts from the original data. Raw numerical outputs are kept separately from display images.

The supplied data exposed three practical issues:

1. Both TIFFs have four stored dimensions. The original loader rejected these despite the last dimension having size one.
2. They contain float16 samples, which the installed Pillow reader cannot open. The tifffile reader opens them correctly.
3. The default zero foreground threshold includes large amounts of low-level background. The values include negative reconstruction/background values, and their physical units are not specified.

Step 1 now supports singleton dimensions, defaults to the actual scissors TIFF, and points to Step 2 for the complete batch/color workflow. Its embedded script is synchronized with `colorization/ct_projection.py`.

## Data inventory

| Input | Stored shape | Interpreted shape ZYX | Type | Minimum | Maximum |
|---|---|---|---|---|---|
| `Data/Threats_Volumes/Scissors.tif` | 474 × 256 × 256 × 1 | 474 × 256 × 256 | float16 | -0.099548 | 4.949219 |
| `Data/Threats_Volumes/Wrenches.tif` | 514 × 256 × 256 × 1 | 514 × 256 × 256 | float16 | -0.099915 | 3.982422 |

Both TIFF series declare `QYXQ`. Removing the trailing singleton gives `QYX`; treating Q as sequential Z slices is an explicit assumption, supported by the coherent structures seen in slice and projection inspection. It is not a verified acquisition orientation. Non-singleton extra channels/time dimensions are still rejected.

The metadata describes shape, TIFF encoding, and `tifffile.py` as the exporting software. Resolution is `(1,1)` with unit `NONE`. No physical voxel spacing, HU rescaling, energy pair, material segmentation, or scanner calibration was found. The numeric range alone does not establish physical units.

Scissors contains 14,954,923 negative voxels and wrenches 16,539,403. Only 4.46% and 7.99% of voxels, respectively, exceed 0.1. A provisional threshold of 0.1 removes much of the background. It is not a validated segmentation and can remove weak structures or retain reconstruction artifacts. Faint peripheral artifacts remain visible in some views.

Visual inspection shows **multiple items in each volume**, not one isolated physical object. The pipeline preserves each complete scene. It does not attempt to separate overlapping scissors or wrenches into individual objects.

`Data/Scissors` contains **42 RGB JPEGs, all 1440 × 960**. Sampled images show already-colorized baggage X-rays, including bag structures and overlapping items. All 42 files were opened and inventoried. No supplied annotations or registration link these images to specific TIFF objects or poses. They are useful visual references, but are not established paired training targets. No other files were found under Data.

Full numerical inventory: `outputs/initial_run/data_inventory.json`. Slice and maximum/sum projection inspection: `analysis/volume_inspection.png`.

## Implemented projection and colorization

The pipeline uses thresholded raw values `v = raw if raw > 0.1 else 0`, assumed unit spacing, and parallel rays along X after the chosen XYZ rotations. The six poses in degrees are `(0,0,0)`, `(0,30,0)`, `(0,60,0)`, `(0,90,0)`, `(0,120,0)`, and `(20,45,15)`.

Relative line integral and transmission are:

```text
A = scale × integral(v ds)
T = exp(-A)
```

The initial run uses one shared scale, **0.03033235365771758**, for both scenes and every pose. Automatic scaling sets A=3 at the largest foreground 99th percentile among the two unrotated X projections. This avoids per-view contrast changes, but is an appearance choice rather than scanner calibration. When dataset membership changes, automatic scaling may change; pass the saved scale explicitly when comparing different batches.

Hue uses a second projection with exactly the same geometry:

```text
proxy = integral(v² ds) / integral(v ds)
```

For a uniform region this is its raw CT value regardless of thickness. For overlapping regions it is an attenuation-weighted mixture. Proxy anchors 0.1, 0.5, and 1.5 map continuously to orange, green, and blue. Opacity is `(1-T)^0.65` and thick paths darken. All numerical arrays retain their original values; display adjustments affect only color images.

This is **deterministic false color**, not trained colorization or material identification. In the reviewed scissors views, lower-value handles appear pale orange and higher-value blades predominantly blue. These appearances do not verify their material composition. The same mapping is applied to the wrench scenes, without assigning one material to the whole file or fitting to the JPEGs.

Exponential attenuation is the standard narrow-beam monoenergetic model described by [NIST](https://physics.nist.gov/PhysRefData/XrayMassCoef/chap2.html). Real polychromatic imaging and material inference require additional information; NIST discusses energy-dependent CT values and the added material information of dual-energy measurements in [this research paper](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=921676). Here, unknown units, assumed spacing, thresholding, and uncalibrated colors limit the result to an appearance baseline.

## Files and use

- The executed Step 2 notebook is preserved in the cleanup archive as a historical record. Current runs use `run.py project`.
- `colorization/ct_colorization.py`: batch inspection, projection, CT-value proxy calculation, colorization, and overview export.
- `colorization/ct_projection.py`: reusable TIFF loader and original numerical projection engine with singleton support.
- `outputs/initial_run/Threats_Volumes__Scissors/overview.png`: all scissors grayscale/color pairs.
- `outputs/initial_run/Threats_Volumes__Wrenches/overview.png`: all wrenches grayscale/color pairs.
- `analysis/verification.json`: numerical checks for all 12 generated views.

For each view, the main NPZ stores `line_integral`, `transmission`, and threshold-derived `mask`; the companion `_proxy.npz` stores `ct_value_proxy`. Other outputs are 16-bit transmission PNG, 8-bit grayscale preview, RGB color PNG, mask PNG, and JSON metadata. The complete run contains 90 files, approximately 8 MB.

From the project directory:

```powershell
python run.py project --data Data/CT_input
python -m unittest discover -s tests -p test_projection_workflow.py -v
```

The first command creates a fresh timestamped folder. Example with fixed exposure and fewer views:

```powershell
python run.py project --data Data/CT_input --scale 0.03033235365771758 --threshold 0.1 --views 0,0,0 0,45,0 0,90,0
```

Supply `--spacing DZ DY DX` only when confirmed values are available. The projection scale remains relative even when physical spacing is supplied. Use `--proxy-anchors LOW MID HIGH` to change the heuristic hue mapping. Existing nonempty output directories are protected against overwrites.

Dependencies are listed in `requirements.txt`; the working environment uses a project-local tifffile 2024.8.30 reader in `.project_deps`. No GPU or trained model is needed. The uncompressed supplied TIFFs do not require imagecodecs.

## Verification and next steps

All four analytic tests passed: uniform-slab integration and transmission, 90-degree rotation mass preservation, singleton TIFF loading with rejection of real extra channels, and thickness-invariant proxy behavior for uniform regions. The Step 2 notebook executed successfully. Both overview sheets were visually reviewed.

Every one of the 12 saved views passed checks for output existence, aligned finite arrays, nonnegative line integrals, bounded transmission, nonempty support, agreement with `exp(-A)`, 16-bit quantization, and exact reproduction of the color PNG from the saved arrays. These checks establish implementation consistency, not physical scanner accuracy.

The next substantive improvements require confirmed spacing/orientation and CT units, reviewed foreground or component masks, and material/scanner calibration data. Keep all views of a scene together when splitting a dataset; these generated views do not establish 12 independent physical objects.
