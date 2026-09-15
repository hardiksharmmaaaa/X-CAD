# 2D colorization

**Run everything through `run.py`.** Start by choosing the task below.

## Which command do I use?

| Task | Command |
|---|---|
| Colorize the existing spanner screenshots with a chosen tint | `python run.py colorize` |
| Inspect a real 3D TIFF volume | `python run.py ct --input "Data/Threats_Volumes/Wrenches.tif" --inspect` |
| Generate CT projections and false color | `python run.py project --data "Data/CT_input"` |
| Check material training labels | `run.py validate --manifest "material_dataset/manifest.csv" --require-training` |
| Train the deep-learning model | `run.py train --manifest ... --output ...` |
| Predict region colors with a trained model | `run.py predict --checkpoint ... --input ... --output ...` |

The last three commands need the PyTorch interpreter shown below. Run `python run.py --help` to list tasks, or add `--help` after a task to see its options.

## Folder map

```text
2D_colorization/
  run.py                    Start here: the only command entry point
  README.md                 This guide
  requirements.txt          Image and CT dependencies
  requirements-ml.txt       Deep-learning dependencies
  colorization/             Implementation; normally no need to run these files
    cli.py                  Routes each command to its workflow
    screenshots.py          Extracts and tints existing 2D viewer images
    ct_projection.py        Reads 3D TIFFs and computes grayscale projections
    ct_colorization.py      Batches CT views and applies false color
    materials.py            U-Net model, dataset checks, training and prediction
    __init__.py             Shared project paths and local TIFF-reader setup
  Data/                     Original input images and volumes
  material_dataset/         Material annotation CSV and instructions
  outputs/                  Generated images and trained model runs
  docs/                     Detailed guides and Word manual
  tests/                    Automated checks
  analysis/                 Saved data analysis and verification reports
  .project_deps/            Existing TIFF reader used by this computer
```

## Colorize the existing images

Open PowerShell and run:

```powershell
Set-Location "C:\Users\Hardik Sharma\Desktop\2D_Colorization\2D_colorization"
python run.py colorize
```

The script processes `Data/Images-spanner` and prints a new folder under `outputs/`. Open its `overview_main.png`, `overview_TOP.png`, and `overview_RIGHT.png`. The previous completed 52-image run remains in `outputs/spanner_colorized`.

Change the tint or choose a new output directory:

```powershell
python run.py colorize --color 235 135 35 --output "outputs/spanner_orange"
```

The supplied TIFFs are 2D screenshots. This command applies a chosen tint; it does not predict different materials or generate new 3D viewing angles.

## Deep learning: train and predict material regions

The U-Net predicts background, metal, plastic/organic, and other-inorganic regions. It starts from random weights. Training requires reviewed pixel masks and examples of metal and plastic/organic in separate training and validation object groups. No trained material model is supplied yet.

This computer already has a working PyTorch environment. In PowerShell, from this directory:

```powershell
$mlPython = "C:\Users\Anigma_PC\anaconda3\envs\qwen_VL\python.exe"
& $mlPython run.py validate --manifest "material_dataset/manifest.csv" --require-training
& $mlPython run.py train --manifest "material_dataset/manifest.csv" --output "outputs/material_training_01" --device cuda
& $mlPython run.py predict --checkpoint "outputs/material_training_01/best.pt" --input "Data/Images-spanner" --output "outputs/material_predictions_01" --device cuda
```

These commands require a completed `manifest.csv` and material masks. The supplied `manifest_template.csv` is an unfilled annotation index, not a ready training set. Follow the [deep-learning guide](docs/Deep_Learning_Colorization_Guide.md) first.

## Real CT projections

Put only confirmed scalar 3D CT TIFFs in `Data/CT_input`, then run:

```powershell
python run.py project --data "Data/CT_input"
```

Always select a CT-only folder. The screenshot TIFFs in `Images-spanner` cannot be used as CT volumes. The command creates six views per volume and both grayscale and heuristic false-color outputs. For the method and calibration assumptions, read [CT analysis](docs/CT_Analysis.md).

## Dependencies and checks

The existing environments already run the workflows. On another computer, install `requirements.txt` for images/CT or `requirements-ml.txt` for deep learning in the intended Python environment.

After cloning the `2d-color` branch of `X-CAD`, enter its `2D_colorization` folder and install the dependencies:

```powershell
cd X-CAD/2D_colorization
python -m pip install -r requirements.txt
# Also install these when using material training or prediction:
python -m pip install -r requirements-ml.txt
```

`Data/`, `outputs/`, `.project_deps/`, and the workspace recovery archive are local files excluded from Git. Copy your input images into `Data/Images-spanner` or your scalar CT volumes into `Data/CT_input` before running those workflows. Outputs are created when you run a command. On another computer, use its Python interpreter in place of the machine-specific paths shown above.

```powershell
python -m unittest discover -s tests -v
& $mlPython -m unittest discover -s tests -p "test_material_segmentation.py" -v
```

The first command skips ML tests if PyTorch is unavailable; the second runs them in the PyTorch environment. Artificial test examples verify the training code, not real-world material recognition accuracy.

## More help

- [Word manual](docs/Spanner_Colorization_Manual.docx)
- [Deep-learning training guide](docs/Deep_Learning_Colorization_Guide.md)
- [Spanner data analysis](analysis/spanner/DATA_ANALYSIS.md)
- [Saved verification reports](analysis/README.md)

Duplicate notebooks, unused dependency copies and development-only files were removed from the active project. A recovery copy is saved locally in the original workspace's `archive/before_cleanup_*.zip`; it is not included in the repository. Other projects in `X-CAD` have their own instructions.
