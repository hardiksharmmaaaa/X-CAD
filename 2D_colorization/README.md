# 2D colorization

**Run everything through `run.py`.** Start by choosing the task below.

This is the sole shared implementation inside `X-CAD/`. The sibling `Colorization_newdata_exp/` contains the knife experiment and imports this package. Its trained knife checkpoint is available locally; STCray checkpoint/data locations in older reports refer to separately stored files.

## Which command do I use?

| Task | Command |
|---|---|
| Colorize the existing spanner screenshots with a chosen tint | `python run.py colorize` |
| Inspect a real 3D TIFF volume | `python run.py ct --input "Data/Threats_Volumes/Wrenches.tif" --inspect` |
| Generate CT projections and false color | `python run.py project --data "Data/CT_input"` |
| Check material training labels | `run.py validate --manifest "material_dataset/manifest.csv" --require-training` |
| Train the deep-learning model | `run.py train --manifest ... --output ...` |
| Predict region colors with a trained model | `run.py predict --checkpoint ... --input ... --output ...` |
| Prepare STCray/PIDray color targets | `run.py prepare-colors --source ... --groups ... --output ...` |
| Learn colors automatically from RGB scans | `run.py train-colors --manifest ... --output ...` |
| Apply learned colors to grayscale images | `run.py predict-colors --checkpoint ... --style stcray --input ... --output ...` |
| Evaluate learned color reconstruction | `run.py evaluate-colors --manifest ... --checkpoint ... --output ...` |

Material learning and learned-color commands need the PyTorch interpreter shown below. Run `python run.py --help` to list tasks, or add `--help` after a task to see its options.

## Learn the color scheme automatically

The new learned-color workflow trains a U-Net directly from original colored STCray/PIDray images. It generates brightness/color training pairs automatically and predicts continuous colors without material masks or a fixed palette. A dataset-style input supports both color conventions. Training, resume, prediction, and held-out evaluation are implemented; real training requires the original datasets. No pretrained colorization checkpoint is supplied.

Read the complete [Learned Colorization Guide](docs/Learned_Colorization_Guide.md) for data access, grouping, architecture, commands, evaluation, and transfer to CT projections. The original `train` / `predict` commands below remain the material-segmentation workflow.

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
    color_data.py           RGB target indexing, Lab conversion and paired loading
    learned_colors.py       Learned color U-Net, training, resume and evaluation
    __init__.py             Shared project paths and local TIFF-reader setup
  Data/                     Original input images and volumes
  material_dataset/         Material annotation CSV and instructions
  color_dataset/            Original RGB scan index and grouping instructions
  outputs/                  Generated images and trained model runs
  docs/                     Detailed guides and Word manual
  tests/                    Automated checks
  analysis/                 Saved data analysis and verification reports
  .project_deps/            Existing TIFF reader used by this computer
```

## Colorize the existing images

Open PowerShell and run:

```powershell
Set-Location "D:\2D_Colorization\X-CAD\2D_colorization"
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

From the `X-CAD` repository root, enter its `2D_colorization` folder and install the dependencies:

```powershell
cd 2D_colorization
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

The project and experiment now share one implementation. Historical recovery files are stored in `../archive/`, and consolidation records are in `../audit/`. The demo is stored once in `../brag-output/`.
