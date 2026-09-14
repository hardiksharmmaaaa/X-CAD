# 2D colorization

Generate flat views from 3D TIFF scan volumes and apply a fixed false-color mapping. This workflow uses numerical projection and explicit color rules; it does not train a model or identify materials.

## Setup and run

Use Python 3.10 or newer. From this directory:

```shell
python -m pip install -r requirements.txt
python -m unittest test_projection_workflow -v
python data_projection_colorization.py
```

Supply your scan volumes under `Data/` before running the final command. The batch discovers TIFF files recursively and creates six views per volume using the default settings. Raw data, generated outputs, local dependencies, and caches are excluded from Git.

## Notebooks

Open the notebooks with this directory as the working directory:

- `Step1_TIFF_Projections.ipynb` explores the projection engine. Its default input is `Data/Threats_Volumes/Scissors.tif`; set `USE_DEMO = True` to use generated example data instead.
- `Step2_Data_Projections_Colorization.ipynb` contains the complete workflow and saved results from the initial scissors/wrenches run. Running all cells requires your TIFF data and the reference JPEGs under `Data/Scissors/`. Reference JPEGs are visual examples, not paired training targets.

Step 2 reuses `outputs/initial_run` when present. It generates a fresh run when those outputs are absent or `GENERATE_NEW = True`.

See `ANALYSIS.md` for the method, settings, initial results, and calibration limitations. The report describes the initial two-volume run; later runs process the TIFF files supplied locally.
