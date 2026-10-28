# X-CAD threat colorization

The current model is the mask-guided U-Net in [`threat_colorization/`](threat_colorization/README.md). It was trained on 52 views of one hand knife. Start there for all new work, including the planned four-threat dataset.

```powershell
# Validate the current knife dataset
python threat_colorization/run.py validate

# Show training and prediction commands
python threat_colorization/run.py --help

# Run the model tests (use a Python environment with PyTorch)
python -m unittest discover -s threat_colorization/tests -v
```

## Repository map

| Path | Purpose | Status |
|---|---|---|
| [`threat_colorization/`](threat_colorization/README.md) | Mask-guided `RegionUNet`, training, inference, annotations, tests, and the knife checkpoint | **Active** |
| [`Colorization_newdata_exp/`](Colorization_newdata_exp/README.md) | Earlier full-image knife `ColorUNet` experiment | Reference only |
| [`experiment-blur/`](experiment-blur/OBSERVATIONS.md) | CT projection/brightness experiments using the knife volume | Research support |
| `pocketknife-images/` | Original pocketknife viewer images and native volume | Local source data |
| [`2D_colorization/`](2D_colorization/README.md) | Older screenshot, CT projection, material segmentation, and full-image colorization workflows | Legacy/supporting code |
| [`docs/`](docs/CODEBASE_STRUCTURE.md) | Repository structure and historical design documents | Documentation |
| `audit/` | Previous consolidation evidence | Historical record |
| `archive/` | Recovery files and unrelated demo projects | Ignored archive |

The model code is under `threat_colorization/src/`; datasets and generated artifacts are kept out of that source tree. The active package no longer imports code from `2D_colorization`.

## Before training four threats

The current manifest contains one physical knife and intentionally has no validation or test split. A four-threat run should add a stable `threat_class` field, group images by physical object/acquisition session, and reserve whole groups for validation and testing. Do not split neighboring views of the same object across train and validation. The existing U-Net can learn a shared colorization task across several threats; explicit class conditioning is only needed if the desired color mapping depends on the threat identity rather than image brightness and shape.

See [`docs/CODEBASE_STRUCTURE.md`](docs/CODEBASE_STRUCTURE.md) for what was kept, archived, and removed during cleanup.
