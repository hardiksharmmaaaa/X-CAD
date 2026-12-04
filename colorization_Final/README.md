# X-CAD final application

This is the self-contained application branch, `demo-deploy`. Research and full
training datasets remain on the original branches and in the original checkout.
The four trained checkpoints and the displayed gallery assets are included here.

## Run locally

Install Python and Node.js 22, then from this repository:

```powershell
python -m pip install -r requirements.txt
cd colorization_Final/frontend
npm ci
cd ..
.\start-local.ps1 -Python 'C:/path/to/python.exe' -Build
```

Open http://localhost:3000. Python must have the backend requirements installed.
For a CPU-only installation, install the PyTorch CPU wheels first as shown in the
deployment Dockerfile. No experiments or external training datasets are needed.

## Deployment

See [the deployment guide](colorization_Final/deployment/README.md).
The recommended layout is a Vercel frontend and a separately hosted Docker backend.
This branch prepares both; it does not create a hosting account or publish a service.

| Path | Purpose |
| --- | --- |
| `colorization_Final/frontend/` | Next.js website; Vercel root directory |
| `colorization_Final/backend/` | FastAPI service and regression tests |
| `colorization_Final/src/` | Model architecture and inference/preprocessing code |
| `colorization_Final/models/` | Three model checkpoints |
| `colorization_Final/outputs/knife_finetune/best.pt` | Earlier knife comparison checkpoint |
| `colorization_Final/paired_data/` | Displayed knife CT/X-ray samples and masks |
| `colorization_Final/CT_Volumes/` | Five displayed wrench CT images |
| `colorization_Final/deployment/` | Portable backend image, asset checksums, instructions |

The gallery is a curated research demonstration. It is not an all-angle evaluation
or a validated security screening system. Training and reproducing the experiments
requires the original research branch and datasets.

## Verify

```powershell
python colorization_Final/deployment/verify_assets.py
cd colorization_Final/backend
python -m pip install httpx
python -m unittest discover -s tests -v
cd ../frontend
npm ci
npm run build
```

The checkpoint files are deliberately tracked as ordinary Git files (each below
100 MiB), so a fresh clone includes the models without Git LFS setup. This adds
about 360 MiB of checkpoint data to the branch. Existing Git history remains.
