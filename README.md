# X-CAD Threat Colorization

Interactive README for the X-CAD threat colorization research application: CT/X-ray threat image colorization with RegionUNet, four trained checkpoints, a FastAPI backend, a Next.js frontend, and a validated demo gallery.

<details>
<summary><b>Quick navigation</b></summary>

- [Research problem](#research-problem)
- [Our solution](#our-solution)
- [Project layout](#project-layout)
- [Experiments](#experiments)
- [Test suite](#test-suite)
- [Results](#results)
- [Threats & limitations](#threats--limitations)
- [Install & run](#install--run)
- [Deployment](#deployment)
- [Verify the package](#verify-the-package)
- [FAQ](#faq)

</details>

---

## Research problem

Security screening produces grayscale CT projections and X-ray views of threat objects (knives, wrenches, etc.). Analysts must judge object identity and material from brightness alone. Color carries material information, but collecting paired color ground truth for every view is impractical.

**Goal.** Predict the missing chroma (CIE Lab `a`/`b` channels) of a threat object from:
1. its brightness (`L` channel), background-neutralized outside the object, and
2. a binary threat mask.

Only the masked foreground is colorized; original luminance and background are preserved. This is a **fit/illustration task**, not material identification — see [Threats & limitations](#threats--limitations).

<details>
<summary><b>Why colorize at all?</b></summary>

- Grayscale discards the `a`/`b` opponent-color channels that help distinguish materials.
- Adding plausible chroma to the threat region makes CT/X-ray views easier to interpret at a glance.
- The task is framed as reconstruction against matched scanner references, not classification.
</details>

---

## Our solution

### Model: RegionUNet

A randomly initialized two-input U-Net (`colorization_Final/src/threat_colorization/model.py:23`):

```
inputs (2, H, W)  →  downsampling blocks  →  bottleneck  →  upsampling blocks  →  1×1 head → tanh → (a/128, b/128)
```

- **Channel 0:** `L/50 − 1`, neutral white (`1`) outside the threat including holes and padding.
- **Channel 1:** binary threat mask.
- **Loss:** mean per-image threat-pixel Lab `ab` L1 (`region_l1`) — equal weight per image, only foreground pixels contribute gradients.
- **Preprocessing:** tight ROI crop around the mask, mask-weighted resize, aspect-preserving padding, packed to 256 × 256.

### Inference pipeline

`pack_region` → RegionUNet forward → mask-weighted reconstruction (prevents padded/background bleed-in) → Lab → sRGB → composite onto original background. See `colorization_Final/src/threat_colorization/cli.py:109`.

### Models shipped in this branch

| Checkpoint | Threat | Strategy | Best epoch | SHA-256 |
|---|---|---|---|---|
| `models/pocket_knife_fresh_42.pt` | Knife | Scratch RegionUNet (seed 42) | 87 | `145d81f3…` |
| `models/stcray_pretrain_best.pt` | Generic | STCray-only baseline | — | `43a2de66…` |
| `models/wrench_transfer_42.pt` | Wrench | STCray + wrench fine-tuning (seed 42) | 17 | `0798955e…` |
| `outputs/knife_finetune/best.pt` | Knife | Earlier knife fine-tune (comparison) | — | `b39fd373…` |

Audited registry: `colorization_Final/backend/app/model_registry.json`. All checkpoint hashes are verified at load time and by `deployment/verify_assets.py`.

### Architecture

```
┌─────────────┐      ┌──────────────┐      ┌─────────────────┐
│   Frontend  │─────▶│   Backend    │─────▶│  RegionUNet     │
│  Next.js 15 │      │  FastAPI     │      │  (PyTorch CPU)  │
│  :3000      │◀─────│  :8000       │◀─────│  checkpoints    │
└─────────────┘      └──────────────┘      └─────────────────┘
       │                   ▲                   ▲
       │              CORS + auth-less       │  SHA-256 pinned
       ▼                   │                   │  load-time checks
  Browser uploads   colorize / health        models/ ...
```

### Data flows

- `paired_data/` — knife CT projections, X-rays, and binary masks (gallery).
- `CT_Volumes/wrench-images/` — five wrench CT views.
- `models/` — audited specialist checkpoints.
- `backend/app/` — FastAPI service: `/health`, `/models`, `/colorize`, `/colorize/file`, `/sample-images`, `/sample-image/*`.
- `src/threat_colorization/` — training/inference library (RegionUNet, Lab color space, mask handling, demo UI).

<details>
<summary><b>Backend endpoints</b></summary>

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Service name, version, device, model cache status |
| `/health` | GET | Liveness/readiness probe |
| `/models` | GET | Catalog of available models with availability + SHA-256 |
| `/colorize` | POST | Upload image (+ optional mask) → base64 colorized PNG + metadata |
| `/colorize/file` | POST | Same as above, returns `image/png` stream |
| `/sample-images` | GET | Curated knife CT, wrench CT, and X-ray gallery |
| `/sample-image/{type}/{filename}` | GET | Serve a sample image (ct / wrench / xray / mask) |

</details>

---

## Project layout

```
XCAD/
├── README.md                      # this file
├── requirements.txt               # → colorization_Final/backend/requirements.txt
└── colorization_Final/
    ├── backend/
    │   ├── app/
    │   │   ├── main.py            # FastAPI app + inference
    │   │   ├── model_registry.json# audited model catalog
    │   │   ├── knife_demo_samples.json
    │   │   └── wrench_demo_samples.json
    │   ├── tests/test_api.py      # 9 backend regression tests
    │   ├── Dockerfile             # CPU backend image
    │   └── requirements.txt
    ├── deployment/
    │   ├── README.md              # deploy guide
    │   ├── VALIDATION.md          # 2026-12-04 validation notes
    │   ├── assets.json            # 57 packaged assets + SHA-256
    │   ├── Dockerfile             # portable backend image
    │   ├── compose.backend.yml    # backend-only compose
    │   └── verify_assets.py       # size + hash verification
    ├── frontend/                  # Next.js 15 + Tailwind + Framer Motion
    │   ├── src/app/api/*          # API route proxies
    │   ├── src/components/*       # Playground, gallery, landing, upload
    │   ├── Dockerfile
    │   └── package.json           # Node ≥22 <25
    ├── src/threat_colorization/   # training/inference library
    │   ├── model.py               # RegionUNet + region_l1 loss
    │   ├── cli.py                 # prepare / validate / train / predict
    │   ├── data.py                # frozen manifest, ROI packing, dataset
    │   ├── color_space.py         # sRGB ↔ CIE Lab, image hashing
    │   ├── masks.py               # SAM proposals, mask review sheets
    │   ├── demo_ui.py             # Streamlit comparison UI
    │   ├── knife_demo.py          # four-way pocket-knife comparison
    │   └── wrench_demo.py         # wrench locked gallery
    ├── models/                    # 3 audited checkpoints (<100 MiB each)
    ├── outputs/knife_finetune/best.pt  # earlier knife comparison checkpoint
    ├── paired_data/               # projections / xrays / masks (gallery)
    ├── CT_Volumes/wrench-images/  # 5 wrench CT views
    ├── scripts/                   # DRR projection, manifest, finetune, synthetic, verify
    ├── run_pipeline.py            # end-to-end knife pipeline entry point
    ├── start-local.ps1 / start.bat / start.sh
    ├── docker-compose.yml         # backend + frontend
    ├── docker-compose.gpu.yml     # optional NVIDIA device reservation
    └── requirements copy.txt
```

---

## Experiments

Training is **from scratch**: no pretrained U-Net encoder weights. Every run reseeds Python/NumPy/PyTorch to a fixed seed.

### Splits (frozen manifests)

| Threat | Train | Validation | Test | Boundary views excluded per split |
|---|---|---|---|---|
| Pocket knife | 31 | 8 | 9 | 4 |
| Wrench | 30 | 8 | 8 | 4 |

Seeds reported: `42, 123, 2026`. Checkpoint selection uses validation; seed 42 reproduces the existing galleries and is **not** a new test-selected optimum.

### What is measured

- **Normalized ab MAE:** foreground `|Δa| + |Δb|` mean, divided by 128, packed 256 × 256 ROI before RGB conversion.
- **Chroma match %:** fraction of foreground pixels with `√(Δa² + Δb²) ≤ 10` Lab units (fixed demo criterion, not a validated acceptance standard).
- Baselines: grayscale, train-median color, train-only brightness lookup, STCray only.

<details>
<summary><b>Experiment results table (from the audited report)</b></summary>

| Threat | Model | Mean normalized ab MAE | Seed SD | Seeds |
|---|---|---|---|---|
| Pocket knife | Scratch (fresh) | see `UNET_exp/runs/stcray_v1/report/summary.json` | see summary | 42, 123, 2026 |
| Pocket knife | STCray + fine-tuning (transfer) | see summary | see summary | 42, 123, 2026 |
| Wrench | Scratch (fresh) | see summary | see summary | 42, 123, 2026 |
| Wrench | STCray + fine-tuning (transfer) | see summary | see summary | 42, 123, 2026 |

Lower MAE is better. Knife default: scratch. Wrench default: transfer (family-average results). These packed-ROI values are **not** directly comparable to the original-resolution score in the live reconstruction view.

</details>

### Reproducing training

Full training datasets live on the original research branches, not this checkout. The reference entry point:

```powershell
# From colorization_Final/
python run_pipeline.py --step all
  --volume <CT volume>        # .nii/.nii.gz/.mha/.mhd/.nrrd
  --mask-volume <mask vol>    # optional
  --views 50                  # DRR yaw views
  --epochs 50 --batch-size 8 --lr 1e-4 --patience 15 --device auto
```

Steps: `project` (CT projections via DRR) → `manifest` (paired manifest) → `train` (RegionUNet fine-tune) → `generate` (synthetic colorized dataset). Training requires the frozen 52-image manifest with reviewed masks; see `src/threat_colorization/cli.py` and `run_pipeline.py`.

---

## Test suite

Backend regression tests: `colorization_Final/backend/tests/test_api.py` (9 tests, CPU inference).

<details>
<summary><b>What the tests check</b></summary>

1. `test_real_inference` — CT knife and X-ray inference return 200; output size matches input.
2. `test_wrench_uses_locked_specialist_and_preserves_background` — wrench uses `wrench_transfer_42`, correct SHA-256, background pixels unchanged, foreground colorized.
3. `test_download` — `/colorize/file` returns PNG of matching size.
4. `test_invalid_upload_is_client_error` — garbage upload → 400.
5. `test_wrong_threat_model_is_rejected` — knife model on wrench threat → 400.
6. `test_unknown_model_is_rejected` — path-traversal model name → 404.
7. `test_manual_mask_required_when_auto_disabled` — no mask + auto off → 400.
8. `test_browser_upload_preflight` — CORS preflight for configured origin → 200 + echo.
9. `test_unconfigured_browser_origin_is_rejected` — unknown origin → 400, no CORS header.

</details>

### Running tests

```powershell
# From the repository root
python -m pip install -r requirements.txt
cd colorization_Final/backend
python -m pip install httpx
python -m unittest discover -s tests -v
```

Frontend production build (includes TypeScript validation):

```powershell
cd colorization_Final/frontend
npm ci
npm run build
```

### Asset verification

```powershell
python colorization_Final/deployment/verify_assets.py
```

Validates all 57 packaged model/image/mask files against `deployment/assets.json` (size + SHA-256) and cross-checks the two specialist weights against `backend/app/model_registry.json`.

---

## Results

Validation performed 2026-12-04 (`colorization_Final/deployment/VALIDATION.md`):

- All 57 packaged model/image/mask files passed size and SHA-256 verification.
- The two specialist weights matched the audited model registry hashes.
- All nine backend regression tests passed with CPU inference, including image downloads, knife/wrench inference, background preservation, and browser CORS.
- Next.js 15.5.29 production build passed, including TypeScript validation.
- `npm install`/audit reported zero known dependency vulnerabilities after pinning PostCSS 8.5.34.
- All deployment assets are tracked; no `node_modules`, build caches, or local environment files are included.

<details>
<summary><b>What results are NOT</b></summary>

- Not an all-angle evaluation.
- Not a validated security screening system.
- Not material-identification accuracy.
- Calibrated confidence is not available (`calibrated_confidence: null`).
- Training reconstruction is a fit check on training images only — not held-out performance.

</details>

---

## Threats & limitations

| Threat / limitation | Detail |
|---|---|
| **Scope** | Gallery is a curated research demonstration, not an all-angle evaluation or validated security screening system. |
| **Confidence** | No calibrated confidence; chroma match % is a fixed demo criterion (`≤10` Lab units), not an acceptance standard. |
| **CT color accuracy** | Requires an aligned color target; references are independent scanner images, not paired CT ground truth. |
| **Training data** | Full training datasets and experiment reports remain on the original research branches; this branch is self-contained for inference only. |
| **Device** | CPU PyTorch by default; GPU optional via `docker-compose.gpu.yml` / CUDA-enabled Python. |
| **API** | Public demo API — CORS controls browser access only, not authentication. |
| **Models** | Checkpoints are SHA-256 pinned; swapping checkpoints breaks the audited gallery. |
| **Uploads** | 50 MB limit; single-frame 8-bit L/RGB images only; EXIF orientation must be normalized (value 1). |
| **Mask requirements** | Binary 0/255, same dimensions as image, must contain both threat and background (full-image masks forbidden). |

---

## Install & run

### Prerequisites

- Python 3.11+ (backend requirements in `colorization_Final/backend/requirements.txt`)
- Node.js 22 (`engines: ">=22 <25"` in frontend `package.json`)

### Option 1: Docker (recommended)

```powershell
# From colorization_Final/
docker compose up --build -d
```

Frontend: http://localhost:3000 | Backend API: http://localhost:8000 | API docs: http://localhost:8000/docs

For GPU: `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d` (NVIDIA required).

### Option 2: Local (PowerShell, Windows)

```powershell
# From the repository root
python -m pip install -r requirements.txt
cd colorization_Final/frontend
npm ci
cd ..
.\start-local.ps1 -Python 'C:/path/to/python.exe' -Build
```

Open http://localhost:3000. The selected Python must satisfy `import torch, fastapi, uvicorn, multipart`.

### Option 3: Local (bash, Linux/macOS)

```bash
cd colorization_Final
./start.sh
```

Requires Docker and Docker Compose.

### Manual backend only

```powershell
cd colorization_Final/backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Manual frontend only

```powershell
cd colorization_Final/frontend
npm ci
npm run dev
# Open http://localhost:3000 ; set NEXT_PUBLIC_API_URL / API_BASE_URL to your backend
```

<details>
<summary><b>CPU-only PyTorch note</b></summary>

For a CPU-only installation, install the PyTorch CPU wheels first (as shown in `deployment/Dockerfile`), which uses `python:3.11-slim` and CPU PyTorch on Linux.
</details>

---

## Deployment

Recommended layout: **Vercel frontend + separately hosted Docker backend**. This branch prepares both; it does not create a hosting account or publish a service.

<details>
<summary><b>Backend (Docker)</b></summary>

```sh
# From colorization_Final/
docker build -f deployment/Dockerfile -t xcad-backend .
docker run --rm -p 8000:8000 -e CORS_ORIGINS=http://localhost:3000 xcad-backend
# or:
docker compose -f deployment/compose.backend.yml up --build -d
```

The image contains source, all four checkpoints, and gallery assets; verifies asset hashes during build; runs CPU PyTorch as a non-root user; listens on `$PORT` (default 8000) with `/health`. Configure HTTPS on the public endpoint. Set `CORS_ORIGINS` to the exact frontend origin (comma-separated, no trailing slashes; add preview origins explicitly).
</details>

<details>
<summary><b>Frontend (Vercel)</b></summary>

Import the GitHub repository:

| Setting | Value |
|---|---|
| Production branch | `demo-deploy` |
| Root directory | `colorization_Final/frontend` |
| Framework preset | Next.js |
| Node.js version | 22.x |
| Install command | `npm ci` |
| Build command | `npm run build` |
| Output directory | framework default (no static export) |
| `API_BASE_URL` | Public backend HTTPS origin, no trailing slash |
| `NEXT_PUBLIC_API_URL` | Same public backend HTTPS origin, no trailing slash |

Set both variables before building; redeploy after changing either (`NEXT_PUBLIC_API_URL` is embedded in the browser bundle). The backend's `CORS_ORIGINS` must include the Vercel site origin. Browser uploads and inference go directly to the backend; small metadata requests are proxied same-origin.
</details>

<details>
<summary><b>Local validation before sharing</b></summary>

```powershell
python colorization_Final/deployment/verify_assets.py
cd colorization_Final/backend
python -m pip install httpx
python -m unittest discover -s tests -v
cd ../frontend
npm ci
npm run build
```

Test the knife and wrench gallery, an uploaded image, and PNG download from the deployed URL before sharing it.
</details>

---

## Verify the package

```powershell
# From the repository root
python colorization_Final/deployment/verify_assets.py
# → Verified 57 deployment assets and 2 audited specialists.
```

`verify_assets.py` checks every path in `deployment/assets.json` for existence, byte size, and SHA-256, then cross-references specialist checkpoint hashes against `backend/app/model_registry.json`.

---

## FAQ

<details>
<summary><b>Can I train new models from this checkout?</b></summary>

Training helpers (`run_pipeline.py`, `src/threat_colorization/cli.py`, `scripts/`) are included for reference, but full training datasets are not. Copy the STCray pretrained checkpoint to `models/stcray_pretrain_best.pt`, build a paired manifest, then run `--step train`.
</details>

<details>
<summary><b>Which model should I use?</b></summary>

- Knife: `pocket_knife_fresh_42` (default, recommended).
- Wrench: `wrench_transfer_42`.
- `stcray_pretrain_best.pt` is the generic baseline only.
- `outputs/knife_finetune/best.pt` is an explicitly labelled earlier comparison option.
</details>

<details>
<summary><b>Do I need a mask?</b></summary>

Optional for isolated objects — auto-mask extracts the largest foreground component from corner-median thresholding. Upload a binary 0/255 mask if auto-mask fails or for precise control. Mask must match image dimensions and contain both object and background.
</details>

<details>
<summary><b>Is this a security product?</b></summary>

No. It is a research demonstration for threat image colorization. Not validated for security screening, material identification, or all-angle use.
</details>

<details>
<summary><b>How big is the checkout?</b></summary>

About 360 MiB of checkpoint data tracked as ordinary Git files (each below 100 MiB, no Git LFS required).
</details>

---

<sub>Maintained as the self-contained `demo-deploy` application branch. Research and full training datasets remain on the original branches.</sub>
