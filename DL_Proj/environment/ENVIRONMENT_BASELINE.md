# Environment Lock / Baseline Record

Captured on 2026-09-07 during the G0 (data feasibility / environment) audit.
This is the reference "as-found" software environment for `project4_pseudo_colorization`.

## Hardware

| Item | Value |
|------|-------|
| GPU | NVIDIA GeForce RTX 4090 (24 GB VRAM, 1882 MiB in use at capture) |
| GPU Bus | 00000000:01:00:0 |
| Driver | NVIDIA-SMI 591.86, CUDA driver API **13.1** |
| OS | Windows 11 build 26200 (10.0.26200-SP0), AMD64 |

## Python / Package Baseline (as-installed)

| Package | Version | Status |
|---------|---------|--------|
| python | 3.14.7 | interpreter |
| pip | 26.2.1 | |
| numpy | 2.5.2 | core |
| Pillow | 12.3.0 | core |
| SimpleITK | 2.5.6 | core |
| scipy | 1.18.1 | core |
| scikit-image | 0.26.0 | core |
| opencv-python | 5.0.0 | core |
| pandas | 3.0.5 | metrics |
| matplotlib | 3.11.1 | metrics |
| tqdm | 4.70.0 | util |
| pytest | 9.1.1 | dev |
| clean-fid | *not installed* | FID/KID implemented locally in `project4.evaluation.appearance` |
| **torch** | **2.13.0+cu130** | **DL - CUDA 13.0 build** |
| **torchvision** | **0.28.0+cu130** | **DL - CUDA 13.0 build** |

## CRITICAL FINDINGS (G0 blocking / high-risk)

### RESOLVED 2026-09-07: PyTorch CUDA enabled
- Previously: installed torch was CPU-only (`2.13.0+cpu`, `torch.cuda.is_available()==False`).
- Fix: `pip install "torch==2.13.0+cu130" "torchvision==0.28.0+cu130" --index-url https://download.pytorch.org/whl/cu130`
- Verified: `torch.cuda.is_available()==True`, CUDA runtime 13.0, RTX 4090 detected,
  conv2d + matmul kernels execute on GPU (124.8 ms / 37.8 ms for 256px conv and 4096^2 matmul).
- Capability: (8, 9).

1. **Intentionally NOT installed (and not required):** the final pipeline has no
   hard dependency on hydra-core, omegaconf, nibabel, pydicom, albumentations,
   **pycocotools**, mmengine, mmdet, wandb, mlflow, astra-toolbox, tigre,
   **scikit-learn**, seaborn, ruff, mypy or pre-commit. Where a package is
   missing it was replaced by an in-repo equivalent:
   - config   → `project4.config` (plain YAML + attribute access)
   - FID/KID  → `project4.evaluation.appearance` (torchvision features)
   - COCO AP  → `project4.detection.evaluate` (hand-rolled)
   - bootstrap→ `project4.evaluation.bootstrap`
   The projection engine uses CPU-only SimpleITK line integrals (fine at pilot
   scale) and does NOT depend on ASTRA/TIGRE.

3. **Reference Python for packaging is 3.11** per docs/07, but the active
   interpreter is **3.14.7**. `pyproject.toml` declares `requires-python = ">=3.11"`
   so 3.14 satisfies it; however some scientific wheels (mmdet, astra) may not yet
   publish 3.14 builds. Flag for re-verification when installing `detection` /
   `projection` extras.

## Version-Controlled Artifacts

- `.gitignore` : excludes bytecode, build dirs, `.npy`/`.nii`/`.pth`, seeds and
  checkpoints; all raw/processed data is local-only.
- `pyproject.toml` : src-layout; package `project4`; core + optional extras
  (`dl`, `volume`, `projection`, `config`, `tracking`, `metrics`, `detection`,
  `dev`); pytest `pythonpath=["src"]`; ruff/mypy config.
- Editable install: `project4-pseudo-colorization 0.1.0` (+ `project4_drr` CLI).
- Verified (final): `python -m pytest tests -q` -> **76/76 PASS**;
  `python scripts/run_all.py --config configs/smoke.yaml` -> exit 0
  (all five stages, NPY+PNG+JSON artifacts and metric reports produced).

## Next G0 Verification (human steps)

- Confirm data-use permissions + checksums (CT, STCray, PIDray).
- Confirm STCray pixel mask availability.
- Confirm CT intensity semantics (HU vs arbitrary).
