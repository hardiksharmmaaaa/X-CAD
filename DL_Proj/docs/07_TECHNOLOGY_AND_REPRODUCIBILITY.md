# Technology and Reproducibility

## 1. Recommended stack

| Area | Recommended technology | Reason |
|---|---|---|
| Language | Python 3.11 | Broad scientific/DL support |
| Deep learning | PyTorch 2.x + torchvision | CycleGAN/CUT ecosystem and detector integration |
| Configuration | Hydra/OmegaConf | Composable, saved experiment configs |
| CT/DICOM | SimpleITK, pydicom, nibabel | Physical metadata and common volume formats |
| Projection | ASTRA Toolbox or TIGRE, selected after format/GPU spike | Tested tomography operators |
| Image processing | OpenCV, Pillow, scikit-image, Albumentations | Crops, masks, color spaces, controlled augmentation |
| Metrics | clean-fid, SciPy, scikit-learn, pycocotools | Consistent FID/KID, distributions, detector metrics |
| Detection | MMDetection + MMEngine | Reproducible standard detectors and COCO evaluation |
| Tracking | Weights & Biases or MLflow; choose one | Config/metric/artifact lineage |
| Data versions | Checksummed manifests; DVC only if lab storage supports it | Reproducible data identity without committing data |
| Tests/quality | pytest, Ruff, mypy, pre-commit | Leakage, geometry, and interface safeguards |
| Packaging | `pyproject.toml` plus `uv.lock` or Conda lock | Exact rebuilds |
| Containers | Docker + NVIDIA Container Toolkit after local pilot | Checkpoint evaluation and handoff |

Do not pin versions from this planning document. During week 1, verify the lab CUDA driver and projector compatibility, then generate the lockfile from a tested environment.

## 2. Hardware

Recommended minimum:

- NVIDIA GPU, 24 GB VRAM;
- 16 CPU cores for preprocessing/data loading;
- 64 GB system RAM;
- fast 1–2 TB SSD scratch space;
- backed-up artifact storage for manifests, locks, configs, final checkpoints, and results.

An 8–12 GB GPU can run 256×256 GANs with batch size 1, but final experiment throughput becomes the dominant schedule constraint. Multi-GPU is useful for independent seeds, not required for correctness.

## 3. Planned repository layout

```text
project4_pseudo_colorization/
  README.md
  docs/
  configs/
    data/ model/ experiment/ detector/
  src/project4/
    data/ projection/ models/ training/
    composition/ detection/ evaluation/
  scripts/
  tests/
  notebooks/                 # exploration only; no canonical pipeline
  reports/figures/           # generated, selectively tracked
  pyproject.toml
  environment/               # lockfiles and container definition
```

Large local paths should be configured, not hard-coded:

```text
data/raw/                    # immutable, Git-ignored
data/interim/                # projections/crops
data/processed/              # frozen manifests and derived data
artifacts/checkpoints/
artifacts/generated/
artifacts/metrics/
```

## 4. Reproducibility rules

- Seed Python, NumPy, PyTorch, samplers, and workers; log deterministic settings.
- Store a full resolved config beside each checkpoint.
- Store Git commit and dirty-diff hash; do not represent a dirty run as a clean commit.
- Hash manifests and final checkpoints.
- Log library, CUDA, cuDNN, driver, GPU, and projector versions.
- Separate exploratory notebooks from executable pipelines.
- Make preprocessing idempotent and write outputs to versioned directories.
- Never overwrite final results; create a new run ID.
- Cache real-set feature statistics only with manifest and preprocessing hashes.
- Provide a small synthetic “toy CT” fixture so CI can test geometry without private data.

## 5. Required automated tests

### Data

- group-disjoint split assertion;
- image/mask shape and range validation;
- class-map consistency across datasets;
- annotation transform correctness;
- hash/duplicate checks.

### Projection

- analytic sphere/cube line-integral test;
- identity-rotation regression image;
- deterministic view sampling;
- empty/border mask rejection;
- physical spacing changes affect path length correctly.

### Models

- input/output shape and range;
- generator/discriminator backward pass;
- PatchNCE positive-index correctness;
- structure loss zero/monotonicity fixtures;
- checkpoint save/resume equivalence.

### Evaluation

- mask-only color statistics exclude padding;
- circular hue distance fixture;
- FID/KID sample-set identity check;
- COCO conversion fixture;
- bootstrap reproducibility.

## 6. Existing workspace reuse policy

The repository already contains `RWSC`, `v1`, and `v2` synthesis code. Treat these as candidate dependencies, not validated ground truth. Before reuse:

1. identify exact paper/code provenance and license;
2. add interface and numerical tests;
3. benchmark on a small frozen validation set;
4. isolate reused code behind an adapter;
5. cite it and record modifications.

The existing RWSC path is most relevant to post-colorization scene fusion. CycleGAN/CUT implementations should use official/reference behavior or a clearly documented reimplementation.

## 7. Deliverable packaging

Final release index should list:

- source commit/tag and environment lock;
- data acquisition instructions (not restricted data);
- manifest schema and checksums;
- projection and preprocessing commands;
- one command per train/evaluate condition;
- final configs and checkpoint hashes;
- metrics CSV/JSON plus figure-generation commands;
- model cards noting intended use and failure modes;
- technical report and reproduction log.

