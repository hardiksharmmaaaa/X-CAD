# Learning X-ray colors with U-Net

Implementation and operating guide — 16 September 2026.

## 1. Objective and scope

Train a network to predict the colors of a baggage X-ray image from its brightness alone. Original color scans from STCray and PIDray provide the targets automatically. Users do not paint material masks or assign metal/organic colors. At inference, supply a grayscale image and select one of the dataset styles learned during training.

This is a color reconstruction task. The existing `train` / `predict` commands perform material segmentation and palette rendering; use the new commands in this guide for learned colorization. No pretrained colorization weights are bundled. Artificial verification images establish software correctness only.

## 2. Scientific basis and limits

The STING-BEE paper describes using a self-supervised U-Net for grayscale-to-pseudo-color conversion in its CT augmentation pipeline (Appendix E). This implementation is an independently specified baseline, not a reproduction of unpublished hyperparameters or weights. STCray and PIDray provide RGB scans suitable as reconstruction targets. Their detection labels, captions and object masks are not required for this objective.

Training constructs `(brightness, color)` pairs from each existing color scan. “Self-supervised” here means the image supplies its own target; optimization still compares a prediction with a known target.

A grayscale conversion of a scanner image is not the same measurement as a CT projection. Scanner processing, overlapping baggage, exposure, background polarity and reconstruction differ. Success on held-out scanner images does not establish CT color accuracy. Predicted colors are learned appearance, not measurements of material composition. Use paired target-domain references to measure CT color accuracy if such references become available. Without them, CT results are qualitative demonstrations only.

## 3. Data acquisition and provenance

Download the releases through their official pages:

- STCray: <https://huggingface.co/datasets/Naoufel555/STCray-Dataset>. Access may require accepting the dataset owner's conditions. Start with original train/test scans, not `STCray_Augmented.rar`.
- PIDray: <https://github.com/lutao2021/PIDray>. Follow the release's download links and split definitions. Releases have different sizes; record the release used rather than assuming a fixed image count.

Extract locally. Use folders containing only original, unannotated RGB images. Exclude visualizations with boxes, text, segmentation palettes, screenshots of figures, generated colorizations, and unrelated images. The code can check image format and exact duplicates, but cannot establish provenance or detect every overlay automatically. Honor the source terms when downloading, using or redistributing the data. No automatic account access or dataset download is performed.

Suggested layout (actual archive folders may differ):

```text
Data/color_sources/
  stcray/train/        # Original official training images
  stcray/test/         # Original official test images
  pidray/train/
  pidray/test_easy/
  pidray/test_hard/
  pidray/test_hidden/
color_dataset/
  groups.csv
  manifest.csv
outputs/learned_colors_01/
```

## 4. Grouping and split isolation

Keep official tests held out. Derive validation from official training data. All views, related acquisitions, crops and augmentations of the same scene/object must share a group. Do not randomly split related images.

If acquisition metadata identifies groups, supply `groups.csv`:

```csv
dataset,image,group_id
stcray,scene01/view_a.png,scene01
stcray,scene01/view_b.png,scene01
pidray,scan_004.png,bag004
```

`image` is relative to its `--source` directory (or an absolute path). The mapping must cover every indexed image. Group IDs are scoped by dataset. Use unique relative names within a dataset, or absolute paths where separate source directories contain ambiguous names. Groups spanning an explicitly supplied test and training source are rejected.

If the source has been reviewed and images are independent acquisitions, the explicit `--independent-images` option assigns one group per image. It is an assumption, not an automatic leakage guarantee. A decoded-pixel SHA-256 check catches exact duplicates even if filenames or file encodings differ. Near duplicates, related views and cross-dataset scene identity still need a provenance review.

The indexer deterministically shuffles sorted training groups with a seeded generator and reserves approximately `--val-fraction` (default 0.1) per dataset. Each dataset needs at least two training groups unless you supply explicit validation directories. Official test entries remain test. Explicit train/val directories can be provided with `--val-fraction 0`.

The generated manifest has `image,dataset,group_id,split,sha256` columns. Image paths are resolved relative to the manifest. You may create this CSV yourself; the validator checks the same constraints. Preparation does not copy large image collections or generate a second grayscale collection. Grayscale inputs are produced during loading.

The checkpoint also records source pixel hashes and group splits. Evaluation rejects known training images/groups presented as validation or test, and rejects known validation images/groups presented as test, even through a different manifest. This check does not replace reviewing near duplicates and real acquisition identity.

## 5. Network and color representation

Convert sRGB to CIE Lab using the D65 reference white. The input is `L / 50 - 1`; targets are `(a, b) / 128`. These are floating-point Lab values, not OpenCV's packed 8-bit Lab encoding. Conversion uses NumPy and requires no extra color library.

The U-Net has four downsampling stages, skip connections and a symmetric decoder. Default widths are 32, 64, 128, 256 and 512. Blocks use two 3x3 convolutions, GroupNorm and ReLU. Bilinear upsampling matches skip dimensions. A 1x1 convolution and tanh predict two continuous color channels.

A one-hot dataset style is concatenated to the L input. A learned style embedding also adds a bias to the final decoder features, retaining the style signal after normalization even in uniform regions. Both datasets can therefore train a shared network while preserving their color conventions. The style vocabulary is saved in the checkpoint; inference rejects styles absent from training. A one-dataset run uses the same interface.

```text
RGB reference ──> Lab ──> L + dataset style ──> U-Net ──> predicted a,b
                   │                                      │
                   └──────── target a,b ── L1 loss ─────────┘

Inference: grayscale ──> L + style ──> predicted a,b
                    original L + predicted a,b ──> RGB PNG
```

Images are resized with preserved aspect ratio and centered in a square canvas. A validity mask excludes padding from loss and metrics. Joint horizontal/vertical flips are optional. No random hue changes are used because they would alter the target color convention.

At inference, chroma is cropped out of the padded canvas and resized to the original image dimensions. The original input L channel is used for reconstruction, retaining high-resolution brightness detail. RGB gamut clipping can slightly alter final luminance. Color detail is limited by network resolution.

## 6. Optimization and selection

The baseline objective is mean absolute error over valid a,b values, normalized by 128. The optimizer is AdamW; defaults are learning rate 0.0003 and weight decay 0.0001. There is no adversarial loss. L1 can produce muted colors when the target is ambiguous; establish this baseline before adding distributional color losses or a discriminator.

Training samples datasets evenly in expectation using inverse dataset-frequency sampling. Validation processes every validation image once and reports each dataset independently. Checkpoint selection minimizes the arithmetic mean of dataset-level validation chroma errors, so the larger dataset does not dominate selection. White backgrounds can still dominate pixel metrics: examine foreground crops and example comparisons as well.

The seed controls model initialization, sampling and flip augmentation. Optional CUDA mixed precision reduces memory use. Exact results across GPU/software versions are not guaranteed. Use `last.pt` to resume optimizer and random-generator state; `--epochs` is the desired total epoch count. `best.pt` is selected using validation only. Evaluate test data after model choices are fixed.

## 7. Environment and commands

Run commands from the active `2D_colorization` project directory. This computer has PyTorch 2.5.1+cu118 and an RTX 4090 in the following environment:

```powershell
$mlPython = "C:\Users\Anigma_PC\anaconda3\envs\qwen_VL\python.exe"
& $mlPython run.py --help
```

On another machine use its Python executable and install `requirements-ml.txt`, selecting the appropriate PyTorch build for that machine. The learned workflow uses only PyTorch, NumPy and Pillow.

### Prepare and audit the dataset

Example with group metadata (replace source paths with the actual extracted folders):

```powershell
& $mlPython run.py prepare-colors --source stcray train Data/color_sources/stcray/train --source stcray test Data/color_sources/stcray/test --source pidray train Data/color_sources/pidray/train --source pidray test Data/color_sources/pidray/test_easy --source pidray test Data/color_sources/pidray/test_hard --source pidray test Data/color_sources/pidray/test_hidden --groups color_dataset/groups.csv --output color_dataset/manifest.csv
& $mlPython run.py validate-colors --manifest color_dataset/manifest.csv
```

Only if independent acquisition has been verified, replace `--groups color_dataset/groups.csv` with `--independent-images`. Do not use this flag just to bypass missing grouping information. The code never invents object identity from a filename. Indexing checks every image and can take time on the full datasets.

### Train

```powershell
& $mlPython run.py train-colors --manifest color_dataset/manifest.csv --output outputs/learned_colors_01 --epochs 50 --size 256 --batch-size 8 --base-channels 32 --augment --amp --device cuda
```

These are starting settings, not accuracy or runtime guarantees. Lower batch size first if memory is exhausted. `--workers 0` is the conservative Windows default. Increase workers only after a baseline run succeeds. Start with a small, independently grouped subset to check the complete pipeline before using the full corpus.

Resume an interrupted run in its existing output directory:

```powershell
& $mlPython run.py train-colors --manifest color_dataset/manifest.csv --output outputs/learned_colors_01 --resume outputs/learned_colors_01/last.pt --epochs 100 --device cuda
```

Resume restores saved training settings. Dataset content and grouping must match the saved audit fingerprint. Use a new run for changed data/settings. Full validation audits are intentional and may take time.

### Predict your prepared CT views

```powershell
& $mlPython run.py predict-colors --checkpoint outputs/learned_colors_01/best.pt --input material_dataset/threats_unet/images --style stcray --output outputs/threats_learned_stcray --device cuda
& $mlPython run.py predict-colors --checkpoint outputs/learned_colors_01/best.pt --input material_dataset/threats_unet/images --style pidray --output outputs/threats_learned_pidray --device cuda
```

The input must be ordinary 8-bit grayscale/RGB images. Raw 3D CT TIFFs, image stacks, 16-bit measurements and transparent images are rejected; generate and consistently normalize 2D grayscale projections first. An RGB input supplies only its L channel to the network. Do not pass source RGB chroma to the model.

### Evaluate held-out references

```powershell
& $mlPython run.py evaluate-colors --manifest color_dataset/manifest.csv --checkpoint outputs/learned_colors_01/best.pt --split test --output outputs/learned_colors_test --device cuda
```

Evaluation reports normalized a,b MAE, Lab chroma error in Lab units, RGB MAE, mean per-image RGB PSNR, and improvement against a zero-chroma grayscale baseline. Metrics use valid pixels at the checkpoint's training resolution; they are not full-resolution CT benchmarks. The report includes per-dataset values and a small set of grayscale/prediction/reference comparisons. There is no material classification score because material classes are not predicted.

## 8. Saved artifacts

| Artifact | Purpose |
|---|---|
| `manifest.csv` and adjacent audit JSON | Source image index, splits, groups and integrity checks |
| `config.json` | Architecture, normalization, styles and training settings |
| `data_audit.json` | Dataset counts, split checks and reproducibility fingerprint |
| `history.json` | Training/validation metrics by epoch and dataset |
| `best.pt` | Model selected on validation chroma error |
| `last.pt` | Latest completed epoch, optimizer and random state for resume |
| Prediction `manifest.json` | Checkpoint, style, input/output provenance and completion flag |
| `*_color.png` | Learned RGB prediction at original input dimensions |
| Evaluation `metrics.json` and comparisons | Held-out reconstruction measurements and visual examples |

Outputs must be new/empty directories, outside input directories. Resume is the explicit exception for its original run directory. Checkpoints are loaded with `weights_only=True` and validated against this workflow's format. Material-segmentation checkpoints are incompatible. The workflow does not assign a calibrated confidence or a material label to its colors.

## 9. Acceptance and development sequence

1. Verify Lab conversion against known reference colors and round-trip tolerances.
2. Verify group isolation, duplicate detection, image formats and padding exclusion.
3. Verify the network updates weights and reduces reconstruction error on artificial pairs.
4. Complete a small training, resume, prediction and evaluation run; verify sizes, styles and checkpoint rejection.
5. Train on original scanner datasets. Select hyperparameters on validation groups only.
6. Report per-dataset held-out performance, including a grayscale baseline and visual foreground inspection.
7. Apply the model to CT views, compare both styles, and document the domain gap. Add paired CT references for quantitative target-domain claims.

The implementation includes automated checks for steps 1–4. Completing steps 5–7 requires the real dataset files and a trained checkpoint. Do not represent a synthetic smoke-test checkpoint as a trained STCray/PIDray model.

## 10. Troubleshooting

- **Missing source folder:** update `--source` to the extracted image directory; archive layouts are not assumed.
- **Grayscale training image:** use original RGB references. A grayscale image supplies no color target and is rejected.
- **Duplicate/group leakage:** correct source selection or grouping. Do not simply rename images; hashes use decoded pixels.
- **Missing train/val style:** provide independent groups for every dataset style you intend to train.
- **Unknown style:** use a style listed in the checkpoint config. It cannot generate an untrained scanner convention.
- **Pale predictions:** inspect class/color frequency and foreground errors, training duration and target consistency. L1 regression can average ambiguous colors.
- **Wrong CT colors:** inspect input polarity, contrast and projection preprocessing; measure target-domain performance before changing the architecture.
- **CUDA out of memory:** lower batch size or image size. Keep checkpoint preprocessing consistent at inference.
- **Interrupted run:** resume `last.pt`; an unfinished epoch is rerun. A checkpoint is written through a temporary file and replaced atomically.

## 11. References

- STING-BEE / STCray paper, including augmentation and scanner discussion: <https://arxiv.org/html/2504.02823v1>.
- Official STCray release: <https://huggingface.co/datasets/Naoufel555/STCray-Dataset>.
- Official PIDray repository and download links: <https://github.com/lutao2021/PIDray>.
- Colorful Image Colorization, background on automatic color reconstruction and ambiguity: <https://richzhang.github.io/colorization/>.
- PyTorch checkpoint loading documentation: <https://docs.pytorch.org/docs/stable/generated/torch.load.html>.

The architecture, loss, data adapter, style conditioning and commands above are design choices of this project; they are not claimed to be the STCray authors' released implementation.

## 12. Implementation verification

The implementation is in `colorization/color_data.py` and `colorization/learned_colors.py`, routed through `colorization/cli.py`. The grouping template is in `color_dataset/`. Automated checks are in `tests/test_learned_colors.py`.

On 16 September 2026, all 29 project tests passed in the existing PyTorch environment. These included CPU learning, exact CPU resume equivalence, CUDA mixed-precision training/resume on the RTX 4090, Lab conversion, split/hash checks, style conditioning, inference dimensions, and evaluation. The pre-existing screenshot, material-segmentation and CT projection tests also passed.

To reproduce the checks:

```powershell
& $mlPython -m unittest discover -s tests -v
```

These checks use temporary artificial images and delete their temporary checkpoints. They do not demonstrate accuracy on STCray, PIDray, or CT projections. Real-dataset training and its held-out accuracy remain pending availability of the dataset files.
