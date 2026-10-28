# How the threat colorization codebase fits together

Updated: 21 October 2026.

## Day 1: files to open and run

Open [results.html](results.html) for the new honest side-by-side comparison. Choose an object, angle and U-Net seed. Start with raw outputs; the white-background option only applies the same mask to every output. GAN/CUT generate full frames; region U-Nets use the supplied mask. A source mask is not learned segmentation.

| File | Simple purpose |
| --- | --- |
| `scripts/build_demo_comparison.py` | Loads existing checkpoints and runs the same 84 CT images through 17 checkpoints; no training |
| `scripts/demo_results_template.html` | Layout and controls for the results page |
| `work_comparison_v1/manifest.json` | Connects each input, mask, model, output and diagnostic |
| `work_comparison_v1/inputs/` | Frozen CT input images and masks |
| `work_comparison_v1/checkpoint_inventory.json` | Training descriptions, checkpoint paths and SHA-256 hashes |
| `work_comparison_v1/metrics.json` | Structure/background diagnostics, not color correctness scores |
| `start_demo.ps1` | Starts the existing upload/mask/colorization/export app at localhost:8000 |
| `scripts/verify_live_demo.py` | Sends one shared CT example through the real app and compares its pixels with the saved pilot output |

Run the launcher from the workspace with `.\DL_Proj\start_demo.ps1`. To refresh only the page, run `scripts/build_demo_comparison.py --render-only` with the ML Python interpreter. Keep the HTML and its output folder together. The app still uses the original knife pilot; the comparison additionally includes STCRay, transfer/fresh U-Nets, CycleGAN, CUT and historical SP-CUT.

This guide explains the existing files and how we will connect them to get good colorization of CT-derived threats. Read [agents.md](agents.md) for the detailed next-work instructions and implementation issues.

**The main idea:** CT gives us the object's shape and a grayscale projection. Real scanner X-rays teach the model a color appearance. Masks tell the pipeline which pixels belong to the threat. The output is a plausible colored threat image.

All paths in backticks below start from the workspace root, `D:/2D_Colorization/X-CAD`, unless stated otherwise. Clickable links are relative to this guide inside DL_Proj. A directory or historical report can exist even when its large raw images/checkpoints are not present; verify those files before running a job.

## 1. The whole picture

```text
3D CT volume                         Real colored scanner X-rays
      |                                          |
Generate a 2D projection               Prepare masks and training examples
      |                                          |
Grayscale image + threat mask          Learn scanner colors / appearance
      |                                          |
      +-------------- trained model -------------+
                             |
                  Colored threat prediction
                             |
               Compare models on the SAME input
                             |
                    DL_Proj/result.htm
```

There are two ways we already train models:

| Training route | What goes into training | What it learns | What happens at CT inference |
|---|---|---|---|
| U-Net reconstruction | Brightness from a real colored X-ray, optionally its threat mask, and that same X-ray's true color channels | Reconstruct scanner colors from brightness/shape | Apply the learned rule to a CT projection; transfer must be tested because CT looks different |
| CycleGAN / CUT | A set of grayscale CT projections and a separate set of colored real X-rays | Translate between the two appearances without matching image pairs | Supply only a grayscale CT projection to the generator |

The current whole-threat mask separates foreground from background. It does not identify blade versus handle. Part masks are a possible later extension, not a capability of every existing checkpoint.

## 2. What each folder contributes

| Folder | Easy explanation | What we will reuse |
|---|---|---|
| [2D_colorization](../2D_colorization/README.md) | Original toolbox: CT projection, simple tinting, material-model scaffolding and learned ColorUNet colorization | Projection/color-processing code and any verified compatible ColorUNet checkpoint |
| [Colorization_newdata_exp](../Colorization_newdata_exp/README.md) | A small knife ColorUNet experiment using the shared toolbox | Historical reconstruction baseline and local colored knife images |
| [threat_colorization](../threat_colorization/README.md) | RegionUNet specifically focused on masked threats | Mask-aware preprocessing, RegionUNet, Lab conversion and prediction code |
| [experiment-blur](../experiment-blur/OBSERVATIONS.md) | Tests whether CT brightness and sharpness explain color problems | Exposure/stretch/blur methods and evidence for a controlled preprocessing comparison |
| [UNET_exp](../UNET_exp/agent.md) | Fresh versus pretrained RegionUNet experiments, including a newer completed STCRay run | The newer locked checkpoints, corrected masks, protocols and result reports |
| [DL_Proj](README.md) | Course Project 4's CT -> unpaired colorization -> scene -> detector pipeline | Shared CT projections, CycleGAN/CUT/SP-CUT outputs, comparison page and future integration |

These folders are related experiments, not six unrelated products. We should connect their working components rather than copy their implementations into another package.

## 3. The database is a set of files

There is no SQL database to configure for this workflow. Images and volumes are stored in folders. A **manifest** is a JSON or CSV index telling the program where each image/mask is, which object it belongs to, and whether it is for training, validation or testing.

For example, a record conceptually says:

```text
sample ID:       knife_view_07
image:           path to the grayscale projection
mask:            path to the matching black/white mask
object ID:       physical_knife_01
view:            projection angle
split:           validation
```

The real manifests have their own schemas; this example is explanatory, not a new schema already implemented.

### Raw inputs

| Data location | What it contains / why it matters |
|---|---|
| `2D_colorization/Data/Threats_Volumes_1/` and `2D_colorization/Data/Threats_Volumes/` | CT TIFF stacks used by the DL_Proj source builder. Not every discovered volume produces usable signal. |
| `CT_Volumes/pocketknife-images/PocketKnife2.vol` and `.vgl` | Pocketknife volume and metadata. Read the volume for true projection generation. |
| `CT_Volumes/pocketknife-images/` PNG files | Historical 2D viewer images. They must not be silently equated with actual line-integral projections. |
| `CT_Volumes/wrench-images/` | Historical wrench viewer images used in U-Net comparisons; inspect dimensions/type before treating any TIFF as 3D. |
| `Colorization_newdata_exp/knife-xray/` | 52 local colored knife X-rays, used by the original region pilot and other local experiments. |
| `UNET_exp/wrench_Xray/wrench/` | Local colored wrench scans. Different manifests retain different counts/duplicates; use the intended run's frozen manifest. |
| `threat_colorization/masks/` | Original reviewed local threat masks. |
| `UNET_exp/data/masks/` | Historical local masks; some old wrench masks included suitcase pixels. Prefer the newer reviewed manifest for the corrected experiment. |
| `STCray_data/` and `2D_colorization/STCray_data/` | Historical dataset destinations. At this review these contain directory structure and copy reports but no JPEG payload. Resolve actual images/cache from the run manifests before training. |
| `DL_Proj/data/dataset_registry.csv` | A registry of expected datasets/releases, not the images. Entries still contain pending provenance fields. |

### Prepared data and authoritative manifests

| File or folder | What it tells us |
|---|---|
| [DL_Proj combined manifest](work/manifests/all.json) | Source/target image paths, masks, object groups and splits for the local GAN/CUT experiments |
| [DL_Proj split summary](work/manifests/summary.json) | Number of images in each domain/split |
| `DL_Proj/work/source/images/`, `source/masks/`, `source/manifest.json` | 336 prepared CT projections and their support masks |
| `DL_Proj/work/target/images/`, `target/masks/`, `target/manifest.json` | 105 prepared local colored X-ray instances |
| [Original region training manifest](../threat_colorization/data/train_manifest.json) | The 52-image training-only knife experiment, including image/mask provenance |
| `2D_colorization/color_dataset/stcray/manifest.csv` | Older ColorUNet STCRay index; historical paths may need resolving |
| `UNET_exp/data/threat_manifests/` | Historical local X-ray and CT viewer-image indexes |
| [New STCRay source manifest](../UNET_exp/runs/stcray_v1/source_manifest.json) | Source data for the newer STCRay RegionUNet experiment |
| [New reviewed target manifests](../UNET_exp/runs/stcray_v1/target_manifests_reviewed.json) | Corrected local knife/wrench masks and records for that experiment |
| [Split audit](../UNET_exp/runs/stcray_v1/split_audit.json) | Exclusions, grouping and coverage limitations |
| [Mask amendment](../UNET_exp/runs/stcray_v1/protocol_amendment_masks.json) | Explains corrections to the historical wrench masks; read alongside the original protocol |

**Why groups matter:** putting one view of a knife in training and a nearly identical view in testing can make a model look better than it generalizes. DL_Proj groups source projections by CT object. Some local U-Net studies only measure new views of the same object; they do not demonstrate performance on new physical objects.

## 4. CT preprocessing: make the image the model will see

| File | Simple responsibility |
|---|---|
| [data/ct.py](src/project4/data/ct.py) | Find/load CT volumes and estimate foreground masks |
| [projection/drr.py](src/project4/projection/drr.py) | Rotate/resample a volume and produce 2D projections, with projected masks |
| [data/projections.py](src/project4/data/projections.py) | Generate the configured views, scale grayscale values and produce standard crops |
| [data/crops.py](src/project4/data/crops.py) | Crop around the mask and fit the object into a square without stretching its aspect ratio |
| [02_build_source.py](scripts/02_build_source.py) | Run the CT source-building stage and write prepared images/manifests |
| [Older CT projection module](../2D_colorization/colorization/ct_projection.py) | Existing CT projection tools used by earlier work |
| [Blur experiment](../experiment-blur/scripts/run_experiment.py) | Compare native-resolution and model-resolution blur on CT projections |
| [Brightness experiment](../experiment-blur/scripts/run_brightness.py) | Compare exposure adjustment and brightness-distribution matching |

“DRR” means a simulated radiograph computed from a volume. Current local experiments use relative/arbitrary intensities; they are not calibrated material measurements. DL_Proj currently generates a yaw orbit, not a uniform set of arbitrary 3D orientations.

The blur experiment keeps the displayed brightness unblurred while optionally smoothing the predictor's brightness input. Its reference-palette distances measure average appearance, not pixelwise CT color accuracy.

## 5. Prepare colored training examples

| File | Simple responsibility |
|---|---|
| [data/xray.py](src/project4/data/xray.py) | Load a real X-ray and use a supplied mask, or estimate foreground if one is missing |
| [03_build_target.py](scripts/03_build_target.py) | Produce normalized target crops and masks for DL_Proj |
| [04_build_manifests.py](scripts/04_build_manifests.py) | Combine source/target records and assign splits |
| [data/manifests.py](src/project4/data/manifests.py) | Save/load/validate records and check group separation |
| [Region data.py](../threat_colorization/src/threat_colorization/data.py) | Prepare masked foreground crops and model input for RegionUNet |
| [Region color_space.py](../threat_colorization/src/threat_colorization/color_space.py) | Convert between RGB display colors and Lab learning channels |
| [ColorUNet color_data.py](../2D_colorization/colorization/color_data.py) | Build real-X-ray brightness/color pairs and load the older learned-color data |
| [STCRay experiment script](../UNET_exp/stcray_experiment.py) | Prepare/train/evaluate the newer RegionUNet source and target comparisons |

Lab separates **L = lightness** from **a,b = color components**. The U-Nets can predict a,b while using the supplied lightness to reconstruct RGB. This helps retain input brightness detail, but CT lightness still needs suitable preprocessing and output color conversion can clip colors.

Important: the completed `stcray_v1` run did not use segmented STCRay threat masks. Its source mask identifies the valid image rectangle. Foreground-only STCRay extraction is therefore still a future improvement, even though STCRay training itself is done.

## 6. Models and their training code

| Model | Definition | Training entry point | Input and output |
|---|---|---|---|
| RegionUNet | [threat_colorization/model.py](../threat_colorization/src/threat_colorization/model.py) | [run.py](../threat_colorization/run.py), with behavior in [cli.py](../threat_colorization/src/threat_colorization/cli.py) | Brightness + mask -> Lab a,b |
| RegionUNet STCRay / transfer / fresh | Same model family; check frozen run code for reproduction | [UNET_exp/stcray_experiment.py](../UNET_exp/stcray_experiment.py) | STCRay reconstruction followed by local transfer comparisons |
| Historical local RegionUNet transfer | Same RegionUNet family | [train_transfer.py](../UNET_exp/train_transfer.py), [train_fresh.py](../UNET_exp/train_fresh.py) | Knife-initialized versus fresh local training; old results have documented limitations |
| ColorUNet | [learned_colors.py](../2D_colorization/colorization/learned_colors.py) | [2D_colorization/run.py](../2D_colorization/run.py), `train-colors` workflow | X-ray brightness and dataset-style conditioning -> continuous Lab colors |
| CycleGAN | [models/cyclegan.py](src/project4/models/cyclegan.py) | [05_train_translation.py](scripts/05_train_translation.py) | Grayscale CT domain -> RGB scanner domain, with reverse mapping/cycle loss in training |
| CUT | [models/cut.py](src/project4/models/cut.py) | Same translation entry point | Grayscale CT -> RGB; adversarial and patch-contrastive losses |
| SP-CUT | Same CUT file, enabled structure penalty | Same entry point with structure configuration | CUT plus a structure-preservation penalty; current mask wiring needs correction |

Supporting DL_Proj model files:

- [networks.py](src/project4/models/networks.py): ResNet generator, discriminator and patch-feature projection layers.
- [losses.py](src/project4/models/losses.py): how training penalizes wrong appearance or changed structure.
- [registry.py](src/project4/models/registry.py): selects the requested model.
- [data/dataset.py](src/project4/data/dataset.py): supplies training image batches; currently does not forward A_mask.
- [training/translation.py](src/project4/training/translation.py): epoch loop, learning-rate schedule, validation and checkpoint writing.
- [configs/default.yaml](configs/default.yaml): paths, resolution, epochs, learning rates and selected model.
- [configs/smoke.yaml](configs/smoke.yaml): small pipeline-check settings, not final experimental settings.
- [config.py](src/project4/config.py) and [scripts/_common.py](scripts/_common.py): load settings and resolve paths.

“GAN” is a family of adversarial training methods, not a fourth separate saved model here. CUT also uses a GAN loss. “U-Net” describes an architecture; its training objective can be supervised reconstruction or part of an unpaired system.

## 7. Checkpoints: the saved knowledge of a trained model

A `.pt` checkpoint stores learned weights and sometimes optimizer/settings/history. Use the matching model and preprocessing to load it. `best.pt` and `final.pt` are not interchangeable selection rules.

| Candidate | Where to find it | Interpretation |
|---|---|---|
| New STCRay RegionUNet | `UNET_exp/runs/stcray_v1/models/stcray_pretrain/best.pt` | Completed source run; source masks cover image support |
| New local fresh/transfer models | `UNET_exp/runs/stcray_v1/models/<threat>_<fresh-or-transfer>_<seed>/best.pt` | Knife/wrench, seeds 42, 123, 2026; same-object local evaluations |
| Authoritative list for these 13 checkpoints | [locked_checkpoints.json](../UNET_exp/runs/stcray_v1/locked_checkpoints.json) | Exact paths and hashes; all listed paths existed during this review |
| Original masked knife pilot | `threat_colorization/outputs/region_scratch_256_seed42/final.pt` | Trained on all 52 knife views; useful pilot, not independent generalization evidence |
| Historical local U-Nets | `UNET_exp/outputs/pretrained/<threat>/final.pt` and `outputs/fresh/<threat>/final.pt` | “Pretrained” here means knife-initialized; do not confuse with the newer STCRay run |
| Older STCRay ColorUNet | Historical path: `2D_colorization/outputs/stcray_unet_256_01/` | Checkpoint review records 44 epochs, but no checkpoint files were found in this directory during this review; locate before reuse |
| CUT | `DL_Proj/work/checkpoints/cut/best.pt` | Current local unpaired pilot |
| SP-CUT | `DL_Proj/work_sp_cut/checkpoints/sp_cut/best.pt` | Current structure-penalty pilot, with issues in agents.md |
| CycleGAN | `DL_Proj/work_cyclegan/checkpoints/cyclegan/best.pt` | Current local unpaired pilot |

Do not compare MAE numbers from different runs without checking mask coverage, normalization and dataset. They may not measure the same thing.

## 8. Prediction and viewing results

| File or folder | What it does |
|---|---|
| [06_generate.py](scripts/06_generate.py) | Loads a DL_Proj checkpoint and writes generated images plus a manifest |
| `work/generated/cut/` | CUT images, masks and source associations |
| `work_sp_cut/generated/sp_cut/` | SP-CUT images and manifest |
| `work_cyclegan/generated/cyclegan/` | CycleGAN images and manifest |
| [evaluate_ct_folder.py](../threat_colorization/scripts/evaluate_ct_folder.py) | Historical masked-region inference/reporting on supplied CT viewer inputs |
| [UNET_exp/evaluate_comparison.py](../UNET_exp/evaluate_comparison.py) | Existing U-Net inference and comparison utilities |
| [New completed U-Net report](../UNET_exp/runs/stcray_v1/report/result_with_analysis.html) | STCRay evaluation, local fresh/transfer comparisons and qualitative CT viewer outputs |
| [New completion marker](../UNET_exp/runs/stcray_v1/completed.json) | Confirms evaluation/report stage was marked complete |
| [build_result_page.py](scripts/build_result_page.py) | Builds the current offline DL_Proj gallery using existing outputs; does not train models |
| [result.htm](result.htm) | Current 336-sample CycleGAN/CUT/SP-CUT viewer and project review |
| `DL_Proj/result_assets/` | Deterministic blue/amber palette controls created by the page builder |

The current `result.htm` must stay with its referenced `work*/` and `result_assets/` folders. It is not a self-contained HTML attachment. It currently does not include the newer U-Net checkpoint predictions on the DL_Proj projections.

To rebuild the existing gallery, from `DL_Proj` with Python and Pillow:

```powershell
python scripts/build_result_page.py
```

This regenerates the HTML and palette controls. It does not fix training issues or add a U-Net comparison automatically.

## 9. What the scores actually tell us

| Score / observation | What question it answers | What it cannot establish alone |
|---|---|---|
| Lab a,b MAE on a real X-ray reconstruction | Can the model recover that X-ray's colors from its own brightness? | Correct colors on a different CT domain |
| Distance to mean training chroma | Does the average predicted palette resemble the reference average? | Correct color at each location |
| FID/KID | Are two sets of images similar in a feature representation? | Preserved geometry or true material colors |
| Gradient correlation / source-output SSIM | How similar are brightness structures? | Whether an unpaired target color is correct |
| Foreground/boundary review | Are there halos, color leakage, missing holes or changed edges? | Generalization to objects never evaluated |
| Across-view review | Do nearby viewpoints behave consistently? | Physical material recovery |
| Detector AP | Does synthetic augmentation help detection under the chosen protocol? | Color quality by itself |

For saved DL_Proj numbers, see [comparison/summary.json](comparison/summary.json). The newer U-Net [metrics.json](../UNET_exp/runs/stcray_v1/report/metrics.json) is a separate evaluation. Neither is a head-to-head comparison on shared CT projections yet.

## 10. Later Project 4 stages

These files are already implemented but are not the immediate focus for improving colorization:

| Files | Purpose |
|---|---|
| [07_compose.py](scripts/07_compose.py), [composition/compose.py](src/project4/composition/compose.py) | Paste generated threats into procedural backgrounds and create bounding boxes |
| [08_train_detector.py](scripts/08_train_detector.py), `src/project4/detection/` | Train/evaluate Faster R-CNN with real-only versus augmented data |
| [09_eval_appearance.py](scripts/09_eval_appearance.py), `src/project4/evaluation/` | Appearance, color and structural evaluation |
| [10_eval_detector.py](scripts/10_eval_detector.py) | Detector checkpoint evaluation |
| [11_make_report.py](scripts/11_make_report.py) | Generate the existing report and figures |
| [run_all.py](scripts/run_all.py) | Execute the whole DL_Proj pipeline; do not run casually to view results |
| [run_comparison.py](scripts/run_comparison.py) | Execute the model cohort; may launch training |
| [tests/](tests/) | Existing projection, data, model, composition and metric checks |
| [environment baseline](environment/ENVIRONMENT_BASELINE.md), [dependency lock](environment/requirements-core.lock.txt), [pyproject.toml](pyproject.toml) | Recorded environment/package information |

## 11. The proposed integration, in easy terms

**Already available:** trained models, prepared CT projections, masks, preprocessing experiments and separate reports.

**Still to build:** one comparison that feeds the same CT projection and mask to those existing models and records every preprocessing choice.

```text
DL_Proj/work/source/          one shared set of real CT projections + masks
          |
          +--> RegionUNet adapter --> region output
          +--> fresh/transfer adapters --> U-Net outputs
          +--> CUT adapter --> CUT output
          +--> CycleGAN adapter --> CycleGAN output
          +--> SP-CUT adapter --> SP-CUT output
          |
          v
DL_Proj/work_comparison_v1/   proposed new run folder, not built yet
          |
          v
DL_Proj/result.htm           extend to show the matched comparison
```

Adapters are small wrappers that load the right checkpoint, apply its expected normalization and save output in a common format. They should reuse the existing packages, not reimplement them.

First compare existing candidates. Then choose a justified change: better preprocessing, foreground-only STCRay training, a corrected region-aware CUT loss, or part masks. Only retrain when that comparison explains what the new run is intended to fix.

The end goal is a reproducible flow: **CT volume -> projection + mask -> chosen preprocessing -> trained colorizer -> clean colored threat**, with a simple command and saved settings for every result.
