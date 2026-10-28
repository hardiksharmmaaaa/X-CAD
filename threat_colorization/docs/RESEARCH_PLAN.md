# From X-ray training to consistent CT threat colorization

Research record and proposed pocketknife pilot, 1 October 2026.

## Objective and constraints

Produce a 2D scanner-style color image of a known physical threat from its CT data, with colors that agree with real X-ray references across viewing angles. Prove the approach on the pocketknife in the app before extending it to more than ten threats.

- Learn the colorization U-Net from the supplied real color X-rays, using brightness as input and scanner colors as targets.
- Train and evaluate on the isolated threat region. Background outside the mask must not enter the region input or contribute to its loss.
- Keep CT development examples separate from training and from untouched final evaluation examples.
- Use the actual CT volume for the proposed projection workflow. The existing `PocketKnife2 *.png` files are shaded viewer screenshots, not transmission projections.
- Preserve the current checkpoints and baseline results. New experiments use new output directories and explicit configuration/provenance.
- Distinguish visually plausible scanner appearance from measured reference-color agreement and from physical material identification.

This document records completed investigations and a proposed research direction. Blur training, calibrated pocketknife projections, part-guided training and their app integration have **not** been implemented or validated by the investigations described here.

## What has been established

### The earlier whole-image X-ray experiment works within a narrow domain

`Colorization_newdata_exp/outputs/knife_scratch_test` contains eight held-out X-ray comparisons. Each panel is grayscale input / U-Net prediction / scanner reference.

| Property | Verified value |
| --- | --- |
| Physical data | One knife and a shared baggage scene |
| Split | 36 training, 8 validation, 8 test images |
| Grouping | 12 heuristic view groups; no recorded group crosses splits |
| Model | Random-initialized `ColorUNet`, whole-image brightness plus scanner-style conditioning |
| Selected checkpoint | `knife_scratch_256_seed42/best.pt`, epoch 144 |
| Test normalized a,b MAE | 0.023401832110486645 |
| Grayscale baseline normalized a,b MAE | 0.06863943324438672 |
| Relative error reduction | 65.9%, **not an accuracy percentage** |

All eight comparison PNGs were independently reconstructed with zero differing pixel-channel values. The checkpoint's split index matches the current manifest, whose image hashes validate. The network receives brightness and style, not the reference chroma.

The test scores include baggage/background at model resolution, not just the knife. Closely related views of the same object and scene remain across the heuristic groups. These results demonstrate scanner-color reconstruction on related X-ray views; they do not demonstrate new-object, independent-session or CT transfer accuracy.

References: [original protocol](../../Colorization_newdata_exp/analysis/experiment_protocol.json), [experiment README](../../Colorization_newdata_exp/README.md), [shared implementation](../../2D_colorization/colorization/learned_colors.py).

### The region model and app reproduce the same predictions

The region model is a separate experiment, not the earlier whole-image checkpoint:

| Property | Region experiment |
| --- | --- |
| Training | All 52 original X-rays; no held-out X-ray validation/test split |
| Checkpoint | `outputs/region_scratch_256_seed42/final.pt`, epoch 150 |
| Input | Tight threat crop; mask-weighted resize; aspect-preserving 256-square packing |
| Channels | Lab L/50-1 and binary threat mask |
| Prediction | Lab a/128 and b/128 |
| Loss | Equal per-image mean a,b L1 over threat pixels only |
| Architecture | Four downsampling stages; GroupNorm; about 7.85 million parameters |
| Checkpoint SHA-256 | `ce4df69cb6b055da85af9b147fe082c772804f20af33f8b302cad1342a1ece42` |

Six saved app results were independently reproduced exactly. Upload decoding also matched saved normalized pixels exactly in all six cases. The original training-gallery sample 000 was reproduced as a byte-identical JPEG. All 52 source/mask records validate against the checkpoint records, and the six region unit tests passed.

The evidence does not indicate an app color tint, RGB/BGR swap or different checkpoint as the explanation for those saved region results. The app imports the experiment's `infer()` implementation and sets evaluation mode.

Historical source caveat: `model.py` and `run.py` match their training-time hashes; `data.py` does not. A hash does not recover the exact historical source. The empirical app parity and training-gallery reproduction checks nevertheless pass.

See [inference audit](reports/inference_audit_20261001/index.html), [measurements](reports/inference_audit_20261001/report.json), and [reproduction script](audit_inference.py).

### Mask errors affect both crop and effective object resolution

Some saved screenshot masks include viewer text and orientation axes. A few distant selected pixels expand the crop to almost the whole screenshot, shrinking the knife in the 256-square input. Other edits remove substantial portions of the object.

- `PocketKnife2 50`: saved crop width 1,555 pixels; diagnostic object-only crop width 478 pixels.
- One edited `PocketKnife2 30` mask excludes about 61% of a diagnostic object mask's support.
- Mask cleanup substantially changes the predictions, but does not reliably restore the desired blade color.

These diagnostic masks and descriptive hue fractions are not independent segmentation ground truth or material-accuracy measurements.

### The supplied 15-image folder is CT development data

`data/validation_pocket_knife` contains `PocketKnife2 1.png` through `PocketKnife2 15.png`. All 15 are byte-identical copies of the correspondingly named original CT screenshots. None duplicates an X-ray training image.

Each screenshot was processed by retaining the largest connected component above grayscale 8/255, preserving black interior holes. All 15 source crops, masks and overlays were visually reviewed by Codex for qualitative development evaluation; this is not expert ground truth. Viewer labels/axes are excluded. This method is specific to black-background screenshots, not a general X-ray segmenter.

Observed predictions:

- Open-blade views 2-6 have substantially blue blades, with mixed green/blue handles.
- View 7 remains mostly pale green, including the exposed blade.
- Views 14 and 15 show different blade colors despite clean masks.
- A whole-object blue fraction cannot measure correctness: real training references contain substantial green in handle regions.

All output masks, alpha channels, sizes, source hashes and white-background invariants passed checks. The first-image direct prediction matched the app exactly. No training occurred; weights and the training manifest were unchanged.

No paired color references were supplied for these screenshots, so numerical color accuracy is unavailable. Some views had already appeared in previous app investigations. Treat the 15 images as development data, not an untouched final test set.

See [15-image gallery](reports/validation_pocket_knife_20261001/index.html), [report](reports/validation_pocket_knife_20261001/report.json), [manifest](reports/validation_pocket_knife_20261001/manifest.json), and [evaluation script](evaluate_ct_folder.py).

## Working explanation

The leading explanation is a change in input appearance and image formation, compounded by mask/crop errors and limited training diversity.

X-ray brightness reflects transmission through overlapping structures. The existing CT screenshots show rendered surfaces, lighting and highlights. The same physical object can therefore generate very different brightness patterns. A clean crop cannot turn surface shading into transmission or remove baggage superimposed within a knife's X-ray silhouette.

The current U-Net has no part/material labels and no instruction that every knife pixel must be blue. It learns continuous scanner chroma from brightness and shape. The current observations are compatible with reliance on appearance cues, but do not isolate or prove a particular learned shortcut.

Training reconstruction is a fit check. Overfitting is plausible with 52 related images, but its magnitude is not measured by the region experiment's training-only protocol.

## Recommended research approach

Use CT geometry to identify the object and its parts, and use real X-rays to teach their scanner-color behavior.

```mermaid
flowchart TD
    X[Real color X-rays] --> M[Reviewed threat and part masks]
    M --> T[Region U-Net training: brightness and masks to chroma]
    V[Actual CT volume] --> S[Reviewed 3D threat and part segmentation]
    S --> P[Transmission projection and projected part masks]
    P --> C[Match geometry, contrast, resolution and crop]
    C --> U[Trained region U-Net]
    T --> U
    U --> O[2D scanner-style color output in app]
```

### Stage 1: Calibrated CT transmission projections

1. Inspect the actual `PocketKnife2.vol` and `.vgl`: dimensions, scalar type, byte layout, orientation and voxel spacing. File presence alone does not validate decoding or attenuation units.
2. Import or export the volume into a supported representation. The existing [CT projection module](../../2D_colorization/colorization/ct_projection.py) supports scalar TIFF volumes or TIFF slice stacks; native `.vol` support has not been established.
3. Isolate the knife and generate transmission projections at several representative views, using declared geometry and calibration. Relative attenuation is an appearance baseline until physical calibration is established.
4. Align projections to corresponding X-rays where available. Fit scale, pose, brightness polarity, contrast and effective resolution on development references only; freeze settings before final testing.
5. Feed the normalized projection and clean threat mask into the existing region checkpoint. This isolates the effect of changing the input before introducing another model.

The intended app output is a 2D X-ray-style projection from CT with selectable viewing angle. Arbitrary shaded PNG uploads do not provide the same information as the CT volume.

### Stage 2: Part-guided colorization, if the projection baseline still fails

For the known knife, prepare reviewed labels for meaningful parts, initially blade and handle/frame, adding other parts only when distinguishable and useful.

- On X-ray training images, annotate corresponding 2D part support. Mark ambiguous overlaps and exclude unreliable color supervision where appropriate.
- On the CT volume, annotate parts once and project their supports into each view.
- Add the part masks as conditioning channels alongside brightness and the whole-threat mask.
- Keep color targets as the original real X-ray chroma. Learn variation within parts; do not substitute a universal fixed blue fill.
- Keep projected overlapping part supports separate where possible. An X-ray can contain multiple parts along a ray; a visible-surface label is not automatically equivalent.
- Use the same input-channel meaning during training and deployment. Do not add CT-only thickness or density channels to a model trained without those channels.

This proposed model would require new training and annotations. Current checkpoints cannot consume the extra channels. Color supervision can remain exclusively real X-ray supervision; CT supplies deployment geometry and masks.

The approach exploits the known identity of the physical object. It is not verified material identification and does not establish performance on unseen physical objects.

### Stage 3: Improve the training targets

Prefer unobstructed real scans for the initial proof. Within-mask baggage overlap can teach colors of a composite scene rather than the isolated threat. Review training masks, part labels and ambiguous pixels before interpreting a color error as an architecture problem.

Use independent acquisition groups for validation when possible. Evaluate blade and handle separately. Preserve the source images; record target exclusions as explicit supervision masks.

## Controlled blur experiment

Hypothesis: mild smoothing may reduce irrelevant sharp texture differences and improve robustness. Counter-hypothesis: smoothing removes useful structures or leaves the dominant shading/transmission mismatch unchanged.

1. Crop and normalize object scale before defining blur strength.
2. Start with Gaussian sigma 0, 0.5, 1.0 and 2.0 pixels at the model's 256-square resolution. These are candidate settings, not recommended universal values.
3. Blur the brightness channel only, using mask-normalized filtering so outside/background pixels do not contaminate the threat. Preserve binary masks and original chroma targets.
4. Compare a fixed mild blur with random no-to-mild blur augmentation during X-ray training.
5. Keep original projection brightness available for high-resolution output reconstruction. Applying blur to the color predictor need not blur the displayed brightness image.
6. Record preprocessing in the checkpoint and deploy the selected compatible recipe.

Blurring CT input under the existing checkpoint tests inference-time blur only. Testing blur on both training and deployment requires a separate training run. The same Gaussian sigma does not imply the same final sharpness if the sources differ in their original resolution.

The earlier training-sample control also showed that grayscale conversion matters: on sample 000, Lab-L-preserving grayscale changed predicted RGB by about 0.28/255 mean absolute channel value, while ordinary PIL grayscale changed it by about 10.22/255. Preserve consistent Lab preprocessing and do not confuse grayscale conversion with blur effects.

## Experiment matrix and decision gates

| ID | Model/input change | Primary question |
| --- | --- | --- |
| A | Existing region model, cleaned CT screenshots | Established baseline |
| B | Fixed or randomized blur during training; compatible inference blur | Does sharpness adaptation help? |
| C | Existing region model, calibrated CT transmission projections | Does matching image formation help? |
| D | Part-guided region model, calibrated projections | Does part identity improve color stability/reference agreement? |

Run C early, because it tests the leading mismatch without retraining. Compare B with A using equal splits, training budget and documented seeds. Compare D with an appropriate unconditioned model trained under the same protocol. If differences are small, repeat training seeds rather than declaring a winner from one run.

Success must be defined before tuning final-test outputs:

- Reference chroma error, and optionally a suitable Lab color-difference measure, on geometrically aligned, trustworthy threat pixels.
- Separate blade and handle results; do not let a large background or handle dominate the blade score.
- Preservation of thin structures, holes, boundaries and alpha support.
- Reduced unexplained color changes across nearby views, while allowing genuine changes caused by thickness/overlap.
- Exact agreement between the evaluated inference path and the app path.

Without corresponding color references, report appearance and stability observations only. Choosing a result because it looks bluer is not a substitute for an accuracy measurement. Registration errors and overlapping baggage can invalidate naive pixelwise comparisons.

Proceed to app deployment when the selected pipeline has a reproducible improvement on development data and satisfactory independent evaluation. Proceed to another threat after the complete pocketknife flow passes the same criteria. No universal accuracy threshold has been established in this discussion.

## Data plan

The practical starting suggestion per threat was:

| Purpose | Starting count | Caveat |
| --- | --- | --- |
| X-ray training | Existing approximately 50; current knife run has 52 | All can remain training if additional validation data are acquired |
| Independent X-ray validation | 10-15 additional color X-rays | A pilot count, not a statistical sufficiency guarantee |
| CT development | 10-15 views | Current supplied 15 screenshots serve this role |
| Final CT evaluation | Remaining genuinely untouched views, ideally additional acquisitions | Views already used for diagnosis/tuning are development examples |

If all 50 CT views must be reserved for final testing, additional CT development views are needed. Re-rendering one CT volume at many angles increases view coverage, not the number of independent objects/acquisitions. With only one acquisition, a separated-angle evaluation measures same-object view transfer, not independent-session or unseen-object performance.

At ten threats, 50 X-ray training images per threat gives 500 training images, plus 100-150 additional X-ray validation images under this pilot plan. Adequacy depends on diversity and measured learning curves, not that total alone. Start with a shared model and balanced sampling as a hypothesis to compare; report results per threat and investigate incompatible scanner styles or part schemas explicitly.

## Proposed app integration

- Retain the current model/preprocessing as a named baseline until a replacement is validated.
- Import and validate the CT once; cache projections/masks where useful and keep the model loaded.
- Store threat identity, CT hash, pose, segmentation version, projection/calibration settings, preprocessing version and checkpoint hash with each result.
- For part-guided deployment, select the correct object/part schema and validate all channel meanings.
- Keep projected input, colorized cutout and baggage composite separately inspectable. The compositor can alter color after prediction.
- Reproduce standalone predictions through the app before evaluating composited appearance.
- Report actual runtime measurements; no latency guarantee has been measured for this proposed pipeline.

## Reproducing completed work

Run from the repository root with a Python environment containing the existing Torch/OpenCV/Pillow dependencies. Source datasets, CT volumes, weights and app runtime storage remain local artifacts under the repository's publication policy.

```powershell
$regionPython = 'C:/Users/Hardik Sharma/AppData/Local/Python/pythoncore-3.14-64/python.exe'
& $regionPython -B -m unittest discover -s threat_colorization/tests -v

# Choose an unused output directory. This evaluates screenshots; it does not train.
& $regionPython -B threat_colorization/scripts/evaluate_ct_folder.py `
  --input threat_colorization/data/validation_pocket_knife `
  --output threat_colorization/reports/validation_pocket_knife_new_run `
  --device cuda
```

Freshly generated mask proposals require visual review before a new report can be marked reviewed. The published report contains review metadata for the specific 15-image run; this does not automatically review future inputs.

`audit_inference.py` reproduces the saved app cases listed in that script and requires their local storage files. Its report destination must not already exist. `evaluate_ct_folder.py` requires the separately supplied region checkpoint and local screenshots. A fresh source checkout alone does not contain model weights or raw inputs.

## Research references

- [DiffDRR](https://vivekg.dev/DiffDRR/index.html): CT-based radiograph rendering and projected segmentation support.
- [DiffDRR registration](https://vivekg.dev/DiffDRR/api/registration.html): aligning CT-derived projections and X-rays.
- [DeepDRR implementation and research](https://github.com/arcadelab/DeepDRR): modeling X-ray image formation, material-dependent attenuation, scatter and noise. Its pretrained medical material assumptions must not be assumed valid for metal baggage threats.
- [Colorful Image Colorization](https://richzhang.github.io/colorization/): color ambiguity and limitations under dataset changes.
- [User-guided colorization](https://richzhang.github.io/InteractiveColorization/): evidence that explicit guidance can reduce ambiguity; not a validation of our proposed part-mask design.
- [Dataset split guidance](https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets) and [grouped evaluation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data).

## Immediate next action

Verify the existing CT volume, generate a small set of transmission projections, match their appearance on development references and evaluate the existing region checkpoint. Keep the cleaned-screenshot baseline. Use that result to decide whether matched blur, part conditioning or additional reference data is the next justified intervention.
