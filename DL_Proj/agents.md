# Agent handoff for threat colorization

Updated: 21 October 2026. Read [design.md](design.md) for the plain-language code and data map.

## Day 1 implementation

- `results.html` is the new common-input comparison. Keep it with `work_comparison_v1/`; it contains 84 CT projections (six evenly spaced views of each of 14 objects), 17 checkpoints and 1,428 actual predictions. The old `result.htm` remains a historical report.
- `scripts/build_demo_comparison.py` generates the frozen run; it refuses to overwrite it. Use `--render-only` to refresh HTML from the saved manifest. `scripts/demo_results_template.html` is the page template. All three U-Net seeds are selectable. Raw outputs are the default; white-background cutouts are explicitly postprocessing.
- Checkpoint hashes, input hashes, split membership and per-input structure diagnostics are saved in `work_comparison_v1/`. This includes training views and is a demonstration, not an independent CT color-accuracy benchmark. There is no paired CT color ground truth. Do not rank models by structure SSIM as color accuracy.
- The live worker now imports `threat_colorization/src/threat_colorization/cli.py`; `run.py` is only an entry point. The original 52-image pilot remains the app default. Newer STCRay and transfer models are in the comparison, not selectable in the live app.
- `start_demo.ps1` starts the existing app with scratch files on D:. The verified ML interpreter is Python 3.14 under the user's LocalAppData, with CUDA. C: was full during this task. Eight backend tests passed with actual inference, mask invalidation, background preservation and PNG/ZIP exports; frontend build passed.
- `scripts/verify_live_demo.py` checks a common CT view through a running HTTP app against the frozen pilot. Its saved verification is shown by `--render-only`.
- Next: inspect all objects and views, record a preferred checkpoint and failure cases, then consider input calibration and STCRay threat-region training. Do not silently retrain or claim the historical SP-CUT mask/scale issues have been corrected.

## User objective and current scope

The user's immediate goal is good-looking, structurally faithful pseudo-colorization of CT-derived threat projections. Learn scanner appearance from real X-rays, focus on segmented threat regions, and produce plausible colors inside the threat boundary. Blue/dark-blue appearance is an example of the desired scanner style, not a requirement to paint every threat pixel blue.

Reuse the existing experiments. Do not start a new architecture or repeat completed training merely because it is outside DL_Proj. Prioritize a consistent colorization pipeline before detector experiments. Project 4 still requires two unpaired methods, separate STCRay/PIDray evaluations, an ablation and a detector study for the final submission; those are later milestones, not the immediate visual-quality task.

This file is a handoff and work plan, not a statement that future work has been executed. Follow the user's latest instructions for the actual task. The requested filename is lowercase `agents.md`; on case-sensitive systems, agents whose discovery mechanism only recognizes `AGENTS.md` must be pointed to this file explicitly.

## Read first

1. [design.md](design.md): how the components connect.
2. [UNET_exp/agent.md](../UNET_exp/agent.md): corrected STCRay experiment and warnings about historical results.
3. [Completed STCRay report](../UNET_exp/runs/stcray_v1/report/result_with_analysis.html), its [metrics](../UNET_exp/runs/stcray_v1/report/metrics.json), [protocol](../UNET_exp/runs/stcray_v1/protocol.json) and [mask amendment](../UNET_exp/runs/stcray_v1/protocol_amendment_masks.json).
4. [Threat region README](../threat_colorization/README.md) and [research notes](../threat_colorization/docs/RESEARCH_PLAN.md).
5. [Blur observations](../experiment-blur/OBSERVATIONS.md) and [brightness results](../experiment-blur/outputs/brightness/report.md).
6. [Current DL_Proj viewer](result.htm), [saved metrics](comparison/summary.json) and [configuration](configs/default.yaml).

## Verified state and corrections to earlier summaries

### DL_Proj local unpaired experiments

- CT preprocessing produced 336 projections from 14 objects, 24 yaw views each. Source split is 240 train / 48 validation / 48 test, grouped by object.
- Target domain is 105 local colored knife/wrench crops, split 74 / 16 / 15. These runs did not use STCRay or PIDray as their target domains.
- CycleGAN, CUT and SP-CUT histories each contain 60 epochs and 14,400 steps. There are 336 generated outputs and 336 composed scenes per model.
- CUT uses `work/`; SP-CUT uses `work_sp_cut/`; CycleGAN uses `work_cyclegan/`. Preserve these historical runs.
- The saved detector comparison saturates at AP50/AP75 = 1 on 15 isolated real crops. It does not prove improved baggage detection.
- `result.htm` currently shows these three unpaired models, masks, procedural scenes, real references and deterministic blue/amber LUT controls. It does not yet show the U-Net outputs on the same inputs.

### Existing region and STCRay experiments outside DL_Proj

- `threat_colorization` implements RegionUNet: brightness + binary mask -> Lab a,b, foreground-only loss. The original 150-epoch pilot used all 52 views of one knife, with no held-out split.
- The historical `UNET_exp/outputs/pretrained/` runs were initialized from that knife model, **not from STCRay**. Historical knife test images overlapped the source checkpoint's training data. Historical wrench masks included suitcase pixels. Do not cite these results as proof of transfer superiority.
- A newer, separate run **is completed**: `UNET_exp/runs/stcray_v1/`. `completed.json` and the final report exist. All 13 checkpoint paths in `locked_checkpoints.json` existed during this review: one STCRay RegionUNet plus fresh/transfer conditions for knife and wrench at seeds 42, 123 and 2026.
- The newer run's source pretraining reached 60 epochs, with best epoch 59 according to status. Its STCRay split is 10,389 train / 6,556 validation / 16,555 test. Read the saved metrics rather than inferring performance from these counts.
- Crucial limitation: STCRay pretraining used a rectangular image-support mask excluding padding, **not segmented threat-instance masks**. The later local fine-tuning uses object masks, including corrected wrench masks documented by the protocol amendment.
- Local target comparisons measure same-object views, not unseen-object generalization. Existing CT comparisons use viewer renderings with no color reference, not the common DRR inputs used in DL_Proj.
- `2D_colorization` also has an older, separate ColorUNet STCRay run. A historical checkpoint review records 44 epochs and validation a,b MAE 0.019575. Its old 25-epoch report is stale. The inspected old output directory contains no checkpoint files here; do not assume the reviewed checkpoint can be loaded without locating it.

Therefore, do not say “STCRay training has not been done anywhere.” The actual gaps are foreground-only STCRay learning and a fair shared-input CT comparison with the unpaired models.

## Immediate next task: a common inference comparison

### 1. Inventory and lock the candidates

Use existing checkpoints first:

- The newer STCRay RegionUNet and local fresh/transfer checkpoints from `UNET_exp/runs/stcray_v1/locked_checkpoints.json`.
- The original region checkpoint as a clearly labeled training-only pilot, if useful.
- DL_Proj CUT, CycleGAN and SP-CUT best checkpoints.
- The old ColorUNet only if its checkpoint can be located and validated. Report unavailable candidates explicitly.

Record model family, checkpoint hash, training dataset, seed, expected channels, normalization and selection rule. Do not confuse `ColorUNet` with `RegionUNet`: their architectures and checkpoint formats differ. File presence is not a successful load; verify model loading and a small inference batch in the correct environment.

### 2. Freeze common CT inputs

- Reuse actual CT-derived projections and aligned masks from `DL_Proj/work/source/`.
- Link each sample to a physical object ID, volume, view angle and split through a manifest.
- Use validation/development objects for choosing brightness, blur and model settings. The existing test examples have already been viewed; label that honestly rather than presenting them as newly blind tests.
- Reserve additional untouched objects/acquisitions for final claims where available. Many views of one volume do not equal many independent objects.
- Compare candidates on exactly the same source geometry and mask. Preserve each checkpoint's required tensor normalization through a documented adapter; identical input images do not mean forcing incompatible normalization on all models.
- Check training overlap across the whole repository, not only DL_Proj manifests.

### 3. Add inference adapters, not duplicated training packages

Reuse `threat_colorization` for RegionUNet packing/color conversion and `2D_colorization` for ColorUNet. Use DL_Proj's existing generation code for the unpaired models.

Proposed new outputs, not implemented yet:

```text
DL_Proj/work_comparison_v1/
  protocol.json             candidates, frozen settings and limitations
  inputs.json               common source/mask/object/view/split records
  checkpoint_inventory.json
  predictions/<model_tag>/  untouched output of each adapter
  metrics.json              only valid, clearly defined measurements
  review.json               visual findings and missing cases
```

Extend `scripts/build_result_page.py` / `result.htm` to display these matched predictions. Keep model-native historical outputs separate from masked display composites. A display mask can hide background artifacts and must not be presented as proof of learned boundary preservation.

### 4. Make the comparison reproducible and reviewable

- Same selected projections, crop geometry, masks, scale and side-by-side layout.
- Explicit badges for DRR projection versus viewer rendering, real reference versus generated output, and training versus development/test sample.
- Show the original grayscale, mask, all available model outputs and unpaired real references.
- Include failures, thin structures and awkward angles; do not select only attractive samples.
- Do not select a seed using test performance. Use a predeclared representative seed and report all seeds where available.
- Verify image links, sample matching, controls and inference provenance. Reproduce one output from its saved command/config.

Exit condition: the user can compare the existing methods on the same CT input and we can name concrete failure modes, without claiming an unsupported winner.

## Next experiments after the comparison

1. **Preprocessing ablation:** compare a frozen baseline with development-selected brightness adjustment and mild mask-normalized blur. Reuse `experiment-blur`; do not blindly transfer a sigma or exposure setting between resolutions. Preserve original luminance for display when blur is only applied to the predictor.
2. **Clean STCRay threat dataset:** locate original images and annotations, extract reviewed threat masks, remove duplicates, and group by physical object/acquisition where known. Old copy reports are not evidence that the raw images are currently present. Preserve scanner/domain identity.
3. **Train the strongest justified candidate:** foreground-only RegionUNet reconstruction is a useful baseline; region-aware CUT learns directly from unpaired CT and X-ray domains. Pick the next run based on the shared comparison, not an assumption that either must win.
4. **Part conditioning only if needed:** if blade/handle placement remains wrong, annotate corresponding parts on real X-rays and CT, then train with compatible part channels. Do not feed new mask channels to old checkpoints. Project separate supports through overlaps; a surface outline is not a material map.
5. **Final inference interface:** one documented command accepting projection + mask + checkpoint, producing a colorized image, settings and provenance. A separate volume-to-projection step can handle viewpoint selection.

For a fair supervised/unpaired comparison, disclose different training information. A U-Net trained on X-ray luminance/color pairs is solving reconstruction and transfer; CUT trains on unpaired CT and scanner domains. Do not call the supervised baseline an unpaired method merely because CT inference lacks a reference.

## Known DL_Proj issues to address before new claims

| Finding | Location | Required treatment |
|---|---|---|
| Exact target duplicate crosses train/validation: `tgt_20261006_104428_394_1_Copy` / `tgt_20261006_104428_394_1` | `work/manifests/all.json` | Deduplicate and rebuild splits before retraining. Review near-duplicates too. |
| Dataset/collation omit `A_mask`; SP-CUT therefore uses unmasked loss | `src/project4/data/dataset.py`, `models/cut.py` | Load, resize and jointly augment masks, pass through collation, verify loss branch. |
| Structure loss compares source [-1,1] with output luminance [0,1] | `src/project4/models/losses.py` | Align ranges. Current loss is finite differences, not the documented Sobel + low-frequency combination. |
| Black source and white target padding | source/target builders | Inspect shortcut learning and full-image metric bias; test foreground-focused objectives. |
| Identity loss disabled for 1->3 channel CycleGAN | `models/cyclegan.py` | Describe actual behavior; do not claim active identity loss from YAML alone. |
| Adapted PatchNCE differs from reference CUT | `models/cut.py`, `models/losses.py` | Audit feature direction, gradient flow and positive/negative sampling before claiming faithful reproduction. |
| Custom FID fallback and unrecorded feature-weight fallback | `evaluation/appearance.py` | Validate numerical behavior against a trusted implementation; record actual weights. |
| Detector comparisons lack per-condition seed reset; training entry point evaluates final model | `scripts/08_train_detector.py` | Control initialization/data order and explicit checkpoint selection before causal claims. |
| “mAP” averages IoU 0.50/0.75, not full COCO range | `detection/evaluate.py`, config | Label correctly or implement the required standard evaluation. |
| Bootstrap utilities exist but are not used in final saved reports | `evaluation/bootstrap.py`, evaluation scripts | Add appropriately grouped uncertainty analysis when reporting final comparisons. |
| Stage skipping treats existence of best.pt as completed training | `scripts/run_comparison.py` | Add completion/config checks before relying on resumability. Translation checkpoints lack full resume state. |

These are audit findings, not fixes performed by writing this document. Keep old metrics tied to the old implementation after any correction.

## Working rules

- Preserve raw data, masks, checkpoint files, frozen manifests and historical reports. Write changed experiments to new versioned run folders.
- Inspect code and artifacts before trusting README claims. Prefer completed run metadata, locked checkpoints and protocol amendments over stale summaries.
- Do not treat scripts with fixed output paths as harmless viewers. Inspect arguments and destination behavior before running them.
- No database migration is needed: data are image files plus JSON/CSV manifests. Add explicit provenance rather than duplicating raw datasets.
- Threshold-derived masks are not reviewed segmentation ground truth. A whole-object mask is not internal part segmentation.
- Restrict color losses and reported foreground statistics to the intended region. Avoid hardcoded blue targets that would defeat appearance learning.
- Do not use arbitrary unpaired real images as pixelwise color ground truth. Reconstruction MAE, mean-palette distance, FID and CT visual quality answer different questions.
- Keep claims modest: synthesized scanner appearance is not recovered material composition. Mean color matching does not prove spatially correct colors.
- A future model selection must use development/validation evidence. Test views inspected during tuning become development evidence for that decision.
- Do not retrain expensive models merely to produce a gallery when compatible saved checkpoints exist.

## Environment and verification

The Python found on PATH during this review was 3.10.13 without torch or pytest; it is not the documented training interpreter. Historical environment paths point to different installations. Locate and verify the correct interpreter, dependencies, CUDA and available memory before inference or training. Do not silently reinstall or replace the user's environments.

The README's “76 tests passed” is historical. The fresh DL_Proj pytest attempt failed before collection due to missing pytest. The result-page work verified 3,465 referenced images/local links and exercised controls in a JavaScript DOM simulation; no connected browser was available for visual preview.

Once the appropriate environment is available, run relevant existing tests for the actual changes. Use a small inference smoke check before bulk generation. Validate mask alignment, normalization, checkpoint compatibility and unchanged outside-mask pixels where compositing promises them.

## What to report at handoff

State the inputs/checkpoints used, files changed, verified outputs, failed or unavailable checks, unresolved limitations and the next concrete action. Update this file and design.md when the implementation changes. Never mark proposed work complete from a plan alone.
