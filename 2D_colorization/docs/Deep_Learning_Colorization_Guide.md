# Deep learning for region-specific colorization

## What changes

The new workflow learns a class for each image pixel. It can therefore assign different colors to a blade and its handle. A neural network still runs inside a Python program; the difference is that training learns its parameters from labeled examples.

```mermaid
flowchart LR
    A[Input image] --> B[Trained segmentation network]
    B --> C[Pixel labels and confidence]
    C --> D[Class palette with original shading]
    D --> E[Colorized image]
```

The implementation in `colorization/materials.py` is a compact U-Net baseline. Run its validation, training and prediction commands through `run.py`, the project's single starting file. U-Net is an encoder-decoder network designed to predict a label at each pixel. This implementation starts from random weights; it is not a pretrained material recognizer. See the [original U-Net paper](https://arxiv.org/abs/1505.04597).

**Current readiness:** the code can be exercised with artificial test data. Meaningful material training still requires human-reviewed image/mask pairs. No trained material checkpoint is supplied for the spanner screenshots.

## You do not need a knife specifically

Tools with verified plastic handles, mixed-material scissors, or other objects can provide the necessary material examples. However, a model trained only on metal spanners has no supervised examples of plastic. Many views of the same spanner do not solve that problem.

Collect varied objects, sizes, orientations and backgrounds in the same image domain in which predictions will be used. Surface renders, CT slice screenshots and X-ray transmission projections look different; success on one does not establish success on another. Hold out entirely different physical objects for testing. There is no reliable minimum image count that guarantees accuracy.

## Define the pixel labels

For each input image, create an aligned, single-channel, 8-bit PNG mask. Each pixel stores an integer class ID, not the display RGB color.

| Mask value | Target class | Display color |
|---|---|---|
| 0 | Background | White |
| 1 | Metal | Blue, RGB 45 / 70 / 175 |
| 2 | Plastic or other organic material | Orange, RGB 235 / 135 / 35 |
| 3 | Other inorganic material | Green, RGB 65 / 160 / 85 |
| 255 | Unlabeled / ignored | No training target |

For a tool with a verified metal head and plastic grip, paint the head as value 1 and the grip as value 2. Label the background 0. Leave genuinely unverified regions 255. Confirm physical materials from information about the object; shape alone is insufficient ground truth. This four-class palette is a project convention inspired by scanner displays.

Existing `_mask.png` files from the screenshot script are binary object silhouettes. They are not material annotations. Existing blue outputs are not valid evidence that every foreground pixel is metal. Do not automatically convert either into training truth.

## Set up the dataset

`material_dataset/manifest_template.csv` lists the 52 existing screenshots for annotation planning. Its mask and split columns are intentionally empty. All related screenshots are conservatively assigned one provisional group until their physical identities are confirmed. The template is not a trainable dataset.

Copy the template to `material_dataset/manifest.csv`, add images of the missing material classes, and fill these columns:

```csv
image,mask,group_id,split
images/tool_A.png,masks/tool_A.png,physical_tool_A,train
images/tool_B.png,masks/tool_B.png,physical_tool_B,val
images/tool_C.png,masks/tool_C.png,physical_tool_C,test
```

The filenames above illustrate the format; these example files are not supplied. Paths are relative to the CSV location, or can be absolute. Image and mask dimensions must match. Use `train`, `val` and `test` as split names. Keep all views of one object or scan in the same split. Validation selects the checkpoint; the test split should remain untouched while making model choices.

Training requires both train and validation data, with metal and plastic/organic examples in each split. The code also checks that resizing has not removed these labels. A warning about an absent additional class means that class has no supported training coverage; predictions of that class will be shown as unknown. Evaluation requires representative labeled examples, especially at boundaries and in mixed-material regions.

## Run on this computer

An existing environment has PyTorch 2.5.1, CUDA support and access to the RTX 4090. The default `python` used for the earlier screenshot workflow does not contain PyTorch. In PowerShell:

```powershell
Set-Location "C:\Users\Hardik Sharma\Desktop\2D_Colorization\2D_colorization"
$mlPython = "C:\Users\Anigma_PC\anaconda3\envs\qwen_VL\python.exe"
& $mlPython run.py --help
& $mlPython run.py train --help
```

The `colorization/` folder contains the implementation; run commands from the project folder above. `requirements-ml.txt` lists the extra dependencies for deep learning. The existing PyTorch environment already has them. The screenshot and CT commands use `requirements.txt`.

### 1. Validate your completed annotations

```powershell
& $mlPython run.py validate --manifest "material_dataset\manifest.csv" --require-training
```

Fix reported missing files, mask values, dimensions and split leakage before training. Pointing this command at the unfilled template should fail; it has no material labels.

### 2. Train the model

```powershell
& $mlPython run.py train --manifest "material_dataset\manifest.csv" --output "outputs\material_training_01" --epochs 30 --size 256 --batch-size 2 --device cuda
```

These are starting settings, not a promise that 30 epochs will be sufficient. The output directory must be new or empty. The training run saves a checkpoint named `best.pt` and training/validation records. IoU measures how well predicted regions overlap the true regions; inspect scores for each class because a high background score can hide poor material separation.

### 3. Predict colors for a new image

```powershell
& $mlPython run.py predict --checkpoint "outputs\material_training_01\best.pt" --input "Data\Images-spanner\Spanner 1.tif" --output "outputs\material_prediction_01" --confidence-threshold 0.6 --device cuda
```

This command requires a successfully trained checkpoint. It produces a class mask, color output and confidence data. Predictions return to the input image dimensions. The model predicts at the chosen network resolution, so this does not recover fine detail lost during resizing.

Low-confidence pixels, and predictions of a class absent from the training labels, receive the unknown label 255 and retain grayscale rather than being forced into a material color. The threshold is adjustable. Model confidence is a score, not a calibrated guarantee of correctness; even a confident prediction can be wrong on an unfamiliar object or image domain.

For a real evaluation, compare predictions against labels for held-out objects. Review metal/organic confusion, boundary errors and performance on mixed-material tools. Do not use artificial smoke-test accuracy as evidence of real-world material recognition.

## Can a VLM help?

Yes. A vision-language model can propose visible object and part descriptions, such as “tool head” or “handle.” A segmentation model can turn a point, box or text prompt into a proposed mask. Qwen3-VL supports visual grounding; SAM 3 supports text and visual prompts for segmentation. Their published capabilities do not establish accuracy on this dataset. See [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and [SAM 3](https://github.com/facebookresearch/sam3).

Recommended annotation path:

```mermaid
flowchart LR
    A[Image] --> B[VLM proposes visible parts]
    B --> C[Prompted segmentation proposes masks]
    C --> D[Human checks boundaries and material labels]
    D --> E[Reviewed image and material mask]
    E --> F[Train the segmentation model]
```

This lets an expensive VLM assist labeling while the smaller trained segmentation network handles routine predictions. Treat VLM output as a proposal: it can recognize a handle yet still be wrong about whether it is plastic, wood or metal. It cannot see hidden material through a surface-render screenshot. For X-rays, overlapping materials along a ray introduce additional ambiguity.

The current implementation does not call a VLM or SAM, download their weights, or send images to an external service. Those are optional future annotation tools. The core training workflow accepts reviewed masks regardless of how they were drawn.

## How this relates to airport X-ray colors

A published Smiths Detection/Duke study describes color displays derived from high- and low-energy measurements, with effective atomic-number bands mapped to orange, green and blue. Brightness also carries absorption information, and the scanner applies calibration. This is more information than a single screenshot contains. See the [primary research paper, section 2.1](https://kevinjliang.github.io/files/spie_tsa_deep_learning.pdf).

For screenshots or a single grayscale image, our network can learn a plausible material/part prediction from examples. It cannot reconstruct a missing physical measurement. If the objective becomes scanner-calibrated material estimation, obtain aligned low/high-energy data and suitable material targets, and design that input/output task explicitly. A single class per pixel is also a simplification for superimposed X-ray materials; future targets may need a mixed class or multiple material channels.

## Immediate next step

Obtain and label examples containing at least two target materials. The object need not be a knife. Use the starter CSV to organize them, then validate the completed annotation set before training. The current spanner data alone does not provide the material diversity or labels needed for the requested behavior.

## Implementation verification

Nine regression tests pass in the existing PyTorch environment. They cover real gradient updates and decreasing toy-training loss, mask validation, object-group separation, train/validation class coverage, resize geometry, class IoU, blue/orange palette selection, unknown predictions for untrained classes, and checkpoint/prediction round trips. All artificial images and checkpoints are temporary and removed after the tests.

```powershell
& $mlPython -m unittest discover -s tests -p 'test_material_segmentation.py' -v
```

These tests establish that the learning software works. They do not establish accuracy on real spanners, knife handles or baggage X-rays. The existing annotation template is rejected by the validator because its material masks and split assignments have not been supplied.
