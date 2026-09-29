# Blue versus green knife colorization audit

Checked September 28, 2026, using the live application's stored upload and an independent invocation of the shared model code. No application behavior, model weights, or existing images were changed.

## Result

There is no hardcoded color gradient, green tint, fixed material palette, or RGB/BGR swap in the app's U-Net colorization path. The green result for the uploaded `PocketKnife2 11.png` is the trained model's prediction for that input.

| Check | Measured result |
| --- | --- |
| Original uploaded RGB versus app-normalized RGB | Identical, 0 differing pixels |
| Fresh upload decoding versus saved normalized input | Identical, 0 differing pixels |
| Saved website colorization versus independent shared `infer_image()` | Identical, 0 differing pixels; maximum channel difference 0/255 |
| Reproduce the eight stored test-analysis prediction panels | All eight identical, 0 differing pixels |
| Exact normalized upload match in the 52-image experiment manifest | No match |
| Loaded checkpoint epoch | 144 |
| Inference device | CUDA |

Checkpoint: `../../outputs/knife_scratch_256_seed42/best.pt`.

SHA-256: `99a4be7f6a3dc78dbade085c5890b8151aa1ae84b150362de6eeea30792c992a`.

Source asset: `8a490c0fce2c4ac7bc0a530e6ea61da9` (`PocketKnife2 11.png`, RGB, 1562 × 951, no alpha/ICC profile, orientation 1).

Colorized asset: `2019a68349fc42b0bec00b5d815e650c`.

## What differs from the training analysis

The uploaded image is a shaded 3D-render screenshot: a bright knife on a black background with viewer labels/axes. The experiment's images are rendered scanner X-rays: the knife within a largely bright baggage scene, with different luminance patterns, transparency, object scale and surrounding structures. The test-analysis contact sheet uses those scanner images.

These can depict the same physical knife while supplying very different pixel inputs to the network. The evidence establishes that the original model itself produces the green output for this screenshot and still reproduces the blue scanner-analysis results. The most likely explanation is the change in input appearance/domain; this audit does not isolate which individual difference (background, lighting, scale, projection, context) contributes most.

The current model predicts Lab chroma from luminance and a style ID. It does not identify the physical knife and then assign a fixed blue material label. Training on scanner views of this knife does not guarantee identical color for a shaded 3D rendering of it.

## Code path inspected

- `backend/worker.py`: imports the original `load_checkpoint` / `infer_image`, sets evaluation mode, predicts color, and writes the result directly as RGB PNG.
- `backend/imaging.py`: normalizes uploads. For this specific upload, normalization makes zero pixel changes.
- `src/Canvas.tsx`: copies the generated RGB and replaces only alpha for the cutout preview.
- `src/App.tsx`: displays the U-Net preview directly from the generated PNG.
- `src/styles.css`: gradients decorate the workspace background/empty-state illustration; they are not applied to image pixels.
- `backend/imaging.py`'s compositor: subsequent X-ray blend multiplies baggage and threat colors and can change appearance. It does not explain this case, because the standalone saved colorization is already green.

## Reproduce the audit

From `app/`, using the existing ML interpreter:

```powershell
& 'C:\Users\Hardik Sharma\AppData\Local\Python\pythoncore-3.14-64\python.exe' -B tests/audit_colorization.py --source-id 8a490c0fce2c4ac7bc0a530e6ea61da9
```

The audit opens the database read-only, runs direct inference, reproduces the eight test-analysis panels at their original model resolution, and prints JSON comparisons. It does not write model outputs or alter the application.

## Implication for the application

There is no website tint to remove for this upload. To reproduce the existing analysis, use the corresponding scanner-image inputs. Supporting the intended 3D-render/CT-derived input needs a separately evaluated input transformation or training/fine-tuning on representative inputs with suitable target colors. Simply forcing the knife blue would conceal the model's actual prediction.
