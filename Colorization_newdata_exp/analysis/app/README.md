# Baggage Studio

A local React application for uploading a threat image, colorizing it with the existing X-CAD U-Net, and placing it in a baggage scan.

## Open the application

When the server is running, open **http://127.0.0.1:8000**.

From this folder in PowerShell:

```powershell
.\start.ps1
```

If Python is not detected automatically, specify the existing ML interpreter:

```powershell
.\start.ps1 -Python 'C:\Users\Hardik Sharma\AppData\Local\Python\pythoncore-3.14-64\python.exe'
```

The launcher checks dependencies, builds the frontend if needed, and starts the API and one image-processing worker. Keep its terminal running; Ctrl+C stops the server. The service binds to loopback, and uploads never leave this machine.

If PowerShell script execution is restricted, run the equivalent commands directly:

```powershell
npm.cmd ci --no-audit --no-fund
npm.cmd run build
& 'C:\Users\Hardik Sharma\AppData\Local\Python\pythoncore-3.14-64\python.exe' -B serve.py
```

The default `python` on this machine does not contain the ML/API dependencies. Use the interpreter above or set `COLORIZATION_PYTHON`. For a new installation, install `requirements.txt` in a suitable isolated environment and select a compatible PyTorch GPU build. Do not overwrite a working training environment.

## Use it

1. Upload a PNG/JPEG threat image. Transparent PNGs retain their alpha; opaque files receive a candidate foreground mask.
2. Review the threat mask. Open **Refine threat region**; use a SAM box proposal for a full scan and Keep/Remove brushes for corrections. Exclude viewer text, axes and background; preserve the complete threat and its holes.
3. Accept the mask and select **Colorize selected region**. Compare the brightness input and prediction without needing a baggage image. Mask edits invalidate the prediction and require recolorization.
4. Optionally upload baggage, select **Placement**, drag the threat, resize from its corners, and rotate with the handle or numeric controls. Arrow keys move by 1 pixel; Shift+arrow moves by 10.
5. Select **X-ray blend** or **Color overlay**, adjust strength/edge softness, and click **Render composite**.
6. Compare with the original. Export the PNG or download the ZIP with images, masks, and provenance.

The Placement tab is an opaque positioning draft. The Composite and Compare tabs show the server-rendered blend. Changing placement, masks, sources or blend settings invalidates the previous export. The output retains the normalized baggage dimensions; the surrounding baggage pixels are preserved exactly outside the placed mask.

## Existing model

The backend imports `../../../threat_colorization/src/threat_colorization/cli.py` and uses its `RegionUNet` and `infer()` implementation with `../../../threat_colorization/outputs/region_scratch_256_seed42/final.pt`. This is the region checkpoint trained from random initialization for 150 epochs on all 52 knife X-rays. It requires a nonempty, non-full-image threat mask and preserves the experiment's Lab normalization, tight crop, mask-weighted resize and luminance reconstruction. The model loads once per worker and uses CUDA when available.

Day 1 verification (21 October 2026): eight backend tests, frontend production build, and two live browser workflow tests passed. A shared CT input produced exactly the same pixels through HTTP inference as the frozen offline pilot output (maximum channel difference zero). `../../../DL_Proj/results.html` contains the broader 17-checkpoint comparison; `../../../DL_Proj/start_demo.ps1` launches this app with temporary files on D:. The comparison page also passed a desktop/mobile browser test covering images, model seeds, view changes and zoom.

The earlier whole-image `knife_scratch_256_seed42/best.pt` is a different checkpoint and is not compatible with the current region worker. `COLORIZATION_AUDIT.md` records that earlier workflow. Current [region audit](../../../Region_Colorization_exp/reports/inference_audit_20261001/index.html) and [15-image CT results](../../../Region_Colorization_exp/reports/validation_pocket_knife_20261001/index.html) document exact app/model parity and persistent view-dependent colors on CT screenshots. There are no paired color targets for those screenshots, so these are qualitative development results, not color accuracy scores.

See the [research plan](../../../Region_Colorization_exp/RESEARCH_PLAN.md) for the proposed CT projection, controlled blur and part-guided colorization work. Those methods are not yet integrated into this app. Raw inputs, model/SAM weights and runtime storage are supplied locally and are not included in a source checkout.

Optional server environment variables:

| Variable | Purpose |
| --- | --- |
| `COLORIZATION_PYTHON` | Interpreter used by the PowerShell launcher |
| `REGION_COLORIZATION_SOURCE` | Directory containing the region experiment's `run.py`, `data.py` and `model.py` |
| `COLORIZATION_CHECKPOINT` | Compatible `region_lab_unet_v1` checkpoint; defaults to the region experiment's `final.pt` |
| `SAM_CHECKPOINT` | SAM ViT-B weights used for optional box-based mask proposals |
| `BAGGAGE_STORAGE` | Local asset/database directory; default `app/storage` |

Uploads, masks, results and SQLite metadata persist in `storage/`. The browser's current editing session is not restored after a page reload; export the project bundle before leaving. Bundle import is not implemented. The ZIP includes the normalized baggage, full colorized source, source mask, cutout, placed mask, composite and JSON recipe.

## Development and verification

Run the API with the selected Python interpreter and `serve.py`. In another terminal, run `npm.cmd run dev` and open http://127.0.0.1:5173. Vite proxies `/api` to port 8000. Rebuild with `npm.cmd run build` to update the production site on port 8000.

Backend tests (include actual checkpoint inference on the available device):

```powershell
& 'C:\Users\Hardik Sharma\AppData\Local\Python\pythoncore-3.14-64\python.exe' -B -m unittest backend.tests.test_studio -v
```

Browser tests require a running server and installed Chrome:

```powershell
& 'C:\Users\Hardik Sharma\AppData\Local\Python\pythoncore-3.14-64\python.exe' -B tests/create_fixture.py
npx.cmd playwright test
```

The browser test uses a generated software-test silhouette and real baggage JPEGs from `../../knife-xray`. It exercises real model inference, mask editing, rotation, both blend modes, before/after comparison, PNG/ZIP download, stale export invalidation, source replacement, mobile layout and corrupt uploads. This is software verification, not evidence of realistic generalization to new threats.

Verified runtime inventory: Python 3.14.7, Torch 2.13.0+cu130 (CUDA available), FastAPI 0.141.1, Uvicorn 0.52.4, OpenCV 5.0.0, Pillow 12.3.0, NumPy 2.5.2, Node 24.19.0. Exact frontend dependency versions are in `package-lock.json`.

Verification on September 28, 2026: production TypeScript/Vite build passed; all 8 backend tests passed with actual CUDA inference; both browser tests passed. Desktop and mobile screenshots are saved in the ignored `verification/` folder. The backend test client emits a dependency deprecation notice but completes successfully.

## Current limits

- This is a single-user local application, not an authenticated shared service.
- The available model was evaluated on one knife and one baggage scene. Uploaded photographs or unseen threats may colorize poorly.
- Masked multiply is an appearance approximation on rendered RGB, not calibrated X-ray attenuation. Color overlay is available for comparison.
- Masking cannot separate baggage texture already superimposed inside a source threat.
- The threat must fit inside the image canvas. Automatic baggage-region detection, physical depth, Poisson blending, model retraining and batch generation are not implemented.
- Files are limited to 20 MB encoded, 20 megapixels decoded, and 8192 pixels per side. There is no automatic deletion of completed local projects yet.
- Mask editing supports brushes and conservative automatic candidates; polygon selection and brush-stroke redo are future enhancements.

See [design.md](design.md), [architecure.md](architecure.md), and [agents.md](agents.md) for design, architecture and implementation guidance.
