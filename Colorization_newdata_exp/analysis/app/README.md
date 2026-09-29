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
2. Upload the baggage PNG/JPEG. Both originals and the U-Net-generated threat remain visible.
3. Choose a background-removal method if needed. Open **Refine cutout**, use Keep/Remove brushes, and select **Use this cutout**. Alternatively, review the candidate and check **I've reviewed the cutout**.
4. Drag the threat, resize from its corners, and rotate with the handle or numeric controls. Arrow keys move by 1 pixel; Shift+arrow moves by 10.
5. Select **X-ray blend** or **Color overlay**, adjust strength/edge softness, and click **Render composite**.
6. Compare with the original. Export the PNG or download the ZIP with images, masks, and provenance.

The Placement tab is an opaque positioning draft. The Composite and Compare tabs show the server-rendered blend. Changing placement, masks, sources or blend settings invalidates the previous export. The output retains the normalized baggage dimensions; the surrounding baggage pixels are preserved exactly outside the placed mask.

## Existing model

The backend imports `../../../2D_colorization/colorization/learned_colors.py`, calls `load_checkpoint()` and `infer_image()`, and uses `../../outputs/knife_scratch_256_seed42/best.pt` with `knife_xray` style. It keeps the original normalization, model architecture and luminance reconstruction. The model loads once per worker and uses CUDA when available.

Optional server environment variables:

| Variable | Purpose |
| --- | --- |
| `COLORIZATION_PYTHON` | Interpreter used by the PowerShell launcher |
| `COLORIZATION_SOURCE` | Directory containing the shared `colorization` package |
| `COLORIZATION_CHECKPOINT` | Compatible learned-Lab U-Net checkpoint containing `knife_xray` |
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
