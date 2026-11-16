# X-CAD Streamlit research demo

## Start

```bash
python -m pip install -r requirements_streamlit.txt
python -m streamlit run streamlit_app.py
```

Requires Streamlit 1.49 or newer. Keep the surrounding X-CAD workspace and its
`UNET_exp`, `CT_Volumes`, and original scanner image folders available. Checkpoints
are verified against the saved SHA-256 hashes before loading.

## Set up another laptop

```bash
git clone --branch demo https://github.com/hardiksharmmaaaa/X-CAD.git
cd X-CAD/colorization_Final
python -m venv .venv
```

Activate `.venv` (`.venv\Scripts\activate` on Windows, or
`source .venv/bin/activate` on macOS/Linux), then install the requirements above.
CPU inference is supported; CUDA is optional.

Checkpoints, datasets, and embedded image reports are local assets, not Git files.
On the original workstation, run:

```bash
python scripts/package_demo_assets.py --output outputs/demo_assets.zip
```

Transfer that ZIP privately to the laptop and extract it into the **X-CAD repository
root**, preserving directory paths. Then, from `colorization_Final`, run:

```bash
python scripts/package_demo_assets.py
python -m streamlit run streamlit_app.py
```

The packaging command includes the four audited model checkpoints, original CT
inputs, reviewed scanner images/masks, metadata, and the knife reference report.
It includes available optional syringe and gallery-test assets. It does not upload
anything or modify the source assets. Reuse an existing laptop asset copy if this
check already passes.

## Present the results

1. Choose **Pocket knife** or **Wrench / spanner** in the sidebar.
2. Select **CT colorization** or **X-ray reconstruction**.
3. Browse views with Previous/Next, or upload a CT image and optional binary mask.
4. Press **Run colorization**. Both audited seed-42 models run; the default display
   is scratch for knife and transfer for wrench.
5. Enable **Compare models**, **Show mask overlay**, or **Inspect enlarged images**.
6. Use **Download** to select a model and original/white/transparent background.

Browsing inputs never runs inference. Display controls reuse the last result.
Changing inputs or device leaves that result visible with a warning identifying
its original input until Run is pressed again. Timing reports both models and
includes checkpoint loading when needed. No cached response time is presented as
fresh model inference time.

The **Experiment results** tab shows saved three-seed means and standard deviations,
baselines, validation curves, split counts, and evaluation limitations. Device and
architecture information live under **Advanced settings**. The unvalidated syringe
prototype is separated under **Experimental**.

## Percentage and confidence

CT color accuracy and calibrated confidence display **Not available**. The model
predicts Lab color channels, not a calibrated probability. Independently selected
scanner examples are not geometrically registered CT targets and are never scored
against the CT output.

**X-ray reconstruction** uses only held-out same-object X-ray views (9 knife, 8
wrench). The model input contains X-ray luminance and a reviewed mask, never target
chroma. Original color provides the matching evaluation target. The percentage is:

```text
Chroma match (%) = 100 * foreground pixels with sqrt(delta_a^2 + delta_b^2) <= 10
                        / foreground pixel count
```

The fixed 10-Lab-unit chroma tolerance is a transparent demo criterion, not a
validated acceptance standard. The percentage is not confidence, material accuracy,
a perceptual Delta E acceptance score, or evidence of CT color accuracy. Metrics
exclude background pixels. Normalized ab MAE is also displayed.

Live metrics are computed at original resolution after RGB conversion. The experiment
table uses packed 256x256 predictions before RGB conversion: these metrics must not
be compared as if they use the same measurement procedure.

## Provenance

Knife retains the 50 CT views, 52 independent references, and checkpoints recorded
in `knife_four_way_comparison.htm`. Wrench uses the 24 CT views, 50 reviewed
references, and locked checkpoints from `UNET_exp/runs/stcray_v1`.

Both use the original gallery's largest-component CT mask and original luminance.
The four models are `pocket_knife_fresh_42`, `pocket_knife_transfer_42`,
`wrench_fresh_42`, and `wrench_transfer_42`, each under
`UNET_exp/runs/stcray_v1/models/<model>/best.pt`.

Scanner reference crops use reviewed masks; CT colorization remains qualitative.
Downloads preserve full-resolution inference outputs. Presentation padding and
mask overlays never alter the downloaded model predictions.

## Checks

```bash
python scripts/test_demo_ui.py
python scripts/verify_knife_demo.py
python scripts/verify_wrench_demo.py
```

UI tests cover explicit execution, stale-result warnings, result reuse, threat
switching, reference controls, experimental isolation, and foreground percentage
semantics. Gallery tests reproduce the frozen knife PNG and wrench JPEG outputs.
