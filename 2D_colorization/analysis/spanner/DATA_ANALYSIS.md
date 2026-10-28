# Images-spanner input audit

- TIFF files: 52; root 3, TOP 24, RIGHT 25.
- Total stored size: 7,881,048 bytes.
- All files: one page, one series, RGB uint8 (8 bits per channel), axes YXS.
- Dimensions (height x width x channels): root 951 x 1562 x 3; TOP 951 x 1546 x 3; RIGHT 952 x 1548 x 3.
- All files use 96 DPI in X and Y. These tags do not establish physical object or voxel dimensions.
- Root Spanner 1-3: shaded surface-render screenshots on black, with viewer labels and a colored coordinate axis widget.
- TOP and RIGHT: CT viewer cross-section screenshots; gray canvas, a tilted black image plane, position labels in mm, scale bars, axes, and a lower-right 3D locator inset.
- No raw CT volume, machine-readable slice geometry/camera angles, calibration, or separate reference images are present.

## Practical implications

- Root images are surface-render screenshots; TOP and RIGHT appear to be CT slice-viewer screenshots.
- Viewer annotations, axis widgets and lower-right locator insets are part of the stored RGB pixels.
- The RGB channels are color samples, not a depth dimension.
- TOP and RIGHT screenshot sequences must not be stacked as raw calibrated CT slices.
- 96 DPI TIFF metadata describes image display. TOP/RIGHT have visible position and scale labels, but no machine-readable CT voxel spacing, slice geometry, or acquisition-angle tags.
- Surface shading and screenshot windowed intensities are not original CT values, X-ray attenuation, or material composition.
- New physical projections require the original CT volume or 3D geometry and viewing configuration.

## Quantitative image audit

| File | Grayscale min-max | Black pixels (%) | Non-gray pixels |
|---|---:|---:|---:|
| Spanner 1.tif | 0-255 | 96.06 | 467 |
| Spanner 2.tif | 0-255 | 99.01 | 406 |
| Spanner 3.tif | 0-255 | 99.11 | 372 |
| RIGHT/Right00.tif | 0-255 | 15.59 | 3,120 |
| RIGHT/Right01.tif | 0-255 | 15.14 | 3,113 |
| RIGHT/Right02.tif | 0-255 | 14.61 | 3,096 |
| RIGHT/Right03.tif | 0-255 | 14.05 | 3,067 |
| RIGHT/Right04.tif | 0-255 | 13.44 | 3,008 |
| RIGHT/Right05.tif | 0-255 | 12.92 | 2,959 |
| RIGHT/Right06.tif | 0-255 | 12.49 | 2,901 |
| RIGHT/Right07.tif | 0-255 | 12.17 | 2,865 |
| RIGHT/Right08.tif | 0-255 | 11.91 | 2,827 |
| RIGHT/Right09.tif | 0-255 | 11.73 | 2,799 |
| RIGHT/Right10.tif | 0-255 | 11.60 | 2,767 |
| RIGHT/Right11.tif | 0-255 | 11.54 | 2,741 |
| RIGHT/Right12.tif | 0-255 | 11.51 | 2,715 |
| RIGHT/Right13.tif | 0-255 | 11.53 | 2,692 |
| RIGHT/Right14.tif | 0-255 | 11.57 | 2,666 |
| RIGHT/Right15.tif | 0-255 | 11.67 | 2,635 |
| RIGHT/Right16.tif | 0-255 | 11.83 | 2,614 |
| RIGHT/Right17.tif | 0-255 | 12.07 | 2,594 |
| RIGHT/Right18.tif | 0-255 | 12.36 | 2,570 |
| RIGHT/Right19.tif | 0-255 | 12.79 | 2,551 |
| RIGHT/Right20.tif | 0-255 | 13.27 | 2,533 |
| RIGHT/Right21.tif | 0-255 | 13.69 | 2,514 |
| RIGHT/Right22.tif | 0-255 | 14.17 | 2,498 |
| RIGHT/Right23.tif | 0-255 | 14.72 | 2,483 |
| RIGHT/Right24.tif | 0-255 | 15.18 | 2,459 |
| TOP/Top00.tif | 0-255 | 24.75 | 1,191 |
| TOP/Top01.tif | 0-255 | 22.48 | 1,158 |
| TOP/Top02.tif | 0-255 | 20.98 | 1,116 |
| TOP/Top03.tif | 0-255 | 18.76 | 1,096 |
| TOP/Top04.tif | 0-255 | 23.96 | 1,136 |
| TOP/Top05.tif | 0-255 | 25.07 | 1,183 |
| TOP/Top06.tif | 0-255 | 25.62 | 1,220 |
| TOP/Top07.tif | 0-255 | 26.29 | 1,237 |
| TOP/Top08.tif | 0-255 | 26.78 | 1,250 |
| TOP/Top09.tif | 0-255 | 27.30 | 1,251 |
| TOP/Top10.tif | 0-255 | 27.73 | 1,267 |
| TOP/Top11.tif | 0-255 | 27.88 | 1,272 |
| TOP/Top12.tif | 0-255 | 27.73 | 1,281 |
| TOP/Top13.tif | 0-255 | 27.28 | 1,282 |
| TOP/Top14.tif | 0-255 | 26.75 | 1,291 |
| TOP/Top15.tif | 0-255 | 26.21 | 1,289 |
| TOP/Top16.tif | 0-255 | 25.70 | 1,284 |
| TOP/Top17.tif | 0-255 | 25.20 | 1,285 |
| TOP/Top18.tif | 0-255 | 24.54 | 1,286 |
| TOP/Top19.tif | 0-255 | 23.99 | 1,279 |
| TOP/Top20.tif | 0-255 | 23.36 | 1,296 |
| TOP/Top21.tif | 0-255 | 22.30 | 1,261 |
| TOP/Top22.tif | 0-255 | 22.39 | 1,227 |
| TOP/Top23.tif | 0-255 | 21.47 | 1,191 |

The non-gray pixel count detects RGB channel differences and includes the colored viewer axis widget. It does not measure material classes. Black-pixel percentages include the large screenshot background.

See `input_inventory.json` for per-file TIFF metadata and pixel percentiles; `input_contact_sheet.png` shows all 52 supplied views.

## Completed colorization run

Current command to repeat the completed workflow from `2D_colorization`:

```powershell
python run.py colorize --data "Data\Images-spanner" --output "outputs\spanner_next_run"
```

The run completed all 52 inputs and produced 212 files (3,571,947 bytes): 52 color PNGs, 52 grayscale PNGs, 52 binary masks, 52 per-image JSON files, a run manifest, and three overview sheets. The full-resolution PNGs retain their input dimensions. Open `outputs/spanner_colorized/overview_main.png`, `overview_TOP.png`, and `overview_RIGHT.png` from the project directory.

The default display tint is RGB `(45, 70, 175)`. Source RGB is converted to luminance; within the extracted foreground, each color channel is `round(chosen_channel * (0.25 + 0.75 * luminance / 255))`. The outside background is white. The hue is chosen explicitly and is not inferred from material or CT intensity.

For the black-canvas surface renders, the largest foreground component above brightness 8 is retained. For gray-canvas screenshots, the largest black panel is located and filled to identify the slice viewport; all foreground pieces inside it are retained. Components wholly within the bottom 24 pixels are removed as viewer scale annotations. This rule is specific to the supplied viewer layouts. Faint regions below the threshold can disappear and small source artifacts can remain.

All three output sheets were visually reviewed. The independent numerical audit verified all 52 source/output correspondences and exactly reproduced all 156 image outputs from the saved settings. Six screenshot regression tests and four existing CT projection tests passed. See `output_verification.json` for details. These checks verify processing consistency; they do not validate physical imaging or material composition.

No new 3D projections were generated from these screenshot files. The existing projection engine was run in inspection mode and correctly rejected `Spanner 1.tif` as RGB/multisample data. A separate inspection confirmed that `Data/Threats_Volumes/Wrenches.tif` is a scalar volume (514 x 256 x 256 after removal of a singleton axis), but its relationship to this screenshot set is unconfirmed. It was not substituted for the requested dataset.

The original analysis helpers are preserved in the workspace cleanup archive; current source code is in colorization/.

The beginner Word manual is `docs/Spanner_Colorization_Manual.docx` in the project directory. It covers rerunning screenshot colorization and the separate workflow for actual 3D CT volumes.
