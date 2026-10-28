# U-Net training input preparation

Status: 54 grayscale projections copied and verified. No material masks, paired target colors, dataset splits, or trained checkpoint are supplied here. This folder is not yet trainable.

The images are exact copies of the grayscale previews in outputs/threats_colorized_adjusted_20260916. None of the heuristic color images or binary silhouette masks were copied as training targets. These inputs retain the documented CT projection preprocessing and exposure settings; they are not calibrated scanner measurements.

## If learning material segmentation

1. Verify each object's physical materials and annotate its visible material regions. Use single-channel uint8 PNG masks matching the corresponding image dimensions: 0 background, 1 metal, 2 plastic/organic, 3 other inorganic, 255 unknown/unverified. In overlapping regions, leave the target unknown unless the intended labeling rule is defined and verified.
2. Record the verified materials and physical object identity in annotation_index.csv. The image filenames identify source volumes, not guaranteed independent physical objects. Related scans/views of the same physical object must remain in one split.
3. Copy manifest_template.csv to manifest.csv. Fill mask paths, confirmed group_id, and train/val/test splits. Both train and val need reviewed metal and plastic/organic pixels. Keep different physical objects for testing.
4. Validate and train through the existing run.py validate/train commands. Model outputs have not been generated for these images.

## If also learning RGB output

Provide correctly colorized reference images aligned pixel-for-pixel with these grayscale inputs. Record their provenance. The existing segmentation U-Net needs an additional color-prediction head and training objective; paired color targets are needed before that training can be meaningful. Explicit material identification also requires material annotations. The previous heuristic gallery is not verified target truth.

The input preparation is useful for either choice. Final model design depends on whether the desired output is material classes with selectable display colors or learned RGB colors as well.
