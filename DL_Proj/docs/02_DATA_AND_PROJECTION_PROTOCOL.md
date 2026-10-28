# Data and Projection Protocol

## 1. Data contract

Create immutable raw-data directories outside Git and generate a manifest row for every artifact. Minimum fields:

```text
sample_id, domain, dataset_release, object_id, class_id, scan_id,
split, image_path, mask_path, source_volume_path, view_id,
projection_geometry, rotation_quaternion, voxel_spacing,
preprocessing_version, sha256
```

For real instances, `source_volume_path`, `view_id`, and 3D fields are null. For CT projections, `scan_id` may equal the CT acquisition ID, while `object_id` identifies the physical object. Never infer group identity from a filename if a reliable acquisition ID exists.

## 2. Access and release audit

Before preprocessing, record for CT, STCray, and PIDray:

- source URL/contact and access date;
- archive checksum and release/commit identifier;
- license or signed data-use terms;
- official train/test definitions;
- annotation types actually present (box, polygon, bitmap mask);
- image bit depth, color order, scanner/domain identifier;
- category map and counts after filtering;
- whether the same physical threat or near-duplicate scan appears across splits.

If STCray pixel masks are not included in the accessible release, request them from the authors. Do not silently substitute bounding rectangles as segmentation masks.

## 3. Split before projection

Group CT data by physical `object_id`, stratify by class where possible, and assign groups to train/validation/test before sampling any views. Default ratio is 70/15/15; use leave-one-object-out or grouped cross-validation for classes with fewer than five physical objects.

Required automated assertions:

```text
train_object_ids ∩ val_object_ids = ∅
train_object_ids ∩ test_object_ids = ∅
val_object_ids ∩ test_object_ids = ∅
```

The real datasets retain their official test sets untouched. Derive validation only from official training data, grouped by scan/bag/sequence where metadata permits. Synthetic views of CT validation/test objects are never used to train either generator or detector.

## 4. CT normalization

For each volume:

1. Load DICOM/NIfTI/MHD/NRRD with physical spacing and orientation preserved.
2. Verify whether voxels are Hounsfield units, linear attenuation coefficients, or arbitrary reconstructed intensity.
3. Apply rescale slope/intercept when specified; document clipping and normalization.
4. Resample image and mask to a declared isotropic spacing using linear interpolation for intensity and nearest-neighbor for masks.
5. Remove table/air artifacts only with a deterministic, versioned procedure.
6. Visually inspect orthogonal slices, histogram, spacing, orientation, and mask alignment.

If scanner energy/calibration is unavailable, describe projections as attenuation-inspired DRRs rather than physically calibrated radiographs.

## 5. Projection generation

### Baseline projector

Start with parallel-beam line integrals for robustness and throughput. Use a differentiability-capable projector only if later experiments require it. For calibrated attenuation `mu`, compute:

```text
p(u,v) = integral mu(r(u,v,s)) ds
I(u,v) = I0 exp(-p(u,v))
```

Save the unclipped line integral in a lossless floating-point format and a display-normalized image separately. Never train from an 8-bit preview if the floating projection exists.

### View sampling

- Sample orientations approximately uniformly on SO(3); uniform Euler angles are biased.
- Store a quaternion or rotation matrix for every view.
- Start with 50–100 views per object for the pilot, then use learning-curve evidence to set the final number.
- Optionally sample small in-plane translations and magnification after the geometry baseline is verified.
- Use identical view policies for all target-domain comparisons.

### Mask projection

Forward-project the binary 3D label with a max/occupancy projection to obtain a 2D support mask. Keep both a hard mask and, if anti-aliasing is used, a soft alpha mask. Reject empty masks and flag masks touching crop boundaries.

### Crop standardization

Crop to the projected mask bounding box plus a fixed relative margin, preserve aspect ratio, and pad to a square canvas. Recommended development resolution is 256×256; repeat final appearance evaluation at 512×512 only if the data and compute justify it.

## 6. Real target-instance extraction

For each STCray/PIDray training instance:

1. Decode the official pixel mask.
2. Resolve overlap rules when multiple annotated threats share pixels.
3. Crop with the same relative margin and square-padding policy as CT projections.
4. Preserve original RGB values inside the mask.
5. Standardize pixels outside the mask to a neutral background and retain the alpha mask.
6. Record class, scan ID, occlusion fraction if measurable, original crop, and extraction version.

Train on isolated threat crops rather than full target baggage scenes; otherwise the discriminator can solve domain classification using the background alone.

## 7. Matching and balancing

- Use the common CT/real category intersection for the primary class-conditional analysis.
- The translation model may remain class-agnostic, but sampling should prevent dominant classes from controlling the target palette.
- Report both macro averages by category and micro averages by instance.
- Balance source views by physical object first, not only by image count; otherwise one CT object with many views dominates.
- Match crop-size distributions across source and target or stratify evaluation by apparent area.

## 8. Quality-control report

The preprocessing stage must emit:

- counts by domain, split, class, and physical object;
- duplicate/perceptual-near-duplicate report;
- projection and mask overlays for every CT object;
- intensity/color histograms before and after normalization;
- crop area/aspect-ratio distributions;
- rejected-sample table with reason codes;
- a machine-readable manifest and its checksum.

