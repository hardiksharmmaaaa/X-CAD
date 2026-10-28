# Project 4 data workspace

This directory separates immutable downloads from derived data. Raw datasets,
derived images, and generated artifacts are ignored by Git. Do not store access
tokens, restricted download URLs, or personal information here.

## Layout

```text
raw/
  ct/volumes/                 original CT volumes
  ct/masks/                   aligned 3-D masks
  stcray/release_pending/     one exact STCray release
    images/
    annotations/
  pidray/release_pending/     one exact PIDray release
    images/
    annotations/
  demo/                       existing toy/demo assets only
interim/
  ct_projections_v1/          float projections, previews, projected masks
  stcray_crops_v1/            isolated RGB threats and alpha masks
  pidray_crops_v1/            isolated RGB threats and alpha masks
processed/
  manifests/                  immutable train/val/test manifests
  reports/                    counts, duplicates, rejection and QC reports
```

Rename each `release_pending` folder after recording the exact release ID. Never
merge two releases under the same directory.

## Required source data

1. CT threat volumes with physical `object_id`, class, voxel spacing/orientation,
   intensity semantics, and an aligned 3-D binary mask.
2. STCray RGB images plus official instance masks and official split metadata.
3. PIDray RGB images plus official instance masks and official split metadata.

The source and target images are unpaired. A CT item does not need a matching
real X-ray image, but training should use the common class intersection and
balance CT projections by physical object.

## Non-negotiable split policy

- Assign CT physical objects to train/validation/test before projection.
- Keep every view of one object in exactly one split.
- Preserve each real dataset's official test split untouched.
- Derive validation only from the official training split, grouped by bag/scan
  when identifiers permit.
- Do not use CT validation/test objects for generator or detector training.

## Before accepting a download

Complete one row in `dataset_registry.csv`, calculate the archive SHA-256, and
confirm the license, annotation type, split files, category map, channel order,
and bit depth from the actual archive. A dataset is not training-ready while its
registry status is `pending`.

The files in `raw/demo` are pipeline fixtures only. They must never be counted
as real training or evaluation samples.
