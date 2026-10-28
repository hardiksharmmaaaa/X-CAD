# Two-day data-management plan

## Goal

Finish with audited raw archives, valid masks, frozen split rules, and a small
training-only pilot manifest. Do not begin full preprocessing until the audit
passes.

## Day 1: acquisition and audit

### Morning

- Inventory CT volumes, masks, object IDs, classes, formats, and intensity units.
- Obtain the exact STCray and PIDray releases from their official sources.
- Record access date, release identifier, license/terms, archive name, byte size,
  and SHA-256 in `data/dataset_registry.csv`.
- Preserve downloaded archives unchanged under their release-specific raw folder.

### Afternoon

- Extract each archive into a version-specific directory without merging releases.
- Locate official split and category files.
- Decode at least 25 random annotations per dataset.
- Confirm that instance masks, not only boxes, are usable.
- Verify RGB/channel order, bit depth, image/mask dimensions, and class IDs.
- Record missing/corrupt files and stop if usage terms or masks are unclear.

### Day-1 exit gate

- All three registry entries identify an exact source/release.
- Licenses/terms are recorded.
- Archive hashes are recorded.
- Official splits and instance masks are verified from the actual files.
- At least one CT image/mask overlay passes visual inspection.

## Day 2: indexing, splits, and pilot set

### Morning

- Build a category map and identify the CT/STCray/PIDray class intersection.
- Split CT by physical `object_id` before generating any views.
- Preserve real official tests and derive validation only from official training.
- Scan for exact hashes and perceptual near-duplicates.
- Generate immutable raw-data inventory manifests.

### Afternoon

- Generate 50-100 projections per training CT object for the pilot.
- Extract real RGB threat crops using official masks.
- Apply one shared mask-margin, aspect-ratio, square-padding, and 256x256 policy.
- Emit counts, rejection reasons, class balance, crop-size distributions, and QC
  contact sheets under `data/processed/reports/`.
- Freeze `pilot_v1` manifests with SHA-256 checksums.

### Day-2 exit gate

- No physical-object overlap among CT splits.
- Real test sets remain untouched.
- Every accepted sample has an image, mask, class, split, source, and checksum.
- Pilot data covers at least one shared class and multiple physical CT objects.
- A human-reviewed grid shows aligned CT projections/masks and real RGB crops.

## Recommended priority

Use all available valid CT objects. Start the colorization smoke test with the
real dataset whose release and instance masks pass the audit first. Keep STCray
and PIDray as separate target domains; never combine them into one unnamed RGB
pool. Scale to all common classes only after the pilot loader and tiny-set model
test pass.
