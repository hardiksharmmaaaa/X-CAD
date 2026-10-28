# STCray baseline grouping protocol

Prepared 17 September 2026 for grayscale-to-color reconstruction.

## Evidence and scope

The [official dataset card](https://huggingface.co/datasets/Naoufel555/STCray-Dataset)
describes the supplied 30,044/16,598 train/test split. The
[STING-BEE paper, Section 3.1 and Appendix A](https://arxiv.org/html/2504.02823v1)
describes systematically varied clutter, concealment, position, and orientation.
It does not provide a complete filename-to-acquisition identity specification.

The grouping below is our conservative interpretation of local filenames, not
an official object-identity annotation. It supports an initial colorization
baseline; it does not prove generalization to unseen physical objects.

## Grouping decisions

- For structured filenames, retain the entire prefix before `_L<number>`.
  Thus `Wrench1_B1_L3_C6_Loc1_phi1_th1_1.jpg` belongs to `sequence:wrench1_b1`.
  All following clutter/configuration, location, angle, and repeat tokens remain
  together. Case and leading zeroes in numeric tokens are normalized.
- Keep the bag token where present. An object prefix seen with a different bag
  can appear in another partition. Physical identities and aliases across bags,
  category folders, or multilabel names are not fully resolved; this is a known
  limitation, and scores must not be presented as object-independent accuracy.
- Training filenames without a bag token are grouped by their full pre-`_L`
  object prefix. Unrecognized training names are excluded and reported.
- Timestamp-style test names are grouped conservatively by class folder and
  calendar date. These remain test-only, without inventing individual scan IDs.
- Other free-text test filenames stay in a conservative test-only class group.
  In this run, 149 alternate-name explosive test images were restored after the
  initial parser flagged their names. All decoded correctly, with no exact
  duplicates against the full inventory or each other. A supplemental near-copy
  check against 6,518 same-category source images found no links; cross-category
  near-copy matching for these 149 files was not performed. Their representative
  contact sheet was inspected. The parser now handles these names directly.
- Union groups connected by an exact decoded-pixel hash or the strict near-copy
  screen below. Never split a resulting component.
- Preserve test membership. Exclude an entire training component if it overlaps
  any test component; prefer test copies when deduplicating. Originals remain
  untouched. Record every excluded path and reason.

`Wrench1_B4` occurs in both source folders. The inspected first pair shows
different objects/configurations (`overlap_review.png`); reused filenames do not
prove the same acquisition. We nevertheless exclude its training component as
a conservative baseline choice, rather than asserting that it is a confirmed
duplicate.

## Similarity screen

Compute an 8 x 8 difference hash from grayscale thumbnails. Search candidates
sharing a 16-bit band and keep cross-group pairs only when Hamming distance is
at most 3, aspect ratios differ by less than approximately 2%, and the mean
absolute difference between 16 x 16 RGB thumbnails is at most 3 on a 0–255 scale.
Union those groups and retain an audit trail in `near_copy_links.csv`.

This is a deliberately tight near-copy screen. It does not detect all crops,
rotated images, acquisition relationships, or semantically similar scenes.
Grouping complete named sequences additionally prevents their pose variants
from leaking between training and validation. Visual contact-sheet review is
representative, not a claim that all 46,642 images were manually reviewed.

## Validation assignment

Within each class folder, shuffle sorted retained component IDs with seed
`42:<class folder>` and reserve approximately 10% of groups, with at least one
validation group per class where at least two independent groups remain. Classes
with a single retained group stay entirely in training and are listed in the
audit as lacking validation coverage. In particular, the initial full scan
found only one retained wrench group after overlap exclusions. No group is
fragmented to manufacture category coverage. Complete large sequences make the image-level validation fraction
larger than 10%; actual counts are saved in `data_audit.json`.

Final artifacts are in `preparation_01/`. Counts are 19,028 train, 9,708
validation, and 16,555 test. There are 47, 20, and 90 groups respectively.
The 1,351 exclusions comprise 463 exact duplicates and 888 test-overlapping
training images. The wrench class lacks validation coverage. The 3D-gun class
has only 12 retained validation images, so its class-specific results will be
particularly uncertain. The validation fraction is approximately 33.8% of
retained development images; no related sequence was split to reduce it.

Test images are never used to optimize the model or choose its configuration.
Reading test images for corruption, hashes, and split integrity is part of the
preparation audit. Final test scoring remains deferred until model selection.

## Reproduction

From the active project, run `run.py prepare-stcray` with the verified PyTorch
interpreter. The command requires new/empty output directories, audits every
retained record with the existing validator, and writes the full and smoke
manifests. Use `--output` and `--analysis` to choose fresh directories for a
separate preparation run.
