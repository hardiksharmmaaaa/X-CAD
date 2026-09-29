# Learned-color dataset index

This folder is for the original RGB scanner-image manifest, not material masks.

Read [the complete guide](../docs/Learned_Colorization_Guide.md) before indexing.
STCray/PIDray images have not been downloaded or indexed by the implementation.
Do not train on the local heuristic color galleries as if they were scanner truth.

Use `run.py prepare-colors` with the extracted image directories and reviewed
group metadata. Copy `groups_template.csv` to `groups.csv` and replace its example
rows using scene/acquisition metadata. No manual color assignments are needed.
The indexer writes `manifest.csv` and `manifest.audit.json`; it does not copy images.

If dataset metadata establishes that every image is independent, the explicit
`--independent-images` option can be used instead of a group CSV. This does not
detect related views or near duplicates automatically.
