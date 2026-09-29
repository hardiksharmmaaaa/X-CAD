# Baggage Studio implementation guidance

The local React/Python MVP is implemented. Read [README.md](README.md) for actual launch commands and limits, [design.md](design.md) for UI intent, and [architecure.md](architecure.md) for system architecture. These files were recreated when the earlier planning folder was absent from the workspace.

## Preserve the existing pipeline

- Keep model and dataset files outside `app/` unchanged. Import the shared `colorization.learned_colors` implementation; do not duplicate or retrain it.
- Use `load_checkpoint()` and `infer_image()` with checkpoint metadata. The current model is `knife_xray`, size 256, base channels 32, format `learned_lab_unet_v1`.
- Preserve original Lab normalization and luminance reconstruction. Normalize upload orientation and profiles separately; keep alpha as a mask.
- Colorize the complete normalized threat before cropping its reviewed mask bounds. Never pass the complete baggage composite through the knife model.
- State that the current checkpoint only has one-knife/shared-scene evaluation. File support does not imply domain generalization.

## Application invariants

- New application source and artifacts stay under `app/`; source uploads are immutable and referenced by generated IDs.
- Keep originals, generated colors, masks, placement and final artifacts distinct.
- Use canvas edge coordinates with the source cutout center mapped to `(x,y)`. Positive angles are clockwise. The OpenCV adapter accounts for pixel-center offsets.
- Share the transform between threat color and mask. Preserve original baggage pixels exactly outside the exported support.
- Use the server compositor for exports. Clearly label the interactive positioning view as a draft.
- Increment the revision on every render-affecting edit, reject stale results in the client, and gate export on mask review and current output.
- Mask edits and placement changes never rerun the U-Net unless the normalized threat changes.
- Keep jobs durable, transactions short, and SQLite connections closed. One process owns model inference in the local MVP.
- Do not expose checkpoint paths or arbitrary files through the API. Keep the server local until authentication and project ownership checks are added.

## Validation and handoff

Run `npm.cmd run build`, backend tests, and the relevant browser flow when changing the pipeline or editor. Backend tests use the actual checkpoint and check RGB/BGR behavior, alpha normalization, rotation, invalid masks, exact outside-mask preservation, and downloads. Browser tests must use the running backend, not mocked model responses.

Use the existing ML interpreter rather than reinstalling Torch. Record genuine test outcomes, limitations and changed decisions in the documentation. Do not describe planned features as implemented or appearance quality as physics validation.

## Scaling order

First keep the single-image flow dependable. Next add saved projects and cancellation/retention controls. For shared deployments add authenticated ownership, PostgreSQL, object storage and a durable distributed queue. Split CPU composition and GPU inference pools only after profiling queue wait, memory and render time. Future batch datasets need immutable recipes, split provenance and separate realism evaluation.
