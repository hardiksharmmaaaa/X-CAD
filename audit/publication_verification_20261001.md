# Publication verification — 1 October 2026

This publication records the existing region colorization/app work, the completed
CT screenshot investigations, and the proposed research pipeline. The proposal
is documented in [RESEARCH_PLAN.md](../Region_Colorization_exp/RESEARCH_PLAN.md).
No blur-trained or part-guided replacement model is claimed to be implemented.

## Checks completed before publication

| Check | Result |
| --- | --- |
| Region unit tests | 6 passed |
| App backend tests | 8 passed, including actual CUDA checkpoint inference, source-mask validation, cache invalidation, composition and PNG/ZIP export |
| TypeScript check and Vite production build | Passed |
| Playwright browser suite | 3 passed against the actual local backend |
| Browser workflows | Upload, mask editing, inference, placement, comparison, downloads, actionable upload failures, and SAM-box region colorization without a baggage upload |

Browser verification used isolated `app/verification/publish-check-storage`, not
the user's existing app storage. Dependencies already installed in the workspace
were reused. Build and browser artifacts remain ignored runtime/verification files.

The build reports a JavaScript chunk larger than 500 kB. Backend tests emit a
Starlette/httpx dependency deprecation notice. Both checks complete successfully;
these notices are not colorization-accuracy findings.

## Previously completed research checks included in this publication

- Six saved region-model app outputs reproduce exactly through direct inference.
- Training reconstruction sample 000 reproduces as a byte-identical JPEG.
- All 15 CT development screenshots were processed with visually reviewed masks;
  mask/alpha/output/source-integrity checks passed and first-image app parity is exact.
- All eight earlier whole-image X-ray test panels reproduce exactly. Their measured
  normalized a,b MAE remains 0.023401832110486645.
- The CT screenshots do not have paired color references, so no numerical CT color
  accuracy is reported.

## Git handling

The main workspace's incomplete Git history and existing index are preserved.
Publication uses the existing healthy checkout at
`Colorization_newdata_exp/analysis/.publish-2d-color-20260929` on `2d-color`.
The preparation script copies current nonignored files, preserves files present
only in the remote checkout, and verifies the main workspace index hash.
Raw volumes, local datasets, checkpoints, dependency caches and app runtime
storage follow the repository's local-artifact exclusions. Publication does not
force-push or rewrite remote history.
