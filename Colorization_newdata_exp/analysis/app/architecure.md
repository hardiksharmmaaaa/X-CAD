# Baggage Studio architecture

Implemented local MVP, September 2026. Filename retains the originally requested spelling. [README.md](README.md) documents startup and current limitations.

## Components

```mermaid
flowchart LR
    UI[React + TypeScript + Konva] -->|Multipart uploads / JSON| API[FastAPI]
    API --> DB[(SQLite jobs and assets)]
    API --> Files[(Local immutable artifacts)]
    DB --> Worker[Single Python worker process]
    Worker --> Model[RegionUNet / CUDA or CPU]
    Worker --> SAM[SAM ViT-B box-prompted masks]
    Worker --> CV[OpenCV + NumPy compositor]
    Worker --> Files
    Worker --> DB
    UI -->|Job polling and artifact download| API
```

The production frontend is served by FastAPI at `127.0.0.1:8000`. Vite development mode runs on 5173 and proxies API requests. Lifespan starts one spawned worker process, which polls durable SQLite jobs and loads the model lazily once. HTTP decoding and mask requests run in FastAPI's thread pool. No inference runs on the browser.

Code ownership:

| File | Responsibility |
| --- | --- |
| `src/App.tsx` | Upload sequence, revisions, settings, history, render/export gates |
| `src/Canvas.tsx` | Responsive Konva canvas, cutout preview, transforms, comparison |
| `src/MaskEditor.tsx` | Editable alpha brush and mask upload |
| `src/api.ts` | Typed API calls and job polling |
| `backend/main.py` | Validation, routes, static frontend, worker lifecycle |
| `backend/store.py` | Asset metadata, job transactions, restart recovery |
| `backend/imaging.py` | Normalization, foreground candidates, affine blend |
| `backend/worker.py` | Shared-model adapter, composition, PNG/ZIP publication |

## U-Net integration

Default experiment source: `../../../Region_Colorization_exp/`. Default checkpoint: `../../../Region_Colorization_exp/outputs/region_scratch_256_seed42/final.pt`. The adapter loads the checkpoint with `weights_only=True`, checks `region_lab_unet_v1`, strictly restores `RegionUNet`, and calls the experiment's `infer()` helper with the uploaded RGB image and binary threat mask. It preserves the exact region cropping, mask-weighted packing, Lab normalization and brightness reconstruction used by the experiment. Model weights are loaded once per worker.

Uploads are normalized to oriented 8-bit RGB/sRGB. Alpha is retained separately; transparent RGB is composited onto white before inference. The model sees only the masked, tightly cropped threat region. A mask is mandatory and must belong to the same source; empty/full-image masks cannot be colorized. Changing the mask invalidates colors. Changing baggage, placement or blend reuses them.

The checkpoint trained on all 52 images of one knife/shared scene, without a held-out split. Uploads run inference only. No training or original experiment files are modified.

`POST /api/segmentations` queues an original-coordinate box and source ID. The same serial worker lazily loads SAM ViT-B, produces a mask proposal, and publishes an immutable mask asset. The user reviews/edits this before colorization. The API validates box bounds and ownership. SAM is an annotation aid, not the colorization model.

`POST /api/colorizations` requires `asset_id` and `mask_id`. Results include the region checkpoint hash, mask hash, model format, training-image count, original-size white-background RGB, transparent RGBA, and masked brightness preview. Renders reject masks whose hash differs from the colorization's mask. Standalone color downloads do not require a baggage source.

## Insertion implementation

1. Preserve supplied alpha, or propose border-connected background removal. Alternatives are GrabCut and box-prompted SAM. Keep manual brush corrections and binary mask revisions.
2. Compute the nonzero mask bounding box after colorization and crop both image and mask identically.
3. Apply an affine transform to linear-RGB premultiplied color and alpha. Unpremultiply safely after resampling. Feather inward at the boundary, with softness specified in final output pixels.
4. Composite only the affected baggage region. Quantize placed alpha to the same support exported in `mask.png`, and copy untouched baggage pixels exactly outside it.
5. Save lossless PNG, preview, placed mask, cutout, and recipe. Package normalized baggage, full colorized source and source mask for offline reproduction.

Geometry uses canvas edge coordinates: image bounds are `[0,width] × [0,height]`, the cutout center maps to `(x,y)`, scale is uniform and positive, and positive rotation is clockwise. OpenCV pixel centers are offset by half a pixel, so the translation is `([x-.5,y-.5] - R*s*[(w-1)/2,(h-1)/2])`. The same transform applies to color and alpha. Zoom/pan are display concerns and never enter the render recipe.

Let `B` and `T` be normalized linear RGB baggage and threat, and `A` transformed alpha times user strength:

```text
X-ray blend:    C = (1-A)*B + A*(B*T)
Color overlay: C = (1-A)*B + A*T
```

This X-ray mode is a deterministic appearance approximation. Rendered false-color RGB is not calibrated transmission data. A physically accurate pipeline would require scanner-specific raw measurements and calibration. Poisson cloning remains an optional future comparison, because gradient blending can alter the U-Net's intended color and object structure.

Primary API references: [OpenCV GrabCut](https://docs.opencv.org/4.13.0/d8/d83/tutorial_py_grabcut.html), [affine transformations](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html), and [seamless cloning](https://docs.opencv.org/4.12.0/df/da0/group__photo__clone.html). Transform interaction follows the [React Konva Transformer API](https://konvajs.org/docs/react/Transformer.html).

## API contracts

| Endpoint | Contract |
| --- | --- |
| `GET /api/health` | Model file and worker availability |
| `POST /api/assets` | Multipart `role=threat|baggage`, PNG/JPEG `file`; returns asset metadata and initial mask for threats |
| `POST /api/colorizations` | JSON `asset_id`; returns persistent job; reuses completed colors for this source/checkpoint |
| `POST /api/masks` | Multipart `source_id`, automatic `method` or full-size grayscale mask `file`; returns immutable mask ID and bounds |
| `POST /api/renders` | Validated color/baggage/mask IDs, transform, blend mode/strength/softness, and revision; returns persistent job |
| `GET /api/jobs/{id}` | `queued`, `running`, `succeeded`, or `failed`, with artifact/error |
| `GET /api/assets/{id}/{filename}` | Allowed artifact filenames only, including preview and downloadable result/bundle |

Example render body:

```json
{
  "color_id": "<server asset ID>",
  "baggage_id": "<server asset ID>",
  "mask_id": "<server asset ID>",
  "transform": { "x": 600, "y": 400, "scale": 0.7, "rotation": 15 },
  "mode": "xray",
  "strength": 1,
  "softness": 1,
  "revision": 7
}
```

The server validates source roles, mask/color source identity, finite parameter ranges, cutout support and fitting placement. Only generated UUID IDs become storage paths. A mask update creates a new asset; exports remain immutable. The frontend discards any render response whose revision no longer matches the current editor.

## Storage and execution

`storage/studio.sqlite3` holds immutable asset metadata and queued jobs. `storage/<id>/` holds original bytes, normalized images or derived artifacts. Atomic PNG publication prevents partially written PNGs from being served as completed artifacts. Artifact routes require published asset metadata. The queue is capped at 12 waiting/running tasks; one worker avoids concurrent model copies and expensive parallel render buffers.

On restart, interrupted running jobs become failed with a retry message; queued jobs are retained. The user can resubmit processing. Full cancellation, automatic retries, project restoration, retention cleanup and distributed leases are not implemented. Successful color inference is cached by source ID, checkpoint hash and binary mask hash; cross-upload content-addressed caching is a later optimization.

Recipe metadata includes synthetic status, checkpoint hash, source/mask/colorized hashes, geometry, mode, parameters and compositor version. Exact same-runtime blending can be reproduced from bundled arrays. GPU inference across hardware/runtime versions can require tolerance-based comparison.

## Local boundaries and scale-up

The app binds to loopback and rejects foreign Origin headers. File decoding enforces 20 MB, 20 megapixels, 8192 px per side and supported single-frame 8-bit formats. Upload filenames never control storage paths. There is no cloud upload or authentication service. This is a local single-user boundary, not a production multi-user security design.

Scale in this order:

1. Persist editor projects/revisions, add job cancellation and configurable artifact retention. Add idempotency keys and measured resource budgets.
2. Add authenticated users and ownership checks to every asset/job/export endpoint before exposing the service beyond loopback.
3. Move metadata to PostgreSQL and artifacts to object storage when multiple hosts are needed. Use a durable Redis-backed queue with worker leases and idempotent publication.
4. Split CPU compositing and GPU colorization pools. Scale according to queue age, GPU memory, CPU/memory utilization and measured p95 latency. Keep colorization caching independent of placement.
5. Add batch recipes and multi-threat compositions after single-image reproducibility and source provenance are reliable.

Preview images cap their longest side at 1536 pixels; final exports use original baggage dimensions. The compositor allocates float arrays only for the affected region. Do not promise latency for maximum-size inputs before profiling on the target machine.

## Verification

Backend tests check actual checkpoint integration, transparent normalization, EXIF orientation, corrupt/deep inputs, thin-edge retention, rotation alignment, exact unchanged pixels, zero strength, full PNG/ZIP export and request validation. Browser checks exercise the visible end-to-end workflow, current-revision export gating and narrow-screen layout. These are correctness checks; evaluating insertion realism needs representative isolated threats and independent baggage acquisitions.
