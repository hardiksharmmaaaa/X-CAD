# Baggage Studio design

Implemented local MVP, September 2026. See [README.md](README.md) for launch instructions.

## Workflow

Test-image upload -> threat-region selection and review -> region colorization -> compare brightness/prediction and download. Baggage upload, placement and blending remain optional.

The left panel preserves both source previews plus the generated U-Net color preview. The center starts on Colorization, showing the uploaded image and selected mask before inference, then masked brightness and predicted color side by side. Placement, Original, Composite and Compare remain available for baggage insertion. The right inspector contains mask tools, numeric transforms, blend controls and rendering.

```text
X-CAD | Baggage Studio                  Local workspace | Export image
01 Threat item -> 02 Baggage image -> 03 Place & blend -> 04 Export
┌──────────────────┬────────────────────────────┬────────────────────┐
│ Source images    │ Placement / Compare        │ Make it fit        │
│                  │                            │                    │
│ Threat original  │                            │ Refine cutout      │
│ U-Net preview    │     Baggage + threat       │ Position / rotate  │
│ Baggage original │                            │ Scale / blend      │
│                  │                            │ Render composite   │
└──────────────────┴────────────────────────────┴────────────────────┘
```

## Visual treatment

A subdued charcoal/green workspace with warm mint actions keeps attention on the scan. Use a thin navigation rail, restrained borders, a dotted canvas background, and clear image boundaries. Empty-state illustration uses CSS and vector icons; no placeholder scans impersonate uploaded content. Fonts come from the operating system; the app does not fetch remote fonts or imagery.

Core colors: workspace `#101615`, panels `#18201c`, borders `#2a3530`, text `#e5ebe7`, action `#b7edcc`. Controls use 5–7 px radii; panels use 9 px. At desktop width the layout has three columns. Below 1050 px the inspector moves below the canvas; below 700 px uploads form two compact source cards above it.

## Interaction details

- Accept PNG/JPEG, show upload errors without discarding another valid source, and reveal baggage upload after a successful threat upload.
- Preserve alpha from transparent PNGs; propose a mask for opaque files. Support light/dark border removal, GrabCut, box-prompted SAM, and Keep/Remove brushes with stroke undo. Full-image masks cannot be colorized by this region model.
- Draw a threat box in the cutout modal, generate a SAM proposal, correct edges/holes, then use the cutout. Saving a mask clears the previous color prediction. The model runs only after Colorize selected region is clicked.
- Display the active model as Region U-Net, trained on 52 images. The original-size transparent threat PNG can be downloaded without a baggage image.
- Require cutout review before rendering/export. Empty masks are rejected.
- Drag to position, use corner handles to scale uniformly, and use the rotation handle or fields. Arrow keys move 1 pixel; Shift+arrow moves 10. Numeric fields support keyboard alternatives.
- Placement is a fast opaque draft. Composite is the authoritative server blend. Compare displays the same server result against the original with a split slider.
- X-ray blend multiplies linear RGB under the mask; Color overlay alpha-composites generated color. Strength is a visual control, not physical density.
- Changing inputs or controls invalidates the previous result. Export is enabled only for the current rendered composition and reviewed mask.
- PNG export retains original normalized baggage dimensions. The bundle includes source/placed masks, normalized baggage, full colorized source, cutout, composite, and a synthetic-image recipe.

## States and accessibility

Provide visible connection, queued/running, mask review, invalid placement, render failure and export-ready states. Do not invent inference percentages. On failure retain valid uploads and allow retries. Replacing a threat discards dependent colors/masks; replacing baggage keeps threat colorization and resets placement.

Use semantic buttons, labels, focus outlines, alert messages and disabled-state explanations. Cutout controls offer a modal focus loop and Escape dismissal. Numeric controls complement drag operations. Use icons and text in addition to status color. Respect reduced motion.

## Scope boundaries

The current editor is local and session-based; refreshing resets its UI. Automatic project restoration, polygon masks, irregular baggage-region constraints, physical depth, seamless/Poisson blending and batch workflows remain planned. An X-ray composite is synthetic; regular photographs are outside the current model's validated domain.
