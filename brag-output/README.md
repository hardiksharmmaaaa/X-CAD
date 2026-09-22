# 2D_Colorization launch film

- `brag.mp4`: final 60-second 1920×1080, 30 fps H.264/AAC video.
- `brag.jpg`: selected poster, also baked into frame zero of the final video.
- `watch.html`: local playback page; open after rendering.
- `composition/index.html`: editable Hyperframes/GSAP source with local assets.
- `brag-plan.md`: story, timing and source-grounded claims.
- `composition-brief.md`: creative and implementation brief.
- `share-copy.txt`: concise launch caption.
- `verification.json`: final encoded file properties.
- `check-report.json`: browser, layout, motion and contrast validation.
- `review-contact-sheet.jpg`: eight review frames from the final encoded video.

The film explains the team's synthetic-dataset challenge and presents Step 1 as a CT-to-colorization foundation. All displayed scissors and wrench images come from the active project's recorded initial experiment. Depth stacks and scanner/U-Net geometry are explanatory diagrams. False colors do not establish material identity; learned colorization still needs original scans and training. Explanations are on screen, with instrumental music and sparse sound effects; there is no narration.

## Edit and render

The composition is self-contained. With Node.js 22+, FFmpeg, FFprobe and Chrome available, run from `composition/`:

```powershell
npm.cmd run check
npm.cmd run dev
npm.cmd run render -- --quality delivery --fps 30 --output ../brag-render.mp4
```

`build_composition.py` regenerates the composition from the eight-scene template and copies original project PNGs. `hf.ps1` is a convenience wrapper for this machine's installed Hyperframes, FFmpeg and Chrome. `finalize.py` extracts the chosen poster at 37s, replaces frame zero, verifies the final encoding and produces the contact sheet.

## Asset provenance

- Images: `2D_colorization/outputs/initial_run/Threats_Volumes__Scissors` and `Threats_Volumes__Wrenches`.
- Music: “Happy Beats / Business Moves, vol. 12” by ende.app, provided by the invoked brag skill.
- Sound effects: Kenney CC0, `interface/bong_001.ogg` and `interface/drop_001.ogg`, provided by the brag skill.
- Typography: local Calibri regular and bold.
- Animation runtime: GSAP 3.14.2; renderer: Hyperframes 0.8.60.

Validation warnings about repeated image sources and monolithic scene structure were reviewed: image reuse is intentional across the CT illustration and comparison scenes, and the eight scenes deliberately share a single seekable timeline. Runtime, text layout, contrast and motion must pass without errors.
