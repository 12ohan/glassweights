# Glassweights visual audit · 12 December 2026

Astra 6.3 Sprint 2 · Lane 03 · `astra/glassweights-sprint` · baseline `cdcd843`

**Four apps needed changes.** TT209M’s inspector hid Tower B. Uni’s labels hid the attention tensors. Dory’s camera compressed the GQA plates and its legend repeated the expansion ratio. Diffusion’s footer cut off the calculation and the mobile LoRA state. Nano, Sigma and TwoTower 30B retained their existing presentation. Nano’s isolated bundle changed by **0 B**.

**One acceptance criterion remains open.** Headless Chromium with SwiftShader reported a WebGL performance warning even when drawing a blank canvas. The capture script treats warnings as failures. The visual grades below assess the frames independently of this runtime check.

## Visual grades

A means ready in the inspected states. B means usable with a visible limitation. C means an important part of the explanation is obscured. The five category grades describe the final render. The last column compares the overall impression before and after.

| App | Glass and contrast | Framing | Type and HUD | Cutaway | Fit with Nano | Overall |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Nano | A | A | B | A | A | A → A |
| TT209M | A | A | B | A | A | B → A |
| Sigma | A | B | B | A | B | B → B |
| Dory | B | A | B | A | B | B → B |
| Uni | A | A | A | A | A | C → A |
| TwoTower 30B | A | A | B | A | A | A → A |
| Diffusion 14B | A | A | A | A | A | B → A |

### What changed

- **TT209M · Inspector and guided tour.** Opening the inspector covered nearly all of the teal tower, its label and the end of the selected red link. At viewport widths of 1280 px and above, the 3D view’s drawer now docks beside the canvas. The existing camera fits the remaining width. Both towers, the L15 link and the Gate 0 table fit together at 1440 px. The same framing keeps the Mini Sim panel clear of the link in beat 16. Narrower layouts retain the overlay. On a phone the drawer occupies the stage and the table scrolls sideways. The Bridge & DCT/D4 view still separates the four curves, slot bars and cosine matrix. After orbit the statistics card grazes the support under the first bar while the data stays visible.
- **Uni · Joint / Split, layer 17.** The old layout satisfied label-to-label checks while captions sat directly over the sheets. The 14° azimuth and 55° elevation show more of each tensor face. Projecting all eight board corners reserves the surface for the data. Captions sit in rows above and below, with detail available on focus or close zoom. Scores and Softmax now get separate labels even when they share a head and shape. The KV numbers sit below their slots. I counted 15 labels before the drag, 14 after it and eight on the phone in the revised cutaway. The two selected tensors stay identifiable in all three.
- **Dory · GQA & RoPE.** Moving from −24°/32° to 8°/52° azimuth/elevation separates the two attention banks and exposes the path around the outer edge. The caption layout now includes that path when reserving space. The Q / Gate caption shows the mini and production factors once each on desktop. Six captions clear the desktop board in each view. As the board turns, Scores takes the place of Softmax. The phone keeps three shorter landmarks. The phasor legends are small, and the thin glass edges are hard to distinguish at phone scale, so the overall grade stays B.
- **Diffusion 14B · RoPE GQA, layer 01.** The primary equation can wrap. Its last scale term and result (−0.103) now fit beside the phasor on desktop. The phone shows the full equation in three lines and the macro footer ends with “LoRA DETACHED”. Both phone footers end at y = 840 in the 844 px viewport, with zero horizontal or vertical text overflow. Opening the phone phasor leaves less space for the tensors, but the equation still fits. The abbreviated token preview retains its full tooltip.

### What stayed in place

- **Nano · 52-layer tower and Bay 06 GQA, step 3.** Dark landmark tags and restrained color keep the spine legible. The blue and teal input paths converge on a clearly marked score cell after orbit. Peripheral sheets extend beyond the close-up, while the active computation stays visible. The phone prioritizes the tower and requires horizontal scrolling for the last view controls. This is the untouched reference.
- **Sigma · Macro and Representation → Unfold.** The translucent sphere keeps internal axes and both colored projections visible after the drag. On the macro view the dimension labels cross the central stack, and phone leaders span more of the model than the other apps. The captions remain legible, but this is the densest annotation layout. A quieter macro view would require choosing which technical dimensions to demote.
- **TwoTower 30B · Macro and paired GQA, Bay 06.** Cool and warm glass distinguish the 52-layer stacks. The phone’s control bands use substantial height but leave both towers visible. The paired boards separate after rotation and the four empty slots are explicitly marked pending. The uninitialized state is consistent with the controls.

## Capture and runtime evidence

I visually inspected all 63 indexed PNGs individually. The main set contains 28 baseline and 31 final frames, including three additional phone cutaways. Four more frames from the TT209M smoke tests compare the inspector and tour beat 16 before and after docking. Each run used the Vite production build at the root path, headless Chromium 159.0.8154.6, ANGLE SwiftShader and device scale 1. Desktop captures at 1440 × 900 cover landing, a view selected through its controls, then a left-button orbit 114 px right and 42 px up in nine steps. Phone captures at 390 × 844 use a fresh touch context. This samples the listed views and drag, with no physical-device or hardware-renderer claim.

The first pass shared a browser process and recorded four warnings on Nano and zero on the remaining pages. Its fourth warning indicated that Chromium would stop repeating it. The final main set used a fresh browser per app and viewport. These are observed console counts, subject to the browser’s own reporting limit.

| Final run | Desktop warnings | Phone warnings | Page errors | GL errors or context losses |
| --- | ---: | ---: | ---: | ---: |
| Nano | 4 | 1 | 0 | 0 |
| TT209M | 4 | 4 | 0 | 0 |
| Sigma | 4 | 1 | 0 | 0 |
| Dory | 4 | 4 | 0 | 0 |
| Uni | 4 | 4 | 0 | 0 |
| TwoTower 30B | 4 | 2 | 0 | 0 |
| Diffusion 14B | 4 | 4 | 0 | 0 |
| **Total** | **28** | **20** | **0** | **0** |

All 48 messages were “GPU stall due to ReadPixels”. No other console warnings, console errors, failed requests or HTTP errors appeared. Every captured WebGL2 context returned `NO_ERROR`. The independent capture check exited 1. The repository’s Playwright guards check errors and do not fail on warnings.

A control page drew eight solid colors with WebGL2 clears and no app code, screenshot or JavaScript pixel readback. It produced the same four warnings on both installed Chromium builds (159.0.8154.6 and 160.0.8195.19), in both [documented SwiftShader modes](https://chromium.googlesource.com/chromium/src/+/main/docs/gpu/swiftshader.md). [ANGLE’s Vulkan readback path](https://chromium.googlesource.com/angle/angle.git/+/c402ea1c517490b9e73a10bd55b696bb7fcd305d/src/libANGLE/renderer/vulkan/vk_helpers.cpp) contains the matching warning. The blank page reproduced the symptom independently of these changes. I left diagnostics enabled and preserved the logs.

## Verification

| Command or comparison | Result |
| --- | --- |
| `npm run typecheck` | Passed, no diagnostics |
| `npm test` | 940 / 940 passed across 101 files, 7.90 s |
| `npm run build` | Vite 8.3.8, 254 modules, seven entries, 221 ms |
| `npm run verify:isolation` | Passed, zero source-map, marker or boundary leaks |
| Nano at baseline and final | 5 JS and 2 CSS, 774,628 B raw and 217,012 B gzip, **0 B delta** for both. SHA-256 matched for all seven files and `dist/index.html`. |
| `npm run test:e2e` | 73 / 73 passed, two workers, 3.6 min, including all 14 desktop and phone layout tests |
| Independent warning check | **Open**, 48 SwiftShader performance warnings in 14 fresh launches |

Across 38 measured layouts the suite found zero label collisions and zero horizontal page overflow. The TT209M smoke test now checks that the inspector leaves the desktop canvas unobstructed. The layout suite checks the center of the Uni and Dory cutaways at both widths, verifies Uni’s Scores and Softmax labels through orbit, checks Dory’s expansion ratios and tests Diffusion’s primary formula for clipping. The indexed PNGs and logs live outside the repository under `~/.gemini/antigravity/scratch/sprint2-deliverables/gw_visual_audit/`. Open `compare.html` there to switch between matching captures, or see `REPORT.md` for individual paths.
