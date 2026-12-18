# Hand-Tracked Polygon Filters

**Team:** Jayden Chen, Julian Grijalva |
**Course:** CSCI 0452 Image Processing 2026

## 1. Introduction

**Goal.** A webcam page where the user's fingertips define a region (polygon or rectangle) in the live video, and image filters are applied only inside that region. A pinch gesture, a voice command or a button "locks" the region so the filter persists while the hands are free. Users can interact with the page in order to express creativity as well as learn about image filters/digital aesthetics.

**Motivation.** The project combines real-time computer vision (hand landmark detection), image processing (convolution, colour mapping, geometric distortion, backwards mapping, etc) and interaction design into a dynamic artistic implementation with built-in avenues for user creativity.

## 2. Methods

### 2.1 Pipeline

```
camera → HandLandmarker (21 pts/hand) → ShapeTracker → polygon P
       → filter chain on bbox(P), clipped to P → canvas
PinchLock / voice / button → store (P, chain) in locked[]
```

Everything runs client-side (static files, GitHub Pages). An earlier version used Python/OpenCV with a Flask server streaming MJPEG; it was dropped because Pages has no backend and the stream stalled under load.

### 2.2 Fingertip polygon (`tracker_util.py`)

- Tracked tips: thumb (4), index (8), middle (12), toggled by checkboxes. Hands are sorted by wrist x so slots are stable.
- **Rectangle mode.** If exactly one tip type is enabled and two points exist, they are opposite corners of an axis-aligned rectangle.
- **Twist.** Reverses one hand's vertex order, turning a square into a bow-tie (two triangles).
- **Robustness.** The detector input is padded with 15% black border so hands partly off-screen are still found; landmarks are mapped back. Off-screen tips are clamped to the edge and held with exponential smoothing.

### 2.3 Locking

Pinch = thumb–index gap / palm width < 0.30 (release > 0.50) on both hands for 0.15 s. Because closing the hands distorts the shape, the polygon from 0.40 s earlier is locked. Undo (button, Ctrl/Cmd+Z) pops the last region.

### 2.4 Filters (`control_panel.py`)

23 filters operate on float RGB arrays over the polygon's bounding box: grayscale, sepia, gradient map, split tone, saturation, pixelate, dither, scanlines, vignette, sharpen, bloom, chroma blur, edges, grain, dust, flicker, ghost, chromatic aberration, wave, ripples, glitch slabs, pixel sort, mosaic (Voronoi). Gaussian blur is approximated by three box blurs. A number of these filters we have seen or even implemented in class, some were researched for this project. Some filters convert to BGR (from rgb) for authentic color mapping applications they are then converted back for output. Randomness uses a seeded `mulberry32` for filters that have random elements (like selection of areas of the image, grain, droplets, etc); animated filters take the frame counter as a variable, mapped to some sort of continuous filter so two connecting frames flow into each other. Filters stack in order;

8 presets (vaporwave, CRT, VHS, …) are preset chains made up of combinations of the 23 previous filters. Presets are inspired by artistic aesthetics or by technological aesthetics derived from historical hardware limitations (such as CRT displays).

### 2.5 Interface

Video fills the left 70%; the right panel has finger checkboxes, twist, mirror, opacity, filter stack (enable, reorder, remove, per-filter parameters), presets, lock / undo / clear, pinch toggle, and voice toggle. Voice commands include "lock", "undo", "clear".

## 3. Results

Rectangle bordering

![rectangle bordering demo](assets/demo_3.gif)

Multi-point bordering

![multi-point bordering demo](assets/demo_4.gif)

Locking mechanic

![locking mechanism demo](assets/demo_2.gif)

**Failure cases.**
1. Fast hand motion or motion blur drops landmarks; the hold timer bridges only short gaps.
2. Overlapping hands swap detection IDs, producing a crossed polygon.
3. Heavy filters (pixel sort, mosaic) on a large region reduce fps because they run on the CPU in JavaScript.
4. Pinch distance is normalised by palm width, which degrades when the palm is edge-on.

Finger detection relies on the hand being viably present within the camera window.

![finger border threshold for failure demo](assets/demo_1.gif)

## 4. Accessibility

The interface assumes two mobile hands and a camera, which excludes some users. Mitigations already in place: voice commands and buttons duplicate every gesture (including lock/undo); per-finger toggles allow one-handed or fewer-finger use (e.g. rectangle from one finger type); thresholds are in `CFG`. Gaps: no keyboard-only way to define a region, voice is Chrome/Safari only and English only, and some filters (flicker, strobe-like effects) could affect photosensitive users. Planned: arrow-key/mouse region fallback, a "reduce motion" switch that disables animated filters.

## 5. Ethical implications

- **Privacy.** Video is processed locally; nothing is uploaded or stored. The page requests camera permission explicitly and has a stop button. The MediaPipe model and library are downloaded from a CDN, so the CDN sees the visitor's IP.
- **Image manipulation.** Filters that alter a live feed can be used to hide or distort content. The tool is intended for creative use and is not for scientific or evidentiary images; the effects are visibly artistic, not photorealistic edits.
- **Bias.** Hand detectors perform unevenly across skin tones, hand sizes and limb differences; we have not audited this.

## 6. Schedule

| Week | Proposed | Actual |
|---|---|---|
| 1 | Implement finger tracking and confirm good calibration and coherent baseline visuals | Website structure and hand detection testing. Infrastructure setup. |
| 2 | Filter implementations and integration (baseline: basic polygons, no overlap) | MediaPipe polygons, control panel. Concurrent filter work; both simple and intermediate. |
| 3 | Overlap interactions, more filters, begin HUD implementation | Filter test and integration into website infrastructure. Refactoring to account for camera feed instability. |
| 4 | Finalize HUD controls, experiment with more shapes beyond finger defined lines | Pinch lock, voice, presentation, finalization, and report. |

## 7. Issues

- FPS drops occur with heavy layering work that require optimization.
- **Polygon vanishing** with fingers far apart or at the edges → padding, clamping and hold timers (2.2).
- Current code format needs to be adjusted for a standalone persisting website rather than localhost start up.
- Current program code format is optimized for MacOS and has showcased to run smoother over windows systems

## 8. Future work

Run filters on the GPU (WebGL shaders); add a non-gesture region tool; blink-to-confirm as another lock method; optimization of camera feed fps regarding heavy layering work; audit of detection across skin tones and hand shapes; refactor to become a standalone website software or app. Creation of more filters, and user sharing tools for further interactivity.

## References
Adobe. (n.d.). What is chromatic aberration and how do you fix it? Retrieved December 17, 2026, from https://www.adobe.com/creativecloud/photography/discover/chromatic-aberration.html

Adobe Express. (2025, April 16). What is vaporwave? Explore the surreal 80s revival warping digital culture. https://www.adobe.com/uk/express/learn/blog/what-is-vaporwave

Lin, D. (2026, May 27). What is dithering? A visual guide to dithering effects in images. Grayscale Image. https://www.grayscaleimage.org/posts/what-is-dithering

Martínez Ojeda, J. (2023, May 25). Forward and backward mapping for computer vision. Towards Data Science. https://towardsdatascience.com/forward-and-backward-mapping-for-computer-vision-833436e2472/

Zukhriddin. (2023, January 26). RGB vs BGR | Relationships between color depth, pixel, and bytes. Medium. https://zrruziev.medium.com/rgb-vs-bgr-relationships-between-color-depth-pixel-and-bytes-7821fa9c6320

Google. (2024). *MediaPipe Hand Landmarker (Tasks Vision)*. https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker

Vaccari, Andrea. (2026, Dec 10). Final Lecture. CSCI 0452: Image Processing, Middlebury College.
