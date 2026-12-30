# Browser build and deployment

[Open the public studio](https://occluvane.vercel.app) · [Project overview](../README.md) · [Python setup](../LOCAL_GUIDE.md)

Vercel serves static files over HTTPS. The browser decodes each frame and runs detection on its own CPU. The single-user Python API stays bound to loopback. No cloud inference API, database account or camera relay is needed.

## Build from the project root

Complete the Python setup first. Use Node.js 22 or newer with npm. The build expects the four source presets and the generated Courtyard experiment under runs/scene0.

```bash
bash setup.sh
bash browser/build.sh
.venv/bin/python browser/preview.py
```

Open [the preview](http://127.0.0.1:8766). This server supports MP4 range requests and sends the same cross-origin isolation headers as the production site. The local Python studio uses port 8765.

The build script converts the two YOLO26 weights to ONNX, checks the graphs, verifies the two MediaPipe downloads, installs the locked npm dependencies and bundles the browser code. On a subsequent UI-only edit, run the following command to reuse the cached models.

```bash
.venv/bin/python browser/build.py
```

## Publish with Vercel

Use a clean build directory. Check the generated catalog and make sure the output contains only demo media. Keep uploads, secrets and personal recordings out of dist. The Vercel configuration is copied from [vercel.json](vercel.json).

```bash
cd dist
vercel link --project occluvane
vercel deploy --prod --archive=tgz
```

This is a manual static deployment. A Git push by itself does not rebuild the exported models. Use a different Vercel project name for a separate fork. Verify the production URL in a fresh browser session after publishing.

## Runtime map

- [host.js](host.js) implements the studio interface for video seeking, file import, IndexedDB storage, source crops, replay access and browser sessions. The browser edition reads only the built-in catalog from the site. Files are stored locally by content digest.
- [import-worker.js](import-worker.js) loads the single-thread [FFmpeg WebAssembly core](https://github.com/ffmpegwasm/ffmpeg.wasm) on demand. [convert.mjs](convert.mjs) checks video tracks and creates a silent H.264 analysis copy. The initial converter download is about 35 MB before compression. The worker is released after conversion, failure, cancellation or timeout.
- [inference.js](inference.js) letterboxes frames for YOLO26, converts pixels to channel-first tensors, filters overlapping boxes, maps detections back to video pixels and fits MediaPipe landmarks to eligible person crops.
- [track.mjs](track.mjs) decodes the exported tensor, assigns class-consistent IDs and scores recovery. Overlap compares bounding boxes. Motion predicts the next box from a smoothed velocity and keeps unmatched tracks longer. Each tracker owns its own ID sequence.
- [lab.js](lab.js) reuses detections when the input pixels match, encodes a four-panel H.264 replay for each duration and creates report, track, summary and ZIP downloads. Timing assumes constant frame rate.
- [build.py](build.py) selects the four preset videos and one reference run by name. [export.py](export.py) exports dynamic input dimensions for the two supported detection sizes.

## Mobile preview

The build saves each sample's first frame as a lossless WebP. The studio preloads the Motorway image and can show the frame and its photo crops before the browser opens the MP4. [The preview generator](preview-detections.mjs) runs YOLO26n at 512 pixels on that frame during the build. Only the matching Motorway preview uses those detections. Other settings, imports and live playback run inference on the device.

Tapping **Start tracking** requests muted inline video playback during the tap. [The media loader](media.mjs) checks when a frame is available even if the browser skips a media event. A late preview response cannot replace the active tracking status. The layout runner tests this by deliberately failing a pending preview after playback begins.

## Verification

Run the browser logic tests with Node.js from the repository root.

```bash
node --test browser/*.test.mjs test_*.cjs
```

After building and starting the preview server, open [the local layout runner](http://127.0.0.1:8766/mobile#test) in Chrome. Keep the window visible until the counter says **DONE**. It resizes a real studio frame across 15 viewport sizes, checks for clipping and overflow, and exercises sample tracking, recording, photos, pose, mask editing, replay controls and the camera selector. The camera stays off. Use [the manual view](http://127.0.0.1:8766/mobile) to inspect three phone sizes side by side. These pages stay out of the production build.

Run `.venv/bin/python browser/check_imports.py` from the repository root and open [the import checks](http://127.0.0.1:8767/imports). The test generates 11 clips from Motorway with FFmpeg, including VP9 via libvpx. It checks 600-frame MOV, 601-frame MPEG-4, 720-frame WebM and 1,800-frame MP4 inputs, seeks to the final frame and tracks through the previous cutoff. It dispatches file selection and drop events in a studio frame on a separate browser origin. It checks tracking previews, frame seeking, duplicate detection and rejection of invalid drops. It cleans up test imports and keeps existing entries.

For an end-to-end check, play Motorway, inspect a crop, run all three mask durations and open Full ZIP. A complete Motorway run has eight track sequences of 180 frames each. Then import a short pedestrian clip, verify skeletons and reload the page to check local storage. The built-in Courtyard replay remains available before any new experiment is saved.

## Troubleshooting

- **Slow first launch** · Allow the runtime and model files to download. Switch to Nano and 512 for a lighter configuration.
- **Missing body overlay** · Use a recent WebGL-capable browser. Check that the detector can see a person and that Body & hand tracking is enabled.
- **Cannot encode a replay** · Use a browser with WebCodecs H.264 encoding or run the local FFmpeg version.
- **Missing imported videos** · Return to the same browser profile and origin. Device storage limits, private browsing and site-data cleanup can remove results.
- **Permission denied** · Allow the camera only on the studio site or choose a video file. The studio does not request microphone access.
