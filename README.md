<p align="center">
  <a href="https://occluvane.vercel.app"><img src="docs/occluvane.svg" width="100%" alt="Occluvane · Track motion. Test what happens out of sight."></a>
</p>

<p align="center">
  <strong><a href="https://occluvane.vercel.app">Open the live studio ↗</a></strong> &nbsp; · &nbsp;
  <a href="#try-it-in-one-minute">Quick demo</a> &nbsp; · &nbsp;
  <a href="LOCAL_GUIDE.md">Local setup</a> &nbsp; · &nbsp;
  <a href="RESULTS.md">Experiment results</a> &nbsp; · &nbsp;
  <a href="browser/README.md">Deployment</a>
</p>

# Occluvane

**Can a tracker keep the same ID when a vehicle disappears behind an obstruction?** Occluvane lets you hide an object for a few frames, replay the original and masked footage together, and find the first frame where the tracking results disagree.

The studio also follows body movement, draws connected joints and wrist trails, and saves actual object crops from the source video. It was built for **Internship Task 4 · Object Detection and Tracking** by [Pulind Gadhia](https://github.com/PulindGadhia).

<table>
<tr><th width="50%">Traffic tracking</th><th width="50%">Body and hand tracking</th></tr>
<tr><td><img width="100%" src="docs/traffic.gif" alt="Motorway footage with vehicle labels, confidence scores and tracking IDs"></td><td><img width="100%" src="docs/pose.gif" alt="Three pedestrians with connected cyan and amber joint markers"></td></tr>
<tr><td>Follow a vehicle by ID and inspect the original pixels inside its detection box.</td><td>Follow each person's joints separately as they walk through the courtyard.</td></tr>
</table>

*These loops come from the Python studio running on the bundled examples. [Watch the experiment walkthrough](Occluvane-demo.mp4).*

## Try it in one minute

1. Open [Occluvane](https://occluvane.vercel.app) on your phone or computer. **Motorway** shows its first frame and detection boxes while the model downloads. Tap **Start tracking** to play the video. The first run may take a moment. Select a vehicle photo to inspect it or its label to follow that ID.
2. Open the source picker and choose **Pedestrian tests → Courtyard**. Cyan marks the person's left side and amber marks the right. Select **Save motion** to download the analyzed joint coordinates.
3. For your own movement, choose **Webcam → Start tracking** and allow camera access. Keep your shoulders and wrists visible, raise a hand and wave side to side. Step back to include your knees and ankles. Select **Stop camera** when finished.
4. Open **Replays** for an instant comparison. To run your own, choose **Occlusion lab**, use a preset or draw a mask, then click **Run both trackers**. Keep the tab open until encoding finishes.

> **Privacy** · The public app downloads models and demo files. Imported videos, webcam frames and new experiment results are processed on your device. Imported clips and saved experiments live in browser storage for this site. Clearing site data can remove them. Download important results first.

### Bring your own video

Choose **Import video** or drag a single file onto the studio or the open video picker. Occluvane checks the actual video track and opens the clip for analysis. Reopen it under **My videos**.

The tested formats include MP4, QuickTime MOV, MPEG-4 Part 2 (M4V), WebM, AVI, MKV, MPEG program streams, MPEG-TS, WMV, FLV and 3GP. The browser loads [FFmpeg WebAssembly](https://ffmpegwasm.netlify.app/docs/overview/) only when conversion is needed. You can cancel browser conversion. The analysis copy may be re-encoded without sound. Your original stays unchanged.

### Using a phone

- Rotate to landscape or tap **Full screen** to inspect tracking labels. On slower devices, use **Nano** at **512** in Tracking settings.
- Select **Webcam** and use **Switch camera** to request the front or rear lens. Your browser chooses the available camera. Finish a recording before switching.
- In **Occlusion lab**, select **Draw mask** and drag on the video or tap two opposite corners. **Cancel** returns to scrolling. In **Replays**, use the arrows to move one frame at a time.

## What each workspace does

| Workspace | What you control | What you get |
| --- | --- | --- |
| **Live studio** | Camera or video file, model, resolution, tracking method and visual overlays | Labels, IDs, current counts, per-ID photos, joint paths, gesture labels and overlay recordings |
| **Occlusion lab** | Target checkpoints, obstruction rectangle and 250, 500 or 1,000 ms duration | A controlled comparison of two tracking methods on identical footage |
| **Replays** | Experiment, tracker, mask duration and frame | A four-panel replay, ID recovery verdicts, CSV, JSON, report and ZIP |

**On screen** counts detections in the current frame. **Seen IDs** keeps a representative photo for each tracked ID. If the tracker assigns a new ID to the same vehicle, that vehicle can appear twice. A tracking ID describes one sequence of detections and does not establish anyone's identity.

### How the experiment works

```mermaid
flowchart LR
    A[Video clip] --> B[Mark a target]
    B --> C[Original frames]
    B --> D[Frames with a temporary mask]
    C --> E[YOLO26 detections]
    D --> E
    E --> F[Tracker A]
    E --> G[Tracker B]
    F --> H[Compare IDs at the marked point]
    G --> H
    H --> I[Replay and report]
```

Each pass gets its own reference ID from the last frame before the obstruction. The tracker succeeds if the same ID covers the marked point for **three consecutive frames** within one second of the mask disappearing. Multiple overlapping boxes can make a frame ambiguous. Compare the videos when interpreting a score.

**Example from the Python edition** · On the Motorway preset with a one-second mask, ByteTrack kept the original ID in the clean pass and changed it in the masked pass. The first difference appeared at frame 30. The Ultralytics Tracker recovered the original ID in both passes. [Inspect the six comparisons](evidence/motorway.csv) or [read the complete findings](RESULTS.md).

## Two ways to run it

| Component | [Hosted browser edition](https://occluvane.vercel.app) | [Local Python edition](LOCAL_GUIDE.md) |
| --- | --- | --- |
| Detection | YOLO26n or YOLO26s via ONNX Runtime Web | YOLO26n or YOLO26s via Ultralytics and PyTorch |
| Tracking | Box overlap or motion prediction with a longer ID history | ByteTrack or Ultralytics Tracker |
| Body movement | MediaPipe Pose and Hand Landmarkers | OpenMMLab RTMW via OpenCV DNN |
| Compute | Visitor's browser CPU via WebAssembly | Apple MPS, CUDA or CPU for detection, CPU for pose |
| Video and replays | Browser decoder, WebCodecs, IndexedDB | OpenCV, FFmpeg, local files |
| Best use | Share a link, try a clip or explore a mask | Reproduce the internship measurements and inspect the Python implementation |

The public **Courtyard** reference replay comes from the Python edition. Newly generated browser experiments use the two browser tracking methods. Different methods and decoding paths can produce different IDs and scores.

## Run the Python studio

Install [uv](https://docs.astral.sh/uv/), [FFmpeg](https://ffmpeg.org/) with libx264, curl, unzip and shasum. The first setup downloads the locked Python environment, verifies the model files and prepares the demos.

```bash
git clone https://github.com/PulindGadhia/occluvane.git
cd occluvane
bash setup.sh
.venv/bin/python app.py
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). On macOS, you can also double-click **Launch Occluvane.command**. Keep this single-user service on loopback. See the [local guide](LOCAL_GUIDE.md) for camera permissions, processor selection, video management, masks and recordings.

## Tests and evidence

```bash
INFERENCE=1 .venv/bin/python -m pytest -q
node --test test_*.cjs browser/*.test.mjs
```

The Python suite exercises detection, video imports, camera input with a sample frame, scoring, library persistence and downloads. JavaScript checks cover photo crops, ID continuity, skeletons, gesture rules, motion exports and the ONNX output layout. The separate physical camera check is opt-in.

| Evidence | What to look for |
| --- | --- |
| [Motorway comparison](evidence/motorway.json) | Per-frame observations around the obstruction |
| [Courtyard motion](evidence/courtyard-motion.json) | The 65 named landmark slots, pixel coordinates and timestamps |
| [Performance measurements](benchmark.json) | Sample throughput by detector and tracking method on the test machine |
| [Results and limitations](RESULTS.md) | How the trials were measured, what changed and what remains uncertain |

## Practical limits

- Videos can exceed **600 frames**. There is no fixed frame-count limit. The input and any converted copy must each fit within **256 MB and 4K UHD**. Conversion has a 15-minute timeout. Long videos need more storage, memory and processing time, especially for comparison replays. Constant-frame-rate H.264 MP4 works best. Some codecs, damaged files and protected videos cannot be imported.
- The first browser launch downloads the detector and runtime. Pose and hand models load as needed. Use Nano at 512 for speed. Crowded scenes and higher resolutions take longer.
- Webcam access requires permission. Browser pose rendering uses WebGL, and new browser replays need an H.264 WebCodecs encoder. Recording formats depend on the browser.
- Small, blurred and hidden objects can be missed. Waving and raised hands are estimates based on wrist and shoulder motion. A missing joint appears as null in the motion file. The studio does not read plates or identify people.

## Project map

| Path | Responsibility |
| --- | --- |
| [app.py](app.py) · [engine.py](engine.py) · [pose.py](pose.py) | Local API, detector, trackers, pose model, scoring and video rendering |
| [web/](web/) | Shared studio interface, SVG animation, photo gallery and skeleton renderer |
| [browser/](browser/) | Browser inference, tracking, video import, storage, replay encoding and Vercel build |
| [evidence/](evidence/) | Selected demo experiments and movement data |
| [Background research](BASELINE_PLAN.md) · [Project plan](PROJECT_PLAN.md) | Original design decisions and research history |

## Credits and upstream notices

Built with assistance from OpenAI Codex. Detection uses [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/). Other core projects include [ByteTrack](https://github.com/FoundationVision/ByteTrack), [OpenMMLab RTMW](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose/rtmw), [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) and [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js).

The demos use [OpenCV pedestrian footage](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi) and the [Roboflow Supervision vehicles sample](https://media.roboflow.com/supervision/video-examples/vehicles.mp4). See the [upstream notices](browser/licenses/) and [local credits](LOCAL_GUIDE.md#credits). Model weights, personal imports, webcam recordings, local experiment folders and deployment credentials are excluded from the repository.
