# Task 4 | Real-time object detection and tracking

**Goal** — In a live OpenCV window, follow several objects through a video. Two bottles should show the same class name and different IDs. When one moves, its number should move with it.

**Budget** — Two focused days, 10–12 working hours for one developer, with a working file demo by the end of day one. This is an estimate assuming access to model weights and a suitable short clip. No deadline was supplied. This document covers planning only.

## Decision

Build a local Python app using OpenCV, pretrained [YOLO26n](https://docs.ultralytics.com/models/yolo26/) and [ByteTrack through Ultralytics](https://docs.ultralytics.com/modes/track/). Use a stationary camera for the main demo. The integrated tracker keeps the amount of code we must connect and debug small. ByteTrack can use weaker detections to maintain an existing track during partial obstruction. It can still lose or swap IDs.

The brief says “like SORT or Deep SORT,” so this plan treats those as examples. If the grading rubric requires either by name, select original SORT before integration. Feed it boxes and scores for each class, update even on empty frames, and map class and local track ID to a unique display ID. Budget another 1–2 hours and drop optional features.

## Research and design choices

This is a selection of public implementations and original papers covering the closest approaches. The comparison uses published documentation and repository contents. No repository was run or benchmarked on this Mac.

| Reference | What it demonstrates | Decision for this project |
|---|---|---|
| [Ultralytics tracking](https://docs.ultralytics.com/modes/track/) | A detector and configurable trackers share one interface. OpenCV frames can retain tracking state. | Use this as the main integration reference. Set the tracker explicitly. |
| [Webcam object detection](https://github.com/roflalex/webcam-object-detection) | Live webcam labels and IDs. The description mentions ByteTrack but the README describes custom box overlap matching. | Borrow the compact demo format. Verify the actual tracker configuration and record it in our results. |
| [YOLOv8 and Deep SORT](https://github.com/computervisioneng/object-tracking-yolov8-deep-sort) | Separates the main video loop and tracking logic into two files and provides demo data instructions. | Keep input and display separate from tracking so we can test a saved clip and a webcam identically. |
| [Roboflow traffic analysis](https://github.com/roboflow/supervision/tree/develop/examples/traffic_analysis) | Configurable input, output and thresholds for a traffic application. | Offer source and save options. Leave traffic zones and directional counting outside the first release. |
| [SORT code](https://github.com/abewley/sort) and [paper](https://arxiv.org/abs/1602.00763) | Predicts motion with a Kalman filter and assigns detections to tracks. Detector quality matters. | Good fallback for the named algorithm. Check detection misses before adjusting tracking. |
| [Deep SORT code](https://github.com/nwojke/deep_sort) and [paper](https://arxiv.org/abs/1703.07402) | Adds visual appearance features to motion matching for pedestrian tracking. | Consider for repeated pedestrian ID switches. A separate appearance model adds setup and compute. |
| [ByteTrack code](https://github.com/FoundationVision/ByteTrack) and [paper](https://arxiv.org/abs/2110.06864) | Matches remaining tracks against lower-confidence detections in a second pass. | Use the integrated version. Avoid discarding weak detections prematurely with an aggressive confidence filter. |
| [BoT-SORT code](https://github.com/NirAharon/BoT-SORT) and [paper](https://arxiv.org/abs/2206.14651) | Combines motion and camera movement compensation with optional appearance matching in Ultralytics. | Compare on the same clip if moving-camera footage causes ID switches. |
| [FastMOT](https://github.com/GeekAlexis/FastMOT) | Uses TensorRT, motion tracking and separate feature extraction to optimize throughput. | Its NVIDIA deployment approach is a poor fit for this Apple Silicon Mac. |

**Detector choice** — Use the small pretrained YOLO26n checkpoint because it connects directly to the tracking interface. Faster R-CNN would require a separate tracking integration. No training or dataset annotation is needed for a demo using supported categories. Test bottles, people or cars before choosing the final scene. Do not promise detection of arbitrary objects.

## Build plan

| Time | Work | Exit check |
|---|---|---|
| Day 1 · 1 h | Create an isolated Python 3.12 environment with uv. Install Ultralytics, PyTorch and GUI-enabled OpenCV. Download weights and run a single-frame test. | Record working versions. A box and class appear on a known object. |
| Day 1 · 1.5 h | Use [OpenCV video I/O](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html) to open a local MP4, check reads and display detections. | The clip runs to completion. A missing path gives a useful error. |
| Day 1 · 2 h | Load the model once. Track every decoded frame with persist=True and bytetrack.yaml. Draw a colored box and readable class, ID and confidence. | Two visible objects have distinct IDs. Empty frames and unconfirmed tracks cause no crash. |
| Day 1 · 0.5 h | Add quit key, resource cleanup and a repeatable launch command. | Working minimum submission with file input. |
| Day 2 · 1 h | Add webcam input using the same loop. Handle denied camera access. | Live view works or offers the MP4 fallback. |
| Day 2 · 1.5 h | Measure throughput and ID stability. Compare CPU with [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html) if available. | Save measured results and choose settings. |
| Day 2 · 1 h | Add optional video export and a rolling FPS display. If time allows, add short trails keyed by ID. | Export reopens and plays. Trails expire when tracks disappear. |
| Day 2 · 1.5 h | Run acceptance checks, lock dependencies and prepare README, demo and short report. | A fresh launch works using the documented steps and cached weights. |
| Reserve · 0–2 h | Resolve setup, codec or tracking issues. | Protect the working file demo if time runs short. |

**If only one day is available**, finish the first five hours, then spend one hour testing and documenting the MP4 demo. The brief permits either input. Cut trails, webcam and automated export first. Keep a short screen recording for the presentation.

## Implementation outline

- The Mac has Apple Silicon, Python 3.12, uv and FFmpeg available. Use the installed 3.12 interpreter in a project environment and leave the default Python 3.15 untouched. Verify package compatibility during setup.
- Proposed files are main.py for command-line options and video I/O, tracking.py for model and track state, and overlay.py for labels and performance display. Keep a dependency lock file, README, test notes and demo outputs.
- Proposed commands are `python main.py --source demo.mp4 --save result.mp4` and `python main.py --source 0`. These commands become available after implementation.
- Open the source, read one frame, detect and associate tracks, draw results, display and optionally write, then repeat. Stop on Q or end of file. Release capture, writer and windows on every exit.
- Use a new tracking session for each source. Show a temporary label without an ID when no ID is assigned. Never substitute the detection list position. Keep IDs local to the session.
- Use a short self-recorded clip of common objects with no private information. Keep a local copy for offline demos. Only save webcam footage when explicitly requested.
- Skip custom training, dashboards, databases and face recognition. The strongest extra for the presentation is a clear comparison of detection alone and tracking on the same scene.

## Verification and presentation

1. **Controlled motion** — Film two separated bottles for 20–30 seconds. Move one slowly while keeping both visible. Check for distinct IDs and zero ID changes during a continuous 10-second visible segment. If bottles are missed, try larger, well-lit objects or a street clip with cars.
2. **Stress test** — Briefly obscure one object and then bring it back. Record any lost tracks, new IDs or swaps. A tracking ID is temporary and does not prove identity after disappearance.
3. **Frame coverage** — For a known-length test file, compare decoded frame count with tracking calls and written frames when saving. No deliberate skipping. Verify blank scenes, normal end, Q, invalid file, denied camera and a second run.
4. **Speed** — Use the same clip and settings for each device. Warm up for 30 frames. Measure processed frames divided by elapsed wall time over the next 300 frames, including capture, inference, drawing and display. Disable artificial playback delays for this test. Measure saving separately. Target at least 15 FPS for the live demo and check for growing lag. Full-speed file playback requires matching the file's own frame rate. If slow, compare inference widths 640, 512 and 416, rechecking small objects each time.
5. **Evidence** — Record actual results below. Avoid accuracy percentages without labeled ground truth. The speed target is a planning choice, not a measured result or a requirement from the screenshot.

| Device | Input size | Clip FPS | Measured FPS | ID changes in visible segment | Occlusion outcome |
|---|---|---|---|---|---|
| CPU | 640 | Pending | Pending | Pending | Pending |
| MPS if available | 640 | Pending | Pending | Pending | Pending |

**Submission package** — Source code, reproducible setup and launch instructions, dependency versions, a short annotated demo, a screenshot with two IDs, and a one-page report covering architecture, measurements, limitations and references.

**60-second presentation** — Show the source for 10 seconds. Spend 20 seconds following two labeled objects. Show a brief obstruction for 10 seconds. Use the last 20 seconds to explain how detection finds objects, tracking links them across frames, and what happened to speed and IDs in testing.
