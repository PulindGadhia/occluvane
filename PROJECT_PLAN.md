# Occluvane | When does an object lose its ID?

**Internship Task 4 · Advanced project plan · 29 December 2026**

Build a local real-time object tracker with an interactive experiment. Select an object, temporarily cover it in a copy of the video, and see whether two trackers remember it. Scrub to the first disagreement and inspect the evidence. The original video stays untouched.

**Proposed budget** — 18–22 focused hours over three days. A smaller 10–12 hour version keeps one complete experiment. This plan supersedes the [original baseline plan](BASELINE_PLAN.md), which retains the detailed background research and troubleshooting notes. Planning only. No implementation or performance results yet.

## What the evaluator sees

1. Open the webcam or an MP4. Show live boxes, class names, confidence, unique tracking IDs and measured FPS. Move two bottles with different colored stickers past each other.
2. Open a saved clip in Review. Click one bottle before the crossing. Mark the start of the test and draw a rectangle over the crossing area. Preview the selected interval so the reviewer can confirm what gets covered.
3. Pick 0.5 seconds. Run both trackers with and without the rectangle. Display four synchronized views with the same playhead. The evaluator can pause on the frame where a bottle gets a new ID or inherits the other bottle's number.
4. Repeat at 0.25 and 1 second. Show a small results table with clickable replay links. If no failure occurs, report that outcome. Export the comparison and test settings so another person can repeat it.

**Research question** — On the same scene and detector, how does temporary visual obstruction affect correct ID recovery, and what live speed does each tracker achieve on this Mac?

## What we build ourselves

| Existing work | What we add |
|---|---|
| [Ultralytics tracking](https://docs.ultralytics.com/modes/track/) provides detection, motion association and appearance features. | A common live player, selection tool and synchronized four-way replay with an original frame index shared by all runs. |
| [TCOW](https://tcow.cs.columbia.edu/) studies tracking through occlusion. [FC-Track](https://arxiv.org/abs/2603.12758) addresses association errors after overlap. | An editable obstruction on the user's clip and a duration sweep that exposes successful recoveries, failures and uncertain cases. |
| [AutoMOTEvaluation](https://github.com/SDU-VelKoTek/AutoMOTEvaluation) supports tracker comparison. | An event-level report linking each result to a replay frame, the human-checked target and the exact experiment settings. |

The contribution is our workflow, implementation and measured dataset of staged events. The pretrained weights and tracking algorithms belong to the cited projects. Related work exists. The search did not establish worldwide novelty. Do not claim a new tracking algorithm or a world first.

## Technology decisions

| Layer | Choice and check |
|---|---|
| Detection | Compare [YOLO26n and YOLO26s](https://docs.ultralytics.com/models/yolo26/) on a short development clip. Choose the one with fewer missed visible targets at the live speed goal. Prefer the faster model on ties. [YOLO27](https://docs.ultralytics.com/models/yolo27/) is still a preview without released weights at review time. |
| Tracking | Use [Ultralytics Tracker](https://docs.ultralytics.com/modes/track/) with ultralytics-tracker.yaml for appearance and motion cues. Compare against [ByteTrack](https://arxiv.org/abs/2110.06864) with bytetrack.yaml. Explicitly select both. Keep the detector and inference settings fixed. |
| Hardware | Compare [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html) with CPU on Apple Silicon. Verify actual tracker support and latency. Use CPU if MPS fails or is slower. |
| Capture and replay | [OpenCV](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html) with NumPy for input, overlays, mouse selection and frame masking. Use FFmpeg for a compatible comparison video. Generate a local HTML report with standard video controls and time links. |
| Environment | Use uv to select the newest stable Python supported by the full macOS ARM64 stack. Try installed 3.15 first, then 3.14 or 3.12 if wheels are missing. Resolve current stable compatible releases of all packages at build time. Check [Ultralytics releases](https://github.com/ultralytics/ultralytics/releases), run real inference with both trackers, lock versions and record any fallback. Use pytest for repeatable checks. |

The screenshot gives SORT and Deep SORT as examples. If the evaluator specifically mandates one, replace ByteTrack with SORT and use the integration steps in the baseline plan.

## Design and experiment

**Live path** — OpenCV input → one pretrained model → one persistent tracker → labeled display → optional local recording. Process every decoded frame. Handle empty frames, IDs pending confirmation, unavailable camera, bad paths, end of file and Q. Release resources on every exit. Run comparisons separately from live inference so they do not slow the demo.

**Review path** — Use a short constant-frame-rate file. Specify the target, start frame, rectangle and durations. Store normalized coordinates and actual frame counts. Apply a solid neutral rectangle to a copy of each selected frame before detection. Use the same input frames for both trackers. Reset all state between trials and give each run identical lead-in footage. Keep original and modified frames separate from annotations.

**Measurement rules**

- Use one practice scene for tuning and three unseen staged clips for reporting. Include a single moving target, two similar objects crossing and a direction change. Keep a natural obstruction example separate to check how the synthetic test differs from real footage.
- In each staged clip, label the target using a visible sticker before and after the event. Verify that the rectangle covers the intended target for each interval. Record if it also covers a neighbor. Exclude invalid interventions with a reason. A rectangle duration alone does not establish full occlusion.
- Run two trackers × three clips × four conditions (clean, 0.25, 0.5 and 1 second) = **24 runs**. Reuse each clean run at the matching timestamps. Align by frame index. Never compare numeric IDs across runs. Each run has its own pre-event ID.
- Review the first second after the mask ends. Record the first frame of three consecutive correctly matched frames with the original ID. Report time in milliseconds from mask removal. Flag any ID assigned to the wrong object separately. Record changed ID, missing target or ambiguous evidence if recovery fails. No valid starting ID means the trial is unscorable.
- Show clean versus masked outcomes side by side. Highlight cases where the clean run succeeded and the masked run failed. Report counts and denominators by duration. Do not infer a universal breaking point or accuracy score from three clips.
- Measure live FPS separately over 300 frames after 30 warm-up frames, including capture, tracking, drawing and display. Target 15 FPS with no growing delay on the webcam. Report the actual rate even if lower. The four-way comparison is an offline replay.

**Reproducibility** — Save a JSON experiment file with clip checksum, model, package versions, device, tracker config, frame rate, rectangle, durations and human labels. Store per-frame boxes and IDs, a CSV summary and timestamped replay links. Keep footage local and recording opt-in.

## Delivery schedule

| Day | Hours | Exit test |
|---|---:|---|
| 1 · Live system | 6–7 | Validate both tracker configs and acceleration, select detector, run webcam and file, verify distinct IDs and clean exit. Save a working demo before adding review mode. |
| 2 · Original feature | 6–8 | Build selection, mask preview, isolated trials and synchronized replay. Verify one complete four-way experiment. Test that disabling the mask leaves input pixels unchanged and that only selected frames and pixels change. |
| 3 · Evidence and submission | 6–7 | Run the 24 trials, inspect labels, measure speed, export report and demo, test setup from the lock file and rehearse a 60-second presentation. |

**Two-day fallback, 10–12 hours** — Keep the live file demo, one marked clip, one fixed 0.5-second mask, both trackers and four exported comparison views. Manually score recovery and deliver a CSV plus a short video. Defer the webcam if necessary, interactive timeline and duration sweep. The assignment permits file input.

**What to cut first** — Skip cloud hosting, custom training, a separate web server and automatic ID repair. If the advanced tracker fails on both devices, compare ByteTrack with built-in OC-SORT and document the change. If all tests pass, present the clean results and try a harder practice scene separately.

## Submission checklist

- Source written for this project, locked environment, README, attribution and launch instructions.
- Webcam or MP4 detection and tracking with labels, boxes, IDs and frame coverage check.
- Test clips with permission to share, selection settings, replay, human-reviewed outcomes and speed results.
- Tests for tracker reset, empty detections, mask boundaries, frame synchronization and recovery scoring with known ID sequences.
- One-page report and 60-second video showing the live app, the controlled change, the replay and one honest conclusion.
