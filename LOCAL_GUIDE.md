# Occluvane · Python studio guide

Local object tracking, whole-body movement analysis and an interactive experiment in identity recovery. Follow a target through an obstruction, then compare the original and altered footage frame by frame.

## Open the studio

On macOS, double-click **Launch Occluvane.command** in Finder. If the server is already running, open [Occluvane](http://127.0.0.1:8765). The app binds to this computer only. Keep the terminal running while you work. Press Control-C there to stop the server.

For a fresh checkout, install uv and a recent FFmpeg build with ffprobe, the fd protocol and the libx264 encoder, then run these commands in the project directory.

```sh
bash setup.sh
.venv/bin/python app.py
```

The setup script installs the Python 3.15 environment from uv.lock, verifies the model and sample downloads, prepares a motorway clip and three five-second pedestrian clips and generates missing example runs. The first setup needs internet. Open http://127.0.0.1:8765 in Safari or Chrome. Use one active studio tab at a time.

## Processor and deployment

Leave **Tracking settings → Processor** on **Auto (recommended)**. Detection runs where the Python server is running. The browser sends frames to that server. At startup, the server tries a small PyTorch calculation on each available GPU backend. Auto chooses the first usable option in this order.

| Host | Detection processor |
|---|---|
| NVIDIA server with working drivers and CUDA-enabled PyTorch | First visible CUDA GPU |
| Mac with working Apple MPS | Apple GPU |
| Host without a supported, working GPU backend | CPU |

Settings lists the options on the current host. Live studio displays the model device returned by the predictor. The experiment uses a single resolved processor for its clean and masked runs. A successful startup check cannot guarantee enough memory for every model or workload. Select CPU if a GPU fails during inference. See the PyTorch documentation on [CUDA availability](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.is_available.html) and [MPS](https://docs.pytorch.org/docs/2.16/notes/mps.html).

The Python studio listens on 127.0.0.1 for a single local user. Keep this server on loopback. The [public edition](https://occluvane.vercel.app) uses a separate browser runtime and stores data on the visitor’s device. See the [build instructions](browser/README.md).

## Task 4 acceptance checklist

| Internship requirement | Implementation and evidence |
|---|---|
| Real-time webcam or video input | Browser camera frames are decoded by OpenCV. FFmpeg checks imports and converts other formats for OpenCV VideoCapture. Both paths were exercised locally. |
| Pretrained detector | YOLO26s or YOLO26n with the original pretrained weights. |
| Process video frames and draw boxes | OpenCV decodes sequentially. The browser draws boxes and the experiment exporter renders combined panels. The upload integration test checks every index of a 180-frame file. |
| Apply object tracking | ByteTrack and Ultralytics Tracker associate detections over time. The assignment gives SORT and Deep SORT as examples. These are alternative tracking algorithms. |
| Live output with class labels and tracking IDs | The canvas shows the class, assigned ID, optional confidence and trails. Unconfirmed detections can show a question mark. |

## Track a person and their gestures

1. Go to **Live studio**. Choose **Webcam**, **Import video**, or **Pedestrian tests → Courtyard**. **Body & hand tracking** is enabled by default in Tracking settings. Start tracking to analyze the sequence.
2. Keep your shoulders and wrists visible. Raise one or both hands above your shoulders, or wave a raised hand from side to side. Step back to include legs and feet. For finger details use good lighting and keep your hands closer to the camera, with your arms still visible.
3. Cyan dots and lines follow the person's left side and amber follows their right. Motion trails show recent wrist paths. Each tracked person has a separate history. Select the label next to a person's photo to focus on that ID.
4. For video files, **Save motion** exports the current pass as JSON. Preview contains only the opening frames. Wait for playback to finish for a full pass. Save before starting a new pass or switching sources. Frame numbers start at zero and time uses the source FPS. Only frames with a usable pose appear. Points are pixel coordinates from the top left, in the order listed in the file. Missing points are null.
5. For webcam or file, select **Record overlay**, then **Finish recording**. Under **Last recording** download the annotated video and, if a pose was seen, **Download recorded motion**. This second JSON uses elapsed time from recording start and the analyzed sample number. The browser encoder may drop or combine frames. Use timestamps to compare motion with the recording. Webcam motion history is temporary and the app does not automatically save camera footage or motion files.

The [OpenMMLab RTMW](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose/rtmw) model uses the [COCO WholeBody landmark layout](https://github.com/Tau-J/rtmlib). Setup downloads and verifies the [RTMW medium archive](https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip) once. The studio runs the model on the server CPU via OpenCV DNN for eligible YOLO person boxes. It keeps up to 65 of 133 landmarks per person, including 21 per hand, discarding the dense face mesh. The drawing uses the nose and a derived neck midpoint for the head. The processor menu controls object detection. Pose inference costs more time as the number of people increases. Disable body tracking to prioritize detection speed. Occlusion lab and its replays retain the original ID comparison.

Gestures are simple motion rules. A wrist must stay above the shoulder for two consecutive analyzed frames for a hand-up label. A wave requires two substantial changes of direction relative to the shoulder. These rules can miss fast movements or respond to similar motions. A lone hand outside a detected person box, very small people, overlapping bodies, hidden joints and changes of tracker ID can interrupt tracking. Avoid using gesture labels as proof of intent.

## Try the traffic demo

1. Open **Live studio** on Motorway. The preview analyzes up to six frames. Select **Start tracking** for a fresh pass from the beginning. Click a photo under **On screen** to open the original crop. Select its label to isolate that ID and select it again to restore all boxes. The class counts describe the current frame only. **Pause** and **Resume** preserve the file tracker. Seeking and restarting can assign new IDs. The sliders icon opens **Tracking settings** for the model, tracker, processor, trails, confidence and interface animations. Press Q to stop. Seeking displays saved results for analyzed frames from this session. Dashes mean a frame has not been analyzed.
2. In **Occlusion lab**, keep Motorway and YOLO26s. The target is the car traveling away on the right. Check the F14 marker and mask position. Select **Run both trackers** with all three durations. The local server performs eight passes and renders three synchronized videos. Allow the batch to finish before starting a live session.
3. In **Replays**, select the new run and ByteTrack 1000 ms. Inspect the bottom pair at frames 30–33 with the arrow keys. Our masked run assigned ID 28 after the target had ID 1. The clean run retained its original ID. Numeric IDs can vary. Compare each run to its own starting ID. The pedestrian demo in Occluvane-demo.mp4 uses different footage and YOLO26n.
4. Choose **Full ZIP** to save the HTML report, data and all selected replay videos together. Extract the ZIP before opening report.html. You can also open **Report** or download the current four-panel MP4, CSV, experiment settings and per-frame tracks. Each experiment has a directory in runs. Keep that directory intact for offline replay links.

### Choose a video

Click the current video name above the player. Each preview comes from that clip.

| Choice | When to use it |
|---|---|
| Motorway | Demonstrate traffic detection, class counts, object photos and ID recovery on a preset example. |
| Webcam | Demonstrate real-time tracking in Live studio. The camera starts only when you start tracking. |
| My videos | Reopen a local recording or select Import video to add one. |
| Pedestrian tests | Use Courtyard for several pedestrians, Walkway for a single marked walker, or Turn for a change in direction. These examples expand automatically in Occlusion lab. |

The picker shows an identical uploaded file once. Different files with matching names get numbered labels. New imports retain a display name based on the filename. Older clips without a saved name use their local file date and time. Uploaded footage and its labels stay out of the submission packages.

### Rename or delete a video

Open the video picker from Live studio or Occlusion lab. Under **My videos**, use the pencil to rename an upload and choose **Save name**. The display name persists across restarts and the original file keeps its name. Choose a unique name of up to 85 characters.

The red trash icon opens a confirmation dialog. **Cancel** or Escape keeps the upload. **Delete video** permanently removes Occluvane’s imported copy and identical library copies. It leaves the original file outside the library, saved experiments, downloaded files and built-in demos intact. Deleting the selected video switches the player back to the default demo. A new upload of the same file is possible later.

### Object photos and counts

- **On screen** shows the current detections. Each moving thumbnail uses its own bounding box on the video before overlays. Click it to see its frame number, dimensions and frame prediction. **Download photo** saves the crop as a PNG at its source resolution. File downloads use the decoded MP4 directly. A small or partly hidden object can still look blurry or include a neighbor.
- **Seen IDs** collects one representative photo per assigned ID while playing a file. Larger, higher-confidence boxes away from the frame edges get preference. The counts group IDs by the class on each chosen view. Preview alone does not populate this gallery. Pause preserves it. A new run, switching input or reloading clears it. Webcam thumbnails are live only.
- **Checking** means there is no assigned ID yet or no supported class. For Live studio, the display uses the last eight observations per ID and confidence-weighted votes to reduce flicker. In a disagreement, click the photo to read the individual frame prediction. Tracking IDs can change or be reused. Neither count is a verified total of distinct physical objects.
- **Tracking settings → Detection size** offers 512 by default and 768 for extra detail in Live studio. More detail can slow playback or change labels. Occlusion lab keeps its original 512 setting for comparisons.

### Clip limits and mask editor

Select the information icon for **How it works** for supported input limits. YOLO26 covers 80 COCO categories. Unfamiliar classes, tiny objects, motion blur, darkness and overlaps can cause missing or incorrect labels. IDs are temporary. Choose **Import video** or drag one clip into the studio. MP4, MOV, MPEG-4, AVI, WebM, MKV and other common formats work with supported codecs. Long videos are supported without a fixed frame-count limit. Use clips up to 256 MB at 4K or below. Converted copies must fit the same size limit and finish converting within 15 minutes. Constant-frame-rate footage works best. Use at least four seconds with a clearly visible target. Select the last clear frame in the lab, click **Set start here**, then click the center of the target. Use the frame buttons to mark that same object after the obstruction. Uncheck **Preview** to see through it while marking. Add extra points along turns or crossings. Select **Draw mask** and drag a rectangle or click two opposite corners over the target's path. Press Escape to discard an unfinished rectangle and keep your previous mask. Check that it covers the intended object throughout the selected interval. Leave a full second after the longest mask. The preview shows the longest selected duration.

Imported clips persist locally in samples with generated storage keys and separate display labels. FFmpeg can create a silent H.264 copy for analysis. The original file is unchanged. For the webcam, select Webcam and start tracking. Allow browser access if prompted. Frames go only to the loopback Python service for processing. No microphone is requested. Once frames start arriving, select **Record overlay**. Select **Finish recording** or let the clip end. Review **Last recording** below the player and select **Download recording** before reloading the page or making another recording. The browser chooses MP4 when supported, with WebM as a fallback. Browser camera and recording support vary. No camera footage is saved by default.

### How scoring works

The system uses a fresh YOLO model and tracker for every independent run. It decodes every frame and draws the mask before inference. Each tracker gets one clean pass and a separate pass for each selected duration. The replay combines panels into one video so they stay synchronized.

A marked center is linearly interpolated between checkpoints. A single tracked box around it gives the observed ID. Multiple boxes make the frame ambiguous. The last clear frame defines the reference ID separately for each run. The first second after mask removal is searched for three consecutive matches. Recovery time is measured from removal to the first of those three frames. A suspect flag means the old ID appeared elsewhere while the marked point lacked that ID. Always check visually. A missing starting ID makes that trial unscorable. The disagreement link compares each run against its own starting ID.

This is an estimate of continuity at a marked point. Sparse points, jumps, partial masks, neighboring objects and inaccurate clicks can change a result. Treat the measurements as a demonstration on selected scenes. They do not establish person identity or general tracking accuracy.

## Verification

```sh
INFERENCE=1 .venv/bin/python -m pytest -q
node --test test_*.cjs  # optional JavaScript checks with Node.js
.venv/bin/python benchmark.py
.venv/bin/python demo.py
```

Run `TRAFFIC_CHECK=1 bash setup.sh` to repeat the additional two-clip vehicle test. It downloads the Intel overhead example and updates evidence/traffic.json. The full tests use simulated camera input and an ephemeral local port. The benchmark opens a window and overwrites benchmark.json. The demo builder regenerates Occluvane-demo.mp4 from stored results. For a separate optical camera diagnostic, run `.venv/bin/python camera_check.py` only when you want to use the physical camera. It counts frames for three seconds and stores no footage.

- [Findings, measurements and interview notes](RESULTS.md)
- [Advanced plan](PROJECT_PLAN.md) and [background research](BASELINE_PLAN.md) are design history. This guide describes the local edition.
- engine.py handles model inference, masking, scoring, rendering and reports. app.py serves the local API. web contains the studio. test_occluvane.py checks logic and integrations.
- If the GPU fails, pick CPU. If the camera fails, check browser and macOS camera permissions or use an MP4. If the server port is taken, first check whether Occluvane is already running.

## Credits

The application, experiment design, interface and scoring code were developed here with OpenAI Codex assistance. [Ultralytics](https://github.com/ultralytics/ultralytics) supplies [YOLO26](https://docs.ultralytics.com/models/yolo26/) and the [tracker integrations](https://docs.ultralytics.com/modes/track/). See also [ByteTrack](https://github.com/FoundationVision/ByteTrack), [OpenCV sample footage](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi), [PyTorch](https://pytorch.org/) and [FFmpeg](https://ffmpeg.org/). The source package omits external model weights, the sample video and local recordings. Check the original projects' licenses and footage rights before redistribution.


### Traffic sources

The motorway example is a 12-second excerpt from the [Roboflow Supervision vehicles sample](https://media.roboflow.com/supervision/video-examples/vehicles.mp4). The independent overhead check uses [Intel IoT sample videos](https://github.com/intel-iot-devkit/sample-videos). The logo and illustrated sports car are local SVG artwork. Click the blue car to animate it. In Live studio, the traffic light shows amber for standby, green for tracking and red for a paused clip. Interface animations respect reduced-motion preferences and stay outside the recorded canvas.
