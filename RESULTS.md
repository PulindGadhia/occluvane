# Occluvane | Internship Task 4

**Question** — Can a tracker keep the original ID when the same object disappears behind a temporary obstruction?

**Method** — A local Python 3.15.3 app uses OpenCV 5.1.0, PyTorch 2.16.0 and Ultralytics 8.4.265. YOLO26n at input size 512 supplied detections for Ultralytics Tracker and ByteTrack on Apple MPS. The same five-second excerpts from OpenCV vtest.avi were used with and without a solid rectangular mask. Each of three excerpts contributed eight runs, giving 24 runs and 1,200 frame inferences. The clean result is reused for all three time windows. At 10 FPS the requested 250, 500 and 1000 ms correspond to 3, 5 and 10 frames. Frame 15 was the first masked frame.

## Pedestrian findings

| Scene | Ultralytics Tracker recovered | ByteTrack recovered | Interpretation |
|---|---:|---:|---|
| Walkway | 3/3 | 0/3 | The foreground pedestrian continued moving while covered. |
| Turn | 3/3 | 3/3 | The target stayed near the same spot. |
| Courtyard | 3/3 | 2/3 | Overlap makes the longer test harder to interpret. |
| All masked comparisons | 9/9 | 5/9 | Each comparison uses a manually marked trajectory. |

| Actual duration | Ultra | Byte |
|---|---:|---:|
| 300 ms | 3/3 | 2/3 |
| 500 ms | 3/3 | 2/3 |
| 1000 ms | 3/3 | 1/3 |

All 18 matched clean windows met the recovery criterion. These windows share six underlying clean runs. For Walkway at frame 26 after a one-second mask, visual inspection shows ByteTrack ID 1 on the clean target and 31 on the altered target. Ultralytics shows 1 in both views. The comparison uses each tracker's own starting ID. ID numbers have no meaning between independent runs.

**Limitations** — All three pedestrian clips come from one sample recording. The three scenes are not independent datasets. This first evaluation replaces the proposed staged recordings with available sample footage. The Courtyard mask partly covers another pedestrian and the selected target moves toward its edge. Treat its result as exploratory. Four manually chosen points per scene supply approximate centers. Only selected frames received visual review. The duration describes the mask, not a guarantee of complete invisibility. A wider study needs independent clips and frame-by-frame human labels.

## Traffic studio evaluation

The new default uses YOLO26s and ByteTrack. Both model size and tracker changed between the two tested configurations. We cannot attribute the difference to either one in isolation.

| Source | Frames decoded per pass | Frames with a vehicle ID using Nano and Ultra | Frames with a vehicle ID using Small and ByteTrack |
|---|---:|---:|---:|
| Motorway | 180 | 154 | 180 |
| Overhead car video | 377 | 8 | 111 |

The metric counts frames with any tracked car, truck, motorcycle or bus. It does not measure recall or precision. The overhead clip includes many frames without cars. The live dashboard also counts bicycles. The separate browser upload showed zero on the empty road and a labeled car with a motion trail at frame 79. The motorway played at approximately its 15 FPS source rate in the Mac browser. See [traffic measurements](evidence/traffic.json).

For the separate motorway mask test, both trackers recovered the selected vehicle after the four-frame and eight-frame masks. After 15 frames of masking, Ultralytics Tracker retained its ID while ByteTrack lost its match at frame 30 and assigned a different ID on frame 31. A visual check at frame 33 confirmed ID 1 in the clean ByteTrack panel and 28 in the masked panel. Both Ultra panels showed ID 1. These are results for one selected vehicle. See [motorway summary](evidence/motorway.csv) and [experiment details](evidence/motorway.json).

The new integration test uploads the motorway MP4, verifies preview detections, checks all 180 returned indices and vehicle box bounds, verifies tracking continuity and rejects a truncated file. The earlier traffic interface also passed a short webcam check with no recording. A separate sample recording decoded to 163 H.264 frames at 1280 × 720. This recording covers part of the run.

## Mac performance

OpenCV window throughput, 300 measured frames after 30 warm-up frames per combination. The timer includes decoding, tracking, drawing and display with a 1 ms window event wait. Each number represents one run. Browser playback follows the source rate and incurs extra transfer costs. See [raw results](benchmark.json).

| Detector | Tracker | Apple MPS FPS | CPU FPS |
|---|---|---:|---:|
| YOLO26n | Ultralytics | 31.33 | 34.13 |
| YOLO26n | ByteTrack | 32.19 | 35.06 |
| YOLO26s | Ultralytics | 16.95 | 22.85 |
| YOLO26s | ByteTrack | 25.43 | 23.35 |

Nano was used for the main experiment for speed. On a separate 30-frame excerpt Nano with Ultralytics returned no tracked person in one frame on each device. All other configurations returned at least one person in every frame. This is a presence check, not a labeled detector accuracy comparison. The default MPS configuration reproduces the saved trials. CPU was faster for Nano in this run.

**Verification** — All 17 automated tests passed on the Mac. These cover masking, uncertain observations, recovery, ID reassignment, incomplete inputs, decoded replay lengths and mask alignment, simulated camera input, tracker resets, MP4 import and HTTP range requests. A native OpenCV webcam check processed 77 frames without storing footage. The browser was tested with a video file, including a complete trial batch and four-panel playback. The extra download test checks the ZIP and every individual data and video export against the original bytes.

## Browser acceptance checks on the Mac

| Check | Observed result |
|---|---|
| Browser camera | Live tracker advanced to frame 185. Restarted and stopped successfully after the cleanup changes. Camera footage was never recorded. |
| Sample recording | Manual finish and automatic stop both produced recordings. The downloaded Courtyard recording decoded into 41 H.264 frames at 768 × 576 over 4.05 seconds. Two inspected frames showed moving objects, IDs and confidence labels. |
| Custom mask | Drew a rectangle by dragging, then clicked opposite corners in reverse order. Verified the mask on frame 15 and confirmed Escape discarded an unfinished replacement. |
| Manual experiment | Re-marked the Walkway target and ran both trackers with the custom rectangle across all three durations. The resulting report contained six comparisons. |
| Downloads | Browser-saved CSV, experiment settings, frame data and replay MP4 matched their originals byte for byte. The full ZIP passed integrity checks and all seven extracted entries matched their originals. |

These browser checks used the Mac's in-app browser. Camera permission and recording codecs may differ in other browsers.

## Dashboard redesign checks

The Mac browser showed car #1 in the Motorway preview. Selecting its thumbnail and starting playback isolated that car. Pause at frame 6 and Resume preserved the selection through frame 84. A four-second sample recording showed the selected label and a 642 KB download link. A custom rectangle covered the target at frame 15. The saved ByteTrack 1000 ms result reported its first difference at frame 30. We checked the layout at 375, 709 and 1366 pixels wide. The physical webcam checks above were from earlier builds.

## Object photos and label stability

The photo update passed 18 Python tests and six JavaScript tests. A local upload test compared every PNG returned for the detections on motorway frame 5 at size 768 against the corresponding source rectangles. It also checked rejection of invalid frames, invalid dimensions and unsupported resolution.

Two browser downloads matched independent sequential decodes pixel for pixel. The motorway truck on frame 5 was 109 × 148 pixels. The overhead car on frame 85 was 191 × 237 pixels. The browser also showed a pedestrian crop on Courtyard frame 5. After the white car left the overhead frame, the gallery retained its photo from frame 82. Switching clips cleared it.

A short diagnostic used YOLO26s and ByteTrack on MPS at size 768. Over the first 130 overhead frames the raw tracked class changed 10 times for ID 4. With the eight-observation filter it showed Checking for 11 tracked observations and then displayed car with no subsequent class changes. In the first 100 motorway frames, raw labels changed 18 times within IDs. Displayed labels changed once, excluding 35 tracked observations marked Checking. These are stability observations on selected clips. They cannot establish accuracy. Incorrect classes can persist and ID switches can cause overcounts.

## Video picker

The updated suite passed 19 Python tests and six JavaScript tests. The library tests covered readable filenames, duplicate imports, same-name files with different content, reloads and thumbnail delivery. The Mac browser opened a busy traffic clip, loaded the Walkway preset in the lab and showed only one entry after reimporting an existing overhead recording.

## Library editing and restart checks

All 21 Python tests and six JavaScript tests passed. Tests included protected demos, duplicate names and copies, failed metadata writes, damaged uploads and loading the library from disk after edits.

On the Mac, a temporary copy of Courtyard was renamed in the browser. The app rejected a conflicting name and saved a unique one. After restarting the server and reloading the page, the renamed upload played and tracked successfully. Cancelling deletion kept it. Confirming deletion while the clip was paused switched the player to Motorway. The deleted clip stayed absent across another restart. Both earlier traffic uploads still opened, their checksums were unchanged, and the saved replay results remained available.

## Processor selection

The processor update passed 26 Python tests and six JavaScript tests. The Mac browser reported Apple GPU (MPS) for an automatic preview and live tracking, CPU for a manually selected preview, and MPS when switched back to Auto. A test with CPU as the only available processor ran real YOLO inference on CPU. Device selection was also tested with simulated CUDA, MPS, CPU-only and GPU initialization failure cases. No physical NVIDIA GPU or remote deployment was tested.

## Whole-body tracking and gesture tests

The final suite passed 28 Python and 11 JavaScript tests on the Mac. A temporary MP4 import exercised preview and sequential frames over HTTP, including changing wrist coordinates for at least two tracker IDs. The webcam adapter was tested with a known pedestrian frame, with pose enabled and disabled. A separate three-second physical camera diagnostic processed 33 frames after warm-up and saved no footage. This diagnostic only counts processed frames. Hand landmark checks used a close-up person in the packaged Ultralytics bus image. Raised-hand and waving rules used synthetic joint sequences. No live gesture accuracy score was measured.

The browser showed three skeletons in the Courtyard preview. It processed all 50 source frames with 4,474 available landmarks across the clip in evidence/courtyard-motion.json. All exported coordinates were checked against image bounds. The recorded portion in Occluvane-pose.mp4 decoded to 41 video frames. Its companion evidence/recorded-motion.json contains 42 timestamped samples with 3,925 available landmarks. The recording is shorter than the source analysis because the recording starts after tracking begins.

On one Courtyard frame with three skeletons, median OpenCV pose time across seven runs dropped from 270 ms with one thread to 62 ms with four. The browser displayed 8.9 FPS at frame 14 with four skeletons in one run. Performance depends on the number of people, hardware and detector. These measurements do not establish tracking or gesture accuracy.

## Viva notes

- **What did we build?** A paired experiment that changes one visual condition, replays both tracking pipelines together and measures when a selected ID returns.
- **Why use two trackers?** ByteTrack associates detections using motion and scores. The Ultralytics Tracker also uses appearance cues. The same input lets us compare their behavior, although the experiment cannot isolate the effect of a single algorithm component.
- **Why three frames?** A single matching frame can be accidental. Three frames are a project-specific stability threshold. At 10 FPS, the third confirmation arrives 200 ms after the first match.
- **What would improve this?** More independent scenes, denser ground truth, measured mask coverage, repeated benchmark runs and standard multi-object tracking metrics.

## Browser deployment checks

### Responsive layout

The [local browser fixture](browser/mobile.html) passed 195 layout checks in Chrome on macOS. It checked 13 interface states at 15 viewport sizes from 320 × 568 to 1440 × 900, including 568 × 320 and 844 × 390 landscape layouts. The checks measured page width, control bounds and content overflow. The run also exercised recording on Motorway, photo viewing, the Courtyard skeleton, canceling mask edits, stepping through a replay, camera selection with the sensor off and the in-page full-screen viewer.

These measurements cover simulated screen sizes. Physical touch gestures, camera switching and browser-specific behavior on iOS and Android still need device testing.

### Tracking and exports

The source suite passed 28 Python tests and 15 JavaScript tests, including four browser-specific tests for tensor decoding, ID association and mask scoring. The static build on the Mac recognized cars and trucks on Motorway and rendered three skeletons in the first Courtyard frame. An MP4 import of that clip also rendered three skeletons. Both the Motorway and Courtyard browser trials completed. The Motorway ZIP passed an integrity check and contained three MP4s, a CSV, settings, tracks and an HTML report. All eight track sequences contained 180 frames. These checks exercise browser functionality. The ByteTrack and Ultralytics measurements above belong to the Python edition.

### Video import checks

The Mac test run passed 39 Python and 15 JavaScript tests. The local browser integration page imported 12-frame, 480 × 270 Motorway excerpts in MP4, MOV, M4V (MPEG-4 Part 2), WebM, AVI, MPG, MKV, WMV, TS, FLV and 3GP. Each showed detections and decoded the final frame. WebM also exercised playback and repeat import. Invalid data and a multi-file drop produced warnings. The tests simulated browser drop and file selection events with real media.

An additional HEVC MOV was read by the Python importer and separately converted to a 12-frame H.264 MP4 by the WebAssembly converter in Node.js. The separate native file chooser check for HEVC timed out. Codec, memory and device differences can still affect compatibility.

### Longer videos

- The updated suite passed 44 Python and 15 JavaScript tests. A unique white final frame verified that 600-, 601-, 750- and 1,800-frame videos survived import and library reload without truncation.
- The local browser build passed all 11 import formats with generated Motorway clips. It checked timeline length and final-frame access for 600-frame MOV, 601-frame MPEG-4, 720-frame WebM and 1,800-frame MP4. It tracked from frame 598 through at least frame 604 on WebM.
- On the Mac, a 645-frame MPEG-4 MOV ran through both trackers on Apple MPS with a 250 ms mask starting at frame 604. The four track sequences and the exported replay each contained 645 frames.
- The Mac HTTP endpoint accepted a 90,615,581-byte MP4 containing 3,600 frames. The last frame was readable after reloading the library. These are functional checks on generated samples. Processing time and available memory depend on the device.

### Mobile preview regression checks

All four lossless sample images matched their decoded first frames pixel for pixel. At 390 × 844, the browser showed four Motorway detections and opened a photo before requesting the MP4. The test then delayed a second preview, started tracking and rejected the older preview. Tracking continued without a warning and the recording reached at least frame 10.

The Mac run passed 195 layout checks across 15 viewport sizes, 11 import cases, 19 JavaScript tests and 44 Python tests. The media tests cover missing events, delayed seeks, muted playback and distinct timeout, network and decode errors. These checks used a desktop browser and simulated event timing. Physical iPhone testing remains unverified.

On the deployed site at 390 × 844, the default Motorway preview displayed four detections before Start. Playback reached frame 179 of the 180-frame video with no alert visible at completion.
