"""Generate a one-minute walkthrough from the measured scenes, including slow replays."""

import json
import subprocess
import cv2
import numpy as np
from engine import ROOT, annotate


def demo():
    run = ROOT / "runs/scene20"
    data = json.loads((run / "tracks.json").read_text())
    scores = json.loads((run / "experiment.json").read_text())["results"]
    byte = next(
        x["masked"] for x in scores if x["duration"] == 1000 and x["tracker"] == "Byte"
    )
    after = next((n for n in byte["observations"] if isinstance(n, int)), "?")
    steps = [
        (
            "Which object keeps its ID?",
            "Follow the person walking left in the foreground.",
            "source",
        ),
        (
            "One second out of view",
            "A temporary mask covers the target from frames 15 to 24.",
            "mask",
        ),
        (
            "Ultralytics Tracker",
            "Clean on the left. Masked on the right. Compare the original ID.",
            "ultra",
        ),
        (
            "ByteTrack",
            f"Masked target moves from ID {byte['before']} to ID {after}. Check the clean view.",
            "byte",
        ),
        (
            "The same test at a different location",
            "The Turn excerpt shows recovery with both trackers.",
            "turn",
        ),
        (
            "Scene choice matters",
            "One recording, three excerpts. Results are local observations.",
            "summary",
        ),
    ]
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x800",
        "-r",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(ROOT / "Occluvane-demo.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for n, (title, line, mode) in enumerate(steps):
            cap = cv2.VideoCapture(
                str(
                    ROOT / "samples/scene20.mp4"
                    if mode == "source"
                    else ROOT / "runs/scene40/1000.mp4"
                    if mode == "turn"
                    else run / "1000.mp4"
                )
            )
            for i in range(50):
                ok, f = cap.read()
                if not ok:
                    raise RuntimeError("Missing input")
                view = np.full((800, 1280, 3), (34, 32, 17), np.uint8)

                def text(s, x, y, size=0.75, col=(215, 247, 242), weight=1):
                    cv2.putText(view, s, (x, y), 0, size, col, weight, cv2.LINE_AA)

                mint = (186, 245, 102)
                text(
                    f"OCCLUVANE     /     {n + 1:02}    +    06", 52, 48, 0.62, mint, 2
                )
                text(title, 50, 104, 1.23, weight=2)
                text(line, 52, 146, 0.8)
                if mode == "summary":
                    text(
                        "ORIGINAL ID RECOVERED AFTER MASK REMOVAL", 60, 230, 0.68, mint
                    )
                    for j, scene in enumerate(["scene20", "scene40", "scene0"]):
                        result = json.loads(
                            (ROOT / "runs" / scene / "experiment.json").read_text()
                        )
                        text(result["config"]["name"], 60, 320 + 94 * j, 1)
                        for k, tr in enumerate(["Ultra", "Byte"]):
                            total = sum(
                                row["masked"]["status"] == "recovered"
                                for row in result["results"]
                                if row["tracker"] == tr
                            )
                            text(
                                f"{tr}    {total} / 3",
                                490 + k * 350,
                                320 + 94 * j,
                                1,
                                mint,
                                2,
                            )
                    text(
                        "Duration settings: 250, 500 and 1000 ms. Source: OpenCV vtest.avi.",
                        60,
                        625,
                    )
                    text(
                        "Estimates use interpolated points. Review crowded scenes manually.",
                        60,
                        670,
                    )
                else:
                    if mode == "source":
                        f = annotate(f, data["Ultra-0"][i])
                    if mode == "mask":
                        f = f[:540, 720:]
                    if mode == "ultra":
                        f = f[:540]
                    if mode == "byte":
                        f = f[540:]
                    h, w = f.shape[:2]
                    scale = min(1180 / w, 562 / h)
                    a = cv2.resize(f, (int(scale * w), int(scale * h)))
                    h, w = a.shape[:2]
                    x, y = (1280 - w) // 2, 455 - h // 2
                    view[y : y + h, x : x + w] = a
                    text("0.5x   /   F%03d" % i, 52, 771, 0.6, mint)
                cv2.line(
                    view, (0, 796), (int(1280 * (n * 50 + i + 1) / 300), 796), mint, 6
                )
                p.stdin.write(view.tobytes() * 2)
            cap.release()
    if p.returncode:
        raise RuntimeError("Video export failed")


if __name__ == "__main__":
    demo()
