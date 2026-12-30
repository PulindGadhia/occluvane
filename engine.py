"""Occluvane • frame-level inference and paired occlusion experiments."""

import csv
import hashlib
import html
import json
import os
import platform
import subprocess
import time
from functools import cache
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ.update(
    YOLO_CONFIG_DIR=str(ROOT / ".config"), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false"
)
TRACKERS = {"Ultra": "ultralytics-tracker", "Byte": "bytetrack"}
DURATIONS = [250, 500, 1000]
# Manually marked centers at pre-mask, 0.5, 1 and 2 seconds. Times use zero-based frame indices.
SCENES = {
    "scene0": (
        "Courtyard",
        [300, 160, 390, 305],
        [[353, 243], [378, 233], [390, 227], [395, 216]],
    ),
    "scene20": (
        "Walkway",
        [530, 262, 710, 435],
        [[656, 355], [602, 350], [556, 338], [488, 308]],
    ),
    "scene40": (
        "Turn",
        [275, 180, 348, 310],
        [[310, 249], [310, 250], [308, 250], [310, 250]],
    ),
}


def preset(key):
    name, rect, pts = SCENES[key]
    return dict(
        source=key,
        name=name,
        start=15,
        rect=[v / (768 if i % 2 == 0 else 576) for i, v in enumerate(rect)],
        anchors={
            str(f): [x / 768, y / 576] for f, (x, y) in zip([14, 20, 25, 35], pts)
        },
        model="n",
        durations=DURATIONS,
    )


def info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        w, h, fps, count = [cap.get(p) for p in (3, 4, 5, 7)]
        if not cap.isOpened() or min(w, h, fps, count) <= 0:
            raise ValueError(
                "Cannot read this video. Choose a constant-frame-rate MP4."
            )
        return dict(width=int(w), height=int(h), fps=fps, count=int(count))
    finally:
        cap.release()


def frame_at(path, index):
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(1, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Frame unavailable")
        return frame
    finally:
        cap.release()


def probe_devices(torch):
    """Try a small computation on each backend before offering it to clients."""
    devices = []
    for name, backend in (
        ("cuda:0", getattr(torch, "cuda", None)),
        ("mps", getattr(torch.backends, "mps", None)),
    ):
        try:
            if backend is not None and backend.is_available():
                # Synchronize with the device to catch initialization failures.
                if torch.ones(1, device=name).sum().item() == 1:
                    devices.append(name)
        except (RuntimeError, OSError, AssertionError) as exc:
            print(f"Skipping {name} on this server: {exc}", flush=True)
    return (*devices, "cpu")


@cache
def available_devices():
    import torch

    return probe_devices(torch)


def device_name(requested="auto"):
    devices = available_devices()
    if requested == "auto":
        return devices[0]
    if requested not in devices:
        raise ValueError("Processor unavailable on this server. Select Auto or CPU.")
    return requested


class Tracker:
    def __init__(self, model, tracker, device, size=512):
        from ultralytics import YOLO

        if model not in ("n", "s"):
            raise ValueError("Invalid model")
        if size not in (512, 768):
            raise ValueError("Choose a resolution of 512 or 768.")
        self.device = device_name(device)
        self.size = int(size)
        self.net = YOLO(str(ROOT / f"yolo26{model}.pt"))
        self.config = TRACKERS[tracker] + ".yaml"

    def __call__(self, frame):
        r = self.net.track(
            frame,
            persist=True,
            tracker=self.config,
            imgsz=self.size,
            device=self.device,
            verbose=False,
            conf=0.1,
        )[0]
        # The predictor reports the actual model device after initialization.
        selected = self.net.predictor.device
        self.device = str(selected) if selected.type == "cuda" else selected.type
        rows = []
        for row in r.boxes.data.cpu().tolist():
            rows.append(
                dict(
                    box=[round(x, 1) for x in row[:4]],
                    id=int(row[4]) if len(row) == 7 else None,
                    confidence=round(row[-2], 3),
                    label=r.names[int(row[-1])],
                )
            )
        return rows


def mask(frame, i, start, length, rect):
    if not start <= i < start + length:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    x, y, r, b = np.rint(np.array(rect) * [w, h, w, h]).astype(int)
    out[y:b, x:r] = 120
    return out


def annotate(frame, rows):
    out = frame.copy()
    for obj in rows:
        x, y, r, b = map(int, obj["box"])
        color = (177, 248, 91) if obj["id"] is not None else (100, 198, 255)
        tag = f"{obj['label']} #{obj['id'] or '?'} {obj['confidence']:.0%}"
        cv2.rectangle(out, (x, y), (r, b), color, 2)
        y = max(y, 20)
        length = cv2.getTextSize(tag, 0, 0.45, 1)[0][0] + 9
        x = max(0, min(x, out.shape[1] - length))
        cv2.rectangle(out, (x, y - 19), (x + length, y), color, -1)
        cv2.putText(out, tag, (x + 4, y - 5), 0, 0.45, (32, 30, 13), 1, cv2.LINE_AA)
    return out


def observation(rows, point):
    x, y = point
    hits = [
        r
        for r in rows
        if r["box"][0] <= x <= r["box"][2] and r["box"][1] <= y <= r["box"][3]
    ]
    if len(hits) > 1:
        return "ambiguous"
    return hits[0]["id"] if hits else None


def score(tracks, pts, start, end, fps):
    old = observation(tracks[start - 1], pts[start - 1])
    window = range(end, end + round(fps))
    ids = [observation(tracks[i], pts[i]) for i in window]
    wrong = [
        i
        for i, t in zip(window, ids)
        if t != "ambiguous" and t != old and any(r["id"] == old for r in tracks[i])
    ]
    found = next((k for k in range(len(ids) - 2) if ids[k : k + 3] == [old] * 3), None)
    status = (
        "unscorable"
        if not isinstance(old, int)
        else "recovered"
        if found is not None
        else "ambiguous"
        if "ambiguous" in ids
        else "changed"
        if any(v is not None and v != old for v in ids)
        else "unstable"
        if any(ids)
        else "missing"
    )
    if status != "recovered":
        found = None
    return dict(
        before=old,
        status=status,
        ms=None if found is None else round(1000 * found / fps),
        frame=None if found is None else end + found,
        suspect_frames=wrong if isinstance(old, int) else [],
        observations=ids,
    )


def positions(cfg):
    anchors = sorted((int(i), p) for i, p in cfg["anchors"].items())
    t, xy = zip(*anchors)
    return np.stack(
        [
            np.interp(np.arange(cfg["count"]), t, axis) * dim
            for axis, dim in zip(zip(*xy), [cfg["width"], cfg["height"]])
        ],
        axis=1,
    )


def render(src, dest, cfg, tracks, ms):
    w, h = cfg["width"], cfg["height"]
    scale = min(1, 720 / w, 540 / h)
    w, h = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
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
        f"{2 * w}x{2 * h}",
        "-r",
        str(cfg["fps"]),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    cap = cv2.VideoCapture(str(src))
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for i in range(cfg["count"]):
                ok, f = cap.read()
                if not ok:
                    raise ValueError("Incomplete replay")
                m = mask(f, i, cfg["start"], cfg["lengths"][ms], cfg["rect"])
                panels = []
                for tr in TRACKERS:
                    for duration, image in [(0, f), (ms, m)]:
                        a = cv2.resize(
                            annotate(image, tracks[f"{tr}-{duration}"][i]), (w, h)
                        )
                        cv2.rectangle(a, (0, 0), (w, 29), (31, 31, 23), -1)
                        label = (
                            f"{tr}  /  "
                            + (f"{ms} ms" if duration else "Clean")
                            + f"    F{i:04}"
                        )
                        cv2.putText(
                            a, label, (9, 20), 0, 0.53, (184, 250, 131), 1, cv2.LINE_AA
                        )
                        panels.append(a)
                enc.stdin.write(
                    np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]).tobytes()
                )
        if enc.returncode:
            raise RuntimeError("FFmpeg failed")
    finally:
        cap.release()


def experiment(src, out, params, progress=lambda s: None):
    cfg = {**params, **info(src)}
    start = cfg["start"]
    fps = cfg["fps"]
    durations = cfg["durations"]
    if not durations or any(d not in DURATIONS for d in durations):
        raise ValueError("Pick a duration")
    lengths = {d: int(fps * d / 1000 + 0.5) for d in durations}
    end = start + max(lengths.values()) + round(fps)
    if fps < 3:
        raise ValueError("The lab needs a video with at least 3 frames per second.")
    if start < 1 or end > cfg["count"]:
        raise ValueError("Leave a full second of recovery after the mask.")
    x, y, r, b = cfg["rect"]
    if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
        raise ValueError("Draw a nonempty mask inside the image")
    if str(start - 1) not in cfg["anchors"] or max(map(int, cfg["anchors"])) < end - 1:
        raise ValueError("Mark the target before and after the experiment.")
    cfg["device"] = device_name(cfg.get("device", "auto"))
    out.mkdir(parents=True, exist_ok=False)
    with src.open("rb") as video:
        source_digest = hashlib.file_digest(video, "sha256").hexdigest()
    cfg.update(
        lengths=lengths,
        python=platform.python_version(),
        imgsz=512,
        conf=0.1,
        sha256=source_digest,
        trackers=TRACKERS,
        versions={
            k: version(k)
            for k in ["torch", "numpy", "ultralytics", "opencv-python", "lap"]
        },
    )
    cfg["weights_sha256"] = hashlib.sha256(
        (ROOT / f"yolo26{cfg['model']}.pt").read_bytes()
    ).hexdigest()
    pts = positions(cfg)
    tracks = {}
    for tr in TRACKERS:
        for d in [0] + durations:
            progress(f"{tr} • {str(d) + ' ms' if d else 'clean'}")
            tracker = Tracker(cfg["model"], tr, cfg["device"])
            data = []
            cap = cv2.VideoCapture(str(src))
            try:
                for i in range(cfg["count"]):
                    ok, f = cap.read()
                    if not ok:
                        raise ValueError(f"Decode stopped at frame {i}")
                    data.append(
                        tracker(mask(f, i, start, lengths.get(d, 0), cfg["rect"]))
                    )
                    if (i + 1) % 100 == 0:
                        progress(f"{tr} • {d} ms • {i + 1} / {cfg['count']}")
            finally:
                cap.release()
            tracks[f"{tr}-{d}"] = data
    results = []
    for d in durations:
        progress(f"Encoding {d} ms replay")
        render(src, out / f"{d}.mp4", cfg, tracks, d)
        for tr in TRACKERS:
            a, b = [
                score(tracks[f"{tr}-{n}"], pts, start, start + lengths[d], fps)
                for n in [0, d]
            ]
            diff = next(
                (
                    start + lengths[d] + i
                    for i, (u, v) in enumerate(
                        zip(a["observations"], b["observations"])
                    )
                    if isinstance(a["before"], int)
                    and isinstance(b["before"], int)
                    and (u == a["before"]) != (v == b["before"])
                ),
                None,
            )
            results.append(
                dict(tracker=tr, duration=d, clean=a, masked=b, divergence=diff)
            )
    (out / "tracks.json").write_text(json.dumps(tracks))
    report(out, cfg, results)


def report(out, cfg, results):
    rows = []
    limits = {int(d): n for d, n in cfg["lengths"].items()}
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "tracker",
                "mask_ms",
                "frames",
                "actual_ms",
                "clean",
                "clean_ms",
                "masked",
                "masked_ms",
                "divergence_frame",
                "suspect_frames",
            ]
        )
        for r in results:
            a, b = r["clean"], r["masked"]
            d = r["duration"]
            writer.writerow(
                [
                    r["tracker"],
                    d,
                    limits[d],
                    round(limits[d] * 1000 / cfg["fps"]),
                    a["status"],
                    a["ms"],
                    b["status"],
                    b["ms"],
                    r["divergence"],
                    b["suspect_frames"],
                ]
            )

            def label(v):
                return v["status"] + (f" · {v['ms']} ms" if v["ms"] is not None else "")

            frame = r["divergence"] if r["divergence"] is not None else cfg["start"]
            rows.append(
                f"""<tr><td>{r["tracker"]}<td>{d} ms ({limits[d]} frames)<td>{label(a)}<td>{label(b)}<td>{b["suspect_frames"]}<td><a href="{d}.mp4#t={frame / cfg["fps"]}">Frame {frame}</a></tr>"""
            )
    (
        out / "report.html"
    ).write_text(f"""<!doctype html><meta charset="utf-8"><title>Occluvane | Study</title>
    <style>body{{max-width:990px;margin:6% auto;font:16px/1.6 system-ui;color:#133b36;background:#f3f6f4}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #bdd0c4}}a{{color:#076e62}}video{{width:100%}}</style>
    <b>OCCLUVANE / EXPERIMENT</b><h1>{html.escape(cfg["name"])} · ID recovery</h1>
    YOLO26{cfg["model"]} · {cfg["device"]} · {cfg["fps"]:.2f} FPS source · {cfg["count"]} frames · Mask starts at frame {cfg["start"]}
    <p>Estimates use interpolated target centers. Check any suspected ID reassignment visually. Recovery starts at the first of three matching frames after removal. Replay links open at the first disagreement or mask start.</p>
    <table><tr><th>Tracker<th>Mask<th>Clean<th>Masked<th>Check frames<th>Replay</tr>{"".join(rows)}</table>
    <p><a href="summary.csv">CSV</a> · <a href="experiment.json">Settings & scores</a> · <a href="tracks.json">Frame data</a></p>
    <video controls src="{results[0]["duration"]}.mp4"></video>""")
    temp = out / "experiment.tmp"
    temp.write_text(json.dumps(dict(config=cfg, results=results), indent=2))
    temp.replace(out / "experiment.json")


if __name__ == "__main__":
    for key in SCENES:
        dest = ROOT / "runs" / key
        if (dest / "experiment.json").exists():
            continue
        if dest.exists():
            dest = dest.with_name(key + "-" + str(int(time.time())))
        experiment(
            ROOT / "samples" / f"{key}.mp4",
            dest,
            {**preset(key), "device": device_name()},
            print,
        )
