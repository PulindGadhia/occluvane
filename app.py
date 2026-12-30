"""Loopback-only studio. A single inference slot protects tracker state between trials."""

import base64
import hashlib
import json
import mimetypes
import re
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np

from engine import (
    ROOT,
    SCENES,
    Tracker,
    available_devices,
    device_name,
    experiment,
    frame_at,
    info,
    preset,
)
from pose import add_poses

RUNS = ROOT / "runs"
SAMPLES = ROOT / "samples"
PORT = 8765
slot = threading.Lock()
job = {}
live = {}
catalog = {}
import_lock = threading.Lock()
MAX_VIDEO_BYTES = 256 * 1024**2
MAX_VIDEO_PIXELS = 3840 * 2160
VIDEO_SUFFIX = re.compile(
    r"\.(mp4|mpeg-?4|mp4v|m4v|mov|qt|webm|mkv|avi|mpg|mpeg|mpe|ts|mts|m2ts|"
    r"3gp|3g2|wmv|asf|flv|f4v|ogv|ogg|vob|mxf|divx|m2v|h264|hevc)$",
    re.IGNORECASE,
)


def source(key):
    if key not in catalog:
        raise ValueError("Choose a clip")
    return SAMPLES / f"{key}.mp4"


def display_name(filename):
    # Use the filename strictly as a label. The storage path is always generated.
    name = filename.replace("\\", "/").split("/")[-1]
    name = VIDEO_SUFFIX.sub("", name)
    name = "".join(c for c in name if c.isprintable())
    return " ".join(name.split())[:85].strip() or "Imported video"


def unique_name(label):
    taken = {"webcam"} | {v["name"].casefold() for v in catalog.values()}
    value = label
    i = 2
    while value.casefold() in taken:
        suffix = f" ({i})"
        value = label[: 85 - len(suffix)] + suffix
        i += 1
    return value


def find_upload(digest):
    return next(
        (
            v
            for v in list(catalog.values())
            if digest in (v.get("digest"), v.get("original_digest"))
        ),
        None,
    )


def prepare_video(raw, destination):
    """Probe actual streams. Only the temporary input descriptor is readable by FFmpeg."""
    if not raw or len(raw) > MAX_VIDEO_BYTES:
        raise ValueError("Choose a nonempty video up to 256 MB.")
    # No URLs, image sequences or external playlist references.
    options = [
        "-v",
        "error",
        "-protocol_whitelist",
        "fd",
        "-format_whitelist",
        (
            "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,mpegvideo,"
            "m4v,asf,flv,ogg,mxf,h264,hevc,dv,rm,nut,wtv,yuv4mpegpipe"
        ),
    ]
    try:
        with tempfile.TemporaryFile() as video:
            video.write(raw)
            video.seek(0)
            probe = subprocess.run(
                [
                    "ffprobe",
                    *options,
                    "-select_streams",
                    "V:0",
                    "-show_entries",
                    "stream=width,height,nb_frames,codec_name:format=format_name",
                    "-of",
                    "json",
                    "fd:",
                ],
                stdin=video,
                capture_output=True,
                timeout=20,
                check=True,
            )
            data = json.loads(probe.stdout)
            stream = data["streams"][0]
            pixels = stream["width"] * stream["height"]
            if pixels <= 0:
                raise ValueError("No readable video track found.")
            if pixels > MAX_VIDEO_PIXELS:
                raise ValueError(
                    "Video resolution exceeds 4K. Use 3840 × 2160 or lower."
                )
            if (
                data["format"]["format_name"].startswith("mov,")
                and stream["codec_name"] == "h264"
                and stream.get("nb_frames")
            ):
                destination.write_bytes(raw)
                return
            video.seek(0)
            # Decode through EOF, including streams without an indexed frame count.
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-xerror",
                    *options,
                    "-i",
                    "fd:",
                    "-map",
                    "0:V:0",
                    "-an",
                    "-map_metadata",
                    "-1",
                    "-fps_mode",
                    "passthrough",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "17",
                    "-fs",
                    str(MAX_VIDEO_BYTES),
                    str(destination),
                ],
                stdin=video,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=900,
                check=True,
            )
            if destination.stat().st_size >= MAX_VIDEO_BYTES:
                raise ValueError(
                    "Converted video reached 256 MB. Try a smaller H.264 MP4."
                )
    except FileNotFoundError as exc:
        raise ValueError("Install FFmpeg and ffprobe to import videos.") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Video conversion timed out. Try a shorter clip.") from exc
    except (subprocess.CalledProcessError, IndexError, KeyError) as exc:
        raise ValueError(
            "No readable video track. Try an unprotected H.264 MP4."
        ) from exc


def import_video(raw, filename):
    digest = hashlib.sha256(raw).hexdigest()
    with import_lock:
        match = find_upload(digest)
        if match:
            return match
        key = "clip" + uuid.uuid4().hex
        path = SAMPLES / f"{key}.mp4"
        name = unique_name(display_name(filename))
        try:
            prepare_video(raw, path)
            meta = info(path)
            if meta["width"] * meta["height"] > MAX_VIDEO_PIXELS:
                raise ValueError(
                    "Video resolution exceeds 4K. Use 3840 × 2160 or lower."
                )
            frame_at(path, 0)
            frame_at(path, meta["count"] - 1)
            with path.open("rb") as video:
                stored = hashlib.file_digest(video, "sha256").hexdigest()
            match = find_upload(stored)
            if match:
                path.unlink()
                return match
            save_label(path, name, digest)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        catalog[key] = dict(
            source=key, name=name, digest=stored, original_digest=digest, **meta
        )
        return catalog[key]


def public_source(item):
    return {
        key: value
        for key, value in item.items()
        if key not in {"digest", "original_digest", "duplicates"}
    }


def uploaded(key):
    item = catalog.get(key) if isinstance(key, str) else None
    if not item or not item.get("digest") or not key.startswith("clip"):
        raise ValueError("Choose an uploaded video in My videos.")
    return item


def save_label(path, name, original_digest):
    # Replace atomically so a restart never reads partially written JSON.
    with tempfile.NamedTemporaryFile(dir=SAMPLES, mode="w", delete=False) as temp:
        json.dump({"name": name, "original_digest": original_digest}, temp)
    try:
        Path(temp.name).replace(path.with_suffix(".json"))
    finally:
        Path(temp.name).unlink(missing_ok=True)


def rename_upload(key, name):
    with import_lock:
        item = uploaded(key)
        if (
            not isinstance(name, str)
            or "/" in name
            or "\\" in name
            or not name.isprintable()
        ):
            raise ValueError("Choose a name without slashes or control characters.")
        name = VIDEO_SUFFIX.sub("", " ".join(name.split())).strip()
        if not name or name in {".", ".."} or len(name) > 85:
            raise ValueError("Enter a video name between 1 and 85 characters.")
        if name.casefold() == "webcam" or any(
            k != key and v["name"].casefold() == name.casefold()
            for k, v in catalog.items()
        ):
            raise ValueError("That name is in use. Choose a different one.")
        save_label(source(key), name, item["original_digest"])
        item["name"] = name
        return public_source(item)


def delete_upload(key):
    # A study owns the inference slot until all video passes finish.
    with import_lock:
        item = uploaded(key)
        if job.get("status") == "running" or not slot.acquire(timeout=5):
            raise ValueError("Wait for the current analysis to finish before deleting.")
        try:
            if live.get("source") == key:
                clear_live()
            paths = [source(key), *item.get("duplicates", [])]
            for path in paths:
                with path.open("rb") as video:
                    if (
                        hashlib.file_digest(video, "sha256").hexdigest()
                        != item["digest"]
                    ):
                        raise ValueError(
                            "The file changed on disk. Restart the studio before deleting."
                        )
            # Move all managed copies out of the catalog together. On an I/O
            # failure, restore the files already moved before propagating it.
            with tempfile.TemporaryDirectory(
                dir=SAMPLES, prefix=".deleting-"
            ) as folder:
                staged = []
                try:
                    for video in reversed(paths):
                        for original in (video, video.with_suffix(".json")):
                            if original.suffix == ".json" and not original.exists():
                                continue
                            dest = Path(folder) / original.name
                            original.rename(dest)
                            staged.append((dest, original))
                except OSError:
                    for dest, original in reversed(staged):
                        dest.rename(original)
                    raise
                del catalog[key]
            return {"deleted": key}
        finally:
            slot.release()


def load_catalog():
    catalog.clear()
    motorway = SAMPLES / "highway.mp4"
    if motorway.exists():
        catalog["highway"] = dict(
            source="highway",
            name="Motorway",
            **info(motorway),
            start=15,
            rect=[0.598, 0.405, 0.74, 0.604],
            anchors={
                str(i): [x / 480, y / 270]
                for i, x, y in [
                    (14, 338, 143),
                    (23, 318, 132),
                    (30, 307, 125),
                    (45, 288, 115),
                ]
            },
        )
    for key in SCENES:
        if (SAMPLES / f"{key}.mp4").exists():
            catalog[key] = {**preset(key), **info(SAMPLES / f"{key}.mp4")}
    for path in sorted(
        SAMPLES.glob("clip*.mp4"), key=lambda f: (f.stat().st_mtime_ns, f.name)
    ):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            with path.open("rb") as video:
                digest = hashlib.file_digest(video, "sha256").hexdigest()
            existing = find_upload(digest)
            if existing:
                existing.setdefault("duplicates", []).append(path)
                continue
            meta = info(path)
        except ValueError, OSError, cv2.error:
            print(f"Skipping unreadable upload {path.name}", flush=True)
            continue
        try:
            details = json.loads(path.with_suffix(".json").read_text())
            name = display_name(details["name"])
            original_digest = details.get("original_digest", digest)
        except OSError, ValueError, KeyError, TypeError, AttributeError:
            original_digest = digest
            name = time.strftime(
                "Video · %d %b %H:%M", time.localtime(path.stat().st_mtime)
            )
        catalog[path.stem] = dict(
            source=path.stem,
            name=unique_name(name),
            digest=digest,
            original_digest=original_digest,
            **meta,
        )


def preview(p):
    """Use a short lead-in to confirm IDs. Never touch the active session."""
    if job.get("status") == "running" or not slot.acquire(timeout=6):
        raise ValueError("Finish the current experiment before previewing this clip.")
    cap = cv2.VideoCapture()
    try:
        cap.open(str(source(p["source"])))
        tracker = Tracker(
            p["model"], p["tracker"], p.get("device", "auto"), p.get("size", 512)
        )
        rows = []
        for _ in range(6):
            ok, frame = cap.read()
            if not ok:
                break
            detections = tracker(frame)
            if p.get("pose", True):
                add_poses(frame, detections)
            rows.append(detections)
        if not rows:
            raise ValueError("This clip has no decodable frames.")
        return {"frames": rows, "device": tracker.device}
    finally:
        cap.release()
        slot.release()


def clear_live():
    if "cap" in live:
        live["cap"].release()
    live.clear()


def jpeg(f):
    return base64.b64encode(
        cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
    ).decode()


def next_image(p):
    key = p["source"]
    if key != "camera":
        source(key)
    if live.get("session") != p["session"]:
        clear_live()
        tracker = Tracker(
            p["model"], p["tracker"], p.get("device", "auto"), p.get("size", 512)
        )
        if key != "camera":
            live["cap"] = cv2.VideoCapture(str(source(key)))
            live["cap"].set(1, p.get("offset", 0))
        live.update(
            session=p["session"], source=key, tracker=tracker, index=p.get("offset", 0)
        )
    if key == "camera":
        f = cv2.imdecode(np.frombuffer(base64.b64decode(p["image"]), np.uint8), 1)
        if f is None:
            raise ValueError("Camera frame unavailable")
        image = None
    else:
        ok, f = live["cap"].read()
        if not ok:
            incomplete = live["index"] < catalog[key]["count"]
            clear_live()
            if incomplete:
                raise ValueError(
                    "Video ended early. Export a constant-frame-rate H.264 MP4 and retry."
                )
            return dict(done=True)
        image = jpeg(f)
    rows = live["tracker"](f)
    if p.get("pose", True):
        add_poses(f, rows)
    live["index"] += 1
    return dict(
        rows=rows, image=image, index=live["index"], device=live["tracker"].device
    )


def start_study(p):
    src = source(p["source"])
    p = {**p, "device": device_name(p.get("device", "auto"))}
    if job.get("status") == "running" or not slot.acquire(timeout=6):
        raise ValueError("Inference is busy. Pause live tracking and try again.")
    clear_live()
    key = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    job.clear()
    job.update(status="running", stage="Preparing video", key=key)

    def work():
        try:
            params = {
                k: p[k]
                for k in (
                    "source",
                    "model",
                    "device",
                    "start",
                    "rect",
                    "anchors",
                    "durations",
                )
            }
            params["name"] = catalog[p["source"]]["name"]
            experiment(src, RUNS / key, params, lambda s: job.update(stage=s))
            job.update(status="ready")
        except Exception as exc:
            traceback.print_exc()
            job.update(status="error", stage=str(exc))
        finally:
            slot.release()

    threading.Thread(target=work, daemon=True).start()
    return dict(job)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def bundle(self, folder):
        # Stream larger experiments from temporary storage without duplicating them in RAM.
        config = json.loads((folder / "experiment.json").read_text())["config"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"Occluvane-{folder.name}.zip"
            with zipfile.ZipFile(path, "w") as archive:
                files = ["experiment.json", "summary.csv", "tracks.json", "report.html"]
                files.extend(f"{int(d)}.mp4" for d in config["durations"])
                for name in files:
                    archive.write(folder / name, name)
            self.file(path, path.name)

    def file(self, path, attachment=None):
        total = path.stat().st_size
        a, b = 0, total - 1
        span = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if span:
            a = int(span[1])
            if span[2]:
                b = min(b, int(span[2]))
            if a > b:
                return self.send_error(416)
        self.send_response(206 if span else 200)
        self.send_header(
            "Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream"
        )
        if attachment:
            self.send_header(
                "Content-Disposition", f'attachment; filename="{attachment}"'
            )
        if path.parent == ROOT / "web":
            self.send_header("Cache-Control", "no-cache")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        if span:
            self.send_header("Content-Range", f"bytes {a}-{b}/{total}")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(a)
            left = b - a + 1
            while left:
                data = f.read(min(65536, left))
                if not data:
                    break
                self.wfile.write(data)
                left -= len(data)

    def local(self):
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        url = urlsplit(self.path).path
        try:
            if url == "/":
                url = "/index.html"
            if url in (
                "/index.html",
                "/studio.js",
                "/photos.js",
                "/pose.js",
                "/style.css",
                "/mark.svg",
                "/interchange.svg",
            ):
                return self.file(ROOT / "web" / url[1:])
            if url == "/state":
                runs = sorted(
                    RUNS.glob("*/experiment.json"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                return self.send_data(
                    dict(
                        sources={
                            k: public_source(v) for k, v in catalog.copy().items()
                        },
                        device=device_name(),
                        devices=available_devices(),
                        runs=[p.parent.name for p in runs],
                        job=job,
                    )
                )
            if url == "/job":
                return self.send_data(dict(job))
            download = re.fullmatch(
                r"/download/([a-zA-Z0-9_-]+)/(bundle\.zip|summary\.csv|tracks\.json|experiment\.json|[0-9]+\.mp4)",
                url,
            )
            if download:
                key, name = download.groups()
                if name == "bundle.zip":
                    return self.bundle(RUNS / key)
                return self.file(RUNS / key / name, f"Occluvane-{key}-{name}")
            if re.fullmatch(
                r"/runs/[\w-]+/(?:\d+\.mp4|report\.html|tracks\.json|experiment\.json|summary\.csv)",
                url,
            ):
                return self.file(ROOT / url[1:])
            thumb = re.fullmatch(r"/thumbnail/(\w+)", url)
            if thumb:
                key = thumb[1]
                path = source(key)
                meta = catalog[key]
                frame = frame_at(path, int(meta["count"] * 0.22))
                scale = min(224 / meta["width"], 144 / meta["height"], 1)
                small = cv2.resize(
                    frame,
                    (
                        max(1, round(meta["width"] * scale)),
                        max(1, round(meta["height"] * scale)),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
                return self.send_data(
                    cv2.imencode(".jpg", small)[1].tobytes(), "image/jpeg"
                )
            photo = re.fullmatch(
                r"/photo/(\w+)/(\d{1,6})/(\d{1,5})_(\d{1,5})_(\d{1,5})_(\d{1,5})\.png",
                url,
            )
            if photo:
                key = photo[1]
                path = source(key)
                i, x, y, w, h = map(int, photo.groups()[1:])
                meta = catalog[key]
                if (
                    i >= meta["count"]
                    or min(w, h) < 1
                    or x + w > meta["width"]
                    or y + h > meta["height"]
                ):
                    return self.send_error(400)
                # Decode again from the file, avoiding the display JPEG and all overlays.
                crop = frame_at(path, i)[y : y + h, x : x + w]
                return self.send_data(
                    cv2.imencode(".png", crop)[1].tobytes(), "image/png"
                )
            if re.fullmatch(r"/frame/\w+/\d+", url):
                _, _, key, i = url.split("/")
                return self.send_data(
                    cv2.imencode(".jpg", frame_at(source(key), int(i)))[1].tobytes(),
                    "image/jpeg",
                )
            return self.send_error(404)
        except BrokenPipeError, ConnectionResetError:
            pass
        except ValueError, FileNotFoundError, KeyError:
            self.send_error(404)

    def do_POST(self):
        if not self.local() or self.headers.get("X-Occluvane") != "studio":
            return self.send_error(403)
        try:
            size = int(self.headers["Content-Length"])
            limit = MAX_VIDEO_BYTES if self.path == "/upload" else 80 * 1024**2
            if not 0 < size <= limit:
                raise ValueError(f"Choose a nonempty file up to {limit // 1024**2} MB.")
            raw = self.rfile.read(size)
            if self.path == "/upload":
                name = unquote(self.headers.get("X-Video-Name", ""))
                return self.send_data(public_source(import_video(raw, name)))
            p = json.loads(raw)
            if self.path == "/videos/rename":
                return self.send_data(rename_upload(p.get("source"), p.get("name")))
            if self.path == "/videos/delete":
                return self.send_data(delete_upload(p.get("source")))
            if self.path == "/preview":
                return self.send_data(preview(p))
            if self.path == "/run":
                return self.send_data(start_study(p))
            if self.path == "/next":
                if job.get("status") == "running" or not slot.acquire(timeout=6):
                    raise ValueError("Wait for the experiment to finish.")
                try:
                    data = next_image(p)
                finally:
                    slot.release()
                return self.send_data(data)
            if self.path == "/stop":
                with slot:
                    if live.get("session") == p.get("session"):
                        clear_live()
                return self.send_data({})
            self.send_error(404)
        except BrokenPipeError, ConnectionResetError:
            pass
        except Exception as exc:
            self.send_data(dict(error=str(exc)))


if __name__ == "__main__":
    RUNS.mkdir(exist_ok=True)
    SAMPLES.mkdir(exist_ok=True)
    load_catalog()
    print(f"Default detection processor: {device_name()}", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Occluvane • http://127.0.0.1:{PORT}", flush=True)
    try:
        server.serve_forever()
    finally:
        clear_live()
        server.server_close()
