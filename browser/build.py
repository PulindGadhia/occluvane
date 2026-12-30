"""Allow-list the public build. Never copy the local library or private experiments."""

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app

out = Path("dist")
modules = Path("browser/node_modules")
for part in [
    "runtime",
    "samples",
    "models",
    "thumbnail",
    "preview",
    "runs/scene0",
    "licenses",
]:
    (out / part).mkdir(parents=True, exist_ok=True)
for name in [
    "mark.svg",
    "interchange.svg",
    "style.css",
    "studio.js",
    "photos.js",
    "pose.js",
]:
    shutil.copyfile(Path("web") / name, out / name)
html = Path("web/index.html").read_text()
html = html.replace(
    '<script src="/studio.js">',
    '<script src="/browser.js"></script>\n    <script src="/studio.js">',
)
html = html.replace(
    "detector uses the selected processor. Pose estimation runs on the server\n        CPU.",
    "browser runs YOLO26 and MediaPipe on your device.",
).replace(
    "stay on this Mac.",
    "stay in this browser. Clearing site data removes your videos and saved experiments.",
)
html = html.replace(
    "<h2>How it works</h2>",
    """<h2>How it works</h2><p>Browser edition · Your videos stay on this device. Compare box overlap with motion prediction. The bundled Courtyard replay was measured in the <a href="https://github.com/PulindGadhia/occluvane" target="_blank" rel="noopener">Python edition on GitHub</a>.</p>""",
)
html = html.replace(
    "<title>Occluvane · Traffic tracking</title>",
    """<title>Occluvane · Object tracking and motion analysis</title>
    <meta name="description" content="Follow vehicles, map body movement and test what happens to a tracking ID when an object disappears. Video processing runs on your device.">
    <meta name="theme-color" content="#214aff">""",
)
for name in ["labels.json", "yolo26n.onnx", "yolo26s.onnx", "hand.task", "pose.task"]:
    shutil.copyfile(Path(".cache/online") / name, out / "models" / name)
for name in ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]:
    shutil.copyfile(modules / "onnxruntime-web/dist" / name, out / "runtime" / name)
for name in ["vision_wasm_internal.js", "vision_wasm_internal.wasm"]:
    shutil.copyfile(
        modules / "@mediapipe/tasks-vision/wasm" / name, out / "runtime" / name
    )
for name in ["ffmpeg-core.js", "ffmpeg-core.wasm"]:
    shutil.copyfile(modules / "@ffmpeg/core/dist/esm" / name, out / "runtime" / name)
for name in ["convert.mjs", "import-worker.js"]:
    shutil.copyfile(Path("browser") / name, out / "runtime" / name)
shutil.copytree("browser/licenses", out / "licenses", dirs_exist_ok=True)
for pkg in [
    "@ffmpeg/core",
    "onnxruntime-web",
    "@mediapipe/tasks-vision",
    "mp4box",
    "mp4-muxer",
    "fflate",
]:
    for file in (modules / pkg).iterdir():
        if file.name.startswith(("NOTICE", "LICENSE")):
            shutil.copyfile(
                file, out / "licenses" / (pkg.split("/")[-1] + "-" + file.name + ".txt")
            )


def sample_preview(key, source):
    # An actual frame at full resolution, independent of media autoplay policy.
    frame = app.frame_at(source, 0)
    height, width = frame.shape[:2]
    path = "preview/" + key + ".webp"
    if not cv2.imwrite(str(out / path), frame, [cv2.IMWRITE_WEBP_QUALITY, 101]):
        raise RuntimeError("Could not write sample frame")
    preview = {"url": "/" + path + "?v=" + hashlib.sha256(frame).hexdigest()[:12]}
    if key == "highway":
        size = 512
        scale = min(size / width, size / height)
        w, h = round(width * scale), round(height * scale)
        dx, dy = round((size - w) / 2), round((size - h) / 2)
        rgb = cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2RGB)
        padded = cv2.copyMakeBorder(
            rgb,
            dy,
            size - h - dy,
            dx,
            size - w - dx,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        rows = subprocess.run(
            [
                "node",
                "browser/preview-detections.mjs",
                *map(str, (width, height, size, dx, dy)),
            ],
            input=padded.transpose(2, 0, 1).tobytes(),
            stdout=subprocess.PIPE,
            check=True,
        )
        preview.update(model="n", size=size, detections=json.loads(rows.stdout))
    return preview


catalog = {}
# Limit the catalog scan itself to built-in clips.
app.SAMPLES = out / "samples"
for key in ["highway", "scene0", "scene20", "scene40"]:
    src = Path("samples") / (key + ".mp4")
    if src.is_symlink():
        raise ValueError("Expected a preset video")
    shutil.copyfile(src, app.SAMPLES / src.name)
app.load_catalog()
for key in ["highway", "scene0", "scene20", "scene40"]:
    meta = app.catalog[key]
    catalog[key] = {**meta, "preview": sample_preview(key, app.source(key))}
    im = app.frame_at(app.source(key), int(meta["count"] * 0.22))
    cv2.imwrite(
        str(out / "thumbnail" / (key + ".jpg")),
        cv2.resize(im, (192, round(192 * meta["height"] / meta["width"]))),
    )
(out / "catalog.json").write_text(json.dumps(catalog))
html = html.replace(
    "</head>",
    f'<link rel="preload" as="image" href="{catalog["highway"]["preview"]["url"]}">\n  </head>',
)
(out / "index.html").write_text(html)
folder = out / "runs/scene0"
with zipfile.ZipFile(folder / "bundle.zip", "w") as z:
    for name in [
        "report.html",
        "experiment.json",
        "tracks.json",
        "summary.csv",
        "250.mp4",
        "500.mp4",
        "1000.mp4",
    ]:
        shutil.copyfile(Path("runs/scene0") / name, folder / name)
        z.write(folder / name, name)
shutil.copyfile("browser/vercel.json", out / "vercel.json")
subprocess.run(
    [
        modules / ".bin/esbuild",
        "browser/host.js",
        "--bundle",
        "--format=iife",
        "--conditions=onnxruntime-web-use-extern-wasm",
        "--minify",
        "--outfile=dist/browser.js",
    ],
    check=True,
)
