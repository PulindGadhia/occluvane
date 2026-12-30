"""Serve a local integration test using generated loops of Motorway."""

import subprocess
import tempfile
from http.server import ThreadingHTTPServer
from pathlib import Path

from preview import Static

FORMATS = {
    "mp4": "libx264",
    "mov": "libx264",
    "m4v": "mpeg4",
    "avi": "mpeg4",
    "webm": "libvpx-vp9",
    "mpg": "mpeg2video",
    "mkv": "libx264",
    "wmv": "wmv2",
    "ts": "mpeg2video",
    "flv": "flv",
    "3gp": "mpeg4",
}
LENGTHS = {"mp4": 1800, "mov": 600, "m4v": 601, "webm": 720}


class TestPage(Static):
    def do_GET(self):
        if self.path == "/imports":
            return self.file(Path(__file__).with_name("imports.html"))
        if self.path in clips:
            return self.file(clips[self.path])
        super().do_GET()


if __name__ == "__main__":
    clips = {}
    with tempfile.TemporaryDirectory() as folder:
        for ext, codec in FORMATS.items():
            path = Path(folder) / ("road." + ext)
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-stream_loop",
                    "-1",
                    "-i",
                    "samples/highway.mp4",
                    "-an",
                    "-vf",
                    "scale=480:270",
                    "-frames:v",
                    str(LENGTHS.get(ext, 12)),
                    "-c:v",
                    codec,
                    *(
                        ["-deadline", "realtime", "-cpu-used", "6"]
                        if ext == "webm"
                        else []
                    ),
                    str(path),
                ],
                check=True,
            )
            clips["/" + path.name] = path
        print("Open http://127.0.0.1:8767/imports", flush=True)
        ThreadingHTTPServer(("127.0.0.1", 8767), TestPage).serve_forever()
