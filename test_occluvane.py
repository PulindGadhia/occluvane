import json
import os

import cv2
import numpy as np
import pytest

import app
from engine import (
    ROOT,
    SCENES,
    annotate,
    experiment,
    frame_at,
    info,
    mask,
    observation,
    preset,
    score,
)


def row(i, box=(0, 0, 40, 40)):
    return dict(id=i, box=box, label="person", confidence=0.9)


def test_mask_boundaries_and_original():
    frame = np.zeros((10, 20, 3), np.uint8)
    for i in range(8):
        a = mask(frame, i, 2, 3, [0.25, 0.2, 0.75, 0.8])
        expected = np.zeros_like(frame)
        if 2 <= i < 5:
            expected[2:8, 5:15] = 120
        assert np.array_equal(a, expected)
        assert not frame.any()
        assert mask(frame, i, 2, 0, [0, 0, 1, 1]) is frame


def test_uncertain_and_empty():
    b = np.zeros((60, 60, 3), np.uint8)
    assert np.array_equal(annotate(b, []), b)
    assert observation([row(None)], (10, 10)) is None
    assert observation([row(1), row(2)], (10, 10)) == "ambiguous"
    assert annotate(b, [row(None)]).any()


@pytest.mark.parametrize(
    "old,after,status,ms",
    [
        (1, [None, 1, 1, 1, 2], "recovered", 200),
        (1, [2] * 5, "changed", None),
        (1, [None] * 5, "missing", None),
        (None, [2] * 5, "unscorable", None),
        (1, [2, 2, 1, 1, 2], "changed", None),
    ],
)
def test_recovery(old, after, status, ms):
    rows = [[row(old)], []] + [[] if i is None else [row(i)] for i in after]
    result = score(rows, [(20, 20)] * 7, 1, 2, 5)
    assert (result["status"], result["ms"]) == (status, ms)


def test_reassignment():
    result = score(
        [[row(1)], []] + [[row(1, (50, 50, 70, 70)), row(7)]] * 3,
        [(20, 20)] * 5,
        1,
        2,
        3,
    )
    assert result["suspect_frames"] == [2, 3, 4]


def test_no_partial_trial(tmp_path):
    src = ROOT / "samples/scene0.mp4"
    with pytest.raises(ValueError, match="full second"):
        experiment(src, tmp_path / "out", {**preset("scene0"), "start": 48})
    assert not (tmp_path / "out").exists()


def test_invalid_input():
    with pytest.raises(ValueError):
        info(ROOT / "missing.mp4")
    with pytest.raises(ValueError):
        app.source("../unknown")


@pytest.mark.parametrize("key", SCENES)
def test_rendered_runs(key):
    path = ROOT / "runs" / key
    tracks = json.loads((path / "tracks.json").read_text())
    cfg = json.loads((path / "experiment.json").read_text())["config"]
    assert len(tracks) == 8
    assert all(len(v) == cfg["count"] for v in tracks.values())
    for d in cfg["durations"]:
        video = path / f"{d}.mp4"
        meta = info(video)
        assert meta["fps"] == cfg["fps"]
        cap = cv2.VideoCapture(str(video))
        count = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if count == cfg["start"]:
                x, y, r, b = cfg["rect"]
                h, w = f.shape[:2]
                for offset in [0, h // 2]:
                    color = f[
                        offset + int((y + b) * h / 4), w // 2 + int((x + r) * w / 4)
                    ]
                    assert np.all(abs(color.astype(int) - 120) < 9)
            count += 1
        cap.release()
        assert count == cfg["count"]


@pytest.mark.skipif(os.getenv("INFERENCE") != "1", reason="native PyTorch integration")
def test_webcam_adapter_and_reset():
    app.load_catalog()
    f = frame_at(ROOT / "samples/scene20.mp4", 10)
    request = dict(
        session="a",
        source="camera",
        image=app.jpeg(f),
        model="n",
        tracker="Byte",
        device="cpu",
    )
    try:
        first = app.next_image(request)
        assert first["rows"] and first["image"] is None
        assert any(o.get("pose") for o in first["rows"])
        second = app.next_image({**request, "pose": False})
        assert second["index"] == 2 and second["rows"]
        assert not any("pose" in o for o in second["rows"])
        new = app.next_image({**request, "session": "b"})
        assert new["index"] == 1 and new["rows"] == first["rows"]
        with pytest.raises((cv2.error, ValueError)):
            app.next_image({**request, "session": "b", "image": "AA=="})
    finally:
        app.clear_live()


@pytest.mark.skipif(os.getenv("INFERENCE") != "1", reason="loopback HTTP integration")
def test_import_api_and_replay_seek(tmp_path, monkeypatch):
    from http.client import HTTPConnection
    from threading import Thread

    server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    monkeypatch.setattr(app, "PORT", server.server_port)
    monkeypatch.setattr(app, "SAMPLES", tmp_path)
    monkeypatch.setattr(app, "catalog", {})
    Thread(target=server.serve_forever, daemon=True).start()
    client = HTTPConnection("127.0.0.1", app.PORT, timeout=15)
    headers = {"X-Occluvane": "studio"}
    try:
        clip = (ROOT / "samples/scene0.mp4").read_bytes()
        client.request(
            "POST", "/upload", clip, {**headers, "X-Video-Name": "Street%20sample.mp4"}
        )
        meta = json.load(client.getresponse())
        assert meta["name"] == "Street sample" and "digest" not in meta
        assert meta["count"] == 50
        opts = dict(
            source=meta["source"],
            model="s",
            tracker="Byte",
            device="cpu",
            size=512,
            session="pose-upload",
        )
        client.request("POST", "/preview", json.dumps(opts), headers)
        rows = json.load(client.getresponse())["frames"][-1]
        posed = [o for o in rows if o.get("pose")]
        assert len({o["id"] for o in posed}) >= 2
        for o in posed:
            assert o["label"] == "person" and len(o["pose"]) == 65
            x, y, r, b = o["box"]
            assert all(x <= u <= r and y <= v <= b for u, v in o["pose"][5:7])
        trajectories = {}
        for _ in range(6):
            client.request("POST", "/next", json.dumps(opts), headers)
            for o in json.load(client.getresponse())["rows"]:
                if o.get("pose") and o["pose"][9]:
                    trajectories.setdefault(o["id"], set()).add(tuple(o["pose"][9]))
        assert sum(len(points) >= 3 for points in trajectories.values()) >= 2
        client.request("GET", "/thumbnail/" + meta["source"])
        jpg = client.getresponse().read()
        preview = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert preview.shape == (144, 192, 3)
        client.request("GET", "/frame/" + meta["source"] + "/10")
        assert client.getresponse().read().startswith(b"\xff\xd8")
        client.request("POST", "/upload", b"invalid", headers)
        assert "error" in json.load(client.getresponse())
        client.request("GET", "/runs/scene20/500.mp4", headers={"Range": "bytes=0-127"})
        response = client.getresponse()
        assert response.status == 206 and len(response.read()) == 128
    finally:
        app.clear_live()
        client.close()
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(
    os.getenv("INFERENCE") != "1", reason="loopback download integration"
)
def test_downloads_and_bundle(monkeypatch):
    from http.client import HTTPConnection
    from io import BytesIO
    from threading import Thread
    from zipfile import ZipFile

    server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    monkeypatch.setattr(app, "PORT", server.server_port)
    Thread(target=server.serve_forever, daemon=True).start()
    client = HTTPConnection("127.0.0.1", app.PORT, timeout=15)

    def download(name):
        client.request("GET", "/download/scene20/" + name)
        response = client.getresponse()
        assert response.status == 200
        assert "attachment" in response.getheader("Content-Disposition")
        return response.read()

    try:
        files = {
            "summary.csv",
            "experiment.json",
            "tracks.json",
            "250.mp4",
            "500.mp4",
            "1000.mp4",
        }
        with ZipFile(BytesIO(download("bundle.zip"))) as archive:
            assert set(archive.namelist()) == files | {"report.html"}
            assert archive.testzip() is None
            for name in files:
                assert (
                    download(name)
                    == archive.read(name)
                    == (app.RUNS / "scene20" / name).read_bytes()
                )
    finally:
        client.close()
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(os.getenv("INFERENCE") != "1", reason="native traffic upload test")
def test_imported_traffic_tracking(tmp_path, monkeypatch):
    from http.client import HTTPConnection
    from threading import Thread

    server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    monkeypatch.setattr(app, "PORT", server.server_port)
    monkeypatch.setattr(app, "SAMPLES", tmp_path)
    monkeypatch.setattr(app, "catalog", {})
    Thread(target=server.serve_forever, daemon=True).start()
    client = HTTPConnection("127.0.0.1", app.PORT, timeout=40)

    def post(route, value):
        body = value if isinstance(value, bytes) else json.dumps(value)
        client.request("POST", route, body, {"X-Occluvane": "studio"})
        return json.load(client.getresponse())

    try:
        from collections import Counter

        clip = (ROOT / "samples/highway.mp4").read_bytes()
        meta = post("/upload", clip)
        assert meta["count"] == 180
        params = dict(
            session="traffic-test",
            source=meta["source"],
            device=app.device_name(),
            model="s",
            tracker="Byte",
        )
        preview = post("/preview", params)["frames"]
        assert len(preview) == 6 and any(r["label"] == "car" for r in preview[-1])
        ids = Counter()
        for index in range(1, 181):
            response = post("/next", params)
            assert response["index"] == index and response["image"]
            for obj in response["rows"]:
                if obj["id"] and obj["label"] in ("car", "truck", "bus"):
                    x, y, r, b = obj["box"]
                    assert 0 <= x < r <= 1280 and 0 <= y < b <= 720
                    ids[obj["id"]] += 1
        assert max(ids.values()) > 10 and post("/next", params) == {"done": True}
        assert "error" in post("/upload", clip[:120])
        assert len(app.catalog) == 1
    finally:
        app.clear_live()
        client.close()
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(
    os.getenv("INFERENCE") != "1", reason="upload, detection and lossless crop check"
)
def test_object_photos_from_upload(tmp_path, monkeypatch):
    from http.client import HTTPConnection
    from math import ceil, floor
    from threading import Thread

    server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    monkeypatch.setattr(app, "PORT", server.server_port)
    monkeypatch.setattr(app, "SAMPLES", tmp_path)
    monkeypatch.setattr(app, "catalog", {})
    Thread(target=server.serve_forever, daemon=True).start()
    client = HTTPConnection("127.0.0.1", app.PORT, timeout=40)
    path = ROOT / "samples/highway.mp4"
    headers = {"X-Occluvane": "studio"}

    def get(url, status=200):
        client.request("GET", url)
        reply = client.getresponse()
        assert reply.status == status
        return reply.read()

    try:
        client.request("POST", "/upload", path.read_bytes(), headers)
        key = json.load(client.getresponse())["source"]
        params = dict(
            source=key, model="s", tracker="Byte", device=app.device_name(), size=768
        )
        client.request("POST", "/preview", json.dumps(params), headers)
        rows = json.load(client.getresponse())["frames"][-1]
        assert {"car", "truck"} <= {o["label"] for o in rows}
        original = frame_at(path, 5)
        for obj in rows:
            l, t, r, b = obj["box"]
            x, y = floor(l), floor(t)
            w, h = ceil(r) - x, ceil(b) - y
            png = get(f"/photo/{key}/5/{x}_{y}_{w}_{h}.png")
            decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            assert np.array_equal(decoded, original[y : y + h, x : x + w])
        get(f"/photo/{key}/180/10_10_20_20.png", 400)
        get(f"/photo/{key}/5/1279_0_10_20.png", 400)
        get(f"/photo/{key}/5/0_0_0_20.png", 400)
        get("/photo/unknown/5/0_0_10_20.png", 404)
        client.request(
            "POST", "/preview", json.dumps({**params, "size": 99999}), headers
        )
        assert "error" in json.load(client.getresponse())
    finally:
        client.close()
        server.shutdown()
        server.server_close()


def test_video_library_names_and_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SAMPLES", tmp_path)
    monkeypatch.setattr(app, "catalog", {})
    clip = (ROOT / "samples/scene0.mp4").read_bytes()
    other = (ROOT / "samples/scene20.mp4").read_bytes()
    first = app.import_video(clip, "../Test drive 🛣.MP4")
    assert first["name"] == "Test drive 🛣"
    assert "digest" not in app.public_source(first)
    assert app.import_video(clip, "Another name.mp4")["source"] == first["source"]
    second = app.import_video(other, "Test drive 🛣.mp4")
    assert second["name"] == "Test drive 🛣 (2)"
    assert len(list(tmp_path.glob("*.mp4"))) == 2
    (tmp_path / "clipold.mp4").write_bytes(clip)
    app.load_catalog()
    assert [s["name"] for s in app.catalog.values()] == [first["name"], second["name"]]
    assert len(list(tmp_path.glob("*.mp4"))) == 3
    assert app.import_video(clip, "repeat.mp4")["source"] == first["source"]
    assert app.source(second["source"]).read_bytes() == other


def test_library_edits_and_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SAMPLES", tmp_path)
    monkeypatch.setattr(app, "catalog", {})
    monkeypatch.setattr(app, "job", {})
    monkeypatch.setattr(app, "live", {})
    demo = tmp_path / "scene0.mp4"
    demo.write_bytes((ROOT / "samples/scene0.mp4").read_bytes())
    app.load_catalog()
    clip = (ROOT / "samples/scene20.mp4").read_bytes()
    key = app.import_video(clip, "one.mp4")["source"]
    copy = tmp_path / "clipold.mp4"
    copy.write_bytes(clip)
    copy.with_suffix(".json").write_text('{"name":"Hidden copy"}')
    other = app.import_video((ROOT / "samples/scene40.mp4").read_bytes(), "two.mp4")
    app.load_catalog()
    for bad in ("", "   ", "a/b", "../name", "two", "COURTYARD", "Webcam", "a" * 86):
        with pytest.raises(ValueError):
            app.rename_upload(key, bad)
    for invalid in ("scene0", "../scene0", "camera", None):
        with pytest.raises(ValueError):
            app.delete_upload(invalid)
        with pytest.raises(ValueError):
            app.rename_upload(invalid, "renamed")
    changed = app.rename_upload(key, "  Quiet   road 🚗.mp4")
    assert changed["name"] == "Quiet road 🚗" and "duplicates" not in changed
    app.load_catalog()
    assert app.catalog[key]["name"] == changed["name"]
    assert app.source(key).read_bytes() == clip
    assert app.import_video(clip, "old.mp4")["name"] == changed["name"]
    app.job["status"] = "running"
    with pytest.raises(ValueError):
        app.delete_upload(key)
    app.job.clear()
    app.live.update(source=key, session="test")
    assert app.delete_upload(key) == {"deleted": key}
    assert not app.live
    assert not copy.exists() and not copy.with_suffix(".json").exists()
    assert not (tmp_path / (key + ".json")).exists()
    app.load_catalog()
    assert set(app.catalog) == {"scene0", other["source"]}
    assert demo.exists() and app.source(other["source"]).exists()
    assert app.import_video(clip, "reimport.mp4")["name"] == "reimport"


def test_failed_library_write_and_invalid_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SAMPLES", tmp_path)
    monkeypatch.setattr(app, "catalog", {})
    damaged = tmp_path / "clipbad.mp4"
    damaged.write_bytes(b"incomplete")
    key = app.import_video((ROOT / "samples/scene0.mp4").read_bytes(), "Original.mp4")[
        "source"
    ]
    app.load_catalog()
    assert list(app.catalog) == [key]
    path = app.source(key)
    with monkeypatch.context() as mp:
        mp.setattr(
            type(path),
            "replace",
            lambda *_: (_ for _ in ()).throw(OSError("I/O error")),
        )
        with pytest.raises(OSError):
            app.rename_upload(key, "New")
    assert app.catalog[key]["name"] == "Original"
    app.load_catalog()
    assert app.catalog[key]["name"] == "Original"
    path.write_bytes(b"other data")
    with pytest.raises(ValueError):
        app.delete_upload(key)
    assert path.exists() and damaged.exists()


@pytest.mark.parametrize(
    "cuda,mps,broken,expected",
    [
        (True, False, False, ("cuda:0", "cpu")),
        (False, True, False, ("mps", "cpu")),
        (False, False, False, ("cpu",)),
        (True, False, True, ("cpu",)),
    ],
)
def test_auto_processor(monkeypatch, cuda, mps, broken, expected):
    from types import SimpleNamespace

    import engine

    def ones(count, device):
        assert count == 1
        assert device in ("cuda:0", "mps")
        if broken:
            raise RuntimeError("Device failed to initialize")
        return np.ones(count)

    simulated = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        ones=ones,
    )
    detected = engine.probe_devices(simulated)
    assert detected == expected
    monkeypatch.setattr(engine, "available_devices", lambda: detected)
    assert engine.device_name("auto") == expected[0]
    assert engine.device_name("cpu") == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        engine.device_name("cuda:1")


@pytest.mark.skipif(os.getenv("INFERENCE") != "1", reason="local model inference")
def test_server_processor_auto_and_cpu(monkeypatch):
    import engine

    app.load_catalog()
    params = {"source": "highway", "model": "n", "tracker": "Byte", "device": "auto"}
    result = app.preview(params)
    assert result["device"] == engine.device_name()
    assert len(result["frames"]) == 6
    monkeypatch.setattr(engine, "available_devices", lambda: ("cpu",))
    result = app.preview(params)
    assert result["device"] == "cpu" and len(result["frames"]) == 6
    with pytest.raises(ValueError, match="unavailable"):
        app.preview({**params, "device": "mps"})


@pytest.mark.skipif(os.getenv("INFERENCE") != "1", reason="OpenCV whole-body inference")
def test_hands_and_object_filter():
    from pathlib import Path

    import ultralytics

    from pose import add_poses

    frame = cv2.imread(str(Path(ultralytics.__file__).parent / "assets/bus.jpg"))
    person = row(7, (49, 398, 247, 903))
    others = [
        dict(person, label="truck"),
        row(8, (0, 0, 18, 25)),
        dict(person, confidence=0.1),
    ]
    add_poses(frame, [person, *others])
    assert all("pose" not in o for o in others)
    points = person["pose"]
    for root in (23, 44):
        assert points[root] and sum(bool(p) for p in points[root : root + 21]) >= 6


def test_joint_rounding_cannot_leave_frame():
    from pose import decode

    xs = np.zeros((133, 384), dtype=np.float32)
    ys = np.zeros((133, 512), dtype=np.float32)
    xs[:, 100], ys[:, 200] = 1, 1
    xs[16, 100] = 0
    xs[16, 200] = 1
    # 99.98 rounds to 100, outside the image.
    points = decode(xs, ys, 1.0, np.array([-0.02, 0]), (200, 100, 3), [0, 0, 100, 200])
    assert points[15] == [50, 100]
    assert points[16] is None


@pytest.mark.parametrize(
    "ext,codec",
    [
        ("mov", "libx264"),
        ("m4v", "mpeg4"),
        ("webm", "libvpx-vp9"),
        ("avi", "mpeg4"),
        ("mpg", "mpeg2video"),
        ("mkv", "libx264"),
        ("wmv", "wmv2"),
        ("ts", "mpeg2video"),
        ("flv", "flv"),
        ("3gp", "mpeg4"),
    ],
)
def test_import_formats_restart(tmp_path, monkeypatch, ext, codec):
    import subprocess

    monkeypatch.setattr(app, "SAMPLES", tmp_path)
    monkeypatch.setattr(app, "catalog", {})
    monkeypatch.setattr(app, "job", {})
    monkeypatch.setattr(app, "live", {})
    video = tmp_path / ("Road." + ext)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(ROOT / "samples/highway.mp4"),
            "-an",
            "-vf",
            "scale=480:270",
            "-frames:v",
            "12",
            "-c:v",
            codec,
            str(video),
        ],
        check=True,
    )
    raw = video.read_bytes()
    item = app.import_video(raw, "Road." + ("MPEG-4" if ext == "m4v" else ext.upper()))
    key = item["source"]
    assert item["name"] == "Road" and item["count"] == 12
    assert item["fps"] == pytest.approx(15, abs=0.1)
    assert frame_at(app.source(key), 11).shape == (270, 480, 3)
    assert "original_digest" not in app.public_source(item)
    app.rename_upload(key, "Traffic." + ext)
    app.load_catalog()
    assert app.import_video(raw, "Again." + ext)["source"] == key
    assert app.catalog[key]["name"] == "Traffic"
    app.delete_upload(key)
    app.load_catalog()
    assert not app.catalog and video.read_bytes() == raw


def test_unusable_imports_not_saved(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setattr(app, "SAMPLES", tmp_path)
    monkeypatch.setattr(app, "catalog", {})
    for bad in (b"", b"broken", b"\x00\x00\x00\x20ftypisom", b"#EXTM3U\n"):
        with pytest.raises(ValueError):
            app.import_video(bad, "Wrong.mp4")
    original = tmp_path / "unusable.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=0.1",
            "-c:a",
            "aac",
            str(original),
        ],
        check=True,
    )
    with pytest.raises(ValueError):
        app.import_video(original.read_bytes(), "unusable.MOV")
    assert not app.catalog and not list(tmp_path.glob("clip*"))


@pytest.mark.parametrize(
    "ext,codec,count",
    [
        ("mp4", "libx264", 600),
        ("mov", "libx264", 601),
        ("avi", "mpeg4", 750),
        ("mkv", "libx264", 1800),
    ],
)
def test_long_video_import_and_last_frame(tmp_path, monkeypatch, ext, codec, count):
    import subprocess

    monkeypatch.setattr(app, "SAMPLES", tmp_path)
    monkeypatch.setattr(app, "catalog", {})
    original = tmp_path / ("long." + ext)
    # Only the final frame is white. Checking its pixels catches silent truncation.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=64x48:rate=30",
            "-vf",
            f"drawbox=color=white:t=fill:enable='gte(n,{count - 1})'",
            "-frames:v",
            str(count),
            "-c:v",
            codec,
            str(original),
        ],
        check=True,
    )
    raw = original.read_bytes()
    item = app.import_video(raw, original.name)
    assert item["count"] == count
    app.load_catalog()
    assert app.import_video(raw, original.name)["source"] == item["source"]
    saved = app.source(item["source"])
    assert frame_at(saved, count - 2).mean() < 10
    assert frame_at(saved, count - 1).mean() > 240


def test_oversized_video_errors_are_specific(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SAMPLES", tmp_path)
    monkeypatch.setattr(app, "catalog", {})
    monkeypatch.setattr(app, "MAX_VIDEO_BYTES", 10)
    with pytest.raises(ValueError, match="256 MB"):
        app.import_video(b"x" * 11, "large.mp4")
    monkeypatch.setattr(app, "MAX_VIDEO_BYTES", 256 * 1024**2)
    monkeypatch.setattr(app, "MAX_VIDEO_PIXELS", 100)
    with pytest.raises(ValueError, match="resolution exceeds 4K"):
        app.import_video((ROOT / "samples/scene0.mp4").read_bytes(), "large.mp4")
    assert not app.catalog and not list(tmp_path.glob("clip*"))
