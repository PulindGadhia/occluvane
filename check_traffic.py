"""Local detector smoke check. Counts are model outputs and not ground truth."""

from collections import Counter
import json
import cv2
from engine import Tracker, ROOT, device_name


def check():
    results = []
    device = device_name()
    for name in ("highway", "cars-original"):
        for size, tr in [("n", "Ultra"), ("s", "Byte")]:
            cap = cv2.VideoCapture(str(ROOT / "samples" / f"{name}.mp4"))
            tracker = Tracker(size, tr, device)
            ids = Counter()
            frames = hits = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                rows = tracker(f)
                cars = [
                    o
                    for o in rows
                    if o["label"] in {"car", "truck", "bus", "motorcycle"}
                    and o["id"] is not None
                ]
                ids.update(o["id"] for o in cars)
                frames += 1
                hits += bool(cars)
                if name == "highway" and frames == 6:
                    print(size, cars)
            assert frames == int(cap.get(7)) and max(ids.values()) >= 3
            cap.release()
            results.append(
                dict(
                    source=name,
                    size=size,
                    tracker=tr,
                    device=device,
                    frames=frames,
                    frames_with_vehicle=hits,
                    most_frames_with_one_id=max(ids.values()),
                )
            )
            print(results[-1])
    (ROOT / "evidence" / "traffic.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    check()
