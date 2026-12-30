"""Repeatable Mac throughput measurement including OpenCV display."""

import json
import time
import cv2
from engine import ROOT, Tracker, TRACKERS, device_name, annotate


def measure(device, size, tr):
    cap = cv2.VideoCapture(str(ROOT / "samples/vtest.avi"))
    tracker = Tracker(size, tr, device)
    missing = 0
    try:
        for i in range(330):
            if i == 30:
                start = time.perf_counter()
            ok, f = cap.read()
            if not ok:
                raise RuntimeError("Short source")
            rows = tracker(f)
            # Development excerpt at 60 s is evaluated separately below.
            cv2.imshow("Occluvane | Local benchmark", annotate(f, rows))
            if cv2.waitKey(1) == ord("q"):
                raise KeyboardInterrupt()
        rate = 300 / (time.perf_counter() - start)
        cap.set(1, 600)
        tracker = Tracker(size, tr, device)
        for i in range(30):
            ok, f = cap.read()
            people = [
                o for o in tracker(f) if o["label"] == "person" and o["id"] is not None
            ]
            missing += not people
        return dict(
            device=device,
            model=size,
            tracker=tr,
            display_fps=round(rate, 2),
            dev_frames_without_person=missing,
        )
    finally:
        cap.release()


if __name__ == "__main__":
    rows = []
    try:
        for device in dict.fromkeys([device_name(), "cpu"]):
            for size in "ns":
                for tr in TRACKERS:
                    rows.append(measure(device, size, tr))
                    print(rows[-1], flush=True)
                    (ROOT / "benchmark.json").write_text(json.dumps(rows, indent=2))
    finally:
        cv2.destroyAllWindows()
