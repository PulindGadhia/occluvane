"""Explicit, opt-in camera diagnostic. No file writes or frame display."""

import time

import cv2
import numpy as np

from engine import Tracker, device_name
from pose import add_poses

if __name__ == "__main__":
    tracker = Tracker("n", "Ultra", device_name())
    blank = np.zeros((480, 800, 3), dtype=np.uint8)
    tracker(blank)
    add_poses(blank, [dict(label="person", confidence=1, box=[0, 0, 400, 480])])
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    count = 0
    try:
        deadline = time.monotonic() + 3
        while cap.isOpened() and time.monotonic() < deadline:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            add_poses(frame, tracker(frame))
            count += 1
    finally:
        cap.release()
    print(f"Frames processed: {count}")
    if not count:
        raise SystemExit(1)
