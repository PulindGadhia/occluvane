"""Local whole-body landmarks for YOLO person boxes, using OpenMMLab RTMW."""

from functools import cache
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent / ".cache" / "rtmw.onnx"
# Model layout is COCO WholeBody. Keep the body, feet and both hands, and
# discard the dense face mesh. Compact output order is shared with web/pose.js.
KEEP = np.r_[0:23, 91:133]
RGB_MEAN = np.float32([123.675, 116.28, 103.53])
RGB_STD = np.float32([58.395, 57.12, 57.375])


@cache
def network():
    # app.slot serializes access to this stateful OpenCV DNN network.
    if not MODEL.is_file():
        raise ValueError("Run setup.sh to install the body tracking model.")
    # Ultralytics sets OpenCV to one thread on import. Our single inference
    # slot can safely use a small CPU pool for whole-body inference.
    if cv2.getNumThreads() == 1:
        cv2.setNumThreads(min(4, cv2.getNumberOfCPUs()))
    return cv2.dnn.readNetFromONNX(str(MODEL))


def person_input(frame, box):
    x, y, r, b = box
    scale = 1.25 * max((r - x) / 192, (b - y) / 256)
    offset = np.float32([(x + r) / 2 - 96 * scale, (y + b) / 2 - 128 * scale])
    transform = np.float32([[scale, 0, offset[0]], [0, scale, offset[1]]])
    patch = cv2.warpAffine(
        frame, transform, (192, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    normalized = (patch[:, :, ::-1] - RGB_MEAN) / RGB_STD
    return normalized.transpose(2, 0, 1), scale, offset


def decode(x_axis, y_axis, scale, offset, shape, box):
    # Two SimCC bins correspond to one model input pixel.
    x, y = x_axis[KEEP], y_axis[KEEP]
    coords = np.stack((x.argmax(1), y.argmax(1)), axis=-1) * (0.5 * scale) + offset
    score = (x.max(1) + y.max(1)) * 0.5
    height, width = shape[:2]
    l, t, r, b = box
    span = max(r - l, b - t)
    pad = span * 0.08
    points = []
    for i, ((u, v), strength) in enumerate(zip(coords, score)):
        # Validate the rounded export value too, including a joint at the last pixel.
        u, v = round(float(u), 1), round(float(v), 1)
        visible = (
            strength >= (0.40 if i < 23 else 0.46)
            and 0 <= u < width
            and 0 <= v < height
            and l - pad <= u <= r + pad
            and t - pad <= v <= b + pad
        )
        points.append([u, v] if visible else None)
    # Reject weak/isolated skeletons and hands on the wrong wrist.
    if sum(p is not None for p in points[5:17]) < 3:
        return None
    for wrist, root in [(9, 23), (10, 44)]:
        if (
            span < 145
            or not points[wrist]
            or not points[root]
            or np.linalg.norm(coords[wrist] - coords[root]) > span * 0.1
            or sum(p is not None for p in points[root : root + 21]) < 6
        ):
            points[root : root + 21] = [None] * 21
    return points


def add_poses(frame, rows):
    """Estimate each person's pose on this exact frame. Never reuse another ID's points."""
    people = [
        row
        for row in rows
        if row["label"] == "person"
        and row["confidence"] >= 0.20
        and row["box"][3] - row["box"][1] >= 30
        and row["box"][2] - row["box"][0] >= 8
    ]
    if not people:
        return
    net = network()
    for start in range(0, len(people), 4):
        batch = people[start : start + 4]
        inputs = [person_input(frame, o["box"]) for o in batch]
        net.setInput(np.stack([p[0] for p in inputs]))
        xs, ys = net.forward(["simcc_x", "simcc_y"])
        for row, (_, scale, offset), x, y in zip(batch, inputs, xs, ys, strict=True):
            points = decode(x, y, scale, offset, frame.shape, row["box"])
            if points:
                row["pose"] = points
