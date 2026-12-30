"""Build dynamic square YOLO26 detector models for the browser from verified weights."""

import json
from pathlib import Path

import onnx
import torch
from ultralytics import YOLO

dest = Path(".cache/online")
dest.mkdir(exist_ok=True, parents=True)
for size in ["n", "s"]:
    file = dest / f"yolo26{size}.onnx"
    model = YOLO(f"yolo26{size}.pt").model.cpu().float().eval()
    model.fuse()
    names = [model.names[k] for k in sorted(model.names)]
    (dest / "labels.json").write_text(json.dumps(names))
    head = model.model[-1]
    head.export, head.dynamic, head.format = True, True, "onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model,
            torch.zeros((1, 3, 512, 512)),
            str(file),
            dynamo=False,
            opset_version=17,
            input_names=["images"],
            output_names=["detections"],
            dynamic_axes={"images": {2: "height", 3: "width"}},
        )
    onnx.checker.check_model(str(file))
    print(file, file.stat().st_size)
