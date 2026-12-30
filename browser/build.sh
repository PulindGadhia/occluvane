#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache"
export PYTHONPATH="$PWD/.cache/export"
export YOLO_CONFIG_DIR="$PWD/.config"
export YOLO_OFFLINE=true
mkdir -p .cache/online
uv pip install --target .cache/export --no-deps onnx==1.24.0 protobuf==7.37.1 ml-dtypes==0.7.0
.venv/bin/python browser/export.py
models=https://storage.googleapis.com/mediapipe-models
curl -fsSL --retry 2 "$models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" -o .cache/online/pose.task
curl -fsSL --retry 2 "$models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o .cache/online/hand.task
echo '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a  .cache/online/pose.task' | shasum -a 256 -c -
echo 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  .cache/online/hand.task' | shasum -a 256 -c -
npm ci --prefix browser --ignore-scripts
.venv/bin/python browser/build.py
