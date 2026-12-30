#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:$PATH"
uv sync --locked
mkdir -p samples runs .cache
fetch() {
    if [[ ! -f "$1" ]] || { [[ "$1" == .cache/rtmw.zip ]] && ! echo "$3  $1" | shasum -a 256 -c - >/dev/null 2>&1; }; then
        curl --fail --location --retry 2 "$2" -o "$1.download"
        echo "$3  $1.download" | shasum -a 256 -c -
        mv "$1.download" "$1"
    fi
    echo "$3  $1" | shasum -a 256 -c -
}
assets=https://github.com/ultralytics/assets/releases/download/v8.4.0
fetch yolo26n.pt "$assets/yolo26n.pt" 9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef
fetch yolo26s.pt "$assets/yolo26s.pt" 646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b
# OpenMMLab RTMW-m. Only the inference graph is needed at runtime.
pose_hash=68db326c5c6f3273456f803eae0faf5440478369f2c3ee67258d2f36512e8d76
if ! echo "$pose_hash  .cache/rtmw.onnx" | shasum -a 256 -c - >/dev/null 2>&1; then
  fetch .cache/rtmw.zip https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip a6d08a575c9d8b8da7ce6c13e1c7341047fca35594a6d35de04b739eba51139c
  unzip -p .cache/rtmw.zip end2end.onnx > .cache/rtmw.onnx.download
  echo "$pose_hash  .cache/rtmw.onnx.download" | shasum -a 256 -c -
  mv .cache/rtmw.onnx.download .cache/rtmw.onnx
fi
fetch samples/vtest.avi https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi 45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf
# Build the default motorway example. Set TRAFFIC_CHECK=1 for the extra benchmark.
if [[ ! -f samples/highway.mp4 ]]; then
  (set -e
   fetch samples/highway-original.mp4 https://media.roboflow.com/supervision/video-examples/vehicles.mp4 ac81100d9310bd4e9c02bc0b13b6492781d009742ced347766b2601be3c44ad4
   ffmpeg -v error -i samples/highway-original.mp4 -t 12 -an -vf 'fps=15,scale=1280:720' -c:v libx264 -pix_fmt yuv420p -crf 17 samples/highway.mp4
  )
fi
if [[ "${TRAFFIC_CHECK:-0}" == 1 ]]; then
  fetch samples/cars-original.mp4 https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/car-detection.mp4 d31e0ebf194cc16e50eea784e7c3b0b1bb7976a4fb9b3fec26cb92a6704cca34
  .venv/bin/python check_traffic.py
fi
for t in 0 20 40; do
  if [[ ! -f samples/scene$t.mp4 ]]; then
    ffmpeg -loglevel error -ss "$t" -i samples/vtest.avi -t 5 -an -c:v libx264 -pix_fmt yuv420p -crf 15 samples/scene$t.mp4
  fi
done
.venv/bin/python engine.py
