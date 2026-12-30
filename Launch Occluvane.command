#!/bin/bash
set -e
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:$PATH"
url=http://127.0.0.1:8765
if curl -fsS "$url/state" 2>/dev/null | grep -q 'scene0'; then
    open "$url"
    exit
fi
if [[ ! -f .venv/bin/python || ! -f yolo26n.pt || ! -f yolo26s.pt || ! -f .cache/rtmw.onnx || ! -f samples/scene0.mp4 ]]; then
    bash setup.sh
fi
( for ((i=0;i<60;i++)); do
    if curl -fsS "$url/state" 2>/dev/null | grep -q 'scene0'; then open "$url"; break; fi
    sleep 1
done ) &
exec .venv/bin/python app.py
