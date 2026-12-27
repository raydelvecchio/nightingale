#!/bin/sh
set -e
cd "$(dirname "$0")"
uv venv -q --python 3.12 --allow-existing .venv
uv pip install -q -r requirements.txt
mkdir -p models
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
  [ -f "models/$f" ] || { curl -fL -o "models/$f.part" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f" && mv "models/$f.part" "models/$f"; }
done
echo "ready: ./nightingale open"
