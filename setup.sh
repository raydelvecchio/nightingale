#!/bin/sh
set -e
cd "$(dirname "$0")"
uv venv -q --python 3.12 --allow-existing .venv
uv pip install -q -r requirements.txt
mkdir -p models
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
  [ -f "models/$f" ] || { curl -fL -o "models/$f.part" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f" && mv "models/$f.part" "models/$f"; }
done
.venv/bin/python sounds.py fetch
.venv/bin/python forge.py all
.venv/bin/python people.py fetch
if [ "$(uname -sm)" = "Darwin arm64" ]; then  # performed voices; models download on first use
  uv venv -q --python 3.12 --allow-existing .voices
  uv pip install -q --python .voices/bin/python -r requirements-voices.txt
fi
echo "ready: ./nightingale open"
