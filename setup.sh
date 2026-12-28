#!/bin/sh
set -e
cd "$(dirname "$0")"
uv venv -q --python 3.12 --allow-existing .venv
uv pip install -q -r tools/requirements.txt

# The singer in C (engine/sing.c, built to bin/sing) runs the voice models with the ONNX Runtime C library. This fetches Microsoft's own build of it for Apple silicon into models/ort
# (never in git) and checks it against the checksum it was published with. Without it, or on another kind of computer, tools/neural.py sings by itself and only starts slower.
ORT=onnxruntime-osx-arm64-1.32.0
runtime() {
  [ -f models/ort/lib/libonnxruntime.1.32.0.dylib ] && return 0
  mkdir -p models/ort && curl -L --fail -sS -o models/ort/ort.tgz https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/$ORT.tgz || return 1
  [ "$(shasum -a 256 models/ort/ort.tgz | cut -d" " -f1)" = 8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043 ] || { rm -f models/ort/ort.tgz; echo "the ONNX Runtime download is not the published file"; return 1; }
  tar -xzf models/ort/ort.tgz -C models/ort --strip-components 1 $ORT/include $ORT/lib/libonnxruntime.1.32.0.dylib $ORT/lib/libonnxruntime.1.dylib $ORT/LICENSE $ORT/ThirdPartyNotices.txt && rm models/ort/ort.tgz
}
if [ "$(uname -sm)" = "Darwin arm64" ] && runtime && mkdir -p bin && cc -O3 -ffast-math -mcpu=native -pthread -ffp-contract=off engine/sing.c -o bin/sing -lm -Imodels/ort/include models/ort/lib/libonnxruntime.1.32.0.dylib -Wl,-rpath,@executable_path/../models/ort/lib
then .venv/bin/python tools/neural.py flat
else echo "bin/sing was not built: tools/neural.py sings by itself"
fi

.venv/bin/python tools/sounds.py fetch
.venv/bin/python tools/forge.py all
.venv/bin/python tools/sing.py fetch
.venv/bin/python tools/sing.py write scores/dream.txt
echo "ready: ./nightingale open"
