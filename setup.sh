#!/bin/sh
set -e
cd "$(dirname "$0")"
uv venv -q --python 3.12 --allow-existing .venv
uv pip install -q -r tools/requirements.txt
.venv/bin/python tools/sounds.py fetch
.venv/bin/python tools/forge.py all
.venv/bin/python tools/sing.py fetch
.venv/bin/python tools/sing.py write scores/dream.txt
echo "ready: ./nightingale open"
