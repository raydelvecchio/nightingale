#!/usr/bin/env python3
"""Corpus: real house vocals, cleaned, checked and labelled, for the studio's own singer (tools/own.py).

corpus.py setup                         its own Python (models/corpus/.venv) and the separation models
corpus.py truth build | run CHAIN... | report      the truth test: known voices mixed with known bands, separated, measured against the truth
corpus.py sep FILE OUT [--chain NAME]   the voice of any recording by the chosen chain, as OUT-vocals.wav
corpus.py check STEM [--mix FILE]       is this ONLY a voice? what is left of the band, how wet, is it a person at all; one line per finding, `!` if it fails

Everything it makes lives in models/own/data/house/ (never committed). The person's music library is only ever read.
It is polite to the machine: one process, 3 threads, low priority. Notes: research/voice/notes/data.md."""
import glob, hashlib, json, math, os, re, subprocess, sys, time, warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = f"{ROOT}/models/corpus"; PY = f"{C}/.venv/bin/python"
H = f"{ROOT}/models/own/data/house"
THREADS = os.environ.get("CORPUS_THREADS", "3")
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[k] = THREADS
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{C}/.venv") and not (len(sys.argv) > 1 and sys.argv[1] == "setup"):
    os.execv(PY, [PY, os.path.abspath(__file__), *sys.argv[1:]])
os.environ.update(TORCH_HOME=f"{C}/torch", TOKENIZERS_PARALLELISM="false", PYTORCH_ENABLE_MPS_FALLBACK="1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")
try: os.nice(10)
except OSError: pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, soundfile as sf

SR = 44100
log = lambda *a: print(*a, flush=True)


# ---------------------------------------------------------------- reading, writing, small tools

def read(path, sr=SR, mono=False):
    """Any audio file as float32, stereo (n, 2) or mono (n,). The file is only read."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-f", "f32le", "-ac", "1" if mono else "2", "-ar", str(sr), "-"], capture_output=True)
    if r.returncode or not r.stdout: raise ValueError(f"cannot read {os.path.basename(path)}: {r.stderr.decode()[:160]}")
    x = np.frombuffer(r.stdout, "f4"); return x.copy() if mono else x.reshape(-1, 2).copy()


def save(path, x, sr=SR, sub="PCM_24"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True); sf.write(path, x, sr, subtype=sub)


def jload(path, default=None):
    try: return json.load(open(path))
    except Exception: return default


def jsave(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f: json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def rms(x): return float(np.sqrt(np.mean(np.square(x, dtype="f8")) + 1e-20))
def dB(p): return float(10 * np.log10(p + 1e-20))


def free_memory():
    """Share of memory that is free, 0-100, as macOS reports it."""
    try: return int(re.search(r"(\d+)%", subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip().splitlines()[-1]).group(1))
    except Exception: return 100


def wait_for_memory(least=30):
    while free_memory() < least: log(f"  waiting: only {free_memory()}% of memory is free"); time.sleep(30)


def train_pace():
    """Seconds per step of the own model's training right now (median of its last lines), or None."""
    try:
        L = open(f"{ROOT}/models/own/logs/train-acoustic.log").read().splitlines()[-12:]
        v = [float(m.group(1)) for l in L if (m := re.search(r"([\d.]+) s/step", l))]; return float(np.median(v[-6:])) if v else None
    except Exception: return None


def spec(x, n=2048, hop=512):
    """Complex STFT, frames x bins."""
    from scipy.signal import stft
    return stft(x, SR, nperseg=n, noverlap=n - hop, window="hann", padded=False, boundary=None)[2].T


def frame_db(x, hop=512, win=2048):
    """Level per frame in dB."""
    n = 1 + max(0, len(x) - win) // hop; c = np.concatenate([[0.], np.cumsum(np.square(x, dtype="f8"))]); i = np.arange(n) * hop
    return 10 * np.log10((c[i + win] - c[i]) / win + 1e-20)
