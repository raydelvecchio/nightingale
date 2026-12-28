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


# ---------------------------------------------------------------- separators and chains
# name -> (kind, model file, which stem is the voice). Chosen on the truth test below, not by habit; see notes/data.md.
SEPS = dict(
    htdemucs=("demucs", "htdemucs", "vocals"),
    htdemucs_ft=("demucs", "04573f0d", "vocals"),  # the vocal model of the fine-tuned set
    bs1296=("uvr", "model_bs_roformer_ep_368_sdr_12.9628.ckpt", "vocals"),
    kim=("uvr", "vocals_mel_band_roformer.ckpt", "vocals"),
    kimbl=("uvr", "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt", "vocals"),
    revive2=("uvr", "bs_roformer_vocals_revive_v2_unwa.ckpt", "vocals"),
    mdx23c=("uvr", "MDX23C-8KFFT-InstVoc_HQ.ckpt", "vocals"),
    dereverb=("uvr", "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", "noreverb"),
    deecho=("uvr", "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt", "dry"),
    lead=("uvr", "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt", "vocals"),  # the lead voice without backing voices
)
_sep = {}


def device():
    import torch
    want = os.environ.get("CORPUS_DEVICE", "")
    return want or ("mps" if torch.backends.mps.is_available() else "cpu")


def _load(name):
    """One separation model in memory at a time: memory is tight here."""
    if name in _sep: return _sep[name]
    import torch, gc
    _sep.clear(); gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available(): torch.mps.empty_cache()
    torch.set_num_threads(int(THREADS)); kind, fn, stem = SEPS[name]
    if kind == "demucs":
        from demucs.pretrained import get_model
        m = get_model(fn).eval()
    else:
        import logging
        from audio_separator.separator import Separator
        if device() == "cpu": torch.backends.mps.is_available = lambda: False
        if not os.path.exists(f"{C}/sep/{fn}"): raise SystemExit(f"! the separation model {fn} is not downloaded yet (models/corpus/dl_models.sh)")
        m = Separator(log_level=logging.ERROR, model_file_dir=f"{C}/sep", output_dir=f"{C}/tmp", output_format="WAV", normalization_threshold=1.0, sample_rate=SR, use_soundfile=True)
        m.load_model(model_filename=fn)
    _sep[name] = m; return m


def separate(x, name):
    """The voice stem of stereo audio x (n, 2) by one model. Same length and scale as x, so x - stem is everything else."""
    import torch
    m = _load(name); kind, fn, stem = SEPS[name]; x = np.asarray(x, "f4"); pk = float(np.abs(x).max()) + 1e-9; g = min(1., .9 / pk)
    if kind == "demucs":
        from demucs.apply import apply_model
        w = torch.tensor(x.T * g); ref = w.mean(0); mu, sd = ref.mean(), ref.std() + 1e-8
        with torch.no_grad(): out = apply_model(m, ((w - mu) / sd)[None], device=device(), shifts=1, split=True, overlap=.25, progress=False, num_workers=0)[0]
        v = (out * sd + mu)[m.sources.index("vocals")].T.cpu().numpy() / g
    else:
        out = m.separate_numpy(x * g, SR); key = [k for k in out if stem in k.lower()]
        if not key: raise ValueError(f"{name} gave {list(out)} and none of them is '{stem}'")
        v = out[key[0]] / g
    v = v[:len(x)]
    if len(v) < len(x): v = np.pad(v, ((0, len(x) - len(v)), (0, 0)))
    return v.astype("f4")


def minmag(a, b, n=2048, hop=512):
    """Keep only what both stems agree on: per time and pitch the quieter of the two, with the phase of the first. Costs a little voice, removes band that only one model let through."""
    from scipy.signal import stft, istft
    out = np.zeros_like(a)
    for c in range(a.shape[1]):
        A = stft(a[:, c], SR, nperseg=n, noverlap=n - hop)[2]; B = stft(b[:, c], SR, nperseg=n, noverlap=n - hop)[2]
        M = np.minimum(np.abs(A), np.abs(B)); y = istft(M * np.exp(1j * np.angle(A)), SR, nperseg=n, noverlap=n - hop)[1]
        out[:, c] = np.pad(y, (0, max(0, len(a) - len(y))))[:len(a)]
    return out


def chain(x, spec_):
    """A chain of models on stereo audio: `a+b` runs b on the result of a; `a&b` keeps what a and b agree on (both run on the same input)."""
    y = x
    for stage in spec_.split("+"):
        parts = [separate(y, p) for p in stage.split("&")]; z = parts[0]
        for p in parts[1:]: z = minmag(z, p)
        y = z
    return y
