#!/usr/bin/env python3
"""Corpus: real house vocals, cleaned, checked and labelled, for the studio's own singer (research/voice/tools/own.py).

corpus.py setup                         its own Python (models/corpus/.venv) and the separation models
corpus.py truth build | run CHAIN... | report      the truth test: known voices mixed with known bands, separated, measured against the truth
corpus.py sep FILE OUT [--chain NAME]   the voice of any recording by the chosen chain, as OUT-vocals.wav
corpus.py check STEM [--mix FILE]       is this ONLY a voice? what is left of the band, how wet, is it a person at all; one line per finding, `!` if it fails
corpus.py scan                          find the music on this computer (read only) and list what would be processed
corpus.py run [--once] [--limit N] [--rank]   the job that keeps going: new music -> where is singing -> voice -> checks -> words, sounds, notes, beat -> clips
corpus.py status                        how far it is, what was kept, the pace, how to start and stop it
corpus.py samples                       six acapellas for the listener's ears in ~/Downloads (best, middle, worst kept)
corpus.py confirm "what they said"      the listener confirmed the samples: lifts the limit of the pilot and hands clips to the own model
corpus.py export | labels               hand kept clips to the own model (its data contract) | write the timing labels for the steering layer
corpus.py start [N] | stop | mem        start every job (N listeners) | let each finish its track and end | what each process holds, against the budget
corpus.py again library|web             listen again, from the voices on disk, to everything listened to so far (after a rule or the words changed)
corpus.py realign [web|library] [acapella|all]     place the sounds of staged clips again with the aligner in use; replaced clips get new names
corpus.py superseded [--delete]         clips replaced after they were handed over: how many of the own model's analysis files are of old names
corpus.py spoken [N] [SET] [--export] | spoken status | spoken export     the accent speech sets as labelled clips for the own model's spoken shelf

Working audio lives in TEMPORARY/corpus/ (deleted when training ends); the record of every source file is in data-record/ (kept).
Neither is committed. Music on this computer is only ever read where it is: never copied, moved or changed.
It is polite to the machine: 3 threads a job, low priority, 11 GB for all its processes together; tests and other side jobs run one at a time
through a gate (guard) that waits for free memory and ends them when it runs short. Notes: research/voice/notes/data.md."""
import glob, hashlib, json, math, os, re, subprocess, sys, time, warnings

ROOT = os.path.abspath(os.path.join(__file__, "../../../..")); ME = os.path.abspath(__file__)  # this file is in research/voice/tools: four steps up is the repository
C = f"{ROOT}/models/corpus"; PY = f"{C}/.venv/bin/python"
H = f"{ROOT}/TEMPORARY/corpus"      # working audio: truth mixes, stems, clips. Deleted when training ends
REC = f"{ROOT}/data-record"         # one line per source file: what it was and what was taken from it. Kept, never committed
THREADS = os.environ.get("CORPUS_THREADS", "3")
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[k] = THREADS
# macOS keeps large blocks of memory a process has freed inside the process (1.3 GB of a listener's 3.2 GB, measured 12-28 03:45 with vmmap). With
# this setting they go back to the system at once. It is read when a process starts, so a job started without it starts itself once more with it.
_again = os.environ.get("MallocLargeCache") != "0"; os.environ["MallocLargeCache"] = "0"
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{C}/.venv") and not (len(sys.argv) > 1 and sys.argv[1] in ("setup", "mlxworker")):
    os.execv(PY, [PY, os.path.abspath(__file__), *sys.argv[1:]])
elif _again and __name__ == "__main__": os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]])
os.environ.update(TORCH_HOME=f"{C}/torch", TOKENIZERS_PARALLELISM="false", PYTORCH_ENABLE_MPS_FALLBACK="1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")
try: os.nice(10)
except OSError: pass
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), f"{ROOT}/tools"]  # the research tools beside this file (align), then the studio's tools (phones)
import numpy as np, soundfile as sf

SR = 44100
log = lambda *a: print(*a, flush=True)


# ---------------------------------------------------------------- reading, writing, small tools

def read(path, sr=SR, mono=False):
    """Any audio file as float32, stereo (n, 2) or mono (n,). The file is only read."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-f", "f32le", "-ac", "1" if mono else "2", "-ar", str(sr), "-"], capture_output=True)
    if r.returncode or not r.stdout: raise ValueError(f"cannot read {os.path.basename(path)}: {r.stderr.decode()[:160]}")
    x = np.frombuffer(bytearray(r.stdout), "f4"); return x if mono else x.reshape(-1, 2)   # one copy of the track in memory, not two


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


BUDGET = 11.   # GB for everything this job runs (the coordinator's limit, 12-28 03:05): the library's first pass first, experiments one at a time


def mine():
    """Every process of this job: (pid, what it is). The jobs of corpus.py and align.py, their MLX helpers, and test scripts named t_*.py in the scratch folder."""
    out = []
    for l in subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout.splitlines():
        pid, _, cmd = l.strip().partition(" ")
        m = re.search(r"tools/(corpus|align)\.py( [a-z]+)?( --?[a-z]+ ?[0-9a-zA-Z-]*)?|scratchpad/(t_[a-z0-9]+\.py)", cmd)
        if m and "ps -axo" not in cmd and int(pid) != os.getpid() and not re.search(r"corpus\.py (mem|status)", cmd): out.append((int(pid), (m.group(0).replace("tools/", "").replace("scratchpad/", "test ")).strip()))
    return out


def held(pid):
    """GB a process really holds (macOS `footprint`: counts the graphics chip's memory, which `ps` does not)."""
    try:
        m = re.search(r"phys_footprint: ([0-9.]+) (KB|MB|GB)", subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=20).stdout)
        return float(m.group(1)) * dict(KB=1e-6, MB=1e-3, GB=1.)[m.group(2)] if m else 0.
    except Exception: return 0.


def mem(quiet=False):
    """corpus.py mem: what every process of this job holds, and the total against the budget."""
    P = [(held(pid), pid, what) for pid, what in mine()]; tot = sum(q[0] for q in P)
    if not quiet:
        for g, pid, what in sorted(P, reverse=True): log(f"  {g:5.2f} GB  {what} ({pid})")
    log(f"{'! ' if tot > BUDGET else ''}Memory held by this job's {len(P)} processes: {tot:.1f} GB of a budget of {BUDGET:.0f} GB; free on the machine {free_memory():.0f}%.")
    return tot


SHARE = dict(main=1.6, rank=2.0, listen=2.6)   # GB each kind of job may hold before it starts itself afresh. Measured 12-28 03:20, fresh: main 0.4 rising to 1.8 with the tracks it
                                               # reads, first look 1.6, a listener 1.9 to 2.5 (the checker's spectrograms and the pitch model), separator helper 2.0 to 2.9, speech-to-text helper 1.8
BORN = time.time(); _slim_n = [0]


def slim(kind, lock):
    """Python does not give memory back, and a job that has read a few hundred tracks holds two or three times what it needs (a listener was found
    at 3.5 GB, 12-28). So a job past its share ends and starts itself again in place; the file in hand was already given back. Not in a job's
    first five minutes, so that one too large for its share cannot spin."""
    _slim_n[0] += 1
    if time.time() - BORN < 300 or _slim_n[0] % 3: return
    g = held(os.getpid())
    if g <= SHARE[kind]: return
    log(f"this job holds {g:.1f} GB (its share is {SHARE[kind]:.1f}): starting itself afresh")
    try: os.remove(f"{REC}/{lock}")
    except OSError: pass
    sys.stdout.flush(); os.execv(sys.executable, [sys.executable, ME] + sys.argv[1:])


def guard(name="experiment", start=35., floor=30., room=1.8):
    _guard(name, start, floor, room)


def _guard(name, start, floor, room):
    """For experiments and side jobs (tests, comparisons, training the aligner, the speech sets): one at a time, started only while 35% of memory is
    free and there is room in the budget, and ended by itself when less than 30% is free or the budget is passed for a minute. When it does not fit
    beside the library run, the first-look job steps aside for it (it is an hour ahead of the separator; asked only while 40 tracks or more are
    waiting) and comes back when the experiment ends."""
    import fcntl, threading, atexit
    f = open(f"{REC}/corpus-experiment.lock", "w")
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: log(f"{name}: another experiment is running; waiting for it to end"); fcntl.flock(f, fcntl.LOCK_EX)
    total = lambda: sum(held(pid) for pid, _ in mine())
    def back():
        try: os.remove(f"{REC}/STOP-rank")
        except OSError: pass
        try:
            if _alive("corpus.lock") and not os.path.exists(STOP) and not _alive("corpus-rank.lock") and any(r["status"] == "new" for r in records("library").values()): start_one("corpus-rank.lock", ["run", "--rank"], "corpus-rank.out")
        except Exception as e: log(f"! the first-look job could not be started again: {e}")
    def aside():
        if not _alive("corpus-rank.lock"): return True
        waiting = sum(1 for r in records("library").values() if r.get("status") == "ranked" and not r.get("regions_done"))
        if waiting < 40: return False
        if not os.path.exists(f"{REC}/STOP-rank"): open(f"{REC}/STOP-rank", "w").close(); log(f"{name}: the first-look job is asked to step aside while this runs ({waiting} tracks are waiting, so nothing is held up)")
        return False
    atexit.register(back); t = time.time(); k = 0
    while total() + room > BUDGET and not aside() and time.time() - t < 300: time.sleep(3)   # the first look steps aside only when the two do not fit together
    while free_memory() < start or total() + room > BUDGET:
        if k % 6 == 0: log(f"{name}: waiting, {free_memory():.0f}% of memory is free ({start:.0f}% is wanted), this job's processes hold {total():.1f} GB of {BUDGET:.0f}" + (", the first look is still needed (fewer than 40 tracks wait)" if _alive("corpus-rank.lock") else ""))
        k += 1; time.sleep(20); aside()
    def watch():
        since = None   # when the total first went over the budget (by the clock: measuring every process takes seconds, so counting rounds let a minute become two)
        while True:
            time.sleep(10)
            if free_memory() < floor: log(f"! {name} ended itself: only {free_memory():.0f}% of memory is free (under {floor:.0f}%). Run it again when there is room."); back(); os._exit(3)
            tot = total(); since = (since or time.time()) if tot > BUDGET else None
            if since: aside()
            if since and time.time() - since >= 60: log(f"! {name} ended itself: this job's processes held more than {BUDGET:.0f} GB for a minute ({tot:.1f}). Run it again when there is room."); back(); os._exit(3)
    threading.Thread(target=watch, daemon=True).start(); guard.lock = f


def experiment_running():
    import fcntl
    try:
        with open(f"{REC}/corpus-experiment.lock", "a") as f: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(f, fcntl.LOCK_UN)
        return False
    except OSError: return True


def rank_keeper():
    """The first look steps aside for experiments and is started again when they end; should one have died without doing that, the main job does it."""
    if _alive("corpus-rank.lock") or experiment_running(): return
    if not any(r["status"] == "new" for r in records("library").values()): return
    try: os.remove(f"{REC}/STOP-rank")
    except OSError: pass
    start_one("corpus-rank.lock", ["run", "--rank"], "corpus-rank.out")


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
    for k in [k for k in _sep if not k.startswith("keys:")]: del _sep[k]
    gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available(): torch.mps.empty_cache()
    torch.set_num_threads(int(THREADS)); kind, fn, stem = SEPS[name]
    if kind == "demucs":
        from demucs.pretrained import get_model
        m = get_model(fn).eval()
    else:
        import logging
        from audio_separator.separator import Separator
        if not os.path.exists(f"{C}/sep/{fn}"): raise SystemExit(f"! the separation model {fn} is not downloaded yet (models/corpus/dl_models.sh)")
        m = Separator(log_level=logging.ERROR, model_file_dir=f"{C}/sep", output_dir=f"{H}/tmp", output_format="WAV", normalization_threshold=1.0, sample_rate=SR, use_soundfile=True,
                      mdxc_params=dict(segment_size=256, override_model_segment_size=False, batch_size=int(os.environ.get("CORPUS_BATCH", "1")), overlap=int(os.environ.get("CORPUS_OVERLAP", "2")), pitch_shift=0))
        if device() == "cpu": m.torch_device = m.torch_device_cpu; m.torch_device_mps = None; m.onnx_execution_provider = ["CPUExecutionProvider"]
        m.load_model(model_filename=fn)
    _sep[name] = m; return m


ENGINE = os.environ.get("CORPUS_ENGINE", "torch")   # which program runs the RoFormer models: "torch" (audio-separator, in this tool's own Python) or "mlx"
MLXPY = f"{ROOT}/models/mlx/.venv/bin/python"       # (mlx-audio-separator: the same model files through Apple's MLX, in a helper process with its own Python)


def release():
    """Let go of every separation model: the ones in this process and the MLX helper."""
    import gc
    for k in [k for k in _sep if k.startswith("mlx:")]:
        try: _sep[k].stdin.close(); _sep[k].wait(timeout=20)
        except Exception: _sep[k].kill()
    for k in [k for k in _sep if not k.startswith("keys:")]: del _sep[k]
    gc.collect()


def _mlx(x, name):
    """One model through MLX. The helper keeps the model loaded and is handed one stretch of audio at a time as a file; it answers with the voice's file."""
    kind, fn, stem = SEPS[name]; w = _sep.get("mlx:" + name); os.makedirs(f"{H}/tmp", exist_ok=True)
    if w is None or w.poll() is not None:
        for k in [k for k in _sep if not k.startswith("keys:")]: release(); break
        if not os.path.exists(MLXPY): raise SystemExit("! the MLX environment is not there (models/mlx/.venv); run without CORPUS_ENGINE=mlx")
        w = subprocess.Popen([MLXPY, os.path.abspath(__file__), "mlxworker", fn, stem], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{H}/tmp/mlx-worker.log", "a"), text=True); _sep["mlx:" + name] = w
    fi = f"{H}/tmp/mlx-{os.getpid()}-in.wav"; sf.write(fi, x, SR, subtype="FLOAT"); w.stdin.write(json.dumps(dict(file=fi)) + "\n"); w.stdin.flush()
    while True:
        l = w.stdout.readline()
        if not l: raise RuntimeError("the MLX helper stopped (see TEMPORARY/corpus/tmp/mlx-worker.log)")
        if l.startswith("@@"): r = json.loads(l[2:]); break
    if r.get("error"): raise RuntimeError(f"MLX separator: {r['error']}")
    v, _ = sf.read(r["out"], dtype="float32", always_2d=True)
    for f in (fi, r["out"]):
        try: os.remove(f)
        except OSError: pass
    return np.repeat(v, 2, 1) if v.shape[1] == 1 else v


def mlx_worker(fn, stem):
    """The helper's side (runs under models/mlx/.venv): load the model once, then answer one line per stretch."""
    import logging
    from mlx_audio_separator import Separator
    out = f"{H}/tmp/mlx-out-{os.getpid()}"; os.makedirs(out, exist_ok=True)
    m = Separator(log_level=logging.ERROR, model_file_dir=f"{C}/sep", output_dir=out, output_format="WAV", normalization_threshold=1.0, sample_rate=SR, output_single_stem=stem.capitalize(),
                  mdxc_params=dict(segment_size=256, override_model_segment_size=False, batch_size=int(os.environ.get("CORPUS_BATCH", "1")), overlap=int(os.environ.get("CORPUS_OVERLAP", "2")), pitch_shift=0))
    m.load_model(fn)
    import mlx.core as mx
    mx.set_cache_limit(512 * 1024 ** 2); n = 0   # MLX keeps freed memory for reuse and the pile grows with every stretch of another length: capped, and emptied after each stretch
    for l in sys.stdin:
        n += 1
        try:
            q = json.loads(l); f = m.separate(q["file"]); f = [x for x in f if stem in os.path.basename(x).lower()] or f
            if not f: raise ValueError("; ".join(str(e) for _, e in getattr(m, "failed_files", [])) or "nothing came back")
            r = dict(out=f[0] if os.path.isabs(f[0]) else os.path.join(out, f[0]))
        except Exception as e: r = dict(error=f"{type(e).__name__}: {e}")
        mx.clear_cache()
        if n % 20 == 0 or n in (1, 5): print(f"{time.strftime('%H:%M')} separator, {n} stretches: memory in use {mx.get_active_memory() / 2 ** 30:.2f} GB, most so far {mx.get_peak_memory() / 2 ** 30:.2f} GB, kept for reuse {mx.get_cache_memory() / 2 ** 30:.2f} GB", file=sys.stderr, flush=True)
        sys.stdout.write("@@" + json.dumps(r) + "\n"); sys.stdout.flush()


def separate(x, name):
    """The voice stem of stereo audio x (n, 2) by one model. Same length and scale as x, so x - stem is everything else."""
    kind, fn, stem = SEPS[name]; x = np.asarray(x, "f4"); pk = float(np.abs(x).max()) + 1e-9; g = min(1., .9 / pk)
    if ENGINE == "mlx" and kind == "uvr":
        v = _mlx(x * g, name)[:len(x)] / g
        return np.pad(v, ((0, len(x) - len(v)), (0, 0))).astype("f4") if len(v) < len(x) else v.astype("f4")
    import torch
    m = _load(name)
    if kind == "demucs":
        from demucs.apply import apply_model
        w = torch.tensor(x.T * g); ref = w.mean(0); mu, sd = ref.mean(), ref.std() + 1e-8
        with torch.no_grad(): out = apply_model(m, ((w - mu) / sd)[None], device=device(), shifts=1, split=True, overlap=.25, progress=False, num_workers=0)[0]
        v = (out * sd + mu)[m.sources.index("vocals")].T.cpu().numpy() / g
    else:
        # two passes of the model over every point (windows of 8 s stepping by 4 s, cross-faded). One pass is twice as fast and measures the same on
        # the truth test, but leaves the joins between windows unblended every 8 s; cutting the windows here instead measured 1.5 to 3 dB worse. Not used.
        out = m.separate_numpy(x * g, SR); key = [k for k in out if stem in k.lower()]; _sep["keys:" + name] = sorted(out)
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


def chain(x, spec_, have=None):
    """A chain of models on stereo audio: `a+b` runs b on the result of a; `a&b` keeps what a and b agree on (both run on the same input).
    `have(name)` may give the path of a stem already made by a single model or a shorter chain on this same audio, so it is not computed twice."""
    y = x; done = ""
    for stage in spec_.split("+"):
        parts = []
        for p in stage.split("&"):
            f = have(done + p) if have else None
            parts.append(read(f)[:len(x)] if f and os.path.exists(f) else separate(y, p))
        z = parts[0]
        for p in parts[1:]: z = minmag(z, p)
        y = z; done += stage + "+"
    return y


# ---------------------------------------------------------------- the truth test: known voices in known bands
# Clean singing (GTSinger, the local singers) is mixed with real instrumentals at the levels of a record. Because the voice and the band are
# both known, what a separator leaves of the band and what it takes from the voice can be measured exactly, and the no-truth checker can be calibrated.
T = f"{H}/truth"
UNV = set("P T K CH F TH S SH HH".split())
BANDS = dict(kick=(30, 110), bass=(110, 300), mid=(300, 6000), hat=(6000, 16000))


def _wet(v, bpm, rng):
    """A dry voice with a plate-like reverb and a tempo delay, as on a record. Stereo. Returns (wet voice, description)."""
    from scipy.signal import fftconvolve, butter, sosfilt
    rt = rng.uniform(.9, 2.2); pre = rng.uniform(.015, .04); n = int((rt + .2) * SR); t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-6.9 * t / rt)[:, None]; ir = sosfilt(butter(2, [300, 8000], "bandpass", fs=SR, output="sos"), ir, axis=0)
    ir = np.concatenate([np.zeros((int(pre * SR), 2)), ir]); rv = np.stack([fftconvolve(v, ir[:, c])[:len(v)] for c in range(2)], 1)
    rl = rng.uniform(-16, -8); rv *= rms(v) / (rms(rv) + 1e-9) * 10 ** (rl / 20)
    beat = 60 / bpm; dt = beat * rng.choice([.75, .5, 1.]); fb = rng.uniform(.3, .45); dl = rng.uniform(-18, -12); d = np.zeros((len(v), 2)); k = int(dt * SR); tap = v * 10 ** (dl / 20); side = 0
    lp = butter(2, 4000, "low", fs=SR, output="sos")
    for _ in range(6):
        tap = sosfilt(lp, np.concatenate([np.zeros(k), tap])[:len(v)]); d[:, side] += tap; d[:, 1 - side] += .4 * tap; tap = tap * fb; side = 1 - side
    return np.stack([v, v], 1) + rv + d, dict(rt60=round(rt, 2), reverb_db=round(rl, 1), delay_s=round(float(dt), 3), delay_db=round(dl, 1))


def _truth_voices(rng, per=4):
    """(name, mono dry voice, labels or None). Labels: [phoneme, start s, end s] for GTSinger, where every sound is aligned by hand."""
    V = []; meta = jload(f"{ROOT}/models/own/data/dl/gts_en_meta.json", []); by = {}
    for it in meta:
        w = f"{ROOT}/models/own/data/gts/{it['wav_fn']}"
        if os.path.exists(w): by.setdefault((it["singer"], os.path.dirname(it["wav_fn"])), []).append((it, w))
    for s in sorted({k[0] for k in by}):
        G = sorted(k for k in by if k[0] == s and len(by[k]) >= 3); rng.shuffle(G)
        for g in G[:per]:
            items = sorted(by[g], key=lambda q: q[1]); a = int(rng.integers(0, max(1, len(items) - 2))); x = []; lab = []; t = 0.
            for it, w in items[a:]:
                y = read(w, mono=True); t0 = t
                for p, d in zip(it["ph"], it["ph_durs"]):
                    p = re.sub(r"\d|_en|[<>]", "", p); lab.append([p, round(t, 3), round(t + d, 3)])
                    if p == "SP" and d > .15: _hush(y, t - t0 + .04, t - t0 + d - .04)  # the room between phrases becomes true silence, so what a separator leaves there can be measured
                    t += d
                x += [y, np.zeros(int(1.2 * SR), "f4")]; t = sum(len(q) for q in x) / SR; lab.append(["SP", round(t - 1.2, 3), round(t, 3)])  # and a rest between lines, as in a house vocal
                if t > 17: break
            if t > 9: V.append((f"gts-{s}-{len(V)}", np.concatenate(x)[:int(24 * SR)], [l for l in lab if l[2] <= 24]))
    for s in ["f1", "f4", "f7", "m1", "m4", "m9"]:
        if not os.path.exists(f"{ROOT}/singers/{s}.wav"): continue
        y = read(f"{ROOT}/singers/{s}.wav", mono=True); lv = frame_db(y); q = np.convolve(lv < np.percentile(lv, 90) - 38, np.ones(7), "same") >= 7; e = np.flatnonzero(np.diff(np.concatenate([[0], q, [0]])))
        for a, b in zip(e[::2], e[1::2]): _hush(y, a * 512 / SR + .03, b * 512 / SR)
        V.append((f"local-{s}", y, None))
    return V


def _hush(y, t0, t1, fade=.02):
    a, b, k = int(t0 * SR), min(len(y), int(t1 * SR)), int(fade * SR)
    if b - a < 2 * k: return
    y[a:a + k] *= np.linspace(1, 0, k); y[b - k:b] *= np.linspace(0, 1, k); y[a + k:b - k] = 0


def _truth_bands(rng):
    """Instrumentals without any voice: sections of the studio's own starter tracks (drop, middle, quiet), plus whatever was put in truth/bands/."""
    out = f"{T}/bands"; os.makedirs(out, exist_ok=True)
    for s in sorted(glob.glob(f"{ROOT}/starters/*.song")):
        nm = os.path.basename(s)[:-5]
        if glob.glob(f"{out}/studio-{nm}-*.wav"): continue
        d = f"{H}/tmp/render-{nm}"; os.makedirs(d, exist_ok=True); subprocess.run([f"{ROOT}/bin/tt", s, d, f"{H}/tmp/none"], capture_output=True)
        if not os.path.exists(f"{d}/mix.wav"): log(f"! could not render {nm}"); continue
        x = read(f"{d}/mix.wav"); bpm = float(re.search(r"^bpm\s+([\d.]+)", open(s).read(), re.M).group(1)); L = frame_db(x.mean(1), hop=SR, win=24 * SR); o = np.argsort(L)
        for tag, i in (("drop", o[-1]), ("mid", o[len(o) // 2]), ("quiet", o[len(o) // 5])):
            if L[i] < -40: continue
            save(f"{out}/studio-{nm}-{tag}.wav", x[i * SR:(i + 24) * SR]); jsave(f"{out}/studio-{nm}-{tag}.json", dict(bpm=bpm, kind="studio"))
        subprocess.run(["rm", "-rf", d])
    return sorted(glob.glob(f"{out}/*.wav"))


def truth_build(seed=1, rounds=2, more=False):
    """36 mixes at the levels of a drop and a verse (voice from 6 dB over the band to 12 under). `more` adds 18 with the voice far in front
    (12 and 18 dB over the band, as in a breakdown), which is where clean stems come from and where the checker's bar has to be exact."""
    rng = np.random.default_rng(seed); V = _truth_voices(rng); B = _truth_bands(rng)
    if not V or not B: raise SystemExit("! no clean voices or no instrumentals to build the truth test from")
    S = []; lv = [6, 0, -6, -12]; k = 0
    if more:
        S = jload(f"{T}/set.json", []); k = len(S); lv = [12, 18, 12, 18]; rounds = 1; rng = np.random.default_rng(seed + 7)
        if k != 36: raise SystemExit(f"! the truth test has {k} mixes: `more` adds to the first 36 only once")
    for r in range(rounds):
        for i, (nm, v, lab) in enumerate(V):
            bf = B[(i * 5 + r * 3 + k) % len(B)]; bm = jload(bf[:-4] + ".json", {}); band = read(bf); n = min(len(v), len(band)); v = v[:n]; a = int(rng.integers(0, len(band) - n + 1)); band = band[a:a + n]
            wet = (i + r + int(more)) % 2 == 1; dry = np.stack([v, v], 1)
            voice, wp = _wet(v, bm.get("bpm", 126), rng) if wet else (dry, None)
            act = frame_db(v) > frame_db(v).max() - 30; va = float(np.sqrt(np.mean(np.concatenate([v[j * 512:j * 512 + 2048] for j in np.flatnonzero(act)]) ** 2)))
            vbr = lv[k % 4]; g = va / (rms(band.mean(1)) + 1e-9) / 10 ** (vbr / 20); band = band * g; mix = voice + band; sc = .89 / np.abs(mix).max()
            idn = f"{k:03d}"; save(f"{T}/mix/{idn}.wav", mix * sc); save(f"{T}/voice/{idn}.wav", voice * sc); save(f"{T}/dry/{idn}.wav", dry * sc); save(f"{T}/band/{idn}.wav", band * sc)
            S.append(dict(id=idn, voice=nm, band=os.path.basename(bf)[:-4], kind=bm.get("kind", "?"), bpm=bm.get("bpm"), vbr=vbr, wet=wp, labels=lab, seconds=round(n / SR, 2))); k += 1
    jsave(f"{T}/set.json", S); log(f"truth test built: {len(S)} mixes, {sum(s['seconds'] for s in S) / 60:.1f} minutes, {len(V)} voices, {len(B)} instrumentals")


def decompose(s, v, b, n=2048, hop=512, tb=4):
    """Split a stem into the part that is the true voice, the part that is the band, and the rest (artefacts), per block of time and pitch,
    by least squares on the spectra. Returns dict of (blocks x groups) energies, group centre Hz and the block length in frames."""
    S, V, B = spec(s, n, hop), spec(v, n, hop), spec(b, n, hop); F = S.shape[1]; e = [1]
    while e[-1] < F: e.append(min(F, max(e[-1] + 4, int(e[-1] * 1.2))))
    Tn = S.shape[0] // tb; K = len(e) - 1; o = {k: np.zeros((Tn, K)) for k in ("pv", "kept", "lost", "leak", "art", "ps")}
    for k in range(K):
        sh = lambda X: X[:Tn * tb, e[k]:e[k + 1]].reshape(Tn, -1)
        s_, v_, b_ = sh(S), sh(V), sh(B); vv = (np.abs(v_) ** 2).sum(1); bb = (np.abs(b_) ** 2).sum(1); vb = (np.conj(v_) * b_).sum(1); vs = (np.conj(v_) * s_).sum(1); bs = (np.conj(b_) * s_).sum(1)
        lam = 1e-4 * (vv + bb) + 1e-14; det = (vv + lam) * (bb + lam) - np.abs(vb) ** 2; g = (vs * (bb + lam) - vb * bs) / det; h = ((vv + lam) * bs - np.conj(vb) * vs) / det
        o["pv"][:, k] = vv; o["kept"][:, k] = np.abs(g) ** 2 * vv; o["lost"][:, k] = np.abs(1 - g) ** 2 * vv; o["leak"][:, k] = np.abs(h) ** 2 * bb
        o["art"][:, k] = (np.abs(s_ - g[:, None] * v_ - h[:, None] * b_) ** 2).sum(1); o["ps"][:, k] = (np.abs(s_) ** 2).sum(1)
    o["hz"] = np.array([(e[k] + e[k + 1]) / 2 * SR / n for k in range(K)]); o["tb"] = tb; o["hop"] = hop
    return o


def truth_measure(stem, voice, band, labels=None):
    """How a stem compares with the truth. All in dB; `left*` and `gap` are under the voice (more negative is cleaner), `lost` and `*_kept` say what the voice lost."""
    s, v, b = stem.mean(1).astype("f8"), voice.mean(1).astype("f8"), band.mean(1).astype("f8"); n = min(len(s), len(v), len(b)); s, v, b = s[:n], v[:n], b[:n]
    D = decompose(s, v, b); hz = D["hz"]; pv = D["pv"].sum() + 1e-20; tb, hop = D["tb"], D["hop"]; Tn = len(D["pv"])
    lv = frame_db(v, hop, 2048); lv = np.pad(lv, (0, max(0, Tn * tb - len(lv))), constant_values=-200)[:Tn * tb]; top = np.percentile(lv[lv > lv.max() - 40], 80)
    quiet = lv < top - 55; gapf = np.convolve(quiet, np.ones(9), "same") >= 9; gapb = gapf.reshape(Tn, tb).all(1); actb = (lv > top - 25).reshape(Tn, tb).any(1)
    m = dict(left=dB(D["leak"].sum() / pv), art=dB(D["art"].sum() / pv), lost=dB(D["lost"].sum() / pv))
    for k, (lo, hi) in BANDS.items(): m[f"left_{k}"] = dB(D["leak"][:, (hz >= lo) & (hz < hi)].sum() / pv)
    m["gap"] = dB(D["ps"][gapb].sum() / max(1, gapb.sum()) / (D["pv"][actb].sum() / max(1, actb.sum()))) if gapb.sum() >= 4 else None
    m["under"] = dB(D["leak"][actb].sum() / (D["pv"][actb].sum() + 1e-20))  # band left while the voice sounds
    # what this measurement reads when there is certainly no band: the same split against the band moved 7.3 s, which cannot be in the stem.
    # Chance alone gives it something (the stem's own errors look a little like any band); only what stands above that is real leftover band
    D0 = decompose(s, v, np.roll(b, int(7.3 * SR))); qb = (lv < top - 40).reshape(Tn, tb).all(1); pa = D["pv"][actb].sum() / max(1, actb.sum()) + 1e-20
    m["left_floor"] = dB(D0["leak"].sum() / pv); m["left_net"] = dB(max(0., D["leak"].sum() - D0["leak"].sum()) / pv + 1e-10)
    m["under_net"] = dB(max(0., D["leak"][actb].sum() - D0["leak"][actb].sum()) / (D["pv"][actb].sum() + 1e-20) + 1e-10)
    # (kept for the record, not shown: "how far was each point of the mix turned up or down, times the band there". It reads -10 dB for every separator,
    # because where the voice is much louder than the band it cannot tell a stem that holds the band from one that does not. Only phase can: the split above.)
    S_, V_, B_ = spec(s), spec(v), spec(b); X2 = np.abs(V_ + B_) ** 2; M2 = np.minimum(np.abs(S_) ** 2 / (X2 + 1e-10), 4.); lb = M2 * np.abs(B_) ** 2; pvf = np.abs(V_) ** 2; fa = np.repeat(actb, tb)[:len(lb)]; fq = np.repeat(qb, tb)[:len(lb)]
    m["mask_left"] = dB(lb.sum() / (pvf.sum() + 1e-20)); m["mask_under"] = dB(lb[:len(fa)][fa].sum() / (pvf[:len(fa)][fa].sum() + 1e-20))
    if fq.sum() >= 16: m["mask_between"] = dB(lb[:len(fq)][fq].sum() / fq.sum() / (pvf[:len(fa)][fa].sum() / max(1, fa.sum()) + 1e-20) + 1e-12)
    if qb.sum() >= 4: m["between"] = dB(max(0., D["leak"][qb].sum() - D0["leak"][qb].sum()) / qb.sum() / pa + 1e-10)  # band left where the voice is silent or only ringing
    for k, (lo, hi) in BANDS.items(): m[f"net_{k}"] = dB(max(0., D["leak"][:, (hz >= lo) & (hz < hi)].sum() - D0["leak"][:, (hz >= lo) & (hz < hi)].sum()) / pv + 1e-10)
    a = float(np.dot(s, v) / (np.dot(v, v) + 1e-20)); m["sdr"] = dB(np.dot(v, v) * a * a / (np.sum((s - a * v) ** 2) + 1e-20))
    if labels:
        tc = (np.arange(Tn) + .5) * tb * hop / SR; cons = np.zeros(Tn, bool); br = np.zeros(Tn, bool)
        for p, t0, t1 in labels:
            if p in UNV: cons |= (tc >= t0) & (tc <= t1)
            if p == "AP": br |= (tc >= t0 + .03) & (tc <= t1 - .03)
        hf = hz >= 2000
        if cons.sum() >= 3: m["cons_kept"] = dB(D["kept"][cons][:, hf].sum() / (D["pv"][cons][:, hf].sum() + 1e-20))
        if br.sum() >= 3 and D["pv"][br].sum() > 1e-9: m["breath_kept"] = dB(D["kept"][br].sum() / (D["pv"][br].sum() + 1e-20))
    return {k: (None if x is None else round(x, 1)) for k, x in m.items()}


def truth_run(names, only=None):
    """Run each chain over every truth mix (or only those whose number is in `only`), keep the stems (the checker is calibrated on them) and the measurements."""
    S = jload(f"{T}/set.json")
    if only: S = [s for s in S if int(s["id"]) in only]
    if not S: raise SystemExit("! build the truth test first: corpus.py truth build")
    tag = ("" if ENGINE == "torch" else f"@{ENGINE}") + ("" if os.environ.get("CORPUS_OVERLAP", "2") == "2" else f"@overlap{os.environ['CORPUS_OVERLAP']}")  # another engine or setting is measured as a chain of its own
    for nm in names:
        out = f"{T}/stems/{nm}{tag}"; res = jload(f"{out}/result.json", {}); os.makedirs(out, exist_ok=True); pace0 = train_pace(); t_all = 0.; sec = 0.
        for it in S:
            if it["id"] in res: continue
            wait_for_memory(); mix = read(f"{T}/mix/{it['id']}.wav"); t = time.time(); st = chain(mix, nm, None if tag else (lambda q: f"{T}/stems/{q}/{it['id']}.flac")); dt = time.time() - t
            save(f"{out}/{it['id']}.flac", st, sub="PCM_16")
            m = truth_measure(st, read(f"{T}/voice/{it['id']}.wav"), read(f"{T}/band/{it['id']}.wav"), it["labels"]); m["time"] = round(dt, 1); res[it["id"]] = m; jsave(f"{out}/result.json", res)
            t_all += dt; sec += it["seconds"]; log(f"  {nm} {it['id']} vbr {it['vbr']:+d} {'wet' if it['wet'] else 'dry'}: left {m['left']} gap {m['gap']} lost {m['lost']} sdr {m['sdr']}  ({dt:.0f} s)")
        if sec: log(f"{nm}{tag}: {sec / t_all:.1f} times faster than real time on {device() if ENGINE == 'torch' else 'the graphics chip (MLX)'}; training pace {pace0} -> {train_pace()} s/step")
        release()


def truth_remeasure():
    """Measure every saved stem again (after the measurement itself was changed); no separation is run."""
    S = jload(f"{T}/set.json", [])
    for f in sorted(glob.glob(f"{T}/stems/*/result.json")):
        res = jload(f); d = os.path.dirname(f)
        for it in S:
            if it["id"] not in res or not os.path.exists(f"{d}/{it['id']}.flac"): continue
            m = truth_measure(read(f"{d}/{it['id']}.flac"), read(f"{T}/voice/{it['id']}.wav"), read(f"{T}/band/{it['id']}.wav"), it["labels"]); m["time"] = res[it["id"]].get("time", 0); res[it["id"]] = m
        jsave(f, res); log(f"measured again: {os.path.basename(d)} ({len(res)} stems)")


def truth_report():
    S = {s["id"]: s for s in jload(f"{T}/set.json", [])}; rows = []
    cols = ["left_net", "under_net", "between", "gap", "net_kick", "net_bass", "net_mid", "net_hat", "lost", "cons_kept", "breath_kept", "art", "sdr", "left", "left_floor"]
    for f in sorted(glob.glob(f"{T}/stems/*/result.json")):
        R = jload(f); nm = os.path.basename(os.path.dirname(f))
        if len(R) < len(S): nm += f" ({len(R)}/{len(S)})"
        med = lambda c, q=50: (lambda v: float(np.percentile(v, q)) if v else float("nan"))([r[c] for r in R.values() if r.get(c) is not None])
        sp = sum(S[i]["seconds"] for i in R if i in S) / max(1e-9, sum(r["time"] for r in R.values()))
        rows.append((med("left_net"), nm, [med(c) for c in cols], med("left_net", 90), med("between", 90), sp))
    log("Truth test: what each separator leaves of the band and takes from the voice (median over the mixes, dB).")
    log("left_net, under_net (while the voice sings), between (where it is silent), kick, bass, mid, hat: band left in the stem, dB under the voice (more negative = cleaner), by least squares against the true voice and band, above what chance gives (left_floor); cannot read below about -30.")
    log("gap: everything left where the true voice is silent. lost: voice removed. kept: consonants and breaths that survive (0 = all). art: sound that is neither voice nor band.")
    log(f"{'chain':28s}" + "".join(f"{c.replace('left_', 'l_').replace('net_', '').replace('breath_', 'br_').replace('under_', 'u_').replace('mask_', 'm_').replace('between', 'btw'):>8s}" for c in cols) + "    90th   btw90  x real time")
    for _, nm, v, l90, g90, sp in sorted(rows): log(f"{nm:28s}" + "".join(f"{x:8.1f}" for x in v) + f"{l90:8.1f}{g90:8.1f}{sp:8.1f}")
    return rows


# ---------------------------------------------------------------- the checker: is this ONLY a voice? (needs no truth)
# What it looks at, each calibrated on the truth test (thresholds in GATE, how often it is wrong in notes/data.md):
#   sub      sound below the sung note while the voice sounds: a voice has nothing under its own pitch, a kick or a bass does
#   low_gap  sound under 300 Hz between phrases, against the level of the singing
#   gap      everything between phrases (breaths and reverb tails live here too, so this one is only reported)
#   leak_gap, leak_voiced   how much of the rest of the track (mix minus stem) shows up in the stem: where the band gets louder, does the stem
#            get louder with it? Between phrases on everything, under the voice on the sound between the voice's harmonics
#   second   the stem is separated once more: what the separator still takes out as "not voice"
#   tail     how long the sound rings after a phrase ends (reverb, delay)
#   flat, jump   pitch held machine-still, and notes changed without any slide: a vocoder, hard tuning, a synth lead
FPS = 100; HOPC = SR // FPS
_rm = {}


def pitch_of(x, conf=False, sr=SR):
    """Sung pitch in Hz, 100 times a second, 0 where there is none. RMVPE (made for a voice inside music) when its weights are here, else pyworld.
    With conf=True also how sure it is of a voice in each frame (0-1), which works on a full mix too."""
    import torch
    n = int(len(x) / sr * FPS) + 1; ck = f"{ROOT}/models/skin/ckpt/rmvpe.pt"; src = f"{ROOT}/models/skin/seed-vc/modules/rmvpe.py"
    if os.path.exists(ck) and os.path.exists(src):
        if "m" not in _rm:
            import importlib.util
            sp = importlib.util.spec_from_file_location("rmvpe_mod", src); mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod); torch.set_num_threads(int(THREADS))
            _rm["m"] = mod.RMVPE(ck, is_half=False, device="cpu")
        import librosa
        m = _rm["m"]; y = np.asarray(x, "f4") if sr == 16000 else librosa.resample(np.asarray(x, "f4"), orig_sr=sr, target_sr=16000); F = []; Cf = []
        PC = int(os.environ.get("CORPUS_PITCH_PIECE", "30"))   # seconds heard at a time. Shorter pieces hold less memory; with 10 or less each piece gets 1 s of run-in on both sides
        M_ = 16000 if PC <= 10 else 0
        for a in range(0, len(y), 16000 * PC):
            a0 = max(0, a - M_); seg = y[a0:a + 16000 * PC + M_]; k = min(len(y), a + 16000 * PC) // 160 - a // 160
            if len(y) - a < 1600: break
            with torch.no_grad(): hid = m.mel2hidden(m.mel_extractor(torch.from_numpy(seg).float().unsqueeze(0), center=True)).squeeze(0).cpu().numpy()
            fq = m.decode(hid, thred=.03); o = (a - a0) // 160
            F.append(fq[o:o + k]); Cf.append(hid.max(1)[o:o + k])
        f = np.concatenate(F) if F else np.zeros(0); c = np.concatenate(Cf) if Cf else np.zeros(0)
    else:
        import pyworld
        f, _ = pyworld.harvest(np.asarray(x, "f8"), SR, f0_floor=70, f0_ceil=1100, frame_period=10); c = (f > 0).astype("f4")
    f = np.pad(np.asarray(f, "f4"), (0, max(0, n - len(f))))[:n]; c = np.pad(np.asarray(c, "f4"), (0, max(0, n - len(c))))[:n]; f[(f < 60) | (f > 1400)] = 0
    return (f, c) if conf else f


def _runs(mask):
    e = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]]))); return list(zip(e[::2], e[1::2]))


class Looker:
    """Measures a stem without knowing the truth. Built once for a stretch of audio; `measure(a, b)` then judges any part of it (seconds), using
    the whole stretch to learn how much of the band comes through. `rest` is the track minus the stem when there is a track."""

    def __init__(s, stem, rest=None, f0=None, n=4096):
        x = stem.mean(1) if stem.ndim > 1 else stem; x = np.asarray(x, "f4"); s.n = n
        s.f0 = pitch_of(x) if f0 is None else np.asarray(f0, "f4"); nb_ = int(16000 / SR * n) + 1
        Sc = spec(np.pad(x, (n // 2, n // 2)), n, HOPC)[:, :nb_].astype("c8"); Tn = min(len(Sc), len(s.f0)); Sc = Sc[:Tn]; s.f0 = f0 = s.f0[:Tn]; s.Tn = Tn
        s.S = S = np.abs(Sc) ** 2; s.fr = fr = np.arange(S.shape[1]) * SR / n; s.v = v = f0 > 0; s.pt = S.sum(1)
        s.gap = gap = ~(np.convolve(v, np.ones(31), "same") > 0); s.lv = 10 * np.log10(s.pt + 1e-20)
        lim = np.minimum(.72 * f0, f0 - 30); s.under = (S * ((fr[None, :] < lim[:, None]) & (fr[None, :] > 25))).sum(1)   # sound below the sung note
        s.low = S[:, (fr > 25) & (fr < 300)].sum(1)
        ph = fr[None, :] / np.maximum(f0, 1)[:, None]; ih = (np.abs(ph - np.round(ph)) > .3) & (fr[None, :] > 150) & (fr[None, :] < 5000)
        s.between = (S * ih).sum(1); s.onh = (S * (~ih & (fr[None, :] > 150) & (fr[None, :] < 5000))).sum(1)                 # between the harmonics, and on them
        s.tb = tb = 40; s.nb = nb = Tn // tb; s.lk = s.lk0 = s.lkg = s.lkg0 = s.ride = None
        # how much of the rest of the track shows up in the stem. Where the voice is absent (between phrases, under its pitch, between its harmonics)
        # the stem should hold nothing that moves in step, wave for wave, with the rest; what does is band. Phases are compared, so a voice that
        # merely sings in time with the band does not count. The gain found there is applied to the whole block to estimate the band under the voice.
        if rest is not None and nb >= 3:
            r = rest.mean(1) if rest.ndim > 1 else rest; Rc = spec(np.pad(np.asarray(r, "f4"), (n // 2, n // 2)), n, HOPC)[:Tn, :nb_].astype("c8")
            free = gap[:, None] | (v[:, None] & ((np.abs(ph - np.round(ph)) > .3) | (fr[None, :] < lim[:, None]))); free[:, :3] = False
            e = [3]
            while e[-1] < S.shape[1]: e.append(min(S.shape[1], max(e[-1] + 8, int(e[-1] * 1.3))))
            ker = np.ones(7); cv = lambda q: np.convolve(q, ker, "same"); fv = (free & v[:, None])[:nb * tb]; gb = gap[:nb * tb, None]; vb = v[:nb * tb, None]; Sb = Sc[:nb * tb]
            def est(Rx):
                lk = np.zeros(nb); lkg = np.zeros(nb); PRx = np.abs(Rx) ** 2; Xr = (Sb * np.conj(Rx)).real
                for a_, b_ in zip(e[:-1], e[1:]):
                    P = PRx[:, a_:b_]; X = Xr[:, a_:b_]
                    # while the voice sings: the band's gain in the stem from the points the voice leaves free (between its harmonics, under its pitch), averaged
                    # over about 3 s so chance agreement cancels; where little of the band falls outside the voice the gain is pulled to zero, not guessed
                    num = (X * fv[:, a_:b_]).reshape(nb, -1).sum(1); den = (P * fv[:, a_:b_]).reshape(nb, -1).sum(1); allv = (P * vb).reshape(nb, -1).sum(1)
                    h = np.clip(cv(num) / (cv(den) + .1 * cv(allv) + 1e-20), 0, 1); lk += h ** 2 * allv
                    # between phrases everything is free
                    numg = (X * gb).reshape(nb, -1).sum(1); deng = (P * gb).reshape(nb, -1).sum(1); hg = np.clip(cv(numg) / (1.1 * cv(deng) + 1e-20), 0, 1); lkg += hg ** 2 * deng
                return lk, lkg
            s.lk, s.lkg = est(Rc[:nb * tb])
            # the same measurement against the rest moved in time, where nothing can truly agree: what chance alone gives. Only what stands above it counts
            null = [est(np.roll(Rc[:nb * tb], k, 0)) for k in (-61, -37, -17, 13, 29, 53)]; s.lk0 = np.sort([q[0] for q in null], 0)[-2]; s.lkg0 = np.sort([q[1] for q in null], 0)[-2]
            # what no comparison can see: band under the voice's own harmonics, where the separator had to open up for the voice. How loud the band is
            # there is read beside each harmonic (the rest of the track between the harmonics, spread over the harmonic); how far the separator opened
            # is the stem's share of the mix at that point. Their product, summed, is the band that rode through under the voice.
            from scipy.ndimage import uniform_filter1d
            PR = np.abs(Rc) ** 2; ihm = (free & v[:, None]).astype("f4"); hb = v[:, None] & ~free & (fr[None, :] > 60); Bh = np.zeros_like(PR)
            for wd, rows in ((31, v & (f0 < 300)), (63, v & (f0 >= 300))):
                if rows.any(): Bh[rows] = uniform_filter1d(PR[rows] * ihm[rows], wd, axis=1) / (uniform_filter1d(ihm[rows], wd, axis=1) + 1e-6)
            s.ride = (S / (S + PR + 1e-20) * Bh * hb).sum(1)
            s.pr = (np.abs(Rc) ** 2).sum(1)

    def measure(s, a=0., b=None):
        i0 = int(a * FPS); i1 = s.Tn if b is None else min(s.Tn, int(b * FPS) + 1); sl = slice(i0, i1); v = s.v[sl]; gap = s.gap[sl]; pt = s.pt[sl]; m = {}
        act = float(pt[v].mean()) if v.sum() > 20 else float(np.percentile(pt, 90)) + 1e-20
        m["voiced"] = round(float(v.mean()), 3); m["gap_share"] = round(float(gap.mean()), 3)
        if v.sum() > 20:
            m["sub"] = dB(s.under[sl][v].sum() / (pt[v].sum() + 1e-20)); m["between"] = dB(s.between[sl][v].sum() / (s.onh[sl][v].sum() + 1e-20))
        if gap.sum() > 20: m["gap"] = dB(pt[gap].mean() / act); m["low_gap"] = dB(s.low[sl][gap].mean() / act)
        if s.lk is not None:
            if v.sum() > 20: m["under"] = dB(s.ride[sl][v].sum() / (pt[v].sum() + 1e-20) + 1e-10)
            tb = s.tb; b0 = i0 // tb; b1 = max(b0 + 1, min(s.nb, -(-i1 // tb))); bl = slice(b0, b1); pv_ = s.pt[b0 * tb:b1 * tb][s.v[b0 * tb:b1 * tb]].sum() + 1e-20
            m["leak"] = dB(max(0., s.lk[bl].sum() - s.lk0[bl].sum()) / pv_ + 1e-9); m["leak_floor"] = dB(s.lk0[bl].sum() / pv_ + 1e-9)
            g = s.gap[b0 * tb:b1 * tb].sum()
            if g > 20: m["leak_gap"] = dB(max(0., s.lkg[bl].sum() - s.lkg0[bl].sum()) / g / act + 1e-9)
            if v.sum(): m["rest_level"] = dB(s.pr[sl][v].mean() / act)
        # how the sound rings after a phrase ends
        tails = []; decs = []; lv = s.lv
        for a_, b_ in _runs(s.v):
            if b_ - a_ < 15 or b_ + 45 > s.Tn or s.v[b_:b_ + 45].any() or not (i0 <= b_ <= i1): continue
            tails.append(float(np.mean(lv[b_ + 15:b_ + 45]) - np.mean(lv[b_ - 10:b_])))
            q = lv[b_ + 3:b_ + 45]; q = q[:int(np.argmax(q < q[0] - 50)) or len(q)] if (q < q[0] - 50).any() else q   # the fall is read until it has dropped 50 dB (then it is the noise floor)
            if len(q) >= 8: decs.append(float(np.polyfit(np.arange(len(q)) / FPS, q, 1)[0]))
        if tails: m["tail"] = float(np.median(tails)); m["tails"] = len(tails)
        if decs and np.median(decs) < -6.: m["decay_s"] = round(float(min(9.9, 60. / -np.median(decs))), 2)   # seconds the sound after a phrase would take to fall 60 dB at the rate it falls
        # is the pitch a person's
        if v.sum() > 50:
            st = 12 * np.log2(np.maximum(s.f0[sl], 1) / 440); still = np.zeros(len(v), bool); jumps = 0
            for a_, b_ in _runs(v):
                if b_ - a_ < 25: continue
                x = st[a_:b_]
                for i in range(0, b_ - a_ - 25):
                    w = x[i:i + 25]
                    if w.max() - w.min() < .12: still[a_ + i:a_ + i + 25] = True
                d = np.abs(x[2:] - x[:-2]); big = np.flatnonzero(d > .9)
                jumps += len([i for i in big if i >= 5 and i + 7 < len(x) and np.ptp(x[i - 5:i]) < .15 and np.ptp(x[i + 2:i + 7]) < .15])
            m["flat"] = round(float(still[v].mean()), 3); m["jumps"] = round(float(jumps / max(1., v.sum() / FPS)), 3)
        return {k: (round(x, 1) if isinstance(x, float) and k not in ("voiced", "gap_share", "flat", "jumps", "decay_s") else x) for k, x in m.items()}


def look(stem, rest=None, f0=None):
    """Measure a whole stem (mono or stereo) without knowing the truth. Returns a dict of dB values (see above)."""
    return Looker(stem, rest, f0).measure()


def truth_calibrate(bar=-27., only=None, chains=None):
    """Run the no-truth checker over the stems of the truth test (and over the true voices, which have no band left at all) and compare what it
    says with the truth. Prints how its estimate tracks the real leftover band, and for the dry gate how often it lets bleed through
    (true leftover band above `bar` dB under the voice, yet passed), how often it refuses a clean stem, and what it does with voices that carry
    reverb and delay. Measurements kept in truth/checks.json, so asking again with another bar costs nothing."""
    S = jload(f"{T}/set.json", []); K = jload(f"{T}/checks.json", {}); rows = []
    for it in S:
        i = it["id"]; mix = None
        if only and int(i) not in only: continue
        for ch in ["truth"] + sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{T}/stems/*/result.json")):
            k = f"{ch}/{i}"; f = f"{T}/voice/{i}.wav" if ch == "truth" else f"{T}/stems/{ch}/{i}.flac"
            if not os.path.exists(f) or (chains and ch not in chains): continue
            if k not in K:
                if mix is None: mix = read(f"{T}/mix/{i}.wav")
                st = read(f)[:len(mix)]; K[k] = look(st, mix[:len(st)] - st); jsave(f"{T}/checks.json", K)
            rows.append((ch, i, it["vbr"], bool(it["wet"]), -99. if ch == "truth" else jload(f"{T}/stems/{ch}/result.json")[i]["left_net"], K[k]))
    tru = np.array([r[4] for r in rows]); sep = np.array([r[0] != "truth" for r in rows]); wet = np.array([r[3] for r in rows]); g = GATE["dry"]
    lk = np.array([r[5].get("leak", -90.) for r in rows]); d = lk[sep] - tru[sep]
    log(f"{len(rows)} stems looked at ({sep.sum()} separated by {len({r[0] for r in rows}) - 1} separators, {(~sep).sum()} true voices). Truth: band left in the stem, dB under the voice (cannot read below about -30).")
    log(f"  the checker's `leak` against the truth: correlation {np.corrcoef(np.clip(lk[sep], -70, 0), tru[sep])[0, 1]:.2f}; it reads {-np.median(d):.0f} dB lower than the truth (middle half {-np.percentile(d, 75):.0f} to {-np.percentile(d, 25):.0f} dB lower); on true voices it reads {np.median(lk[~sep]):.0f} dB (worst {lk[~sep].max():.0f})")
    band = np.array([all(r[5].get(k) is None or r[5][k] <= g[k] for k in ("leak", "rest_level", "leak_gap")) for r in rows]); bad = sep & (tru > bar); good = sep & ~bad
    log(f"Band (bars: leak {g['leak']}, rest_level {g['rest_level']}, leak_gap {g['leak_gap']}), against a true bar of {bar} dB under the voice:")
    log(f"  bleed let through: {(bad & band).sum()} of {bad.sum()} stems with more band than the bar ({(bad & band).sum() / max(1, bad.sum()):.0%}); the worst stem that passed truly has {tru[sep & band].max() if (sep & band).any() else -99:.1f} dB")
    log(f"  clean stems refused: {(good & ~band).sum()} of {good.sum()} ({(good & ~band).sum() / max(1, good.sum()):.0%}; they go to the wet tier, not to waste); true voices refused: {(~sep & ~band).sum()} of {(~sep).sum()}")
    for ch in sorted({r[0] for r in rows} - {"truth"}): m_ = np.array([r[0] == ch for r in rows]); log(f"    {ch}: {(m_ & band).sum()} of {m_.sum()} stems pass")
    tl = np.array([r[5].get("tail", np.nan) if r[5].get("tail") is not None else np.nan for r in rows]); room = (tl <= g["tail"])
    log(f"Room (bar: the sound falls {-g['tail']:.0f} dB within a third of a second after a phrase; no phrase end, no pass):")
    log(f"  voices given reverb and delay that pass as dry: {(sep & wet & room).sum()} of {(sep & wet).sum()} separated ({(~sep & wet & room).sum()} of {(~sep & wet).sum()} before separation)")
    log(f"  voices with nothing added that are refused: {(sep & ~wet & ~room).sum()} of {(sep & ~wet).sum()} separated ({(~sep & ~wet & ~room).sum()} of {(~sep & ~wet).sum()} before separation)")
    full = np.array([grade(r[5], False, 1., "en")[0] == "dry" for r in rows])
    log(f"Whole dry gate: {(sep & full).sum()} of {sep.sum()} separated stems pass; of those, {(sep & full & (bad | wet)).sum()} should not have (more band than the bar, or reverb and delay added).")
    return rows


def check_file(stem_path, mix_path=None):
    """Plain-word verdict on one voice file."""
    st = read(stem_path); rest = None
    if mix_path: mx = read(mix_path); n = min(len(st), len(mx)); st = st[:n]; rest = mx[:n] - st
    m = look(st, rest); tier, why = grade(m, al=dict(sure=1.), wp=1.)
    log(f"sung pitch in {m.get('voiced', 0):.0%} of the file")
    if "leak" in m: log(f"band left in the voice: about {m['leak']} dB under it by the estimate (the checker can see down to {m['leak_floor']} dB here)")
    else: log("no full track given, so leftover band is judged only from what lies under the sung pitch and between phrases")
    log(f"sound under the sung note: {m.get('sub')} dB; low rumble between phrases: {m.get('low_gap')} dB; ring after a phrase ends: {m.get('tail')} dB")
    log(f"pitch held machine-still: {m.get('flat', 0):.0%} of the singing; notes changed without a slide: {m.get('jumps', 0)} a second")
    if tier == "dry": log("verdict: voice only, dry enough to learn the sound of a voice from")
    elif tier == "wet":
        for w in why: log(f"! {w}")
        log("verdict: usable for pitch and timing only")
    else:
        for w in why: log(f"! {w}")
        log("verdict: not usable")


# ---------------------------------------------------------------- echo: can a pass dry a voice without eating it? (truth test)
def _active(v, hop=512):
    lv = frame_db(v, hop, 2048); top = np.percentile(lv[lv > lv.max() - 40], 80); return lv > top - 25, lv < top - 55, top


def _lsd(a, b, act, n=2048, hop=512):
    """How far two recordings are apart in tone: mean difference in dB over 40 bands, on the frames where the voice sounds."""
    A, B = np.abs(spec(a, n, hop)) ** 2, np.abs(spec(b, n, hop)) ** 2; k = min(len(A), len(B), len(act)); e = np.unique(np.geomspace(3, A.shape[1], 41).astype(int))
    La = np.stack([10 * np.log10(A[:k, i:j].sum(1) + 1e-12) for i, j in zip(e[:-1], e[1:])], 1); Lb = np.stack([10 * np.log10(B[:k, i:j].sum(1) + 1e-12) for i, j in zip(e[:-1], e[1:])], 1)
    w = act[:k] ; d = np.abs(La - Lb)[w]; lo = np.maximum(La, Lb)[w] > np.max(La[w]) - 60; return float(d[lo].mean())


def truth_echo(names, only=range(18)):
    """An echo-removing pass on voices whose dry original is known. Dry voice in: how much of the voice comes back (the hard gate: level within
    1 dB while singing, the same share of the time with a sung pitch). The same voice with a known reverb and tempo delay in: how much of what
    stood between the phrases is gone, and whether the result is nearer the dry voice. `NAME~50` is NAME mixed half and half with its input."""
    S = [s for s in jload(f"{T}/set.json", []) if int(s["id"]) in only]; out = f"{T}/echo"; res = jload(f"{out}/result.json", {})
    for nm in names:
        base, _, mixp = nm.partition("~"); r = res.setdefault(nm, {})
        for it in S:
            i = it["id"]; dry = read(f"{T}/dry/{i}.wav"); wet = read(f"{T}/voice/{i}.wav") if it["wet"] else None; dm = dry.mean(1).astype("f8"); act, sil, top = _active(dm)
            for tag, x in (("dry", dry), ("wet", wet)):
                k = f"{tag}/{i}"
                if x is None or k in r: continue
                f = f"{out}/{base}/{tag}-{i}.flac"
                if not os.path.exists(f): wait_for_memory(); t = time.time(); save(f, chain(x, base), sub="PCM_24"); r.setdefault("_time", []).append([round(time.time() - t, 1), it["seconds"]])
                y = read(f)[:len(x)]
                if mixp: y = (float(mixp) * y + (100 - float(mixp)) * x) / 100
                ym, xm = y.mean(1).astype("f8"), x.mean(1).astype("f8"); ly, lx = frame_db(ym), frame_db(xm); n = min(len(ly), len(act)); a = act[:n]
                m = dict(level=round(float(10 * np.log10(np.mean(10 ** (ly[:n][a] / 10)) / np.mean(10 ** (lx[:n][a] / 10)))), 2))
                m["pitch_in"] = round(float((pitch_of(xm.astype("f4")) > 0).mean()), 3); m["pitch_out"] = round(float((pitch_of(ym.astype("f4")) > 0).mean()), 3)
                tm = truth_measure(y, dry, read(f"{T}/band/{i}.wav"), it["labels"]); m.update(lost=tm["lost"], cons_kept=tm.get("cons_kept"), breath_kept=tm.get("breath_kept"), tone=round(_lsd(ym, dm, act), 2), tone_in=round(_lsd(xm, dm, act), 2))
                g = np.convolve(sil[:n], np.ones(9), "same") >= 9
                if g.sum() >= 8: pa = np.mean(10 ** (frame_db(dm)[:n][a] / 10)); m["between_in"] = round(dB(np.mean(10 ** (lx[:n][g] / 10)) / pa), 1); m["between_out"] = round(dB(np.mean(10 ** (ly[:n][g] / 10)) / pa), 1)
                r[k] = m; jsave(f"{out}/result.json", res)
        if "keys:" + base in _sep: r["_stems"] = _sep["keys:" + base]; jsave(f"{out}/result.json", res)
    log("Echo test. Dry voice in: `level` dB change while singing (0 = untouched), `pitch` share of the time a sung pitch is found before -> after, `lost` voice removed (dB under the voice), consonants and breaths kept (0 = all), `tone` distance to the dry voice in dB.")
    log("Voice with reverb and delay in: what stands between the phrases before -> after (dB under the voice), tone distance to the dry voice before -> after. Gate: level within 1 dB and pitch share kept on dry voices.")
    for nm in names:
        r = res[nm]; med = lambda tag, c: (lambda v: float(np.median(v)) if v else float("nan"))([m[c] for k, m in r.items() if k.startswith(tag) and isinstance(m, dict) and m.get(c) is not None])
        ok = abs(med("dry", "level")) <= 1 and med("dry", "pitch_out") >= med("dry", "pitch_in") - .02
        log(f"{nm:22s} dry in: level {med('dry', 'level'):+5.1f} dB, pitch {med('dry', 'pitch_in'):.0%} -> {med('dry', 'pitch_out'):.0%}, lost {med('dry', 'lost'):5.1f}, consonants {med('dry', 'cons_kept'):5.1f}, breaths {med('dry', 'breath_kept'):5.1f}, tone {med('dry', 'tone'):.1f} dB"
            f" | wet in: level {med('wet', 'level'):+5.1f}, between phrases {med('wet', 'between_in'):5.1f} -> {med('wet', 'between_out'):5.1f} dB, tone {med('wet', 'tone_in'):.1f} -> {med('wet', 'tone'):.1f} dB, lost {med('wet', 'lost'):5.1f}"
            f" | stems {r.get('_stems')} | gate: {'passes' if ok else 'FAILS (takes too much of the voice)'}")
    return res


def truth_rules():
    """The rules for repeats, fades and filters, tried where the truth is known: the truth test's voices dry (nothing should be found), with a
    delay of known time added (it should be found, at that time), and the same after a real separation. Also made-up fades and filter sweeps on the dry voices."""
    from scipy.signal import butter, sosfilt
    S = jload(f"{T}/set.json", [])[:36]; R = dict(dry=[], wet=[], stem_dry=[], stem_wet=[]); F = dict(plain=[], fade=[], lowpass=[], sweep=[], highpass=[])
    for it in S:
        for tag, f in (("", f"{T}/voice/{it['id']}.wav"), ("stem_", f"{T}/stems/bs1296/{it['id']}.flac")):
            if not os.path.exists(f): continue
            x = read(f).mean(1); ec = echoes(x, it["bpm"]); m = ec["mask"]; sec = float(m.sum() / FPS); w = it["wet"]
            right = float((np.abs(ec["lag"][m] - w["delay_s"]) < .008).mean()) if w and m.any() else None
            dm = read(f"{T}/dry/{it['id']}.wav").mean(1).astype("f8"); act, sil, top = _active(dm, HOPC); n = min(len(m), len(sil)); lx = frame_db(x.astype("f8"), HOPC, 2048)[:n]; g = np.convolve(sil[:n], np.ones(9), "same") >= 9
            cut = None
            if g.sum() >= 8 and w: e = 10 ** (lx / 10); cut = round(dB(e[g & ~m[:n]].sum() / (e[g].sum() + 1e-20)), 1)   # what is left between the phrases once the copies are muted, against before
            real = float((m[:n] & act[:n]).sum() / max(1, act[:n].sum()))  # true singing called a copy
            R[tag + ("wet" if w else "dry")].append(dict(sec=sec, per_min=sec / (len(x) / SR) * 60, right=right, always=ec["always"], true_lag=w["delay_s"] if w else None, cut=cut, real=real))
        if it["wet"] or int(it["id"]) >= 18: continue
        # fades and filters made on purpose on the dry voices: each phrase as the rules see it
        v = read(f"{T}/dry/{it['id']}.wav").mean(1); f0 = pitch_of(v); vr = [(a / FPS, b / FPS) for a, b in _runs(np.convolve(f0 > 0, np.ones(40), "same") > 0) if b - a > 250]
        if not vr: continue
        t = np.arange(len(v)) / SR; made = dict(plain=v)
        a, b = vr[0]; ramp = np.clip((t - a) / (b - a), 0, 1); made["fade"] = v * 10 ** ((-24 + 24 * ramp) / 20)
        made["lowpass"] = sosfilt(butter(4, 1200, "low", fs=SR, output="sos"), v); made["highpass"] = sosfilt(butter(4, 900, "high", fs=SR, output="sos"), v)
        sw = np.zeros_like(v); blk_ = 2048
        for i in range(0, len(v), blk_): fc = 400 * 2 ** (4.5 * np.clip((t[i] - a) / (b - a), 0, 1)); sw[i:i + blk_] = sosfilt(butter(2, fc, "low", fs=SR, output="sos"), v[max(0, i - 4096):i + blk_])[-len(v[i:i + blk_]):]
        made["sweep"] = sw
        for k, y in made.items():
            P, _ = produced(y.astype("f4"), f0, vr if k in ("plain", "lowpass", "highpass") else vr[:1], it["bpm"]); F[k] += [dict(p, why=[w_ for w_ in grade(dict(voiced=1.), False, 1., "en", p)[1]]) for p in P]
    log("Repeats (a delay's copies), found by rule:")
    for k, nm in (("dry", "dry voices"), ("stem_dry", "dry voices after separation"), ("wet", "voices with a delay added"), ("stem_wet", "the same after separation")):
        r = R[k]
        if not r: continue
        line = f"  {nm:32s} {len(r):3d} voices: a copy found in {sum(1 for q in r if q['sec'] >= .3)}, {np.mean([q['per_min'] for q in r]):.1f} s per minute called a copy, true singing called a copy {np.mean([q['real'] for q in r]):.1%}"
        if "wet" in k: line += f"; at the true delay time {np.mean([q['right'] for q in r if q['right'] is not None] or [0]):.0%} of what was found; sound between phrases after muting {np.median([q['cut'] for q in r if q['cut'] is not None] or [0]):.1f} dB against before; always-on delay named in {sum(1 for q in r if q['always'])}, at the right time in {sum(1 for q in r if q['always'] and abs(q['always'][0] - q['true_lag']) < .008)}"
        log(line)
    log("Fades and filters made on purpose on dry voices (share of phrases the rules send to the wet tier, and why):")
    for k, r in F.items():
        if r: log(f"  {k:9s} {len(r):3d} phrases: {np.mean([bool(q['why']) for q in r]):.0%} caught   " + "; ".join(sorted({w_ for q in r for w_ in q['why']}))[:200])
    jsave(f"{T}/rules.json", dict(repeats=R, fades={k: [{kk: vv for kk, vv in q.items()} for q in r] for k, r in F.items()})); return R, F


# ---------------------------------------------------------------- the track around the voice: tempo, beats, bars, key
# Measured on the whole track before the voice is taken out. House and techno keep one tempo from start to end, so the grid is one tempo and
# one starting point fitted to every kick in the track; it then also holds in the breakdowns, where the kick is silent and most singing happens.
NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]); MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
EH = 220; EFPS = SR / EH


def _envs(y):
    """How sharply the low end (kick), the middle (clap, snare) and the top (hats) rise, about 200 times a second."""
    from scipy.signal import butter, sosfiltfilt
    out = []; n = len(y) // EH; P = 30 * SR // EH * EH; M = 2 * SR // EH * EH   # filtered in pieces of 30 s with 2 s of run-in on both sides: the same numbers as in one go
    for lo, hi in ((30, 150), (150, 4000), (7000, 16000)):                      # (the filters ring for a tenth of a second), without three copies of the whole track in memory
        sos = butter(4, [lo, hi], "bandpass", fs=SR, output="sos"); e = np.zeros(n, "f8")
        for a in range(0, n * EH, P):
            a0 = max(0, a - M); b = min(n * EH, a + P); b1 = min(len(y), b + M); z = sosfiltfilt(sos, y[a0:b1].astype("f8"))[a - a0:a - a0 + (b - a)]
            e[a // EH:b // EH] = np.sqrt((z.reshape(-1, EH) ** 2).mean(1))
        e = e / (np.percentile(e, 95) + 1e-9)
        out.append(np.clip(np.diff(np.log(e + .02), prepend=np.log(e[0] + .02)), 0, None))
    return out


def grid(x, lo=85., hi=178.):
    """Tempo and beat grid of a track. Returns dict: bpm, t0 (time of a downbeat, seconds), steady (does one tempo hold), err_ms (how far kicks sit from the grid),
    bar_sure (how clearly the bar start stands out, 1 = no evidence), and the function is exact to a few ms on a kick drum."""
    y = x.mean(1) if x.ndim > 1 else x; ek, em, eh = _envs(y); e = ek + .5 * em; n = len(e); t = np.arange(n) / EFPS
    nf = 1 << int(np.ceil(np.log2(n * 16))); E = np.abs(np.fft.rfft(e - e.mean(), nf)); fq = np.arange(len(E)) * EFPS / nf
    at = lambda f: np.interp(f, fq, E); cand = np.arange(lo, hi, .01); sc = at(cand / 60) + .5 * at(cand / 30) + .25 * at(cand / 15) + .25 * at(cand / 120); bpm = float(cand[np.argmax(sc)])
    fine = np.arange(bpm - .05, bpm + .05, .0005); bpm = float(fine[np.argmax(at(fine / 60) + .5 * at(fine / 30))]); per = 60 / bpm
    def phase(env, a, b, centre=None, span=None):
        """Where in the beat the env peaks, between seconds a and b: the shift that puts most of it on the grid."""
        d = np.arange(0, per, 1 / EFPS / 4) if centre is None else centre + np.arange(-span, span, 1 / EFPS / 4); k = np.arange(int(a / per) + 1, int(b / per) - 1)
        if len(k) < 4: return None, 0.
        v = np.array([np.interp(k * per + q, t, env).mean() for q in d]); i = int(np.argmax(v)); return float(d[i]), float(v[i] / (np.median(v) + 1e-9))
    # which moment of the beat is the kick? The low end can rise just as sharply on the off-beat (an off-beat bass), so every clear peak of the
    # low end is a candidate, and the one where the middle of the spectrum hits too (the body of a kick, a clap or snare on 2 and 4) wins
    dq = np.arange(0, per, 1 / EFPS / 4); kb = np.arange(2, int(n / EFPS / per) - 2)
    if len(kb) < 8: return dict(bpm=None)
    fold = lambda env: np.array([np.interp(kb * per + q, t, env).mean() for q in dq]); fk, fm = fold(ek), fold(em); w = max(1, int(.012 * EFPS * 4))
    fmx = np.array([np.take(fm, np.arange(i - w, i + w + 1), mode="wrap").max() for i in range(len(dq))])
    cand_i = [i for i in range(len(dq)) if fk[i] == np.take(fk, np.arange(i - 40, i + 41), mode="wrap").max() and fk[i] > .35 * fk.max()]
    scq = sorted(((fk[i] / fk.max() + fmx[i] / (fm.max() + 1e-9), i) for i in cand_i), reverse=True); d0 = float(dq[scq[0][1]])
    sure = float(fk[scq[0][1]] / (np.median(fk) + 1e-9)) * (1. if len(scq) < 2 else min(1., (scq[0][0] - scq[1][0]) / .25))
    # does one grid hold everywhere? follow the kick through the track in windows of 16 beats
    res = []
    for a in np.arange(0, n / EFPS - 16 * per, 8 * per):
        d, s_ = phase(ek, a, a + 16 * per, d0, .045)
        if d is not None and s_ > 3: res.append((a + 8 * per, d - d0))
    steady = False; err = None
    if len(res) >= 6:
        r = np.array(res); sl, ic = np.polyfit(r[:, 0], r[:, 1], 1)  # a slope means the tempo is a hair off: correct it and the start
        if abs(sl) < 2e-4: bpm = float(bpm / (1 + sl)); per = 60 / bpm; d0 = float(d0 + ic)
        rr = r[:, 1] - (sl * r[:, 0] + ic); err = float(np.percentile(np.abs(rr), 80) * 1000); steady = bool(err < 12 and abs(sl) < 2e-4)
    # the exact start of the kick: the average shape of the sound around every beat that has one, at 1 ms; the grid sits where it rises fastest
    kv = np.interp(kb * per + d0, t, ek); ks = kb[kv > .5 * np.percentile(kv, 75)]; wn = int(.035 * SR); acc = np.zeros(2 * wn); na = 0; ay = np.abs(y)
    for k_ in ks:
        c_ = int(round((d0 + k_ * per) * SR))
        if c_ - wn >= 0 and c_ + wn <= len(ay): acc += ay[c_ - wn:c_ + wn]; na += 1
    if na >= 8:
        sm = np.convolve(acc / na, np.ones(44) / 44, "same"); dd = np.diff(sm)[220:-220]; d0 += (int(np.argmax(dd)) + 220 - wn) / SR
    # which beat starts the bar: the big changes of a track (a drop, a breakdown, a new part) happen on bar starts, and mostly every 8 or 16 bars
    k = np.arange(int(d0 / per) + 1 if d0 < 0 else 0, int((n / EFPS - d0) / per) - 1); bt = d0 + k * per; nb = len(bt) - 1
    if nb < 40: return dict(bpm=round(bpm, 3), t0=round(d0 % per, 4), steady=steady, err_ms=err, bar_sure=1., beat_sure=round(sure, 2))
    S = np.abs(spec(y, 2048, 1024)) ** 2; ed = [1]
    while ed[-1] < S.shape[1]: ed.append(min(S.shape[1], int(ed[-1] * 1.5) + 2))
    B = np.log(np.stack([S[:, a:b].sum(1) for a, b in zip(ed[:-1], ed[1:])], 1) + 1e-9); ft = (np.arange(len(B)) * 1024 + 1024) / SR
    V = np.stack([B[(ft >= bt[i]) & (ft < bt[i + 1])].mean(0) if ((ft >= bt[i]) & (ft < bt[i + 1])).any() else B[0] for i in range(nb)])
    nov = np.zeros(nb)
    for i in range(8, nb - 8): nov[i] = np.abs(V[i:i + 8].mean(0) - V[i - 8:i].mean(0)).sum()
    pk = [i for i in range(9, nb - 9) if nov[i] == nov[i - 4:i + 5].max()]; pk = sorted(pk, key=lambda i: -nov[i])[:max(8, nb // 48)]
    vote = np.zeros(4)
    for i in pk: vote[i % 4] += nov[i]
    b0 = int(np.argmax(vote)); bar_sure = float(vote[b0] / (np.sort(vote)[-2] + 1e-9)); t0 = bt[b0]
    while t0 - 4 * per >= 0: t0 -= 4 * per
    return dict(bpm=round(bpm, 3), t0=round(float(t0), 4), steady=steady, err_ms=None if err is None else round(err, 1), bar_sure=round(min(bar_sure, 99.), 2), beat_sure=round(sure, 2))


def key_of(x):
    """The key a listener would name, from which notes sound longest (Krumhansl). Returns (name, how sure 0-1)."""
    from scipy.signal import resample_poly
    y = resample_poly((x.mean(1) if x.ndim > 1 else x).astype("f4"), 1, 4); sr = SR // 4; n = 8192; S = np.abs(spec_sr(y, n, 2048)) ** 2; fr = np.arange(S.shape[1]) * sr / n; ok = (fr > 55) & (fr < 2000)
    pc = np.round(12 * np.log2(fr[ok] / 261.626)).astype(int) % 12; ch = np.zeros(12)
    P = S[:, ok] / (S[:, ok].sum(1, keepdims=True) + 1e-12)
    for c in range(12): ch[c] = P[:, pc == c].sum()
    best = sorted(((float(np.corrcoef(np.roll(p, r), ch)[0, 1]), r, mi) for r in range(12) for mi, p in ((0, MAJ), (1, MIN))), reverse=True)
    return f"{NOTE[best[0][1]]} {'minor' if best[0][2] else 'major'}", round(best[0][0], 3)


def spec_sr(x, n, hop):
    from scipy.signal import stft
    return stft(x, nperseg=n, noverlap=n - hop, window="hann", padded=False, boundary=None)[2].T


def beat_pos(t, g):
    """A moment against the grid: (beat in the bar 0-4, ms away from the nearest sixteenth, late is positive)."""
    per = 60 / g["bpm"]; b = (t - g["t0"]) / per; s = b * 4; return round(float(b % 4), 3), round(float((s - round(s)) * per / 4 * 1000), 1)


# ---------------------------------------------------------------- the record: every source file, what it is, what was taken from it
AUDIO = (".mp3", ".aiff", ".aif", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus", ".wma")
HOME = os.path.expanduser("~")
TAKES = ("neural test", "skin test", "muse test", "own model", "cast", "steer test", "acapella check", "voice checkpoint", "voice test")  # the studio's own listening files
PRUNE = {"Library", "node_modules", "Applications", "Pictures", "Public", ".Trash", "__pycache__", "site-packages", "TEMPORARY", "data-record"}


def records(name):
    """The record of one source as {key: line}. One JSON line per source file, kept in data-record/NAME.jsonl."""
    R = {}
    try:
        for l in open(f"{REC}/{name}.jsonl"):
            if l.strip(): r = json.loads(l); R[r["key"]] = r
    except FileNotFoundError: pass
    return R


def _tx(name, fn):
    """Read the record, let fn change it, write it: all under one lock, so several jobs can share a record."""
    import fcntl
    os.makedirs(REC, exist_ok=True)
    with open(f"{REC}/{name}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX); cur = records(name); out = fn(cur)
        with open(f"{REC}/{name}.jsonl.tmp", "w") as f:
            for r in cur.values(): f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(f"{REC}/{name}.jsonl.tmp", f"{REC}/{name}.jsonl"); return out


def records_save(name, R, only=None):
    """Write the record. With `only` (lines this process changed) just those lines are replaced in what is on disk, so the jobs that look for singing,
    pull voices out and listen to them can work on the same record without undoing each other. Without it the whole record is replaced."""
    def fn(cur):
        if only is None: cur.clear(); cur.update(R)
        else:
            for r in only: cur[r["key"]] = r
    _tx(name, fn)


def claim(name, key, secs=1200, make=None):
    """This process takes one track for itself. Returns its record as it is now, or None when another running job holds it.
    `make`: the record to start from when the file has none yet."""
    def fn(cur):
        r = cur.get(key)
        if not r and make: r = cur[key] = make
        b = r.get("busy") if r else None
        if not r: return None
        if b and b[0] != os.getpid() and time.time() - b[1] < secs:
            try: os.kill(b[0], 0); return None
            except OSError: pass
        r["busy"] = [os.getpid(), round(time.time())]; return r
    return _tx(name, fn)


def give_back(name, r):
    r.pop("busy", None); records_save(name, {}, only=[r])


def seconds_of(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True)
    try: return float(r.stdout.strip())
    except ValueError: return 0.


def _audio_under(top, skip=()):
    for d, dirs, files in os.walk(top):
        dirs[:] = [q for q in dirs if not q.startswith(".") and q not in PRUNE and not q.endswith((".photoslibrary", ".app", ".musiclibrary", ".venv")) and os.path.join(d, q) not in skip and "voice memo" not in q.lower()]
        for f in files:
            if f.lower().endswith(AUDIO) and not f.startswith("."): yield os.path.join(d, f)


def kind_of(name_key):
    """A file that says it is an acapella is taken as one: no separation, but every check still applies."""
    return "acapella" if re.search(r"\bac+ap+el+a\b|\ba cap+el+a\b|\bacap\b|\bvocals? only\b", name_key) else "track"


def scan(quiet=False):
    """Find the music on this computer. ~/Music is taken into the record (data-record/library.jsonl); other folders with music are only counted
    and listed (data-record/other-folders.json) until someone confirms them. Nothing is opened for writing, moved or copied."""
    R = records("library"); skip = {f"{HOME}/Music/Nightingale", ROOT}; seen = set(); new = 0; names = {}; changed = []
    for r in R.values():
        if r.get("status") != "gone": names.setdefault((r.get("name_key"), round(r.get("seconds", 0) / 3)), r["key"])
    for p in sorted(_audio_under(f"{HOME}/Music", skip)):
        try: st = os.stat(p)
        except OSError: continue
        key = hashlib.sha1(p.encode()).hexdigest()[:12]; seen.add(key); r = R.get(key)
        if r and r.get("bytes") == st.st_size and r.get("mtime") == int(st.st_mtime): continue
        sec = seconds_of(p); nk = re.sub(r"[^a-z0-9]+", " ", re.sub(r"^\d+[\s._-]+", "", os.path.splitext(os.path.basename(p))[0].lower())).strip()
        r = dict(key=key, path=p, bytes=st.st_size, mtime=int(st.st_mtime), seconds=round(sec, 1), name_key=nk, kind=kind_of(nk), status="new", found=time.strftime("%Y-%m-%d %H:%M")); new += 1
        if sec < 60: r["status"] = "skip: shorter than a minute"
        elif sec > 1200: r["status"] = "skip: longer than 20 minutes (a mix of many tracks)"
        elif any(os.path.basename(p).lower().startswith(t) for t in TAKES): r["status"] = "skip: one of the studio's own takes"
        else:
            dup = names.get((nk, round(sec / 3)))
            if dup and dup != key: r["status"] = f"skip: same track as {dup}"
            else: names[(nk, round(sec / 3))] = key
        R[key] = r; changed.append(r)
    for k, r in R.items():
        if k not in seen and r.get("status") in ("new",): r["status"] = "gone"; changed.append(r)
    if changed: records_save("library", R, only=changed)
    # everything else under the home folder: counted, not touched
    other = {}
    for top in sorted(os.listdir(HOME)):
        d = f"{HOME}/{top}"
        if top.startswith(".") or top in PRUNE or top == "Music" or not os.path.isdir(d): continue
        for p in _audio_under(d, skip):
            if any(os.path.basename(p).lower().startswith(t) for t in TAKES): continue
            try:
                if os.path.getsize(p) < 1_500_000: continue  # under about a minute of audio
            except OSError: continue
            k = os.path.dirname(p); other[k] = other.get(k, 0) + 1
    other = {k.replace(HOME, "~"): v for k, v in sorted(other.items(), key=lambda q: -q[1]) if v >= 5}; jsave(f"{REC}/other-folders.json", other)
    if not quiet:
        st = {}
        for r in R.values(): k = "skip: a second copy of a track already listed" if r["status"].startswith("skip: same track") else r["status"]; st[k] = st.get(k, 0) + 1
        todo = [r for r in R.values() if r["status"] in ("new", "ranked")]
        log(f"Music folder: {len(R)} audio files in the record, {new} new or changed. To process: {len(todo)} tracks, {sum(r['seconds'] for r in todo) / 3600:.1f} hours.")
        for k, v in sorted(st.items(), key=lambda q: -q[1]): log(f"  {v:5d}  {k}")
        if other: log(f"Other folders with 5 or more music files (not touched; listed in data-record/other-folders.json): {len(other)} folders, {sum(other.values())} files")
    return R


# ---------------------------------------------------------------- where someone sings: a cheap first look at a whole track
def activity(path):
    """Per 10 ms: the sung pitch a voice-in-music model hears in the full mix of a file, and how sure it is. Light: no separation, 16 kHz mono."""
    return pitch_of(read(path, sr=16000, mono=True), conf=True, sr=16000)


def regions(f0, conf, sure=.5, least=4., pad=1.5, join=4., most=45.):
    """Stretches of a track with singing, as (start, end) in seconds: where the model is sure of a voice at least a third of the time over 3 s."""
    v = ((conf > sure) & (f0 > 0)).astype("f4"); d = np.convolve(v, np.ones(300) / 300, "same") > .3; R = [[a / FPS, b / FPS] for a, b in _runs(d)]; M = []
    for a, b in R:
        if M and a - M[-1][1] < join: M[-1][1] = b
        else: M.append([a, b])
    out = []
    for a, b in M:
        if b - a < least: continue
        a, b = max(0., a - pad), min(len(f0) / FPS, b + pad)
        while b - a > most * 1.3:  # long stretches are cut where the voice is least present, so memory stays small
            w = v[int((a + most * .6) * FPS):int((a + most) * FPS)]; k = int(np.argmin(np.convolve(w, np.ones(100) / 100, "same"))) / FPS + a + most * .6; out.append((round(a, 2), round(k, 2))); a = k
        out.append((round(a, 2), round(b, 2)))
    return out


# ---------------------------------------------------------------- what the producer did to the voice: repeats, fades, filters
# The aim (the listener's words): "just straight up the voice". A delay's repeats, a fade and a filter sweep are found by rule, because no model
# removes them without taking the voice with them (see the echo test in notes/data.md). What can be cut is cut; what cannot goes to the wet tier.
def _bandpass(x, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), x).astype("f4")


def echoes(sm, bpm=None, thr=.5, win=.12):
    """Delay repeats: what was just sung coming back quieter after a fixed time. A repeat is the same wave again, so it is found by laying the voice
    over itself moved by the delay time: where the two agree wave for wave and the later one is quieter, the later one is a copy.
    Lags tried: the tempo's sixteenth to dotted quarter when the tempo is known, plus any sharp peak in the voice's likeness to itself.
    Returns dict: mask (per 10 ms: this moment is mostly a copy), lag (s per frame, 0 where none), drop (dB per repeat), always (lag, likeness) if the
    whole stretch is like itself at one sharp lag (a delay that is on all the time), lags."""
    from scipy.signal import hilbert
    from scipy.ndimage import median_filter
    z = _bandpass(sm, 300, 3500).astype("f8"); n = len(z); nfr = n // HOPC; out = dict(mask=np.zeros(nfr, bool), lag=np.zeros(nfr, "f4"), drop=None, always=None, lags=[])
    if n < SR: return out
    nf = 1 << int(np.ceil(np.log2(2 * n))); r = np.fft.irfft(np.abs(np.fft.rfft(z, nf)) ** 2)[:int(1.1 * SR)]; r = r / (r[0] + 1e-20)
    e1 = np.abs(hilbert(r))[:len(r) // 44 * 44].reshape(-1, 44).max(1); bg = median_filter(e1, 161, mode="nearest"); ratio = e1 / (bg + .004)  # per ms: likeness, and how far it stands out from the 80 ms around it
    lags = []
    if bpm: lags = [60 / bpm * q for q in (.25, 1 / 3, .375, .5, 2 / 3, .75, 1., 1.5) if .07 <= 60 / bpm * q <= 1.]
    pk = [i for i in range(70, len(e1) - 5) if e1[i] == e1[max(0, i - 8):i + 9].max() and e1[i] >= .04 and ratio[i] >= 3.]
    for i in sorted(pk, key=lambda i: -e1[i])[:3]:
        if all(abs(i / 1000 - L) > .008 for L in lags): lags.append(i / 1000)
    if pk: i = max(pk, key=lambda i: e1[i]); out["always"] = (round(i / 1000, 4), round(float(e1[i]), 3)) if e1[i] >= .08 else None
    out["lags"] = [round(L, 4) for L in lags]
    w = int(win * SR); c2 = np.concatenate([[0.], np.cumsum(z * z)]); t0 = np.arange(nfr) * HOPC; t1 = np.minimum(t0 + w, n); E = c2[t1] - c2[t0]; floor = np.percentile(E, 95) * 10 ** (-45 / 10)
    best = np.zeros(nfr); drops = []
    for L in lags:
        for d in range(-198, 199, 22):  # the delay may be a few ms off the grid: +-4.5 ms in steps of half a ms
            K = int(round(L * SR)) + d
            if K >= n - w: continue
            pr = np.zeros(n); pr[K:] = z[K:] * z[:-K]; cp = np.concatenate([[0.], np.cumsum(pr)]); num = cp[t1] - cp[t0]
            a0 = np.maximum(t0 - K, 0); a1 = np.maximum(t1 - K, 0); Eb = c2[a1] - c2[a0]; ok = (t0 >= K) & (E > floor) & (Eb > floor)
            c = np.where(ok, num / np.sqrt(E * Eb + 1e-30), 0.); q = 10 * np.log10((E + 1e-30) / (Eb + 1e-30)); hit = (c >= thr) & (q <= -2.) & (c > best)
            best[hit] = c[hit]; out["lag"][hit] = L; out["mask"] |= hit
            if hit.sum() > 5: drops += list(q[hit])
    # a copy lasts as long as a word: single frames are chance
    m = out["mask"]
    for a, b in _runs(m):
        if b - a < 6: m[a:b] = False
    out["lag"][~m] = 0; out["drop"] = round(float(np.median(drops)), 1) if drops and m.any() else None
    return out


ECHO_ON = os.environ.get("CORPUS_ECHO", "0") == "1"   # the repeat finder failed its truth test (12-28: on dry voices it called 3.5 s a minute a copy and flagged
                                                      # every plain phrase; a held, fading note is its own copy at any delay). Off until it passes: nothing is cut
                                                      # out of a clip and no clip is graded on it. `corpus.py truth rules` is the test; CORPUS_ECHO=1 tries it.


def produced(stem, f0, clips, bpm=None):
    """What the producer did to the voice in one stretch, per clip. clips: [(start, end)] in seconds of the stretch. Returns (list of dicts, gain per sample):
    echo_s (seconds of repeats standing alone, which are cut out), echo_next (a repeat runs straight into the next sung words), echo_always,
    ramp_db (the level over the phrase goes steadily up or down: a fade), top_hz (how high the voice's spectrum reaches), top_ref (the same for the
    stretch's other phrases), sweep_oct (the top moves while the voice sings: a filter sweep), thin (the lowest part of the voice is missing: a high-pass)."""
    sm = stem.mean(1) if stem.ndim > 1 else stem; nfr = len(sm) // HOPC
    ec = echoes(sm, bpm) if ECHO_ON else dict(mask=np.zeros(nfr, bool), lag=np.zeros(nfr, "f4"), drop=None, always=None, lags=[]); v = (f0 > 0)[:len(ec["mask"])]; em = ec["mask"][:len(v)]; n = len(v)
    # how high each sung moment reaches: the highest third-octave within 45 dB of the loudest one
    S = np.abs(spec(np.pad(sm, (1024, 1024)), 2048, HOPC)[:n]) ** 2; fr = np.arange(S.shape[1]) * SR / 2048; ed = 100 * 2 ** (np.arange(0, 23) / 3.); ed = ed[ed < 17000]
    B = np.stack([S[:, (fr >= a) & (fr < b)].sum(1) for a, b in zip(ed[:-1], ed[1:])], 1); cb_ = np.sqrt(ed[:-1] * ed[1:]); k = 15; Bs = np.stack([np.convolve(B[:, j], np.ones(k) / k, "same") for j in range(B.shape[1])], 1)
    Ld = 10 * np.log10(Bs + 1e-14); pk = Ld.max(1); top = np.array([cb_[np.flatnonzero(Ld[i] > pk[i] - 45).max()] for i in range(len(Ld))]); lv = 10 * np.log10(Bs.sum(1) + 1e-14)
    f0i = np.maximum(f0[:n], 1.); lowpart = np.array([Ld[i, (cb_ > .7 * f0i[i]) & (cb_ < 2.3 * f0i[i])].max() if v[i] and ((cb_ > .7 * f0i[i]) & (cb_ < 2.3 * f0i[i])).any() else pk[i] for i in range(len(Ld))]) - pk
    out = []; tops = []
    for a, b in clips:
        i0, i1 = int(a * FPS), min(n, int(b * FPS)); vv = v[i0:i1] & ~em[i0:i1]; m = dict(echo_s=0., echo_next=False, echo_always=ec["always"], echo_drop=ec["drop"])
        runs = _runs(em[i0:i1]); m["echo_s"] = round(sum(q - p_ for p_, q in runs) / FPS, 2); lg = ec["lag"][i0:i1][em[i0:i1]]; m["echo_lag"] = round(float(np.median(lg)), 3) if len(lg) else (ec["always"][0] if ec["always"] else None)
        for p_, q in runs:  # does real singing start right where a copy ends? then the copies were still going when the singer came back in
            nx = np.flatnonzero(vv[q:q + 10])
            if len(nx) and q < i1 - i0 - 5: m["echo_next"] = True
        if vv.sum() >= 30:
            idx = np.flatnonzero(vv); t = idx / FPS; l = lv[i0:i1][idx]; ch = [np.median(l[(t >= c) & (t < c + .5)]) for c in np.arange(0, t[-1], .5) if ((t >= c) & (t < c + .5)).sum() >= 8]
            if len(ch) >= 4:
                ch = np.array(ch); sl = np.polyfit(np.arange(len(ch)), ch, 1)[0]; fit = np.corrcoef(np.arange(len(ch)), ch)[0, 1]; m["ramp_db"] = round(float(sl * (len(ch) - 1)), 1); m["ramp_fit"] = round(float(fit), 2)
            tp = np.log2(top[i0:i1][idx]); m["top_hz"] = int(2 ** np.median(tp)); tops.append((b - a, np.median(tp)))
            q = [np.median(tp[(t >= c) & (t < c + .3)]) for c in np.arange(0, t[-1], .3) if ((t >= c) & (t < c + .3)).sum() >= 8]; m["sweep_oct"] = round(float(max(q) - min(q)), 2) if len(q) >= 3 else 0.
            m["thin"] = round(float(np.median(lowpart[i0:i1][idx])), 1)
        out.append(m)
    ref = float(np.percentile([t for _, t in tops], 75)) if tops else None
    for m in out:
        if ref is not None and "top_hz" in m: m["top_ref"] = int(2 ** ref)
    # the gain that takes the free-standing repeats out: zero on them, with 15 ms slopes
    g = np.ones(n); g[em] = 0.; kk = 3; g = np.convolve(np.minimum.reduce([np.roll(g, j) for j in range(-1, 2)]), np.ones(kk) / kk, "same")
    gain = np.interp(np.arange(len(sm)) / HOPC, np.arange(n), g).astype("f4") if em.any() else None
    return out, gain


def same_line(fa, fb, least=.7):
    """Is one clip the same sung sample as another (a looped phrase)? Their pitch curves are laid over each other at every shift up to a second;
    the same recording agrees within a quarter tone almost everywhere, two performances of the same line do not. Returns the best share 0-1."""
    a = np.where(fa > 0, 12 * np.log2(np.maximum(fa, 1) / 440), np.nan); b = np.where(fb > 0, 12 * np.log2(np.maximum(fb, 1) / 440), np.nan)
    if len(a) > len(b): a, b = b, a
    if len(a) < 150 or len(a) < least * len(b): return 0.
    best = 0.; va = np.isfinite(a)
    for sh in range(-100, len(b) - len(a) + 101, 3):
        i0 = max(0, -sh); i1 = min(len(a), len(b) - sh)
        if i1 - i0 < .8 * len(a): continue
        x = a[i0:i1]; y = b[i0 + sh:i1 + sh]; both = np.isfinite(x) & np.isfinite(y); either = np.isfinite(x) | np.isfinite(y)
        if both.sum() < 100: continue
        sc = float((np.abs(x[both] - y[both]) < .5).sum() / max(1, either.sum())); best = max(best, sc)
    return best


# ---------------------------------------------------------------- who sings: one id per voice, and whether it is a woman or a man
SPKM = f"{ROOT}/models/cast/spk/campplus.onnx"  # CAM++, the speaker model the own model uses too: 192 numbers that say whose voice a recording is
_E = {}


def voiceprint(y):
    """Whose voice: the CAM++ embedding (length 1) of mono 44.1 kHz audio, made the way research/voice/tools/own.py makes it so the two agree. None without the model file."""
    if not os.path.exists(SPKM) or len(y) < SR // 2: return None
    from scipy.signal import resample_poly
    if "s" not in _E:
        import onnxruntime as ort
        o = ort.SessionOptions(); o.log_severity_level = 3; o.intra_op_num_threads = 1; _E["s"] = ort.InferenceSession(SPKM, o, providers=["CPUExecutionProvider"])
        mel = lambda f: 1127 * np.log(1 + f / 700); e = np.linspace(mel(20), mel(8000), 82); f = mel(np.arange(256) * 16000 / 512); W = np.zeros((80, 256))
        for i in range(80): l, c, r = e[i:i + 3]; W[i] = np.clip(np.minimum((f - l) / (c - l), (r - f) / (r - c)), 0, None)
        _E["mel"] = W
    x = resample_poly(np.asarray(y, "f8"), 160, 441); x = x / (np.abs(x).max() + 1e-9) * .5; x = x[:16000 * 20]; k = 1 + (len(x) - 400) // 160
    F = x[np.arange(400)[None] + 160 * np.arange(k)[:, None]]; F = F - F.mean(1, keepdims=True)
    F = np.concatenate([F[:, :1] * .03, F[:, 1:] - .97 * F[:, :-1]], 1) * (.5 - .5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** .85
    M = np.log(np.maximum((np.abs(np.fft.rfft(F, 512, axis=1)[:, :256]) ** 2) @ _E["mel"].T, 1.19e-7)); M = (M - M.mean(0)).astype(np.float32)
    v = _E["s"].run(None, {"x": M[None]})[0][0]; return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


def _known_voices(per=40):
    """Voices whose sex is known: the local singers (f1.., m1..) and GTSinger's (Alto, Soprano: women; Tenor, Bass: men). {name: (sex, embeddings)}"""
    out = {}; rng = np.random.default_rng(3)
    for f in sorted(glob.glob(f"{ROOT}/singers/[fm]*.wav")):
        nm = os.path.basename(f)[:-4]
        if nm.endswith("v"): continue
        y = read(f, mono=True); E = [voiceprint(y[a:a + 10 * SR]) for a in range(0, max(1, len(y) - 5 * SR), 10 * SR)][:per]; E = [e for e in E if e is not None]
        if E: out["local-" + nm] = (nm[0], np.array(E))
    for d in sorted(glob.glob(f"{ROOT}/TEMPORARY/own/data/feat*/*-*-[0-9]")):
        nm = os.path.basename(d); sx = "f" if re.search("Alto|Soprano|Mezzo", nm) else "m" if re.search("Tenor|Bass|Baritone", nm) else None; F = sorted(glob.glob(f"{d}/*.emb.npy"))
        if not sx or not F: continue
        E = np.array([np.load(f) for f in rng.choice(F, min(per, len(F)), replace=False)]); E = E[np.abs(E).sum(1) > 0]
        if len(E): out[nm] = (sx, E)
    return out


def _lda(X, y, shrink=.3):
    m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0); Xc = np.concatenate([X[y == 0] - m0, X[y == 1] - m1]); C = Xc.T @ Xc / len(Xc); C = (1 - shrink) * C + shrink * np.trace(C) / len(C) * np.eye(len(C))
    w = np.linalg.solve(C, m1 - m0); b = -w @ (m0 + m1) / 2; return w, b


def voices_fit():
    """Fit and check the two things a voiceprint is used for. (1) woman or man: a line through the voiceprints of voices whose sex is known, checked on each
    voice in turn without it. (2) is it the same singer: how alike two clips of one voice are against two clips of different voices, which sets the
    bar for merging. Saved in models/corpus/voices.json."""
    K = _known_voices(); names = sorted(K); X = np.concatenate([K[n][1] for n in names]); y = np.concatenate([np.full(len(K[n][1]), K[n][0] == "m") for n in names]).astype(int); who = np.concatenate([np.full(len(K[n][1]), i) for i, n in enumerate(names)])
    log(f"{len(names)} voices of known sex ({sum(1 for n in names if K[n][0] == 'f')} women, {sum(1 for n in names if K[n][0] == 'm')} men), {len(X)} clips")
    P = np.zeros(len(X))
    for i in range(len(names)):
        w, b = _lda(X[who != i], y[who != i]); P[who == i] = 1 / (1 + np.exp(-(X[who == i] @ w + b)))
    sc = np.std(np.log(P / (1 - P) + 1e-12)) if False else 1.
    per_voice = np.array([P[who == i].mean() for i in range(len(names))]); truth = np.array([K[n][0] == "m" for n in names]); sure = np.abs(per_voice - .5) >= .35
    log(f"woman or man, each voice judged without having been seen: {((per_voice > .5) == truth)[sure].mean():.0%} right of the {sure.sum()} it is sure of; unsure (called unknown) on {(~sure).sum()} of {len(names)}; per clip {((P > .5) == y).mean():.0%} right")
    w, b = _lda(X, y)
    # same singer or not: likeness (cosine) between clips of one voice and of two voices
    cen = np.array([K[n][1].mean(0) for n in names]); same = np.concatenate([(K[n][1] @ K[n][1].T)[np.triu_indices(len(K[n][1]), 1)] for n in names]); rng = np.random.default_rng(1); diff = []
    for _ in range(4000):
        i, j = rng.choice(len(names), 2, replace=False); diff.append(float(K[names[i]][1][rng.integers(len(K[names[i]][1]))] @ K[names[j]][1][rng.integers(len(K[names[j]][1]))]))
    diff = np.array(diff); grid_ = np.linspace(.1, .9, 81); err = [(same < t).mean() + (diff >= t).mean() for t in grid_]; t = float(grid_[int(np.argmin(err))])
    log(f"same singer or not, clip against clip: likeness {np.median(same):.2f} within one voice, {np.median(diff):.2f} between two; at a bar of {t:.2f}, {(same < t).mean():.1%} of same-voice pairs fall under it and {(diff >= t).mean():.1%} of different-voice pairs pass it")
    jsave(f"{C}/voices.json", dict(w=[round(float(q), 5) for q in w], b=round(float(b), 5), bar=round(t, 2), voices=len(names), made=time.strftime("%Y-%m-%d %H:%M"))); return t


def sex_of(E, f0_med=None):
    """'f', 'm' or 'unknown' for one singer, from the voiceprints of their clips (and the middle of their sung pitch as a cross-check). Never a guess: unknown unless clear."""
    V = jload(f"{C}/voices.json")
    if not V or E is None or not len(E): return "unknown", None
    p = float(np.mean(1 / (1 + np.exp(-(np.asarray(E) @ np.array(V["w"]) + V["b"])))))
    sx = "m" if p >= .85 else "f" if p <= .15 else "unknown"
    if f0_med and ((sx == "f" and f0_med < 140) or (sx == "m" and f0_med > 370)): sx = "unknown"   # the pitch says otherwise
    return sx, round(p, 3)


def singers_of(E, bar=None):
    """Which clips are the same voice: clips are joined, most alike first, while the two groups' average likeness stays over the bar. Returns a group number per clip."""
    bar = bar or (jload(f"{C}/voices.json") or {}).get("bar", .5); n = len(E); lab = list(range(n)); G = {i: [i] for i in range(n)}; S = np.asarray(E) @ np.asarray(E).T
    while len(G) > 1:
        ks = sorted(G); best = (-1, None)
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                v = S[np.ix_(G[a], G[b])].mean()
                if v > best[0]: best = (v, (a, b))
        if best[0] < bar: break
        a, b = best[1]; G[a] += G.pop(b)
    for k, g in enumerate(sorted(G.values(), key=lambda g: -len(g))):
        for i in g: lab[i] = k
    return lab


# ---------------------------------------------------------------- from a stretch of singing to labelled clips
# GATE: the bars a clip has to clear. Set on the truth test (corpus.py truth calibrate) and by the listener's ratings of the "acapella check" files.
GATE = dict(
    # tier "dry": voice only, nothing audible behind it, no room: trains everything. Set on the truth test (truth calibrate): `leak` reads about 14 dB
    # under the real leftover band and wanders 5 dB either way, so the bar sits where no stem with more band than 27 dB under the voice got through;
    # the voice may not be buried (rest_level: the band at most 9 dB over it), because there the estimate is least sure and the separator works hardest;
    # the sound must die away after a phrase (tail), and a clip with no phrase end to measure cannot be shown to be dry.
    dry=dict(leak=-42., rest_level=9., leak_gap=-45., tail=-40., sub=-24., between=-9.),
    # tier "wet": the voice is clearly in front: trains pitch, timing and expression only. On real records `leak` reads higher than on the truth test,
    # because the voice's own reverb and delay are split between the stem and the rest and move in step: the stem the listener called "pretty good"
    # read -28. So this bar is set by that ear, not by the truth test.
    wet=dict(leak=-24., sub=-15.),
    words=.55, sure_dry=.5, sure_wet=.35, match_wet=1.3, match_dry=2., flat=.45, jumps=.8,   # match: on 60 library clips the words heard read 2.9 (5% under 1.15), another clip's words 1.5
    match_wet2=2., match_dry2=2.5,   # the same two bars when the speech recogniser listens along (12-28 03:35, 60 library clips): the words heard read 5.3, another clip's words 1.4;
                                     # at 2.0 95% of right words stay and 18% of wrong ones get through (alone at 1.3: 93% and 65%); at 2.5: 87% and 8%
    ramp=12., top=3000., sweep=1.6, thin=-25.)   # a fade over the phrase (dB), the voice's top (Hz), a moving filter (octaves), a missing bottom (dB)
LANGS = ("en", "es", "it", "de", "fr", "zh", "ja", "ko", "ru")  # what the own model has a place for


def grade(m, al=None, wp=None, lang="en", prod=None):
    """Tier of a clip from its measurements: ("dry" | "wet" | None, [why not dry / why dropped]). al False: sounds not placed yet. prod: what the producer did."""
    why = []; drop = []; g = GATE; p = prod or {}
    if p.get("echo_always"): why.append("a delay is on the voice all the time")
    if p.get("echo_next"): why.append("a delay's repeats run into the next words")
    if abs(p.get("ramp_db", 0)) >= g["ramp"] and abs(p.get("ramp_fit", 0)) >= .85: why.append("the voice is being faded in or out")
    if p.get("top_hz") and (p["top_hz"] < g["top"] or (p.get("top_ref") and p["top_hz"] < p["top_ref"] / 2.2)): why.append("the voice is filtered dull (its top is cut)")
    if p.get("sweep_oct", 0) >= g["sweep"]: why.append("a filter is moving on the voice")
    if p.get("thin", 0) <= g["thin"]: why.append("the low part of the voice is filtered away")
    if m.get("voiced", 0) < .15: drop.append("hardly any sung pitch")
    if m.get("flat", 0) > g["flat"]: drop.append("pitch held machine-still (vocoder, hard tuning or a synth)")
    if m.get("jumps", 0) > g["jumps"]: drop.append("notes change without any slide (hard tuning or a chopped sample)")
    if lang not in LANGS: drop.append(f"language {lang}")
    if al is None: drop.append("words could not be placed")
    elif al is not False:
        if al.get("unknown"): drop.append("a word the dictionary does not have")
        if al.get("guessed"): why.append("a word's sounds were guessed from its spelling")
        if al.get("match") is not None:  # how much better the words fit than nonsense of the same shape: does not depend on how bold the aligner's numbers are
            lo, hi = (g["match_wet2"], g["match_dry2"]) if al.get("both") else (g["match_wet"], g["match_dry"])
            if al["match"] < lo: drop.append("sounds do not match the words")
            elif al["match"] < hi: why.append("sounds match the words only loosely")
        elif al.get("sure", 0) < g["sure_wet"]: drop.append("sounds do not match the words")
        elif al.get("sure", 0) < g["sure_dry"]: why.append("sounds match the words only loosely")
    if wp is not None and wp < g["words"]: why.append("speech-to-text unsure of the words")
    for k, lim in g["wet"].items():
        if m.get(k) is not None and m[k] > lim: drop.append(f"{k} {m[k]} over {lim}")
    for k, lim in g["dry"].items():
        if m.get(k) is not None and m[k] > lim: why.append(f"{k} {m[k]} over {lim}")
    if m.get("tail") is None: why.append("no phrase end to hear whether the voice rings on")
    if "leak" in m and m.get("leak_floor", -99) > g["dry"]["leak"]: why.append("band too loud to prove the voice clean")
    return (None, drop) if drop else ("wet", why) if why else ("dry", [])


def phrases(v, words, total, least=3., most=12., gap=.3, edge=.3):
    """Cut a stretch of singing into clips of 3 to 12 s: at its silences, and where a line runs on longer than a clip may be, between two words (at the
    widest space between words there is). v: voiced per 10 ms. words: [(text, start, end, p)]. Returns [(start, end)] seconds."""
    busy = np.zeros(int(total * FPS) + 2, bool); busy[:len(v)] |= v[:len(busy)]
    for _, a, b, _ in words: busy[int(a * FPS):int(b * FPS) + 1] = True
    P = [(a / FPS, b / FPS) for a, b in _runs(busy)]; M = []
    for a, b in P:
        if M and a - M[-1][1] < gap: M[-1][1] = b
        else: M.append([a, b])
    M = [m for m in M if m[1] - m[0] > .25]; W = sorted(words, key=lambda q: q[1]); cuts = [(max(0., W[i + 1][1] - W[i][2]), (W[i][2] + max(W[i][2], W[i + 1][1])) / 2) for i in range(len(W) - 1)]; pieces = []
    for a, b in M:
        while b - a > most:
            cand = [q for q in cuts if a + least + 1 <= q[1] <= a + most]; fit = [q for q in cand if q[1] <= b - least]
            if not (fit or cand): a = None; break   # one unbroken sound longer than a clip may be, and no words to cut between
            g, t = max(fit or cand, key=lambda q: (round(q[0], 2), q[1])); pieces.append([a, t]); a = t
        if a is not None: pieces.append([a, b])
    out = []; cur = None
    for a, b in pieces:
        if cur is None: cur = [a, b]
        elif b - cur[0] <= most and (cur[1] - cur[0] < least or a - cur[1] < 1.2): cur[1] = b
        else: out.append(cur); cur = [a, b]
    if cur: out.append(cur)
    res = []
    for i, (a, b) in enumerate(out):
        if b - a < 1.5 or b - a > most + 1: continue  # too short to learn from
        lo = out[i - 1][1] if i else 0.; hi = out[i + 1][0] if i + 1 < len(out) else total; ed = edge if b - a >= least else min(.5, max(edge, (least + .1 - (b - a)) / 2))  # a short phrase takes a little more of the silence around it
        res.append((max(lo, a - min(ed, (a - lo) / 2 if i else a)), min(hi, b + min(ed, (hi - b) / 2 if i + 1 < len(out) else total - b))))
    return [(round(a, 3), round(b, 3)) for a, b in res if b - a >= least]


def notes_of(al, f0, off=0.):
    """A note for every sound. al: alignment of the clip. f0: sung pitch per 10 ms of the clip. A vowel sung over several notes is repeated once per note.
    Returns (ph, durs, notes, words, syllables); syllables: [vowel start, end, sounds before the vowel, midi, index of its word among the words heard]."""
    import phones
    st = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan) - off; ph, S, E, W = al["ph"], al["starts"], al["ends"], al["word"]
    out = []; syl = []; i = 0; n = len(ph)
    def med(a, b):
        x = st[int(a * FPS):max(int(a * FPS) + 1, int(b * FPS))]; x = x[np.isfinite(x)]; return float(np.median(x)) if len(x) >= 2 else None
    def plateaus(a, b):
        """The notes inside one vowel: stretches of 0.14 s or more near one semitone; a wobble (vibrato) is not a new note."""
        x = st[int(a * FPS):int(b * FPS)]
        if len(x) < 30 or np.isfinite(x).mean() < .7: m_ = med(a, b); return [(a, b, m_)]
        idx = np.arange(len(x)); ok = np.isfinite(x); x = np.interp(idx, idx[ok], x[ok]); k = 15; xs = np.array([np.median(x[max(0, j - k // 2):j + k // 2 + 1]) for j in idx]); q = np.round(xs)
        runs = []; j0 = 0
        for j in range(1, len(q) + 1):
            if j == len(q) or q[j] != q[j0]: runs.append([j0, j, q[j0]]); j0 = j
        keep = []
        for r in runs:
            if r[1] - r[0] < 14: continue
            if keep and keep[-1][2] == r[2]: keep[-1][1] = r[1]
            else: keep.append(r)
        if len(keep) < 2: return [(a, b, float(np.median(x)))]
        cuts = [a] + [a + (keep[j][1] + keep[j + 1][0]) / 2 / FPS for j in range(len(keep) - 1)] + [b]
        return [(cuts[j], cuts[j + 1], float(np.median(x[keep[j][0]:keep[j][1]]))) for j in range(len(keep))]
    while i < n:
        if W[i] < 0: out.append((ph[i], S[i], E[i], 0, -1)); i += 1; continue
        j = i
        while j < n and W[j] == W[i]: j += 1
        try: SY = phones.syllables(ph[i:j])
        except Exception: SY = [(ph[i:j], None, [])]
        k = i
        for on, vw, co in SY:
            if vw is None:
                for q in range(k, j): out.append((ph[q], S[q], E[q], 0, W[i]))
                k = j; continue
            vi = k + len(on); P = plateaus(S[vi], E[vi]); first = P[0][2]; last = P[-1][2]
            if first is None: first = last = med(S[k], E[min(j, vi + len(co) + 1) - 1])
            n1 = int(round(first)) if first is not None else 0; n2 = int(round(last)) if last is not None else n1
            for q in range(k, vi): out.append((ph[q], S[q], E[q], n1, W[i]))
            for a_, b_, m_ in P: out.append((ph[vi], a_, b_, int(round(m_)) if m_ is not None else n1, W[i]))
            for q in range(vi + 1, vi + 1 + len(co)): out.append((ph[q], S[q], E[q], n2, W[i]))
            syl.append([round(S[vi], 3), round(E[vi + len(co)] if co else E[vi], 3), " ".join(on), n1 if n1 else None, W[i]]); k = vi + 1 + len(co)
        i = j
    wmap = {}; words = []
    for p_, a_, b_, n_, w_ in out:
        key = w_ if w_ >= 0 else ("gap", a_); wmap.setdefault(key, len(wmap)); words.append(wmap[key])
    return [o[0] for o in out], [round(o[2] - o[1], 4) for o in out], [o[3] for o in out], words, syl


def tuning(f0):
    """How far the singing sits from the piano, in semitones (-0.5..0.5), when it clearly sits somewhere; else 0."""
    st = 69 + 12 * np.log2(f0[f0 > 0] / 440)
    if len(st) < 100: return 0.
    ang = np.exp(2j * np.pi * st); r = np.abs(ang.mean()); return float(np.angle(ang.mean()) / (2 * np.pi)) if r > .25 else 0.


# ---------------------------------------------------------------- one source file through everything
def file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def rank(rec):
    """The cheap first look: how many seconds of a file have singing, and where. Fills rec['sung'] and rec['regions']."""
    t_ = time.time(); f0, cf = activity(rec["path"]); R = regions(f0, cf); v = (cf > .5) & (f0 > 0); rec["rank_s"] = round(time.time() - t_, 1)
    # per stretch: start, end, and how present the voice is in it (share of the time a sung pitch is heard, weighted by how sure): high in an exposed vocal
    rec["regions"] = [[a, b, round(float((cf[int(a * FPS):int(b * FPS)] * v[int(a * FPS):int(b * FPS)]).mean()), 3)] for a, b in R]
    rec["sung"] = round(sum(b - a for a, b in R), 1); rec["voiced_share"] = round(float(v.mean()), 3); rec["pitch_mid"] = round(float(np.median(f0[v])), 1) if v.sum() > 500 else None
    if rec.get("status") == "new": rec["status"] = "ranked" if rec["sung"] >= 8 else "skip: no singing found"
    return rec


def label_clip(c, y, ctx):
    """Sounds, notes and the place of every syllable on the track's beat grid, for one clip (dict c, mono audio y). Re-grades it; returns the clip.
    Needs the aligner (research/voice/tools/align.py); until that is trained the clip stays `labels: pending` and is graded on its sound alone."""
    import align
    if not os.path.exists(align.CK): c["labels"] = "pending"; return c
    if c["lang"] != "en": c["labels"] = "waiting: no way yet to place the sounds of this language"; return c   # kept on disk with its voice; labelled when a recogniser for it exists
    fc = np.asarray(c["f0"], "f4"); al = align.align(y, [(w, s_, e_) for w, s_, e_, _ in c["heard"]], match=True); c["match"] = (al or {}).get("match")
    if al: al["both"] = align.with_speech()
    c["tier"], c["why"] = grade(c["checks"], al, c["words_sure"], c["lang"], c.get("prod")); c["labels"] = "none"
    if al is None or c["tier"] is None: return c
    tune = c.get("tuning_cents", 0) / 100; ph, durs, notes, widx, syl = notes_of(al, fc, tune); durs[-1] = round(max(0., durs[-1] + (len(y) / SR - sum(durs))), 4)
    st = align.state(); mine_ = align.with_speech() == bool(st.get("with_speech"))   # the bar was passed by the aligner as adopted: a job still listening the older way cannot claim it
    c.update(ph=ph, ph_durs=durs, notes=notes, words=widx, sure=al["sure"], syllables=syl, labels="done", labels_by=align.labels_by(), labels_pass="all" if mine_ and st.get("passed") else "clean" if mine_ and st.get("passed_clean") else None)
    c["labels_ok"] = labels_ok(c)
    if al.get("guessed"): c["guessed"] = al["guessed"]
    if ctx.get("bpm") and ctx.get("t0") is not None:
        per = 60 / ctx["bpm"]; at = c["at"]
        c.update(bpm=ctx["bpm"], beat0=round((ctx["t0"] - at) % per, 4), first_bar=round((ctx["t0"] - at) % (4 * per), 4), key=ctx.get("key"), key_sure=ctx.get("key_sure"),
                 grid=dict(source=ctx.get("grid_from"), steady=ctx.get("steady"), err_ms=ctx.get("err_ms"), beat_sure=ctx.get("beat_sure"), bar_sure=ctx.get("bar_sure")))
        for sy in syl: sy += list(beat_pos(at + sy[0], ctx))  # beat in the bar, ms from the nearest sixteenth
    return c


def labels_ok(c):
    """Are a clip's sound timings to be trusted? The aligner's bar has two parts (align.BAR): one voice alone, and voices pulled out of a band. A clip
    records which part its aligner had passed (`labels_pass`); "clean" covers only a file that came as voice only and is dry."""
    return bool(c.get("labels_pass") == "all" or (c.get("labels_pass") == "clean" and c.get("chain") == "acapella" and c.get("tier") == "dry"))


def realign(src="web", which="acapella"):
    """corpus.py realign [web|library] [acapella|all]: the aligner changed. The sounds of staged clips are placed again by the one in use now; words, pitch
    and checks stay as they are (nothing is heard or separated again). A clip the own model already has gets a new name and the old one is retired
    (`superseded`). Clips that were dropped only because their sounds did not fit get another chance."""
    import align
    name = "library" if src == "library" else "corpus-web"; by = align.labels_by(); n = 0; moved = {}; skip = _in_hand(src); t0 = time.time(); sec = 0.; new_ok = 0.
    for d in sorted({os.path.dirname(j) for j in glob.glob(f"{H}/{src}/*/c[0-9]*.json")}):
        key = os.path.basename(d)
        if key in skip or os.path.exists(STOP): continue
        J = [(js, jload(js)) for js in sorted(glob.glob(f"{d}/c[0-9]*.json"))]
        J = [(js, c) for js, c in J if c and c.get("lang") == "en" and c.get("labels") in ("done", "none") and c.get("heard") and c.get("labels_by") != by and (which == "all" or c.get("chain") == "acapella") and os.path.exists(js[:-5] + ".wav")
             and (c.get("labels") == "done" or all("sounds" in w or "words could not" in w for w in (c.get("why") or ["x"])))]
        if not J: continue
        r = claim(name, key)
        if not r: continue
        try:
            ctx = jload(f"{d}/ctx.json", {}); nn = max(r.get("clip_n", 0), 1 + max([int(os.path.basename(j)[1:4]) for j in glob.glob(f"{d}/c[0-9]*.json")] or [-1]))
            for js, c in J:
                y, _ = sf.read(js[:-5] + ".wav", dtype="float32", always_2d=True); y = y.mean(1); old = c.get("tier"); was = c.get("exported"); keep = {k: c.get(k) for k in ("bpm", "beat0", "first_bar", "key", "grid")}
                if was: _retire(c, f"sounds placed again by the {by}"); c.pop("exported", None)
                label_clip(c, y, ctx)
                if not ctx:   # a voice-only file has no track around it: what it had stays
                    for k, v in keep.items():
                        if v is not None and c.get(k) is None: c[k] = v
                if c.get("labels") != "done": c["labels_by"] = by   # looked at by this aligner, so it is not taken up again
                if was:   # a new name, so that the own model's analysis of the old one is never taken for the new one
                    b = js[:-5]; nb = f"{d}/c{nn:03d}"; c["id"] = f"{key}-{nn:03d}"; nn += 1
                    for e in (".wav", ".emb.npy"):
                        if os.path.exists(b + e): os.replace(b + e, nb + e)
                    os.remove(js); js = nb + ".json"
                jsave(js, c); n += 1; sec += c["seconds"]; new_ok += c["seconds"] if c.get("tier") and labels_ok(c) else 0
                if c.get("tier") != old: moved[(old, c.get("tier"))] = moved.get((old, c.get("tier")), 0) + c["seconds"]
            allc = [c for c in (jload(j) for j in sorted(glob.glob(f"{d}/c[0-9]*.json"))) if c]; keep_ = lambda t: round(sum(c["seconds"] for c in allc if c.get("tier") == t and not c.get("repeat")), 1)
            r["kept"] = dict(dry=keep_("dry"), wet=keep_("wet"), repeats=round(sum(c["seconds"] for c in allc if c.get("repeat")), 1)); r["clips"] = [c["id"] for c in allc if c.get("tier")]; r["clip_n"] = nn
        finally: give_back(name, r)
    log(f"{n} {src} clips ({sec / 60:.1f} min) had their sounds placed again by the {by}, in {(time.time() - t0) / 60:.0f} minutes; {new_ok / 60:.1f} min of them now carry trusted timings")
    for (a, b), s_ in sorted(moved.items(), key=lambda q: -q[1]): log(f"  {s_ / 60:5.1f} min moved from {a or 'dropped'} to {b or 'dropped'}")
    return n


def regrade(src="library"):
    """The bars were moved (GATE): give every staged clip its tier again from the measurements it already has. Nothing is listened to again."""
    n = 0; moved = {}
    for js in sorted(glob.glob(f"{H}/{src}/*/c[0-9]*.json")):
        c = jload(js)
        if not c: continue
        al = dict(sure=c.get("sure", 0), match=c.get("match"), unknown=[], guessed=c.get("guessed"), both="speech recogniser" in str(c.get("labels_by"))) if c.get("labels") == "done" else False; old = c.get("tier"); c["tier"], c["why"] = grade(c["checks"], al, c["words_sure"], c["lang"], c.get("prod"))
        if c["tier"] != old: moved[(old, c["tier"])] = moved.get((old, c["tier"]), 0) + c["seconds"]; jsave(js, c)
        n += 1
    for (a, b), sec in sorted(moved.items(), key=lambda q: -q[1]): log(f"  {sec / 60:5.1f} min moved from {a or 'dropped'} to {b or 'dropped'}")
    return n


OLD = f"{REC}/corpus-superseded.jsonl"   # clips that were handed to the own model and have since been replaced by a better version under a new name


def _retire(c, why):
    """A clip the own model already has is replaced: its wav and sidecar leave the own model's folder now and its name goes on the list (OLD), so the
    analysis files the own model made from it can be dropped when no training is reading them (`corpus.py superseded`)."""
    o = f"{ROOT}/TEMPORARY/own/data/house/{c['exported']}/{c['id']}"
    for e in (".wav", ".json"):
        try: os.remove(o + e)
        except OSError: pass
    try: os.rmdir(os.path.dirname(o))   # a singer folder left empty goes too (rmdir only removes an empty one)
    except OSError: pass
    with open(OLD, "a") as f: f.write(json.dumps(dict(clip=c["id"], singer=c["exported"], when=time.strftime("%Y-%m-%d %H:%M"), why=why)) + "\n")


def superseded(delete=False):
    """corpus.py superseded [--delete]: the own model's analysis files of clips that have been replaced (the clip itself is already gone from its
    folder). They are the own model's files: listed here, deleted only with --delete, and only when no training is reading them."""
    F = []; D = f"{ROOT}/TEMPORARY/own/data"
    try: L = [json.loads(l) for l in open(OLD) if l.strip()]
    except FileNotFoundError: L = []
    for q in L:
        for top in ("feat", "featx", "featw"):
            F += glob.glob(f"{D}/{top}/{q['singer']}/{q['clip']}.*") + glob.glob(f"{D}/{top}/{q['singer']}~*/{q['clip']}*")
    log(f"{len(L)} clips have been replaced since they were handed over; {len(F)} analysis files of theirs are still under TEMPORARY/own/data/feat*" + (" (none: nothing to do)" if not F else ""))
    if F and not delete: log("  to drop them (with the own model's training stopped: a running training reads its clips from disk): python3 research/voice/tools/corpus.py superseded --delete")
    if F and delete:
        import subprocess as sp
        if sp.run(["pgrep", "-f", "own.py train"], capture_output=True).stdout.strip(): log("! a training of the own model is running: nothing deleted"); return len(F)
        for f in F: os.remove(f)
        log(f"  {len(F)} files deleted")
    return len(F)


def again(src="library"):
    """The listening changed (better words, a new rule): every stretch already listened to is put back in the listeners' queue, to be listened to
    again from the voice saved on disk. Nothing is separated twice; the old clips of a stretch are replaced when its turn comes, and the copies the
    own model already has are replaced at the next hand-over. Run it with the jobs stopped."""
    name = "library" if src == "library" else "corpus-web"; R = records(name); n = 0; miss = 0; fix = []
    for r in R.values():
        done = set(r.get("regions_done") or [])
        if not done or str(r.get("status")).startswith(("skip", "failed")): continue
        d = f"{H}/{src}/{r['key']}"
        have = {ri for ri in done if r.get("kind") != "track" or os.path.exists(f"{d}/voice-{ri:03d}-{CHAIN.replace('&', 'and')}.flac")}
        if r.get("kind") != "track" and not os.path.exists(r.get("path", "")): have = set()
        if have != done: miss += 1; continue   # a stretch whose voice is no longer on disk stays as it is
        r["clip_n"] = max(r.get("clip_n", 0), 1 + max([int(os.path.basename(j)[1:4]) for j in glob.glob(f"{d}/c[0-9]*.json")] or [-1]))
        r["stems"] = sorted(set(r.get("stems", [])) | have); r["regions_done"] = []; r["status"] = "ranked"; r["rejected"] = {}; r["sung_done"] = 0; r["kept"] = dict(dry=0, wet=0, repeats=0); r["again"] = time.strftime("%Y-%m-%d %H:%M"); fix.append(r); n += 1
    records_save(name, {}, only=fix)
    log(f"{n} {src} files will be listened to again from the voices on disk" + (f"; {miss} stay as they are (their voice is no longer on disk)" if miss else "")); return n


def _in_hand(src):
    """Tracks a job is working on right now: their staged clips are left alone by everyone else."""
    out = set()
    for r in records("library" if src == "library" else "corpus-web").values():
        b = r.get("busy")
        if not b or b[0] == os.getpid(): continue
        try: os.kill(b[0], 0); out.add(r["key"])
        except OSError: pass
    return out


def relabel(src="library"):
    """Label every staged clip that has no labels yet, without separating anything a second time."""
    n = 0; skip = _in_hand(src)
    for js in sorted(glob.glob(f"{H}/{src}/*/c[0-9]*.json")):
        c = jload(js); wav = js[:-5] + ".wav"
        if os.path.basename(os.path.dirname(js)) in skip: continue
        if not c or c.get("labels") != "pending" or not os.path.exists(wav): continue
        y, _ = sf.read(wav, dtype="float32"); label_clip(c, y, jload(os.path.dirname(js) + "/ctx.json", {})); jsave(js, c); n += 1
    for d in sorted(glob.glob(f"{H}/{src}/*/")):
        if os.path.basename(d.rstrip("/")) in skip: continue
        K = [c for c in (jload(j) for j in sorted(glob.glob(f"{d}c[0-9]*.json"))) if c and c.get("tier")]
        if K and any(c.get("sex_p") is None for c in K) and not any(c.get("exported") for c in K) and os.path.exists(f"{C}/voices.json"): who(d.rstrip("/"), os.path.basename(d.rstrip("/")), K)
    return n


def who(d, key, kept=None):
    """Who sings in the clips of one track (folder d): clips are grouped by voice, so two singers in a track are two singers and one looped voice is one;
    each group gets a name and, when the voiceprints are clear about it, a sex. Run again on staged clips once the bars exist (corpus.py voices)."""
    kept = kept if kept is not None else [c for c in (jload(j) for j in sorted(glob.glob(f"{d}/c[0-9]*.json"))) if c and c.get("tier")]
    E = {c["id"]: np.load(f"{d}/c{c['id'][-3:]}.emb.npy") for c in kept if os.path.exists(f"{d}/c{c['id'][-3:]}.emb.npy")}; ids = [c["id"] for c in kept if c["id"] in E]
    if ids:
        lab = singers_of(np.array([E[i] for i in ids])); w_ = dict(zip(ids, lab))
        for g_ in sorted(set(lab)):
            mem = [c for c in kept if w_.get(c["id"]) == g_]; fm = np.concatenate([np.asarray(c["f0"], "f4") for c in mem]); fm = fm[fm > 0]
            sx, ps = sex_of(np.array([E[c["id"]] for c in mem]), float(np.median(fm)) if len(fm) else None)
            for c in mem: c["singer"] = f"H-{key}" + ("" if g_ == 0 else f"-{g_ + 1}"); c["sex"] = sx; c["sex_p"] = ps
    for c in kept:
        c.setdefault("singer", f"H-{key}"); c.setdefault("sex", "unknown"); c.setdefault("accent", "unknown")
        if not c.get("exported"): jsave(f"{d}/c{c['id'][-3:]}.json", c)
    return kept


def take(rec, src="library", kind="track", chain_name=None, origin="library", only=None, most=None, redo=False, meta=None, stage=None):
    """One source file: find the singing, pull the voice out (unless it is an acapella already), check it, hear the words, cut clips, label them.
    Writes TEMPORARY/corpus/SRC/KEY/: ctx.json, the voice of each sung stretch (flac), cNNN.wav + cNNN.json per clip. Returns the summary that goes in the record.
    `most`: seconds of singing to take at most (the stretches where the voice is clearest first), for a quick first look at a track.
    `stage`: "a" only pulls the voice out of the chosen stretches and notes them in rec["stems"] (the graphics chip's part); "b" only listens to the
    stretches noted there (the processor's part, which other processes can do meanwhile); None does both."""
    import align
    chain_name = chain_name or CHAIN; key = rec["key"]; d = f"{H}/{src}/{key}"; os.makedirs(d, exist_ok=True); t0 = time.time(); TT = {}; x = read(rec["path"]); dur = len(x) / SR
    def tick(k, t): TT[k] = round(TT.get(k, 0) + time.time() - t, 1); return time.time()
    tk = tick("read", t0)
    if "sha1" not in rec: rec["sha1"] = file_sha1(rec["path"])
    if "regions" not in rec: rank(rec)
    ctx = jload(f"{d}/ctx.json")
    if not ctx or "grid_from" not in ctx:
        ctx = dict(seconds=round(dur, 1))
        if kind == "track": ctx.update(grid(x)); ctx["key"], ctx["key_sure"] = key_of(x); ctx["grid_from"] = "track"
        else: ctx.update(bpm=rec.get("bpm"), grid_from="tag" if rec.get("bpm") else None)
        jsave(f"{d}/ctx.json", ctx)
    tk = tick("beat grid and key", tk)
    if redo:  # the stretches already separated are listened to again with today's rules; nothing is separated twice
        for f in glob.glob(f"{d}/c[0-9]*"): os.remove(f)
        only = {int(os.path.basename(f)[6:9]) for f in glob.glob(f"{d}/voice-*-{chain_name.replace('&', 'and')}.flac")} if kind == "track" else None; most = None
        for k_ in ("regions_done", "sung_done", "rejected"): rec.pop(k_, None)
    clips = []; rej = {}; t_sep = 0.; sung = 0.; todo = list(enumerate(rec["regions"])); done_r = set(rec.get("regions_done", [])); ly = _lyrics(rec.get("sha1")) if src == "web" else None; ly_ok = 0.; ly_n = 0
    stemf = lambda ri: f"{d}/voice-{ri:03d}-{chain_name.replace('&', 'and')}.flac"; pend = set(rec.get("stems", [])) - done_r
    if most:  # clearest first: the stretches where the voice-in-music model was surest
        todo = sorted(todo, key=lambda q: -(q[1][2] if len(q[1]) > 2 else 0)); acc = 0.; pick = []
        for q in todo:
            if acc >= most: break
            if q[0] not in done_r and q[0] not in pend: pick.append(q); acc += q[1][1] - q[1][0]
        todo = sorted(pick)
    todo = [(ri, reg) for ri, reg in todo if (only is None or ri in only) and ri not in done_r and not (stage == "a" and ri in pend)]
    if stage == "b": todo = [(ri, rec["regions"][ri]) for ri in sorted(pend) if kind != "track" or os.path.exists(stemf(ri))]
    def no(why, sec): why = re.sub(r" -?\d+\.?\d* over", " over", why); rej[why] = round(float(rej.get(why, 0) + sec), 1)
    # first every stretch through the chain, then the models are let go before the listening starts: memory stays small
    for ri, reg in todo:
        f = stemf(ri)
        if kind == "track" and not os.path.exists(f) and stage != "b":
            wait_for_memory(); t = time.time(); stem = chain(x[int(reg[0] * SR):int(reg[1] * SR)], chain_name); t_sep += time.time() - t; save(f + ".tmp.flac", stem, sub="PCM_24"); os.replace(f + ".tmp.flac", f)
    if stage == "a":
        rec["stems"] = sorted(pend | {ri for ri, _ in todo}); rec["chain"] = chain_name if kind == "track" else "acapella"; rec["compute_s"] = round(rec.get("compute_s", 0) + time.time() - t0); rec["separate_s"] = round(rec.get("separate_s", 0) + t_sep)
        rec["took_a"] = {**TT, "separation": round(t_sep, 1)}; rec["at_a"] = round(time.time()); return None
    if kind == "track" and ENGINE != "mlx": release()   # the listening that follows needs the memory; the MLX helper keeps its model, it sits outside this process
    n = max(rec.get("clip_n", 0), 1 + max([int(os.path.basename(j)[1:4]) for j in glob.glob(f"{d}/c[0-9]*.json")] or [-1]))   # a clip's name is never used twice: the own model keeps its analysis by name
    for j in glob.glob(f"{d}/c[0-9]*.json"):  # a stretch that is listened to again (better words, a job stopped half way) replaces its old clips: never two copies
        cj = jload(j) or {}
        if cj.get("region") in {ri for ri, _ in todo}:
            if cj.get("exported"): _retire(cj, "its stretch was listened to again")
            for f in glob.glob(j[:-5] + ".*"): os.remove(f)
    for ri, reg in todo:
        a, b = reg[0], reg[1]; seg = x[int(a * SR):int(b * SR)]; sung += b - a; done_r.add(ri)
        if kind == "track": stem = read(stemf(ri))[:len(seg)]; rest = seg - stem
        else: stem, rest = seg, None
        tk = time.time(); sm = stem.mean(1); f0 = pitch_of(sm); tk = tick("pitch", tk)
        if (f0 > 0).mean() < .08: no("no sung pitch once the band was removed (a synth or an effect, not a voice)", b - a); continue
        # a language the source states is believed over a guess from singing. A voice that came alone is heard by the small model on the processor: measured
        # on clean voices it hears as well as the large one (76% of sounds found by both), and the chip stays free for pulling voices out of tracks
        W, lang, lp_ = align.hear(sm, (meta or {}).get("language") if (meta or {}).get("language") in LANGS else None, stt=None if kind == "track" else os.environ.get("CORPUS_STT_CLEAN", "cpu"))
        if ly: W, ly_ok, ly_n = align.mend(W, ly)   # the uploader wrote the lyrics down: the words heard are put right from them where the two run side by side
        tk = tick("words", tk)
        if not W: no("no words heard (a wordless voice, a chopped sample or a synth)", b - a); continue
        tune = tuning(f0); P = phrases(f0 > 0, W, b - a); used = 0.; L = Looker(stem, rest, f0); tk = tick("checks", tk); PR, gain = produced(stem, f0, P, ctx.get("bpm")); tk = tick("echo, fades, filters", tk); smc = sm if gain is None else sm * np.pad(gain, (0, max(0, len(sm) - len(gain))), constant_values=1.)[:len(sm)]
        for (ca, cb), pr in zip(P, PR):
            cw = [(w, round(s_ - ca, 3), round(e_ - ca, 3), round(p_, 3)) for w, s_, e_, p_ in W if ca <= (s_ + e_) / 2 <= cb]
            if not cw: no("no words in the phrase", cb - ca); continue
            if len(cw) > 5.5 * (cb - ca): no("speech-to-text made words up (more words than anyone can sing)", cb - ca); continue
            y = smc[int(ca * SR):int(cb * SR)]
            if gain is not None:  # a clip that ends in cut-out repeats ends where the real voice ends
                on = np.flatnonzero(gain[int(ca * SR):int(cb * SR)] > .5)
                if len(on) and on[-1] + int(.15 * SR) < len(y): y = y[:on[-1] + int(.15 * SR)]
            fc = f0[int(ca * FPS):int(ca * FPS) + int(len(y) / SR * FPS) + 1]; m = L.measure(ca, ca + len(y) / SR); wp = float(np.mean([q[3] for q in cw]))
            tier, why = grade(m, False, wp, lang, pr); cid = f"{key}-{n:03d}"; n += 1; used += cb - ca
            c = dict(id=cid, src=src, origin=origin, track=key, region=ri, echo_on=ECHO_ON, words_by=align.heard_by() + (f", put right from the uploader's lyrics ({ly_ok:.0%} of the words heard confirmed, {ly_n} changed)" if ly and ly_ok >= .4 else ""), at=round(a + ca, 3), seconds=round(len(y) / SR, 3), tier=tier, why=why, chain=chain_name if kind == "track" else "acapella", engine=ENGINE if kind == "track" else None, checks=m, prod=pr,
                     text=" ".join(q[0] for q in cw), heard=cw, words_sure=round(wp, 3), lang=lang, lang_sure=round(lp_, 2), tuning_cents=round(tune * 100), f0=[int(round(q)) for q in fc], labels="none", made=time.strftime("%Y-%m-%d %H:%M"))
            y = y.copy(); k = int(.008 * SR); y[:k] *= np.linspace(0, 1, k); y[-k:] *= np.linspace(1, 0, k); save(f"{d}/c{n - 1:03d}.wav", y)  # kept whatever the tier, so the bars can be moved without separating again
            c["room"], c["sung"] = room_of(c, y, sm[int(ca * SR):int(ca * SR) + len(y)])
            if tier is not None:
                label_clip(c, y, ctx); e = voiceprint(y)
                if e is not None: np.save(f"{d}/c{n - 1:03d}.emb.npy", e)
            if c["tier"] is None: no(c["why"][0] if c["why"] else "dropped", cb - ca)
            jsave(f"{d}/c{n - 1:03d}.json", c); clips.append(c)
        tk = tick("clips: checks, labels, voiceprint", tk)
        if b - a - used > 1: no("between phrases, or phrases too short or too long to cut", b - a - used)
    allc = [c for c in (jload(j) for j in sorted(glob.glob(f"{d}/c[0-9]*.json"))) if c]; kept = sorted([c for c in allc if c["tier"]], key=lambda c: (c["tier"] != "dry", c["checks"].get("leak", 0)))
    # the same sung sample looped through a track teaches nothing new and would count one line many times: the two cleanest copies stay, the rest are
    # marked. The same sample has the same pitch curve (two performances of one melody do not, quite) and nearly the same words
    lines = []; tok = lambda c: set(re.sub(r"[^a-z ]", "", c["text"].lower()).split())
    for c in kept:
        f = np.asarray(c["f0"], "f4"); hit = None
        for g in lines:
            q = g[0]; sim = same_line(f, np.asarray(q["f0"], "f4")); tw = len(tok(c) & tok(q)) / max(1, len(tok(c) | tok(q)))
            if sim >= .93 or (sim >= .8 and tw >= .6): hit = g; break
        if hit is None: lines.append([c])
        else: hit.append(c)
    for li, g in enumerate(lines):
        for j, c in enumerate(g): c["line"] = li; c["repeat"] = j >= 2
    who(d, key, kept)
    if meta:  # what the source itself says about the singer is used before anything worked out here; a hint is kept as a hint
        for c in kept:
            if meta.get("who") and meta.get("source") in ("ccmixter", "stems", "archive"): c["singer"] = c["singer"].replace(f"H-{key}", f"H-{meta['who']}")   # one name for one artist's files
            c["style"] = "house" if meta.get("source") == "packs" or (meta.get("style_rank") if meta.get("style_rank") is not None else 99) <= 16 else "song"
            if meta.get("sex") in ("female", "male"): c["sex"] = meta["sex"][0]; c["sex_from"] = "source"
            if meta.get("accent") and meta["accent"] != "not stated": c["accent"] = meta["accent"]
            if meta.get("accent_hint"): c["accent_hint"] = meta["accent_hint"]
            jsave(f"{d}/c{c['id'][-3:]}.json", c)
    keep = lambda t: round(sum(c["seconds"] for c in allc if c["tier"] == t and not c.get("repeat")), 1); whole = len(done_r) >= len(rec["regions"])
    out = dict(status="done" if whole else "ranked", part=None if whole else f"{len(done_r)} of {len(rec['regions'])} sung stretches", regions_done=sorted(done_r), date=time.strftime("%Y-%m-%d %H:%M"),
               chain=chain_name if kind == "track" else "acapella", sung_done=round(rec.get("sung_done", 0) + sung, 1), sung_last=round(sung, 1), clips=[c["id"] for c in allc if c["tier"]],
               kept=dict(dry=keep("dry"), wet=keep("wet"), repeats=round(sum(c["seconds"] for c in allc if c.get("repeat")), 1)),
               rejected={k: round(rec.get("rejected", {}).get(k, 0) + v, 1) for k, v in {**{k: 0 for k in rec.get("rejected", {})}, **rej}.items()},
               leak_median=(lambda v: round(float(np.median(v)), 1) if v else None)([c["checks"]["leak"] for c in allc if c["tier"] and "leak" in c["checks"]]),
               bpm=ctx.get("bpm"), steady=ctx.get("steady"), compute_s=round(rec.get("compute_s", 0) + time.time() - t0), separate_s=round(rec.get("separate_s", 0) + t_sep), engine=ENGINE if kind == "track" else None,
               took={**TT, "separation": round(t_sep, 1)}, clip_n=n)
    rec.update(out); rec["stems"] = sorted(set(rec.get("stems", [])) - done_r); rec["at"] = round(time.time()); return out


def steer_lines(src):
    """What the steering layer learns house phrasing from: one line per clip in TEMPORARY/steer/labels/SRC.jsonl. No names: clip ids only.
    `repeats`: the id of the earliest earlier clip of the same track with the same words (four fifths of them or more, in order), or null: how
    often a hook comes back, and on which notes, can be counted from it."""
    import difflib
    out = f"{ROOT}/TEMPORARY/steer/labels"; os.makedirs(out, exist_ok=True); n = 0; KS = {}; by = {}
    for js in sorted(glob.glob(f"{H}/{src}/*/c[0-9]*.json")):
        c = jload(js)
        if not c or not c.get("tier") or "syllables" not in c: continue
        if c.get("key") and c.get("key_sure") is None:   # clips staged before 12-28 03:40 did not carry it: the track's own record has it
            d_ = os.path.dirname(js); KS[d_] = KS[d_] if d_ in KS else (jload(f"{d_}/ctx.json", {}) or {}).get("key_sure"); c["key_sure"] = KS[d_]
        by.setdefault(c["track"], []).append(c)
    with open(f"{out}/{src}.jsonl.tmp", "w") as f:
        for tr in sorted(by):
            seen = []   # (id, words) of the track's earlier clips, in the order they are sung
            for c in sorted(by[tr], key=lambda c: c["at"]):
                g = c.get("grid") or {}; sure = "high" if g.get("source") == "track" and g.get("steady") and (g.get("beat_sure") or 0) >= 1.3 else "low"
                w = [re.sub(r"[^a-z']", "", str(q[0]).lower()) for q in c.get("heard", [])]; w = [x for x in w if x]
                rep = next((i for i, w0 in seen if len(w) >= 2 and len(w0) >= 2 and difflib.SequenceMatcher(a=w0, b=w, autojunk=False).ratio() >= .8), None); seen.append((c["id"], w))
                f.write(json.dumps(dict(id=c["id"], source=c["track"], at=c["at"], seconds=c["seconds"], tier=c["tier"], repeat=bool(c.get("repeat")), repeats=rep, bpm=c.get("bpm"), first_bar=c.get("first_bar"),
                                        tempo_sure=sure if c.get("bpm") else "none", bar_sure="high" if sure == "high" and (g.get("bar_sure") or 0) >= 1.5 else "low" if c.get("bpm") else "none",
                                        grid_from=g.get("source"), key=c.get("key"), words=[q[0] for q in c.get("heard", [])], labels_ok=labels_ok(c), sure=c.get("sure"), match=c.get("match"), key_sure=c.get("key_sure"),
                                        syllables=[sy[:5] for sy in c["syllables"]],                       # [vowel start s, end s, sounds before the vowel, midi, index into words]
                                        beat=[sy[5] if len(sy) > 6 else None for sy in c["syllables"]],    # per syllable: where in the bar its vowel starts, in beats (0 = the bar's first beat)
                                        grid_ms=[sy[6] if len(sy) > 6 else None for sy in c["syllables"]])) + "\n"); n += 1   # per syllable: ms from the nearest sixteenth (minus = early)
    os.replace(f"{out}/{src}.jsonl.tmp", f"{out}/{src}.jsonl"); return n


def room_numbers(y, f0, raw=None):
    """How the voice of a clip rings. y: the clip as handed over, mono 44.1 kHz; f0: its pitch, 100 values a second, 0 where nothing is sung;
    raw: the same stretch of the voice before any repeats were cut out of its gaps (None: the clip itself is measured).
    Returns (numbers, sung). Singing = a sung pitch where the clip still has sound. On `raw`: tail_db = level 0.15-0.45 s after a phrase ends against
    the last 0.1 s of the phrase (median over the phrase ends followed by 0.45 s without singing; tail_n of them); decay_s = seconds the sound after a
    phrase end would take to fall 60 dB at the rate it falls over its first 30 dB (every gap of 0.12 s or more; decay_n of them; 9.9 = it does not
    fall); floor_db = the quietest twentieth of the stretch against the middle level of the singing (a dry voice falls to silence between words, a wet
    one does not). A breath right after a phrase reads like a short tail: on dry studio voices tail_db is -33 in the middle and decay_s 0.7.
    sung = [[start, end], ...] in seconds."""
    mono = lambda z: (lambda q: q.mean(1) if q.ndim > 1 else q)(np.asarray(z, "f8")); lvl = lambda z: frame_db(np.pad(mono(z), (HOPC, HOPC)), HOPC, 2 * HOPC)
    lv = lvl(y); n = min(len(lv), len(f0)); lv = lv[:n]; v = np.asarray(f0[:n], "f4") > 0
    if v.sum() < 20: return {}, []
    top = float(np.percentile(lv[v], 90)); v = v & (lv > top - 45)   # a pitch without sound (a repeat that was cut out) is not singing
    if v.sum() < 20: return {}, []
    if raw is not None: lr = lvl(raw); lv = np.concatenate([lr[:n], lv[len(lr):n]])
    lv = np.maximum(lv, top - 75.); ref = float(np.median(lv[v])); tails = []; decs = []; R = _runs(v); sung = []
    for k, (a_, b_) in enumerate(R):
        if sung and a_ / FPS - sung[-1][1] < .04: sung[-1][1] = round(b_ / FPS, 2)
        else: sung.append([round(a_ / FPS, 2), round(b_ / FPS, 2)])
        nxt = R[k + 1][0] if k + 1 < len(R) else n; g = nxt - b_
        if b_ - a_ < 15 or g < 12: continue
        if g >= 45: tails.append(float(np.mean(lv[b_ + 15:b_ + 45]) - np.mean(lv[b_ - 10:b_])))
        q = lv[b_ + 1:min(b_ + 45, nxt)] - float(np.mean(lv[b_ - 10:b_])); low = np.flatnonzero(q < -30)
        if len(low) and low[0] < 4: decs.append(-30. / ((low[0] + 1) / FPS))   # gone within 40 ms: the fall itself is the answer
        else:
            q = q[:low[0] + 1] if len(low) else q
            if len(q) >= 4: decs.append(float(np.polyfit(np.arange(len(q)) / FPS, q, 1)[0]))
    m = dict(floor_db=round(float(np.percentile(lv[3:-3], 5)) - ref, 1) if n > 20 else None, tail_db=round(float(np.median(tails)), 1) if tails else None, tail_n=len(tails), decay_n=len(decs))
    sl = float(np.median(decs)) if decs else None; m["decay_s"] = None if sl is None else 9.9 if sl > -6.06 else round(60. / -sl, 2)
    return m, sung


def room_of(c, y=None, raw=None):
    """What the own model needs to learn tone from a voice that is not dry, as numbers per clip: (room, sung).
    room: tail_db, tail_n, decay_s, decay_n, floor_db (see room_numbers; None where the clip gives nothing to measure), on: "voice before cuts" or
    "clip" (what they were measured on), cut_s (seconds of free-standing repeats cut out of this clip's gaps: the clip is silent there, the reverb and
    the repeats under the words are untouched), band_db (band left under the voice while it sings, dB under the voice: the checker's estimate, which
    reads about 14 dB lower than the truth on the truth test and too high when the voice carries reverb; None for a recording that came as voice
    only), band_gap_db (the same between phrases), band_level_db (how loud the rest of the track was against the voice there), echo (None when no
    repeat was found, else delay_s, drop_db per repeat, into_words: repeats run under the next words and are still in the clip, always: the delay
    never stops), echo_measured (False: the repeat finder is switched off because it failed its truth test, so echo is unknown, not absent; a delay's
    repeats then show up in tail_db, decay_s and floor_db like any other ring), double: None (a doubled take or a chorus effect is not measured yet).
    sung: [[start, end], ...] seconds of the clip with a sung pitch and sound; everything else is gap, consonant or breath."""
    m = c.get("checks") or {}; p = c.get("prod") or {}; al = p.get("echo_always"); echo = None
    r, sung = room_numbers(y, c.get("f0") or [], raw) if y is not None else ({}, [])
    if p.get("echo_s") or p.get("echo_next") or al: echo = dict(delay_s=p.get("echo_lag") or (al[0] if al else None), drop_db=p.get("echo_drop"), into_words=bool(p.get("echo_next")), always=bool(al))
    return dict(tail_db=r.get("tail_db"), tail_n=r.get("tail_n", 0), decay_s=r.get("decay_s"), decay_n=r.get("decay_n", 0), floor_db=r.get("floor_db"), on="voice before cuts" if raw is not None else "clip", cut_s=p.get("echo_s", 0.),
                band_db=m.get("leak"), band_gap_db=m.get("leak_gap"), band_level_db=m.get("rest_level"), echo=echo if c.get("echo_on", ECHO_ON) else None, echo_measured=bool(c.get("echo_on", ECHO_ON)), double=None), sung


def room_fill(src="library", again=False):
    """corpus.py room [SRC] [--again]: the room numbers for every staged clip that lacks them (or for all), and for its copy in the own model's folder."""
    n = 0; dst = f"{ROOT}/TEMPORARY/own/data/house"; R = records("library" if src == "library" else "corpus-web"); stems = {}
    for js in sorted(glob.glob(f"{H}/{src}/*/c[0-9]*.json")):
        c = jload(js); wav = js[:-5] + ".wav"
        if not c or not c.get("tier") or ("on" in (c.get("room") or {}) and not again) or not os.path.exists(wav): continue
        y = read(wav, mono=True); raw = None; r = R.get(c["track"]); f = f"{os.path.dirname(js)}/voice-{c['region']:03d}-{str(c.get('chain')).replace('&', 'and')}.flac"
        if r and os.path.exists(f) and c["region"] < len(r.get("regions", [])):
            if f not in stems: stems.clear(); stems[f] = read(f, mono=True)
            i = int(round((c["at"] - r["regions"][c["region"]][0]) * SR)); raw = stems[f][i:i + len(y)]; raw = raw if len(raw) > .9 * len(y) else None
        c["room"], c["sung"] = room_of(c, y, raw); jsave(js, c); n += 1
        o = f"{dst}/{c.get('exported')}/{c['id']}.json"
        if c.get("exported") and os.path.exists(o): j = jload(o); j["room"], j["sung"] = c["room"], c["sung"]; jsave(o, j)
    log(f"room numbers written for {n} staged clips of {src}"); return n


MERGE = .8   # how alike two tracks' voices must be to count as one singer. Measured on 33 library voices (528 pairs): different tracks' voices read 0.42 in
             # the middle, 10% of pairs over 0.61 and 2% over 0.7, while the two halves of one voice read 0.90 to 0.95; over 0.8 there were 3 pairs, all 0.85 or more.
             # (The first hand-over used 0.61 and put 22 of 55 voices into earlier singers, eight tracks into one: undone the same minute.)


def _singer_id(c, d, S, bar):
    """The lasting name of the voice in a clip. Voices are compared across tracks by their voiceprint: the same singer on two records gets one name, so the
    own model, which draws singers first and clips second, does not see one voice as many. S: {name: {sum, n, sex}} (data-record/singers.json)."""
    local = c.get("singer") or f"H-{c['track']}"
    if local in S.get("_alias", {}): return S["_alias"][local]
    E = [np.load(f) for f in sorted(glob.glob(f"{d}/c[0-9]*.emb.npy")) if (jload(f[:-8] + ".json") or {}).get("singer") == local]; name = local
    if E:
        cen = np.mean(E, 0); cen = cen / (np.linalg.norm(cen) + 1e-9); best = (0., None)
        for nm, q in S.items():
            if nm.startswith("_") or nm == local: continue
            v = float(cen @ (np.array(q["sum"]) / (np.linalg.norm(q["sum"]) + 1e-9)))
            if v > best[0]: best = (v, nm)
        if best[1] and best[0] >= bar and len(E) >= 3: name = best[1]
        q = S.setdefault(name, dict(sum=[0.] * 192, n=0, sex=c.get("sex", "unknown"), tracks=[])); q["sum"] = [round(float(x), 5) for x in (np.array(q["sum"]) + np.sum(E, 0))]; q["n"] += len(E)
        if c["track"] not in q["tracks"]: q["tracks"].append(c["track"])
    S.setdefault("_alias", {})[local] = name; return name


def export(src="library", confirmed=None):
    """Clips into the own model's folder, in its data contract. Only clips that passed the checks and have their sounds placed; looped copies stay out."""
    ok = jload(f"{REC}/corpus-confirmed.json")
    if not ok and not confirmed: log("! not exported: the listener has not confirmed the acapella samples yet (corpus.py confirm \"what they said\")"); return 0
    dst = f"{ROOT}/TEMPORARY/own/data/house"; n = 0; S = jload(f"{REC}/singers.json", {}); bar = MERGE; skip = _in_hand(src)
    for js in sorted(glob.glob(f"{H}/{src}/*/c[0-9]*.json")):
        c = jload(js); wav = js[:-5] + ".wav"
        if os.path.basename(os.path.dirname(js)) in skip: continue
        if not c or not c.get("tier") or c.get("repeat") or c.get("labels") != "done" or c.get("exported") or not os.path.exists(wav): continue
        sg = _singer_id(c, os.path.dirname(js), S, bar); o = f"{dst}/{sg}/{c['id']}"; os.makedirs(os.path.dirname(o), exist_ok=True)
        j = dict(ph=c["ph"], ph_durs=c["ph_durs"], notes=c["notes"], words=c["words"], source=c.get("style", "house"), origin="web" if str(c["origin"]).startswith("web") else "library", tier=c["tier"], lang=c["lang"], clip=c["id"], chain=c["chain"],
                 labels_by=c.get("labels_by", "aligner"), labels_ok=labels_ok(c))   # labels_ok false: the aligner was under its bar for this kind of clip when it placed these sounds (the best available; fit for timing statistics, weak for tone)
        for k in ("bpm", "beat0", "key", "first_bar", "lang_sure", "accent_hint", "why", "sure", "match", "words_by"):
            if c.get(k) is not None: j[k] = c[k]
        if c.get("sex") in ("f", "m"): j["sex"] = "woman" if c["sex"] == "f" else "man"; j["sex_from"] = c.get("sex_from", "voiceprint")   # the source's word, or the voiceprint when it is clear (97% right on known voices)
        if c.get("accent") not in (None, "unknown", "not stated"): j["accent"] = c["accent"]   # only what a source states
        j["room"], j["sung"] = (c["room"], c["sung"]) if "on" in (c.get("room") or {}) else room_of(c, read(wav, mono=True))
        subprocess.run(["cp", wav, o + ".wav"], check=True); jsave(o + ".json", j); c["exported"] = sg; jsave(js, c); n += 1
    jsave(f"{REC}/singers.json", S); return n


# ---------------------------------------------------------------- talking: the accent speech sets, for the own model's `spoken` shelf
# People reading sentences, one person a file, with the text, the accent and the sex stated by the set. They give the own model two things singing
# lacks: consonants at the speed of talk, and accents. What the set says about the accent is kept word for word (`accent_said`); `accent` is the name
# of the own model's slot for it (research/voice/tools/own.py ACCENTS) where there is one. Southern English (England) goes into `london`: the nearest slot, and the
# set does not say London; Northern English has no slot and is handed over with `accent_said` alone.
SPOKEN = f"{H}/spoken"; SPOKEN_REC = f"{REC}/corpus-spoken.jsonl"
SLOT = {"Nigerian English": "westafrican", "Southern English (England)": "london", "Spanish first language, speaking English": "spanish"}
ON_HOLD = {"L2-ARCTIC"}   # sets that stay out of training and out of every test until the listener has decided (the coordinator, 12-28 04:00: its official page may ask for a form)
VOICED = set("IY IH EH AE AA AO UH UW AH ER EY AY OW AW OY M N NG L R W Y B D G V DH Z ZH JH".split())
SPOKEN_MATCH = float(os.environ.get("CORPUS_SPOKEN_MATCH", "3.0"))   # the least fit of sounds to words for a spoken clip to be handed over (see `spoken status`)


def _speech_text():
    """file name without its ending -> the sentence, from the index files that came with the sets."""
    T = {}
    for f in glob.glob(f"{ROOT}/TEMPORARY/web/speech/*/line_index.*"):
        for l in open(f, encoding="utf-8", errors="replace"):
            q = l.rstrip("\n").split("\t") if f.endswith(".tsv") else [x.strip() for x in l.rstrip("\n").split(",", 2)][1:]
            if len(q) >= 2 and q[1].strip(): T[q[0].strip()] = q[1].strip()
    # L2-ARCTIC: one small text file per sentence (SPEAKER/transcript/arctic_a0001.txt in the set; kept by the collector as SPEAKER_transcript_arctic_a0001.txt
    # or in a transcript folder). Every speaker reads the same sentences, so one speaker's text serves all.
    for f in glob.glob(f"{ROOT}/TEMPORARY/web/speech/*/*transcript*arctic_*.txt") + glob.glob(f"{ROOT}/TEMPORARY/web/speech/*/transcript/arctic_*.txt"):
        m = re.search(r"(arctic_[ab]\d+)\.txt$", f); t = open(f, encoding="utf-8", errors="replace").read().strip()
        if m and t: T.setdefault(m.group(1), t)
    return T


def _trim(y, keep=.25):
    """A read sentence with a quarter second of its own silence left at both ends. None when nothing is said."""
    h = SR // 100; n = len(y) // h
    if n < 30: return None
    e = np.sqrt((y[:n * h].reshape(n, h).astype("f8") ** 2).mean(1) + 1e-12); top = np.percentile(e, 95); on = np.flatnonzero(e > top * 10 ** (-35 / 20))
    if top < 1e-4 or len(on) < 10: return None
    return y[max(0, on[0] * h - int(keep * SR)):min(len(y), (on[-1] + 1) * h + int(keep * SR))]


def _spoken_todo(only=None):
    """The sentences of the speech sets still to do, by person: {code: [(file name, path, the collector's line, text)]}, and what was left aside."""
    Q = {}; done = set(); nums = {}
    for l in open(f"{REC}/queue.jsonl"):
        try: r = json.loads(l)
        except ValueError: continue
        if r.get("source") == "speech" and r.get("path"): Q[os.path.basename(r["path"])] = r
    if os.path.exists(SPOKEN_REC):
        for l in open(SPOKEN_REC):
            q = json.loads(l); done.update(q["files"]); nums[q["singer"]] = max(nums.get(q["singer"], -1), int(q["clip"].rsplit("-", 1)[1]))
    T = _speech_text(); by = {}; notext = 0; held_ = 0; other_lang = 0
    for name in sorted(Q):
        r = Q[name]; p = r["path"] if os.path.isabs(r["path"]) else f"{ROOT}/{r['path']}"; st = name.rsplit(".", 1)[0]
        if r.get("dataset") in ON_HOLD: held_ += 1; continue
        if name in done or not os.path.exists(p) or (only and only not in p): continue
        if (r.get("language") or "en") not in ("en", "not stated"): other_lang += 1; continue   # the dictionary and the recogniser are English
        m = re.search(r"arctic_[ab]\d+", st); text = T.get(st) or (T.get(m.group(0)) if m else None)
        if not text and os.environ.get("CORPUS_SPOKEN_HEAR") != "1": notext += 1; continue   # a set that came without its text waits for it: speech-to-text mishears accents (two of the first four sentences)
        code = st.split("_")[0] if "arctic" in st else "".join(st.split("_")[:2]); by.setdefault(code, []).append((name, p, r, text))
    return by, done, nums, notext, held_, other_lang


_spoken_look = [time.time()]


def spoken_keeper(least=80, every=1500):
    """The collector's job keeps bringing speech: when 80 or more new sentences with their text are waiting and no side job is running, the main job
    starts `corpus.py spoken --export` for them (it goes through the same gate as every side job)."""
    if time.time() - _spoken_look[0] < every: return
    _spoken_look[0] = time.time()
    try:
        if experiment_running(): return
        n = sum(len(v) for v in _spoken_todo()[0].values())
        if n >= least: start_one("corpus-spoken.lock", ["spoken", "--export"], "corpus-spoken.out"); log(f"{n} new sentences of the speech sets are waiting: started on them")
    except Exception as e: log(f"! could not look for new speech: {e}")


def spoken(limit=None, only=None):
    """corpus.py spoken [N] [SET]: sentences of the accent speech sets become clips with their sounds placed. Each sentence keeps its own silence at both
    ends; one under 3 s is joined to the same person's next. The words are the set's own text (a set that came without text waits for it: speech-to-text
    mishears accents); the sounds are placed by the speech recogniser (align.py) with the dictionary's sounds and the speaker's vowel where it is
    clearly another (measured 12-28: letting it rename consonants too did not bring the labels nearer to sounds written down by hand). Only English
    so far: a set in another language waits for an aligner of its own. A set on hold (ON_HOLD) is not touched. Staged in
    TEMPORARY/corpus/spoken/, one record line per clip in data-record/corpus-spoken.jsonl; `spoken export` hands them over. People take turns, so
    every voice is in early. Stops and picks up where it was."""
    import align
    other = None; t0 = time.time(); n = 0; kept = 0; sec = 0.; why_n = {}; by, done, nums, notext, held_, other_lang = _spoken_todo(only)
    log(f"speech sets: {sum(len(v) for v in by.values())} sentences of {len(by)} people to do ({len(done)} done before)" + (f"; {notext} sentences wait for their text" if notext else "") + (f"; {held_} sentences of {', '.join(sorted(ON_HOLD))} are on hold and not touched" if held_ else "") + (f"; {other_lang} sentences in another language wait for an aligner of their own" if other_lang else ""))
    while by and not os.path.exists(STOP) and not (limit and n >= limit):
        for code in sorted(by):
            if os.path.exists(STOP) or (limit and n >= limit): break
            grp = []; parts = []; words = []; at = 0.; wsure = []; why = None; heard_by = "the set's own text"
            while by[code] and at < 3.:   # a sentence under 3 s takes the same person's next one with it
                name, p, r, text = by[code].pop(0); grp.append((name, r))
                try: y = _trim(read(p, mono=True))
                except Exception: y = None
                if y is None or len(y) / SR > 15: why = "nothing said, or longer than 15 s"; break
                if at + len(y) / SR > 15: by[code].insert(0, (name, p, r, text)); grp.pop(); break
                if text:
                    if re.search(r"\d", text): why = "a number written in digits"; break
                    words += [(w, None, None) for w in align.lyric_words(text)]
                else:
                    W, _, _ = align.hear(y, r.get("language") or "en", stt=os.environ.get("CORPUS_STT_CLEAN", "cpu")); heard_by = align.heard_by()
                    words += [(w, a + at, b + at) for w, a, b, _ in W]; wsure += [q for _, _, _, q in W]
                parts.append(y); at += len(y) / SR
            if not by[code]: del by[code]
            if not grp: continue
            r = grp[0][1]; sg = f"SP-{code}"; k = nums.get(sg, -1) + 1; nums[sg] = k; cid = f"{code}-{k:04d}"; n += 1
            rec = dict(clip=cid, singer=sg, files=[g[0] for g in grp], sha1=[g[1].get("sha1") for g in grp], set=r.get("dataset"), kept=False, when=time.strftime("%Y-%m-%d %H:%M"))
            if not why and (at < 3. or not words): why = "under 3 s and nothing to join it to" if words else "no words"
            if not why and wsure and float(np.mean(wsure)) < .6: why = "speech-to-text unsure of the words"
            if not why:
                y = np.concatenate(parts); pk = float(np.abs(y).max()); y = y * (.98 / pk) if pk > .98 else y
                lp = align.posteriors(y, mix=align.MIX_SPEECH); al = align.align(y, words, lp=lp, match=True)
                if al is None: why = "words could not be placed"
                elif al["unknown"]: why = "a word the dictionary does not have"
            if not why:
                wmap = {}; widx = []
                for q, (w_, a_) in enumerate(zip(al["word"], al["starts"])): key = w_ if w_ >= 0 else ("gap", q); wmap.setdefault(key, len(wmap)); widx.append(wmap[key])
                durs = [round(b - a, 4) for a, b in zip(al["starts"], al["ends"])]; durs[-1] = round(max(0., durs[-1] + len(y) / SR - sum(durs)), 4)
                act = np.zeros(int(len(y) / SR * FPS) + 1, "f4")
                for p_, a, b in zip(al["ph"], al["starts"], al["ends"]):
                    if p_ in VOICED: act[int(a * FPS):int(b * FPS)] = 1.
                room, _ = room_numbers(y, act); room.update(on="clip, voiced sounds from the labels", band_db=None, echo_measured=False)
                c = dict(id=cid, singer=sg, ph=al["ph"], ph_durs=durs, words=widx, source="spoken", tier="dry", lang=r.get("language") or "en", seconds=round(len(y) / SR, 2),
                         text=" ".join(w for w, _, _ in words), sure=al["sure"], match=al.get("match"), heard=al["heard"], labels_by=align.labels_by(speech=True), labels_ok=align.ok_for(True), words_by=heard_by,
                         accent_said=r.get("accent"), set=r.get("dataset"), room=room, joined=len(grp), made=time.strftime("%Y-%m-%d %H:%M"))
                if SLOT.get(r.get("accent")): c["accent"] = SLOT[r["accent"]]
                if al.get("guessed"): c["guessed"] = al["guessed"]
                if r.get("sex") in ("female", "male"): c["sex"] = "woman" if r["sex"] == "female" else "man"; c["sex_from"] = "source"
                if wsure: c["words_sure"] = round(float(np.mean(wsure)), 3)
                if other and n % 6 == 0:   # the yardstick for the fit: another sentence's words on this sound
                    o = align.align(y, [(w, None, None) for w, _, _ in other], lp=lp, match=True); c["match_other"] = (o or {}).get("match")
                other = words
                save(f"{SPOKEN}/{sg}/{cid}.wav", y.astype("f4"), sub="PCM_16"); jsave(f"{SPOKEN}/{sg}/{cid}.json", c); rec.update(kept=True, seconds=c["seconds"], match=c["match"]); kept += 1; sec += c["seconds"]
            else: rec["why"] = why; why_n[why] = why_n.get(why, 0) + 1
            with open(SPOKEN_REC, "a") as f: f.write(json.dumps(rec) + "\n")
            if n % 50 == 0: log(f"speech sets: {n} clips tried, {kept} staged ({sec / 60:.1f} min) in {(time.time() - t0) / 60:.0f} minutes; {sum(len(v) for v in by.values())} sentences to go")
    log(f"speech sets: {n} clips tried, {kept} staged ({sec / 60:.1f} min) in {(time.time() - t0) / 60:.0f} minutes" + ("; not staged: " + ", ".join(f"{v} {k}" for k, v in sorted(why_n.items(), key=lambda q: -q[1])) if why_n else ""))
    return kept


def spoken_status():
    """corpus.py spoken status: what is staged, by accent and sex, and how well the fit of sounds to words tells right words from wrong ones."""
    J = [c for c in (jload(j) for j in glob.glob(f"{SPOKEN}/*/*.json")) if c]; G = {}
    for c in J:
        k = (c.get("accent_said"), c.get("accent", "no slot"), c.get("sex", "not stated")); g = G.setdefault(k, dict(n=0, s=0., who=set(), out=0)); g["n"] += 1; g["s"] += c["seconds"]; g["who"].add(c["singer"]); g["out"] += bool(c.get("exported"))
    log(f"speech sets: {len(J)} clips staged, {sum(c['seconds'] for c in J) / 60:.1f} min, {len({c['singer'] for c in J})} people")
    for (a, sl, sx), g in sorted(G.items(), key=lambda q: -q[1]["s"]): log(f"  {g['s'] / 60:5.1f} min  {g['n']:4d} clips  {len(g['who']):3d} people  {sx:10s} {a} (slot: {sl}); handed over: {g['out']}")
    right = np.array([c["match"] for c in J if c.get("match")]); wrong = np.array([c["match_other"] for c in J if c.get("match_other")])
    if len(right) and len(wrong):
        log(f"  fit of sounds to words: the true sentence reads {np.median(right):.1f} in the middle (a tenth under {np.percentile(right, 10):.1f}); another sentence's words {np.median(wrong):.1f} (a tenth over {np.percentile(wrong, 90):.1f}); {len(wrong)} clips tried with wrong words")
        for bar in (1.5, 2., 2.5, 3., 4.): log(f"    bar {bar}: true sentences kept {np.mean(right >= bar):.0%}, wrong words let through {np.mean(wrong >= bar):.0%}")
    if os.path.exists(SPOKEN_REC):
        W = {}
        for l in open(SPOKEN_REC):
            q = json.loads(l)
            if not q.get("kept"): W[q.get("why")] = W.get(q.get("why"), 0) + 1
        if W: log("  not staged: " + ", ".join(f"{v} {k}" for k, v in sorted(W.items(), key=lambda q: -q[1])))
    return len(J)


def spoken_export():
    """corpus.py spoken export: staged spoken clips whose sounds fit their words go to the own model (TEMPORARY/own/data/extra/SP-.../, data contract, source "spoken")."""
    import align
    dst = f"{ROOT}/TEMPORARY/own/data/extra"; n = 0; sec = 0.; low = 0; G = {}
    for js in sorted(glob.glob(f"{SPOKEN}/*/*.json")):
        c = jload(js); wav = js[:-5] + ".wav"
        if not c or c.get("exported") or not os.path.exists(wav): continue
        if (c.get("match") or 0) < SPOKEN_MATCH: low += 1; continue
        o = f"{dst}/{c['singer']}/{c['id']}"; os.makedirs(os.path.dirname(o), exist_ok=True)
        j = {k: c[k] for k in ("ph", "ph_durs", "words", "source", "tier", "lang", "accent", "accent_said", "sex", "sex_from", "labels_by", "labels_ok", "words_by", "sure", "match", "room", "set", "text", "guessed") if c.get(k) is not None}; j["clip"] = c["id"]
        if "sounds as said" in str(j.get("labels_by")): j["labels_by"] = c["labels_by"] = align.labels_by(speech=True)   # clips staged before 04:10 named the method wrongly: the recogniser's renaming of sounds was measured and left off
        subprocess.run(["cp", wav, o + ".wav"], check=True); jsave(o + ".json", j); c["exported"] = c["singer"]; jsave(js, c); n += 1; sec += c["seconds"]
        k = (c.get("accent", c.get("accent_said")), c.get("sex", "not stated")); G[k] = G.get(k, 0) + c["seconds"]
    if n:
        txt = f"Spoken batch: {n} clips, {sec / 60:.1f} min of read speech handed to the own model (extra/SP-*, source spoken, sounds placed by the speech recogniser inside the sets' own words): " + ", ".join(f"{k[0]} {k[1]} {v / 60:.1f} min" for k, v in sorted(G.items(), key=lambda q: -q[1])) + (f"; {low} clips held back (their sounds fit their words less than {SPOKEN_MATCH:g})" if low else "")
        log(txt); logline(txt)
    else: log(f"nothing new to hand over ({low} staged clips are under the bar for the fit of sounds to words)")
    return n


# ---------------------------------------------------------------- the job that keeps going
STOP = f"{REC}/STOP-corpus"


def confirmed(): return bool(jload(f"{REC}/corpus-confirmed.json"))


def logline(text):
    """One line in the research log (appended, never rewritten). No names, no personal paths."""
    with open(f"{ROOT}/research/voice/LOG.md", "a") as f: f.write(f"- {time.strftime('%m-%d %H:%M')} [data] {text}\n")


def _alive(lock):
    pid = jload(f"{REC}/{lock}", {}).get("pid")
    if pid and pid != os.getpid():
        try: os.kill(pid, 0); return True
        except OSError: pass
    return False


def _locked(lock="corpus.lock"):
    if _alive(lock): return True
    jsave(f"{REC}/{lock}", dict(pid=os.getpid(), since=time.strftime("%Y-%m-%d %H:%M"), device=device() if lock == "corpus.lock" else "cpu", engine=ENGINE if lock == "corpus.lock" else None)); return False


BEST = 30.   # seconds of the clearest singing taken from each track on the first pass: every singer once before any singer twice
RANKN = 12   # tracks given their first look before the best stretches of them are worked on, so clips flow from the first minutes
BATCH = 12   # tracks between two hand-overs to the own model


def _want(r):
    """Who goes first among tracks not started: what the training set lacks. A low voice in the mix (most likely a man) first, then the most singing."""
    return (0 if (r.get("pitch_mid") or 999) < 165 or r.get("sex") == "male" or r.get("language") == "es" else 1, -r.get("sung", 0))


LEAD = 24    # tracks whose voice may be pulled out ahead of the listening


def _pend(r): return bool(set(r.get("stems", [])) - set(r.get("regions_done", [])))
def _listeners(): return sum(1 for f in glob.glob(f"{REC}/corpus-listen-*.lock") if _alive(os.path.basename(f)))


def _line(src, r, o, mode):
    log(f"{src} track {r['key']} ({mode}): {o['sung_done'] / 60:.1f} min of singing taken so far -> {o['kept']['dry']:.0f} s voice-only, {o['kept']['wet']:.0f} s for pitch and timing, {o['kept']['repeats']:.0f} s looped copies; {o['compute_s'] / 60:.1f} min of computing")


def _hand_over(src, since, mode):
    """After a dozen tracks: sounds placed in the staged clips, timing labels for the steering layer, clips to the own model, one line in the log."""
    relabel(src); steer_lines(src); n = export(src); V = [r for r in records("library" if src == "library" else "corpus-web").values() if r.get("at", 0) >= since and r.get("regions_done")]
    if not V and not n: return
    rej = {}
    for r in V:
        for k, v in (r.get("rejected") or {}).items(): rej[k] = rej.get(k, 0) + v
    logline(f"{src.capitalize()} batch ({mode}): {len(V)} tracks listened to; their clips hold {sum(r['kept']['dry'] for r in V) / 60:.1f} minutes voice-only and {sum(r['kept']['wet'] for r in V) / 60:.1f} minutes for pitch and timing, from {sum(r['sung_done'] for r in V) / 60:.1f} minutes of singing; "
            f"{n} clips handed to the own model (its folder now holds {len(glob.glob(f'{ROOT}/TEMPORARY/own/data/house/*/*.json'))}). Not kept: " + ("; ".join(f"{v / 60:.1f} min {k}" for k, v in sorted(rej.items(), key=lambda q: -q[1])[:4]) or "nothing") + ".")
    log(f"batch handed over: {n} clips to the own model")


def look_ahead():
    """corpus.py run --rank: only the cheap first look (where does someone sing), as a job of its own beside the main one. It needs the processor, the
    main job the graphics chip, so together they go faster than one after the other. Works from the end of the list; the main job from the start."""
    if _locked("corpus-rank.lock"): log("! a first-look job is already running (data-record/corpus-rank.lock)"); return
    n = 0; sec = 0.; t0 = time.time()
    while not os.path.exists(STOP) and not os.path.exists(f"{REC}/STOP-rank"):
        slim("rank", "corpus-rank.lock")
        new = sorted([r for r in records("library").values() if r["status"] == "new"], key=lambda r: r["key"], reverse=True)
        if not new: break
        r = claim("library", new[0]["key"])
        if not r or r["status"] != "new": give_back("library", r) if r else time.sleep(1); continue
        try: rank(r); sec += r["seconds"]; n += 1
        except Exception as e: r["status"] = f"skip: cannot be read ({str(e)[:60]})"
        give_back("library", r)
        if n % 20 == 0: log(f"first look: {n} tracks, {sec / max(1e-9, time.time() - t0):.0f} times faster than real time; {len(new) - 1} not looked at yet")
    log(f"first look ended: {n} tracks in {(time.time() - t0) / 60:.0f} minutes")
    try: os.remove(f"{REC}/corpus-rank.lock")
    except OSError: pass


def listen(n):
    """corpus.py run --listen N: a listener. It does the processor's part (pitch, words, checks, clips, labels) for tracks whose voice the main job
    has already pulled out: the library's first, then the web's; and when none waits it takes the web's voice-only files, which need no
    separation. Any number may run beside the main job; each file is held by one job at a time."""
    lock = f"corpus-listen-{n}.lock"; idle = 0; mine_stop = f"{REC}/STOP-listen-{n}"
    if _locked(lock): log("! this listener is already running"); return
    while not os.path.exists(STOP) and not os.path.exists(mine_stop):
        slim("listen", lock); got = None
        for r0 in sorted([r for r in records("library").values() if r["status"] == "ranked" and _pend(r)], key=_want)[:6]:
            got = claim("library", r0["key"])
            if got and _pend(got): break
            if got: give_back("library", got); got = None
        if got:
            try: o = take(got, kind=got.get("kind") or kind_of(got.get("name_key", "")), stage="b"); _line("library", got, o, f"listener {n}")
            except Exception as e: got["status"] = f"failed: {type(e).__name__}: {str(e)[:120]}"; log(f"! a track failed and was set aside: {type(e).__name__}: {str(e)[:120]}")
            give_back("library", got); idle = 0; continue
        got, how = _next_web()
        if got: _web_take(got, how, f"listener {n}, {how}"); give_back("corpus-web", got); idle = 0; continue
        idle = idle + 1 if not _alive("corpus.lock") else 0
        if idle > 60: break   # the main job has been gone for five minutes and nothing is waiting
        time.sleep(5)
    try: os.remove(f"{REC}/{lock}")
    except OSError: pass


def run(once=False, limit=None):
    """The main job. Round after round: find new or changed music; give tracks their first look if no first-look job is ahead of it; pull the voice out
    of the clearest stretch of singing of each track (every singer once before any singer twice; what the set lacks first) and leave the listening
    to the listeners (corpus.py run --listen N) when there are any, else do it itself; when every track has been visited, the web queue the same way;
    then the rest of each track. Clips go to the own model after every dozen tracks.
    Safe to stop (touch data-record/STOP-corpus, or kill it) and to start again: every finished stretch is in the record and its voice on disk."""
    if _locked(): log("! another main job is already running (data-record/corpus.lock)"); return
    if os.path.exists(STOP): os.remove(STOP)
    done_now = 0; last = time.time(); n_last = None; mode = "first pass"; stop = lambda: os.path.exists(STOP) or (limit is not None and done_now >= limit); lastw = time.time(); nw_last = None
    while not stop():
        slim("main", "corpus.lock"); rank_keeper(); spoken_keeper()
        nw = sum(1 for r in records("corpus-web").values() if r.get("regions_done")); nw_last = nw if nw_last is None else nw_last   # what the listeners took from the web is handed over as well
        if nw - nw_last >= BATCH or (nw > nw_last and time.time() - lastw > 900): _hand_over("web", lastw, "web"); lastw = time.time(); nw_last = nw
        R = scan(quiet=True); new = sorted([r for r in R.values() if r["status"] == "new"], key=lambda r: (kind_of(r.get("name_key", "")) != "acapella", r["key"]))
        ready = sorted([r for r in R.values() if r["status"] == "ranked" and _pend(r)], key=_want); hands = _listeners(); nv = sum(1 for r in R.values() if r.get("regions_done")); n_last = nv if n_last is None else n_last
        first = sorted([r for r in R.values() if r["status"] == "ranked" and not r.get("regions_done") and not _pend(r)], key=_want)
        if nv - n_last >= BATCH or (nv > n_last and time.time() - last > 900): _hand_over("library", last, mode); last = time.time(); n_last = nv
        if not first and not ready and new:
            t0 = time.time(); sec = 0.
            for r0 in new[:RANKN if not _alive("corpus-rank.lock") else 2]:
                r = claim("library", r0["key"])
                if stop() or not r or r["status"] != "new": give_back("library", r) if r else None; continue
                try: rank(r); sec += r["seconds"]
                except Exception as e: r["status"] = f"skip: cannot be read ({str(e)[:60]})"
                give_back("library", r)
            log(f"first look at a few tracks: {sec / max(1e-9, time.time() - t0):.0f} times faster than real time; {len(new)} tracks were not looked at yet")
            continue
        if not first and not ready:  # every library track has been visited: what the web brought gets its first visit before any track gets its second
            if nv > n_last: _hand_over("library", last, mode); last = time.time(); n_last = nv
            st = jload(f"{REC}/corpus-state.json", {})
            if not st.get("first_pass"):
                V = [r for r in R.values() if r.get("regions_done")]; dry = sum(r["kept"]["dry"] for r in V); wet = sum(r["kept"]["wet"] for r in V)
                logline(f"first pass of the library finished: {len(V)} tracks with singing visited once, {dry / 60:.0f} minutes of voice-only clips and {wet / 60:.0f} minutes for pitch and timing staged, "
                        f"{len(glob.glob(f'{ROOT}/TEMPORARY/own/data/house/*/*.json'))} clips in the own model's folder under {len(glob.glob(f'{ROOT}/TEMPORARY/own/data/house/*/'))} singers. Next: the web queue's first visit, then the rest of each library track.")
                st["first_pass"] = time.strftime("%Y-%m-%d %H:%M"); jsave(f"{REC}/corpus-state.json", st)
            if _queue_pass(stop, first=True): continue
        rest = [] if first else sorted([r for r in R.values() if r["status"] == "ranked" and r.get("regions_done") and not _pend(r)], key=lambda r: -(r.get("sung", 0) - r.get("sung_done", 0)))
        cand, mode = (first, "first pass") if first else (rest, "second pass"); kd = lambda r: r.get("kind") or kind_of(r.get("name_key", "")); got = None
        if cand and hands and len(ready) < LEAD:  # the graphics chip's part, ahead of the listeners
            for r0 in cand[:6]:
                got = claim("library", r0["key"])
                if got: break
            if got:
                if not os.path.exists(got["path"]): got["status"] = "gone"
                else:
                    try: take(got, kind=kd(got), most=BEST if mode == "first pass" else None, stage="a"); log(f"library track {got['key']} ({mode}): voice pulled out of {len(got.get('stems', []))} stretches in {got['took_a']['separation']:.0f} s; {len(ready) + 1} tracks wait for a listener")
                    except Exception as e: got["status"] = f"failed: {type(e).__name__}: {str(e)[:120]}"; log(f"! a track failed and was set aside: {type(e).__name__}: {str(e)[:120]}")
                give_back("library", got); continue
        for r0 in (ready[:6] if ready and (not hands or len(ready) >= LEAD or not cand) else [] if hands else cand[:6]):  # no listeners, or far enough ahead: listen here
            got = claim("library", r0["key"])
            if got: break
        if not got:
            if cand or ready: time.sleep(5); continue   # everything is in other hands for the moment
            if _queue_pass(stop, first=False): continue
            if once: break
            log("nothing new: looking again in 10 minutes"); time.sleep(600); continue
        if not os.path.exists(got["path"]): got["status"] = "gone"
        else:
            try: o = take(got, kind=kd(got), most=BEST if mode == "first pass" and not _pend(got) else None, stage="b" if _pend(got) else None); done_now += 1; _line("library", got, o, mode)
            except Exception as e: got["status"] = f"failed: {type(e).__name__}: {str(e)[:120]}"; log(f"! a track failed and was set aside: {type(e).__name__}: {str(e)[:120]}")
        give_back("library", got)
    _hand_over("library", last, mode); _hand_over("web", lastw, "web")
    try: os.remove(f"{REC}/corpus.lock")
    except OSError: pass


OWN_LABELS = ("GTSinger", "NUS-48E", "M4Singer", "L2-ARCTIC")   # sets that come with their own sound timings: the own model's readers take them, not this job


def _queue():
    """The web queue's lines that are this job's, in the order they are worked on: what the training set lacks first (men, Spanish, a stated accent),
    then in the collector's order. Not this job's: sets with their own labels, the mix of a truth pair, files under 3 s, files not on disk."""
    try: Q = [json.loads(l) for l in open(f"{REC}/queue.jsonl") if l.strip()]
    except FileNotFoundError: return []
    mine = [q for q in Q if q.get("sha1") and q.get("dataset") not in OWN_LABELS and q.get("source") != "gtsinger-more" and (q.get("role") != "mix" or q.get("kind") == "track") and (q.get("seconds") or 0) >= 3]
    return sorted(mine, key=lambda q: (0 if "male" in str(q.get("sex")).replace("female", "") or str(q.get("language")) == "es" or q.get("accent_hint") else 1, q.get("n", 0)))


def _web_rec(q):
    """The record a web file starts with. What the source says about the singer rides along; the artist only as a code (no names in records)."""
    code = lambda t: "w" + hashlib.sha1(str(t).lower().encode()).hexdigest()[:10]
    return dict(key=q["sha1"][:12], path=q["path"] if os.path.isabs(q["path"]) else f"{ROOT}/{q['path']}", sha1=q["sha1"], seconds=q.get("seconds"), kind="track" if q["kind"] == "track" else "acapella", bpm=q.get("bpm"), status="new", found=time.strftime("%Y-%m-%d %H:%M"),
                meta=dict(source=q.get("source"), dataset=q.get("dataset"), language=q.get("language"), sex=q.get("sex"), accent=q.get("accent"), accent_hint=q.get("accent_hint"), style_rank=q.get("style_rank"), who=code(q["who"]) if q.get("who") else None))


_LY = {}


def _lyrics(sha1):
    """The words of the lyrics an uploader wrote in the notes of a ccMixter file (the collector's record marks which notes look like lyrics), or None."""
    if not _LY:
        _LY[""] = None
        try:
            for l in open(f"{REC}/ccmixter.jsonl"):
                r = json.loads(l)
                if r.get("lyrics_in_notes") == "likely" and r.get("notes") and r.get("sha1"): _LY[r["sha1"]] = r["notes"]
        except FileNotFoundError: pass
    import align
    t = _LY.get(sha1); w = align.lyric_words(t) if t else None
    return w if w and len(w) >= 8 else None


def _web_closed(r): return str((r or {}).get("status", "new")).startswith(("skip", "failed", "done"))


def _next_web():
    """A web file for a listener: one whose voice the main job has pulled out; else a voice-only file nobody has visited (its clearest minute);
    else the rest of a voice-only file. Returns (record held by this job, how) or (None, None)."""
    W = records("corpus-web")
    for r0 in [r for r in W.values() if r["status"] == "ranked" and _pend(r)][:6]:
        got = claim("corpus-web", r0["key"])
        if got and _pend(got): return got, "b"
        if got: give_back("corpus-web", got)
    Q = [q for q in _queue() if q["kind"] != "track"]
    for how in ("first", "rest"):
        n = 0
        for q in Q:
            r = W.get(q["sha1"][:12])
            if _web_closed(r) or (how == "first" and r and r.get("regions_done")): continue
            got = claim("corpus-web", q["sha1"][:12], make=_web_rec(q)); n += 1
            if got and not _web_closed(got) and not (how == "first" and got.get("regions_done")): return got, how
            if got: give_back("corpus-web", got)
            if n >= 6: break
    return None, None


def _web_take(got, how, who_):
    """One web file in a listener's or the main job's hands. how: "a" (only pull the voice out), "b" (listen to what was pulled out), "first"
    (a voice-only file's clearest minute, or with a full track its clearest stretch), "rest"."""
    try:
        if not os.path.exists(got["path"]): got["status"] = "skip: file not on disk"; return
        if "regions" not in got: rank(got)
        if _web_closed(got): return
        k = got["kind"]; most = None if how in ("b", "rest") else BEST if k == "track" else 2 * BEST
        o = take(got, src="web", kind=k, origin="web", most=most, meta=got.get("meta"), stage=how if how in ("a", "b") else None)
        if not o: log(f"web track {got['key']}: voice pulled out of {len(got.get('stems', []))} stretches in {got['took_a']['separation']:.0f} s"); return
        _line("web", got, o, who_)
        if k == "track" and got["status"] == "done" and os.path.realpath(got["path"]).startswith(os.path.realpath(f"{ROOT}/TEMPORARY/web") + os.sep):
            os.remove(got["path"]); got["copy"] = "deleted after its voice was taken"   # the rule in research/voice/DATA.md: a full track from the web goes as soon as its voice is out
    except Exception as e: got["status"] = f"failed: {type(e).__name__}: {str(e)[:120]}"; log(f"! a web file failed and was set aside: {type(e).__name__}: {str(e)[:120]}")


def _queue_pass(stop, first=True):
    """The web's full tracks, in the main job: the voice is pulled out of the clearest stretch of each (first visit) or of the rest, ahead of the
    listeners; without listeners the main job listens too. (Voice-only files need no separation: the listeners take them at any time, between
    library tracks.) Returns True when it did something."""
    W = records("corpus-web"); did = 0; hands = _listeners()
    for q in [q for q in _queue() if q["kind"] == "track"]:
        if stop() or did >= BATCH or (hands and sum(1 for r in records("corpus-web").values() if _pend(r)) >= LEAD): break
        r = W.get(q["sha1"][:12])
        if _web_closed(r) or (r and _pend(r)) or (first and r and r.get("regions_done")): continue
        got = claim("corpus-web", q["sha1"][:12], make=_web_rec(q))
        if not got: continue
        if not _web_closed(got) and not _pend(got) and not (first and got.get("regions_done")): _web_take(got, "a" if hands else "first" if first else "rest", "web, main job"); did += 1
        give_back("corpus-web", got)
    return did > 0


def status():
    """Where the job is, what it kept, how fast it goes and when it should be done, in plain lines. The pace is taken from the last 40 tracks worked on."""
    when = lambda h: time.strftime("%a %d %b %H:%M", time.localtime(time.time() + h * 3600)); R = records("library")
    if R:
        todo = [r for r in R.values() if r["status"] in ("new", "ranked", "done")]; none = [r for r in R.values() if r["status"].startswith("skip: no singing")]; vis = [r for r in todo if r.get("regions_done")]
        new = [r for r in todo if r["status"] == "new"]; wait = [r for r in todo if r["status"] == "ranked" and not r.get("regions_done")]; seen = [r for r in todo if "sung" in r]
        dry = sum(r["kept"]["dry"] for r in vis); wet = sum(r["kept"]["wet"] for r in vis); rep = sum(r["kept"].get("repeats", 0) for r in vis); sd = sum(r.get("sung_done", 0) for r in vis)
        log(f"Library: {len(todo) + len(none)} tracks; first look done on {len(seen) + len(none)} ({len(none)} have no singing); visited {len(vis)}; finished whole {sum(1 for r in todo if r['status'] == 'done')}; failed {sum(1 for r in R.values() if r['status'].startswith('failed'))}.")
        if vis:
            log(f"  kept so far: {dry / 60:.1f} min voice-only (dry), {wet / 60:.1f} min for pitch and timing (wet), {rep / 60:.1f} min looped copies set aside, from {sd / 60:.1f} min of singing taken ({(dry + wet) / max(sd, 1):.0%} kept, {dry / max(sd, 1):.0%} dry).")
            now = time.time(); V = sorted([r for r in vis if r.get("at", 0) > now - 1500], key=lambda r: r["at"]); look = _alive("corpus-rank.lock")
            share = len(seen) / max(1, len(seen) + len(none)); per = float(np.mean([r["sung"] for r in seen])) if seen else 0.; left = sum(max(0., r["sung"] - r.get("sung_done", 0)) for r in seen if r["status"] != "done") + per * share * len(new); tot = sd + left
            if len(V) >= 4:  # by the clock: the jobs work side by side, so their computing times do not add up to the time it takes
                span = now - V[0]["at"]; tpm = (len(V) - 1) / span * 60
                A = sorted(r["at_a"] for r in todo if r.get("at_a", 0) >= now - 1500)   # the pace of new work is the pace at which voices are pulled out: tracks listened to a second time (better words) do not count
                if len(A) >= 4: tpm = min(tpm, (len(A) - 1) / max(1., now - A[0]) * 60)
                elif any(r.get("again") for r in V): tpm = min(tpm, 60 / max(1., float(np.median([r.get("took_a", {}).get("separation", 30) for r in V])) + 8))
                sps = span / max(1., sum(r.get("sung_last", r["sung_done"]) for r in V[1:])); h1 = (len(wait) + share * len(new)) / tpm / 60; h2 = h1 + left * sps / 3600
                ta = float(np.median([r.get("took_a", {}).get("separation", 0) for r in V])); tb = float(np.median([sum(v for k, v in r.get("took", {}).items() if k != "separation") for r in V]))
                log(f"  pace (last {span / 60:.0f} minutes): {tpm:.1f} tracks a minute; pulling the voice out takes {ta:.0f} s per track on the {'graphics chip' if ENGINE == 'mlx' or device() == 'mps' else 'processor'}, listening {tb:.0f} s per track in each of {_listeners() or 1} listeners.")
                log(f"  first pass (every track visited once): {len(wait)} tracks waiting, {len(new)} not looked at yet -> about {h1:.1f} hours, done around {when(h1)}.")
                log(f"  whole library: about {left / 3600:.1f} hours of singing still to take -> done around {when(h2)}, if it runs without a break.")
            else: log("  pace: fewer than four tracks finished in the last 25 minutes, so no forecast (is the job running?)")
            log(f"  expected in the end: about {(dry + wet) / max(sd, 1) * tot / 3600:.1f} hours of clips ({dry / max(sd, 1) * tot / 3600:.1f} dry) from {tot / 3600:.1f} hours of singing.")
            rej = {}
            for r in vis:
                for k, v in (r.get("rejected") or {}).items(): rej[k] = rej.get(k, 0) + v
            if rej: log("  not kept: " + "; ".join(f"{v / 60:.1f} min {k}" for k, v in sorted(rej.items(), key=lambda q: -q[1])[:5]) + ".")
    W = records("corpus-web"); Q = _queue()
    if Q:
        op = [q for q in Q if not _web_closed(W.get(q["sha1"][:12]))]; fresh = [q for q in op if not (W.get(q["sha1"][:12]) or {}).get("regions_done")]; wv = [r for r in W.values() if r.get("regions_done")]
        ac = sum(q["seconds"] for q in fresh if q["kind"] != "track") / 3600; tr = sum(q["seconds"] for q in fresh if q["kind"] == "track") / 3600
        log(f"Web queue: {len(Q)} files are this job's (sets with their own labels, truth-pair mixes and files under 3 s are not); {len(Q) - len(op)} finished, {len(wv)} visited, {len(fresh)} not visited yet: {ac:.1f} hours stated to be voice only "
            f"(taken by the listeners between library tracks, the clearest minute of each first), {tr:.1f} hours of full tracks (after the library's first pass). Kept so far: {sum(r['kept']['dry'] for r in wv) / 60:.1f} min dry, {sum(r['kept']['wet'] for r in wv) / 60:.1f} min wet from {sum(r['sung_done'] for r in wv) / 60:.1f} min of singing.")
    S = jload(f"{REC}/singers.json") or {}
    log(f"Clips in the own model's folder: {len(glob.glob(f'{ROOT}/TEMPORARY/own/data/house/*/*.json'))} under {len([k for k in S if not k.startswith('_')])} singers. " + ("" if os.path.exists(f"{C}/align.pt") else "None yet: the aligner that places the sounds is still being trained (research/voice/tools/align.py); staged clips are labelled and handed over at the first batch after it."))
    lk = jload(f"{REC}/corpus.lock", {})
    log((f"The main job is running since {lk.get('since')}, pulling voices out on {'the graphics chip (MLX)' if lk.get('engine') == 'mlx' else 'the graphics chip' if lk.get('device') == 'mps' else 'the processor'}" if _alive("corpus.lock") else "! The main job is not running") +
        (f"; {_listeners()} listeners" if _listeners() else "; ! no listener is running (the main job then listens itself, slowly)") + (" and the first-look job run beside it." if _alive("corpus-rank.lock") else "; no first-look job is running.") +
        " Stop all: python3 research/voice/tools/corpus.py stop. Start all: python3 research/voice/tools/corpus.py start")


def start(n=2):
    """corpus.py start [N]: the main job (voices pulled out on the graphics chip through MLX), the first-look job and N listeners, each in the
    background with its own log in data-record/. Jobs that are already running are left alone."""
    env = dict(os.environ, CORPUS_ENGINE=os.environ.get("CORPUS_ENGINE", "mlx"), CORPUS_DEVICE=os.environ.get("CORPUS_DEVICE", "mps")); me = os.path.abspath(__file__)
    if os.path.exists(STOP): os.remove(STOP)
    import align
    env.setdefault("CORPUS_STT", "mlx")   # words by Whisper large-v3-turbo on the graphics chip (measured against small on 12-28, see notes/data.md); CORPUS_STT=cpu goes back
    if env["CORPUS_STT"] == "mlx" and os.path.exists(f"{align.TURBO}/weights.safetensors") and os.path.exists(align.MLXPY):
        if os.path.exists(align.SOCK):   # a door left behind by a helper that was killed: taken away, so that the wait below waits for the new one
            import socket
            try: c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); c.settimeout(2); c.connect(align.SOCK); c.close()
            except OSError: os.remove(align.SOCK)
        subprocess.Popen([align.MLXPY, os.path.abspath(align.__file__), "mlxserve", align.TURBO], stdout=open(f"{REC}/corpus-hear.out", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=dict(env, HF_HUB_OFFLINE="1"), cwd=ROOT)
        t = time.time()
        while not os.path.exists(align.SOCK) and time.time() - t < 90: time.sleep(1)
        log("the shared speech-to-text helper is up (log data-record/corpus-hear.out)" if os.path.exists(align.SOCK) else "! the shared speech-to-text helper did not come up in 90 s (data-record/corpus-hear.out): each listener will start its own")
    for f in glob.glob(f"{REC}/STOP-listen-*") + glob.glob(f"{REC}/STOP-rank"): os.remove(f)
    for lock, args, out in [("corpus.lock", ["run"], "corpus.out"), ("corpus-rank.lock", ["run", "--rank"], "corpus-rank.out")] + [(f"corpus-listen-{i}.lock", ["run", "--listen", str(i)], f"corpus-listen-{i}.out") for i in range(1, int(n) + 1)]:
        start_one(lock, args, out, env); time.sleep(1.5)
    mem(quiet=True)


def start_one(lock, args, out, env=None):
    env = env or dict(os.environ, CORPUS_ENGINE=os.environ.get("CORPUS_ENGINE", "mlx"), CORPUS_DEVICE=os.environ.get("CORPUS_DEVICE", "mps"), CORPUS_STT=os.environ.get("CORPUS_STT", "mlx"))
    if _alive(lock): log(f"already running: {' '.join(args)}"); return
    subprocess.Popen([sys.executable, ME, *args], stdout=open(f"{REC}/{out}", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env, cwd=ROOT); log(f"started: corpus.py {' '.join(args)} (log data-record/{out})")


def stop(wait=240):
    """corpus.py stop: every job finishes the track it is on and ends (nothing is lost; start again with `corpus.py start`)."""
    open(STOP, "w").close(); t0 = time.time(); locks = lambda: [os.path.basename(f) for f in glob.glob(f"{REC}/corpus*.lock") if _alive(os.path.basename(f))]
    while locks() and time.time() - t0 < wait: time.sleep(3)
    log("all jobs have ended" if not locks() else f"! still running after {wait} s: {', '.join(locks())} (they end when their track is done)")


def samples(src="library", n_sec=20.):
    """Six acapellas of about 20 s for the listener's ears, made of clips the checks kept (either tier; voices pulled out of a track, not files that
    came as voice only): the two the checker likes best, two from the middle, and the two worst it still keeps. Written to ~/Downloads without any
    name of a track; which clips they are stays in data-record/acapella-check.json."""
    W = []; busy = _in_hand(src)
    for d in sorted(glob.glob(f"{H}/{src}/*/")):
        if os.path.basename(d.rstrip("/")) in busy: continue
        C = sorted([c for c in (jload(j) for j in glob.glob(f"{d}c[0-9]*.json")) if c and c.get("tier") and not c.get("repeat") and c.get("chain") != "acapella"], key=lambda c: c["at"]); i = 0
        while i < len(C):
            j = i; tot = 0.
            while j < len(C) and tot < n_sec - 4: tot += C[j]["seconds"]; j += 1
            if tot >= n_sec - 8: W.append(dict(track=C[i]["track"], clips=[c["id"] for c in C[i:j]], seconds=round(tot, 1), score=max(c["checks"].get("leak", -90) for c in C[i:j]), sub=max(c["checks"].get("sub", -90) for c in C[i:j])))
            i = j
    if len(W) < 6: log(f"! only {len(W)} stretches of 12 s or more are kept so far: not enough for six samples"); return None
    W.sort(key=lambda w: w["score"]); pick = {}; used = set()
    def choose(order, names):
        for nm in names:
            for w in order:
                if id(w) not in used and (w["track"] not in {pick[k]["track"] for k in pick} or len({q["track"] for q in W}) < 6): pick[nm] = w; used.add(id(w)); break
    choose(W, ["best 1", "best 2"]); choose(W[::-1], ["worst kept 1", "worst kept 2"]); mid = sorted(W, key=lambda w: abs(W.index(w) - len(W) / 2)); choose(mid, ["middle 1", "middle 2"])
    out = os.path.expanduser("~/Downloads"); key = {}
    for nm, w in pick.items():
        parts = []
        for cid in w["clips"]:
            y, _ = sf.read(f"{H}/{src}/{w['track']}/c{cid[-3:]}.wav", dtype="float32"); parts += [y, np.zeros(int(.3 * SR), "f4")]
        y = np.concatenate(parts[:-1]); y = y / (rms(y[np.abs(y) > 1e-4]) + 1e-9) * 10 ** (-20 / 20); y = y * min(1., .9 / (np.abs(y).max() + 1e-9))
        save(f"{out}/acapella check - {nm}.wav", y); key[nm] = w
    jsave(f"{REC}/acapella-check.json", dict(made=time.strftime("%Y-%m-%d %H:%M"), chain=CHAIN, gate=GATE, samples=key, pool=len(W)))
    log(f"six samples written to ~/Downloads (acapella check - best/middle/worst kept), chosen from {len(W)} kept stretches; leak estimate from {W[0]['score']} (best) to {W[-1]['score']} dB (worst kept)")
    return key


# ---------------------------------------------------------------- command line
def main():
    a = sys.argv[1:]
    if not a: print(__doc__); return
    if a[0] == "truth":
        if a[1:2] == ["build"]: truth_build()
        elif a[1:2] == ["more"]: truth_build(more=True)
        elif a[1:2] == ["run"]:
            only = None
            if "--only" in a: i = a.index("--only"); lo, hi = a[i + 1].split("-"); only = set(range(int(lo), int(hi) + 1)); a = a[:i] + a[i + 2:]
            truth_run(a[2:], only); truth_report()
        elif a[1:2] == ["remeasure"]: truth_remeasure(); truth_report()
        elif a[1:2] == ["echo"]: truth_echo(a[2:])
        elif a[1:2] == ["rules"]: truth_rules()
        elif a[1:2] == ["calibrate"]:
            only = chains = None
            if "--only" in a: i = a.index("--only"); lo, hi = a[i + 1].split("-"); only = set(range(int(lo), int(hi) + 1)); a = a[:i] + a[i + 2:]
            if "--chains" in a: i = a.index("--chains"); chains = set(a[i + 1].split(",")); a = a[:i] + a[i + 2:]
            truth_calibrate(float(a[2]) if len(a) > 2 else -27., only, chains)
        else: truth_report()
    elif a[0] == "mlxworker": mlx_worker(a[1], a[2])
    elif a[0] == "check": check_file(a[1], a[a.index("--mix") + 1] if "--mix" in a else None)
    elif a[0] == "scan": scan()
    elif a[0] == "handover": _hand_over(a[1] if len(a) > 1 else "library", 0, "by hand, everything staged so far")
    elif a[0] == "mem": mem()
    elif a[0] == "spoken":
        if len(a) > 1 and a[1] == "status": spoken_status()
        elif len(a) > 1 and a[1] == "export": spoken_export()
        else:
            guard("the speech sets", room=1.6); spoken(int(a[1]) if len(a) > 1 and a[1].isdigit() else None, next((x for x in a[1:] if not x.isdigit() and not x.startswith("--")), None))
            if "--export" in a: spoken_export()
    elif a[0] == "again": again(a[1] if len(a) > 1 else "library")
    elif a[0] == "realign": guard("placing sounds again", room=1.8); realign(a[1] if len(a) > 1 else "web", a[2] if len(a) > 2 else "acapella")
    elif a[0] == "superseded": superseded("--delete" in a)
    elif a[0] == "start": start(a[1] if len(a) > 1 else 2)
    elif a[0] == "stop": stop()
    elif a[0] == "room": room_fill(next((q for q in a[1:] if not q.startswith("--")), "library"), "--again" in a)
    elif a[0] == "run" and "--rank" in a: look_ahead()
    elif a[0] == "run" and "--listen" in a: listen(a[a.index("--listen") + 1])
    elif a[0] == "run": run(once="--once" in a, limit=int(a[a.index("--limit") + 1]) if "--limit" in a else None)
    elif a[0] == "voices": voices_fit()
    elif a[0] == "regrade": log(f"{regrade()} clips graded again")
    elif a[0] == "redo":
        R = records("library")
        for r in [r for r in R.values() if r.get("regions_done")]:
            o = take(r, kind=r.get("kind") or "track", chain_name=r.get("chain") or CHAIN, redo=True); records_save("library", R, only=[r]); log(f"listened again: {o['sung_done'] / 60:.1f} min of singing -> {o['kept']['dry']:.0f} s voice-only, {o['kept']['wet']:.0f} s for pitch and timing")
    elif a[0] == "status": status()
    elif a[0] == "samples": samples()
    elif a[0] == "export": log(f"{export(confirmed='--confirmed' in a)} clips handed to the own model")
    elif a[0] == "labels": n = relabel(); log(f"{n} staged clips labelled; {steer_lines('library')} clips written for the steering layer")
    elif a[0] == "confirm": jsave(f"{REC}/corpus-confirmed.json", dict(said=" ".join(a[1:]), date=time.strftime("%Y-%m-%d %H:%M"))); log("confirmed: the whole library and the web queue will be processed and clips handed to the own model")
    elif a[0] == "sep":
        nm = a[a.index("--chain") + 1] if "--chain" in a else CHAIN; x = read(a[1]); v = chain(x, nm); save(f"{a[2]}-vocals.wav", v); log(f"voice written to {a[2]}-vocals.wav by {nm}")
    else: print(__doc__)


CHAIN = os.environ.get("CORPUS_CHAIN", "kimbl")  # the chain used for real work: measures the same as bs1296 (the one the listener heard) on the truth test and runs three times as fast on the graphics chip (see notes/data.md)
if __name__ == "__main__": main()
