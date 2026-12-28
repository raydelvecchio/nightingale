#!/usr/bin/env python3
"""Corpus: real house vocals, cleaned, checked and labelled, for the studio's own singer (tools/own.py).

corpus.py setup                         its own Python (models/corpus/.venv) and the separation models
corpus.py truth build | run CHAIN... | report      the truth test: known voices mixed with known bands, separated, measured against the truth
corpus.py sep FILE OUT [--chain NAME]   the voice of any recording by the chosen chain, as OUT-vocals.wav
corpus.py check STEM [--mix FILE]       is this ONLY a voice? what is left of the band, how wet, is it a person at all; one line per finding, `!` if it fails

Working audio lives in TEMPORARY/corpus/ (deleted when training ends); the record of every source file is in data-record/ (kept).
Neither is committed. Music on this computer is only ever read where it is: never copied, moved or changed.
It is polite to the machine: one process, 3 threads, low priority. Notes: research/voice/notes/data.md."""
import glob, hashlib, json, math, os, re, subprocess, sys, time, warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = f"{ROOT}/models/corpus"; PY = f"{C}/.venv/bin/python"
H = f"{ROOT}/TEMPORARY/corpus"      # working audio: truth mixes, stems, clips. Deleted when training ends
REC = f"{ROOT}/data-record"         # one line per source file: what it was and what was taken from it. Kept, never committed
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
        if not os.path.exists(f"{C}/sep/{fn}"): raise SystemExit(f"! the separation model {fn} is not downloaded yet (models/corpus/dl_models.sh)")
        m = Separator(log_level=logging.ERROR, model_file_dir=f"{C}/sep", output_dir=f"{H}/tmp", output_format="WAV", normalization_threshold=1.0, sample_rate=SR, use_soundfile=True,
                      mdxc_params=dict(segment_size=256, override_model_segment_size=False, batch_size=1, overlap=int(os.environ.get("CORPUS_OVERLAP", "2")), pitch_shift=0))
        if device() == "cpu": m.torch_device = m.torch_device_cpu; m.torch_device_mps = None; m.onnx_execution_provider = ["CPUExecutionProvider"]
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
    for nm in names:
        out = f"{T}/stems/{nm}"; res = jload(f"{out}/result.json", {}); os.makedirs(out, exist_ok=True); pace0 = train_pace(); t_all = 0.; sec = 0.
        for it in S:
            if it["id"] in res: continue
            wait_for_memory(); mix = read(f"{T}/mix/{it['id']}.wav"); t = time.time(); st = chain(mix, nm); dt = time.time() - t
            save(f"{out}/{it['id']}.flac", st, sub="PCM_16")
            m = truth_measure(st, read(f"{T}/voice/{it['id']}.wav"), read(f"{T}/band/{it['id']}.wav"), it["labels"]); m["time"] = round(dt, 1); res[it["id"]] = m; jsave(f"{out}/result.json", res)
            t_all += dt; sec += it["seconds"]; log(f"  {nm} {it['id']} vbr {it['vbr']:+d} {'wet' if it['wet'] else 'dry'}: left {m['left']} gap {m['gap']} lost {m['lost']} sdr {m['sdr']}  ({dt:.0f} s)")
        if sec: log(f"{nm}: {sec / t_all:.1f} times faster than real time on {device()}; training pace {pace0} -> {train_pace()} s/step")
        _sep.clear()


def truth_report():
    S = {s["id"]: s for s in jload(f"{T}/set.json", [])}; rows = []
    cols = ["left", "under", "gap", "left_kick", "left_bass", "left_mid", "left_hat", "lost", "cons_kept", "breath_kept", "art", "sdr"]
    for f in sorted(glob.glob(f"{T}/stems/*/result.json")):
        R = jload(f); nm = os.path.basename(os.path.dirname(f))
        if len(R) < len(S): nm += f" ({len(R)}/{len(S)})"
        med = lambda c, q=50: (lambda v: float(np.percentile(v, q)) if v else float("nan"))([r[c] for r in R.values() if r.get(c) is not None])
        sp = sum(S[i]["seconds"] for i in R if i in S) / max(1e-9, sum(r["time"] for r in R.values()))
        rows.append((med("left"), nm, [med(c) for c in cols], med("left", 90), med("gap", 90), sp))
    log("Truth test: what each separator leaves of the band and takes from the voice (median over the mixes, dB).")
    log("left, under, gap, kick, bass, mid, hat: band left in the stem, under the voice level (more negative = cleaner). lost: voice removed. kept: consonants and breaths that survive (0 = all).")
    log(f"{'chain':28s}" + "".join(f"{c.replace('left_', ''):>8s}" for c in cols) + "  left90  gap90  x real time")
    for _, nm, v, l90, g90, sp in sorted(rows): log(f"{nm:28s}" + "".join(f"{x:8.1f}" for x in v) + f"{l90:8.1f}{g90:7.1f}{sp:8.1f}")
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
        for a in range(0, len(y), 16000 * 30):
            seg = y[a:a + 16000 * 30]
            if len(seg) < 1600: break
            hid = m.mel2hidden(m.mel_extractor(torch.from_numpy(seg).float().unsqueeze(0), center=True)).squeeze(0).cpu().numpy(); k = len(seg) // 160
            F.append(m.decode(hid, thred=.03)[:k]); Cf.append(hid.max(1)[:k])
        f = np.concatenate(F) if F else np.zeros(0); c = np.concatenate(Cf) if Cf else np.zeros(0)
    else:
        import pyworld
        f, _ = pyworld.harvest(np.asarray(x, "f8"), SR, f0_floor=70, f0_ceil=1100, frame_period=10); c = (f > 0).astype("f4")
    f = np.pad(np.asarray(f, "f4"), (0, max(0, n - len(f))))[:n]; c = np.pad(np.asarray(c, "f4"), (0, max(0, n - len(c))))[:n]; f[(f < 60) | (f > 1400)] = 0
    return (f, c) if conf else f


def _runs(mask):
    e = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]]))); return list(zip(e[::2], e[1::2]))


def look(stem, rest=None, f0=None, n=4096):
    """Measure a stem (mono or stereo) without knowing the truth. `rest` is the track minus the stem when there is a track. Returns a dict of dB values (see above)."""
    s = stem.mean(1) if stem.ndim > 1 else stem; s = np.asarray(s, "f8"); m = {}
    if f0 is None: f0 = pitch_of(s)
    S = np.abs(spec(np.pad(s, (n // 2, n // 2)), n, HOPC)) ** 2; Tn = min(len(S), len(f0)); S = S[:Tn]; f0 = f0[:Tn]; fr = np.arange(S.shape[1]) * SR / n
    v = f0 > 0; pt = S.sum(1); act = float(pt[v].mean()) if v.sum() > 20 else float(np.percentile(pt, 90)) + 1e-20
    near = np.convolve(v, np.ones(31), "same") > 0; gap = ~near; m["voiced"] = round(float(v.mean()), 3); m["gap_share"] = round(float(gap.mean()), 3)
    if v.sum() > 20:
        lim = np.minimum(.72 * f0, f0 - 30); under = (fr[None, :] < lim[:, None]) & (fr[None, :] > 25); m["sub"] = dB((S * under)[v].sum() / (pt[v].sum() + 1e-20))
    if gap.sum() > 20:
        m["gap"] = dB(pt[gap].mean() / act); m["low_gap"] = dB(S[gap][:, (fr > 25) & (fr < 300)].sum(1).mean() / act)
    # how much of the rest of the track shows up in the stem. Where the voice is absent (between phrases, under its pitch, between its harmonics)
    # the stem should hold nothing that moves in step, wave for wave, with the rest; what does is band. Phases are compared, so a voice that
    # merely sings in time with the band does not count. The gain found there is applied to the whole block to estimate the band under the voice.
    if rest is not None:
        r = rest.mean(1) if rest.ndim > 1 else rest; Sc = spec(np.pad(s, (n // 2, n // 2)), n, HOPC)[:Tn]; Rc = spec(np.pad(np.asarray(r, "f8"), (n // 2, n // 2)), n, HOPC)[:Tn]
        PR = np.abs(Rc) ** 2; X = Sc * np.conj(Rc); ph = fr[None, :] / np.maximum(f0, 1)[:, None]
        free = gap[:, None] | (v[:, None] & ((np.abs(ph - np.round(ph)) > .3) | (fr[None, :] < np.minimum(.72 * f0, f0 - 30)[:, None]))); free[:, :3] = False
        e = [3]
        while e[-1] < S.shape[1]: e.append(min(S.shape[1], max(e[-1] + 8, int(e[-1] * 1.3))))
        tb = 40; nb = Tn // tb; ker = np.ones(7); fb = free[:nb * tb]; gb = gap[:nb * tb, None]
        def est(Rx):
            lk = np.zeros(nb); lkg = np.zeros(nb); PRx = np.abs(Rx) ** 2; Xr = (Sc[:nb * tb] * np.conj(Rx)).real
            for a_, b_ in zip(e[:-1], e[1:]):
                f_ = fb[:, a_:b_]; num = (Xr[:, a_:b_] * f_).reshape(nb, -1).sum(1); den = (PRx[:, a_:b_] * f_).reshape(nb, -1).sum(1)
                allp = PRx[:, a_:b_].reshape(nb, -1).sum(1)
                # the band's gain in the stem, averaged over about 3 s so chance agreement cancels; where little of the band falls outside the voice the gain is pulled to zero, not guessed
                h = np.clip(np.convolve(num, ker, "same") / (np.convolve(den, ker, "same") + .1 * np.convolve(allp, ker, "same") + 1e-20), 0, 1)
                lk += h ** 2 * allp; lkg += h ** 2 * (PRx[:, a_:b_] * gb).reshape(nb, -1).sum(1)
            return lk, lkg
        lk, lkg = est(Rc[:nb * tb])
        # the same measurement against the rest moved in time, where nothing can truly agree: what chance alone gives. Only what stands above it counts
        null = [est(np.roll(Rc[:nb * tb], k, 0)) for k in (-61, -37, -17, 13, 29, 53)]; lk0 = np.sort([q[0].sum() for q in null])[-2]; lkg0 = np.sort([q[1].sum() for q in null])[-2]
        vb = v[:nb * tb].reshape(nb, tb).sum(1) > 0; pv_ = pt[:nb * tb].reshape(nb, tb)[vb].sum() + 1e-20
        m["leak"] = dB(max(0., lk.sum() - lk0) / pv_ + 1e-9); m["leak_floor"] = dB(lk0 / pv_)
        if gap.sum() > 20: m["leak_gap"] = dB(max(0., lkg.sum() - lkg0) / gap[:nb * tb].sum() / act + 1e-9); m["leak_gap_floor"] = dB(lkg0 / gap[:nb * tb].sum() / act)
        m["rest_level"] = dB(PR[v].sum(1).mean() / act) if v.sum() else None
    # how the sound rings after a phrase ends
    lv = 10 * np.log10(pt + 1e-20); tails = []
    for a, b in _runs(v):
        if b - a < 15 or b + 45 > Tn or v[b:b + 45].any(): continue
        tails.append(float(np.mean(lv[b + 15:b + 45]) - np.mean(lv[b - 10:b])))
    if len(tails) >= 2: m["tail"] = round(float(np.median(tails)), 1); m["tails"] = len(tails)
    # is the pitch a person's
    if v.sum() > 50:
        st = 12 * np.log2(np.maximum(f0, 1) / 440); still = np.zeros(Tn, bool); jumps = 0; notes = 0
        for a, b in _runs(v):
            if b - a < 25: continue
            x = st[a:b]
            for i in range(0, b - a - 25):
                w = x[i:i + 25]
                if w.max() - w.min() < .12: still[a + i:a + i + 25] = True
            d = np.abs(x[2:] - x[:-2]); big = np.flatnonzero(d > .9); notes += 1 + int((np.abs(np.diff(np.round(x))) > 0).sum() > 0)
            jumps += len([i for i in big if i >= 5 and i + 7 < len(x) and np.ptp(x[i - 5:i]) < .15 and np.ptp(x[i + 2:i + 7]) < .15])
        m["flat"] = round(float(still[v].mean()), 3); m["jumps"] = round(float(jumps / max(1., v.sum() / FPS)), 3)
    return {k: (round(x, 1) if isinstance(x, float) and k not in ("voiced", "gap_share", "flat", "jumps") else x) for k, x in m.items()}


# ---------------------------------------------------------------- the track around the voice: tempo, beats, bars, key
# Measured on the whole track before the voice is taken out. House and techno keep one tempo from start to end, so the grid is one tempo and
# one starting point fitted to every kick in the track; it then also holds in the breakdowns, where the kick is silent and most singing happens.
NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]); MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
EH = 220; EFPS = SR / EH


def _envs(y):
    """How sharply the low end (kick), the middle (clap, snare) and the top (hats) rise, about 200 times a second."""
    from scipy.signal import butter, sosfilt
    out = []
    for lo, hi in ((30, 150), (150, 4000), (7000, 16000)):
        z = sosfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), y); n = len(z) // EH; e = np.sqrt((z[:n * EH].reshape(n, EH) ** 2).mean(1)); e = e / (np.percentile(e, 95) + 1e-9)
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
    # kicks land on the beat; a bass on the off-beat rises more slowly and a hat is not in this band
    d0, sure = phase(ek, 0, n / EFPS)
    if d0 is None: return dict(bpm=None)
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


def records_save(name, R):
    os.makedirs(REC, exist_ok=True)
    with open(f"{REC}/{name}.jsonl.tmp", "w") as f:
        for r in R.values(): f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(f"{REC}/{name}.jsonl.tmp", f"{REC}/{name}.jsonl")


def seconds_of(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True)
    try: return float(r.stdout.strip())
    except ValueError: return 0.


def _audio_under(top, skip=()):
    for d, dirs, files in os.walk(top):
        dirs[:] = [q for q in dirs if not q.startswith(".") and q not in PRUNE and not q.endswith((".photoslibrary", ".app", ".musiclibrary", ".venv")) and os.path.join(d, q) not in skip and "voice memo" not in q.lower()]
        for f in files:
            if f.lower().endswith(AUDIO) and not f.startswith("."): yield os.path.join(d, f)


def scan(quiet=False):
    """Find the music on this computer. ~/Music is taken into the record (data-record/library.jsonl); other folders with music are only counted
    and listed (data-record/other-folders.json) until someone confirms them. Nothing is opened for writing, moved or copied."""
    R = records("library"); skip = {f"{HOME}/Music/Nightingale", ROOT}; seen = set(); new = 0; names = {}
    for r in R.values():
        if r.get("status") != "gone": names.setdefault((r.get("name_key"), round(r.get("seconds", 0) / 3)), r["key"])
    for p in sorted(_audio_under(f"{HOME}/Music", skip)):
        try: st = os.stat(p)
        except OSError: continue
        key = hashlib.sha1(p.encode()).hexdigest()[:12]; seen.add(key); r = R.get(key)
        if r and r.get("bytes") == st.st_size and r.get("mtime") == int(st.st_mtime): continue
        sec = seconds_of(p); nk = re.sub(r"[^a-z0-9]+", " ", re.sub(r"^\d+[\s._-]+", "", os.path.splitext(os.path.basename(p))[0].lower())).strip()
        r = dict(key=key, path=p, bytes=st.st_size, mtime=int(st.st_mtime), seconds=round(sec, 1), name_key=nk, status="new", found=time.strftime("%Y-%m-%d %H:%M")); new += 1
        if sec < 60: r["status"] = "skip: shorter than a minute"
        elif sec > 1200: r["status"] = "skip: longer than 20 minutes (a mix of many tracks)"
        elif any(os.path.basename(p).lower().startswith(t) for t in TAKES): r["status"] = "skip: one of the studio's own takes"
        else:
            dup = names.get((nk, round(sec / 3)))
            if dup and dup != key: r["status"] = f"skip: same track as {dup}"
            else: names[(nk, round(sec / 3))] = key
        R[key] = r
    for k, r in R.items():
        if k not in seen and r.get("status") in ("new",): r["status"] = "gone"
    records_save("library", R)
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


# ---------------------------------------------------------------- from a stretch of singing to labelled clips
# GATE: the bars a clip has to clear. Set on the truth test (corpus.py truth calibrate) and by the listener's ratings of the "acapella check" files.
GATE = dict(
    dry=dict(leak=-40., sub=-30., low_gap=-45., tail=-22., between=-9.),   # tier "dry": voice only, nothing audible behind it, no room: trains everything
    wet=dict(leak=-24., sub=-18.),                                          # tier "wet": the voice is clearly in front: trains pitch, timing and expression only
    words=.55, sure_dry=.5, sure_wet=.35, flat=.45, jumps=.8)


def grade(m, al=None, wp=None, lang="en"):
    """Tier of a clip from its measurements: ("dry" | "wet" | None, [why not dry / why dropped])."""
    why = []; drop = []; g = GATE
    if m.get("voiced", 0) < .15: drop.append("hardly any sung pitch")
    if m.get("flat", 0) > g["flat"]: drop.append("pitch held machine-still (vocoder, hard tuning or a synth)")
    if m.get("jumps", 0) > g["jumps"]: drop.append("notes change without any slide (hard tuning or a chopped sample)")
    if lang != "en": drop.append(f"language {lang}")
    if al is None: drop.append("words could not be placed")
    else:
        if al.get("unknown"): drop.append("a word the dictionary does not have")
        if al.get("sure", 0) < g["sure_wet"]: drop.append("sounds do not match the words")
        elif al.get("sure", 0) < g["sure_dry"]: why.append("sounds match the words only loosely")
    if wp is not None and wp < g["words"]: why.append("speech-to-text unsure of the words")
    for k, lim in g["wet"].items():
        if m.get(k) is not None and m[k] > lim: drop.append(f"{k} {m[k]} over {lim}")
    for k, lim in g["dry"].items():
        if m.get(k) is not None and m[k] > lim: why.append(f"{k} {m[k]} over {lim}")
    if "leak" in m and m.get("leak_floor", -99) > g["dry"]["leak"]: why.append("band too loud to prove the voice clean")
    return (None, drop) if drop else ("wet", why) if why else ("dry", [])


def phrases(v, words, total, least=3., most=12., gap=.3, edge=.3):
    """Cut a stretch of singing into clips of 3 to 12 s at its silences. v: voiced per 10 ms. words: [(text, start, end, p)]. Returns [(start, end)] seconds."""
    busy = np.zeros(int(total * FPS) + 2, bool); busy[:len(v)] |= v[:len(busy)]
    for _, a, b, _ in words: busy[int(a * FPS):int(b * FPS) + 1] = True
    P = [(a / FPS, b / FPS) for a, b in _runs(busy)]; M = []
    for a, b in P:
        if M and a - M[-1][1] < gap: M[-1][1] = b
        else: M.append([a, b])
    M = [m for m in M if m[1] - m[0] > .25]; out = []; cur = None
    for a, b in M:
        if cur is None: cur = [a, b]
        elif b - cur[0] <= most and (cur[1] - cur[0] < least or a - cur[1] < 1.2): cur[1] = b
        else: out.append(cur); cur = [a, b]
    if cur: out.append(cur)
    res = []
    for i, (a, b) in enumerate(out):
        if b - a < 1.5 or b - a > most + 1: continue  # too short to learn from, or one unbroken line longer than a clip may be
        lo = out[i - 1][1] if i else 0.; hi = out[i + 1][0] if i + 1 < len(out) else total
        res.append((max(lo, a - min(edge, (a - lo) / 2 if i else a)), min(hi, b + min(edge, (hi - b) / 2 if i + 1 < len(out) else total - b))))
    return [(round(a, 3), round(b, 3)) for a, b in res if b - a >= 2.]


def notes_of(al, f0, off=0.):
    """A note for every sound. al: alignment of the clip. f0: sung pitch per 10 ms of the clip. A vowel sung over several notes is repeated once per note.
    Returns (ph, durs, notes, words, syllables); syllables: [vowel start, end, sounds before the vowel, midi]."""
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
        keep = [r for r in runs if r[1] - r[0] >= 14]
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
            syl.append([round(S[vi], 3), round(E[vi + len(co)] if co else E[vi], 3), " ".join(on), n1 if n1 else None]); k = vi + 1 + len(co)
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
    f0, cf = activity(rec["path"]); R = regions(f0, cf); rec["regions"] = R; rec["sung"] = round(sum(b - a for a, b in R), 1); rec["voiced_share"] = round(float(((cf > .5) & (f0 > 0)).mean()), 3)
    if rec.get("status") == "new": rec["status"] = "ranked"
    return rec


def take(rec, src="library", kind="track", chain_name=None, origin="library", only=None):
    """One source file: find the singing, pull the voice out (unless it is an acapella already), check it, hear the words, cut clips, label them.
    Writes TEMPORARY/corpus/SRC/KEY/: ctx.json, the voice of each sung stretch (flac), cNNN.wav + cNNN.json per clip. Returns the summary that goes in the record."""
    import align
    chain_name = chain_name or CHAIN; key = rec["key"]; d = f"{H}/{src}/{key}"; os.makedirs(d, exist_ok=True); t0 = time.time(); x = read(rec["path"]); dur = len(x) / SR
    if "sha1" not in rec: rec["sha1"] = file_sha1(rec["path"])
    if "regions" not in rec: rank(rec)
    ctx = dict(seconds=round(dur, 1))
    if kind == "track": ctx.update(grid(x)); ctx["key"], ctx["key_sure"] = key_of(x); ctx["grid_from"] = "track"
    else: ctx.update(bpm=rec.get("bpm"), grid_from="tag" if rec.get("bpm") else None)
    jsave(f"{d}/ctx.json", ctx); G = ctx if ctx.get("bpm") and ctx.get("t0") is not None else None
    clips = []; rej = {}; t_sep = 0.; sung = 0.; n = 0
    def no(why, sec): rej[why] = round(rej.get(why, 0) + sec, 1)
    for ri, (a, b) in enumerate(rec["regions"]):
        if only is not None and ri not in only: continue
        seg = x[int(a * SR):int(b * SR)]; sung += b - a
        if kind == "track":
            wait_for_memory(); t = time.time(); stem = chain(seg, chain_name); t_sep += time.time() - t; rest = seg - stem
        else: stem, rest = seg, None
        save(f"{d}/voice-{int(a):04d}.flac", stem, sub="PCM_16"); sm = stem.mean(1); f0 = pitch_of(sm)
        if (f0 > 0).mean() < .08: no("no sung pitch once the band was removed (a synth or an effect, not a voice)", b - a); continue
        W, lang, lp_ = align.hear(sm)
        if not W: no("no words heard", b - a); continue
        if lang != "en" and lp_ > .6: no(f"language: {lang}", b - a); continue
        tune = tuning(f0); P = phrases(f0 > 0, W, b - a); used = 0.
        for ca, cb in P:
            cw = [(w, s_ - ca, e_ - ca, p_) for w, s_, e_, p_ in W if ca <= (s_ + e_) / 2 <= cb]
            if not cw: no("no words in the phrase", cb - ca); continue
            y = sm[int(ca * SR):int(cb * SR)]; fc = f0[int(ca * FPS):int(ca * FPS) + int((cb - ca) * FPS) + 1]
            m = look(stem[int(ca * SR):int(cb * SR)], None if rest is None else rest[int(ca * SR):int(cb * SR)], fc)
            al = align.align(y, [(w, s_, e_) for w, s_, e_, _ in cw]); wp = float(np.mean([p_ for *_, p_ in cw])); tier, why = grade(m, al, wp, "en")
            cid = f"{key}-{n:03d}"; n += 1; used += cb - ca
            c = dict(id=cid, src=src, origin=origin, track=key, at=round(a + ca, 3), seconds=round(cb - ca, 3), tier=tier, why=why, chain=chain_name if kind == "track" else "acapella", checks=m,
                     text=" ".join(w for w, *_ in cw), words_sure=round(wp, 3), lang="en", made=time.strftime("%Y-%m-%d %H:%M"))
            if al is not None and tier is not None:
                ph, durs, notes, widx, syl = notes_of(al, fc, tune); durs[-1] = round(durs[-1] + (len(y) / SR - sum(durs)), 4)
                c.update(ph=ph, ph_durs=durs, notes=notes, words=widx, sure=al["sure"], tuning_cents=round(tune * 100), syllables=syl, f0=[int(round(q)) for q in fc])
                if G:
                    per = 60 / G["bpm"]; c.update(bpm=G["bpm"], beat0=round((G["t0"] - (a + ca)) % per, 4), first_bar=round((G["t0"] - (a + ca)) % (4 * per), 4), key=ctx.get("key"),
                                                  grid=dict(source=ctx["grid_from"], steady=ctx.get("steady"), err_ms=ctx.get("err_ms"), beat_sure=ctx.get("beat_sure"), bar_sure=ctx.get("bar_sure")))
                    for sy in syl: sy += list(beat_pos(a + ca + sy[0], G))  # beat in the bar, ms from the nearest sixteenth
                save(f"{d}/c{n - 1:03d}.wav", y)
            else: no(why[0] if why else "dropped", cb - ca)
            jsave(f"{d}/c{n - 1:03d}.json", c); clips.append(c)
        if b - a - used > 1: no("between phrases, or phrases too short or too long to cut", b - a - used)
    # the same sampled line repeated through a track: keep the two cleanest for training, mark the rest
    seen = {}
    for c in sorted([c for c in clips if c["tier"]], key=lambda c: c["checks"].get("leak", 0)):
        k = re.sub(r"[^a-z ]", "", c["text"].lower()); seen[k] = seen.get(k, 0) + 1
        if seen[k] > 2: c["repeat"] = True; jsave(f"{d}/c{int(c['id'][-3:]):03d}.json", c)
    keep = lambda t: round(sum(c["seconds"] for c in clips if c["tier"] == t and not c.get("repeat")), 1)
    out = dict(status="done", date=time.strftime("%Y-%m-%d %H:%M"), chain=chain_name if kind == "track" else "acapella", sung=round(sung, 1), clips=[c["id"] for c in clips if c["tier"]],
               kept=dict(dry=keep("dry"), wet=keep("wet"), repeats=round(sum(c["seconds"] for c in clips if c.get("repeat")), 1)), rejected=rej,
               leak_median=(lambda v: round(float(np.median(v)), 1) if v else None)([c["checks"]["leak"] for c in clips if c["tier"] and "leak" in c["checks"]]),
               bpm=ctx.get("bpm"), steady=ctx.get("steady"), compute_s=round(time.time() - t0), separate_s=round(t_sep))
    rec.update(out); return out


def steer_lines(src):
    """What the steering layer learns house phrasing from: one line per clip in TEMPORARY/steer/labels/SRC.jsonl. No names: clip ids only."""
    out = f"{ROOT}/TEMPORARY/steer/labels"; os.makedirs(out, exist_ok=True); n = 0
    with open(f"{out}/{src}.jsonl.tmp", "w") as f:
        for js in sorted(glob.glob(f"{H}/{src}/*/c*.json")):
            c = jload(js)
            if not c or not c.get("tier") or "syllables" not in c: continue
            g = c.get("grid") or {}; sure = "high" if g.get("source") == "track" and g.get("steady") and (g.get("beat_sure") or 0) > 3 else "low"
            f.write(json.dumps(dict(id=c["id"], source=c["track"], at=c["at"], seconds=c["seconds"], tier=c["tier"], repeat=bool(c.get("repeat")), bpm=c.get("bpm"), first_bar=c.get("first_bar"),
                                    tempo_sure=sure if c.get("bpm") else "none", bar_sure="high" if sure == "high" and (g.get("bar_sure") or 0) >= 1.5 else "low" if c.get("bpm") else "none",
                                    grid_from=g.get("source"), syllables=[sy[:4] for sy in c["syllables"]], grid_ms=[sy[5] if len(sy) > 5 else None for sy in c["syllables"]])) + "\n"); n += 1
    os.replace(f"{out}/{src}.jsonl.tmp", f"{out}/{src}.jsonl"); return n


def export(src="library", confirmed=None):
    """Clips into the own model's folder, in its data contract. Held back until the listener has confirmed the acapella samples by ear."""
    ok = jload(f"{REC}/corpus-confirmed.json")
    if not ok and not confirmed: log("! not exported: the listener has not confirmed the acapella samples yet (corpus.py confirm \"what they said\")"); return 0
    dst = f"{ROOT}/TEMPORARY/own/data/house"; n = 0
    for js in sorted(glob.glob(f"{H}/{src}/*/c*.json")):
        c = jload(js); wav = js[:-5] + ".wav"
        if not c or not c.get("tier") or c.get("repeat") or "ph" not in c or not os.path.exists(wav): continue
        sg = f"H-{c['track']}"; o = f"{dst}/{sg}/{c['id']}"
        if os.path.exists(o + ".json"): continue
        os.makedirs(os.path.dirname(o), exist_ok=True)
        j = dict(ph=c["ph"], ph_durs=c["ph_durs"], notes=c["notes"], words=c["words"], source="house", origin=c["origin"], tier=c["tier"], lang=c["lang"], clip=c["id"], chain=c["chain"])
        for k in ("bpm", "beat0", "key", "first_bar"):
            if c.get(k) is not None: j[k] = c[k]
        subprocess.run(["cp", wav, o + ".wav"], check=True); jsave(o + ".json", j); n += 1
    return n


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
        else: truth_report()
    elif a[0] == "scan": scan()
    elif a[0] == "sep":
        nm = a[a.index("--chain") + 1] if "--chain" in a else CHAIN; x = read(a[1]); v = chain(x, nm); save(f"{a[2]}-vocals.wav", v); log(f"voice written to {a[2]}-vocals.wav by {nm}")
    else: print(__doc__)


CHAIN = "bs1296"  # the chain used for real work; set by the truth test (see notes/data.md)
if __name__ == "__main__": main()
