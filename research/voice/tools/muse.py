#!/usr/bin/env python3
"""Muse: sung vocals made on this computer by a generative music model, from words and a description of the voice.
It writes many takes, pulls the voice out of each, measures tempo, key and words, fits the good ones to the song and keeps the best.

muse.py make NAME "hold me close tonight / don't let go" --style "melodic house" --voice "breathy female pop vocal" --bpm 128 --key "A minor" [--bars 4] [--n 4] [--seconds 20] [--mode acap|song|both] [--seed 1]
muse.py adlib NAME "yeah|oh|let's go" --voice "gritty male hype ad-libs" --bpm 128 --key "A minor" [--n 4]
muse.py sing GUIDE.wav|SCORE.txt ["lyrics"] --voice "..." [--style "..."] [--noise 0.3] [--strength 1] [--n 4] [--name SET]
    a guide vocal (any exact, even robotic, singing of the line, or a score already sung into sounds/) re-sung by the model: --noise is how much of the
    guide's own sound the take starts from (0 keeps only its timing and words, 0.3 also its notes, more keeps its voice too); writes sounds/SET/sung-v1-K.wav
muse.py split FILE [OUT]      the voice of any recording, as OUT-vocals.wav and OUT-rest.wav
muse.py check FILE --bpm 128 --key "A minor" ["words"]    measure a vocal file

Lyrics: "/" or new lines separate sung lines. Results: sounds/NAME/hook-v1-TAKE.wav (best take first, one whole pass of the lyric starting on a downbeat),
lineN-v1-1.wav (each line of the best take), words.json (what each file says) and timing.json (tempo, key, scores, word times in beats).
Models and its own Python live in models/muse (see `muse.py setup`)."""
import argparse, difflib, glob, json, os, re, subprocess, sys, time, warnings

ROOT = os.path.abspath(os.path.join(__file__, "../../../.."))  # this file is in research/voice/tools: four steps up is the repository
M = f"{ROOT}/models/muse"
PY = f"{M}/.venv/bin/python"
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{M}/.venv") and not os.environ.get("MUSE_NO_EXEC"):
    os.execv(PY, [PY, os.path.abspath(__file__), *sys.argv[1:]])
os.environ.update(TORCH_HOME=f"{M}/torch", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTORCH_ENABLE_MPS_FALLBACK="1")
warnings.filterwarnings("ignore")
import numpy as np, soundfile as sf

SR = 44100
SEM = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAXSTRETCH, MAXSHIFT = .08, 2  # how far a take may be stretched (share of tempo) or shifted (semitones) before it is refused
ACAP = "a cappella, solo vocal only, no instruments, no drums, dry close-mic studio vocal, clear diction"
log = lambda *a: print(*a, file=sys.stderr, flush=True)


# ---------- reading and writing ----------

def read(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True)
    if r.returncode: raise ValueError(f"cannot read {path}: {r.stderr.decode()[:200]}")
    return np.frombuffer(r.stdout, "f4").reshape(-1, 2).astype("f8")


def fade(x, a=.005, b=.03):
    x = x.copy(); na, nb = min(len(x), int(a * SR)), min(len(x), int(b * SR))
    if na: x[:na] *= np.linspace(0, 1, na)[:, None]
    if nb: x[-nb:] *= np.linspace(1, 0, nb)[:, None]
    return x


def save(path, x, peak=.7):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    p = np.abs(x).max() if len(x) else 0
    sf.write(path, x * (peak / p if p > 1e-6 else 1), SR, subtype="PCM_24")


def db(a, b):
    return float(10 * np.log10((np.mean(a ** 2) + 1e-12) / (np.mean(b ** 2) + 1e-12)))


# ---------- keys ----------

def parse_key(key):
    m = re.match(r"\s*([A-Ga-g])([#b]?)\s*(m(?!aj)|min|minor|maj|major)?", key or "")
    if not m: raise ValueError(f'key "{key}" is not like "A minor" or "F# major"')
    root = (SEM[m[1].upper()] + {"#": 1, "b": -1, "": 0}[m[2]]) % 12; minor = bool(m[3]) and m[3].startswith("m") and not m[3].startswith("maj")
    return root, minor


def scale(key):
    root, minor = parse_key(key)
    return {(root + s) % 12 for s in ([0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11])}


def keyname(key):
    root, minor = parse_key(key); return f"{NOTE[root]} {'minor' if minor else 'major'}"


MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def heard_key(x):
    """The key a listener would name, from which notes sound longest (Krumhansl)."""
    import librosa
    c = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(x.mean(1).astype("f4")), sr=SR).mean(1)
    best = max(((np.corrcoef(np.roll(p, r), c)[0, 1], r, mi) for r in range(12) for mi, p in ((0, MAJ), (1, MIN))))
    return f"{NOTE[best[1]]} {'minor' if best[2] else 'major'}", float(best[0])


def sung(x):
    """The notes of a voice: MIDI pitch of each voiced frame."""
    import librosa
    y = librosa.resample(x.mean(1).astype("f4"), orig_sr=SR, target_sr=16000)
    f0, v, _ = librosa.pyin(y, fmin=70, fmax=1100, sr=16000, frame_length=1024, hop_length=160)
    f0 = f0[v & np.isfinite(f0)]
    return 69 + 12 * np.log2(f0 / 440) if len(f0) else np.zeros(0)


def fit_key(notes, key):
    """How much of the singing is on notes of the key, and the shift in semitones (with cents) that would put most of it there."""
    if len(notes) < 20: return dict(inkey=0., shift=0., inkey_after=0., cents=0.)
    S = scale(key); cents = float(np.median((notes - np.round(notes) + .5) % 1 - .5)); cents = cents if abs(cents) > .15 else 0.  # how sharp the singer is against the piano
    share = lambda n: float(np.mean([int(p) % 12 in S for p in np.round(n)]))
    now = share(notes); best = max(range(-6, 7), key=lambda s: (share(notes - cents + s), -abs(s)))
    after = share(notes - cents + best)
    if after < now + .08: best, after = 0, share(notes - cents)  # not worth moving
    return dict(inkey=now, shift=float(best - cents), inkey_after=after, cents=cents * 100)


# ---------- tempo ----------

def heard_tempo(x, bpm):
    """Tempo near the one asked for, by fitting a line through the beats, and where the beats fall. sure is 0..1."""
    import librosa
    y = x.mean(1).astype("f4"); hop = 256
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop)
    if env.max() <= 0: return None, np.zeros(0), 0.
    t, beats = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=hop, start_bpm=bpm, tightness=200, units="time")
    if len(beats) < 6: return None, beats, 0.
    k = np.round((beats - beats[0]) / np.median(np.diff(beats))); a, b = np.polyfit(k, beats, 1); t = 60 / a
    while t < bpm / 2 ** .5: t *= 2
    while t > bpm * 2 ** .5: t /= 2
    ac = librosa.autocorrelate(env - env.mean()); lag = int(round(60 / t * SR / hop)); sure = float(max(0, ac[lag - 1:lag + 2].max() / (ac[0] + 1e-9)))
    return float(t), beats, sure


def stretch(x, rate=1., semis=0.):
    """Faster by rate, higher by semis, keeping the voice a voice (Signalsmith Stretch)."""
    if abs(rate - 1) < 1e-4 and abs(semis) < .01: return x
    import python_stretch as ps
    s = ps.Signalsmith.Stretch(); s.preset(2, SR); s.setTimeFactor(rate); s.setTransposeSemitones(semis)
    return np.asarray(s.process(np.ascontiguousarray(x.T.astype("f4")))).T.astype("f8")


# ---------- the voice out of a mix ----------

def split(x, model="htdemucs"):
    """Voice and everything else, by Demucs. Returns (vocals, rest)."""
    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    global _dm
    if "_dm" not in globals(): _dm = get_model(model).eval()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    w = torch.tensor(x.T, dtype=torch.float32); ref = w.mean(0); mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.no_grad(): out = apply_model(_dm, ((w - mu) / sd)[None], device=dev, shifts=1, split=True, overlap=.25, progress=False)[0]
    out = (out * sd + mu).cpu().numpy(); v = out[_dm.sources.index("vocals")].T.astype("f8")
    return v, x[:len(v)] - v


def bleed(v):
    """What is left in a voice stem that is not voice, in dB under the stem: the stem is split once more."""
    v2, r = split(v); return db(r, v)


# ---------- words ----------

def norm(t):
    return re.sub(r"[^a-z' ]", "", t.lower().replace("’", "'")).replace("'", "").split()


def match(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def heard(x):
    """What speech-to-text makes of it (the same listener as heard() in vocal.py), with the time of each word."""
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    global _w
    if "_w" not in globals(): _w = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
    y = resample_poly(x.mean(1), 160, 441); y = y / (np.abs(y).max() + 1e-9) * .7  # it hears quiet singing badly
    s, _ = _w.transcribe(y.astype("f4"), language="en", beam_size=5, condition_on_previous_text=False, word_timestamps=True)
    W = [dict(w=w.word.strip(), a=float(w.start), b=float(w.end)) for t in s for w in (t.words or [])]
    return " ".join(w["w"] for w in W), W


def onset(x, t, back=.12, fwd=.12):
    """Speech-to-text times are rough: move a word start to where the sound really rises near it."""
    a, b = max(0, int((t - back) * SR)), min(len(x), int((t + fwd) * SR))
    if b - a < 512: return t
    e = np.sqrt(np.convolve(x[a:b].mean(1) ** 2, np.ones(256) / 256, "same")); top = e.max()
    if top < 1e-5: return t
    i = np.argmax(e > .2 * top); return (a + i) / SR


def passes(W, lyric):
    """Every place in the heard words where the whole lyric goes by once: (first word, last word, how well it matched)."""
    L = norm(lyric); H = [norm(w["w"]) for w in W]; H = [h[0] if h else "" for h in H]; out = []
    for i in range(len(H)):
        if not H[i] or difflib.SequenceMatcher(None, H[i], L[0]).ratio() < .6: continue
        best = max(((difflib.SequenceMatcher(None, H[i:j], L).ratio(), j) for j in range(i + 1, min(len(H), i + len(L) + 3) + 1)), default=(0, i + 1))
        if best[0] >= .5: out.append((i, best[1] - 1, best[0]))
    return out


# ---------- the model ----------

def engine(model="acestep-v15-turbo", mlx=True):
    """ACE-Step 1.5, loaded once. The MLX decoder is the fast one; starting from the guide's own sound (noise > 0) only exists in the PyTorch one."""
    global _ace
    if "_ace" in globals() and _ace[0] == (model, mlx): return _ace[1]
    if not os.path.exists(f"{M}/checkpoints/{model}/model.safetensors"): raise ValueError(f"model {model} is not in models/muse/checkpoints; run: muse.py setup")
    from acestep.handler import AceStepHandler
    h = AceStepHandler(); t = time.time()
    msg, ok = h.initialize_service(project_root=M, config_path=model, device="auto", use_mlx_dit=mlx)
    if not ok: raise ValueError(f"ACE-Step did not start: {msg}")
    log(f"model ready in {time.time() - t:.0f}s"); _ace = ((model, mlx), h); return h


def start_from_source(h, noise):
    """Start the diffusion from the guide's own sound instead of from pure noise (ACE-Step's cover_noise_strength), which is what keeps its notes.
    ACE-Step's fast MLX decoder leaves that out, so it is added here from outside, without touching its files: 0 is off, 1 would return the guide."""
    import acestep.models.mlx.dit_generate as dg, mlx.core as mx
    if not hasattr(h, "_muse_run"): h._muse_run, dg._muse_sched = h._mlx_run_diffusion, dg.get_timestep_schedule
    if noise <= 0: h._mlx_run_diffusion, dg.get_timestep_schedule = h._muse_run, dg._muse_sched; return
    st = {}; normal = mx.random.normal

    def first(shape, *a, **k):  # the first draw of each take is its starting point: mix the guide into it
        z = normal(shape, *a, **k); i = st["i"]
        if i >= st["src"].shape[0] or tuple(shape[1:]) != tuple(st["src"].shape[1:]): return z
        st["i"] = i + shape[0]; return st["t0"] * z + (1 - st["t0"]) * st["src"][i:i + shape[0]]

    def run(*a, **k):
        sc = list(dg._muse_sched(k.get("shift", 3.), k.get("timesteps"), infer_steps=k.get("infer_steps")))
        st.update(t0=min(sc, key=lambda t: abs(t - (1 - noise))), src=mx.array(k["src_latents"].detach().float().cpu().numpy()), i=0); mx.random.normal = first
        try: return h._muse_run(*a, **k)
        finally: mx.random.normal = normal

    def sched(*a, **k):
        sc = list(dg._muse_sched(*a, **k)); return sc[sc.index(st["t0"]):] if "t0" in st else sc

    h._mlx_run_diffusion, dg.get_timestep_schedule = run, sched


def generate(caption, lyrics, bpm, key, seconds, seeds, model="acestep-v15-turbo", steps=None, src=None, task="text2music", strength=1., ref=None, noise=0., mlx=True):
    """Takes from ACE-Step 1.5: a list of stereo arrays at 44.1k."""
    import librosa
    from acestep.inference import GenerationParams, GenerationConfig, generate_music
    h = engine(model, mlx=mlx); turbo = "turbo" in model
    if mlx: start_from_source(h, noise if task != "text2music" else 0)
    out = f"{M}/out"; os.makedirs(out, exist_ok=True)
    from acestep.constants import TASK_INSTRUCTIONS
    p = GenerationParams(task_type=task, instruction=TASK_INSTRUCTIONS[task], caption=caption, lyrics=lyrics, vocal_language="en", bpm=int(round(bpm)), keyscale=keyname(key), timesignature="4", duration=float(seconds),
                         inference_steps=steps or (8 if turbo else 50), shift=3. if turbo else 1., thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False,
                         src_audio=src, reference_audio=ref, audio_cover_strength=strength, cover_noise_strength=noise)
    c = GenerationConfig(batch_size=len(seeds), use_random_seed=False, seeds=list(seeds), audio_format="wav")
    r = generate_music(h, None, p, c, save_dir=out)
    if not r.success: raise ValueError(f"generation failed: {r.error or r.status_message}")
    res = []
    for a in r.audios:
        x = a["tensor"].float().numpy().T; sr = a.get("sample_rate", 48000)
        res.append(np.stack([librosa.resample(x[:, i], orig_sr=sr, target_sr=SR) for i in range(x.shape[1])], 1).astype("f8"))
        if a.get("path") and os.path.exists(a["path"]): os.remove(a["path"])
    return res


def lyric_sheet(lines, times):
    return "\n\n".join("[chorus]\n" + "\n".join(lines) for _ in range(times))


# ---------- one take, from raw model output to a stem that fits the song ----------

def fit(raw, lyric, bpm, key, bars=None):
    """Split, measure, stretch and shift a take, and find the best pass of the lyric. Returns a dict with audio and numbers, or one with why it was refused."""
    v, rest = split(raw); R = dict(backing=db(rest, raw))
    if np.sqrt(np.mean(v ** 2)) < 1e-3: return dict(R, refuse="no voice in it")
    # tempo: the backing says it best when there is one, the voice alone otherwise
    src = raw if R["backing"] > -25 else v
    t, beats, sure = heard_tempo(src, bpm); R.update(tempo=t, tempo_sure=sure)
    rate = 1.
    if t and sure > .08:
        rate = bpm / t; R["tempo_err"] = (t / bpm - 1) * 100
        if abs(rate - 1) > MAXSTRETCH: return dict(R, refuse=f"tempo {t:.1f} is too far from {bpm}")
    k = fit_key(sung(v), key); R.update(k, key_heard=heard_key(src)[0])
    if abs(k["shift"]) > MAXSHIFT + .5: return dict(R, refuse=f"sung {k['shift']:+.1f} semitones away from {keyname(key)}")
    v = stretch(v, rate, k["shift"]); rest = stretch(rest, rate, k["shift"]) if (abs(rate - 1) > 1e-4 or abs(k["shift"]) > .01) else rest; R.update(stretched=(rate - 1) * 100, shifted=k["shift"])
    # words and the passes of the lyric
    text, W = heard(v); R.update(heard=text)
    for w in W: w["a"] = onset(v, w["a"])
    P = passes(W, lyric)
    if not P: return dict(R, refuse=f'words not found (heard: "{text[:80]}")', words=match(lyric, text))
    beat = 60 / bpm; bar = 4 * beat
    # where the beats are after the stretch
    if len(beats) >= 6 and sure > .08:
        ph = np.angle(np.mean(np.exp(2j * np.pi * (beats / rate) / beat))) / (2 * np.pi) * beat % beat
        low = lowband(rest) if R["backing"] > -25 else None
        if low is not None:  # the downbeat is the beat of the bar where the low end hits hardest
            n = int((len(rest) / SR - ph) / beat); e = np.array([low[int((ph + i * beat) * SR):int((ph + i * beat + .08) * SR)].mean() if int((ph + i * beat + .08) * SR) < len(low) else 0 for i in range(n)])
            d = int(np.argmax([e[j::4].mean() if len(e[j::4]) else 0 for j in range(4)])); ph0 = ph + d * beat; grid = "backing"
        else: ph0, grid = None, "voice"
    else: ph, ph0, grid = None, None, "free"
    best = None
    for i, j, m in P:
        a, b = W[i]["a"], W[j]["b"]
        if ph is None: s = a - .01  # no pulse to trust: the first word is the downbeat
        elif ph0 is None: s = ph + np.round((a - ph) / beat) * beat; s = s if s <= a + .09 else s - beat  # the beat the first word lands on is the downbeat
        else: s = ph0 + np.floor((a + .09 - ph0) / bar) * bar
        need = (b - s) / bar; nb = bars or next(q for q in (1, 2, 4, 8, 16, 32) if q >= need - .15)
        if s < 0 or s + nb * bar > len(v) / SR + .5: continue
        over = max(0, need - nb); sc = m - .5 * over - .02 * abs((a - s) / beat)
        if best is None or sc > best[0]: best = (sc, i, j, s, nb, m, over)
    if not best: return dict(R, refuse="no whole pass of the lyric fits inside the take", words=match(lyric, text))
    sc, i, j, s, nb, m, over = best; a0, a1 = int(max(0, s) * SR), int((s + nb * bar) * SR)
    tail = min(len(v), a1 + int(.35 * SR)) if over <= 0 else a1
    cut = v[a0:tail]; cut = np.pad(cut, ((0, max(0, a1 - a0 - len(cut))), (0, 0)))
    ht, _ = heard(cut)
    R.update(audio=fade(cut, .003, .08), bars=nb, grid=grid, words=match(lyric, ht), heard=ht, pass_match=m, spill=over,
             word_times=[dict(w=w["w"], beat=round((w["a"] - s) / beat, 2), len=round((w["b"] - w["a"]) / beat, 2)) for w in W[i:j + 1]],
             bleed=bleed(cut), start=s)
    R["score"] = .5 * R["words"] + .2 * R["inkey_after"] + .15 * min(1, max(0, (-R["bleed"] - 10) / 20)) + .15 * (1 - min(1, abs(R.get("stretched", 0)) / 8)) - .3 * over
    return R


def lowband(x):
    from scipy.signal import butter, sosfilt
    return np.abs(sosfilt(butter(4, 150, "low", fs=SR, output="sos"), x.mean(1)))


def lines_of(R, lines):
    """Cut a fitted take into its sung lines, by matching the lyric lines onto the heard words."""
    W = R["word_times"]; H = [(norm(w["w"]) or [""])[0] for w in W]; out = []; i = 0
    for ln in lines:
        L = norm(ln)
        if not L: continue
        best = max(((difflib.SequenceMatcher(None, H[a:b], L).ratio() - .01 * (a - i), a, b) for a in range(i, min(len(H), i + 3)) for b in range(a + 1, min(len(H), a + len(L) + 2) + 1)), default=None)
        if not best or best[0] < .4: continue
        _, a, b = best; out.append(dict(text=ln.strip(), beat=W[a]["beat"], end=W[b - 1]["beat"] + W[b - 1]["len"], words=W[a:b])); i = b
    return out


# ---------- commands ----------

def captions(a):
    v = ", ".join(x for x in (a.voice, a.style) if x)
    return dict(acap=f"{v}, {ACAP}", song=f"{v}, vocal up front, sparse minimal backing, simple kick drum and soft pad")


def make(a):
    lines = [l.strip() for l in re.split(r"[/\n]", a.lyrics) if l.strip()]; lyric = " ".join(lines); beat = 60 / a.bpm
    guess = a.bars or next(q for q in (1, 2, 4, 8, 16) if q * 4 * beat >= len(norm(lyric)) * .42)
    reps = max(2, int(np.ceil(a.seconds / (guess * 4 * beat)))); sheet = lyric_sheet(lines, reps)
    modes = ["acap", "song"] if a.mode == "both" else [a.mode]; C = captions(a); takes = []; t0 = time.time()
    for mi, mode in enumerate(modes):
        n = a.n // len(modes) + (mi < a.n % len(modes)); seeds = [a.seed + 100 * mi + i for i in range(n)]
        if not n: continue
        log(f"{mode}: {n} takes of {a.seconds}s  |  {C[mode]}")
        t = time.time(); raws = generate(C[mode], sheet, a.bpm, a.key, a.seconds, seeds, model=a.model, steps=a.steps); gen = (time.time() - t) / n
        for seed, raw in zip(seeds, raws):
            if a.keep: save(f"{M}/out/{a.name}-{mode}-{seed}-raw.wav", raw)
            R = fit(raw, lyric, a.bpm, a.key, a.bars); R.update(mode=mode, seed=seed, gen_seconds=round(gen, 1)); takes.append(R); log("  " + line(R))
    good = sorted([R for R in takes if "audio" in R], key=lambda R: -R["score"])
    if not good: raise ValueError("no take passed: " + "; ".join(R.get("refuse", "?") for R in takes))
    d = f"{ROOT}/sounds/{a.name}"; os.makedirs(d, exist_ok=True)
    for f in glob.glob(f"{d}/hook-v1-*.wav") + glob.glob(f"{d}/line*-v1-*.wav"): os.remove(f)
    words = json.load(open(f"{d}/words.json")) if os.path.exists(f"{d}/words.json") else {}
    words = {k: v for k, v in words.items() if k != "hook" and not re.match(r"line\d+$", k)}; words["hook"] = lyric
    T = dict(lyric=lyric, bpm=a.bpm, key=keyname(a.key), style=a.style, voice=a.voice, model=a.model, takes=[], lines=[])
    for i, R in enumerate(good):
        save(f"{d}/hook-v1-{i + 1}.wav", R["audio"]); T["takes"].append(dict(file=f"hook-v1-{i + 1}.wav", **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in R.items() if k != "audio"}))
    B = good[0]
    for i, L in enumerate(lines_of(B, lines)):
        s = int(max(0, L["beat"] * beat - .012) * SR); e = int(min(len(B["audio"]) / SR, L["end"] * beat + .25) * SR)
        save(f"{d}/line{i + 1}-v1-1.wav", fade(B["audio"][s:e], .004, .12)); words[f"line{i + 1}"] = L["text"]
        T["lines"].append(dict(file=f"line{i + 1}-v1-1.wav", text=L["text"], beat=L["beat"], beats=round(L["end"] - L["beat"], 2), words=[dict(w, beat=round(w["beat"] - L["beat"], 2)) for w in L["words"]]))
    T["refused"] = [dict(mode=R["mode"], seed=R["seed"], why=R["refuse"]) for R in takes if "audio" not in R]
    json.dump(words, open(f"{d}/words.json", "w"), indent=1); json.dump(T, open(f"{d}/timing.json", "w"), indent=1)
    print(f"sounds/{a.name}: {len(good)} of {len(takes)} takes kept in {time.time() - t0:.0f}s, best first")
    for i, R in enumerate(good): print(f"  hook-v1-{i + 1}.wav  " + line(R))
    for L in T["lines"]: print(f"  {L['file']}  beat {L['beat']:.2f}  \"{L['text']}\"")
    return good


def line(R):
    if "audio" not in R: return f"refused ({R.get('mode', '')} {R.get('seed', '')}): {R['refuse']}"
    te = f"{R['tempo_err']:+.1f}%" if "tempo_err" in R else "unmeasured"
    return (f"{R.get('mode', '')} seed {R.get('seed', '')}: score {R['score']:.2f}  words {R['words']:.0%}  tempo {te} (grid: {R['grid']})  in key {R['inkey']:.0%}"
            + ("" if abs(R["shifted"]) < .01 else f" -> {R['inkey_after']:.0%} after {R['shifted']:+.2f} st") +
            f"  bleed {R['bleed']:.0f} dB  backing {R['backing']:.0f} dB  {R['bars']} bars  heard \"{R['heard'][:60]}\"")


def adlib(a):
    want = [w.strip() for w in a.lyrics.split("|") if w.strip()]; found = {w: [] for w in want}; t0 = time.time()
    v = ", ".join(x for x in (a.voice, a.style) if x); cap = f"{v}, shouted ad-libs with gaps between them, {ACAP}"
    order = (want * int(np.ceil(max(6, a.seconds / 2) / len(want)))); sheet = "[chorus]\n" + "\n".join(f"{w}!" for w in order)
    seeds = [a.seed + i for i in range(a.n)]; log(f"{a.n} takes  |  {cap}")
    raws = generate(cap, sheet, a.bpm, a.key, a.seconds, seeds, model=a.model, steps=a.steps); stats = []
    for seed, raw in zip(seeds, raws):
        if a.keep: save(f"{M}/out/{a.name}-adlib-{seed}-raw.wav", raw)
        vx, rest = split(raw); text, W = heard(vx); H = [(norm(w["w"]) or [""])[0] for w in W]; k = fit_key(sung(vx), a.key); n = 0
        for w in want:
            L = norm(w)
            for i in range(len(H) - len(L) + 1):
                if difflib.SequenceMatcher(None, " ".join(H[i:i + len(L)]), " ".join(L)).ratio() < .8: continue
                s = onset(vx, W[i]["a"]); e = W[i + len(L) - 1]["b"]; nxt = W[i + len(L)]["a"] if i + len(L) < len(W) else len(vx) / SR
                e = min(max(e + .15, min(nxt - .03, e + .6)), len(vx) / SR); cut = vx[int(max(0, s - .012) * SR):int(e * SR)]
                if len(cut) < .12 * SR or np.sqrt(np.mean(cut ** 2)) < .004: continue
                found[w].append(dict(audio=fade(cut, .004, .08), seed=seed, loud=float(np.sqrt(np.mean(cut ** 2))), secs=len(cut) / SR)); n += 1
        stats.append(dict(seed=seed, heard=text, cuts=n, backing=db(rest, raw), inkey=k["inkey"])); log(f"  seed {seed}: {n} cuts, backing {db(rest, raw):.0f} dB, heard \"{text[:70]}\"")
    d = f"{ROOT}/sounds/{a.name}"; os.makedirs(d, exist_ok=True)
    words = json.load(open(f"{d}/words.json")) if os.path.exists(f"{d}/words.json") else {}; T = dict(voice=a.voice, style=a.style, model=a.model, takes=stats, sounds={})
    for w, cuts in found.items():
        nm = re.sub(r"[^a-z0-9]", "", w.lower()) or "adlib"
        for f in glob.glob(f"{d}/{nm}-v1-*.wav"): os.remove(f)
        keep = []
        for c in sorted(cuts, key=lambda c: -c["loud"])[:a.takes]:  # speech-to-text hears each cut alone: it must still say the word
            h, _ = heard(np.pad(c["audio"], ((int(.2 * SR), int(.2 * SR)), (0, 0)))); c["words"] = match(w, h); c["heard"] = h
            if c["words"] >= .5: c["bleed"] = bleed(c["audio"]); keep.append(c)
        for i, c in enumerate(keep): save(f"{d}/{nm}-v1-{i + 1}.wav", c["audio"])
        if keep: words[nm] = w
        T["sounds"][nm] = [dict(file=f"{nm}-v1-{i + 1}.wav", seed=c["seed"], seconds=round(c["secs"], 2), words=round(c["words"], 2), heard=c["heard"], bleed=round(c["bleed"], 1)) for i, c in enumerate(keep)]
        print(f"  {nm}: {len(keep)} takes of {len(cuts)} cuts" + (f", understood {np.mean([c['words'] for c in keep]):.0%}, bleed {np.mean([c['bleed'] for c in keep]):.0f} dB" if keep else " (none understood)"))
    json.dump(words, open(f"{d}/words.json", "w"), indent=1); json.dump(T, open(f"{d}/adlibs.json", "w"), indent=1)
    print(f"sounds/{a.name}: ad-libs in {time.time() - t0:.0f}s")
    return T


def contour(x):
    """The melody of a voice: MIDI pitch every 10 ms, nan where nobody sings."""
    import librosa
    y = librosa.resample(x.mean(1).astype("f4"), orig_sr=SR, target_sr=16000)
    f0, v, _ = librosa.pyin(y, fmin=70, fmax=1100, sr=16000, frame_length=1024, hop_length=160)
    return np.where(v & np.isfinite(f0), 69 + 12 * np.log2(np.where(np.isfinite(f0), f0, 440) / 440), np.nan)


def agree(v, g):
    """How closely a voice follows a guide: share of the guide's sung time that the voice sings within half a semitone of it (any octave), the typical error in cents, and how late it is."""
    a, b = contour(v), contour(g); n = min(len(a), len(b)); a, b = a[:n], b[:n]; m = np.isfinite(a) & np.isfinite(b)
    ea, eb = (np.sqrt(np.convolve(np.pad(z.mean(1), (0, max(0, n * 441 - len(z))))[:n * 441] ** 2, np.ones(441) / 441, "same"))[::441][:n] for z in (v, g)); ea, eb = ea - ea.mean(), eb - eb.mean()
    lags = range(-30, 31); c = [float(np.sum(ea[max(0, l):n + min(0, l)] * eb[max(0, -l):n - max(0, l)])) for l in lags]; lag = lags[int(np.argmax(c))] * 10
    if m.sum() < 20: return dict(notes=0., cents=None, octave=0, sung=float(m.sum() / max(1, np.isfinite(b).sum())), late_ms=lag)
    d = a[m] - b[m]; o = round(float(np.median(d)) / 12); d = d - 12 * o
    return dict(notes=float(np.sum(np.abs(d) < .5) / max(1, np.isfinite(b).sum())), cents=float(np.median(np.abs(d)) * 100), octave=o, sung=float(m.sum() / max(1, np.isfinite(b).sum())), late_ms=lag)


def guide_of(src, a):
    """A guide is a recording, or a score that the built voice sings first (research/voice/tools/built.py). Returns audio, bpm, key, lines."""
    if not src.endswith(".txt"):
        if not a.lyrics: raise ValueError("a recording as guide needs its words")
        return read(src), a.bpm, a.key, [l.strip() for l in re.split(r"[/\n]", a.lyrics) if l.strip()], os.path.splitext(os.path.basename(src))[0]
    st = os.path.splitext(os.path.basename(src))[0]; bpm, key, snd, lines = 120., "A minor", None, []
    if not glob.glob(f"{ROOT}/sounds/{st}/*-v1-1.wav"):  # not sung yet: the built voice sings it (a score already sung by any singer is used as it is)
        r = subprocess.run([f"{ROOT}/.venv/bin/python", f"{ROOT}/research/voice/tools/built.py", "write", src], capture_output=True, text=True, cwd=ROOT)
        if r.returncode: raise ValueError(r.stderr.strip())
    for l in open(src):
        w = re.sub(r"(^|\s)#.*", "", l).split()
        if not w: continue
        if w[0] == "bpm": bpm = float(w[1])
        elif w[0] == "key": key = " ".join(w[1:])
        elif w[0] == "sound":
            if snd: break
            snd = w[1]
        elif w[0].startswith("@"): lines.append(" ".join(x.split(":")[0].strip("!?").replace("/", "") for x in w[1:] if not x.startswith("_")))
    return read(f"{ROOT}/sounds/{st}/{snd}-v1-1.wav"), bpm, key, ([l.strip() for l in re.split(r"[/\n]", a.lyrics) if l.strip()] if a.lyrics else lines), st


def sing(a):
    """A human voice on the melody and timing of a guide: the model re-sings ("covers") the guide with the voice described."""
    g, bpm, key, lines, st = guide_of(a.guide, a); lyric = " ".join(lines); bar = 240 / bpm; t0 = time.time()
    nb = int(np.ceil(len(g) / SR / bar - .05)); L = int(round(nb * bar * SR)); g = np.pad(g, ((0, max(0, L - len(g))), (0, 0)))[:L]; k = max(1, int(np.ceil(11 / (nb * bar))))
    os.makedirs(f"{M}/out", exist_ok=True); srcp = f"{M}/out/guide-{st}.wav"; sf.write(srcp, np.tile(g, (k, 1)), SR, subtype="PCM_24")
    cap = ", ".join(x for x in (a.voice, a.style, ACAP) if x); seeds = [a.seed + i for i in range(a.n)]
    log(f"{a.n} takes on the guide ({nb} bars x{k}, strength {a.strength})  |  {cap}")
    t = time.time(); raws = generate(cap, lyric_sheet(lines, k), bpm, key, k * L / SR, seeds, model=a.model, steps=a.steps, src=srcp, task="cover", strength=a.strength, noise=a.noise, mlx=not a.torch); gen = (time.time() - t) / a.n; takes = []
    for seed, raw in zip(seeds, raws):
        if a.keep: save(f"{M}/out/{a.name or st}-sing-{seed}-raw.wav", raw)
        v, rest = split(raw); back = db(rest, raw)
        for i in range(k):
            cut = v[i * L:(i + 1) * L]
            if len(cut) < L * .9 or np.sqrt(np.mean(cut ** 2)) < 1e-3: continue
            A = agree(cut, g); h, W = heard(cut); R = dict(A, audio=fade(np.pad(cut, ((0, L - len(cut)), (0, 0))), .003, .05), seed=seed, rep=i + 1, words=match(lyric, h), heard=h, backing=back, gen_seconds=round(gen, 1),
                                                    word_times=[dict(w=w["w"], beat=round(onset(cut, w["a"]) * bpm / 60, 2), len=round((w["b"] - w["a"]) * bpm / 60, 2)) for w in W])
            R["score"] = .5 * R["notes"] + .5 * R["words"]; takes.append(R)
        b = max((R for R in takes if R["seed"] == seed), key=lambda R: R["score"], default=None)
        log(f"  seed {seed}: " + (sline(b) if b else "no voice"))
    if not takes: raise ValueError("no voice came out")
    best = {}
    for R in sorted(takes, key=lambda R: -R["score"]): best.setdefault(R["seed"], R)  # the best repeat of each take
    good = list(best.values()); nm = a.name or f"{st}-sung"; d = f"{ROOT}/sounds/{nm}"; os.makedirs(d, exist_ok=True)
    for f in glob.glob(f"{d}/sung-v1-*.wav"): os.remove(f)
    for i, R in enumerate(good): R["bleed"] = bleed(R["audio"]); save(f"{d}/sung-v1-{i + 1}.wav", R["audio"])
    words = json.load(open(f"{d}/words.json")) if os.path.exists(f"{d}/words.json") else {}; words["sung"] = lyric; json.dump(words, open(f"{d}/words.json", "w"), indent=1)
    json.dump(dict(lyric=lyric, bpm=bpm, key=keyname(key), bars=nb, guide=a.guide, voice=a.voice, style=a.style, strength=a.strength, model=a.model,
                   takes=[dict(file=f"sung-v1-{i + 1}.wav", **{k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in R.items() if k_ != "audio"}) for i, R in enumerate(good)]), open(f"{d}/sung.json", "w"), indent=1)
    print(f"sounds/{nm}: {len(good)} takes in {time.time() - t0:.0f}s, best first; each is {nb} bars and lines up with the guide")
    for i, R in enumerate(good): print(f"  sung-v1-{i + 1}.wav  " + sline(R))
    return good


def sline(R):
    c = f"{R['cents']:.0f} cents off" if R["cents"] is not None else "no shared notes"
    return (f"seed {R['seed']} pass {R['rep']}: score {R['score']:.2f}  melody {R['notes']:.0%} of the guide's notes ({c}, octave {R['octave']:+d}, sings {R['sung']:.0%} of its time, {R['late_ms']:+d} ms)"
            f"  words {R['words']:.0%}  backing {R['backing']:.0f} dB" + (f"  bleed {R['bleed']:.0f} dB" if "bleed" in R else "") + f"  heard \"{R['heard'][:50]}\"")


def check(a):
    x = read(a.file); t, beats, sure = heard_tempo(x, a.bpm); k = fit_key(sung(x), a.key); text, W = heard(x)
    print(f"tempo {t and round(t, 2)} (sure {sure:.2f}, asked {a.bpm})  key heard {heard_key(x)[0]}, on notes of {keyname(a.key)}: {k['inkey']:.0%} (best shift {k['shift']:+.2f} st -> {k['inkey_after']:.0%})  bleed {bleed(x):.0f} dB")
    print(f'heard: "{text}"' + (f"  understood {match(a.lyrics, text):.0%}" if a.lyrics else ""))


def setup(a):
    print(f"""models/muse holds everything (not in git):
  uv venv models/muse/.venv --python 3.12
  git clone --depth 1 https://github.com/ace-step/ACE-Step-1.5 models/muse/ACE-Step-1.5
  VIRTUAL_ENV=models/muse/.venv uv pip install -e models/muse/ACE-Step-1.5 demucs librosa faster-whisper python-stretch
  weights into models/muse/checkpoints (huggingface.co ACE-Step/Ace-Step1.5 or the same on modelscope.cn): vae/, Qwen3-Embedding-0.6B/, acestep-v15-turbo/
  Demucs htdemucs is fetched on first use into models/muse/torch""")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("make", "adlib"):
        q = sub.add_parser(c); q.add_argument("name"); q.add_argument("lyrics"); q.add_argument("--style", default=""); q.add_argument("--voice", default="")
        q.add_argument("--bpm", type=float, default=128); q.add_argument("--key", default="A minor"); q.add_argument("--n", type=int, default=4); q.add_argument("--seconds", type=float, default=20)
        q.add_argument("--bars", type=int); q.add_argument("--seed", type=int, default=1); q.add_argument("--mode", default="both", choices=["acap", "song", "both"])
        q.add_argument("--model", default="acestep-v15-turbo"); q.add_argument("--steps", type=int); q.add_argument("--takes", type=int, default=4); q.add_argument("--keep", action="store_true", help="keep raw model output in models/muse/out")
    q = sub.add_parser("sing"); q.add_argument("guide"); q.add_argument("lyrics", nargs="?", default=""); q.add_argument("--name"); q.add_argument("--style", default=""); q.add_argument("--voice", default="")
    q.add_argument("--strength", type=float, default=1.); q.add_argument("--noise", type=float, default=.3); q.add_argument("--torch", action="store_true", help="the slow PyTorch decoder, which has ACE-Step's own cover_noise_strength"); q.add_argument("--n", type=int, default=4); q.add_argument("--bpm", type=float, default=128); q.add_argument("--key", default="A minor")
    q.add_argument("--seed", type=int, default=1); q.add_argument("--model", default="acestep-v15-turbo"); q.add_argument("--steps", type=int); q.add_argument("--keep", action="store_true")
    q = sub.add_parser("split"); q.add_argument("file"); q.add_argument("out", nargs="?")
    q = sub.add_parser("check"); q.add_argument("file"); q.add_argument("lyrics", nargs="?", default=""); q.add_argument("--bpm", type=float, default=128); q.add_argument("--key", default="A minor")
    sub.add_parser("setup")
    a = p.parse_args()
    try:
        if a.cmd == "make": make(a)
        elif a.cmd == "adlib": adlib(a)
        elif a.cmd == "sing": sing(a)
        elif a.cmd == "check": check(a)
        elif a.cmd == "setup": setup(a)
        elif a.cmd == "split":
            x = read(a.file); v, r = split(x); o = a.out or os.path.splitext(a.file)[0]
            save(f"{o}-vocals.wav", v, peak=max(1e-6, np.abs(v).max())); save(f"{o}-rest.wav", r, peak=max(1e-6, np.abs(r).max()))
            print(f"{o}-vocals.wav  {o}-rest.wav  voice is {db(v, x):.1f} dB of the mix, bleed {bleed(v):.0f} dB")
    except (ValueError, KeyError, OSError) as e: print(e, file=sys.stderr); sys.exit(1)
