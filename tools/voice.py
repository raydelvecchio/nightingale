"""Vocals: speaks, tunes and trims lines for a song, and reads voice recordings.
voice.py vox song.song out_dir  |  voice.py take name key bpm [language]"""
import hashlib, json, os, re, sys, warnings
import numpy as np, soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR, VERSION = 44100, "5"
_k = None
SEM = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
KEYS = {"by", "shift", "formant", "tune", "notes", "beats", "speed", "lang", "take", "snap", "from", "to", "dirt", "dry", "land"}


def kokoro():
    global _k
    if _k is None:
        from kokoro_onnx import Kokoro
        _k = Kokoro(f"{ROOT}/models/kokoro-v1.0.onnx", f"{ROOT}/models/voices-v1.0.bin")
    return _k


def midi(n):
    m = re.fullmatch(r"([A-G])([#b]?)([0-8])", n)
    if not m:
        raise ValueError(f"bad note '{n}'")
    return SEM[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]] + 12 * (int(m[3]) + 1)


def scale(key):
    m = re.match(r"([A-G])([#b]?)\s*(\w*)", key or "")
    if not m:
        return list(range(12))
    root = SEM[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]]
    steps = [0, 2, 4, 5, 7, 9, 11] if m[3].lower().startswith("maj") else [0, 2, 3, 5, 7, 8, 10]
    return [(root + s) % 12 for s in steps]


def analyse(x):
    import pyworld as pw
    f0, t = pw.harvest(x, SR, f0_floor=60, f0_ceil=700)
    return f0, pw.cheaptrick(x, f0, t, SR), pw.d4c(x, f0, t, SR)


def pitch(f0):
    """Continuous MIDI pitch, bridged across unvoiced gaps."""
    v = f0 > 0
    if not v.any():
        return np.full(len(f0), 57.0)
    return np.interp(np.arange(len(f0)), np.flatnonzero(v), 69 + 12 * np.log2(f0[v] / 440))


def speak(o, text):
    k = kokoro()
    if o["by"] not in k.get_voices():
        raise ValueError(f"unknown voice '{o['by']}'")
    if not text:
        raise ValueError("needs the words after |")
    x, _ = k.create(text, voice=o["by"], speed=min(2, max(.5, float(o.get("speed", 1.05)))), lang=o.get("lang", "es"))
    return resample_poly(np.asarray(x, float), 147, 80)


def trim(x, pad=400):
    loud = np.flatnonzero(np.abs(x) > .03 * np.abs(x).max())
    a = max(0, loud[0] - pad)
    return np.ascontiguousarray(x[a:loud[-1] + 2500]), a


def where(name, ext):
    """Your recordings live in takes/, public-domain readers in people/."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name): raise ValueError(f"bad recording name '{name}'")
    for d in ("takes", "people"):
        if os.path.exists(f"{ROOT}/{d}/{name}.wav"): return f"{ROOT}/{d}/{name}{ext}"
    if os.path.exists(f"{ROOT}/people/{name}.json"): import people; people.audio(name); return f"{ROOT}/people/{name}{ext}"
    raise ValueError(f"no recording called '{name}'")


def load_take(name):
    x, sr = sf.read(where(name, ".wav"), dtype="float64", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        from math import gcd
        x = resample_poly(x, SR // gcd(SR, sr), sr // gcd(SR, sr))
    if np.abs(x).max() < .003:
        raise ValueError(f"recording '{name}' is silent")
    x = sosfiltfilt(butter(2, 80, "high", fs=SR, output="sos"), x / np.abs(x).max())
    env = np.sqrt(np.convolve(x * x, np.ones(1500) / 1500, "same") + 1e-12)  # push room noise down, but leave clean recordings alone
    if np.percentile(env, 5) < .004 * np.percentile(env, 95): return np.ascontiguousarray(x)
    return x * np.minimum(1, env / (2.5 * np.percentile(env, 10) + .004)) ** 2


def match(a, b):
    """For each 5 ms frame of a, the frame of b that says the same sound."""
    import librosa
    def feat(x):
        m = librosa.feature.mfcc(y=np.pad(x, 1024).astype("f4"), sr=SR, n_mfcc=20, hop_length=441, n_fft=2048)[1:]
        return (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)
    A, B = feat(a), feat(b)
    _, p = librosa.sequence.dtw(A, B, metric="cosine", step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]), weights_mul=np.array([1.0, 1.4, 1.4])) \
        if .55 < A.shape[1] / B.shape[1] < 1.8 else librosa.sequence.dtw(A, B, metric="cosine")
    p = p[::-1]; n = np.arange(A.shape[1])
    j = np.interp(n, p[:, 0], p[:, 1])
    j = np.maximum.accumulate(np.convolve(np.pad(j, 2, mode="edge"), np.ones(5) / 5, "valid"))
    return np.interp(np.arange(len(a) // 220 + 2) * .5, n, j) * 2


def bend(x, target=None, at=None, formant=1.0):
    """Move pitch and timing by re-spacing the original waveform cycles, so breath and grain survive."""
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(x, SR)
    if formant != 1:
        snd = call(snd, "Change gender", 60, 600, formant, 0, 1, 1); x = snd.values[0]
    man = call(snd, "To Manipulation", .005, 60, 600)
    if target is not None:
        pt = call(man, "Extract pitch tier"); n = call(pt, "Get number of points")
        for i in range(1, n + 1):
            t, f = call(pt, "Get time from index", i), call(pt, "Get value at index", i)
            pt2 = target(t, f)
            call(pt, "Remove point", i); call(pt, "Add point", t, pt2)
        call([pt, man], "Replace pitch tier")
    if at is not None:  # at: source times and where they should land
        dt = call("Create DurationTier", "d", 0, snd.xmax); src, dst = at; e = .0008
        for i in range(len(src) - 1):
            r = min(3, max(.33, (dst[i + 1] - dst[i]) / max(1e-3, src[i + 1] - src[i])))
            call(dt, "Add point", src[i] + e, r); call(dt, "Add point", max(src[i] + 2 * e, src[i + 1] - e), r)
        call([dt, man], "Replace duration tier")
    return np.array(call(man, "Get resynthesis (overlap-add)").values[0])


def polish(y, dirt=0.0, dry=False):
    """A light vocal chain: rumble out, presence, gentle levelling, sibilance, warmth."""
    y = sosfilt(butter(2, 90, "high", fs=SR, output="sos"), y); y = y / (np.abs(y).max() + 1e-9)
    if not dry:
        y = y + .3 * sosfilt(butter(1, 4000, "high", fs=SR, output="sos"), y)
        e = np.sqrt(np.convolve(y * y, np.ones(1800) / 1800, "same") + 1e-9); y = y * (np.maximum(e, .06 * e.max()) / e.max()) ** -.3
        hiss = sosfiltfilt(butter(2, 5200, "high", fs=SR, output="sos"), y); he = np.sqrt(np.convolve(hiss * hiss, np.ones(300) / 300, "same") + 1e-9)
        y = y - hiss * (1 - np.minimum(1, .1 * np.abs(y).max() / he))
    g = 1.1 + 5 * dirt; y = y / (np.abs(y).max() + 1e-9)
    f = np.minimum(1, np.minimum(np.arange(len(y)), np.arange(len(y))[::-1]) / 200)
    return .92 * np.tanh(g * y) / np.tanh(g) * f


def borrow(o, text, x):
    """Another voice speaks the take's words with its melody and timing. A sketch: it goes through a vocoder and sounds like one."""
    import pyworld as pw
    f0, _, _ = analyse(x); m = pitch(f0); y, _ = trim(speak(o, text)); g0, gp, ga = analyse(y)
    j = np.clip(np.round(match(x, y)[:len(f0)]).astype(int), 0, len(g0) - 1); m += 12 * round((np.median(pitch(g0)) - np.median(m)) / 12)
    return pw.synthesize(np.where(g0[j] > 0, 440 * 2 ** ((m - 69) / 12), 0.0), np.ascontiguousarray(gp[j]), np.ascontiguousarray(ga[j]), SR)


def sing(o, text, key, bpm):
    cut = 0; lead = 0.0
    if "take" in o:
        x = load_take(o["take"])
        if not {"from", "to"} & set(o): x, cut = trim(x)
        if "by" in o: x = borrow(o, text, x)
    else:
        o.setdefault("by", "em_alex"); x, _ = trim(speak(o, text))
    if "from" in o or "to" in o:  # use part of a recording, in seconds
        a, b = float(o.get("from", 0)), float(o.get("to", 1e9)); x = np.ascontiguousarray(x[int(a * SR):int(min(b * SR, len(x)))]); cut += int(a * SR)
        if len(x) < SR * .05: raise ValueError("from and to leave nothing")
    T = len(x) / SR; at = None; step = 60 / bpm / 4; snap = float(o.get("snap", 0)); meta = where(o["take"], ".json") if "take" in o else ""
    src, dst = [0.0], [0.0]
    if snap and "take" in o and os.path.exists(meta):  # pull word starts toward the 16th grid
        for w in json.load(open(meta)).get("words", []):
            t = w["at"] - cut / SR; d = t + (round(t / step) * step - t) * snap
            if src[-1] + .05 < t < T - .05 and d > dst[-1] + .04: src.append(t); dst.append(d)
    src.append(T); dst.append(max(T, dst[-1] + .05))
    if "beats" in o: k = float(o["beats"]) * 60 / bpm / dst[-1]; dst = [d * k for d in dst]
    if any(abs(a - b) > .002 for a, b in zip(src, dst)): at = (src, dst)
    if "land" in o:  # the moment in the recording that should fall on the step; what comes before is a pickup
        lead = float(np.interp(float(o["land"]) - cut / SR, src, dst)); assert 0 <= lead <= dst[-1], "land must be inside the clip"
    sp = float(o.get("speed", 1)) if "take" in o else 1.0  # like a sampler: faster is higher, nothing is resynthesised
    if not .4 <= sp <= 2.5: raise ValueError("speed must be 0.4 to 2.5")
    shift, tune, notes = float(o.get("shift", 0)), float(o.get("tune", .85 if "notes" in o else 0)), o.get("notes"); target = None
    if shift or tune or notes:
        f0, _, _ = analyse(x) if tune or notes else (np.zeros(1), 0, 0); v = np.flatnonzero(f0 > 0)
        if notes and len(v): tg = [midi(a) for a in notes.split(",")]; a, b = v[0] * .005, v[-1] * .005 + .005; goal = lambda t, m: tg[int(np.clip((t - a) * len(tg) / (b - a), 0, len(tg) - 1))]
        elif len(v): g = np.convolve(np.pad(nearest(pitch(f0) + shift, key), 3, mode="edge"), np.ones(7) / 7, "valid"); goal = lambda t, m: g[min(len(g) - 1, int(t / .005))]
        else: goal = lambda t, m: m
        def target(t, f): m = 69 + 12 * np.log2(f / 440) + shift; return 440 * 2 ** ((m + (goal(t, m) - m) * tune - 69) / 12)
    fm = float(o.get("formant", 1))
    if target or at or fm != 1: x = bend(x, target, at, fm)
    if sp != 1: x = np.interp(np.arange(int(len(x) / sp)) * sp, np.arange(len(x)), sosfiltfilt(butter(8, min(.99, .95 / sp), output="sos"), x) if sp > 1 else x); lead /= sp
    return polish(x, float(o.get("dirt", 0)), o.get("dry") == "1"), int(lead * SR)


def nearest(m, key):
    ok = scale(key); cand = np.array([n for n in range(24, 96) if n % 12 in ok], float)
    slow = np.convolve(np.pad(m, 12, mode="edge"), np.ones(25) / 25, "valid")
    return cand[np.abs(slow[:, None] - cand[None]).argmin(1)]


def vox(song, out):
    os.makedirs(out, exist_ok=True)
    key, bpm, todo, made = "", 128.0, [], 0
    for i, line in enumerate(open(song, encoding="utf8"), 1):
        w = line.split(None, 1)
        if len(w) < 2:
            continue
        if w[0] == "key":
            key = w[1].strip()
        elif w[0] == "bpm":
            bpm = float(w[1])
        elif w[0] == "voice":
            todo.append((i, w[1].strip()))
    for i, line in todo:
        try:
            head, sep, text = line.partition("|")
            name, *kv = head.split()
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,31}", name):
                raise ValueError(f"bad voice name '{name}'")
            o = dict(a.split("=", 1) for a in kv)
            if set(o) - KEYS:
                raise ValueError(f"unknown setting {sorted(set(o) - KEYS)}")
            h = hashlib.sha1(json.dumps([VERSION, line, key, bpm if "beats" in o else 0]).encode()).hexdigest()
            wav, tag = f"{out}/{name}.wav", f"{out}/{name}.txt"
            if "take" not in o and not text.strip():
                raise ValueError("write it as: voice name key=value | words to say")
            if "take" in o:
                h += str(os.path.getsize(where(o["take"], ".wav")))
            if os.path.exists(wav) and os.path.exists(tag) and open(tag).read() == h:
                continue
            y, lead = sing(o, text.strip(), key, bpm); sf.write(wav, y, SR, subtype="PCM_16"); open(f"{out}/{name}.lead", "w").write(str(lead))
            open(tag, "w").write(h); made += 1
        except Exception as e:
            raise ValueError(f"line {i}: {e}")
    return {"made": made, "total": len(todo)}


_w = None


def listen(x, lang=None):
    """Speech to text with a time for every word."""
    global _w
    from faster_whisper import WhisperModel
    _w = _w or WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
    segs, info = _w.transcribe(resample_poly(x, 160, 441).astype("f4"), language=lang, beam_size=5, word_timestamps=True, condition_on_previous_text=False)
    return [s for s in segs if s.no_speech_prob < .75], info


def words(name, lang=None):
    """The quick version of take: only the words and their times."""
    meta = where(name, ".json"); d = json.load(open(meta)); x = load_take(name); segs, info = listen(x, lang)
    d.update(seconds=round(len(x) / SR, 1), language=info.language, text=" ".join(s.text.strip() for s in segs), words=[{"word": a.word.strip(), "at": round(float(a.start), 2), "end": round(float(a.end), 2)} for s in segs for a in s.words])
    json.dump(d, open(meta, "w"), ensure_ascii=False, indent=1); return d


def take(name, key, bpm, lang):
    """What was said, when, and which notes: enough to write it into a song."""
    x = load_take(name); meta = where(name, ".json")
    d = json.load(open(meta)) if os.path.exists(meta) else {}
    segs, info = listen(x, lang)
    step = 60 / bpm / 4
    _, cut = trim(x)
    d["words"] = [{"word": a.word.strip(), "at": round(a.start, 3), "end": round(a.end, 3), "step": round(a.start / step, 1), "sure": round(a.probability, 2)} for s in segs for a in s.words]
    d.update(text=" ".join(s.text.strip() for s in segs), language=info.language, seconds=round(len(x) / SR, 2),
             starts_at_step=round(cut / SR / step, 1), beats=round((len(trim(x)[0]) / SR) / (step * 4), 2))
    f0, _, _ = analyse(x); m = pitch(f0); goal = nearest(m, key); v = f0 > 0
    raw = m[v] - np.round(m[v]) if v.any() else np.zeros(1)
    n = int(np.ceil(len(f0) * .005 / step)); n += -n % 16; toks = []; prev = None
    env = np.array([np.sqrt(np.mean(x[int(i * .005 * SR):int(i * .005 * SR) + 441] ** 2) + 1e-12) for i in range(len(f0))]); loud = env > .12 * env.max()
    for i in range(n):
        a, b = int(i * step / .005), int((i + 1) * step / .005); ok = v[a:b] & loud[a:b]
        if ok.sum() < .45 * (b - a): toks.append("."); prev = None; continue
        q = int(np.median(goal[a:b][ok])); dip = a > 4 and env[a - 3:a + 5].min() < .45 * env[a:b].max()
        toks.append("_" if q == prev and not dip else ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][q % 12] + str(q // 12 - 1)); prev = q
    d["melody"] = " | ".join(" ".join(toks[i:i + 16]) for i in range(0, n, 16))
    d["off_pitch_cents"] = round(float(np.mean(np.abs(raw)) * 100))
    json.dump(d, open(meta, "w"), ensure_ascii=False, indent=1)
    return d


def judge(key, bpm, lang, text, *names):
    """Did each performance say the words, and is it alive? Movement is how far the pitch wanders, in semitones."""
    import difflib, unicodedata
    plain = lambda t: re.sub(r"[^a-z0-9 ]", "", unicodedata.normalize("NFD", t.lower())).split()
    for n in names:
        try: d = take(n, key, float(bpm), lang)
        except ValueError as e: print(f"{n}: {e}"); continue
        x, _ = trim(load_take(n)); f0, _, _ = analyse(x); v = f0[f0 > 0]; mv = np.subtract(*np.percentile(12 * np.log2(v / 440), [90, 10])) if len(v) > 5 else 0
        print(f"{n}: words {difflib.SequenceMatcher(None, plain(text), plain(d['text'])).ratio():.0%}, {len(x) / SR:.1f}s ({d['beats']} beats), pitch {np.median(v) if len(v) else 0:.0f}Hz, movement {mv:.1f}, heard: {d['text']}")


if __name__ == "__main__":
    try:
        if sys.argv[1] == "judge":
            judge(*sys.argv[2:]); sys.exit()
        if sys.argv[1] == "vox":
            r = vox(sys.argv[2], sys.argv[3])
        else:  # take name key bpm [language]
            r = take(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None)
        print(json.dumps(r, ensure_ascii=False))
    except Exception as e:
        print(e, file=sys.stderr); sys.exit(1)
