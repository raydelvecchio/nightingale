"""Vocals: speaks or re-sings lines for a song, and reads voice recordings.
voice.py vox song.song out_dir  |  voice.py take name key bpm [language]"""
import hashlib, json, os, re, sys, warnings
import numpy as np, soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
SR, VERSION = 44100, "3"
_k = None
SEM = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
KEYS = {"by", "shift", "formant", "tune", "notes", "beats", "speed", "lang", "breath", "take", "snap"}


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


def load_take(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not os.path.exists(f"{ROOT}/takes/{name}.wav"):
        raise ValueError(f"no recording called '{name}'")
    x, sr = sf.read(f"{ROOT}/takes/{name}.wav", dtype="float64", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        from math import gcd
        x = resample_poly(x, SR // gcd(SR, sr), sr // gcd(SR, sr))
    if np.abs(x).max() < .003:
        raise ValueError(f"recording '{name}' is silent")
    x = sosfiltfilt(butter(2, 80, "high", fs=SR, output="sos"), x / np.abs(x).max())
    env = np.sqrt(np.convolve(x * x, np.ones(1500) / 1500, "same") + 1e-12)  # push room noise down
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


def sing(o, text, key, bpm):
    import pyworld as pw
    at = None
    if "take" in o:
        x, cut = trim(load_take(o["take"]))
        f0, sp, ap = analyse(x); m = pitch(f0)
        if "by" in o:  # another voice performs the recording: its sound, your melody and timing
            y, _ = trim(speak(o, text)); g0, gp, ga = analyse(y)
            j = np.clip(np.round(match(x, y)[:len(f0)]).astype(int), 0, len(g0) - 1)
            f0, sp, ap = np.where(g0[j] > 0, 1.0, 0.0), gp[j], ga[j]
            m += 12 * round((np.median(pitch(g0)) - np.median(m)) / 12)
        snap = float(o.get("snap", 0))
        meta = f"{ROOT}/takes/{o['take']}.json"
        if snap and os.path.exists(meta):  # pull word starts onto the 16th grid
            step = 60 / bpm / 4; w0 = [w["at"] - cut / SR for w in json.load(open(meta)).get("words", [])]
            w0 = [w for w in w0 if .02 < w < len(f0) * .005 - .05]
            src = np.array([0] + w0 + [len(f0) * .005]); dst = src + (np.round(src / step) * step - src) * snap; dst[-1] = src[-1]
            keep = [0]
            for i in range(1, len(src)):
                if dst[i] > dst[keep[-1]] + .04 and src[i] > src[keep[-1]] + .02: keep.append(i)
            at = np.interp(np.arange(len(f0)) * .005, dst[keep], src[keep]) / .005
    else:
        o.setdefault("by", "em_alex")
        x, _ = trim(speak(o, text)); f0, sp, ap = analyse(x); m = pitch(f0)
    if "beats" in o:  # stretch or squeeze to an exact length
        n = max(8, int(float(o["beats"]) * 60 / bpm / .005))
        q = np.linspace(0, len(f0) - 1, n); at = q if at is None else np.interp(q, np.arange(len(at)), at)
    if at is not None:
        at = np.clip(at, 0, len(f0) - 1); lo = np.floor(at).astype(int); hi = np.minimum(lo + 1, len(f0) - 1); w = (at - lo)[:, None]
        sp = np.exp(np.log(sp[lo]) * (1 - w) + np.log(sp[hi]) * w); ap = ap[lo] * (1 - w) + ap[hi] * w
        f0 = f0[np.round(at).astype(int)]; m = np.interp(at, np.arange(len(m)), m)
    v = f0 > 0
    if v.any():
        m = m + float(o.get("shift", 0))
        if "notes" in o:
            tg = np.array([midi(a) for a in o["notes"].split(",")], float)
            idx = np.flatnonzero(v); a, b = idx[0], idx[-1] + 1
            goal = tg[np.clip(((np.arange(len(m)) - a) * len(tg)) // (b - a), 0, len(tg) - 1)]
        else:
            goal = nearest(m, key)
        goal = np.convolve(np.pad(goal, 3, mode="edge"), np.ones(7) / 7, "valid")
        tune = float(o.get("tune", 1 if "notes" in o else .6))
        f0 = np.where(v, 440 * 2 ** ((m + (goal - m) * tune - 69) / 12), 0)
    fm = float(o.get("formant", 1))
    if fm != 1:
        bins = np.arange(sp.shape[1]); sp = np.array([np.interp(bins / fm, bins, r) for r in sp])
    y = pw.synthesize(np.ascontiguousarray(f0), np.ascontiguousarray(sp), np.clip(np.ascontiguousarray(ap) + float(o.get("breath", 0)), 0, 1), SR)
    y = sosfilt(butter(2, 110, "high", fs=SR, output="sos"), y)
    y = y + .5 * sosfilt(butter(1, 3500, "high", fs=SR, output="sos"), y)
    env = np.sqrt(np.convolve(y * y, np.ones(900) / 900, "same") + 1e-9)
    y = y * (np.maximum(env, .02 * env.max()) / env.max()) ** -.45
    hiss = sosfiltfilt(butter(2, 4800, "high", fs=SR, output="sos"), y)  # tame sibilance
    he = np.sqrt(np.convolve(hiss * hiss, np.ones(300) / 300, "same") + 1e-9)
    y = y - hiss * (1 - np.minimum(1, .07 * np.abs(y).max() / he))
    return .92 * np.tanh(1.6 * y / np.abs(y).max()) / np.tanh(1.6)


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
                p = f"{ROOT}/takes/{o['take']}.wav"
                h += str(os.path.getmtime(p)) if os.path.exists(p) else ""
            if os.path.exists(wav) and os.path.exists(tag) and open(tag).read() == h:
                continue
            sf.write(wav, sing(o, text.strip(), key, bpm), SR, subtype="PCM_16")
            open(tag, "w").write(h); made += 1
        except Exception as e:
            raise ValueError(f"line {i}: {e}")
    return {"made": made, "total": len(todo)}


def take(name, key, bpm, lang):
    """What was said, when, and which notes: enough to write it into a song."""
    from faster_whisper import WhisperModel
    x = load_take(name); meta = f"{ROOT}/takes/{name}.json"
    d = json.load(open(meta)) if os.path.exists(meta) else {}
    w = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
    segs, info = w.transcribe(resample_poly(x, 160, 441).astype("f4"), language=lang, beam_size=5, word_timestamps=True, condition_on_previous_text=False)
    segs = [s for s in segs if s.no_speech_prob < .75]
    step = 60 / bpm / 4
    _, cut = trim(x)
    d["words"] = [{"word": a.word.strip(), "at": round(a.start, 3), "step": round(a.start / step, 1), "sure": round(a.probability, 2)} for s in segs for a in s.words]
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


if __name__ == "__main__":
    try:
        if sys.argv[1] == "vox":
            r = vox(sys.argv[2], sys.argv[3])
        else:  # take name key bpm [language]
            r = take(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None)
        print(json.dumps(r, ensure_ascii=False))
    except Exception as e:
        print(e, file=sys.stderr); sys.exit(1)
