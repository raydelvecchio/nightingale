"""Vocals: cuts recordings of real people into lines for a song, and reads what is in a recording. It cannot make a voice.
voice.py vox song.song out_dir  |  voice.py take name key bpm [language]"""
import hashlib, json, os, re, sys, warnings
import numpy as np, soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR, VERSION = 44100, "6"
SEM = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
KEYS = {"take", "from", "to", "land", "snap", "speed", "dirt", "dry"}
GONE = {"by", "lang", "tune", "notes", "beats", "shift", "formant"}  # what made voices sound artificial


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


def phrase(o, bpm):
    x = load_take(o["take"]); cut = 0; lead = 0.0
    if not {"from", "to"} & set(o): x, cut = trim(x)
    else:  # use part of a recording, in seconds
        a, b = float(o.get("from", 0)), float(o.get("to", 1e9)); x = np.ascontiguousarray(x[int(a * SR):int(min(b * SR, len(x)))]); cut = int(a * SR)
        if len(x) < SR * .05: raise ValueError("from and to leave nothing")
    if "land" in o:  # the moment in the recording that should fall on the step; what comes before is a pickup
        lead = float(o["land"]) - cut / SR
        if not 0 <= lead <= len(x) / SR: raise ValueError("land must be inside the clip")
    sp = float(o.get("speed", 1))  # like a sampler: faster is higher, nothing is resynthesised
    if not .943 <= sp <= 1.06: raise ValueError("speed must be 0.944 to 1.059, one semitone. More than that and a person stops sounding like one")
    if sp != 1: x = np.interp(np.arange(int(len(x) / sp)) * sp, np.arange(len(x)), x); lead /= sp
    if "snap" in o:  # move the whole line so its landing moment sits nearer the grid; nothing inside it is stretched
        step = 15 / bpm; lead += (round(lead / step) * step - lead) * float(o["snap"])
    return polish(x, float(o.get("dirt", 0)), o.get("dry") == "1"), int(lead * SR)


def nearest(m, key):
    ok = scale(key); cand = np.array([n for n in range(24, 96) if n % 12 in ok], float)
    slow = np.convolve(np.pad(m, 12, mode="edge"), np.ones(25) / 25, "valid")
    return cand[np.abs(slow[:, None] - cand[None]).argmin(1)]


def vox(song, out):
    os.makedirs(out, exist_ok=True)
    bpm, todo, made = 128.0, [], 0
    for i, line in enumerate(open(song, encoding="utf8"), 1):
        w = line.split(None, 1)
        if len(w) < 2:
            continue
        if w[0] == "bpm":
            bpm = float(w[1])
        elif w[0] == "voice":
            todo.append((i, w[1].strip()))
    for i, text in todo:
        try:
            head = text.partition("|")[0]
            name, *kv = head.split()
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,31}", name):
                raise ValueError(f"bad voice name '{name}'")
            o = dict(a.split("=", 1) for a in kv)
            if set(o) & GONE or "take" not in o or re.match(r"(act|cast)-", o["take"]):
                raise ValueError(f"voice '{name}' breaks the voice rule: real people only, no generated voices, no tuning or stretching. Use take=RECORDING for a recording of a person. For sung words use a `sing` line, not a `voice` line: ./nightingale sing 'WORDS' writes one")
            if set(o) - KEYS:
                raise ValueError(f"unknown setting {sorted(set(o) - KEYS)}")
            h = hashlib.sha1(json.dumps([VERSION, text, bpm if "snap" in o else 0]).encode()).hexdigest()
            wav, tag = f"{out}/{name}.wav", f"{out}/{name}.txt"
            h += str(os.path.getsize(where(o["take"], ".wav")))
            if os.path.exists(wav) and os.path.exists(tag) and open(tag).read() == h:
                continue
            y, lead = phrase(o, bpm); sf.write(wav, y, SR, subtype="PCM_16"); open(f"{out}/{name}.lead", "w").write(str(lead))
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


if __name__ == "__main__":
    try:
        if sys.argv[1] == "vox":
            r = vox(sys.argv[2], sys.argv[3])
        else:  # take name key bpm [language]
            r = take(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None)
        print(json.dumps(r, ensure_ascii=False))
    except Exception as e:
        print(e, file=sys.stderr); sys.exit(1)
