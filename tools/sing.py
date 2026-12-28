"""Writes voice files from a text score, one sung word at a time, using only real singers. Nothing here generates a voice.
sing.py fetch | who [SINGER] | write scores/NAME.txt
fetch brings the real singers' clips into singers/. A sung line's `as=` re-records into those clips, so setup.sh runs it.
write and who are the older way to sing: words cut from those recordings into a sound set. No command runs them now; setup.sh still builds the `dream` set with write.
To sing words today: ./nightingale sing "WORDS" (tools/steer.py)."""
import glob, io, json, os, re, struct, sys, urllib.request, zlib
import numpy as np, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SR = 44100; DIR = f"{ROOT}/singers"
SET = "https://zenodo.org/api/records/10200775/files/VocalSet.zip/content"  # VocalSet, CC BY 4.0: 20 professional singers, dry studio sound
WORDS = f"{ROOT}/scores/singers.json"  # where every word starts and ends, its note, and the moment its vowel opens
OPTS = dict(len=0, gain=0, pan=0, to="", to_max=0, late=0, fade=0, soft=0, back=0)


def part(a, z):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(SET, headers={"Range": f"bytes={a}-{z}"}), timeout=60) as r: return r.read(), r.headers["Content-Range"]
        except OSError as e: err = e
    raise ValueError(f"the singers could not be downloaded: {err}")


def fetch():
    """Reads single recordings out of the 2.5 GB archive without downloading the rest."""
    J = json.load(open(WORDS)); os.makedirs(DIR, exist_ok=True); need = [k for k in J if not os.path.exists(f"{DIR}/{k}.wav")]
    def one(k):
        a, n = J[k]["at"], J[k]["bytes"]; d, _ = part(a, a + n + 600); h = struct.unpack("<HH", d[26:30]); d = d[30 + sum(h):][:n]; d = zlib.decompress(d, -15) if J[k]["packed"] else d
        x, sr = sf.read(io.BytesIO(d)); x = x if x.ndim == 1 else x.mean(1); sf.write(f"{DIR}/{k}.part.wav", x, sr, subtype="PCM_24"); os.rename(f"{DIR}/{k}.part.wav", f"{DIR}/{k}.wav")
    with ThreadPoolExecutor(8) as p: list(p.map(one, need))
    print(f"{len(J)} recordings of 20 real singers ready")


def voice(k):
    if not os.path.exists(f"{DIR}/{k}.wav"): raise ValueError(f"no singer '{k}': run `.venv/bin/python tools/sing.py fetch`, then `.venv/bin/python tools/sing.py who`")
    x, sr = sf.read(f"{DIR}/{k}.wav"); x = resample_poly(x, SR // 100, sr // 100) if sr != SR else x; return sosfiltfilt(butter(2, 90, "high", fs=SR, output="sos"), x)


def midi(n):
    m = re.fullmatch(r"([A-G])([#b]?)(\d)", n)
    if not m: raise ValueError(f"note is like C4, not '{n}'")
    return dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]] + 12 * int(m[3]) + 12


def name(m): return "C C# D D# E F F# G G# A A# B".split()[round(m) % 12] + str(round(m) // 12 - 1)


def who(k=None):
    J = json.load(open(WORDS))
    for s in ([k] if k else J): print(s, " ".join(f"{w[0]}:{name(w[3])}:{w[2] - w[1]:.1f}s" for w in J[s]["words"]) if k else f"{name(min(w[3] for w in J[s]['words']))}-{name(max(w[3] for w in J[s]['words']))}  'life is but a' takes {J[s]['words'][-1][4] - J[s]['words'][-5][4]:.2f}s")


def find(J, k, w):
    m = re.fullmatch(r"([a-z]+)(\d*)", w); hit = [i for i, q in enumerate(J[k]["words"]) if q[0] == m[1]] if m else []
    if not hit or int(m[2] or 1) > len(hit): raise ValueError(f"{k} does not sing '{w}'. They sing: {' '.join(q[0] for q in J[k]['words'])}")
    return hit[int(m[2] or 1) - 1]


def write(path):
    J = json.load(open(WORDS)); out = {}; bpm = 120; cur = None; cache = {}; st = os.path.splitext(os.path.basename(path))[0]
    for no, l in enumerate(open(path), 1):
        l = re.sub(r"(^|\s)#.*", "", l).split()
        if not l: continue
        try:
            if l[0] == "bpm": bpm = float(l[1]); continue
            if l[0] == "sound":  # sound NAME: the lines that follow are written into one file
                cur = l[1]; out[cur] = []; continue
            if cur is None: raise ValueError("start with: sound NAME")
            k, w, at = l[0], l[1], float(l[2].lstrip("@")); o = dict(OPTS)
            for p in l[3:]:
                a, _, b = p.partition("=")
                if a not in OPTS or a == "to_max": raise ValueError(f"unknown option '{a}'")
                o[a] = b if a == "to" else float(b)
            if k not in J: raise ValueError(f"no singer '{k}'")
            a, z = (w.split("-") * 2)[:2]; i, j = find(J, k, a), find(J, k, z); W = J[k]["words"]
            x = cache[k] = cache[k] if k in cache else voice(k); t0 = max(0, W[i][1] - .06); t1 = W[j][2] + .05 if j + 1 == len(W) else min(W[j][2] + .05, W[j + 1][1] + .02); land = W[j if "-" in w else i][4]
            r = 1.
            if o["to"]:
                s = midi(o["to"]) - W[i][3]
                if abs(s) > 1.3: raise ValueError(f"{w} was sung on {name(W[i][3])}; moving it to {o['to']} is {s:+.1f} semitones and would sound fake. The limit is 1: pick a word or a singer that is already there")
                r = 2 ** (s / 12)
            if j + 1 == len(W): t1 = min(len(x) / SR, t1 + 1.2)  # let the last word ring out as it was sung
            c = x[int(t0 * SR): int(t1 * SR)]; lead = land - t0
            if r != 1: c = np.interp(np.arange(0, len(c) - 1, r), np.arange(len(c)), c); lead /= r
            if o["len"]:
                n = int((lead + o["len"] * 60 / bpm) * SR)
                if n > len(c) * 1.15: raise ValueError(f"{w} was only held for {len(c) / SR - lead:.1f}s ({(len(c) / SR - lead) * bpm / 60:.1f} beats); a longer note needs another singer")
                c = c[:n]
            n = len(c); f = int(max(.012, o["fade"] * 60 / bpm if o["fade"] else (.07 if o["len"] else .03)) * SR); f = min(f, n // 2); g = int(.012 * SR); e = np.ones(n); e[:g] = np.sin(np.linspace(0, np.pi / 2, g)) ** 2; e[-f:] = np.cos(np.linspace(0, np.pi / 2, f)) ** 2; c = c * e
            v = np.sqrt(np.convolve(c * c, np.ones(2600) / 2600, "same") + 1e-9); c = c * (np.maximum(v, .15 * v.max()) / v.max()) ** -.35; c = c / (np.sqrt(np.mean(c[v > .3 * v.max()] ** 2)) + 1e-9) * .12  # a hand on the fader, nothing more
            if o["soft"]: c = c * (1 - o["soft"]) + o["soft"] * sosfiltfilt(butter(1, 2200, fs=SR, output="sos"), c)
            if o["back"]: c = c[::-1]; lead = 0
            out[cur].append((at * 60 / bpm - lead + o["late"] / 1000, c * 10 ** (o["gain"] / 20), o["pan"]))
        except (ValueError, IndexError) as e: raise ValueError(f"{path} line {no}: {e}")
    os.makedirs(f"{ROOT}/sounds/{st}", exist_ok=True)
    for f in glob.glob(f"{ROOT}/sounds/{st}/*.wav"): os.remove(f)
    for nm, L in out.items():
        if not L: raise ValueError(f"sound {nm} is empty")
        early = min(0, min(a for a, _, _ in L)); n = max(int((a - early) * SR) + len(c) for a, c, _ in L) + 10; y = np.zeros((n, 2))
        if early < -.35: raise ValueError(f"sound {nm} starts {-early:.2f}s before beat 0: move it later")
        for a, c, p in L:
            i = int((a - early) * SR); t = (p + 1) * np.pi / 4; y[i:i + len(c), 0] += c * np.cos(t) * 1.414; y[i:i + len(c), 1] += c * np.sin(t) * 1.414
        y = y[int(-early * SR):] if early else y; y[:60] *= np.linspace(0, 1, 60)[:, None]  # beat 0 is the first sample: leave a beat of room if the consonant matters
        y *= .8 / max(.8, np.abs(y).max()) if np.abs(y).max() > .8 else 1; sf.write(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav", y, SR, subtype="PCM_24"); print(f"{st}/{nm}: {len(L)} words, {n / SR * bpm / 60:.1f} beats")


if __name__ == "__main__":
    try: dict(fetch=fetch, who=who, write=write)[sys.argv[1]](*sys.argv[2:])
    except (ValueError, KeyError, OSError) as e: print(e, file=sys.stderr); sys.exit(1)
