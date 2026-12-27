"""The bass engines: wubs, growls, talking basses, screeches, wet and torn sounds, for recipes in forge.py.
Every engine is the same chain with a different starting point: oscillator, fold, comb, vowels, filter, dirt, squash, wet.
One wobble shape (rate, shape) moves all of it together, which is what makes a bass seem to speak."""
import re
import numpy as np
from numba import njit
from scipy.signal import butter, lfilter, sosfilt, resample_poly

OS = 2; SR = 44100; R = SR * OS
BASE = dict(note="F1", steps=4, bpm=140, rate="2", shape="sine", phase=0, osc="saw", uni=1, det=14, fm=0, ratio=1, sync=0, low=.4, bend=0, bendtime=.05, each=0, fold=0, comb=0, say="", talk=0, lo=120, hi=3000, res=.4, dirt=.5, squash=.5, gate=0, crunch=0, wet=0, spread=.4, bite=.3, top=6500)
ENGINES = {
    "wub": dict(shape="wub", uni=3, lo=90, hi=9000, res=.66, dirt=1, squash=.3, low=.3, gate=.92, bite=.8),
    "growl": dict(osc="fm", fm=5, ratio=1, fold=.5, say="o-a-e", talk=.7, lo=260, hi=7500, res=.25, dirt=.8, squash=.8),
    "talk": dict(bite=.4, osc="saw", uni=2, det=8, say="i-o-i", talk=.88, lo=1500, hi=12000, res=.1, dirt=.55, squash=.6, low=.25),
    "screech": dict(note="F2", osc="fm", fm=3, ratio=2, fold=.6, say="e-i", talk=.6, lo=900, hi=9500, res=.4, dirt=.7, squash=.7, low=0, wet=.25),
    "reese": dict(uni=5, det=26, rate=".25", lo=220, hi=1700, res=.2, dirt=.6, squash=.4, spread=.8, bite=.4),
    "wet": dict(uni=2, comb=.85, say="u-i", talk=.45, lo=300, hi=10000, res=.5, dirt=.5, squash=.75, wet=.6, spread=.8),
    "zap": dict(note="F2", osc="sine", shape="down", bend=34, bendtime=.03, each=1, fold=.5, lo=300, hi=9000, res=.2, dirt=.6, squash=.4, gate=.8, low=0),
    "tear": dict(osc="sync", sync=6, rate="8", shape="step", lo=900, hi=13000, res=.45, dirt=.9, crunch=.5, squash=.9, low=.25, bite=.5),
}
VOWELS = dict(a=(730, 1090, 2440), e=(530, 1840, 2480), i=(270, 2290, 3010), o=(570, 840, 2410), u=(300, 870, 2240))


def hz(note):
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d)", note)
    if not m: raise ValueError(f"note is like F1 or G#2, not '{note}'")
    return 440 * 2 ** ((dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]] + 12 * (int(m[3]) + 1) - 69) / 12)


@njit(cache=True)
def svf(x, f, q, mode):
    """A filter whose cutoff moves every sample. mode 0 low-pass, 1 band-pass."""
    y = np.empty_like(x); a = b = 0.
    for i in range(len(x)):
        g = np.tan(np.pi * min(f[i], R * .45) / R); k = 1 / q; h = 1 / (1 + g * (g + k)); v3 = x[i] - b
        v1 = h * a + g * h * v3; v2 = b + g * v1; a = 2 * v1 - a; b = 2 * v2 - b; y[i] = v2 if mode == 0 else v1 * k
    return y


@njit(cache=True)
def combf(x, d, fb):
    """A short tuned echo that feeds itself: flanged, hollow, watery."""
    N = 1 << 13; m = np.zeros(N); y = np.empty_like(x); z = 0.
    for i in range(len(x)):
        p = i - d[i]; j = int(np.floor(p)); u = p - j; s = m[j & (N - 1)] * (1 - u) + m[(j + 1) & (N - 1)] * u; z += .6 * (s - z); m[i & (N - 1)] = x[i] + z * fb; y[i] = x[i] + z
    return y


def smooth(x, sec): a = np.exp(-1 / (sec * R)); return lfilter([1 - a], [1, -a], x, zi=[x[0] * a])[0]


def wobble(d, n, rng):
    """0 is closed, 1 is open. rate is wobbles per beat; a list like 2,4,3 changes speed through the note."""
    try: rates = [float(r) for r in str(d["rate"]).split(",")]
    except ValueError: raise ValueError("rate is a number, or numbers with commas")
    r = np.repeat(rates, -(-n // len(rates)))[:n]; c = np.cumsum(r) * d["bpm"] / 60 / R + d["phase"]; p = c % 1
    if d["shape"] == "step": u = rng.permutation(np.linspace(.05, 1, 16))[(c * 1.0).astype(int) % 16]
    else:
        shapes = dict(sine=lambda: .5 - .5 * np.cos(2 * np.pi * p), wub=lambda: (.5 - .5 * np.cos(2 * np.pi * p)) ** 2.6, down=lambda: (1 - p) ** 1.7, up=lambda: p ** 1.7, square=lambda: (p < .5) * 1., hold=lambda: np.ones(n))
        if d["shape"] not in shapes: raise ValueError(f"shape is {', '.join(shapes)} or step")
        u = shapes[d["shape"]]()
    return smooth(u, .0025), p / np.maximum(r, 1e-3) * 60 / d["bpm"]


def squash(x, amt):
    """Three-band compression that pushes loud down and quiet up."""
    lo = sosfilt(butter(2, 180, fs=R, output="sos"), x); hi = sosfilt(butter(2, 2600, "high", fs=R, output="sos"), x); out = 0
    for b, tgt in ((lo, .26), (x - lo - hi, .32), (hi, .3)):
        e = np.sqrt(smooth(b * b, .012)) + 1e-5; out = out + b * np.clip((tgt / e) ** (.75 * amt), .1, 9)
    return out


def play(kind, d, rng):
    n = max(64, int(d["steps"] * 15 / d["bpm"] * R)); t = np.arange(n) / R; u, since = wobble(d, n, rng); f0 = hz(d["note"]); out = []
    f = f0 * 2 ** (d["bend"] * np.exp(-(since if d["each"] else t) / max(d["bendtime"], 1e-3)) / 12); base = np.cumsum(f) / R
    for ch in (-1, 1):
        x = np.zeros(n); k = int(max(1, min(9, d["uni"])))
        for v in range(k):
            c = ((2 * v / (k - 1) - 1) if k > 1 else 0) * d["det"] + ch * d["spread"] * 4; ph = base * 2 ** (c / 1200) + (rng.random() if k > 1 else 0)
            if d["osc"] == "saw": x += 2 * (ph % 1) - 1
            elif d["osc"] == "square": x += np.tanh(8 * np.sin(2 * np.pi * ph))
            elif d["osc"] == "sine": x += np.sin(2 * np.pi * ph)
            elif d["osc"] == "sync": x += 2 * (((ph % 1) * (1 + d["sync"] * u)) % 1) - 1
            elif d["osc"] == "fm": i = d["fm"] * (.12 + .88 * u); w = 2 * np.pi * ph; x += np.sin(w + i * np.sin(w * d["ratio"] + .6 * i * np.sin(w * (d["ratio"] * 2 + ch * .003))))
            else: raise ValueError("osc is saw, square, sine, fm or sync")
        x /= np.sqrt(k)
        if d["fold"]: x = np.sin(x * np.pi / 2 * (1 + d["fold"] * 4 * (.3 + .7 * u)))
        if d["comb"]: x = combf(x, (.0006 + .0065 * (1 - u) ** 2 * (1 + ch * .06 * d["spread"])) * R, min(.95, d["comb"])) * (1 - .5 * d["comb"])
        if d["talk"]:
            vs = d["say"].split("-")
            if not set(vs) <= set(VOWELS): raise ValueError("say is vowels with dashes, like o-a-e")
            pos = u * (len(vs) - 1); y = 0
            for i, g in enumerate((1., .8, .55)): y = y + g * svf(x, np.exp(np.interp(pos, np.arange(len(vs)), [np.log(VOWELS[v][i]) for v in vs])) * (1 + ch * .012 * d["spread"]), 7. - i, 1)
            x = x * (1 - d["talk"]) + y * d["talk"] * 2.2
        cut = d["lo"] * (max(d["hi"], 20) / d["lo"]) ** u; q = .6 + 5 * d["res"] ** 2; x = svf(svf(x, cut, .6, 0), cut, q, 0)
        x = x + d["low"] * np.sin(2 * np.pi * base) * .8
        if d["dirt"]: x = np.tanh((x + .12) * (1 + 9 * d["dirt"])); x = svf(x, np.minimum(cut * 7 + 700, 18000), .7, 0)
        if d["squash"]: x = squash(x, d["squash"])
        x = svf(x, np.minimum(cut * 2.5 + 60, 19000), .7, 0)  # squash evens the wobble out, so move the filter again after it
        if d["crunch"]: h = max(1, int(R / (SR * (1 - .85 * d["crunch"])))); x = np.repeat(x[::h], h)[:n]
        if d["wet"]:
            m = combf(x, (.011 + .004 * np.sin(2 * np.pi * (.9 * t + ch * .25))) * R, .35); tail = np.random.default_rng(5 + ch).normal(size=int(.22 * R)) * np.exp(-np.arange(int(.22 * R)) / (.05 * R)) * .02
            from scipy.signal import fftconvolve
            x = x * (1 - .4 * d["wet"]) + d["wet"] * (.45 * m + .8 * fftconvolve(x, tail)[:n])
        x = x * (1 - d["gate"] * (1 - u)); out.append(x)
    x = np.stack(out, 1); m, s = x.mean(1), (x[:, 0] - x[:, 1]) / 2; s = sosfilt(butter(2, 200, "high", fs=R, output="sos"), s); x = resample_poly(np.stack([m + s, m - s], 1), 1, OS, axis=0)
    x = sosfilt(butter(2, 25, "high", fs=SR, output="sos"), x, axis=0); x = x / (np.sqrt((x ** 2).mean()) + 1e-9)
    if d["bite"]:  # thin the mud a little and bring up the growl around 1 kHz. Gentle on purpose: too much of this is what makes a bass sound small and fizzy
        x = x - min(.6, .9 * d["bite"]) * sosfilt(butter(1, [150, 420], "band", fs=SR, output="sos"), x, axis=0) + 2 * d["bite"] * sosfilt(butter(1, [900, 3200], "band", fs=SR, output="sos"), x, axis=0); x = x / (np.sqrt((x ** 2).mean()) + 1e-9)
    x = np.tanh(x * 1.1) * .4
    return sosfilt(butter(3, min(max(d["top"], 500), 18000), fs=SR, output="sos"), x, axis=0)  # the last word: nothing above top, so distortion can never turn into hiss
