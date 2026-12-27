"""The sound lab: drums and one-shots built from text recipes.
forge.py make SET/SOUND            build recipes/SET/SOUND.txt into a playable sound
forge.py vary SET/SOUND [N] [AMT]  N altered versions to audition (default 6, amount 0.35)
forge.py keep SET/SOUND NUMBER     make a version the recipe
forge.py info SET/SOUND [OTHER]    measure it, or compare two
forge.py all                       build every recipe

A recipe is one layer per line, then an optional "out" line. See .claude/skills/nightingale/sound-design.md"""
import glob, os, re, shutil, sys
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from sounds import SR, read, save
from engines import BASE, ENGINES, play

LAYER = dict(gain=0, at=0, decay=.2, hold=0, attack=.0004, hp=0, lp=0, drive=0, pan=0, curve=1, vary=1)
KINDS = {
    "tone": dict(f=50, to=0, sweep=150, drop=.03, click=0, clickdrop=.004, wave="sine", fm=0, ratio=1.41, fmdecay=.05, phase=0),
    "noise": dict(band="200-12000", bursts=1, spread=.01, color=0, width=0),
    "metal": dict(f=320, partials=6, spread=1, ring=.5, width=.2),
    "body": dict(f=180, shape="skin", bright=.5, damp=1, bend=0),
    "pluck": dict(f=110, bright=.5, damp=.5),
    "rec": dict(src="", pitch=0, start=0, back=0),
}
KINDS |= {k: {**BASE, **v} for k, v in ENGINES.items()}  # the bass engines
OUT = dict(gain=0, drive=0, clip=0, hp=0, lp=0, crush=0, room=0, size=.25, punch=0, body=0, fade=.01, takes=4, levels=3, human=.12, width=1, len=0)
SHAPES = dict(skin=[1, 1.59, 2.14, 2.30, 2.65, 2.92, 3.16, 3.5], wood=[1, 2.57, 4.65, 6.9, 9.1], bar=[1, 2.76, 5.40, 8.93, 13.3], bell=[.5, 1, 1.19, 1.5, 2, 2.51, 2.66, 3.01, 4.1], glass=[1, 2.32, 4.25, 6.63, 9.38], can=[1, 1.47, 2.09, 2.56, 3.39, 4.08, 5.2, 6.1])


def parse(text):
    layers, out = [], dict(OUT)
    for i, line in enumerate(text.splitlines(), 1):
        line = re.split(r"(?:^|\s)#", line)[0].split()  # G#1 is a note, not a comment
        if not line: continue
        kind, kv = line[0], line[1:]
        if kind != "out" and kind not in KINDS: raise ValueError(f"line {i}: layers are {', '.join(KINDS)} or out, not '{kind}'")
        d = dict(OUT) if kind == "out" else {**LAYER, **KINDS[kind]}
        for a in kv:
            k, eq, v = a.partition("=")
            if not eq or k not in d: raise ValueError(f"line {i}: {kind} has no setting '{k}'. It takes: {', '.join(d)}")
            try: d[k] = v if isinstance(d[k], str) else float(v)
            except ValueError: raise ValueError(f"line {i}: {k} needs a number")
        if kind == "out": out = d
        else: layers.append((kind, d))
    if not layers: raise ValueError("the recipe has no layers")
    return layers, out


def filt(x, lo=0, hi=0, order=2):
    if lo > 15: x = sosfilt(butter(order, min(lo, 20000), "high", fs=SR, output="sos"), x, axis=0)
    if 0 < hi < 20000: x = sosfilt(butter(order, hi, "low", fs=SR, output="sos"), x, axis=0)
    return x


def layer(kind, d, hard, rng, hum):
    """One layer, mono or stereo. hard is 0-1: softer hits are duller, shorter and bend less, like a real drum."""
    j = lambda amt: 2 ** (rng.normal() * hum * amt * d["vary"])
    dec = max(.001, d["decay"] * j(.5) * (.75 + .25 * hard)); n = int((d["hold"] + dec * 7 + d["attack"]) * SR) + 64; n = min(n, SR * 8); t = np.arange(n) / SR
    if kind in ENGINES: x = play(kind, d, rng); n = len(x); t = np.arange(n) / SR
    elif kind == "tone":
        f1 = d["to"] or d["f"]; f = d["f"] + (f1 - d["f"]) * np.minimum(1, t / (d["hold"] + dec)) + d["sweep"] * (.6 + .4 * hard) * j(.6) * np.exp(-t / max(d["drop"], 1e-4)) + d["click"] * hard * np.exp(-t / max(d["clickdrop"], 1e-4))
        ph = 2 * np.pi * np.cumsum(f * j(.03)) / SR + d["phase"] * 2 * np.pi
        if d["fm"]: ph = ph + d["fm"] * np.exp(-t / d["fmdecay"]) * np.sin(ph * d["ratio"])
        x = {"sine": np.sin(ph), "tri": 2 / np.pi * np.arcsin(np.sin(ph)), "square": np.tanh(6 * np.sin(ph)), "saw": 2 / np.pi * np.arctan(np.tan(ph / 2 + .01)) * .9}.get(d["wave"])
        if x is None: raise ValueError("wave is sine, tri, square or saw")
    elif kind == "noise":
        lo, hi = map(float, d["band"].split("-")); shift = j(.35) * (.7 + .3 * hard); w = rng.normal(size=(n, 2)) * .35
        w = np.stack([w[:, 0] + w[:, 1] * d["width"], w[:, 0] - w[:, 1] * d["width"]], 1)
        if d["color"]: w = w + filt(w, 0, 600, 1) * d["color"] * 4
        x = filt(w, lo * shift, min(hi * shift, 20000))
    elif kind == "metal":
        r = np.array([1, 1.342, 1.531, 1.773, 2.246, 2.618, 3.07, 3.49, 4.13, 4.71])[: int(min(10, max(2, d["partials"])))]; x = np.zeros((n, 2))
        for i, a in enumerate(1 + (r - 1) * d["spread"]):
            ph = (t * d["f"] * a * (1 + rng.normal() * .012) + rng.random()) % 1; s = np.where(ph < .5, 1., -1.); p = d["width"] * (-1) ** i; x += np.stack([s * (1 + p), s * (1 - p)], 1)
        x /= len(r); x = x * (1 - d["ring"]) + np.sign(x[:, ::-1]) * x * d["ring"]
        x = filt(x, d["f"] * 4)
    elif kind == "body":  # a struck object: each partial rings and dies at its own rate
        if d["shape"] not in SHAPES: raise ValueError(f"shape is {', '.join(SHAPES)}")
        x = np.zeros(n)
        for i, r in enumerate(SHAPES[d["shape"]]):
            f = d["f"] * r * (1 + rng.normal() * .004 * d["vary"]);
            if f > 18000: continue
            a = (d["bright"] * (.55 + .45 * hard)) ** (i * .8) * (1 + rng.normal() * hum); q = np.exp(-t / dec * (1 + i * .55 * d["damp"]))
            x += a * q * np.sin(2 * np.pi * np.cumsum(f * (1 + d["bend"] * np.exp(-t / .02))) / SR + rng.random() * .5)
        x /= 1.6
    elif kind == "pluck":
        p = max(2, int(SR / d["f"])); b = filt(rng.uniform(-1, 1, p), 0, 800 + 14000 * d["bright"] * (.5 + .5 * hard)); x = np.zeros(n); x[:p] = b[:n]; g = .5 * (.999 - .02 * d["damp"])
        for a in range(p, n, p):  # string loop, one period at a time
            e = min(a + p, n); prev = x[a - p: a - p + (e - a)]; x[a:e] = g * (prev + np.concatenate([[x[a - p - 1] if a > p else 0], prev[:-1]]))
    else:
        m = sorted(glob.glob(f"sounds/{d['src']}-v*.wav"))
        if not m: raise ValueError(f"no recording '{d['src']}': write src=SET/SOUND")
        x = read(m[rng.integers(len(m))])[int(d["start"] * SR):]; r = 2 ** (d["pitch"] / 12) * j(.06); k = np.arange(min(n, int(len(x) / r) - 1)) * r
        if len(k) < 32: raise ValueError(f"{d['src']}: nothing left after start")
        x = np.stack([np.interp(k, np.arange(len(x)), c) for c in x.T], 1);
        if d["back"]: x = x[::-1].copy()
    n = len(x); t = t[:n]; env = np.exp(-(np.maximum(0, t - d["hold"] - d["attack"]) / dec) ** d["curve"]) * np.minimum(1, t / max(d["attack"], 1e-5)); env *= np.minimum(1, (n - np.arange(n)) / 200)
    if kind == "noise" and d["bursts"] > 1:  # hands never land together
        at = [0] + sorted(rng.uniform(.4, 1.3) * d["spread"] * i for i in range(1, int(d["bursts"]))); env = np.max([np.where(t >= a, np.exp(-np.maximum(0, t - a) / (dec if a == at[-1] else d["spread"] * .3)), 0) * (1 if a == at[-1] else .85) for a in at], 0)
    if kind in ("body",): env = np.minimum(1, t / max(d["attack"], 1e-5)) * np.minimum(1, (n - np.arange(n)) / 200)
    if kind in ENGINES: env = np.minimum(1, t / .002) * np.minimum(1, (n - np.arange(n)) / 180)
    if x.ndim == 1: x = np.stack([x, x], 1)
    x = filt(x * env[:, None], d["hp"], d["lp"])
    if d["drive"]: x = np.tanh(x * (1 + 3 * d["drive"])) / np.tanh(1 + d["drive"]) * .8
    g = 10 ** (d["gain"] / 20) * j(.25); x = x * g * np.array([min(1, 1 - d["pan"]), min(1, 1 + d["pan"])])
    return np.concatenate([np.zeros((max(0, int(d["at"] * SR / 1000)), 2)), x])


def build(text, hard=1., seed=0):
    layers, o = parse(text); rng = np.random.default_rng(seed); hum = 0 if seed == 0 else o["human"]
    parts = [layer(k, d, hard, rng, hum) for k, d in layers]; n = max(map(len, parts)); x = np.zeros((n, 2))
    for p in parts: x[: len(p)] += p
    if o["punch"] or o["body"]:  # transient shaper
        e = np.abs(x).max(1); f, s = (sosfilt(butter(1, c, fs=SR, output="sos"), e) for c in (120, 12)); up = np.clip((f - s) / (np.maximum(f, s) + 1e-3), -1, 1)
        x = x * (1 + np.maximum(0, up) * o["punch"] + np.maximum(0, -up) * o["body"])[:, None]
    x = filt(x, o["hp"], o["lp"])
    if o["drive"]: x = np.tanh(x * (1 + 2 * o["drive"]) + .08 * o["drive"]) - np.tanh(.08 * o["drive"])
    if o["crush"]: k = max(1, int(SR / o["crush"])); x = np.round(np.repeat(x[::k], k, 0)[: len(x)] * 2048) / 2048
    if o["room"]:  # a small invented room: a few walls, then a short dark tail
        r = np.random.default_rng(7); m = int((.05 + o["size"]) * SR); tail = r.normal(size=(m, 2)) * np.exp(-np.arange(m) / (o["size"] * SR / 5))[:, None] * .02
        for _ in range(9): tail[r.integers(120, int(.03 * SR)), r.integers(2)] += r.uniform(-.5, .5)
        wet = np.stack([fftconvolve(x[:, c], filt(tail[:, c], 250, 6500)) for c in (0, 1)], 1); x = np.concatenate([x, np.zeros((m - 1, 2))]) + wet * o["room"] * 2
    if o["width"] != 1: m, s = x.mean(1), (x[:, 0] - x[:, 1]) / 2 * o["width"]; x = np.stack([m + s, m - s], 1)
    if o["clip"]: p = np.abs(x).max(); x = np.clip(x * (1 + o["clip"]), -p, p)
    if o["len"]: x = x[: int(o["len"] * SR)]
    e = np.abs(x).max(1); x = x[: np.flatnonzero(e > e.max() * .0008)[-1] + 1].copy(); f = min(len(x) // 3, max(32, int(o["fade"] * SR))); x[-f:] *= (np.linspace(1, 0, f) ** 1.5)[:, None]
    return x * 10 ** (o["gain"] / 20), o


def write(st, art, text):
    x, o = build(text); pk = np.abs(x).max(); new = []; L, T = int(max(1, o["levels"])), int(max(1, o["takes"]))
    for v in range(L):
        for r in range(T): new.append((v + 1, r + 1, build(text, (v + 1) / L, 1 + v * 31 + r)[0]))
    for f in glob.glob(f"sounds/{st}/{art}-v*.wav"): os.remove(f)
    for v, r, y in new: save(st, art, v, r, y / max(pk, np.abs(y).max()) * .8 * (v / L) ** .6)
    return x


def note(f):
    n = round(69 + 12 * np.log2(f / 440)); return "C C# D D# E F F# G G# A A# B".split()[n % 12] + str(n // 12 - 1) + f"{(69 + 12 * np.log2(f / 440) - n) * 100:+.0f}c"


def info(x):
    if x.shape[1] == 1: x = np.repeat(x, 2, 1)
    m = x.mean(1); e = np.sqrt(np.convolve(m * m, np.ones(220) / 220, "same")); pk = np.argmax(e); F = np.abs(np.fft.rfft(m, 1 << 17)) ** 2; f = np.fft.rfftfreq(1 << 17, 1 / SR); T = F.sum() + 1e-12
    low = e[pk:] < e[pk] * .1; tail = m[int(.05 * SR):] if len(m) > .15 * SR else m; G = np.abs(np.fft.rfft(tail * np.hanning(len(tail)), 1 << 17)); g = f[np.argmax(G * (f > 25))]
    s = (x[:, 0] - x[:, 1]) / 2
    return dict(main_pitch=f"{g:.0f}Hz {note(g)}", rings_ms=int((np.argmax(low) if low.any() else len(low)) / SR * 1000), length_ms=int(len(m) / SR * 1000), brightness_hz=int((F * f).sum() / T), punch_db=round(float(20 * np.log10(np.abs(m).max() / (np.sqrt(np.mean(m[: int(.2 * SR)] ** 2)) + 1e-9))), 1),
                bands_db={k: round(float(10 * np.log10(F[(f >= a) & (f < b)].sum() / T + 1e-9)), 1) for k, a, b in (("sub", 20, 60), ("low", 60, 200), ("mid", 200, 2000), ("high", 2000, 8000), ("air", 8000, 20000))}, width_db=round(float(10 * np.log10(np.mean(s * s) / (np.mean(m * m) + 1e-12) + 1e-9)), 1))


def split(name):
    if not re.fullmatch(r"[A-Za-z0-9_]{1,24}/[A-Za-z0-9_]{1,24}", name): raise ValueError("name it SET/SOUND")
    return name.split("/")


def alter(text, amt, rng):
    """Nudge the numbers that shape character; leave routing and timing alone."""
    def one(m):
        k, v = m[1], float(m[2])
        if k in ("takes", "levels", "human", "vary", "pan", "at", "partials", "bursts", "back", "len", "phase", "fade", "steps", "bpm", "rate", "uni", "each") or v == 0: return m[0]
        if k == "gain": return f"gain={v + rng.normal() * 6 * amt:.3g}"
        if k == "pitch": return f"pitch={v + rng.normal() * 5 * amt:.3g}"
        return f"{k}={v * 2 ** (rng.normal() * amt * (.35 if k in ('f', 'to') else 1.3)):.4g}"
    return "\n".join(l if l.strip().startswith("#") else re.sub(r"\b([a-z]+)=(-?[\d.]+)(?=\s|$)", one, l) for l in text.splitlines()) + "\n"


def main(cmd, *a):
    if cmd == "all":
        fs = sorted(glob.glob("recipes/*/*.txt"))
        for f in fs: write(*f[8:-4].split("/"), open(f).read())
        print(f"{len(fs)} sounds built"); return
    st, art = split(a[0]); rec = f"recipes/{st}/{art}.txt"
    if cmd == "info":
        def load(n):
            m = sorted(glob.glob(f"sounds/{n}-v*.wav"), key=lambda p: (int(re.search(r"-v(\d+)-", p)[1]), p))
            if not m: raise ValueError(f"no sound '{n}'")
            return read(m[-1])
        for n in a: split(n); print(n, info(load(n)))
        return
    if not os.path.exists(rec): raise ValueError(f"no recipe {rec}")
    text = open(rec).read()
    if cmd == "make": x = write(st, art, text); print(a[0], info(x))
    elif cmd == "vary":
        n, amt = int(a[1]) if len(a) > 1 else 6, float(a[2]) if len(a) > 2 else .35; d = f"build/lab/{st}-{art}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); rng = np.random.default_rng()
        for f in glob.glob(f"sounds/lab/*.wav"): os.remove(f)
        for i in range(n + 1):
            t = alter(text, amt, rng) if i else text; open(f"{d}/{i}.txt", "w").write(t); x, _ = build(t); save("lab", f"n{i}", 1, 1, x / np.abs(x).max() * .8); q = info(x); print(f"{i}{' (now)' if not i else ''}: {q['main_pitch']}, rings {q['rings_ms']}ms, brightness {q['brightness_hz']}Hz, punch {q['punch_db']}dB")
    elif cmd == "keep":
        src = f"build/lab/{st}-{art}/{int(a[1])}.txt"
        if not os.path.exists(src): raise ValueError(f"no version {a[1]}")
        shutil.copy(src, rec); print(a[0], info(write(st, art, open(rec).read())))
    else: raise ValueError(f"unknown: {cmd}")


if __name__ == "__main__":
    try: main(*sys.argv[1:])
    except (ValueError, TypeError) as e: print(e, file=sys.stderr); sys.exit(1)
