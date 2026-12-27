"""Ears: measures a reference track, and checks a song against one.
listen.py ref file name  |  listen.py check song [reference]"""
import json, os, re, subprocess, sys
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt
from voice import scale, SEM

SR = 44100
BANDS = dict(sub=(25, 60), bass=(60, 150), low_mid=(150, 500), mid=(500, 2000), high_mid=(2000, 6000), air=(6000, 16000))
db = lambda p: float(10 * np.log10(p + 1e-10))
split = lambda m: {k: sosfiltfilt(butter(4, v, "band", fs=SR, output="sos"), m) ** 2 for k, v in BANDS.items()}


def balance(x, B, a, b):
    p = np.mean(x[a:b].mean(1) ** 2)
    r = {k: round(db(v[a:b].mean()) - db(p), 1) for k, v in B.items()}
    r["width"] = round(db(np.mean((x[a:b, 0] - x[a:b, 1]) ** 2) / 4) - db(p), 1)
    r["level"] = round(db(p), 1)
    return r


def ref(path, name):
    import librosa
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True)
    if raw.returncode:
        raise ValueError(raw.stderr.decode().strip() or "cannot read that file")
    x = np.frombuffer(raw.stdout, "f4").reshape(-1, 2).astype(float); m = x.mean(1)
    y = librosa.resample(m[:SR * 240], orig_sr=SR, target_sr=22050)
    o = librosa.onset.onset_strength(y=y, sr=22050, hop_length=128); o = o - o.mean()
    lag = lambda b: sum(np.interp(k * 240 / b * 22050 / 128, *corr) for k in (1, 2, 4, 8))
    ac = np.fft.irfft(np.abs(np.fft.rfft(o, 2 * len(o))) ** 2)[:len(o)]; corr = (np.arange(len(ac)), ac)
    grid = np.arange(118, 152, .05); bpm = round(float(grid[np.argmax([lag(b) for b in grid])]), 1)
    C = librosa.feature.chroma_cqt(y=y, sr=22050).mean(1); n = "C C# D D# E F F# G G# A A# B".split()
    P = dict(major=[6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], minor=[6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    key = max((np.corrcoef(C, np.roll(p, i))[0, 1], f"{n[i]} {q}") for i in range(12) for q, p in P.items())[1]
    B = split(m); w = int(8 * 240 / bpm * SR)
    parts = [dict(bar=i * 8, **balance(x, B, i * w, (i + 1) * w)) for i in range(len(m) // w)]
    drop = max(parts[1:-1] or parts, key=lambda s: s["level"] + .5 * s["mid"])
    d = dict(name=name, bpm=bpm, key_guess=key, seconds=round(len(m) / SR), drop=drop, every_8_bars=parts)
    os.makedirs("refs", exist_ok=True); json.dump(d, open(f"refs/{name}.json", "w"), indent=1)
    print(f"{bpm} BPM, {key} (a guess), {len(m) // SR // 60}:{len(m) // SR % 60:02d}\ndrop: {drop}\nlevel every 8 bars: {[round(s['level']) for s in parts]}\nbass every 8 bars: {[round(s['level'] + s['bass']) for s in parts]}")


def check(song, against=None):
    d = json.load(open(f"build/{song}/info.json")); x, _ = sf.read(f"build/{song}/mix.wav"); m = x.mean(1); B = split(m); bar = 240 / d["bpm"] * SR
    print(f"{d['title']}: {d['bpm']:g} BPM, {int(d['seconds'] // 60)}:{int(d['seconds'] % 60):02d}, {d['lufs']} LUFS")
    print("section       " + " ".join(f"{k:>8}" for k in [*BANDS, "width", "level"])); rows = []
    for s in d["sections"]:
        r = balance(x, B, int(s["bar"] * bar), int((s["bar"] + s["bars"]) * bar)); rows.append(r)
        print(f"{s['name']:<13} " + " ".join(f"{v:8.1f}" for v in r.values()))
    if against:
        t = json.load(open(f"refs/{against}.json"))["drop"]; top = max(rows, key=lambda r: r["level"] + .5 * r["mid"])
        print(f"{'vs ' + against:<13} " + " ".join(f"{top[k] - t[k]:+8.1f}" for k in top) + "   (our drop minus theirs, dB)")
    print("track levels: " + ", ".join(f"{t['name']} {t['rms']:.0f}" for t in d["tracks"]))
    for t in d["tracks"]:
        if max(t["peaks"]) < .004: print(f"! {t['name']} is silent or unused")
    txt = open(f"songs/{song}.song").read(); key = re.search(r"^key\s+(.+)$", txt, re.M); ok = scale(key[1]) if key else range(12)
    off = {}
    for p in re.finditer(r"^pattern\s+(\S+)\s+\S+\s+(.+)$", txt, re.M):
        for n in re.findall(r"(?<![\w-])([A-G])([#b]?)[0-8](?!\w)", p[2]):
            if (SEM[n[0]] + {"#": 1, "b": -1, "": 0}[n[1]]) % 12 not in ok: off.setdefault(p[1], set()).add(n[0] + n[1])
    for p, n in off.items(): print(f"! {p} has notes outside {key[1]}: {', '.join(sorted(n))}")


if __name__ == "__main__":
    try: (ref if sys.argv[1] == "ref" else check)(*sys.argv[2:])
    except Exception as e: print(e, file=sys.stderr); sys.exit(1)
