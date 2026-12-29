"""Ears: measures a reference track, and checks a song against one.
listen.py ref file name  |  listen.py check song [reference]"""
import json, os, re, subprocess, sys
import numpy as np, soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt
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


def alive(x, bpm, at, n=16):
    """How much it repeats, and how deep it is between the kicks. sameness: 1.0 is a photocopy."""
    bar = 240 / bpm * SR; m = x[int(at * bar): int((at + n) * bar)].mean(1); n = int(len(m) / bar)
    if n < 6: return {}
    f = lambda lo, hi: sosfiltfilt(butter(4, [lo, hi], "band", fs=SR, output="sos"), m); r = {}
    for k, lo, hi in (("low", 30, 150), ("mid", 300, 3000), ("top", 6000, 15000)):
        v = np.abs(f(lo, hi)); v = v[: len(v) // 441 * 441].reshape(-1, 441).mean(1); q = bar / 441; R = [np.interp(np.arange(180) * q / 180 + i * q, np.arange(len(v)), v) for i in range(n)]
        r[f"same_{k}"] = round(float(np.mean([np.corrcoef(R[i], R[i + 4])[0, 1] for i in range(n - 4)])), 2)
    e = np.abs(f(30, 110)); ks = [np.argmax(np.diff(np.convolve(e[int(i * bar / 4): int((i + .5) * bar / 4)], np.ones(200) / 200, "same"))) for i in range(16)]; k = int(np.median(ks)); F = 0; w = int(bar / 16)
    for b in range(n - 1):
        for s in (2, 3, 6, 7, 10, 11, 14, 15): g = m[int(b * bar + s * bar / 16) + k:][:w]; F = F + np.abs(np.fft.rfft(g * np.hanning(len(g)), 1 << 16)) ** 2
    q = np.fft.rfftfreq(1 << 16, 1 / SR); T = F[(q > 25) & (q < 16000)].sum() + 1e-9
    for nm, a, b in (("deep", 25, 52), ("body", 52, 90), ("growl", 90, 180)): r[nm] = round(float(10 * np.log10(F[(q >= a) & (q < b)].sum() / T)), 1)
    return r


SPEAKERS = dict(phone=(350, 9000), laptop=(180, 15000), car=(45, 9000), club=(30, 18000))


def travels(x, at, n, bpm):
    """How the busiest part survives other systems: level kept on small speakers, and what mono playback loses, in dB."""
    bar = 240 / bpm * SR; y = x[int(at * bar): int((at + n) * bar)]; m = y.mean(1); full = np.mean(y ** 2); r = {}
    for k, (lo, hi) in SPEAKERS.items(): r[k] = round(db(np.mean(sosfiltfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), m) ** 2) / full), 1)
    r["mono_loss"] = round(db(np.mean(m ** 2) / full), 1)
    hp = sosfiltfilt(butter(4, 2000, "high", fs=SR, output="sos"), y, axis=0); r["mono_loss_top"] = round(db(np.mean(hp.mean(1) ** 2) / np.mean(hp ** 2)), 1)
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
    d = dict(name=name, bpm=bpm, key_guess=key, seconds=round(len(m) / SR), drop=drop, alive=alive(x, bpm, drop["bar"]), travels=travels(x, drop["bar"], 8, bpm), every_8_bars=parts)
    os.makedirs("refs", exist_ok=True); json.dump(d, open(f"refs/{name}.json", "w"), indent=1)
    print("alive:", d["alive"]); print(f"{bpm} BPM, {key} (a guess), {len(m) // SR // 60}:{len(m) // SR % 60:02d}\ndrop: {drop}\nlevel every 8 bars: {[round(s['level']) for s in parts]}\nbass every 8 bars: {[round(s['level'] + s['bass']) for s in parts]}")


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
    for s in d["sections"]:
        if s["bars"] >= 8 and (r := alive(x, d["bpm"], s["bar"], min(16, s["bars"]))) and s["name"].startswith(("drop", "groove", "main")): print(f"alive {s['name']:<8} " + "  ".join(f"{k} {v}" for k, v in r.items()))
    j = json.load(open(f"refs/{against}.json")) if against else {}
    if "alive" in j: print(f"alive {against:<8} " + "  ".join(f"{k} {v}" for k, v in j["alive"].items()) + "   (same_*: 1.0 is a photocopy, lower is more alive)")
    b = d["sections"][rows.index(max(rows, key=lambda r: r["level"] + .5 * r["mid"]))]
    print(f"speakers {b['name']}: {travels(x, b['bar'], b['bars'], d['bpm'])}, true peak {20 * np.log10(max(np.abs(resample_poly(x[i: i + SR * 20], 8, 1, axis=0)).max() for i in range(0, len(x), SR * 20))):.1f} dB")
    if against and "travels" in j: print(f"speakers {against}: {j['travels']}")
    print("track levels: " + ", ".join(f"{t['name']} {t['rms']:.0f}" for t in d["tracks"]))
    for t in d["tracks"]:
        if max(t["peaks"]) < .004: print(f"! {t['name']} is silent or unused")
    txt = open(f"songs/{song}.song").read(); key = re.search(r"^key\s+(.+)$", txt, re.M); ok = scale(key[1]) if key else range(12)
    off = {}
    for p in re.finditer(r"^pattern\s+(\S+)\s+\S+\s+(.+)$", txt, re.M):
        for n in re.findall(r"(?<![\w-])([A-G])([#b]?)[0-8](?!\w)", p[2]):
            if (SEM[n[0]] + {"#": 1, "b": -1, "": 0}[n[1]]) % 12 not in ok: off.setdefault(p[1], set()).add(n[0] + n[1])
    voices = dict(re.findall(r"^voice\s+(\S+)\s+(.+)$", txt, re.M)); fake = sorted(n for n, v in voices.items() if "take=" not in v or " by=" in " " + v or re.search(r"take=(act|cast)-", v)); bent = sorted(n for n, v in voices.items() if re.search(r"\b(tune|notes|beats)=", v))
    if fake: print(f"! synthetic voices: {', '.join(fake)}. Fine for a sketch, never for a finished track: use ./nightingale people or a recording")
    if bent: print(f"! forced pitch or timing on: {', '.join(bent)}. This is what makes a real voice sound robotic")
    # the journey: what happens, how many parts carry it (single hits placed with on= do not count), how loud and how bright it is
    pat = {m[1]: m[2] for m in re.finditer(r"^pattern\s+(\S+)\s+(\S+)", txt, re.M)}; print("journey      parts  energy"); lv = [r["level"] for r in rows]; lo, hi = min(lv), max(lv); most = 0
    for s, r in zip(d["sections"], rows):
        l = re.search(rf"^section\s+{re.escape(s['name'])}\s+\d+\s+(.+)$", txt, re.M)[1]; n = len({pat[u.split("[")[0]] for u in l.split() if "on=" not in u}); most = max(most, n)
        print(f"{s['name']:<13} {n:>3}   {'#' * (1 + round(11 * (r['level'] - lo) / max(.1, hi - lo))):<12} {s.get('story') or ''}")
    if most > 9: print(f"! {most} parts at once. Mute until one thing leads; 7 is plenty, 9 is the limit")
    big = [i for i, s in enumerate(d["sections"]) if s["name"].startswith("drop") and i]
    for i in big:
        if lv[i] - lv[i - 1] < 2: print(f"! {d['sections'][i]['name']} is only {lv[i] - lv[i - 1]:.1f} dB louder than what comes before it: take more away first")
    for p, n in off.items(): print(f"! {p} has notes outside {key[1]}: {', '.join(sorted(n))}")
    try:  # the drop next to released records of the song's kind
        import yardstick; print(); yardstick.song(song)
    except Exception as e: print(f"(not compared with released records: {e})")
    try:  # the whole track, first bar to last, next to released house records
        import crate; print(); crate.song(song)
    except Exception as e: print(f"(the whole track was not compared with released records: {e})")


if __name__ == "__main__":
    try: (ref if sys.argv[1] == "ref" else check)(*sys.argv[2:])
    except Exception as e: print(e, file=sys.stderr); sys.exit(1)
