"""Yardstick: what released records measure in their loudest 16 bars, and where a song stands against them.
yardstick.py learn KIND FILE...   measure records (numbers only: no name is kept) and rebuild tools/records.json
yardstick.py song NAME [KIND] [--section=NAME] [--steps]   the rendered song's drop (or the section named) against the records of that kind; --steps adds the 16 steps of the bar
yardstick.py show [KIND]          the table
yardstick.py try SONGFILE SECTION ['old=>new' ...]   render a changed copy of a song (the song itself is not touched) and print that section's main numbers under the records':
                                  for trying a change against the records before making it. Each change is a plain text replacement; 'L:regex=>new' is a regex one; none: the song as it is"""
import hashlib, json, os, subprocess, sys
import numpy as np
from scipy.signal import butter, lfilter, resample_poly, sosfiltfilt

SR, H = 44100, 64
HERE = os.path.dirname(os.path.abspath(__file__)); TABLE = os.path.join(HERE, "records.json"); LOCAL = os.path.join(HERE, "..", "refs", "records")
db = lambda p: float(10 * np.log10(p + 1e-12))
band = lambda x, lo, hi: sosfiltfilt(butter(4, [lo, hi], "band", fs=SR, output="sos"), x, axis=0)
BANDS = dict(low=(30, 150), mid=(300, 3000), top=(6000, 16000))
WIN = dict(low=(30, 300, 20), mid=(5, 200, 6), top=(4, 200, 6))  # ms of the fast and the slow level of each band, and how many values back a rise looks: the low end needs a whole wave inside the window
SIX = (20, 60, 120, 500, 2000, 8000, 16000); SIXN = ("b20", "b60", "b120", "b500", "b2k", "b8k")


def decode(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True)
    if r.returncode: raise ValueError(r.stderr.decode().strip() or "cannot read that file")
    return np.frombuffer(r.stdout, "f4").reshape(-1, 2).astype(np.float64)


def env(v, ms):
    """RMS over a window of ms, one value every H samples. Value k covers samples kH to kH + window."""
    w = max(1, int(ms * SR / 1000)); c = np.concatenate([[0.], np.cumsum(v ** 2)]); i = np.arange(0, max(1, len(v) - w), H)
    return np.sqrt(np.maximum(0, c[i + w] - c[i]) / w)


def kweight(x):
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196; K = np.tan(np.pi * f0 / SR); Vh = 10 ** (G / 20); Vb = Vh ** 0.4996667741545416; a0 = 1 + K / Q + K * K
    y = lfilter([(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0], [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0], x, axis=0)
    f0, Q = 38.13547087602444, 0.5003270373238773; K = np.tan(np.pi * f0 / SR); a0 = 1 + K / Q + K * K
    return lfilter([1, -2, 1], [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0], y, axis=0)


def lufs(x, gated=False):
    k = kweight(x) ** 2
    if not gated: return -0.691 + db(k.mean(0).sum())
    w = int(.4 * SR); c = np.concatenate([np.zeros((1, 2)), np.cumsum(k, 0)]); i = np.arange(0, len(k) - w, w // 4); z = ((c[i + w] - c[i]) / w).sum(1)
    z = z[-0.691 + 10 * np.log10(z + 1e-12) > -70]
    if not len(z): return -99.
    z = z[10 * np.log10(z + 1e-12) > db(z.mean()) - 10]; return -0.691 + db(z.mean())


def onsets(m):
    """One rise curve for each band: how fast its level climbs, against its own average level."""
    r = {}
    for k, (lo, hi) in BANDS.items():
        e = env(band(m, lo, hi), WIN[k][0]); g = WIN[k][2]; r[k] = np.maximum(0, e - np.concatenate([np.zeros(g), e[:-g]])) / (e.mean() + 1e-9)
    return r


def tempo(m, lo=110, hi=160, tag=0):
    """Tempo from how the rises repeat one, two, four and eight bars later. A tempo written in the file narrows the search."""
    O = onsets(m[: SR * 240]); n0 = min(map(len, O.values())); o = sum(v[:n0] for v in O.values()); o = o - o.mean(); ac = np.fft.irfft(np.abs(np.fft.rfft(o, 2 * len(o))) ** 2)[: len(o)]; t = np.arange(len(ac))
    score = lambda b: sum(np.interp(k * 240 / b * SR / H, t, ac) for k in (1, 2, 4, 8))
    near = [c for c in (tag, tag * 2, tag * 1.5, tag / 2) if lo <= c <= hi] if tag else []
    grid = np.concatenate([np.arange(c - 1.5, c + 1.5, .05) for c in near]) if near else np.arange(lo, hi, .05)
    b = float(grid[np.argmax([score(g) for g in grid])]); fine = np.arange(b - .1, b + .1, .01); b = float(fine[np.argmax([score(g) for g in fine])])
    return float(round(b)) if abs(b - round(b)) < .15 and score(round(b)) > .97 * score(b) else round(b, 2)


def find(x, bpm):
    """Where the loudest 16 bars start, on the beat: the first sample of the drop and the tempo fitted there."""
    m = x.mean(1); T = 60 / bpm * SR; n = int(len(m) / T) - 1
    if n < 80: raise ValueError("too short")
    c = np.concatenate([[0.], np.cumsum(m ** 2)]); P = np.array([c[int((i + 1) * T)] - c[int(i * T)] for i in range(n)]) / T
    cp = np.concatenate([[0.], np.cumsum(P)]); W = np.array([db((cp[i + 64] - cp[i]) / 64) for i in range(n - 64)]); jump = lambda i: db(P[i: i + 8].mean()) - db(P[i - 4: i].mean())
    cand = [i for i in range(16, n - 64) if W[i] >= W[16:].max() - 1]; i0 = max(cand, key=jump)
    a = int(max(0, (i0 - 8) * T)); seg = m[a: int((i0 + 66) * T)]; O = onsets(seg); n0 = min(map(len, O.values())); o = sum(v[:n0] for v in O.values()); t = np.arange(len(o)); best = (-1, bpm, 0)
    for b in np.arange(bpm - .4, bpm + .4, .01):  # the tempo and the place of the 16ths that the rises agree with most
        s = 15 / b * SR / H; ph = np.arange(0, s, 1.); k = np.arange(int(len(o) / s) - 1); v = np.interp(ph[:, None] + k[None, :] * s, t, o).sum(1); j = int(np.argmax(v))
        if v[j] > best[0]: best = (v[j], b, ph[j])
    b = best[1]
    if abs(b - round(b)) < .08: b = float(round(b))
    s = 15 / b * SR / H; ph = np.arange(0, s, 1.); k = np.arange(int(len(o) / s) - 1); p = ph[int(np.argmax(np.interp(ph[:, None] + k[None, :] * s, t, o).sum(1)))]
    lw = np.convolve(O["low"][:n0], np.ones(24), "same")  # which 16th is the beat: where the low end rises most (the kick), heard a little late and so looked for a little wide
    q = max(range(4), key=lambda j: np.interp(p + (j + 4 * np.arange(int(len(o) / s / 4) - 1)) * s + 12, t, lw).sum())
    T = 60 / b * SR; g0 = a + (p + q * s) * H; c2 = lambda u, v: (c[int(min(len(m), max(0, v)))] - c[int(min(len(m), max(0, u)))]) / max(1, v - u)
    near = round((i0 * 60 / bpm * SR - g0) / T); j = max(range(near - 3, near + 4), key=lambda j: db(c2(g0 + j * T, g0 + (j + 8) * T)) - db(c2(g0 + (j - 2) * T, g0 + j * T)))
    return int(g0 + j * T), b


def six(m):
    """The renderer's own measure of balance: dB of the whole in six bands, over the loud frames."""
    F = 16384; n = len(m) // F; fr = m[: n * F].reshape(n, F); e = (fr ** 2).sum(1); S = np.abs(np.fft.rfft(fr[e > .3 * e.max()] * np.hanning(F), axis=1)) ** 2; q = np.fft.rfftfreq(F, 1 / SR); S = S.sum(0)
    t = S[(q >= 20) & (q < 16000)].sum(); return {SIXN[k]: round(db(S[(q >= SIX[k]) & (q < SIX[k + 1])].sum() / t), 1) for k in range(6)}


def measure(x, s0, bpm):
    """Everything about the 16 bars from sample s0. x is the whole stereo file, so what comes before the drop can be measured too."""
    from listen import alive
    T16 = 15 / bpm * SR; n = int(256 * T16); y = x[s0: s0 + n]; m = y.mean(1); r = dict(bpm=round(bpm, 2)); p = np.mean(m ** 2)
    r["lufs"] = round(lufs(y), 1); r["peak"] = round(float(20 * np.log10(np.abs(resample_poly(y, 4, 1, axis=0)).max() + 1e-9)), 1); r["plr"] = round(r["peak"] - r["lufs"], 1)
    r.update(six(m)); B = {k: band(y, lo, hi) for k, (lo, hi) in BANDS.items()}; lowp = sosfiltfilt(butter(4, 120, "low", fs=SR, output="sos"), y, axis=0)
    for k, v in B.items():
        e = env(v.mean(1), max(10, WIN[k][0])); r[f"move_{k}"] = round(min(40., float(20 * np.log10((np.percentile(e, 95) + 1e-9) / (np.percentile(e, 10) + 1e-9)))), 1)  # how far the band falls back between its hits
        f, sl = env(v.mean(1), WIN[k][0]), env(v.mean(1), WIN[k][1]); k2 = min(len(f), len(sl)); r[f"lift_{k}"] = round(float(np.percentile(20 * np.log10((f[:k2] + 1e-9) / (sl[:k2] + 1e-9)), 95)), 1)  # how far a hit stands above the bed
    for k, v in (("low", lowp), ("mid", B["mid"]), ("top", B["top"])): r[f"side_{k}"] = round(db(np.mean((v[:, 0] - v[:, 1]) ** 2) / (np.mean((v[:, 0] + v[:, 1]) ** 2) + 1e-12)), 1)
    r["mono_loss"] = round(db(p / np.mean(y ** 2)), 1); r.update(alive(y, bpm, 0, 16))
    bar = 16 * T16; c2 = lambda v, a, b: np.mean(v[int(max(0, a)): int(max(1, b))] ** 2); xm = x.mean(1)
    if s0 > 8 * bar:
        r["rise"] = round(db(p) - db(c2(xm, s0 - 8 * bar, s0)), 1); r["gap"] = round(db(c2(xm, s0 - bar / 2, s0)) - db(p), 1)
        pre = sosfiltfilt(butter(4, 120, "low", fs=SR, output="sos"), xm[int(s0 - 8 * bar): s0]); r["low_held"] = round(db(np.mean(pre ** 2)) - db(np.mean(lowp.mean(1) ** 2)), 1)
    O = onsets(m); steps = {}; a, z = int(.03 * SR / H), int(.055 * SR / H); late = {}
    for k in BANDS:
        o = O[k]; S = np.zeros((16, 16)); D = np.zeros((16, 16)); e = env(B[k].mean(1), WIN[k][0]) ** 2; E = np.zeros(16)
        for b in range(16):
            for s in range(16):
                g = (b * 16 + s) * T16 / H; i = int(g) - a; w = o[max(0, i): int(g) + z]
                if len(w): j = int(np.argmax(w)); S[b, s] = w[j]; D[b, s] = (max(0, i) + j - g) * H / SR * 1000
                E[s] += e[int(g): int(g + T16 / H)].mean() if int(g + T16 / H) <= len(e) else 0
        on = S.mean(0); steps[f"on_{k}"] = [round(float(v), 2) for v in on / (on.max() + 1e-9)]; steps[f"en_{k}"] = [round(db(v / (E.max() + 1e-12)), 1) for v in E]
        r[f"{k}_hits"] = int((on >= .25 * on.max()).sum()); late[k] = (S, D)
        if k == "low": r["low_between"] = round(db(E[[s for s in range(16) if s % 4]].sum() / (E.sum() + 1e-12)), 1)  # how much of the low end lives between the beats
        if k == "top": r["offbeat"] = round(float(on[[2, 6, 10, 14]].sum() / (on.sum() + 1e-9)), 2)
    S, D = late["top"]; odd, even = np.arange(1, 16, 2), np.arange(0, 16, 2)
    if S[:, odd].sum() > .05 * S.sum(): r["swing"] = round(50 + 50 * float((S[:, odd] * D[:, odd]).sum() / S[:, odd].sum() - (S[:, even] * D[:, even]).sum() / S[:, even].sum()) / (T16 / SR * 1000), 1)
    return r, steps


def record(path, tag=0):
    x = decode(path); s0, bpm = find(x, tempo(x.mean(1), tag=tag)); r, steps = measure(x, s0, bpm)
    r["whole_lufs"] = round(lufs(x, True), 1); r["drop_over_whole"] = round(r["lufs"] - r["whole_lufs"], 1); r["at"] = round(s0 / SR, 1)
    r.update({"w" + k[1:]: v for k, v in six(x.mean(1)).items()})  # the renderer's balance of the whole record's loud frames: what `tone=` on the master aims at
    return dict(id=hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:10], **r, steps=steps)


def table():
    """tools/records.json from every measured record: for each kind, how many, and the 10th, 50th and 90th of each measure."""
    T = {}
    for f in sorted(os.listdir(LOCAL)) if os.path.isdir(LOCAL) else []:
        if not f.endswith(".jsonl") or f[0] == "_": continue  # a set whose name starts with _ is kept for looking at, not for the table
        rows = list({j["id"]: j for j in map(json.loads, open(os.path.join(LOCAL, f)))}.values()); keys = [k for k in rows[0] if k not in ("id", "steps", "at")]
        M = {k: [round(float(np.percentile([r[k] for r in rows if k in r], q)), 2) for q in (10, 50, 90)] for k in keys if sum(k in r for r in rows) >= max(3, len(rows) // 2)}
        T[f[:-6]] = dict(n=len(rows), measures=M, steps={k: [round(float(np.median([r["steps"][k][s] for r in rows])), 2) for s in range(16)] for k in rows[0]["steps"]})
    json.dump(T, open(TABLE, "w"), indent=1); return T


def learn(kind, *paths):
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(LOCAL, exist_ok=True); out = os.path.join(LOCAL, kind + ".jsonl"); have = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    jobs = []
    for p in paths:
        head, _, tag = p.rpartition("@")  # FILE@128 passes the tempo written in the file; a name may hold an @ of its own
        if head and tag.replace(".", "", 1).isdigit() and not os.path.exists(p): p, tag = head, float(tag)
        else: tag = 0
        if hashlib.sha1(os.path.abspath(p).encode()).hexdigest()[:10] not in have: jobs.append((p, tag))
    ok = bad = 0
    with ProcessPoolExecutor(int(os.environ.get("YARD_JOBS", 3))) as ex, open(out, "a") as f:
        for fu in [ex.submit(record, *j) for j in jobs]:
            try: f.write(json.dumps(fu.result()) + "\n"); f.flush(); ok += 1
            except Exception as e: bad += 1; print(f"! one file skipped: {str(e)[:80]}")
    t = table().get(kind, {}); print(f"{kind}: {ok} measured now, {bad} skipped, {t.get('n', 0)} in the table")


# what each measure is called, and what to do when a song is under or over the records
SAY = dict(
    lufs=("loudness of the drop (LUFS)", "quieter than released drops: put `ceil=-0.3` on the master, then raise `loud` as far as the kick still stands above the low bed", "louder than released drops: lower `loud`, it costs punch"),
    plr=("peak over loudness (dB)", "squashed: lower `drive` on the master, or `loud`", "peaks far above the body: raise `drive`, or tame the loudest hit"),
    move_low=("low end falls back between hits (dB)", "the low end is a wall: shorten the kick and bass notes, more `duck` on the bass", "the low end drops out between hits: a longer sub, less `duck`"),
    move_mid=("mids fall back between hits (dB)", "the mids are a wash: shorter notes, less `rev`, `duck` on pads and chords", "the mids are empty between hits: a bed under them (a pad, a room)"),
    move_top=("top falls back between hits (dB)", "the top is a constant hiss: shorter hats, less `noise` and `rev` up there", "the top is only clicks: an open hat, a shaker or a ride between them"),
    lift_low=("kick stands above the low bed (dB)", "the kick does not punch through the bass: more `duck` on the bass, `punch` on the kick, a shorter sub", "the kick towers over the bass: more bass level"),
    lift_mid=("hits stand above the mid bed (dB)", "claps and stabs do not cut: less sustained mid, more `snap`", "the mids are all hits and no body"),
    lift_top=("hits stand above the top bed (dB)", "hats are soft against the hiss: shorter decay, less constant top", "the top is spiky: more `vary`, softer hats"),
    side_low=("width under 120 Hz (dB)", None, "the low end is not mono: it will vanish on a club system"),
    side_mid=("width of the mids (dB)", "the mids are narrow: `width` on chords and stabs, `pan` percussion apart", "the mids are wider than records: they will thin out in mono"),
    side_top=("width of the top (dB)", "the top is narrow: `width` on hats, `pan` shakers and rides apart", "the top is wider than records"),
    same_low=("low end repeats (1 is a photocopy)", None, "the bass repeats exactly: change a note or a rhythm every 4 or 8 bars"),
    same_mid=("mids repeat", None, "the mids repeat exactly: `%`, `/4` and `swap` on stabs and percussion"),
    same_top=("top repeats", None, "the top repeats exactly: `vary`, an open hat every other bar"),
    low_between=("low end between the beats (dB of all low end)", "nearly all the low end is the kick: the bass line needs more notes between the beats", "the bass buries the kick"),
    low_hits=("steps of the bar where the low end hits", "the bass line is sparse", None), mid_hits=("steps where the mids hit", "few stabs, chops or percussion in the mids", None),
    top_hits=("steps where the top hits", "few hats: 16ths on a shaker or closed hat", None), offbeat=("share of the top on the off-beats", "the off-beat open hat is weak", None),
    swing=("swing of the 16ths", "straighter than records: raise `swing`", "more swing than records"),
    rise=("drop over the 8 bars before it (dB)", "the drop barely rises: take more away before it", None), gap=("the half bar before the drop (dB under it)", None, "nothing clears before the drop: `gap` on the drums and bass in the bar before"),
    low_held=("low end in the 8 bars before the drop (dB under the drop's)", None, "the low end runs through the build: `hp` sweep or mute the bass before the drop"),
    b20=("20-60 Hz (dB of the whole)", "", ""), b60=("60-120 Hz", "", ""), b120=("120-500 Hz", "", ""), b500=("500-2000 Hz", "", ""), b2k=("2-8 kHz", "", ""), b8k=("8-16 kHz", "", ""),
    deep=("25-52 Hz between the kicks (dB)", "no deep sub between the kicks: bass notes down to E1-G1 on a sine", None), body=("52-90 Hz between the kicks", "", ""), growl=("90-180 Hz between the kicks", "", ""))


def drop(d, x, section=None):
    """the section to measure: the one named, or the loud section that rises most over the 8 bars before it"""
    bar = 240 / d["bpm"] * SR; lv = lambda a, n: db(np.mean(x[int(max(0, a) * bar): int((a + n) * bar)].mean(1) ** 2)); big = [q for q in d["sections"] if q["bars"] >= 8] or d["sections"]
    if section: return next((q for q in d["sections"] if q["name"] == section), None)
    top = max(lv(q["bar"], min(16, q["bars"])) for q in big); return max((q for q in big if lv(q["bar"], min(16, q["bars"])) >= top - 1.5), key=lambda q: lv(q["bar"], 8) - lv(q["bar"] - 8, 8) if q["bar"] >= 8 else -99)


def held(out, kind):
    """for the doctor: a render that asks for punch on its master must have it. The drop of the render in the folder `out`, on the measures that say
    a wall (the kick's lift, the low end's fall), a hiss (the top's lift), squashed (peak over loudness) or a wide low end, against the records of its kind.
    A kind with under 20 records is a rough guide: only the wall is held to it. Returns one line for each measure outside where four fifths of the records lie."""
    import soundfile as sf
    d = json.load(open(out + "/info.json")); x, _ = sf.read(out + "/mix.wav", always_2d=True); T = json.load(open(TABLE)) if os.path.exists(TABLE) else {}
    if kind not in T: return []
    s = drop(d, x); r, _ = measure(x, int(s["bar"] * 240 / d["bpm"] * SR), d["bpm"]); M = T[kind]["measures"]; bad = []
    for k, side in (("lift_low", -1), ("move_low", -1)) + ((("lift_top", -1), ("plr", -1), ("side_low", 1)) if T[kind]["n"] >= 20 else ()):
        lo, mid, hi = M[k]; slack = max(.5, .15 * (hi - lo)); v = r[k]
        if (side < 0 and v < lo - slack) or (side > 0 and v > hi + slack): bad.append(f"{SAY[k][0]} is {v:g} in {s['name']}, and {T[kind]['n']} released {kind} records lie from {lo:g} to {hi:g}: {SAY[k][1 if side < 0 else 2]}")
    return bad


def song(name, kind=None, section=None, steps=False):
    import re, soundfile as sf
    d = json.load(open(f"build/{name}/info.json")); x, _ = sf.read(f"build/{name}/mix.wav", always_2d=True); T = json.load(open(TABLE)) if os.path.exists(TABLE) else {}
    if not kind: q = re.search(r"^master\b.*\btone=(\w+)", open(f"songs/{name}.song").read(), re.M); kind = q[1] if q else "house" if d["bpm"] < 136 else "heavy"  # no tone on the master: by tempo
    if kind == "house":  # `# Kind: tech house` at the top of a song: the records of that family, when the crate has read enough of them (tools/crate.py report)
        q = re.search(r"^#\s*Kind:\s*(.+)$", open(f"songs/{name}.song").read(), re.M | re.I); kind = next((f"house-{w}" for w in ("tech", "melodic", "afro", "deep", "bass") if q and w in q[1].lower() and f"house-{w}" in T), kind)
    if kind not in T: print(f"no records of kind {kind} measured yet"); return 1
    bar = 240 / d["bpm"] * SR; s = drop(d, x, section)
    if not s: print(f"no section {section}"); return 1
    r, st = measure(x, int(s["bar"] * bar), d["bpm"]); M = T[kind]["measures"]; bad = []
    print(f"{d['title']}, {s['name']} (bar {s['bar'] + 1}), against {T[kind]['n']} released {kind.replace('house-', '') + ' house' if kind.startswith('house-') else kind} records: the song, then the records' middle and where four fifths of them lie")
    for k, (what, under, over) in SAY.items():
        if k not in r or k not in M: continue
        lo, mid, hi = M[k]; small = k.startswith(("same", "off")); slack = max(.05 if small else .5, .15 * (hi - lo)); v = r[k]; mark = " "
        if v < lo - slack and under is not None: mark = "<"; bad.append((what, v, lo, hi, under))
        if v > hi + slack and over is not None: mark = ">"; bad.append((what, v, lo, hi, over))
        print(f"  {mark} {what:<58} {v:7.2f}   {mid:7.2f}   {lo:.2f} to {hi:.2f}" if small else f"  {mark} {what:<58} {v:7.1f}   {mid:7.1f}   {lo:.1f} to {hi:.1f}")
    if steps:  # the bar's 16 steps: where each band hits (1 is its strongest step) and how much of it sounds in each step (dB under its loudest step)
        print("  the 16 steps of the bar, the song over the records' middle:")
        for k, what in (("on_low", "low end hits"), ("en_low", "low end sounds (dB)"), ("on_mid", "mids hit"), ("en_mid", "mids sound (dB)"), ("on_top", "top hits"), ("en_top", "top sounds (dB)")):
            f = (lambda v: f"{v:5.1f}") if k[:2] == "en" else (lambda v: f"{v:5.2f}"); print(f"    {what:<20} " + " ".join(map(f, st[k]))); print(f"    {'':<20} " + " ".join(map(f, T[kind]["steps"][k])))
    for what, v, lo, hi, say in bad:
        if say: print(f"! {what}: {v:g}, records {lo:g} to {hi:g}. {say[0].upper() + say[1:]}")
    return 0


def attempt(src, section, *changes):
    """A changed copy of a song, rendered into build/try, and one line of its section's numbers under the records' middle. Nothing of the song is touched, nothing is played."""
    import re, time, soundfile as sf
    root = os.path.join(HERE, ".."); t = open(src).read(); out = os.path.join(root, "build", "try"); os.makedirs(out, exist_ok=True)
    for c in changes:
        a, b = c.split("=>", 1)
        if a.startswith("L:"): t, n = re.subn(a[2:], b, t, flags=re.M)
        else: n = t.count(a); t = t.replace(a, b)
        if not n: print(f"! nothing in the song matches: {a}")
    open(out + "/s.song", "w").write(t); t0 = time.time(); r = subprocess.run(["bin/tt", out + "/s.song", out, f"build/{os.path.basename(src)[:-5]}/vox"], capture_output=True, text=True, cwd=root)
    if r.returncode: print(r.stderr.strip()[-300:]); return 1
    d = json.load(open(out + "/info.json")); x, _ = sf.read(out + "/mix.wav", always_2d=True); q = re.search(r"^master\b.*\btone=(\w+)", t, re.M); kind = q[1] if q else "house" if d["bpm"] < 136 else "heavy"; T = json.load(open(TABLE)); kind = kind if kind in T else "heavy"
    sec = drop(d, x, section if section != "-" else None)
    if not sec: print(f"no section {section}"); return 1
    m, _ = measure(x, int(sec["bar"] * 240 / d["bpm"] * SR), d["bpm"]); M = T[kind]["measures"]; cols = (("lufs", "loud"), ("plr", "peak"), ("move_low", "low:fall"), ("lift_low", "lift"), ("low_between", "between"), ("move_mid", "mid:fall"), ("lift_mid", "lift"), ("move_top", "top:fall"), ("lift_top", "lift"), ("offbeat", "offbeat"), ("rise", "rise"), ("gap", "gap"), ("b20", "20Hz"), ("b60", "60"), ("b120", "120"), ("b500", "500"), ("b2k", "2k"), ("b8k", "8k"))
    bangs = [l for l in r.stdout.splitlines() if l.startswith("!")]; f = lambda k, v: f"{v:9.2f}" if k == "offbeat" else f"{v:9.1f}"
    print(f"{'':<24}" + "".join(f"{h:>9}" for _, h in cols)); print(f"{'records ' + kind + ' ' + str(T[kind]['n']):<24}" + "".join(f(k, M[k][1]) if k in M else f"{'':>9}" for k, _ in cols))
    print(f"{sec['name'] + ' of the copy':<24}" + "".join(f(k, m[k]) if k in m else f"{'':>9}" for k, _ in cols) + f"   {time.time() - t0:.1f} s" + (f", {len(bangs)} `!` from the renderer" if bangs else ""))
    for l in bangs: print("  " + l[:160])
    return 0


if __name__ == "__main__":
    sys.path.insert(0, HERE); c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "learn": learn(sys.argv[2], *sys.argv[3:])
    elif c == "song": a = [v for v in sys.argv[2:] if not v.startswith("--")]; sec = next((v[10:] for v in sys.argv if v.startswith("--section=")), None); sys.exit(song(a[0], a[1] if len(a) > 1 else None, sec, "--steps" in sys.argv))
    elif c == "try": sys.exit(attempt(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "-", *sys.argv[4:]))
    elif c == "show": T = json.load(open(TABLE)); [print(k, v["n"], json.dumps(v["measures"])) for k, v in T.items() if len(sys.argv) < 3 or k == sys.argv[2]]
    else: print(__doc__)
