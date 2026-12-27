"""The ear: listens to a sung voice for the things a person hears at once, scratchy highs and a mechanical delivery, and says so in plain words.
ear.py check FILE.wav [...] | compare A.wav B.wav | learn [SYNTH.wav ...]
Every measure is judged against the range real, dry, professional singers cover (38 recordings, measured once with `learn`; only the numbers are kept here).
A real take of 12 s or more scores 90 to 100 (a 6 s one now and then 80); a built voice under 85 will be heard as built."""
import glob, os, sys
import numpy as np, soundfile as sf
from scipy.ndimage import gaussian_filter1d as blur, median_filter
from scipy.signal import butter, resample_poly, sosfiltfilt, stft

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 44100; H = 220; FR = SR / H  # one frame every 5 ms
EDGES = 100 * 2 ** (np.arange(23) / 3)  # third-octave bands from 100 Hz to 16 kHz
db = lambda p: 10 * np.log10(np.maximum(p, 1e-12))
pct = np.percentile


def pitch(m):
    """The note (Hz) and how periodic the sound is (0-1) every 5 ms. Autocorrelation with the window divided out, then the smoothest path through the candidates."""
    y = resample_poly(m, 1, 2); sr = SR // 2; W = 992; h = H // 2; N = 4096; n = 1 + len(m) // H; K = 6
    y = np.pad(y, (W // 2, W // 2 + h)); w = np.hanning(W); fr = y[np.arange(n)[:, None] * h + np.arange(W)]; fr = (fr - fr.mean(1, keepdims=True)) * w
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, N)) ** 2)[:, :W // 2]; wa = np.fft.irfft(np.abs(np.fft.rfft(w, N)) ** 2)[:W // 2]
    r = (ac / (ac[:, :1] + 1e-12) / (wa / wa[0]))[:, :int(sr / 62) + 2]; pk = (r[:, 1:-1] > r[:, :-2]) & (r[:, 1:-1] >= r[:, 2:]); pk[:, :int(sr / 900)] = False
    sc = np.where(pk, r[:, 1:-1] - .04 * np.log2(np.arange(1, r.shape[1] - 1) + 1.), -9.); idx = np.argsort(-sc, 1)[:, :K]; ok = np.take_along_axis(sc, idx, 1) > -8
    a, b, c = (np.take_along_axis(r, idx + d, 1) for d in (0, 1, 2)); dl = np.clip(.5 * (a - c) / (a - 2 * b + c - 1e-12), -1, 1); lag = np.maximum(idx + 1. + dl, 1); val = b - .25 * (a - c) * dl
    ll = np.log2(lag); cost = np.where(ok, val - .04 * ll, -9.); best = np.zeros((n, K)); back = np.zeros((n, K), int); best[0] = cost[0]
    for t in range(1, n):
        tr = best[t - 1][:, None] - .6 * np.minimum(np.abs(ll[t - 1][:, None] - ll[t][None]), 1.); back[t] = tr.argmax(0); best[t] = tr.max(0) + cost[t]
    p = np.zeros(n, int); p[-1] = best[-1].argmax()
    for t in range(n - 1, 0, -1): p[t - 1] = back[t, p[t]]
    j = np.arange(n); return sr / lag[j, p], np.clip(val[j, p], 0, .9999)


def runs(v, least):
    d = np.diff(np.r_[0, v.astype(int), 0]); return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= least]


def measure(x, sr=SR):
    """Every raw number for one voice. Silence is treated as a quiet room (levels stop 45 dB under the voice), so digital silence is not a defect."""
    m = x.mean(1) if x.ndim > 1 else x
    if sr != SR: m = resample_poly(m, SR, sr)
    m = m / (np.sqrt(np.mean(m ** 2)) + 1e-12) * .1; r = {}
    if len(m) < SR // 2: return dict(voiced=0.)
    f, _, Z = stft(m, SR, "hann", 2048, 2048 - H, boundary="zeros", padded=False); P = np.abs(Z) ** 2; n = P.shape[1]; hz = f[1]
    fs, _, Z = stft(m, SR, "hann", 512, 512 - H, boundary="zeros", padded=False); Ps = np.abs(Z) ** 2  # short frames for sudden things
    band = lambda lo, hi: P[(f >= lo) & (f < hi)].sum(0); tot = band(70, 16000); L = db(tot); top = pct(L, 95); act = L > top - 40
    f0, per = pitch(m); f0, per = f0[:n], per[:n]; V = act & (per > .6) & (L > top - 25) & (np.abs(np.log2(f0 / median_filter(f0, 5))) < .03)
    R = [(a + 4, b - 4) for a, b in runs(V, int(.2 * FR))]; V = np.zeros(n, bool)  # R: stretches of singing, 0.2 s or longer
    for a, b in R: V[a:b] = True
    r["voiced"] = V.sum() / FR
    if r["voiced"] < 1: return r
    r["note"] = float(np.median(f0[V])); vl = np.median(L[V]); hf = db(band(5000, 16000)); ti = np.flatnonzero(V)
    # ---- scratch: where the highs are, how loud, how sudden ----
    r["air"] = np.median(db(band(6000, 16000) / tot)[V]); r["fizz"] = db(band(6000, 16000)[act].sum() / tot[act].sum())
    r["hiss"] = pct(hf[act], 99) - vl
    k = act & (band(4000, 16000) > band(70, 4000))  # moments that are more hiss than voice
    if k.sum() >= 6: S = P[:, k].mean(1); k = f >= 2000; r["hiss_hz"] = (f[k] * S[k]).sum() / S[k].sum()
    Lh = np.maximum(db(Ps[fs >= 5000].sum(0)), top - 55); d = np.diff(Lh); r["hiss_jump"] = pct(d[Lh[1:] > pct(Lh, 97) - 15], 99)
    e = np.abs(sosfiltfilt(butter(4, 5000, "high", fs=SR, output="sos"), m)); e = e[: len(e) // 44 * 44].reshape(-1, 44).mean(1); r["click"] = 20 * np.log10(pct(e / (median_filter(e, 21) + 1e-5 * e.max()), 99.9))
    c = []
    for t in ti[::3]:  # how far the harmonics stand above what lies between them, 5 to 12 kHz: a real voice is mostly breath up there
        k = np.arange(np.ceil(5000 / f0[t]), np.floor(12000 / f0[t])); c.append(db(np.interp(k * f0[t] / hz, np.arange(len(f)), P[:, t]).mean()) - db(np.interp((k + .5) * f0[t] / hz, np.arange(len(f)), P[:, t]).mean()))
    r["buzz"] = np.median(c)
    q = np.maximum(db(Ps[(fs >= 4000) & (fs < 12000)].sum(0))[:n], top - 55); k = V[:len(q)]; r["rasp"] = pct(np.abs(q[2:] - q[:-2])[k[2:] & k[:-2]], 95)
    y = sosfiltfilt(butter(4, [1500, 5000], "band", fs=SR, output="sos"), m); fr = y[np.clip(ti[::2][:, None] * H + np.arange(-512, 512), 0, len(y) - 1)]; r["pulse"] = np.median(20 * np.log10(np.abs(fr).max(1) / (np.sqrt((fr ** 2).mean(1)) + 1e-12)))
    # ---- robot: what moves, and how, while a note is held and between notes ----
    M = db(np.stack([band(a, b) for a, b in zip(EDGES[:-1], EDGES[1:])])); M = np.maximum(M, M.max(1, keepdims=True) - 45); Mn = (M - M.mean(0))[:17]  # tone below 5 kHz, loudness taken out
    k = 6; D = np.sqrt(np.mean((Mn[:, k:] - Mn[:, :-k]) ** 2, 0)); r["lurch"] = pct(D[act[k:] & act[:-k]], 98)
    w = int(.3 * FR); fz = []; fl = []; st = []; J = []; Wb = []; G = []; hd = []; sh = []; c = 1200 * np.log2(f0 / 440); e = int(.05 * FR)
    for a, b in R:
        for i in range(a, b - w, w // 2): fz.append(np.mean(np.std(Mn[3:, i:i + w], 1))); fl.append(np.std(L[i:i + w]))
        if b - a < 2 * e + 10: continue
        cc = c[a:b]; s1 = blur(cc, .015 * FR); s2 = blur(cc, .1 * FR); J.append(np.std((cc - s1)[e:-e])); Wb.append(np.std((s1 - s2)[e:-e])); G.append(np.abs(np.diff(s1)) * FR / 100)
        v = (s1 - s2)[e:-e]; z = np.flatnonzero(np.diff(np.sign(v)) != 0); hd += [(j - i) / FR for i, j in zip(z[:-1], z[1:]) if np.abs(v[i:j + 1]).max() > 6]
        l = L[a:b]; sh.append(np.std((l - blur(l, .05 * FR))[e:-e]))
    if fz: r["frozen"] = np.median(fz); r["flat"] = np.median(fl)
    if J: r["jitter"] = np.median(J); r["wobble"] = np.median(Wb); r["glide"] = pct(np.concatenate(G), 95); r["shimmer"] = np.median(sh)
    if len(hd) > 5: r["vib_rate"] = .5 / np.median(hd); r["vib_even"] = (pct(hd, 75) - pct(hd, 25)) / np.median(hd)
    Lc = np.maximum(L, top - 45); F = np.abs(np.fft.rfft((Lc - Lc.mean()) * np.hanning(n))) ** 2; ff = np.fft.rfftfreq(n, 1 / FR); r["chatter"] = db(F[(ff >= 10) & (ff < 30)].sum() / F[(ff >= 1) & (ff < 10)].sum())
    Ls = np.maximum(db(Ps[fs >= 70].sum(0)), top - 45); d = Ls[2:] - Ls[:-2]; lim = pct(Ls, 95) - 25; r["edge_in"] = pct(d[Ls[2:] > lim], 99); r["edge_out"] = -pct(d[Ls[:-2] > lim], 1)
    r["clean"] = pct(db(per / (1 - per))[V], 90)
    # ---- tone: the long-term colour of the sung notes ----
    r["ring"] = db(band(2400, 3600)[V].sum() / tot[V].sum()); r["tilt"] = db(band(1000, 5000)[V].sum() / band(70, 1000)[V].sum())
    lt = db(np.stack([band(a, b)[V].mean() for a, b in zip(EDGES[7:-1], EDGES[8:])])); r["lt"] = lt - lt[:9].mean()  # from 500 Hz, above the sung notes themselves
    return {k: (v if k == "lt" else float(v)) for k, v in r.items()}


def colour(lt, ref):
    """How far the long-term spectrum is from the nearer of the two human averages (women, men), in their own spreads; and the band that is furthest off."""
    z = min(((lt - np.array(a)) / np.array(s) for a, s in ref.values()), key=lambda z: np.mean(z ** 2)); i = int(np.argmax(np.abs(z))); g = [a for a, s in ref.values() if np.allclose((lt - np.array(a)) / np.array(s), z)][0]
    return float(np.sqrt(np.mean(z ** 2))), float(EDGES[7 + i] * 2 ** (1 / 6)), float(lt[i] - g[i])


# name: (the range 95 in 100 real takes fall inside, weight: how far the first built voice fell outside it, 1 to 4)
HUMAN = dict(air=(-39.1, -28.68, 4), fizz=(-35.3, -22.08, 2), hiss=(-20.84, -4.22, 1.4), hiss_hz=(5907, 9817, 1), hiss_jump=(4.156, 12.399, 4), click=(8.766, 17.001, 1), buzz=(1.2, 13.95, 1), rasp=(3.409, 6.438, 1), pulse=(8.222, 11.149, 1.4), frozen=(2.27, 5.708, 1.8), lurch=(10.093, 14.066, 1.9), chatter=(-16.701, -10.437, 3.7), edge_in=(4.284, 13.609, 1), edge_out=(5.09, 10.043, 1.5), flat=(0.651, 3.044, 1.1), shimmer=(0.33, 1.622, 1), jitter=(2.09, 14.82, 1), wobble=(8.55, 73.02, 1), vib_rate=(3.83, 6.337, 1), vib_even=(0.1304, 1.0985, 1), glide=(10.99, 59.79, 1), clean=(17.62, 33.07, 1.8), ring=(-21.85, -5.77, 2.3), tilt=(-11.64, 2.61, 1.2), colour=(0.685, 1.793, 2.8))
# the average long-term spectrum of the women and of the men, and its spread, dB per third octave from 500 Hz to 16 kHz
LTAS = dict(f=([6.5, 2.5, -3.0, 0.3, 1.8, 1.6, -1.6, -2.7, -5.6, -13.2, -25.9, -22.2, -25.9, -25.0, -31.9], [3.0, 2.6, 2.1, 3.2, 3.0, 3.1, 2.1, 2.0, 3.0, 3.2, 4.0, 3.9, 3.1, 3.8, 3.6]), m=([6.9, 3.7, -1.5, -0.6, 2.1, -0.2, 1.4, -0.8, -10.8, -23.2, -24.8, -20.2, -25.9, -28.9, -34.4], [2.9, 2.7, 2.9, 3.4, 2.0, 2.2, 3.3, 4.4, 6.7, 5.9, 4.5, 3.9, 3.9, 2.8, 3.6]))
PITCHED = ("jitter", "wobble", "glide", "vib_rate", "vib_even", "clean", "shimmer")
# name: (group, what it is, unit, what to do when it is under the human range, and when over). {d} is how far outside, {v} the value, {lo} {hi} the human range.
SAY = dict(
    air=("scratch", "energy above 6 kHz inside the vowels", "dB", "muffled: the sung vowels have {d} dB less energy above 6 kHz than real singers, so the voice is dull and every consonant hiss sticks out of it; let the voice itself reach up there (a brighter, less filtered source and breath noise that passes through the mouth)", "fizzy vowels: {d} dB more energy above 6 kHz in the sung vowels than real singers; lower the breath noise or darken the voice"),
    fizz=("scratch", "energy above 6 kHz over the whole take", "dB", "dull: {d} dB less energy above 6 kHz than real singers; consonants and breath are missing", "hiss: {d} dB more energy above 6 kHz than real singers; lower consonant hiss or breath"),
    hiss=("scratch", "loudest hiss against the vowels", "dB", "no consonants: the loudest s or t is {d} dB weaker against the vowels than in real singers; raise consonant noise", "harsh consonants: the loudest s, sh or t is {d} dB stronger against the vowels than in real singers; lower consonant noise"),
    hiss_hz=("scratch", "where the hiss sits", "Hz", "the hiss sits at {v:.0f} Hz, lower than real singers ({lo:.0f} to {hi:.0f} Hz): consonants sound like thuds; move their noise up", "whistling hiss: consonant noise is centred at {v:.0f} Hz, real singers' is at {lo:.0f} to {hi:.0f} Hz; move it down and make it wider"),
    hiss_jump=("scratch", "how fast the highs switch on", "dB/5ms", None, "scratches: the highs jump {v:.0f} dB in 5 ms, real singers at most {hi:.0f}; fade consonant noise in and out over 15 to 30 ms and keep some air in the vowels so hiss does not start from nothing"),
    click=("scratch", "sharpest spike in the highs", "dB", None, "clicks: a spike {d} dB sharper than real singers make; look for jumps in level or filter settings"),
    buzz=("scratch", "how clean the harmonics are above 5 kHz", "dB", None, "buzz: above 5 kHz the harmonics stand {d} dB clearer than in a real voice, where that region is mostly breath; mix noise into the highs or soften the fold closure"),
    rasp=("scratch", "crackle in the highs during vowels", "dB", None, "crackle: the highs flicker {d} dB more during vowels than in real singers; smooth the breath noise"),
    pulse=("scratch", "how sharp each fold pulse is", "dB", "smeared: the voice has no pulse to it ({d} dB under any real singer); it will sound like noise shaped as a vowel", "buzzy: each pulse of the folds is {d} dB sharper than in real singers; soften the closure or add breath between pulses"),
    frozen=("robot", "how much the tone moves inside held notes", "dB", "frozen notes: the tone moves {v:.1f} dB inside a held note, real singers never less than {lo:.1f}; let the mouth shape, brightness and breath drift while a note is held", "restless notes: the tone moves {d} dB more inside held notes than in real singers; hold the mouth steadier"),
    lurch=("robot", "fastest change of mouth shape", "dB", None, "lurching: the sound switches from one shape to the next {d} dB harder than real singers; make consonants shorter in level change and the moves between sounds slower (40 to 80 ms)"),
    chatter=("robot", "fast flutter in loudness (10-30 per second)", "dB", None, "chatter: loudness flickers {d} dB more than in real singers, from the voice being cut dead between sounds; keep it sounding through consonants and soften the gaps"),
    edge_in=("robot", "how hard notes start", "dB/10ms", None, "notes start like a switch: {v:.0f} dB in 10 ms, real singers at most {hi:.0f}; let them fade in"),
    edge_out=("robot", "how hard notes stop", "dB/10ms", None, "notes stop like a switch: {v:.0f} dB in 10 ms, real singers at most {hi:.0f}; let them die away"),
    flat=("robot", "how much loudness moves inside held notes", "dB", "flat notes: loudness moves {v:.1f} dB inside a held note, real singers never less than {lo:.1f}; let notes swell and fade", "loudness lurches inside held notes, {d} dB more than real singers"),
    shimmer=("robot", "quick unevenness in loudness", "dB", "too even: loudness is steadier from moment to moment than a real voice; add shimmer", "trembling: loudness shakes {d} dB more than a real voice; lower shimmer"),
    jitter=("robot", "quick unevenness in pitch", "cents", "machine pitch: the pitch is steadier from moment to moment ({v:.1f} cents) than a real voice ({lo:.1f}); add roughness", "gargling: pitch shakes {v:.0f} cents from moment to moment, real voices at most {hi:.0f}; lower roughness"),
    wobble=("robot", "slow pitch movement (vibrato and drift)", "cents", "ruler-straight pitch: it moves {v:.0f} cents, real singers never less than {lo:.0f}; add drift or vibrato", "seasick pitch: it swings {v:.0f} cents, real singers at most {hi:.0f}; lower vibrato or drift"),
    vib_rate=("robot", "vibrato speed", "Hz", "vibrato is slower ({v:.1f} a second) than real singers' ({lo:.1f} to {hi:.1f})", "vibrato is faster ({v:.1f} a second) than real singers' ({lo:.1f} to {hi:.1f})"),
    vib_even=("robot", "how uneven the vibrato is", "", "clockwork vibrato: every swing takes the same time; let its speed and depth wander", None),
    glide=("robot", "fastest pitch movement", "st/s", "pitch never slides: add scoops and glides between notes", "pitch snaps between notes {d} semitones a second faster than real singers; slow the glide"),
    clean=("robot", "how perfectly each cycle repeats", "dB", "hoarse: the voice is {d} dB noisier than real singers' clearest notes", "too perfect: each cycle repeats {d} dB more exactly than in a real voice; add breath and roughness inside the vowels"),
    ring=("tone", "the 3 kHz ring of a singer", "dB", "no ring: {d} dB less energy around 3 kHz than real singers; the voice will sound hooty and far away, so raise the upper resonances", "piercing: {d} dB more energy around 3 kHz than real singers"),
    tilt=("tone", "upper mids against the body", "dB", "woolly: the upper mids are {d} dB weaker against the body than in real singers; brighten the voice", "thin: the upper mids are {d} dB stronger against the body than in real singers; darken it"),
    colour=("tone", "distance from a real singer's overall tone", "", None, "wrong colour: furthest from real singers around {hz:.0f} Hz, by {off:+.0f} dB"),
)


def check(x, sr=SR):
    """Judge one voice. Returns score (0-100), problems (plain sentences, worst first) and metrics: name -> value, lo, hi, ok, far (how many range-widths outside), group."""
    r = measure(x, sr); out = dict(score=0, voiced=r["voiced"], note=r.get("note"), metrics={}, problems=[], notes=[])
    if r["voiced"] < 1: out["problems"].append("no singing found: less than a second of clear pitch"); return out
    lt = r.pop("lt"); r["colour"], hz, off = colour(lt, LTAS)
    if r.get("jitter", 0) > 3 * HUMAN["jitter"][1]:
        out["notes"].append("the pitch cannot be followed (several voices at once, or a very unstable one): pitch measures are left out"); r = {k: v for k, v in r.items() if k not in PITCHED}
    num = den = 0; bad = []
    for k, (lo, hi, w) in HUMAN.items():
        if k not in r: continue
        v = r[k]; g, what, unit, under, over = SAY[k]; lo_ = lo if under else -np.inf; hi_ = hi if over else np.inf; d = max(lo_ - v, v - hi_, 0); ok = d == 0; far = d / (hi - lo)
        out["metrics"][k] = dict(value=round(v, 2), lo=lo, hi=hi, ok=ok, far=round(far, 2), group=g, what=what, unit=unit); den += w; num += w * ok
        if not ok: bad.append((-w * min(far, 3), (under if v < lo else over).format(v=v, d=f'{d:.0f}' if d >= 3 else f'{d:.1f}', lo=lo, hi=hi, hz=hz, off=off)))
    out["score"] = round(100 * num / den); out["problems"] = [t for _, t in sorted(bad)]; return out


def load(path):
    x, sr = sf.read(path); return x, sr


fmt = lambda v: f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"
head = lambda p, c: f"{os.path.relpath(p)}: human score {c['score']}/100" + (f"   ({c['voiced']:.1f} s sung, around {c['note']:.0f} Hz)" if c["note"] else "")


def show(paths):
    for p in paths:
        c = check(*load(p)); print(head(p, c)); g = None
        for k, d in c["metrics"].items():
            if d["group"] != g: g = d["group"]; print(f" {g}")
            print(f"  {'!' if not d['ok'] else ' '} {k:<10}{fmt(d['value']):>7} {d['unit']:<8} human {fmt(d['lo'])} to {fmt(d['hi'])}   {d['what']}")
        for t in c["notes"]: print(f"note: {t}")
        for t in c["problems"]: print(f"! {t}")


def compare(a, b):
    A, B = check(*load(a)), check(*load(b)); print(f"A {head(a, A)}\nB {head(b, B)}\n{'':<12}{'A':>8}{'B':>8}   human           closer"); won = [0, 0]
    for k, (lo, hi, w) in HUMAN.items():
        x, y = A["metrics"].get(k), B["metrics"].get(k)
        if not x or not y: continue
        mid = (lo + hi) / 2; da, db_ = (d["far"] if not d["ok"] else 0 for d in (x, y)); best = " " if da == db_ else "A" if da < db_ else "B"; won[0] += w * (best == "A"); won[1] += w * (best == "B")
        print(f"{k:<12}{fmt(x['value']) + ('!' if not x['ok'] else ' '):>8}{fmt(y['value']) + ('!' if not y['ok'] else ' '):>8}   {fmt(lo) + ' to ' + fmt(hi):<16}{best}   {x['what'] if best != ' ' or not x['ok'] else ''}")
    print(f"{'A' if (A['score'], won[0]) >= (B['score'], won[1]) else 'B'} is closer to a real singer" if (A["score"], won[0]) != (B["score"], won[1]) else "neither is closer")
    for n, c in (("A", A), ("B", B)):
        for t in c["problems"]: print(f"! {n}: {t}")


def learn(synth=()):
    """Measure the real singers in singers/ (whole, and each half, so short takes are judged fairly) and print HUMAN and LTAS to paste above."""
    from concurrent.futures import ProcessPoolExecutor
    ps = sorted(glob.glob(f"{ROOT}/singers/*.wav")); jobs = [(p, a) for p in ps for a in (0, 1, 2)] + [(p, 0) for p in synth]
    with ProcessPoolExecutor(8) as ex: got = list(ex.map(_part, jobs))
    Hm = got[:len(ps) * 3]; who = [os.path.basename(p)[:-4].rstrip("v") for p in ps for _ in range(3)]; full = [h for h in Hm[::3]]
    ref = lambda skip=None: {g: (np.mean(v, 0).round(1).tolist(), np.maximum(np.std(v, 0), 2).round(1).tolist()) for g in "fm" for v in [[h["lt"] for h, p in zip(full, ps) if os.path.basename(p)[0] == g and os.path.basename(p)[:-4].rstrip("v") != skip]]}
    for h, w in zip(Hm, who): h["colour"] = colour(h["lt"], ref(w))[0]  # each singer against the average of the others
    R = ref(); print("LTAS = dict(" + ", ".join(f"{g}=({a}, {s})" for g, (a, s) in R.items()) + ")\nHUMAN = dict(")
    for k in SAY:
        v = np.array([h[k] for h in Hm if k in h]); lo, hi = pct(v, 2.5), pct(v, 97.5); q = 3 - int(np.floor(np.log10(hi - lo))); lo, hi = round(lo, q), round(hi, q); sep = []
        for s in got[len(ps) * 3:]:
            if k == "colour": s[k] = colour(s["lt"], R)[0]
            if k in s and not (k in PITCHED and s.get("jitter", 0) > 3 * 20): sep.append(max(lo - s[k] if SAY[k][3] else 0, s[k] - hi if SAY[k][4] else 0, 0) / (pct(v, 90) - pct(v, 10)) * 2.56)
        w = round(1 + min(3., float(np.mean(sep))), 1) if sep else 1.
        print(f"    {k}=({lo:g}, {hi:g}, {w:g})," + (f"  # synth: {', '.join(fmt(s[k]) for s in got[len(ps) * 3:] if k in s)}; real median {fmt(np.median(v))}" if synth else ""))
    print(")")


def _part(job):
    p, a = job; x, sr = load(p); n = len(x); return measure(x[(0, 0, n // 2)[a]:(n, n // 2, n)[a]], sr)


if __name__ == "__main__":
    try:
        c = sys.argv[1] if len(sys.argv) > 1 else ""
        if c == "check" and len(sys.argv) > 2: show(sys.argv[2:])
        elif c == "compare" and len(sys.argv) == 4: compare(*sys.argv[2:])
        elif c == "learn": learn(sys.argv[2:])
        else: raise ValueError("ear.py check FILE.wav [...] | compare A.wav B.wav | learn [SYNTH.wav ...]")
    except (ValueError, OSError, RuntimeError) as e: print(e, file=sys.stderr); sys.exit(1)
