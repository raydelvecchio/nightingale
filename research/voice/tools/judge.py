"""The judge: does this voice sound like a person singing? And the scoreboard for the studio's own singing model.
judge.py FILE.wav [...] | rank FILES | why FILE | train [EXTRA_SYNTH.wav ...] | auditions | progress | sweep [same] [SOUND] [KEY=V1,V2 ...] [seeds=N] | codas | calibrate | setup
stars: its guess at the person's 1 (a robot) to 5 (a person), learnt from their ratings; a take they rated shows their stars. Every run prints how well it has agreed with them, held out, and how its
written-down forecasts did. Read that line before trusting a number: on a kind of voice they have not rated it is weak.
score: "fools the judge", 100 x the chance over 1.5 s windows that a discriminator takes the voice for a real singer it never heard, times the chance that it lies where real singing lies at all.
`train` renders fresh phrases with the current built.py (the hand-built singer) and keeps every older render, so the judge only gets harder. `why` says what gives a file away, in which bands, rates and seconds.
`auditions` scores every take on the auditions page and freezes its first verdict on each unrated one.
`progress`: one row for every render of the own model (research/voice/tools/own.py): words heard, word endings, pitch, timing, tone and mud, and whether the newest beats the one before it.
`sweep`: sings the hook with the own model's current checkpoint over a small grid of its render settings, three seeds each, and says which are best and whether the checkpoint beats the last one swept.
`codas` teaches the word-ending classifier again. Tables go to research/voice/notes/judge.md, one line per new measurement to research/voice/LOG.md.
Lives in its own environment (models/judge/.venv); `setup` builds it. Whatever is derived from recordings of real singers is kept under TEMPORARY/judge and goes when training ends.
One process, two threads, low priority unless JUDGE_JOBS says otherwise. Nothing is downloaded while judging."""
import glob, hashlib, json, os, pickle, re, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(__file__, "../../../.."))  # this file is in research/voice/tools: four steps up is the repository
HOME = f"{ROOT}/models/judge"; PY = f"{HOME}/.venv/bin/python"
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{HOME}/.venv") and not (len(sys.argv) > 1 and sys.argv[1] == "setup"):
    os.execv(PY, [PY, os.path.abspath(__file__), *sys.argv[1:]])
JOBS = int(os.environ.get("JUDGE_JOBS", "1"))  # how many processes training may use. One, with two threads, at low priority: this machine is usually busy training a voice
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "2")
try: os.nice(10)
except OSError: pass
os.environ.setdefault("HF_HOME", f"{HOME}/hf"); os.environ.setdefault("TORCH_HOME", f"{HOME}/torch")
if not os.environ.get("JUDGE_ONLINE"): os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np, soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.ndimage import uniform_filter1d as box
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), f"{ROOT}/tools"]  # the research tools beside this file, then the studio's tools
from phones import CON  # which consonants hiss, stop or hum
from math import gcd

VER = 4  # change when the features change: old caches and models are ignored
SR = 32000; HOP = 160; FR = SR / HOP; NFFT = 1024; NM = 64; WIN = 300; STEP = 150  # 5 ms frames, 1.5 s windows every 0.75 s
RATES = [.7, 2, 4, 6, 8, 12, 18, 30, 50, 100]  # Hz: edges of the movement-rate bins
NG = 8  # bands grouped in eights for movement and noisiness
HUMAN = {1: 0., 2: .1, 3: .4, 4: .75, 5: 1.}  # how much of a person each of the person's stars is worth as a label: a 2 is still "a robot"
MODEL = f"{HOME}/disc-v{VER}.pkl"; DATA = f"{HOME}/data"
TEMP = f"{ROOT}/TEMPORARY/judge"; CACHE = f"{TEMP}/cache"; REAL = f"{TEMP}/real"  # whatever is derived from recordings of real singers (their measures, copies of clips) lives here and goes when training ends; the trained judge stays


# ---------- the measures: generic descriptions of a voice, none of them a known defect ----------
def _mel():
    hz = lambda m: 700 * (10 ** (m / 2595) - 1); ml = lambda f: 2595 * np.log10(1 + f / 700)
    e = hz(np.linspace(ml(80), ml(14000), NM + 2)); f = np.arange(NFFT // 2 + 1) * SR / NFFT
    fb = np.maximum(0, np.minimum((f[None] - e[:-2, None]) / (e[1:-1, None] - e[:-2, None]), (e[2:, None] - f[None]) / (e[2:, None] - e[1:-1, None])))
    return fb / (fb.sum(1, keepdims=True) + 1e-9), e[1:-1]
FB, CEN = _mel()
DCT = np.cos(np.pi / NM * (np.arange(NM)[None] + .5) * np.arange(20)[:, None])
hzs = lambda a, b: f"{a:.0f}-{b:.0f} Hz" if b < 1000 else f"{a / 1000:.1f}-{b / 1000:.1f} kHz"
GB = [hzs(CEN[i * 8], CEN[i * 8 + 7]) for i in range(NG)]
RB = [f"{RATES[i]:g}-{RATES[i + 1]:g} times a second" for i in range(len(RATES) - 1)]


def names():
    """(group, plain words) for every measure, in the order window() returns them."""
    n = [("tone", f"average loudness of the band at {CEN[k]:.0f} Hz against the rest of the voice") for k in range(NM)]
    n += [("colour movement", f"how much the band at {CEN[k]:.0f} Hz rises and falls against the rest") for k in range(NM)]
    n += [("quick colour change", f"how fast the band at {CEN[k]:.0f} Hz changes from one 10 ms to the next") for k in range(NM)]
    n += [("band rhythm", f"movement of the {GB[g]} band {RB[r]}") for g in range(NG) for r in range(len(RB))]
    n += [("loudness rhythm", f"movement of the loudness {RB[r]}") for r in range(len(RB))]
    n += [("pitch rhythm", f"movement of the pitch {RB[r]}") for r in range(len(RB))]
    n += [("mouth shape", f"vocal-tract shape number {k} ({w})") for w in ("average", "spread over time") for k in range(20)]
    n += [("mouth movement", f"vocal-tract shape number {k} ({w})") for w in ("speed of change", "acceleration") for k in range(20)]
    n += [("noisiness", f"how noisy (not harmonic) the {GB[g]} band is, {w}") for w in ("on average", "how much that changes") for g in range(NG)]
    n += [("pulse to pulse", w) for w in ("length of each throat pulse against the one before (jitter)", "jitter left after removing the slow trend", "loudness of each pulse against the one before (shimmer)",
                                          "how different each pulse's shape is from the one before", "how much that pulse-shape difference varies", "the least alike neighbouring pulses",
                                          "how alike the hiss inside neighbouring pulses is", "how much the hiss inside pulses varies", "how steady the pitch detector finds the note", "how much that steadiness varies")]
    n += [("loudness shape", w) for w in ("spread of loudness", "lopsidedness of loudness", "loudness change between frames", "share of the time the voice is sounding")]
    n += [("pitch shape", w) for w in ("share of the time there is a note", "pitch change between frames (cents)", "largest pitch changes (cents)", "sudden pitch jumps against small ones")]
    n += [("pitch over seconds", f"movement of the pitch {b}, over four seconds") for b in LB]
    n += [("vibrato", w) for w in ("how much the vibrato is one pure, even wobble", "vibrato speed (Hz)", "vibrato depth", "how much the loudness swings with the vibrato", "how much the brightness swings with the vibrato")]
    n += [("loudness over seconds", f"movement of the loudness {b}, over four seconds") for b in LB]
    n += [("held notes", w) for w in ("length of held notes (s)", "how far the pitch wanders inside a held note (cents, vibrato removed)", "how much a held note slides up or down (cents a second)", "vibrato depth in held notes",
                                      "how much the vibrato grows from the first half of a note to the second", "how evenly the vibrato repeats inside a note", "vibrato speed inside a note (Hz)", "how far into a note the vibrato arrives",
                                      "spread of loudness inside a held note (dB)", "whether a held note gets louder or softer (dB a second)", "how much a held note swells and falls (arc)", "quick loudness flutter inside a held note (dB)",
                                      "how much the tone colour moves inside a held note", "how different the second half of a held note sounds from the first", "frame-to-frame change of tone inside a held note",
                                      "how much the breathiness changes inside a held note", "held notes a second", "share of the time spent on held notes")]
    n += [("note changes", w) for w in ("time between two notes (s)", "how far the pitch shoots past the new note (cents)", "speed of the slide between notes (cents a second)")]
    return n


LR = [.25, .5, 1, 2, 3, 4, 5, 6, 7, 8, 10, 14]; LB = [f"{LR[i]:g}-{LR[i + 1]:g} times a second" for i in range(len(LR) - 1)]; LONG = 800  # performance is measured over 4 s


def _spec(tr):
    tr = tr - tr.mean(); S = np.abs(np.fft.rfft(tr * np.hanning(len(tr)), 1600)) ** 2 / len(tr); f = np.fft.rfftfreq(1600, 1 / FR)
    return np.array([10 * np.log10(S[(f >= LR[i]) & (f < LR[i + 1])].mean() + 1e-6) for i in range(len(LR) - 1)]), S, f


def _band(tr, lo, hi):
    F = np.fft.rfft(tr - tr.mean()); f = np.fft.rfftfreq(len(tr), 1 / FR); F[(f < lo) | (f > hi)] = 0; return np.fft.irfft(F, len(tr))


def _co(a, b):
    """Strongest likeness of two tracks within 50 ms of each other."""
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-9; return max(abs((a[max(0, k):len(a) + min(0, k)] * b[max(0, -k):len(b) + min(0, -k)]).sum()) for k in range(-10, 11)) / d


def long(A, s):
    """The performance around a window: four seconds of pitch and loudness, the held notes in it and the moves between them."""
    n = len(A["L"]); a = int(np.clip(s + WIN // 2 - LONG // 2, 0, max(0, n - LONG))); b = min(n, a + LONG); N = b - a; nan = np.nan
    f0 = A["f0"][a:b]; voi = A["voi"][a:b]; L = A["L"][a:b]; L = np.maximum(L, L.max() - 45); M = A["M"][a:b]; M = np.maximum(M, M.max() - 60); Sh = M - M.mean(1, keepdims=True); fl = A["flat"][a:b]; ls = _spec(L)[0]
    if voi.sum() < max(60, .2 * N): return np.r_[np.full(len(LB) + 5, nan), ls, np.full(21, nan)]
    ct = 1200 * np.log2(np.interp(np.arange(N), np.flatnonzero(voi), f0[voi]) / np.median(f0[voi])); ps, S, f = _spec(ct); k = int(np.argmax(S * ((f >= 4) & (f <= 8))))
    P = 10 ** (M / 10); br = (P * np.log2(CEN)).sum(1) / P.sum(1); v = _band(ct, 4, 8) * voi
    head = [S[max(k - 1, 0):k + 2].sum() / (S[(f >= 2.5) & (f <= 10)].sum() + 1e-9), f[k], np.log(v.std() + 1), _co(v, _band(L, 4, 8) * voi), _co(v, _band(br, 4, 8) * voi)]
    sm = box(box(ct, 40), 40); notes = []; i = 0  # the note without its vibrato
    while i < N:
        if not voi[i]: i += 1; continue
        j = i + 1; m = sm[i]
        while j < N and voi[j] and abs(sm[j] - m) < 70: m += (sm[j] - m) / (j - i + 1); j += 1
        if j - i >= 70: notes.append((i + 6, j - 6, m))
        i = j
    R = []
    for i, j, m in notes:
        c = ct[i:j]; s_ = sm[i:j]; w = c - s_; l = L[i:j]; sh = Sh[i:j]; t = np.arange(j - i) / FR; h = (j - i) // 2; w0 = w - w.mean()
        ac = np.array([(w0[q:] * w0[:-q]).sum() for q in range(20, min(61, j - i - 5))]) / ((w0 ** 2).sum() + 1e-9); q = int(ac.argmax()); env = box(np.abs(w), 30)
        R.append([(j - i) / FR, s_.std(), np.log(abs(np.polyfit(t, s_, 1)[0]) + 1), np.log(w.std() * 1.414 + 1), np.log((w[h:].std() + 1) / (w[:h].std() + 1)), ac[q], FR / (q + 20), np.argmax(env > .6 * env.max()) / (j - i),
                  l.std(), np.polyfit(t, l, 1)[0], np.polyfit(t, l, 2)[0], (l - box(l, 20)).std(), sh.std(0).mean(), np.abs(sh[:h].mean(0) - sh[h:].mean(0)).mean(), np.abs(np.diff(sh, axis=0)).mean(), fl[i:j].std(0).mean()])
    T = []
    for (i1, j1, m1), (i2, j2, m2) in zip(notes[:-1], notes[1:]):
        g = i2 - j1 - 12
        if g < 60 and abs(m2 - m1) > 80: d = np.sign(m2 - m1); T.append([(g + 12) / FR, max(0., float((d * (ct[i2 - 6:i2 + 20] - m2)).max())), abs(m2 - m1) / ((g + 12) / FR)])
    return np.r_[ps, head, ls, np.median(R, 0) if R else np.full(16, nan), [len(notes) / (N / FR), sum(j - i + 12 for i, j, _ in notes) / N], np.median(T, 0) if T else np.full(3, nan)]


def load(path):
    x, sr = sf.read(path, dtype="float64", always_2d=True); x = x.mean(1)
    if sr != SR: g = gcd(SR, sr); x = resample_poly(x, SR // g, sr // g)
    return x


def runs(v, least):
    d = np.diff(np.r_[0, v.astype(int), 0]); return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= least]


def analyse(x):
    """Frame-level tracks for a whole file: mel picture, loudness, note, steadiness, noisiness per band group, and one row per throat pulse."""
    n = max(1, 1 + (len(x) - 1) // HOP); xp = np.pad(x, (1024, 2048 + HOP)); idx = np.arange(n)[:, None] * HOP
    P = np.abs(np.fft.rfft(xp[idx + np.arange(NFFT) + 1024 - NFFT // 2] * np.hanning(NFFT), NFFT)) ** 2
    M = 10 * np.log10(P @ FB.T + 1e-12); L = 10 * np.log10(P.sum(1) + 1e-12)
    w = np.hanning(2048); fr = xp[idx + np.arange(2048)]; fr = (fr - fr.mean(1, keepdims=True)) * w; P2 = np.abs(np.fft.rfft(fr, 4096)) ** 2
    ac = np.fft.irfft(P2)[:, :460]; wa = np.fft.irfft(np.abs(np.fft.rfft(w, 4096)) ** 2)[:460]; r = ac / (ac[:, :1] + 1e-12) / (wa / wa[0])
    lo = int(SR / 900); sc = r[:, lo:458] - .05 * np.log2(np.arange(lo, 458) / lo)[None]; k = sc.argmax(1) + lo; j = np.arange(n)
    a, b, c = r[j, k - 1], r[j, k], r[j, k + 1]; dl = np.clip(.5 * (a - c) / (a - 2 * b + c - 1e-12), -1, 1); f0 = SR / (k + dl); per = np.clip(b, 0, .9999)
    # noisiness: inside each band group, how far the fine spectrum is from peaks-and-valleys (0 dB = flat noise)
    f = np.arange(2049) * SR / 4096; ed = [CEN[0] * .9] + [np.sqrt(CEN[i * 8 + 7] * CEN[i * 8 + 8]) for i in range(NG - 1)] + [CEN[-1] * 1.1]; Q = P2 + 1e-12
    flat = np.stack([np.log10(Q[:, (f >= ed[g]) & (f < ed[g + 1])]).mean(1) * 10 - 10 * np.log10(Q[:, (f >= ed[g]) & (f < ed[g + 1])].mean(1)) for g in range(NG)], 1)
    act = L > L.max() - 40; voi = act & (per > .5) & (f0 > 65)
    # one row per throat pulse: time, length, loudness, likeness to the pulse before (whole sound, and the hiss above 3 kHz)
    lp = sosfiltfilt(butter(4, 1000, fs=SR, output="sos"), x); hi = np.abs(sosfiltfilt(butter(4, 3000, "hp", fs=SR, output="sos"), x)); u = np.linspace(0, 1, 48, endpoint=False); cyc = []
    for a_, b_ in runs(voi, 16):
        e = min(b_ * HOP, len(x) - 2); T = SR / f0[a_]; m = a_ * HOP + int(np.argmax(lp[a_ * HOP:a_ * HOP + int(T) + 2])); mk = []
        while True:
            y0, y1, y2 = lp[m - 1], lp[m], lp[m + 1]; mk.append(m + np.clip(.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-12), -1, 1)); T = SR / f0[min(m // HOP, n - 1)]; q = m + int(.8 * T); z = m + int(1.2 * T) + 2
            if z >= e or z - q < 2: break
            m = q + int(np.argmax(lp[q:z]))
        prev = None
        for s, t in zip(mk[:-1], mk[1:]):
            g = np.arange(int(s), int(t) + 2); p = s + u * (t - s); sh = np.interp(p, g, x[g]); hh = np.interp(p, g, hi[g]); amp = np.sqrt((sh ** 2).mean()) + 1e-9
            sh = sh - sh.mean(); sh /= np.linalg.norm(sh) + 1e-12; hh = hh - hh.mean(); hh /= np.linalg.norm(hh) + 1e-12
            if prev is not None and abs(np.log2((t - s) / prev[0])) < .3: cyc.append((s / HOP, t - s, (t - s) / prev[0], 20 * np.log10(amp / prev[1]), sh @ prev[2], hh @ prev[3]))
            else: cyc.append((s / HOP, t - s, np.nan, np.nan, np.nan, np.nan))
            prev = (t - s, amp, sh, hh)
    return dict(M=M, L=L, f0=f0, per=per, flat=flat, act=act, voi=voi, cyc=np.array(cyc).reshape(-1, 6))


def _mod(tr):
    """Power of the movement of each column of tr (frames x k) in each rate bin, dB."""
    tr = tr - tr.mean(0); S = np.abs(np.fft.rfft(tr * np.hanning(len(tr))[:, None], axis=0)) ** 2; f = np.fft.rfftfreq(len(tr), 1 / FR)
    return np.stack([10 * np.log10(S[(f >= RATES[i]) & (f < RATES[i + 1])].mean(0) + 1e-6) for i in range(len(RATES) - 1)], 1)


def window(A, s):
    M = A["M"][s:s + WIN]; L = A["L"][s:s + WIN]; act = A["act"][s:s + WIN]; voi = A["voi"][s:s + WIN]; M = np.maximum(M, M.max() - 60); L = np.maximum(L, L.max() - 45)
    Sh = M - M.mean(1, keepdims=True); a = Sh[act]; d = np.abs(Sh[2:] - Sh[:-2])[act[2:] & act[:-2]]; d = d if len(d) else np.zeros((1, NM))
    G = M.reshape(WIN, NG, 8).mean(2); C = Sh @ DCT.T; ca = C[act]; d1 = (C[2:] - C[:-2])[act[2:] & act[:-2]]; d2 = (C[4:] - 2 * C[2:-2] + C[:-4])[act[4:] & act[:-4]]
    d1 = d1 if len(d1) > 1 else np.zeros((2, 20)); d2 = d2 if len(d2) > 1 else np.zeros((2, 20))
    f0 = A["f0"][s:s + WIN]; nv = voi.sum()
    if nv > .3 * WIN:
        ct = 1200 * np.log2(np.interp(np.arange(WIN), np.flatnonzero(voi), f0[voi]) / np.median(f0[voi])); pm = _mod(ct[:, None])[0]; dc = np.abs(np.diff(ct))[voi[1:] & voi[:-1]]
        ps = [nv / WIN, np.log(dc.mean() + .01), np.log(np.percentile(dc, 95) + .01), np.log((np.percentile(dc, 99) + .01) / (np.median(dc) + .01))]
    else: pm = np.full(len(RB), np.nan); ps = [nv / WIN, np.nan, np.nan, np.nan]
    fl = A["flat"][s:s + WIN][voi] if nv > 10 else np.full((2, NG), np.nan); per = A["per"][s:s + WIN][voi] if nv > 10 else np.array([np.nan])
    c = A["cyc"]; c = c[(c[:, 0] >= s) & (c[:, 0] < s + WIN) & ~np.isnan(c[:, 2])] if len(c) else c
    if len(c) > 20:
        j = np.abs(np.log(c[:, 2])); T = np.log(c[:, 1]); rap = np.abs(T[1:-1] - (T[:-2] + T[1:-1] + T[2:]) / 3); un = 1 - c[:, 4]
        pp = [np.log(np.median(j) + 1e-5), np.log(np.median(rap) + 1e-5), np.log(np.median(np.abs(c[:, 3])) + 1e-3), np.log(np.median(un) + 1e-5), np.log(np.percentile(un, 90) + 1e-5) - np.log(np.median(un) + 1e-5), np.log(np.percentile(un, 98) + 1e-5), np.median(c[:, 5]), c[:, 5].std()]
    else: pp = [np.nan] * 8
    la = L[act]; ls = [la.std(), ((la - la.mean()) ** 3).mean() / (la.std() ** 3 + 1e-9), np.abs(np.diff(L))[act[1:] & act[:-1]].mean() if act.sum() > 2 else 0., act.mean()]
    return np.concatenate([a.mean(0), a.std(0), d.mean(0), _mod(G).ravel(), _mod(L[:, None])[0], pm, ca.mean(0), ca.std(0), d1.std(0), d2.std(0), fl.mean(0), fl.std(0), pp, [np.log(1 - per.mean() + 1e-4), per.std()], ls, ps, long(A, s)])


def feats(path):
    """(window start seconds, measures) for one file, kept in a cache until the file changes."""
    st = os.stat(path); key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_mtime_ns}|{st.st_size}|{VER}".encode()).hexdigest()[:20]; cf = f"{CACHE}/{key}.npz"
    if os.path.exists(cf): z = np.load(cf); return z["t"], z["X"]
    x = load(path)
    if len(x) < WIN * HOP: x = np.pad(x, (0, WIN * HOP - len(x)))
    A = analyse(x); n = len(A["L"]); st_ = [s for s in range(0, n - WIN + 1, STEP) if A["act"][s:s + WIN].mean() >= .4] or [int(np.argmax(np.convolve(A["act"], np.ones(WIN), "valid")))] if n >= WIN else [0]
    X = np.stack([window(A, s) for s in st_]); t = np.array(st_) / FR; os.makedirs(CACHE, exist_ok=True); np.savez(cf, t=t, X=X); return t, X


# ---------- the judge ----------
class Judge:
    def fit(self, X, q, w=None):
        """q is how human each window is: 1 a real singer, 0 built, and between for takes the person rated 2, 3 or 4 (those count partly as each)."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import HistGradientBoostingClassifier
        w = np.ones(len(q)) if w is None else w; R = X[q == 1]; self.med = np.nanmedian(R, 0); self.mu = np.nanmean(R, 0); self.sd = np.nanstd(R, 0) + 1e-6
        self.q = np.nanpercentile(R, [1, 5, 50, 95, 99], 0); Z = self.z(X)
        # the space real singers move in: the directions that hold 90% of how they differ from each other, and how much is left outside it
        Zr = Z[q == 1]; self.m = Zr.mean(0); _, sv, Vt = np.linalg.svd(Zr - self.m, full_matrices=False); var = sv ** 2 / len(Zr); k = int(np.searchsorted(np.cumsum(var) / var.sum(), .9)) + 1
        self.V = Vt[:k]; self.var = var[:k]; self.rv = var[k:].sum()
        mix = (q > 0) & (q < 1); Z = np.concatenate([Z, Z[mix]]); y = np.r_[q >= .5, q[mix] < .5].astype(int); cw = np.r_[w * np.maximum(q, 1 - q), w[mix] * np.minimum(q, 1 - q)[mix]]
        cw = cw * np.where(y == 1, .5 / cw[y == 1].sum(), .5 / cw[y == 0].sum()) * len(y)  # real and built weigh the same in total
        self.lr = LogisticRegression(C=.02, max_iter=2000).fit(Z, y, sample_weight=cw)
        self.gb = HistGradientBoostingClassifier(max_iter=150, max_depth=3, learning_rate=.1, l2_regularization=1., random_state=0).fit(Z, y, sample_weight=cw); return self

    def z(self, X):
        """Every measure as distance from the real singers, in their own spreads (0 = a typical real singer); held in +-8 so one wild number cannot decide alone."""
        return np.clip((np.where(np.isnan(X), self.med, X) - self.mu) / self.sd, -8, 8)

    def told(self, X):
        """Chance each window is real according to the discriminator (real singers against every built voice it was shown). Two models; both must be fooled."""
        Z = self.z(X); a = self.lr.decision_function(Z); b = self.gb.decision_function(Z); return 1 / (1 + np.exp(-(a + b) / 2))

    def far(self, X):
        """How far each window is from the real singers, knowing nothing about fakes: (distance along the ways real singers differ, distance off those ways altogether)."""
        Z = self.z(X) - self.m; P = Z @ self.V.T; return np.sqrt((P ** 2 / self.var).mean(1)), np.sqrt(((Z - P @ self.V) ** 2).sum(1) / self.rv)

    def inside(self, X):
        """Chance each window lies where real singing lies: about 1 for a typical unheard real singer, 0.9 for the most unusual one in twenty, near 0 at three times that distance.
        This is what catches a kind of fake the discriminator was never shown."""
        a, b = self.far(X); u = np.maximum((a - self.oc[0]) / (self.oc[1] - self.oc[0]), (b - self.oc[2]) / (self.oc[3] - self.oc[2])); return 1 / (1 + np.exp(2.5 * (u - 1.8)))

    def p(self, X): return self.told(X) * self.inside(X)


def sets():
    """Every training file as (path, how human 0-1, group). Groups are what gets held out together: one singer, one body, one file."""
    out = [(f, 1, "real-" + re.sub(r"v$", "", os.path.basename(f)[:-4])) for f in sorted(glob.glob(f"{ROOT}/singers/*.wav"))]
    # real singing from other rooms and microphones (TEMPORARY/judge/real/CORPUS/SINGER__anything.wav), so the judge learns "a person" and not "that studio"
    out += [(f, 1, f"real-{os.path.basename(os.path.dirname(f))}-{os.path.basename(f).split('__')[0]}") for f in sorted(glob.glob(f"{REAL}/*/*.wav"))]
    ds = sorted(glob.glob(f"{DATA}/synth/*/"), key=os.path.getmtime, reverse=True); gens = [d for d in ds if os.path.basename(d[:-1]).startswith("gen-")]
    for d in ds:  # every generation of the built voice stays, the newest six in full and older ones thinned, so training stays quick
        meta = json.load(open(d + "meta.json")) if os.path.exists(d + "meta.json") else {}; fl = sorted(glob.glob(d + "*.wav")); fl = fl[:60] if d in gens[6:] else fl
        out += [(f, 0, "syn-" + meta.get(os.path.basename(f), {}).get("body", os.path.basename(d[:-1]) + os.path.basename(f))) for f in fl]
    out += [(f, 0, "bad-" + os.path.basename(f).split("-")[0]) for f in sorted(glob.glob(f"{DATA}/bad/*.wav"))]
    # takes the person rated on the auditions page are labels that outrank everything else: 5 is a person, 1 a robot, 3 half of each
    return out + [(f, HUMAN[int(round(st))], "rated-" + family(k)) for f, (st, k) in sorted(ratings().items())]


GEN = r'''
import sys, os, json
sys.path[:0] = sys.argv[1].split(os.pathsep)
import numpy as np, soundfile as sf
import built as vocal  # the hand-built singer; it also carries the score format's names (BODY, BODIES, phrase)
from phones import say, syllables
out, N, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed)
W = "hold me close tonight life is but a dream row your boat gently down the stream merrily river shadow morning light falling over golden heart love you never let go away stay with fire rain summer night alone again under water moon and stars forever young burning slowly waiting home tomorrow yesterday believe remember dancing lonely open sky running wild sweet echo silver memory ocean follow heaven angel calling out my name day time oh la".split()
names = "C C# D D# E F F# G G# A A# B".split(); nn = lambda m: f"{names[m % 12]}{m // 12 - 1}"
sc = [0, 2, 3, 5, 7, 8, 10]; meta = {}
for i in range(N):
    if rng.random() < .6: bn = list(vocal.BODIES)[rng.integers(len(vocal.BODIES))]; V = dict(vocal.BODY, **vocal.BODIES[bn])
    else:
        bn = f"rand{i}"; a, b = (dict(vocal.BODY, **vocal.BODIES[k]) for k in rng.choice(list(vocal.BODIES), 2)); u = rng.random()
        V = {k: (a[k] * u + b[k] * (1 - u)) * (1 + rng.normal() * .08) for k in a}
    c = int(round(V["centre"])) + int(rng.integers(-4, 5)); deg = int(rng.integers(0, 7)); toks = []; bpm = float(rng.integers(70, 150))
    for _ in range(int(rng.integers(3, 8))):
        w = W[rng.integers(len(W))]; ns, bs = [], []
        try: k = len(syllables(say(w)))
        except Exception: continue
        for _ in range(k):
            deg = int(np.clip(deg + rng.integers(-2, 3), -5, 9)); ns.append(nn(c + 12 * (deg // 7) + sc[deg % 7] - 5)); bs.append(str(rng.choice([.5, 1, 1, 1.5, 2, 3, 4], p=[.15, .3, .15, .1, .15, .08, .07])))
        toks.append(f"{w}{rng.choice(['', '', '', '!', '?'])}:{'/'.join(ns)}:{'/'.join(bs)}")
        if rng.random() < .15: toks.append("_:1")
    try: x, _ = vocal.perform(vocal.phrase(" ".join(toks), bpm), V, int(rng.integers(1, 10 ** 6))); x = np.asarray(vocal.polish(x))
    except Exception as e: print("skip", i, e, file=sys.stderr); continue
    x = x.mean(1) if x.ndim > 1 else x
    sf.write(f"{out}/g{i:04d}.wav", x * min(1, .9 / (np.abs(x).max() + 1e-9)), vocal.SR, subtype="PCM_16"); meta[f"g{i:04d}.wav"] = dict(body=bn, line=" ".join(toks), bpm=bpm)
json.dump(meta, open(f"{out}/meta.json", "w"))
'''


def refresh(n=150):
    """Add the newest built voice to the pile: fresh phrases from the current built.py, once per version of it. Old ones stay."""
    lab = os.path.dirname(os.path.abspath(__file__)); src = [f"{lab}/built.py", f"{lab}/throat.py", f"{ROOT}/tools/vocal.py", f"{ROOT}/tools/phones.py"]
    h = hashlib.sha1(b"".join(open(f, "rb").read() for f in src if os.path.exists(f))).hexdigest()[:10]; d = f"{DATA}/synth/gen-{h}"
    if not os.path.exists(d + "/meta.json") and os.path.exists(f"{lab}/built.py"):
        print(f"rendering {n} fresh phrases with the current built.py ...", flush=True); py = f"{ROOT}/.venv/bin/python"
        r = subprocess.run([py if os.path.exists(py) else sys.executable, "-c", GEN, os.pathsep.join([lab, f"{ROOT}/tools"]), d, str(n), str(int(h[:6], 16))], capture_output=True, text=True)
        if r.returncode: print("could not render: " + r.stderr[-400:], file=sys.stderr)


def ratings():
    """What the person said on the auditions page: {path: (stars 1-5, "GROUP/NAME")}. Their ears outrank every number here."""
    try: R = json.load(open(f"{ROOT}/auditions/ratings.json"))
    except (OSError, ValueError): return {}
    return {f"{ROOT}/auditions/{k}.wav": (float(v["stars"]), k) for k, v in R.items() if isinstance(v, dict) and v.get("stars") and os.path.exists(f"{ROOT}/auditions/{k}.wav")}


def family(k):
    """Which approach a take on the auditions page belongs to. A whole approach is held out together when the judge is tested: it must predict the person on a kind of voice it has no rating for."""
    g, _, nm = k.partition("/")
    for pat, fam in (("control", "vocoder"), ("seed", "seed-vc"), ("diffsinger", "diffsinger"), ("soulx", "soulx"), ("ace-step", "ace-step")):
        if pat in nm: return fam
    return {"steering": "diffsinger", "reference": "real", "built-voice": "built"}.get(g, g)


def evidence(p):
    """One number for a file on an open scale (0 = a coin toss, +5 = surely real, -5 = surely built), so that two voices that both score 0 out of 100 can still be told apart."""
    p = np.clip(p, 1e-6, 1 - 1e-6); return float(np.mean(np.log(p / (1 - p))))


def _fx(path): return feats(path)[1]


def _ears(Zr, st, Za, ta, wa, Zq):
    """Stars straight from the person's ratings: a ridge from a take's typical measures to their 1-5, steadied by fixed points (real singers are 5, the hand-built voice 1.5)."""
    from sklearn.linear_model import Ridge
    m = Ridge(alpha=10.).fit(np.r_[Zr, Za], np.r_[st, ta], sample_weight=np.r_[np.ones(len(st)), wa]); return m if Zq is None else np.clip(m.predict(Zq), 1, 5)


def _corpus(a):
    X, q, w, m = a; j = Judge().fit(X[~m], q[~m], w[~m]); return j.told(X[m]), np.stack(j.far(X[m]), 1)


def _fold(a):
    X, y, w, ff, k = a; j = Judge().fit(X[ff != k], y[ff != k], w[ff != k]); return j.told(X[ff == k]), np.stack(j.far(X[ff == k]), 1)


def train(extra=()):
    from sklearn.metrics import roc_auc_score
    from sklearn.isotonic import IsotonicRegression
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); os.makedirs(f"{DATA}/synth/extra", exist_ok=True)
    for f in extra: open(f"{DATA}/synth/extra/{hashlib.sha1(open(f, 'rb').read()).hexdigest()[:8]}-{os.path.basename(f)}", "wb").write(open(f, "rb").read())
    refresh(); S = sets(); RT = ratings()
    class Here:  # the same calls, one after another in this process
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def map(self, fn, it, chunksize=1): return map(fn, it)
    with (ProcessPoolExecutor(JOBS) if JOBS > 1 else Here()) as ex:
        F = list(ex.map(_fx, [s[0] for s in S], chunksize=8)); X = np.concatenate(F); fi = np.concatenate([[i] * len(a) for i, a in enumerate(F)]); q = np.array([float(S[i][1]) for i in fi]); grp = [s[2] for s in S]; hard = np.array([not S[i][2].startswith("rated") for i in fi]); y = q[hard].astype(int); rw = np.array([S[i][2].startswith("real") for i in fi])
        # a rated take is often a copy of a file already here (a singer, an old render): it is held out together with its twin, or the test would be an open book
        R0 = X[rw]; mu = np.nanmean(R0, 0); sd = np.nanstd(R0, 0) + 1e-6; md = np.stack([np.nanmedian(np.clip((np.nan_to_num(a, nan=0.) - mu) / sd, -8, 8), 0) for a in F]); isr = [j for j, t in enumerate(S) if t[2].startswith("rated-")]
        for i in isr:
            d = np.abs(md - md[i]).mean(1); d[isr] = 9; j = int(d.argmin())
            if d[j] < .15: grp[i] = grp[j]
        # each file counts the same however long it is, so a pile of fresh renders cannot drown the old ones; a take the person rated counts five times
        w = np.concatenate([[(5 if S[i][0] in RT else 1) / len(a)] * len(a) for i, a in enumerate(F)]); w = w / w.mean()
        print(f"{sum(s[2].startswith('real') for s in S)} real recordings ({(y == 1).sum()} windows), {sum(s[2][:3] in ('syn', 'bad') for s in S)} built or bad ({(y == 0).sum()} windows), {len(isr)} takes rated by the person; {X.shape[1]} measures; measured in {time.time() - t0:.0f} s", flush=True)
        # held-out test: every group (a singer with both their takes, a body, a kind of bad signal, a rated take) is judged by a model that never heard it
        K = 5; ug = sorted(set(grp)); fold = {g: (i % K if g.startswith("real") else int(hashlib.sha1(g.encode()).hexdigest(), 16) % K) for i, g in enumerate(ug)}; ff = np.array([fold[grp[i]] for i in fi]); Pd = np.zeros(len(q)); D = np.zeros((len(q), 2))
        for k, (a, b) in enumerate(ex.map(_fold, [(X, q, w, ff, k) for k in range(K)])): Pd[ff == k] = a; D[ff == k] = b
        # the room test: each outside corpus of real singing is scored by a judge that was shown none of it
        corp = sorted(set(s[2].split("-")[1] for s in S if s[0].startswith(f"{REAL}/"))); cm = [np.array([S[i][0].startswith(f"{REAL}/{c}/") for i in fi]) for c in corp]; cres = list(ex.map(_corpus, [(X, q, w, m) for m in cm]))
    J = Judge().fit(X, q, w); J.oc = [float(v) for v in (*np.percentile(D[rw, 0], [50, 95]), *np.percentile(D[rw, 1], [50, 95]))]  # distances of singers the model had not heard set the scale
    u = np.maximum((D[:, 0] - J.oc[0]) / (J.oc[1] - J.oc[0]), (D[:, 1] - J.oc[2]) / (J.oc[3] - J.oc[2])); Pi = 1 / (1 + np.exp(2.5 * (u - 1.8))); P = Pd * Pi; nf = range(len(S))
    fs = np.array([100 * P[fi == i].mean() for i in nf]); fd = np.array([100 * Pd[fi == i].mean() for i in nf]); fn = np.array([100 * Pi[fi == i].mean() for i in nf]); fe = np.array([evidence(P[fi == i]) for i in nf])
    kind = np.array([s[2].split("-")[0] for s in S]); kind2 = np.array([s[2] for s in S]); rl = kind == "real"
    hf = kind != "rated"; cv = dict(auc_windows=float(roc_auc_score(y, P[hard])), auc_files=float(roc_auc_score(rl[hf], fs[hf])), real=[float(v) for v in np.percentile(fs[rl], [0, 10, 50, 90, 100])],
              synth=[float(v) for v in np.percentile(fs[kind == "syn"], [0, 50, 90, 100])], bad=[float(v) for v in np.percentile(fs[kind == "bad"], [0, 50, 100])] if (kind == "bad").any() else [],
              real_files={os.path.basename(S[i][0]): float(fs[i]) for i in nf if rl[i]}, unseen={k: [float(np.median(a[kind2 == k])) for a in (fs, fd, fn)] for k in sorted(set(kind2)) if k.startswith("bad")},
              best_built=[(os.path.relpath(S[i][0], ROOT), float(fs[i])) for i in np.argsort(-fs * (kind == "syn"))[:5]], n=[int(rl.sum()), int((kind == "syn").sum()), int((kind == "bad").sum())],
              rated={RT[S[i][0]][1]: [RT[S[i][0]][0], float(fe[i]), float(fs[i])] for i in nf if S[i][0] in RT})
    cv["corpus"] = {}
    for c, m, (a, b) in zip(corp, cm, cres):
        u_ = np.maximum((b[:, 0] - J.oc[0]) / (J.oc[1] - J.oc[0]), (b[:, 1] - J.oc[2]) / (J.oc[3] - J.oc[2])); pi = 1 / (1 + np.exp(2.5 * (u_ - 1.8))); fl = sorted(set(fi[m]))
        sc = [100 * float((a * pi)[fi[m] == i].mean()) for i in fl]; cv["corpus"][c] = [len(fl), float(np.median(sc)), float(np.min(sc)), float(np.mean(np.array(sc) >= cv["real"][1])), 100 * float(a.mean()), 100 * float(pi.mean())]
    # the ears: stars learnt straight from the person's ratings, tested two ways: on a whole approach it has no rating for, and on one new take of approaches it knows
    Zf = np.stack([np.median(J.z(a), 0) for a in F]); ri = [i for i in nf if S[i][0] in RT]; st = np.array([RT[S[i][0]][0] for i in ri]); fam = np.array([family(RT[S[i][0]][1]) for i in ri])
    gens = sorted(set(os.path.dirname(S[i][0]) for i in nf if "/synth/gen-" in S[i][0]), key=os.path.getmtime); bi = [i for i in nf if gens and S[i][0].startswith(gens[-1])][:40]; ai = [i for i in nf if rl[i]] + bi
    Za = Zf[ai]; ta = np.r_[np.full(len(ai) - len(bi), 5.), np.full(len(bi), 1.5)]; wa = np.r_[np.full(len(ai) - len(bi), .5), np.full(len(bi), .25)]; ea = np.zeros(len(ri)); et = np.zeros(len(ri))
    if len(ri) >= 12:
        for groups, out in ((fam, ea), (np.arange(len(ri)), et)):
            for g in sorted(set(groups)):
                te = groups == g; ok = np.array([np.abs(Zf[ri][te] - z).mean(1).min() > .15 for z in Za])  # a fixed point that is a copy of a held-out take is dropped
                out[te] = _ears(Zf[ri][~te], st[~te], Za[ok], ta[ok], wa[ok], Zf[ri][te])
        m = _ears(Zf[ri], st, Za, ta, wa, None); J.ears = (m.coef_.astype(float), float(m.intercept_)); from scipy.stats import spearmanr
        cv["ears"] = dict(n=len(ri), approach=float(spearmanr(st, ea)[0]), take=float(spearmanr(st, et)[0]), approach_err=float(np.abs(st - ea).mean()), take_err=float(np.abs(st - et).mean()),
                          families={f: [int((fam == f).sum()), float(st[fam == f].mean()), float(ea[fam == f].mean())] for f in sorted(set(fam))})
        for j, i in enumerate(ri): cv["rated"][RT[S[i][0]][1]] += [float(ea[j]), float(et[j])]
    # the 1-5 scale: where the person's stars fall on the evidence scale (each judged by a model that had not heard that take), held in order;
    # until they have rated many, a few fixed points fill in: a typical real singer is a 5, the least convincing real one in ten 4.5, a typical built render 1.5, a sawtooth 1
    pts = [(-14., 1., 1.), (float(np.median(fe[kind == "syn"])), 1.5, 1.), (float(np.percentile(fe[rl], 10)), 4.5, 1.), (float(np.median(fe[rl])), 5., 1.), (14., 5., 1.)] + [(v[1], v[0], 3.) for v in cv["rated"].values()]
    if (kind2 == "bad-saw").any(): pts.append((float(np.median(fe[kind2 == "bad-saw"])), 1., 1.))
    pts.sort(); iso = IsotonicRegression(y_min=1, y_max=5, out_of_bounds="clip").fit([a for a, _, _ in pts], [b for _, b, _ in pts], sample_weight=[c for _, _, c in pts]); xs = np.linspace(-14, 14, 57); pa = np.array(pts)
    # held in order, but never flat: a fifth of a straight line through the same points is mixed in, so two takes with different evidence never show the same stars
    J.cal = ([float(a) for a in xs], [float(a) for a in .8 * iso.predict(xs) + .2 * np.clip(np.polyval(np.polyfit(pa[:, 0], pa[:, 1], 1, w=np.sqrt(pa[:, 2])), xs), 1, 5)])
    J.cv = cv; J.names = names(); J.when = time.strftime("%Y-%m-%d %H:%M")
    # how well each measure alone tells real from built (0.5 = not at all, 1 = perfectly), for `why`
    Z = J.z(X); J.alone = np.array([max(a, 1 - a) for a in (roc_auc_score(y, Z[hard, j]) for j in range(Z.shape[1]))]); pickle.dump(J.__dict__, open(MODEL, "wb"))
    print(f"held out (singers and bodies the judge never heard): tells real from built in {cv['auc_windows']:.1%} of window pairs, {cv['auc_files']:.1%} of file pairs")
    print(f"  real singers score {cv['real'][0]:.0f} to {cv['real'][4]:.0f} (middle {cv['real'][2]:.0f}); built voice {cv['synth'][0]:.0f} to {cv['synth'][3]:.0f} (middle {cv['synth'][1]:.0f})" + (f"; say and sawtooth {cv['bad'][0]:.0f} to {cv['bad'][2]:.0f}" if cv["bad"] else ""))
    for k, (a, b, c_) in cv["unseen"].items(): print(f"  a kind of fake it was never shown ({k[4:]}): scores {a:.0f}  (discriminator alone {b:.0f}, inside the real range {c_:.0f})")
    print("  built files that fool it most: " + ", ".join(f"{os.path.basename(k)} {v:.0f}" for k, v in cv["best_built"]))
    low = sorted(cv["real_files"].items(), key=lambda a: a[1])[:3]; print("  lowest real: " + ", ".join(f"{k} {v:.0f}" for k, v in low))
    for k, v in cv["corpus"].items(): print(f"  real singing from another room ({k}, {v[0]} files), judged by a model shown none of it: middle {v[1]:.0f}, lowest {v[2]:.0f}, {v[3]:.0%} pass as real (not told from built {v[4]:.0f}, inside the real range {v[5]:.0f})")
    agree(J); print(f"saved {MODEL} ({time.time() - t0:.0f} s)")


def judge():
    if not os.path.exists(MODEL): sys.exit("no judge yet: run `research/voice/tools/judge.py train`")
    J = Judge(); J.__dict__.update(pickle.load(open(MODEL, "rb"))); return J


def score(J, path):
    t, X = feats(path); p = J.p(X); return 100 * float(p.mean()), t, p, X


def stars(J, p, X):
    """The judge's guess at the person's 1-5: from their own ratings once there are a dozen (the ears), else from how well the take fools the discriminator."""
    return float(np.clip(np.median(J.z(X), 0) @ J.ears[0] + J.ears[1], 1, 5)) if getattr(J, "ears", None) else float(np.interp(evidence(p), *J.cal))


def said(path, _c={}):
    """The person's stars for this file if they rated it (the file itself, or a byte-for-byte copy of a rated take), else None."""
    if not _c: _c[0] = ratings(); _c[1] = {hashlib.sha1(open(f, "rb").read()).hexdigest(): v for f, v in _c[0].items()}
    return (_c[0].get(os.path.abspath(path)) or _c[1].get(hashlib.sha1(open(path, "rb").read()).hexdigest()) or (None,))[0] if _c[0] else None


def agree(J):
    """How well the judge agrees with the person. Takes it trained on are represented by the verdict of a model that had not been given that take's whole approach."""
    from scipy.stats import spearmanr
    RT = ratings(); rows = []; c = J.cv
    if not RT: print("the person has not rated anything yet (auditions/ratings.json): the 1-5 scale is the judge's own guess"); return
    for f, (st, k) in sorted(RT.items()):
        old = c.get("rated", {}).get(k); held = old and old[0] == st and len(old) >= 5
        if held: m = old[3]
        else: X = feats(f)[1]; m = stars(J, J.p(X), X)
        rows.append((st, m, k, bool(held)))
    a = np.array([r[0] for r in rows]); e = np.array([r[1] for r in rows]); new = sum(not r[3] for r in rows); E = c.get("ears")
    if E:
        ok = "good enough to rank a new kind of voice" if E["approach"] >= .7 else "NOT good enough to rank a kind of voice the person has not rated yet: trust it only to sort the clearly bad from the rest"
        ok2 = "ranks new takes of approaches it knows usefully" if E["take"] >= .7 else "ranks new takes of approaches it knows only roughly"
        print(f"against the person's ears ({E['n']} ratings at training): a whole approach held out: rank agreement {E['approach']:+.2f}, off by {E['approach_err']:.1f} stars: {ok}.")
        print(f"  one take held out: rank agreement {E['take']:+.2f}, off by {E['take_err']:.1f} stars: {ok2}. (1 = the person's order exactly, 0 = no better than chance)")
        print("  by approach, held out (takes, the person's average, the judge's): " + "; ".join(f"{k} {v[0]}, {v[1]:.1f}, {v[2]:.1f}" for k, v in E["families"].items()))
    elif len(rows) >= 3 and a.std() > 0 and e.std() > 0: print(f"against the person's {len(rows)} ratings: rank agreement {spearmanr(a, e)[0]:+.2f} (too few ratings to train on them yet)")
    if new: print(f"  {new} takes rated since the judge was trained: run train to learn from them")
    for st, m, k, _ in sorted(rows, key=lambda r: -abs(r[0] - r[1]))[:4]:
        if abs(st - m) >= 1: print(f"  ! disagrees: {k}: the person {st:.0f}, the judge {m:.1f}" + (" (the judge is too kind)" if m > st else " (the judge is too harsh)"))
    # the real test: verdicts written down before the person rated the take
    fc = json.load(open(FORE)) if os.path.exists(FORE) else {}; fr = [(st, fc[k]["stars"], fc[k].get("history", [[0, fc[k]["stars"]]])[-1][1], k) for f, (st, k) in RT.items() if k in fc]
    if len(fr) >= 3 and np.std([r[0] for r in fr]) > 0:
        print(f"forecasts written down before the person rated the take: {len(fr)}. First verdicts: rank agreement {spearmanr([r[0] for r in fr], [r[1] for r in fr])[0]:+.2f}, off by {np.mean([abs(r[0] - r[1]) for r in fr]):.1f} stars."
              + f" Last verdict before the rating: {spearmanr([r[0] for r in fr], [r[2] for r in fr])[0]:+.2f}, off by {np.mean([abs(r[0] - r[2]) for r in fr]):.1f}.")
        for st, m, _, k in sorted(fr, key=lambda r: -abs(r[0] - r[1]))[:4]: print(f"  biggest forecast miss: {k}: forecast {m:.1f}, the person {st:.0f}")
        for n in sorted(set(k for v in fc.values() for k in v) - {"stars", "score", "evidence", "judge", "at", "history"}):
            pr = [(st, fc[k][n]) for f, (st, k) in RT.items() if k in fc and n in fc[k]]
            if len(pr) >= 3 and np.std([a for a, _ in pr]) > 0 and np.std([b for _, b in pr]) > 0: print(f"  outside judge {n}: rank agreement {spearmanr([a for a, _ in pr], [b for _, b in pr])[0]:+.2f} on {len(pr)}")


FORE = f"{ROOT}/research/voice/notes/judge-forecasts.json"


def auditions(J):
    """Score every take on the auditions page and print a table for the notes. The first verdict on a take the person has not rated yet is written down and never changed:
    when they rate it, that forecast (not a later, wiser model) is what the judge is held to."""
    fl = sorted(glob.glob(f"{ROOT}/auditions/*/*.wav")); RT = ratings(); E = ext(); fc = json.load(open(FORE)) if os.path.exists(FORE) else {}; rows = []
    for f in fl:
        k = os.path.relpath(f, f"{ROOT}/auditions")[:-4]; s, t, p, X = score(J, f); e = {n: fn(f) for n, (fn, _) in E.items()}
        if k not in fc and f not in RT: fc[k] = dict(stars=round(stars(J, p, X), 2), score=round(s, 1), evidence=round(evidence(p), 2), judge=J.when, at=time.strftime("%Y-%m-%d %H:%M"), **{n: round(v, 3) for n, v in e.items()})
        if k in fc and f not in RT and fc[k].get("history", [[fc[k]["judge"]]])[-1][0] != J.when: fc[k].setdefault("history", [[fc[k]["judge"], fc[k]["stars"]]]).append([J.when, round(stars(J, p, X), 2)])  # later verdicts of a retrained judge, kept beside the first
        for n, v in e.items():  # an outside judge installed later adds its forecast only while the take is still unrated
            if k in fc and n not in fc[k] and f not in RT: fc[k][n] = round(v, 3)
        rows.append((RT.get(f, (None,))[0], stars(J, p, X), s, 100 * J.told(X).mean(), 100 * J.inside(X).mean(), e, k))
    if os.path.isdir(os.path.dirname(FORE)): json.dump(fc, open(FORE, "w"), indent=1, sort_keys=True)
    rows.sort(key=lambda r: (-(r[0] or 0), -r[1])); en = list(E)
    print(f"judge trained {J.when}; {len(rows)} takes, {sum(r[0] is not None for r in rows)} rated\n\n| take | person | judge 1-5 | fools the judge 0-100 | not told from built | inside real range |" + "".join(f" {n} |" for n in en) + "\n|---|---|---|---|---|---|" + "---|" * len(en))
    for h, m, s, a, b, e, k in rows: print(f"| {k} | {'%.0f' % h if h else ''} | {m:.1f} | {s:.0f} | {a:.0f} | {b:.0f} |" + "".join(f" {e[n]:.2f} |" for n in en))
    if E: print("\nreal singers on the outside judges: " + "; ".join(f"{n} {c['real'][0]:.2f} to {c['real'][1]:.2f}" + (f" (agreement with the person {c['rho']:+.2f})" if c.get("rho") is not None else "") for n, (_, c) in E.items() if c))
    print(); agree(J)


# ---------- word endings: what kind of sound each instant is, taught by real singers whose every consonant was timed by hand ----------
CVER = 1; CMODEL = f"{ROOT}/models/judge/coda-v{CVER}.pkl"; KIND = ["sil", "vowel", "stop", "fric", "nasal", "glide", "h"]
ALIGNED = next(((m, r) for m in [f"{ROOT}/models/own/data/dl/gts_en_meta.json", *glob.glob(f"{ROOT}/TEMPORARY/*/dl/gts_en_meta.json"), *glob.glob(f"{ROOT}/TEMPORARY/*/*/gts_en_meta.json")]
                for r in [f"{ROOT}/models/own/data/gts", *glob.glob(f"{ROOT}/TEMPORARY/*/gts"), *glob.glob(f"{ROOT}/TEMPORARY/*/*/gts")] if os.path.exists(m) and os.path.isdir(f"{r}/English")), ("", ""))  # GTSinger English as fetched for research/voice/tools/own.py: read here, never written


def cfeat(A):
    ref = np.percentile(A["L"], 95); return np.c_[np.clip((A["M"] - ref) / 20, -4.5, .5), np.clip((A["L"] - ref) / 20, -4, .5), A["per"]].astype("f4")


def ckind(p):
    p = p.split("_")[0].rstrip("012"); return KIND.index(CON[p]["kind"]) if p in CON else 0 if p.startswith("<") or not p else 1


def _conv(h, W, b, dil):
    K = W.shape[2]; n = len(h); pad = dil * (K // 2); hp = np.pad(h, ((pad, pad), (0, 0))); return np.concatenate([hp[j * dil:j * dil + n] for j in range(K)], 1) @ W.transpose(2, 1, 0).reshape(K * W.shape[1], W.shape[0]) + b


def kinds(C, A):
    """For every 5 ms of a file: the chance that it is silence, a vowel, a stop (t d k), a hiss (s f), a hum (m n), a glide (l r w) or an h."""
    h = (cfeat(A) - C["mu"]) / C["sd"]
    for i, (W, b, dil) in enumerate(C["layers"]): h = _conv(h, W, b, dil); h = np.maximum(h, 0) if i < len(C["layers"]) - 1 else h
    h = h - h.max(1, keepdims=True); q = np.exp(h); return q / q.sum(1, keepdims=True)


def _path(LP, st, opt):
    """The best way through the sounds st, in order, for these frames (opt = may be left out): the first frame of each, -1 if left out; None if it cannot be done."""
    F = len(LP); S = len(st); opt = np.asarray(opt)
    if F < S - opt.sum() or F < 1: return None
    E = LP[:, st]; D = np.full((F, S), -1e18); B = np.zeros((F, S), int); D[0, 0] = E[0, 0]
    for f in range(1, F):
        c = np.stack([D[f - 1], np.r_[-1e18, D[f - 1, :-1]], np.r_[-1e18, -1e18, np.where(opt[1:-1], D[f - 1, :-2], -1e18)]]); B[f] = c.argmax(0); D[f] = c.max(0) + E[f]
    if D[-1, -1] < -1e17: return None
    s = S - 1; seg = np.full(S, -1)
    for f in range(F - 1, -1, -1): seg[s] = f; s -= B[f, s]
    return seg


def endings(K, syl, n):
    """Is the consonant that closes each word there? syl: one (word, kinds of the consonants before the vowel, [(consonant, kind)] after it, a frame inside the vowel, last syllable of
    the word?, the frame the syllable is written to end) per syllable. Between the vowel of a word's last syllable and the next word's vowel the sound must pass through the written
    consonants in order (a silence between the words is allowed); how many ms of the closing consonant's own kind of sound it passes through is the evidence.
    Returns (word, consonant, kind, ms found or None when it cannot be judged, a pause follows) for every word that ends in a consonant."""
    LP = np.log(K + 1e-6); out = []
    for i, (w, on, cod, a, last, e) in enumerate(syl):
        if not (last and cod): continue
        nx = syl[i + 1] if i + 1 < len(syl) else None; st = [1] + [k for _, k in cod] + [0] + ([*nx[1], 1] if nx else []); opt = [False] * len(st); opt[1 + len(cod)] = nx is not None; z = min(n, nx[3] + 1 if nx else e + 100); j = len(cod)
        seg = None if nx and nx[1] and nx[1][0] == cod[-1][1] and nx[3] - e < 60 else _path(LP[a:z], st, opt)  # the same kind of sound opens the next word straight away: the two cannot be told apart
        if seg is None: out.append((w, cod[-1][0], cod[-1][1], None, False)); continue
        after = lambda q: next((seg[r] for r in range(q + 1, len(st)) if seg[r] >= 0), z - a)
        out.append((w, cod[-1][0], cod[-1][1], float(5 * K[a + seg[j]:a + after(j), st[j]].sum()), bool(nx is None or (seg[j + 1] >= 0 and after(j + 1) - seg[j + 1] >= 20))))
    return out


def _aligned(per):
    meta = json.load(open(ALIGNED[0])); by = {}
    for it in meta:
        q = it["item_name"].split("#"); f = f"{ALIGNED[1]}/" + "/".join(q) + ".wav"
        if os.path.exists(f): by.setdefault(q[1], []).append((f, q[1], it))
    return [c for s_ in sorted(by) for c in by[s_][::max(1, len(by[s_]) // per)][:per]]


def _sylreal(it, n):
    """A timed real clip described the way a written line is: syllables, their consonants, a frame inside each vowel."""
    st = np.r_[0, np.cumsum(it["ph_durs"])]; ph = [q.split("_")[0] for q in it["ph"]]; w2 = np.array(it["ph2words"]); syl = []
    for w, t in enumerate(it["txt"]):
        ii = list(np.flatnonzero(w2 == w)); vow = [i for i in ii if ph[i][-1:].isdigit()]
        for q, v in enumerate(vow if t not in ("<SP>", "<AP>") else []):
            syl.append((t, [ckind(ph[i]) for i in range((vow[q - 1] + 1) if q else ii[0], v)], [(ph[i], ckind(ph[i])) for i in range(v + 1, ii[-1] + 1)] if q == len(vow) - 1 else [],
                        int(min(n - 1, round((st[v] + min(.4 * (st[v + 1] - st[v]), .15)) * FR))), q == len(vow) - 1, int(round(st[ii[-1] + 1] * FR))))
    return syl


def _fitc(D, seed=0):
    import torch
    from torch.nn import Sequential, Conv1d, ReLU, Dropout
    torch.set_num_threads(2); torch.manual_seed(seed); rng = np.random.default_rng(seed); sub = np.concatenate([d[0][::7] for d in D]); mu = sub.mean(0); sd = sub.std(0) + 1e-3; ya = np.concatenate([d[1] for d in D])
    w = torch.tensor((len(ya) / (len(KIND) * np.maximum(np.bincount(ya, minlength=len(KIND)), 1))) ** .5, dtype=torch.float32); T = 400; B = 24; steps = int(10 * len(ya) / (T * B))
    net = Sequential(Conv1d(sub.shape[1], 128, 5, padding=2), ReLU(), Dropout(.1), Conv1d(128, 128, 5, dilation=2, padding=4), ReLU(), Dropout(.1), Conv1d(128, 128, 5, dilation=4, padding=8), ReLU(), Conv1d(128, len(KIND), 1))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); X = [torch.from_numpy((d[0] - mu) / sd) for d in D if len(d[1]) > T]; Y = [torch.from_numpy(d[1].astype("int64")) for d in D if len(d[1]) > T]; lev = torch.from_numpy(1 / sd[:-1])
    for i in range(steps):
        for g in opt.param_groups: g["lr"] = 2e-3 * .5 * (1 + np.cos(np.pi * i / steps))
        xb = []; yb = []
        for j in rng.integers(0, len(X), B):
            a = int(rng.integers(0, len(Y[j]) - T)); x = X[j][a:a + T].clone(); x[:, :-1] += float(rng.normal() * .2) * lev; xb.append(x); yb.append(Y[j][a:a + T])  # the same clip a little louder or quieter
        loss = torch.nn.functional.cross_entropy(net(torch.stack(xb).permute(0, 2, 1)).permute(0, 2, 1).reshape(-1, len(KIND)), torch.stack(yb).reshape(-1), weight=w); opt.zero_grad(); loss.backward(); opt.step()
    return dict(mu=mu, sd=sd, layers=[(l.weight.detach().numpy().copy(), l.bias.detach().numpy().copy(), l.dilation[0]) for l in net if isinstance(l, Conv1d)])


def _checkc(C, D):
    """On clips of a singer the classifier never heard: how many ms of each closing consonant it finds when the consonant was sung, and when it was not (the same test run on
    words that end in their vowel, with a consonant written after them that nobody sang). The bar for 'there' is what 9 in 10 of the unsung ones stay under."""
    hit = {}; fa = {}; acc = []
    for X, lab, s_, it, A in D:
        K = kinds(C, A); n = len(lab); syl = _sylreal(it, n); acc.append((K.argmax(1), lab))
        for w, c, k, ms, pause in endings(K, syl, n):
            if ms is not None: hit.setdefault((KIND[k], "pause" if pause else "run"), []).append(ms)
        for k in (2, 3, 4, 5):
            for w, c, k_, ms, pause in endings(K, [(w, on, [("?", k)] if last and not cod else [], a, last, e) for w, on, cod, a, last, e in syl], n):
                if ms is not None: fa.setdefault((KIND[k], "pause" if pause else "run"), []).append(ms)
    pr = np.concatenate([a for a, _ in acc]); yy = np.concatenate([b for _, b in acc]); out = dict(frames=float(np.mean(pr == yy)), by={k: float(np.mean(pr[yy == i] == i)) for i, k in enumerate(KIND) if (yy == i).any()}, bar={}, found={}, false={}, n={})
    for k in sorted(hit):
        h = np.array(hit[k]); f = np.array(fa.get(k, [0.])); bar = max(15., float(np.percentile(f, 90))); out["bar"][k] = bar; out["found"][k] = float(np.mean(h >= bar)); out["false"][k] = float(np.mean(f >= bar)); out["n"][k] = (len(h), len(f))
    return out


def coda_train(per=200):
    """Teach the classifier on real singing with timed consonants, test it on a singer it never heard, then teach it on everyone. About six minutes, once."""
    t0 = time.time(); D = []
    for f, s_, it in _aligned(per):
        A = analyse(load(f)); n = len(A["L"]); st = np.r_[0, np.cumsum(it["ph_durs"])]; A = dict(M=A["M"].astype("f4"), L=A["L"].astype("f4"), per=A["per"].astype("f4"))
        D.append((cfeat(A), np.array([ckind(q) for q in it["ph"]])[np.clip(np.searchsorted(st, np.arange(n) / FR, "right") - 1, 0, len(it["ph"]) - 1)], s_, it, A))
    who = sorted({d[2] for d in D}); hold = who[len(who) // 2]; print(f"{len(D)} timed clips of {', '.join(who)}: {sum(len(d[1]) for d in D) / FR / 60:.0f} minutes, read in {time.time() - t0:.0f} s", flush=True)
    V = _checkc(_fitc([d for d in D if d[2] != hold]), [d for d in D if d[2] == hold][::2]); C = _fitc(D); C.update(check=V, hold=hold, clips=len(D), at=time.strftime("%Y-%m-%d %H:%M"))
    C["bar"] = {f"{k[0]} {k[1]}": v for k, v in V["bar"].items()}; C["ok"] = {f"{k[0]} {k[1]}": bool(V["found"][k] >= .3 and V["false"][k] <= .15) for k in V["bar"]}; C["check"] = {a: ({f"{k[0]} {k[1]}": v for k, v in b.items()} if a in ("bar", "found", "false", "n") else b) for a, b in V.items()}
    pickle.dump(C, open(CMODEL, "wb")); print(coda_says(C) + f"\nsaved {os.path.relpath(CMODEL, ROOT)} ({time.time() - t0:.0f} s)"); return C


def coda_says(C):
    V = C["check"]; name = dict(stop="stops (t d k p b g)", fric="hisses (s z f v th sh)", nasal="hums (m n ng)", glide="glides (l r)")
    return (f"word-ending detector (taught on {C['clips']} timed clips of real singers, {C['at']}), tested on a singer it never heard ({C['hold']}): names the kind of sound right in {V['frames']:.0%} of instants.\n" +
            "\n".join(f"  {name[k.split()[0]]} {'before a pause' if k.endswith('pause') else 'running into the next word'}: found {V['found'][k]:.0%} of {V['n'][k][0]} that were sung, and {V['false'][k]:.0%} of {V['n'][k][1]} that were not"
                      f" (bar {V['bar'][k]:.0f} ms): {('counted' if V['found'][k] >= .6 else 'counted, but a miss proves little: real singers swallow these or the detector misses them') if C['ok'][k] else 'cannot be told, left out of the count'}" for k in sorted(V["bar"]) if k.split()[0] in name)
            + "\n  So a word ending that is found is almost surely there; one that is not found may still be there. Read the count against the DiffSinger rows, which sing the same words.")


def coda_model():
    if os.path.exists(CMODEL): return pickle.load(open(CMODEL, "rb"))
    return coda_train() if os.path.exists(ALIGNED[0]) else None


# ---------- the scoreboard for the studio's own singing model ----------
PVER = 4; PKEEP = 3; TVER = 3; NOTES = f"{ROOT}/research/voice/notes/judge.md"; HIST = f"{ROOT}/research/voice/notes/judge-progress.json"; SWEEP = f"{HOME}/sweep"
GRID = dict(depth=(0, .3, .7), sharp=(1.5, 2.5), clarity=(1.5, 3), steps=(12, 48), life=(.5, 1.5))  # the own model's render settings, each moved alone away from its default; then the best of each together
HELP = r"""
import sys, json, os
os.environ.setdefault("HF_HUB_OFFLINE", "1"); sys.path.insert(0, sys.argv[1]); job = json.load(sys.stdin); out = dict(stt={}, phones={})
from phones import say, syllables
for w in job["words"]:
    try: out["phones"][w] = syllables(say(w))
    except Exception: out["phones"][w] = None
if job["stt"]:
    import soundfile as sf, numpy as np
    from scipy.signal import resample_poly
    from math import gcd
    from faster_whisper import WhisperModel
    m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)
    for f in job["stt"]:
        x, sr = sf.read(f, dtype="float32", always_2d=True); x = x.mean(1); g = gcd(16000, sr); x = resample_poly(x, 16000 // g, sr // g).astype("f4")
        seg, _ = m.transcribe(x, language="en", beam_size=5, condition_on_previous_text=False); out["stt"][f] = " ".join(t.text.strip() for t in seg)
json.dump(out, sys.stdout)
"""


def gate():
    """The person's computer comes first: wait while it is short of memory."""
    for _ in range(90):
        try: free = int(re.findall(r"(\d+)%", subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout)[-1])
        except Exception: return
        if free >= 30: return
        time.sleep(10)


def log(line):
    """One line in the studio's log for every checkpoint measured and every sweep run. Appended by the shell; the file is never rewritten."""
    f = f"{ROOT}/research/voice/LOG.md"
    if os.path.isdir(os.path.dirname(f)): subprocess.run(["sh", "-c", 'printf \'%s\\n\' "$1" >> "$2"', "sh", f"- {time.strftime('%m-%d %H:%M')} [measure] {line}", f])


def midi(n):
    m = re.fullmatch(r"([A-G])([#b]?)(\d)", n); return dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]] + 12 * int(m[3]) + 12


def line_of(score, sound):
    """The written line of one sound of a score: (bpm, the beat it starts on, [(word, [(start beat, beats, note)] per syllable)])."""
    bpm = 120.; cur = None
    for l in open(f"{ROOT}/scores/{score}.txt"):
        w = re.sub(r"(^|\s)#.*", "", l).split()
        if not w: continue
        if w[0] == "bpm": bpm = float(w[1])
        elif w[0] == "sound": cur = w[1]
        elif w[0].startswith("@") and cur == sound:
            t = 0.; words = []
            for tok in w[1:]:
                wd, _, rest = tok.partition(":")
                if wd == "_": t += float(rest); continue
                notes, _, beats = rest.partition(":"); syl = []
                for nn, bb in zip(notes.split("/"), beats.split(":")[0].split("/")): d = sum(float(v) for v in bb.split("~")); syl.append((t, d, midi(nn.split("~")[0]))); t += d
                words.append((wd.rstrip("!?").replace("/", ""), syl))
            return bpm, float(w[0][1:]), words
    return None


def written(path):
    """Which written line a render sings, and whether its place in the file is known: (score, sound, known). Checkpoint renders in models/own/renders sing the two lines of scores/first.txt
    after an unknown lead-in; takes named hook, soft, belt, alt or man sing that sound of scores/grid.txt with the first word on the written beat."""
    b = os.path.basename(path).lower()
    if "/own/renders/" in path: return ("first", "low" if b.endswith("-leo.wav") else "solo", False) if re.search(r"-(ana|leo)\.wav$", b) else None  # the checkpoint test lines; anything else kept there is measured for tone only
    tok = re.split(r"[^a-z0-9]+", b); return next((("grid", k, True) for k in ("soft", "belt", "alt", "man", "hook") if k in tok), None)


def harm(x, f0, sel):
    """Mud, measured: how far the harmonics of the voice stand above the gaps between them, 300 to 3000 Hz, in dB. Clear singing is high; a smeared or noisy voice is low."""
    sel = np.flatnonzero(sel)
    if len(sel) < 10: return None
    idx = sel[np.linspace(0, len(sel) - 1, min(len(sel), 300)).astype(int)]; xp = np.pad(x, (1024, 2048 + HOP)); S = 10 * np.log10(np.abs(np.fft.rfft(xp[idx[:, None] * HOP + np.arange(2048)] * np.hanning(2048), 8192)) ** 2 + 1e-12); bw = SR / 8192; out = []
    for i, k in enumerate(idx):
        f = f0[k]; b = lambda c, w: S[i, int((c - w) / bw):int((c + w) / bw) + 1]; h = np.arange(np.ceil(300 / f), np.floor(3000 / f))
        if len(h) >= 2: out.append(np.median([b(j * f, .15 * f).max() - np.median(b((j + .5) * f, .15 * f)) for j in h]))
    return float(np.median(out)) if out else None


def perf(path, line, ph, C):
    """What a singing teacher would mark on one take: tone always; and against the written line: pitch, timing, and whether each word is finished."""
    x = load(path); A = analyse(x); n = len(A["L"]); f0 = A["f0"]; voi = A["voi"]; M = np.maximum(A["M"], A["M"].max() - 70); P = 10 ** (M / 10); L = np.maximum(A["L"], A["L"].max() - 60)
    lvl = lambda lo, hi: 10 * np.log10(P[:, (CEN >= lo) & (CEN < hi)].sum(1) + 1e-12)
    low = lvl(100, 1000); loud = voi & (L > L.max() - 25); loud = loud if loud.sum() > 10 else L > L.max() - 25; md = lambda v: float(np.median(v))
    out = dict(air=md(lvl(4000, 14000)[loud] - low[loud]), presence=md(lvl(2000, 5000)[loud] - low[loud]), mud=md(lvl(150, 500)[loud] - lvl(1000, 4000)[loud]), definition=md(M[loud].std(1)), clear=harm(x, f0, voi & (L > L.max() - 20)), seconds=n / FR)
    if not line: return out
    bpm, at, words, known = line; b = 60 / bpm; syl = [(w, t * b, d * b, m) for w, sy in words for t, d, m in sy]; cents = 1200 * np.log2(np.maximum(f0, 1) / 440) + 6900; fr = lambda t: int(np.clip(round(t * FR), 0, n))
    # where the line sits in the file: slide it until the sung pitch fits the written notes best (near the written beat when that is known)
    cand = np.arange(0, max(.02, n / FR - syl[-1][1] - .2), .01); cand = cand[np.abs(cand - at * b) < .3] if known else cand
    fit = [sum((voi[fr(c + t):fr(c + t + d)] & (np.abs(cents[fr(c + t):fr(c + t + d)] - 100 * m) < 150)).sum() for _, t, d, m in syl) for c in cand]; tau = float(cand[int(np.argmax(fit))]); t0 = at * b if known else tau
    pe = []  # pitch: the middle of every note against the written note
    for _, t, d, m in syl:
        a, z = fr(tau + t + .2 * d), fr(tau + t + .8 * d); v = voi[a:z]; pe.append(float(np.median(cents[a:z][v]) - 100 * m) if v.sum() >= 3 else None)
    got = [abs(e) for e in pe if e is not None]; out.update(pitch=float(np.median(got)) if got else None, in_tune=float(np.mean([e <= 50 for e in got])) if got else 0., unsung=sum(e is None for e in pe), notes=len(pe), found=tau)
    if out["in_tune"] < .5 or out["pitch"] > 100:  # it does not sing these notes at this tempo (another key, another tempo, another arrangement): nothing can be said about its timing or its word endings
        for k in ("pitch", "in_tune", "unsung", "notes", "found"): out.pop(k)
        out["off"] = True; return out
    rise = np.r_[np.zeros(3), low[6:] - low[:-6], np.zeros(3)]; dev = []  # timing: where each vowel begins (the steepest rise of the body of the sound) against the beat
    for _, t, d, m in syl:
        a, z = fr(tau + t - .15), fr(tau + t + .15)
        if z - a > 4 and rise[a:z].max() >= 3: dev.append((a + int(np.argmax(rise[a:z]))) / FR - (t0 + t))
    if len(dev) >= 3: dev = np.array(dev); out.update(late=float(1000 * dev.mean()) if known else None, spread=float(1000 * dev.std()), onsets=len(dev))
    if C and ph:  # word endings: is the consonant that closes each word there?
        S2 = []
        for w, sy in words:
            pw = ph.get(w) or []
            for q, (t, d, m) in enumerate(sy):
                on = (pw[q][0] if len(pw) == len(sy) else pw[0][0] if q == 0 else []) if pw else []; cod = pw[-1][2] if pw and q == len(sy) - 1 else []
                S2.append((w, [ckind(c) for c in on], [(c, ckind(c)) for c in cod], fr(tau + t * b + min(.4 * d * b, .15)), q == len(sy) - 1, fr(tau + (t + d) * b)))
        E = [(w, c.lower(), ms, pause, f"{KIND[k]} {'pause' if pause else 'run'}") for w, c, k, ms, pause in endings(kinds(C, A), S2, n)]; Jd = [e for e in E if e[2] is not None and C["ok"].get(e[4])]
        out.update(ends=sum(e[2] >= C["bar"][e[4]] for e in Jd), ends_of=len(Jd), missing=[f"{e[0]} ({e[1]})" for e in Jd if e[2] < C["bar"][e[4]]], unjudged=[f"{e[0]} ({e[1]})" for e in E if e not in Jd],
                   endings=[[e[0], e[1], None if e[2] is None else round(e[2]), e[3]] for e in E])
    return out


def measure(items):
    """Measure takes, one after another: [(file, which written line it sings or None)] -> {file: numbers}. Each file is measured once and kept."""
    import difflib
    os.makedirs(CACHE, exist_ok=True); C = coda_model(); res = {}; todo = []
    for f, w in items:
        st = os.stat(f); cf = f"{CACHE}/prog-" + hashlib.sha1(f"{f}|{st.st_mtime_ns}|{st.st_size}|{VER}|{PVER if w else TVER}|{C['at'] if C else ''}|{w}".encode()).hexdigest()[:20] + ".json"
        if os.path.exists(cf): res[f] = json.load(open(cf))
        else: todo.append((f, w, cf))
    lines = {w[:2]: line_of(*w[:2]) for _, w, _ in todo if w}; job = dict(words=sorted({wd for l in lines.values() if l for wd, _ in l[2]}), stt=[f for f, w, _ in todo if w]); H = dict(stt={}, phones={})
    if job["stt"]:
        gate(); r = None
        try:
            r = subprocess.run(["nice", "-n", "10", f"{ROOT}/.venv/bin/python", "-c", HELP, f"{ROOT}/tools"], input=json.dumps(job), capture_output=True, text=True,
                               env={k: v for k, v in dict(os.environ, OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1").items() if k not in ("HF_HOME", "TORCH_HOME")}); H = json.loads(r.stdout[r.stdout.index("{"):])
        except Exception as e: print(f"(speech-to-text unavailable, words and word endings are left out: {e}: {r.stderr[-300:] if r else ''})", file=sys.stderr)
    cl = lambda t: re.sub(r"[^a-z ]", "", t.lower().replace("'", "")).split()
    for f, w, cf in todo:
        l = lines.get(w[:2]) if w else None; d = perf(f, (*l, w[2]) if l else None, H["phones"], C)
        if l: h = H["stt"].get(f); d.update(line=f"{w[0]}/{w[1]}" + (" (the words only: sung in another key, tempo or arrangement)" if d.get("off") else ""), want=" ".join(wd for wd, _ in l[2]), heard=h, words=difflib.SequenceMatcher(None, cl(" ".join(wd for wd, _ in l[2])), cl(h)).ratio() if h is not None else None)
        res[f] = d
        if not l or f in H["stt"]: json.dump(d, open(cf, "w"))
    return res


def _row(J, f, d, name, cat):
    s, t, p, X = score(J, f); m = re.search(r"step(\d+)", name) or re.search(r"(\d+)k-steps", name) or re.search(r"(\d+)-steps", name)
    return dict(name=name, cat=cat, line=d.get("line", ""), step=(int(m[1]) * (1000 if "k-steps" in m[0] else 1)) if m else None, t=os.path.getmtime(f), d=d, judge=round(stars(J, p, X), 2), fools=round(s, 1), person=said(f), pver=PVER, file=os.path.relpath(f, ROOT))


def _cells(r):
    d = r["d"]; pc = lambda v: "" if v is None else f"{v:.0%}"
    return [pc(d.get("words")), f"{d['ends']} of {d['ends_of']}" if d.get("ends_of") else "", "" if d.get("pitch") is None else f"{d['pitch']:.0f} cents, {d['in_tune']:.0%} in tune" + (f" ({d['unsung']} unsung)" if d.get("unsung") else ""),
            "" if d.get("spread") is None else (f"{d['late']:+.0f} ms, " if d.get("late") is not None else "") + f"±{d['spread']:.0f} ms", f"{d['air']:.0f}", f"{d['mud']:.0f}", "" if d.get("clear") is None else f"{d['clear']:.0f}",
            f"{r['judge']:.1f}", f"{r['fools']:.0f}", f"{r['person']:.0f}" if r.get("person") else ""]


def better(a, b, mw=.15, me=1.):
    """Is render b better than render a on the three things the person named? (yes or no, in words); None when one of them was not measured. Better means clearly more of the words heard
    (mw: 15 points for single renders, since the same checkpoint moves that much from one render to the next), at least me more word endings found, and harmonics at least 1 dB clearer of the gaps."""
    da, db = a["d"], b["d"]
    if None in (da.get("words"), db.get("words"), da.get("clear"), db.get("clear")) or not da.get("ends_of") or not db.get("ends_of"): return None
    c = [("words heard", da["words"], db["words"], mw, f"{da['words']:.0%} to {db['words']:.0%}"), ("word endings", da["ends"] / da["ends_of"], db["ends"] / db["ends_of"], me / max(da["ends_of"], db["ends_of"]) - 1e-9, f"{da['ends']:.3g} of {da['ends_of']:.3g} to {db['ends']:.3g} of {db['ends_of']:.3g}"),
         ("mud (harmonics over the gaps)", da["clear"], db["clear"], 1, f"{da['clear']:.0f} to {db['clear']:.0f} dB")]
    return all(n_ >= o + m for _, o, n_, m, _ in c), "; ".join(f"{k} {t} ({'better' if n_ >= o + m else 'worse' if n_ <= o - m else 'about the same'})" for k, o, n_, m, t in c)


def _notes(mark, txt):
    a = open(NOTES).read() if os.path.exists(NOTES) else ""
    if f"<!-- {mark} -->" not in a: a += f"\n<!-- {mark} -->\n<!-- /{mark} -->\n"
    i = a.index(f"<!-- {mark} -->"); j = a.index(f"<!-- /{mark} -->"); open(NOTES, "w").write(a[:i] + f"<!-- {mark} -->\n" + txt + "\n" + a[j:]); print(f"\n(written into {os.path.relpath(NOTES, ROOT)})")


TABLE = ["| take | sung at | steps | line | words heard | word endings | pitch | timing | air | low-mid | harmonics over gaps | judge 1-5 | fools 0-100 | person |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
READ = ("How to read it. Rows are in the order they were sung, line by line. steps is what the render's name says: the own model's two parts (the voice and the performance) count their steps separately, "
        "so go by the time. words heard: share of the written words a speech recogniser gets back. word endings: of the words that end in a consonant, how many have that consonant in the sound "
        "(a small classifier taught on real singers with hand-timed consonants; kinds of consonant it cannot find reliably in real singing are left out and listed as not judged; "
        "the DiffSinger rows sing the same words and show what a 4-star take scores). pitch: typical distance of a held note from the written one, and notes within 50 cents. "
        "timing: average lateness of vowels against the beat (only where the take's place on the grid is known) and their spread. air: level above 4 kHz against the body below 1 kHz, dB (lower = duller, 'too soft'). "
        "low-mid: 150-500 Hz against 1-4 kHz, dB. harmonics over gaps: how far the harmonics stand above the gaps between them, 300-3000 Hz, dB: THE MUD MEASURE (low = smeared or noisy). "
        "judge 1-5 is the estimate of the person's stars (rough: see the agreement lines); person is what they said. "
        "A render 'beats' another when it has at least 15 points more of the words, at least one more word ending and at least 1 dB more harmonics over gaps.")


def progress(J):
    """One row for every render of the own model. Only new files are measured; rows of files that were since replaced are kept in research/voice/notes/judge-progress.json."""
    own = sorted(glob.glob(f"{ROOT}/models/own/renders/*.wav")) + sorted(glob.glob(f"{ROOT}/auditions/own-model/*.wav")) + sorted(glob.glob(f"{ROOT}/sounds/grid-own/*.wav")); ref = sorted(glob.glob(f"{ROOT}/sounds/grid/*.wav"))
    real = sorted(glob.glob(f"{ROOT}/singers/*.wav")) + sorted(glob.glob(f"{REAL}/*/*.wav")); res = measure([(f, written(f)) for f in own + ref] + [(f, None) for f in real]); C = coda_model(); tag = None; lt = 0
    try: H = json.load(open(HIST))
    except (OSError, ValueError): H = {}
    try: lg = f"{ROOT}/models/own/logs/renders.log"; m = [re.match(r"(\S+) grid ", l) for l in open(lg).read().splitlines()[-12:]]; m = [q[1] for q in m if q]; tag = m[-1] if m else None; lt = os.path.getmtime(lg)  # which checkpoint sang the newest grid renders
    except OSError: pass
    new = []; refr = []
    for f in own + ref:
        b = os.path.basename(f)[:-4]; mt = os.path.getmtime(f); name = ("DiffSinger " + b.split("-")[0]) if f in ref else f"grid-own {b.split('-')[0]} ({tag if tag and abs(lt - mt) < 900 else time.strftime('%H:%M', time.localtime(mt))})" if "/sounds/grid-own/" in f else b
        key = os.path.relpath(f, ROOT) + "@" + hashlib.sha1(open(f, "rb").read()).hexdigest()[:8]; r = _row(J, f, res[f], name, "ref" if f in ref else "own")
        if f in ref: refr.append(r); continue
        new += [r] if key not in H else []; H[key] = r
    json.dump(H, open(HIST, "w"), indent=1, sort_keys=True); ownr = sorted([r for r in H.values() if r.get("pver", 0) >= PKEEP], key=lambda r: (not r["line"], r["line"], r["t"])); hm = lambda r: time.strftime("%m-%d %H:%M", time.localtime(r["t"])); refr.sort(key=lambda r: r["line"])
    rr = {k: np.percentile([res[f][k] for f in real if res[f].get(k) is not None], [5, 50, 95]) for k in ("air", "mud", "clear")}; head = []; wins = []
    behind = []
    for ln in sorted({r["line"] for r in ownr if r["line"]}):
        g = [r for r in ownr if r["line"] == ln and better(r, r) is not None]; g = [r for r in g if r["pver"] == g[-1]["pver"]]  # only renders measured the same way are compared
        if len(g) < 2: continue
        ok, txt = better(g[-2], g[-1]); rated = [r for r in g[:-1] if r.get("person")]; vr = better(rated[-1], g[-1]) if rated else None
        head.append(f"- {ln}: {g[-1]['name']} ({hm(g[-1])[-5:]}) against the render before it ({g[-2]['name']}, {hm(g[-2])[-5:]}{', which the person gave %.0f' % g[-2]['person'] if g[-2].get('person') else ''}): {txt}. " + ("**Beats it on all three.**" if ok else "Does not beat it on all three.")
                    + (f" Against the last one the person rated ({rated[-1]['name']}, {rated[-1]['person']:.0f} stars): {vr[1]}." if rated and rated[-1] is not g[-2] else ""))
        wins += [g[-1]] if ok and (vr is None or vr[0]) else []; behind += [f"{ln} ({g[-1]['name']} against {rated[-1]['name']}, which the person gave {rated[-1]['person']:.0f})"] if vr and not vr[0] else []
    top = ("**A RENDER BEATS THE ONE BEFORE IT on words, word endings and mud: " + "; ".join(f"{r['name']} ({r['line']}, sung {hm(r)[-5:]}, `{r['file']}`)" for r in wins) + ". That is a take for the person to hear.**") if wins else \
          "No render of the own model beats the one before it on words, word endings and mud together: nothing new for the person to hear yet."
    top += (" Not ahead on all three of a take the person has already rated on: " + "; ".join(behind) + ".") if behind else ""
    top += " (Each row is one render, and one render's words move by 15 points or more by chance: `judge.py sweep` sings the hook three times per setting and compares checkpoints on the averages.)"
    out = [f"## The own model, checkpoint by checkpoint (`judge.py progress`, {time.strftime('%Y-%m-%d %H:%M')})", "", top, "", *head, "", *TABLE]
    for r in ownr + refr: out.append("| " + " | ".join([r["name"] + (" †" if r["pver"] != PVER else ""), hm(r) if r["cat"] == "own" else "", str(r["step"] or ""), r["line"], *_cells(r)]) + " |")
    out.append(f"| real singers ({len(real)} recordings): 5th to 95th percentile (middle) | | | | | | | | " + " | ".join(f"{rr[k][0]:.0f} to {rr[k][2]:.0f} ({rr[k][1]:.0f})" for k in ("air", "mud", "clear")) + " | | | |")
    out += ["", READ + (" † the file has since been replaced and the row was measured with an earlier version of the word-ending count: it is kept for the record and left out of the comparisons." if any(r["pver"] != PVER for r in ownr) else ""), "",
            "The judge 1-5 column is not to be trusted on this model yet: the person has rated only two of its takes, and it gives the muddiest renders its highest marks. Go by words, word endings and mud.", "", coda_says(C) if C else "word endings are not measured: the classifier is missing and there is no timed singing to teach it on.", ""]
    for r in ownr + refr:
        d = r["d"]; twin = next((q["d"] for q in refr if q["line"] == r["line"]), None) if r["cat"] == "own" else None
        if d.get("heard") is None: continue
        out.append(f"- {r['name']}: heard \"{d['heard']}\" for \"{d['want']}\"" + (f"; unfinished: {', '.join(d['missing'])}" if d.get("missing") else "; every judged word ending found" if d.get("ends_of") else "") + (f"; not judged: {', '.join(d['unjudged'])}" if d.get("unjudged") else "")
                   + (f"; line found {d['found']:.2f} s into the file" if r["cat"] == "own" and d.get("found") is not None else "")
                   + (f"; against DiffSinger singing the same line: words {d['words']:.0%} against {twin['words']:.0%}, word endings {d.get('ends', 0)} against {twin.get('ends', 0)} of {twin.get('ends_of', 0)}, air {d['air'] - twin['air']:+.0f} dB, harmonics over gaps {d['clear'] - twin['clear']:+.0f} dB"
                      if twin and twin.get("words") is not None and d.get("clear") is not None and twin.get("clear") is not None else ""))
    txt = "\n".join(out); print(txt); _notes("progress", txt)
    one = lambda r: (f"{r['name']} ({r['line'] or 'no written line'}{', %d steps' % r['step'] if r['step'] else ''}): words {r['d']['words']:.0%}, word endings {r['d'].get('ends', '?')} of {r['d'].get('ends_of', '?')}, mud {r['d']['clear']:.0f} dB of harmonics over gaps, "
                     f"pitch {r['d']['pitch']:.0f} cents, timing {('%+.0f ms ' % r['d']['late']) if r['d'].get('late') is not None else ''}±{r['d'].get('spread', 0):.0f} ms, judge {r['judge']:.1f} of 5") if r["d"].get("words") is not None and r["d"].get("pitch") is not None and r["d"].get("clear") is not None else f"{r['name']}: not measured against a written line"
    if new: nn = sorted(new, key=lambda r: -r["t"]); log("own-model scoreboard (judge.py progress), new renders: " + "; ".join(one(r) for r in nn[:6]) + (f"; and {len(nn) - 6} older ones" if len(nn) > 6 else "") + ". " + top.replace("**", "") + " Table: research/voice/notes/judge.md")


def sweep(J, args):
    """Sing one sound of scores/grid.txt with the own model's current checkpoint over a small grid of its render settings, measure each, and say which settings are best.
    judge.py sweep [same] [SOUND] [KEY=V1,V2 ...] [seeds=N]   (hook, the grid in GRID and 3 seeds by default: one render's words move a lot with the seed, so every setting is sung N times
    and averaged). One render at a time through `research/voice/tools/own.py write`, at low priority; renders already made for this checkpoint are reused."""
    import shutil
    from scipy.stats import rankdata
    same = "same" in args; args = [a for a in args if a != "same"]  # `same`: the checkpoint copy of the last sweep again (nothing is sung twice), instead of the newest checkpoint
    sound = next((a for a in args if "=" not in a), "hook"); grid = {a.split("=")[0]: a.split("=")[1].split(",") for a in args if "=" in a}; ns = int(grid.pop("seeds", [3])[0]); grid = grid or {k: [f"{v:g}" for v in vs] for k, vs in GRID.items()}
    src = {k: f"{ROOT}/models/own/ckpt/{k}.pt" for k in ("acoustic", "pitch")}; os.makedirs(f"{SWEEP}/ck", exist_ok=True); w = ("grid", sound, True)
    if not os.path.exists(src["acoustic"]): sys.exit("the own model has no checkpoint yet (models/own/ckpt/acoustic.pt)")
    try: stamp = json.load(open(f"{SWEEP}/ck/stamp.json"))
    except (OSError, ValueError): stamp = {}
    if not (same and stamp) and (stamp.get("acoustic") != os.path.getmtime(src["acoustic"]) or not os.path.exists(f"{SWEEP}/ck/acoustic.pt")):  # a copy of the checkpoint as it is now: every setting is sung by the same model while training goes on
        stamp = {}
        for k, f in src.items():
            for _ in range(30):
                if not os.path.exists(f): break
                m = os.path.getmtime(f)
                if time.time() - m < 4: time.sleep(2); continue
                shutil.copyfile(f, f"{SWEEP}/ck/{k}.new")
                if os.path.getmtime(f) == m and os.path.getsize(f) == os.path.getsize(f"{SWEEP}/ck/{k}.new"): os.replace(f"{SWEEP}/ck/{k}.new", f"{SWEEP}/ck/{k}.pt"); stamp[k] = m; break
        try:
            import torch
            stamp["step"] = int(torch.load(f"{SWEEP}/ck/acoustic.pt", map_location="cpu", weights_only=False).get("step"))
        except Exception: stamp["step"] = None
        json.dump(stamp, open(f"{SWEEP}/ck/stamp.json", "w"))
    step = stamp.get("step"); ident = f"step{step}" if step is not None else time.strftime("at-%m%d-%H%M", time.localtime(stamp.get("acoustic", time.time()))); os.makedirs(f"{SWEEP}/{ident}", exist_ok=True); py = f"{ROOT}/models/own/.venv/bin/python"

    new = []  # what this run sang itself: only then does it go in the studio's log

    def render(st, seed):
        nm = " ".join(f"{k}={v}" for k, v in st.items()) or "default"; out = f"{SWEEP}/{ident}/{sound} {nm} seed{seed}.wav"; lines = []; on = False; took = False; ex = " ".join(f"{k}={v}" for k, v in {**st, "seed": seed}.items())
        if os.path.exists(out): return out
        for l in open(f"{ROOT}/scores/grid.txt"):
            q = re.sub(r"(^|\s)#.*", "", l).split()
            if not q: continue
            if q[0] in ("bpm", "key", "voice", "body"): lines.append(" ".join(q))
            elif q[0] == "sound": on = q[1] == sound; lines += [" ".join(q)] if on else []
            elif on and q[0] == "take": lines.append(" ".join(q) + (" " + ex if not took else "")); took = True
            elif on: lines += ([f"take body=ana {ex}"] if not took else []) + [" ".join(q)]; took = True
        open(f"{SWEEP}/score.txt", "w").write("\n".join(lines) + "\n"); gate(); env = {k: v for k, v in os.environ.items() if k not in ("HF_HOME", "TORCH_HOME")}
        env.update(OWN_ACOUSTIC="../../judge/sweep/ck/acoustic", OMP_NUM_THREADS="2", **({"OWN_PITCH": "../../judge/sweep/ck/pitch"} if os.path.exists(f"{SWEEP}/ck/pitch.pt") else {}))
        try: r = subprocess.run(["nice", "-n", "10", py if os.path.exists(py) else "python3", f"{ROOT}/research/voice/tools/own.py", "write", f"{SWEEP}/score.txt", "--out", "judge-sweep"], capture_output=True, text=True, env=env, timeout=900, cwd=ROOT); err = (r.stderr or r.stdout)[-300:] if r.returncode else ""
        except subprocess.TimeoutExpired: err = "took more than 15 minutes"
        got = f"{ROOT}/sounds/judge-sweep/{sound}-v1-1.wav"
        if err or not os.path.exists(got): print(f"  {nm}, seed {seed}: the render failed: {err}", file=sys.stderr, flush=True); return None
        shutil.move(got, out); new.append(out); print(f"  sung: {nm}, seed {seed}", file=sys.stderr, flush=True); return out

    def one(nm, fs):
        """The average of one setting over its seeds, shaped like a row of the progress table."""
        res = measure([(f, w) for f in fs]); rs = [_row(J, f, res[f], nm, "sweep") for f in fs]; mean = lambda v: float(np.mean([q for q in v if q is not None])) if any(q is not None for q in v) else None
        d = {k: mean([r["d"].get(k) for r in rs]) for k in ("words", "ends", "ends_of", "pitch", "in_tune", "late", "spread", "air", "mud", "clear")}; ws = [r["d"]["words"] for r in rs if r["d"].get("words") is not None]
        return dict(name=nm, d=d, judge=mean([r["judge"] for r in rs]), fools=mean([r["fools"] for r in rs]), file=max(rs, key=lambda r: r["d"].get("words") or 0)["file"], span=(min(ws), max(ws)) if ws else None, n=len(rs))

    def cells(r, span=True):
        d = r["d"]; g = lambda k, f: "" if d.get(k) is None else f % d[k]
        return [g("words", "%.0f%%").replace("%%", "%") if d.get("words") is None else f"{d['words']:.0%}" + (f" ({r['span'][0]:.0%} to {r['span'][1]:.0%})" if span and r.get("span") and r["n"] > 1 else ""), f"{d['ends']:.3g} of {d['ends_of']:.3g}" if d.get("ends_of") else "",
                "" if d.get("pitch") is None else f"{d['pitch']:.0f} cents, {d['in_tune']:.0%} in tune", "" if d.get("spread") is None else (f"{d['late']:+.0f} ms, " if d.get("late") is not None else "") + f"±{d['spread']:.0f} ms",
                g("air", "%.0f"), g("mud", "%.0f"), g("clear", "%.0f"), f"{r['judge']:.1f}", f"{r['fools']:.0f}"]

    def table(R):
        K3 = np.array([[R[n_]["d"].get("words") or 0, R[n_]["d"]["ends"] / R[n_]["d"]["ends_of"] if R[n_]["d"].get("ends_of") else 0, R[n_]["d"].get("clear") or 0] for n_ in R]); rk = sum(rankdata(-np.round(K3[:, j], 3)) for j in range(3))
        return sorted(zip(rk, R), key=lambda q: (q[0], -R[q[1]]["judge"]))

    sung = {" ".join(f"{k}={v}" for k, v in st.items()) or "default": [f for f in (render(st, k) for k in range(1, ns + 1)) if f] for st in [{}] + [{k: v} for k, vs in grid.items() for v in vs]}
    measure([(f, w) for fs in sung.values() for f in fs]); R = {nm: one(nm, fs) for nm, fs in sung.items() if fs}  # all the new renders are heard in one go, then averaged per setting
    if "default" not in R: shutil.rmtree(f"{ROOT}/sounds/judge-sweep", ignore_errors=True); sys.exit("the own model could not sing the line with its default settings: nothing to compare")
    order = table(R); rank = {n_: r for r, n_ in order}; best = {}
    for k, vs in grid.items():  # the best value of each setting on its own; together they are one more setting to sing
        c = min([f"{k}={v}" for v in vs if f"{k}={v}" in rank], key=lambda n_: rank[n_], default=None)
        if c and rank[c] < rank["default"]: best[k] = c.split("=")[1]
    if len(best) >= 2:
        fs = [f for f in (render(best, k) for k in range(1, ns + 1)) if f]; nm = " ".join(f"{k}={v}" for k, v in best.items())
        if fs: R[nm] = one(nm, fs); order = table(R)
    shutil.rmtree(f"{ROOT}/sounds/judge-sweep", ignore_errors=True); ref = f"{ROOT}/sounds/grid/{sound}-v1-1.wav"; last = sorted([f for f in glob.glob(f"{ROOT}/auditions/own-model/*.wav") if written(f) == w and said(f)], key=os.path.getmtime)[-1:]; top = R[order[0][1]]
    SH = f"{ROOT}/research/voice/notes/judge-sweeps.json"
    try: hist = json.load(open(SH))
    except (OSError, ValueError): hist = {}
    prev = max([h for k, h in hist.items() if h["sound"] == sound and h["ident"] != ident], key=lambda h: h["t"], default=None)
    hist[f"{ident}/{sound}"] = dict(ident=ident, sound=sound, t=time.time(), at=time.strftime("%Y-%m-%d %H:%M"), seeds=ns, best=top["name"], rows={n_: dict(d=r["d"], judge=r["judge"], fools=r["fools"], span=r["span"], file=r["file"]) for n_, r in R.items()})
    json.dump(hist, open(SH, "w"), indent=1, sort_keys=True); vs = ""
    if prev:
        v1 = better(prev["rows"]["default"], R["default"], .1, .5); v2 = better(prev["rows"][prev["best"]], top, .1, .5)
        vs = (f"**Against the checkpoint swept before it ({prev['ident']}, {prev['at'][-5:]}), default settings: {v1[1]}. " + ("THIS CHECKPOINT BEATS THE LAST ONE ON ALL THREE: a take for the person to hear.**" if v1[0] else "Does not beat it on all three.**")
              + f" Best setting against its best setting (`{prev['best']}`): {v2[1]}." + (" **Beats it on all three.**" if v2[0] and not v1[0] else ""))
    out = [f"## Render settings of the own model's current checkpoint (`judge.py sweep`, {time.strftime('%Y-%m-%d %H:%M')})", "", *([vs, ""] if vs else ["This is the first checkpoint swept: the next sweep is compared with it.", ""]),
           f"Checkpoint: {'step %d' % step if step is not None else ident} of `models/own/ckpt/acoustic.pt` (a copy taken at {time.strftime('%H:%M', time.localtime(stamp.get('acoustic', 0)))}). Line: `{sound}` of `scores/grid.txt`, each setting sung with {ns} seeds and averaged "
           f"(words heard also shows the lowest and highest seed). Each setting was moved alone away from the model's default" + (", then the best of each were sung together" if len(best) >= 2 else "")
           + ". Best first: ordered by the sum of ranks on words heard, word endings and harmonics over gaps (mud).", "",
           "| setting | words heard | word endings | pitch | timing | air | low-mid | harmonics over gaps | judge 1-5 | fools 0-100 | rank sum |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rk, n_ in order: out.append("| " + " | ".join([f"`{n_}`", *cells(R[n_]), f"{rk:.1f}"]) + " |")
    X = {f: one("DiffSinger, the same line (the 4-star bar)" if f == ref else f"the last take of the own model the person rated ({os.path.basename(f)[:-4]}: {said(f):.0f} stars)", [f]) for f in [ref, *last] if os.path.exists(f)}
    for f in X: out.append("| " + " | ".join([X[f]["name"], *cells(X[f], False), ""]) + " |")
    v = better(R["default"], top, .1, .5) if top["name"] != "default" else None
    out += ["", f"Best setting: `{top['name']}` (its best-understood render: `{top['file']}`)." + (f" Against the default: {v[1]}." if v else " No setting beats the default on the sum of the three." if top["name"] == "default" else "")]
    for f in last:
        v = better(X[f], top, .1, .5)
        if v: out.append(f"Against the last take the person rated on this line: {v[1]}. " + ("**Beats it on all three: this render is worth their ears.**" if v[0] else "Does not beat it on all three: not worth their ears yet."))
    out += ["", f"Read it with care: {ns} seeds per setting. The same checkpoint and settings give 'words heard' anywhere in the range shown, so a difference smaller than that range between two settings is chance; "
            "trust a setting only when it wins by more, or wins again on the next checkpoint. On these averages 'better' means at least 10 points more of the words, half a word ending more, 1 dB more harmonics over gaps. How the columns are measured is under the progress table."]
    txt = "\n".join(out); print(txt); _notes("sweep", txt); d = top["d"]; dd = R["default"]["d"]
    for old in sorted([q for q in glob.glob(f"{SWEEP}/*/") if os.path.basename(q.rstrip("/")) != "ck"], key=os.path.getmtime)[:-2]: shutil.rmtree(old, ignore_errors=True)  # the renders of the last two sweeps are kept to listen to; older ones go
    if new: log(f"sweep of the own model's render settings (judge.py sweep), checkpoint {'step %d' % step if step is not None else ident}, {sound} of scores/grid.txt, {len(R)} settings x {ns} seeds: best `{top['name']}`: words {d['words']:.0%}, word endings {d['ends']:.3g} of {d['ends_of']:.3g}, "
        f"mud {d['clear']:.0f} dB of harmonics over gaps, pitch {d['pitch']:.0f} cents, timing {('%+.0f ' % d['late']) if d.get('late') is not None else ''}±{d.get('spread') or 0:.0f} ms, judge {top['judge']:.1f} of 5; default: words {dd['words']:.0%}, "
        f"word endings {dd['ends']:.3g} of {dd['ends_of']:.3g}, mud {dd['clear']:.0f} dB. " + (vs.replace("**", "") + " " if vs else "") + "Table: research/voice/notes/judge.md")


def short(path):
    i = sf.info(path); return i.frames / i.samplerate < WIN / FR


# ---------- outside judges: pretrained models, used only if their weights are already on disk ----------
EXT = {}  # name -> (function(path) -> number, (real low, real high), higher_is_human) ; filled by ext() below


def ext():
    """Load whichever pretrained judges are installed. Each is optional and failure is silent: the discriminator never depends on them."""
    if EXT or os.environ.get("JUDGE_NO_EXT"): return EXT
    cal = json.load(open(f"{HOME}/ext.json")) if os.path.exists(f"{HOME}/ext.json") else {}
    for nm, mk in EXTERNAL.items():
        if nm not in cal and not os.environ.get("JUDGE_CALIBRATING"): continue
        try: EXT[nm] = (mk(), cal.get(nm))
        except Exception as e:
            if os.environ.get("JUDGE_DEBUG"): print(f"({nm} unavailable: {type(e).__name__}: {e})", file=sys.stderr)
    return EXT


EXTERNAL = {}


def show(J, files, rank=False):
    E = ext(); rows = []; t0 = time.time()
    for f in files:
        try: s, t, p, X = score(J, f)
        except Exception as e: print(f"{f}: cannot read ({e})", file=sys.stderr); continue
        m = stars(J, p, X); h = said(f); rows.append((h if h else m, s, f, {k: fn(f) for k, (fn, _) in E.items()}, 100 * J.told(X).mean(), 100 * J.inside(X).mean(), m, h))
    dt = (time.time() - t0) / max(1, len(rows))
    if rank: rows.sort(key=lambda r: (-r[0], -r[1]))
    c = J.cv; print(f"stars: 1 a robot to 5 a person, the scale the person rates on. score: fools the judge, 0-100 (real singers it never heard: {c['real'][1]:.0f} to {c['real'][4]:.0f}, middle {c['real'][2]:.0f}; built voice when trained {J.when}: middle {c['synth'][1]:.0f}, best {c['synth'][3]:.0f})")
    print("stars  score  not told from built  inside real range  file")
    for st, s, f, e, a, b, m, h in rows:
        v = "passes for a real singer" if s >= c["real"][1] else "close: some windows pass" if s >= 30 else "told apart easily" if s >= 5 else "told apart at once"
        print(f"{st:4.1f}{'*' if h else ' '} {s:5.1f}  {a:10.0f}  {b:18.0f}         {os.path.relpath(f)}  " + (f"the person said {h:.0f} (the judge alone: {m:.1f}, {v})" if h else v) + ("  (under 1.5 s: too short to judge well)" if short(f) else "")
              + "".join(f"  | {k} {val:.2f} (real {E[k][1]['real'][0]:.2f} to {E[k][1]['real'][1]:.2f})" for k, val in e.items() if E[k][1]))
    if any(r[7] for r in rows): print("* rated by the person: their stars stand, whatever the judge thinks")
    agree(J)
    if rows: print(f"{dt:.2f} s a file")


def why(J, path):
    s, t, p, X = score(J, path); Z = J.z(X); zm = np.median(Z, 0); nm = J.names; grp = sorted(set(g for g, _ in nm)); c = J.cv
    print(f"{os.path.relpath(path)}: fools the judge {s:.1f} / 100 (real singers {c['real'][1]:.0f} to {c['real'][4]:.0f}); not told from built {100 * J.told(X).mean():.0f}, inside the real range {100 * J.inside(X).mean():.0f}; on the person's scale {stars(J, p, X):.1f} of 5" + (f" (the person said {said(path):.0f})" if said(path) else ""))
    o = np.argsort(p); print("most built-sounding seconds: " + ", ".join(f"{t[i]:.1f}-{t[i] + WIN / FR:.1f} s ({100 * p[i]:.0f})" for i in o[:3]) + (f"; most real: {t[o[-1]]:.1f}-{t[o[-1]] + WIN / FR:.1f} s ({100 * p[o[-1]]:.0f})" if len(o) > 3 else ""))
    # each kind of measure: how much of it lies outside what any real singer does, and how hard the judge leans on it
    con = J.lr.coef_[0] * zm; out = (np.where(np.isnan(X), J.med, X) < J.q[0]) | (np.where(np.isnan(X), J.med, X) > J.q[4]); rows = []
    for g in grp:
        m = np.array([a == g for a, _ in nm]); rows.append((con[m].sum(), g, out[:, m].mean(), np.abs(zm[m]).mean(), J.alone[m].max()))
    print("\nwhat kind of thing gives it away (worst first):\n  pull   kind                  outside real range   typical distance   best single measure alone")
    for cs, g, of, az, al in sorted(rows): print(f"  {cs:+6.1f} {g:22s}{of:8.0%}            {az:5.1f} spreads       tells real from built {al:.0%}")
    print("  (pull: below 0 pushes the verdict to 'built'. outside: share of these measures beyond what 98% of real singing does. spread: one standard deviation among real singers)")
    # single measures: far outside the real range AND good at telling the two apart on their own
    sev = np.abs(zm) * (J.alone - .5) * 2; print("\nthe measures furthest from every real singer:")
    for j in np.argsort(-sev)[:14]:
        v = np.nanmedian(X[:, j]) if not np.all(np.isnan(X[:, j])) else float("nan")
        print(f"  {'too much' if zm[j] > 0 else 'too little'}: {nm[j][1]}  [{nm[j][0]}]  here {v:.2f}, real {J.q[1, j]:.2f} to {J.q[3, j]:.2f} (middle {J.q[2, j]:.2f}); {abs(zm[j]):.1f} spreads off, alone tells {J.alone[j]:.0%}")
    # the picture by band and by rate
    T = zm[:NM].reshape(NG, 8).mean(1); Mv = zm[NM:2 * NM].reshape(NG, 8).mean(1); Qk = zm[2 * NM:3 * NM].reshape(NG, 8).mean(1); B = zm[3 * NM:3 * NM + NG * len(RB)].reshape(NG, len(RB)); k0 = 3 * NM + NG * len(RB)
    word = lambda z: "far too little" if z < -3 else "too little" if z < -1.5 else "far too much" if z > 3 else "too much" if z > 1.5 else "like real"
    print("\nby band (distance from real singers in spreads; - is too little, + too much):\n  band              level  movement  quick change   noisiness  noise change")
    for g in range(NG):
        fl = zm[k0 + 2 * len(RB) + 80 + g]; fs_ = zm[k0 + 2 * len(RB) + 80 + NG + g]; print(f"  {GB[g]:16s} {T[g]:+5.1f}   {Mv[g]:+5.1f}     {Qk[g]:+5.1f}         {fl:+5.1f}      {fs_:+5.1f}")
    print("\nby rate of movement (how much the sound moves at each speed, against real singers):\n  rate" + " " * 22 + "loudness   pitch   bands low to high")
    for r in range(len(RB)): print(f"  {RB[r]:26s}{zm[k0 + r]:+5.1f}    {zm[k0 + len(RB) + r]:+5.1f}   " + " ".join(f"{B[g, r]:+5.1f}" for g in range(NG)))
    lo = [(B[:, r].mean() + zm[k0 + r]) / 2 for r in range(len(RB))]; print("  in words: " + ("; ".join(f"{RB[r]}: {word(lo[r])}" for r in range(len(RB)) if word(lo[r]) != "like real") or "movement at every rate is within what real singers do"))


def calibrate(J):
    """One honest table: held-out real singers, the built voice old and new, bad signals, and real voices from outside the training recordings."""
    S = sets(); g = lambda pat: sorted(glob.glob(pat)); c = J.cv
    print(f"judge trained {J.when} on {c['n'][0]} real, {c['n'][1]} built, {c['n'][2]} bad files. Held-out: {c['auc_windows']:.1%} of window pairs told apart.")
    print(f"real singers, each judged by a model that never heard them: {c['real'][0]:.0f} to {c['real'][4]:.0f}, middle {c['real'][2]:.0f}, nine in ten above {c['real'][1]:.0f}")
    for title, fl in (("built voice now (sounds/first)", g(f"{ROOT}/sounds/first/*.wav")), ("built voice, older versions", g(f"{DATA}/synth/old/*.wav")), ("say and sawtooth", g(f"{DATA}/bad/*.wav")),
                      ("real voices from other recordings (never trained on: the test of whether it learned 'human' or 'this microphone')", g(f"{ROOT}/people/*.wav") + g(f"{ROOT}/cast/*.wav") + g(f"{ROOT}/sounds/dream/*.wav"))):
        if fl: print(f"\n{title}:"); [print(f"  {score(J, f)[0]:5.1f}  {os.path.relpath(f)}") for f in fl]


def setup():
    os.makedirs(HOME, exist_ok=True)
    if not os.path.exists(PY): subprocess.check_call(["uv", "venv", f"{HOME}/.venv", "--python", "3.11"])
    subprocess.check_call(["uv", "pip", "install", "--python", PY, "torch", "torchaudio", "transformers", "soundfile", "librosa", "scipy", "numpy", "scikit-learn", "huggingface_hub"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: sys.exit(__doc__.split("\n")[1])
    if a[0] == "setup": setup()
    elif a[0] == "train": train(a[1:])
    elif a[0] == "why": [why(judge(), f) for f in a[1:]]
    elif a[0] == "calibrate": calibrate(judge())
    elif a[0] == "auditions": auditions(judge())
    elif a[0] == "progress": progress(judge())
    elif a[0] == "sweep": sweep(judge(), a[1:])
    elif a[0] == "codas": coda_train(int(a[1]) if len(a) > 1 else 200)
    elif a[0] == "rank": show(judge(), a[1:], rank=True)
    else: show(judge(), a)
