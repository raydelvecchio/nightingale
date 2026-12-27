"""The judge: can a machine tell this voice from a real singer? A discriminator trained on the real singers in singers/ against every version of the built voice.
judge.py FILE.wav [...] | rank FILES | why FILE | train [EXTRA_SYNTH.wav ...] | calibrate | setup
The score is "fools the judge": 100 x the chance, averaged over 1.5 s windows, that the judge takes the voice for one of the real singers. Real singers it never heard score high; a built voice scores near 0 until it is good.
`train` renders fresh phrases with the current vocal.py and keeps every older render, so as the built voice improves the judge gets harder, never easier.
`why` says what gives a file away: which kinds of measure, which bands and movement rates, and which seconds. Pretrained outside judges (see EXT) are printed alongside when their weights are on disk.
Lives in its own environment (models/judge/.venv: torch, scikit-learn); `setup` builds it. Nothing is downloaded while judging."""
import glob, hashlib, json, os, pickle, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = f"{ROOT}/models/judge"; PY = f"{HOME}/.venv/bin/python"
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{HOME}/.venv") and not (len(sys.argv) > 1 and sys.argv[1] == "setup"):
    os.execv(PY, [PY, os.path.abspath(__file__), *sys.argv[1:]])
os.environ.setdefault("HF_HOME", f"{HOME}/hf"); os.environ.setdefault("TORCH_HOME", f"{HOME}/torch")
if not os.environ.get("JUDGE_ONLINE"): os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np, soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt
from math import gcd

VER = 3  # change when the features change: old caches and models are ignored
SR = 32000; HOP = 160; FR = SR / HOP; NFFT = 1024; NM = 64; WIN = 300; STEP = 150  # 5 ms frames, 1.5 s windows every 0.75 s
RATES = [.7, 2, 4, 6, 8, 12, 18, 30, 50, 100]  # Hz: edges of the movement-rate bins
NG = 8  # bands grouped in eights for movement and noisiness
MODEL = f"{HOME}/disc-v{VER}.pkl"; CACHE = f"{HOME}/cache"; DATA = f"{HOME}/data"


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
    return n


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
    return np.concatenate([a.mean(0), a.std(0), d.mean(0), _mod(G).ravel(), _mod(L[:, None])[0], pm, ca.mean(0), ca.std(0), d1.std(0), d2.std(0), fl.mean(0), fl.std(0), pp, [np.log(1 - per.mean() + 1e-4), per.std()], ls, ps])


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
    def fit(self, X, y, w=None):
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import HistGradientBoostingClassifier
        R = X[y == 1]; self.med = np.nanmedian(R, 0); self.mu = np.nanmean(R, 0); self.sd = np.nanstd(R, 0) + 1e-6
        self.q = np.nanpercentile(R, [1, 5, 50, 95, 99], 0); Z = self.z(X)
        # the space real singers move in: the directions that hold 90% of how they differ from each other, and how much is left outside it
        Zr = Z[y == 1]; self.m = Zr.mean(0); _, sv, Vt = np.linalg.svd(Zr - self.m, full_matrices=False); var = sv ** 2 / len(Zr); k = int(np.searchsorted(np.cumsum(var) / var.sum(), .9)) + 1
        self.V = Vt[:k]; self.var = var[:k]; self.rv = var[k:].sum(); cw = np.where(y == 1, .5 / (y == 1).mean(), .5 / (y == 0).mean()) * (1 if w is None else w)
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


def sets(extra=()):
    """Every training file as (path, real?, group). Groups are what gets held out together: one singer, one body, one file."""
    out = [(f, 1, "real-" + re.sub(r"v$", "", os.path.basename(f)[:-4])) for f in sorted(glob.glob(f"{ROOT}/singers/*.wav"))]
    for d in sorted(glob.glob(f"{DATA}/synth/*/")):
        meta = json.load(open(d + "meta.json")) if os.path.exists(d + "meta.json") else {}
        out += [(f, 0, "syn-" + meta.get(os.path.basename(f), {}).get("body", os.path.basename(d[:-1]) + os.path.basename(f))) for f in sorted(glob.glob(d + "*.wav"))]
    out += [(f, 0, "bad-" + os.path.basename(f).split("-")[0]) for f in sorted(glob.glob(f"{DATA}/bad/*.wav"))]
    return out + [(f, 0, "syn-extra") for f in extra]


GEN = r'''
import sys, os, json
sys.path.insert(0, sys.argv[1])
import numpy as np, soundfile as sf
import vocal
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


def refresh(n=260):
    """Add the newest built voice to the pile: fresh phrases from the current vocal.py (once per version of it) and a copy of every set a score has written. Old ones stay."""
    h = hashlib.sha1(b"".join(open(f"{ROOT}/tools/{f}", "rb").read() for f in ("vocal.py", "throat.py", "phones.py") if os.path.exists(f"{ROOT}/tools/{f}"))).hexdigest()[:10]; d = f"{DATA}/synth/gen-{h}"
    if not os.path.exists(d + "/meta.json") and os.path.exists(f"{ROOT}/tools/vocal.py"):
        print(f"rendering {n} fresh phrases with the current vocal.py ...", flush=True); py = f"{ROOT}/.venv/bin/python"
        r = subprocess.run([py if os.path.exists(py) else sys.executable, "-c", GEN, f"{ROOT}/tools", d, str(n), str(int(h[:6], 16))], capture_output=True, text=True)
        if r.returncode: print("could not render: " + r.stderr[-400:], file=sys.stderr)
    os.makedirs(f"{DATA}/synth/renders", exist_ok=True)
    for s in glob.glob(f"{ROOT}/scores/*.txt"):
        if not re.search(r"^\s*take\b|^\s*@\S+\s+\S+:\S+:\S+", open(s).read(), re.M): continue
        for f in glob.glob(f"{ROOT}/sounds/{os.path.basename(s)[:-4]}/*.wav"):
            t = f"{DATA}/synth/renders/{os.path.basename(s)[:-4]}-{os.path.basename(f)[:-4]}-{hashlib.sha1(open(f, 'rb').read()).hexdigest()[:8]}.wav"
            if not os.path.exists(t): open(t, "wb").write(open(f, "rb").read())


def train(extra=()):
    from sklearn.metrics import roc_auc_score
    t0 = time.time(); os.makedirs(f"{DATA}/synth/extra", exist_ok=True)
    for f in extra: open(f"{DATA}/synth/extra/{hashlib.sha1(open(f, 'rb').read()).hexdigest()[:8]}-{os.path.basename(f)}", "wb").write(open(f, "rb").read())
    refresh(); S = sets(); F = [feats(f)[1] for f, _, _ in S]; X = np.concatenate(F); fi = np.concatenate([[i] * len(a) for i, a in enumerate(F)]); y = np.array([S[i][1] for i in fi]); grp = [s[2] for s in S]
    # each file counts the same however long it is, so a pile of fresh renders cannot drown the old ones
    w = np.concatenate([[1 / len(a)] * len(a) for a in F]); w = w / w.mean()
    print(f"{sum(s[1] for s in S)} real recordings ({(y == 1).sum()} windows), {sum(1 - s[1] for s in S)} built or bad ({(y == 0).sum()} windows), {X.shape[1]} measures; measured in {time.time() - t0:.0f} s", flush=True)
    # held-out test: every group (a singer with both their takes, a body, a kind of bad signal) is judged by a model that never heard it
    K = 5; ug = sorted(set(grp)); fold = {g: (i % K if g.startswith("real") else int(hashlib.sha1(g.encode()).hexdigest(), 16) % K) for i, g in enumerate(ug)}; ff = np.array([fold[grp[i]] for i in fi]); Pd = np.zeros(len(y)); D = np.zeros((len(y), 2))
    for k in range(K): j = Judge().fit(X[ff != k], y[ff != k], w[ff != k]); Pd[ff == k] = j.told(X[ff == k]); D[ff == k] = np.stack(j.far(X[ff == k]), 1)
    J = Judge().fit(X, y, w); J.oc = [float(v) for v in (*np.percentile(D[y == 1, 0], [50, 95]), *np.percentile(D[y == 1, 1], [50, 95]))]  # distances of singers the model had not heard set the scale
    u = np.maximum((D[:, 0] - J.oc[0]) / (J.oc[1] - J.oc[0]), (D[:, 1] - J.oc[2]) / (J.oc[3] - J.oc[2])); Pi = 1 / (1 + np.exp(2.5 * (u - 1.8))); P = Pd * Pi
    fs = np.array([100 * P[fi == i].mean() for i in range(len(S))]); fd = np.array([100 * Pd[fi == i].mean() for i in range(len(S))]); fn = np.array([100 * Pi[fi == i].mean() for i in range(len(S))]); fy = np.array([s[1] for s in S]); kind = np.array([s[2].split("-")[0] for s in S]); kind2 = np.array([s[2] for s in S])
    cv = dict(auc_windows=float(roc_auc_score(y, P)), auc_files=float(roc_auc_score(fy, fs)), real=[float(v) for v in np.percentile(fs[fy == 1], [0, 10, 50, 90, 100])],
              synth=[float(v) for v in np.percentile(fs[kind == "syn"], [0, 50, 90, 100])], bad=[float(v) for v in np.percentile(fs[kind == "bad"], [0, 50, 100])] if (kind == "bad").any() else [],
              real_files={os.path.basename(S[i][0]): float(fs[i]) for i in range(len(S)) if fy[i]},
              unseen={k: [float(np.median(a[kind2 == k])) for a in (fs, fd, fn)] for k in sorted(set(kind2)) if k.startswith("bad")}, best_built=[(os.path.relpath(S[i][0], ROOT), float(fs[i])) for i in np.argsort(-fs * (kind == "syn"))[:5]], n=[int((fy == 1).sum()), int((kind == "syn").sum()), int((kind == "bad").sum())])
    J.cv = cv; J.names = names(); J.when = time.strftime("%Y-%m-%d %H:%M")
    # how well each measure alone tells real from built (0.5 = not at all, 1 = perfectly), for `why`
    Z = J.z(X); J.alone = np.array([max(a, 1 - a) for a in (roc_auc_score(y, Z[:, j]) for j in range(Z.shape[1]))]); pickle.dump(J, open(MODEL, "wb"))
    print(f"held out (singers and bodies the judge never heard): tells real from built in {cv['auc_windows']:.1%} of window pairs, {cv['auc_files']:.1%} of file pairs")
    print(f"  real singers score {cv['real'][0]:.0f} to {cv['real'][4]:.0f} (middle {cv['real'][2]:.0f}); built voice {cv['synth'][0]:.0f} to {cv['synth'][3]:.0f} (middle {cv['synth'][1]:.0f})" + (f"; say and sawtooth {cv['bad'][0]:.0f} to {cv['bad'][2]:.0f}" if cv["bad"] else ""))
    for k, (a, b, c_) in cv["unseen"].items(): print(f"  a kind of fake it was never shown ({k[4:]}): scores {a:.0f}  (discriminator alone {b:.0f}, inside the real range {c_:.0f})")
    print("  built files that fool it most: " + ", ".join(f"{os.path.basename(k)} {v:.0f}" for k, v in cv["best_built"]))
    low = sorted(cv["real_files"].items(), key=lambda a: a[1])[:3]; print("  lowest real: " + ", ".join(f"{k} {v:.0f}" for k, v in low) + f"\nsaved {MODEL} ({time.time() - t0:.0f} s)")


def judge():
    if not os.path.exists(MODEL): sys.exit("no judge yet: run `tools/judge.py train`")
    return pickle.load(open(MODEL, "rb"))


def score(J, path):
    t, X = feats(path); p = J.p(X); return 100 * float(p.mean()), t, p, X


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
        rows.append((s, f, {k: fn(f) for k, (fn, _) in E.items()}, 100 * J.told(X).mean(), 100 * J.inside(X).mean()))
    if rank: rows.sort(key=lambda r: -r[0])
    c = J.cv; print(f"fools the judge 0-100 (real singers it never heard: {c['real'][1]:.0f} to {c['real'][4]:.0f}, middle {c['real'][2]:.0f}; built voice when trained {J.when}: middle {c['synth'][1]:.0f}, best {c['synth'][3]:.0f})")
    print("score  not told from built  inside real range  file")
    for s, f, e, a, b in rows:
        v = "passes for a real singer" if s >= c["real"][1] else "close: some windows pass" if s >= 30 else "told apart easily" if s >= 5 else "told apart at once"
        print(f"{s:5.1f}  {a:10.0f}  {b:18.0f}         {os.path.relpath(f)}  {v}" + ("  (under 1.5 s: too short to judge well)" if short(f) else "") + "".join(f"  | {k} {val:.2f} (real {E[k][1]['real'][0]:.2f} to {E[k][1]['real'][1]:.2f})" for k, val in e.items() if E[k][1]))
    if rows: print(f"{(time.time() - t0) / len(rows):.2f} s a file")


def why(J, path):
    s, t, p, X = score(J, path); Z = J.z(X); zm = np.median(Z, 0); nm = J.names; grp = sorted(set(g for g, _ in nm)); c = J.cv
    print(f"{os.path.relpath(path)}: fools the judge {s:.1f} / 100 (real singers {c['real'][1]:.0f} to {c['real'][4]:.0f}); not told from built {100 * J.told(X).mean():.0f}, inside the real range {100 * J.inside(X).mean():.0f}")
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
    lo = [(B[:, r].mean() + zm[k0 + r]) / 2 for r in range(len(RB))]; print("  in words: " + "; ".join(f"{RB[r]}: {word(lo[r])}" for r in range(len(RB)) if word(lo[r]) != "like real") or "  in words: movement at every rate is within the real range")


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
    elif a[0] == "rank": show(judge(), a[1:], rank=True)
    else: show(judge(), a)
