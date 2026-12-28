"""The mirror: measures how a real singer sings, makes the built voice sing the same line, and says how far apart they are.
mimic.py study RECORDING | sing-like RECORDING [BODY] | score BUILT REAL | tells BUILT... | stand [fit|box] | ab [SINGER...] | learn | crowd | rules | fit [ROUNDS] [all|throat|habit] [box] | bake | match RECORDING NAME [ROUNDS] [box]
Real recordings are only ever measured here. Nothing of their sound is copied into anything this writes: outputs are numbers, and audio made by the throat."""
import json, os, sys, time
import numpy as np, soundfile as sf
from scipy.fft import rfft, irfft, dct
from scipy.signal import resample_poly, stft, butter, sosfiltfilt
from scipy.ndimage import median_filter

ROOT = os.path.abspath(os.path.join(__file__, "../../../.."))  # this file is in research/voice/tools: four steps up is the repository
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), f"{ROOT}/tools"]  # the research tools beside this file, then the studio's tools (vocal, phones, ear)
import vocal, built  # vocal: the score format and its bodies (studio). built: the hand-built singer and its habits (here)
from built import blur, SR
from phones import say, syllables, VOW

DIR = os.environ.get("MIMIC_DIR", f"{ROOT}/build/mimic"); WORDS = f"{ROOT}/scores/singers.json"; LAB = f"{ROOT}/research/voice/data/voice-lab.json"
HP, HM = 200, 100  # pitch and loudness are measured 200 times a second, the spectrum 100 times
TUNE = [0, 0, 0, 2, 4, 4, 2, 4, 5, 7, 12, 12, 12, 7, 7, 7, 4, 4, 4, 0, 0, 0, 7, 5, 4, 2, 0]  # the round the singers sing, as semitones above its home note, one per syllable
SPLIT = dict(gently=(2, 1))  # how a word's time is shared between its syllables when it is not even
_mel = None


def load(path):
    x, sr = sf.read(path); x = x if x.ndim == 1 else x.mean(1)
    return resample_poly(x, SR // 100, sr // 100) if sr != SR else x


def hear(x, key=None):
    """Everything measurable about a voice, frame by frame: pitch (midi, nan where the folds are still), how periodic it is, loudness in dB, and the spectrum in 48 bands."""
    if isinstance(x, str):
        st = os.stat(x); key = f"{os.path.basename(x)[:-4]}-{int(st.st_mtime)}-{st.st_size}"; f = f"{DIR}/{key}.npz"
        if os.path.exists(f): return dict(np.load(f))
        A = hear(load(x)); os.makedirs(DIR, exist_ok=True); np.savez(f, **A); return A
    global _mel
    x = np.asarray(x, float); x = x / (np.percentile(np.abs(x), 99.9) + 1e-9) * .5; y = resample_poly(x, 1, 2); r = SR // 2; hop = r // HP
    lo, hi = r // 1150, r // 58; wi = 440; fl = wi + hi + 2; nf = max(1, (len(y) - fl) // hop + 1)  # lags for 58 to 1150 Hz; 20 ms of signal compared with itself, later
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(y, (fl // 2, fl)), fl)[::hop][:nf + fl // 2 // hop]; nf = len(fr)
    c = irfft(np.conj(rfft(fr[:, :wi], 2048)) * rfft(fr, 2048), 2048)[:, :hi + 2]; cs = np.cumsum(np.pad(fr * fr, ((0, 0), (1, 0))), 1); e = cs[:, wi:wi + hi + 2] - cs[:, :hi + 2]
    d = np.maximum(e[:, :1] + e - 2 * c, 0); cm = d * np.arange(hi + 2) / (np.cumsum(d, 1) + 1e-12); cm[:, :lo] = 2; cm[:, 0] = 2  # how unlike itself the sound is, one lag later (the YIN measure)
    dip = (cm[:, 1:-1] < cm[:, :-2]) & (cm[:, 1:-1] <= cm[:, 2:]); best = np.where(dip, cm[:, 1:-1], 9).min(1, keepdims=True); ok = dip & (cm[:, 1:-1] < np.maximum(.15, best + .1)); k = np.where(ok.any(1), ok.argmax(1), 0) + 1  # the shortest lag that fits nearly as well as the best: longer ones are the same note counted twice
    i = np.arange(nf); a, b, cc = d[i, k - 1], d[i, k], d[i, k + 1]; den = a - 2 * b + cc; off = np.where(np.abs(den) > 1e-12, .5 * (a - cc) / (den + 1e-12), 0).clip(-1, 1)
    dm = b - .25 * (a - cc) * off; rho = np.clip(1 - dm / np.maximum(e[:, 0] + e[i, k], 1e-12), 0, .9999); f0 = r / (k + off)
    lv = 10 * np.log10(blur(x * x, .01 * SR)[np.minimum((i * SR / HP).astype(int), len(x) - 1)] + 1e-12)
    v = (cm[i, k] < .4) & (lv > np.percentile(lv, 95) - 42); p = np.where(v, 69 + 12 * np.log2(f0 / 440), np.nan)
    med = median_filter(np.where(v, p, 0), 25); p[v & (np.abs(p - med) > 5)] = np.nan  # a lone leap of an octave is the measurement slipping, not the singer
    p = np.where(np.isnan(p), np.nan, median_filter(np.nan_to_num(p), 3)); v = ~np.isnan(p); run = np.flatnonzero(np.diff(np.r_[0, v, 0]))
    for a_, z_ in zip(run[::2], run[1::2]):
        if z_ - a_ < 6: p[a_:z_] = np.nan
    if _mel is None:
        import librosa; _mel = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=48, fmin=70, fmax=14000, norm=None)
    S = np.abs(stft(x, SR, nperseg=1024, noverlap=1024 - SR // HM, padded=False, boundary="zeros")[2]) ** 2; mel = 10 * np.log10(_mel @ S + 1e-12).T
    return dict(p=p, rho=rho, lv=lv, mel=mel.astype("f4"))


def band(A, lo, hi):
    """Level in dB between two frequencies, every 10 ms."""
    import librosa; f = librosa.mel_frequencies(n_mels=50, fmin=70, fmax=14000)[1:-1]; return 10 * np.log10((10 ** (A["mel"][:, (f >= lo) & (f < hi)] / 10)).sum(1) + 1e-12)


def nblur(p, s):
    """Smooth a track that has holes, without smearing across them."""
    ok = ~np.isnan(p); return np.where(ok, blur(np.nan_to_num(p), s) / np.maximum(blur(ok * 1., s), 1e-3), np.nan)


def notes(A):
    """Cut the pitch track into the notes that were sung: [start frame, end frame, median pitch]. A note ends where the voice stops or steps to a new pitch."""
    p = A["p"]; v = ~np.isnan(p); out = []; run = np.flatnonzero(np.diff(np.r_[0, v, 0]))
    for a, z in zip(run[::2], run[1::2]):
        q = p[a:z]; n = z - a; w = min(40, n); box = lambda u: np.convolve(np.pad(u, w, mode="edge"), np.ones(w) / w, "same")[w:w + n]; s = box(box(q)) if n > 8 else q  # two 0.2 s averages hide vibrato but not a change of note
        sl = np.abs(np.gradient(s)) * HP > 1.8; cut = [0]; r = np.flatnonzero(np.diff(np.r_[0, sl, 0]))
        for i, j in zip(r[::2], r[1::2]):
            if abs(s[min(j, n - 1)] - s[i]) > .7: cut.append((i + j) // 2)
        cut.append(n)
        for i, j in zip(cut, cut[1:]):
            if j - i >= 12: m = q[i + (j - i) // 5:j - (j - i) // 5]; out.append((a + i, a + j, float(np.median(m))))
    return out


def traits(A):
    """The habits of a voice as plain numbers: how it holds a note, moves between notes, shapes loudness, and how much of it is noise."""
    p, lv, rho = A["p"], A["lv"], A["rho"]; N = notes(A); v = ~np.isnan(p); T = {}; held = []; tr = []; on = []; off = []; ref = np.percentile(lv[v], 90) if v.any() else 0
    for k, (a, z, m) in enumerate(N):
        q = 100 * (p[a:z] - m); n = z - a; L = lv[a:z]
        if n >= .4 * HP:
            slow = blur(q, .07 * HP); w = blur(q - slow, .015 * HP); env = np.sqrt(2 * blur(w * w, .09 * HP)); D = float(np.percentile(env[int(.4 * n):], 80)); h = np.hanning(n)
            X = np.abs(rfft((q - slow) * h, 8192)) ** 2; f = np.arange(len(X)) * HP / 8192; bd = (f >= 3.5) & (f <= 8.5); pk = f[bd][X[bd].argmax()]; reg = float(X[np.abs(f - pk) < .8].sum() / (X[(f > 2) & (f < 14)].sum() + 1e-9))
            go = np.flatnonzero(env > .5 * D); g9 = np.flatnonzero(env > .9 * D); i3 = slice(int(.12 * HP), n - int(.06 * HP)); sl = blur(q, .15 * HP)
            Ls = blur(L, .03 * HP); top = np.percentile(Ls, 90); at = np.flatnonzero(Ls > top - 3)
            held.append(dict(t=a / HP, d=n / HP, m=m, depth=D, rate=float(pk), reg=reg, vib=bool(D > 12 and reg > .45), onset=float(go[0] / HP) if len(go) else 0., grow=float((g9[0] - go[0]) / HP) if len(g9) and len(go) else 0.,
                             drift=float(sl[i3].std()), jit=float((q - blur(q, .012 * HP))[i3].std()), bend=float(np.polyfit(np.arange(n)[i3] / HP, sl[i3], 1)[0]),
                             attack=float(at[0] / HP) if len(at) else 0., peak=float(Ls.argmax() / n), swell=float(top - Ls[int(.1 * n)]), taper=float(top - Ls[int(.88 * n):].mean()), shim=float((L - blur(L, .012 * HP))[i3].std()), wav=float((Ls - blur(L, .15 * HP))[i3].std())))
        if k and a - N[k - 1][1] < .08 * HP and abs(m - N[k - 1][2]) >= .8:
            m0 = N[k - 1][2]; iv = m - m0; sg = np.sign(iv); a0 = max(N[k - 1][0], N[k - 1][1] - int(.3 * HP)); z1 = min(z, a + int(.3 * HP)); s = nblur(p[a0:z1], 2); u = (s - m0) / iv; ok = ~np.isnan(u)
            lo_ = np.flatnonzero(ok & (u < .2)); hi_ = np.flatnonzero(ok & (u > .8)); lo_ = lo_[lo_ < (hi_[-1] if len(hi_) else 0)]
            if len(lo_) and len(hi_):
                i0 = lo_[-1]; i1 = hi_[hi_ > i0][0]; post = s[i1:i1 + int(.2 * HP)]; pre = s[max(0, i0 - int(.15 * HP)):i0 + 1]
                tr.append(dict(iv=float(iv), time=float((i1 - i0) / HP), over=float(100 * np.nanmax(sg * (post - m))) if len(post) else 0., prep=float(100 * np.nanmax(-sg * (pre - m0))) if len(pre) else 0., late=float((a0 + (i0 + i1) / 2) / HP)))
        if not k or a - N[k - 1][1] > .15 * HP:
            s = nblur(p[a:z], 2); near = np.flatnonzero(np.abs(s - m) < .3); on.append(dict(scoop=float(100 * (m - np.nanmean(s[:4]))), settle=float(near[0] / HP) if len(near) else 0.))
        if k == len(N) - 1 or N[k + 1][0] - z > .15 * HP: off.append(float(100 * (m - np.nanmean(p[z - 8:z]))))
    md = lambda xs, d=0.: float(np.median(xs)) if len(xs) else d
    H = [h for h in held if h["vib"]]; T["vib_share"] = len(H) / max(1, len(held)); T["vib_depth"] = md([h["depth"] for h in held]); T["vib_rate"] = md([h["rate"] for h in H], 5.5); T["vib_onset"] = md([h["onset"] for h in H], .2); T["vib_grow"] = md([h["grow"] for h in H], .2)
    T["vib_even"] = md([h["reg"] for h in held]); T["vib_rate_spread"] = float(np.std([h["rate"] for h in H])) if len(H) > 1 else 0.
    T["drift"] = md([h["drift"] for h in held]); T["jitter"] = md([h["jit"] for h in held]); T["bend"] = md([h["bend"] for h in held]); T["tuning"] = float(np.std([(m - round(m)) * 100 for _, _, m in N])) if N else 0.
    T["slide_time"] = md([t["time"] for t in tr], .08); T["overshoot"] = md([t["over"] for t in tr]); T["prepare"] = md([t["prep"] for t in tr]); T["scoop"] = md([o["scoop"] for o in on]); T["settle"] = md([o["settle"] for o in on]); T["fall"] = md(off)
    T["attack"] = md([h["attack"] for h in held]); T["peak_at"] = md([h["peak"] for h in held], .5); T["swell"] = md([h["swell"] for h in held]); T["taper"] = md([h["taper"] for h in held]); T["shimmer"] = md([h["shim"] for h in held]); T["waver"] = md([h["wav"] for h in held])
    nl = np.array([np.percentile(lv[a:z], 80) for a, z, _ in N]); nm = np.array([m for _, _, m in N]); T["note_spread"] = float(nl.std()) if len(N) > 1 else 0.; T["loud_per_octave"] = float(np.polyfit(nm / 12, nl, 1)[0]) if len(N) > 3 and nm.std() > .5 else 0.
    # brightness and noise, on frames where the voice is fully going
    n2 = min(len(A["mel"]), len(p) // 2); p2 = p[:n2 * 2:2]; l2 = lv[:n2 * 2:2]; r2 = rho[:n2 * 2:2]; A2 = dict(mel=A["mel"][:n2]); vo = ~np.isnan(p2) & (l2 > ref - 15)
    low, mid, hi_, air = band(A2, 100, 1000), band(A2, 2000, 5000), band(A2, 5000, 9000), band(A2, 9000, 14000); tilt = mid - low
    if vo.sum() > 20:
        G = np.c_[l2[vo] - ref, (p2[vo] - np.median(p2[vo])) / 12, np.ones(vo.sum())]; co = np.linalg.lstsq(G, tilt[vo], rcond=None)[0]; T["bright"] = float(np.median(tilt[vo])); T["bright_per_db"] = float(co[0]); T["bright_per_octave"] = float(co[1])
        T["hiss"] = float(np.median((hi_ - low)[vo])); T["air"] = float(np.median((air - low)[vo])); h = 10 * np.log10(r2[vo] / (1 - r2[vo])); T["clean"] = float(np.median(h)); T["clean_low"] = float(np.percentile(h, 10))
    else: T.update(bright=0., bright_per_db=0., bright_per_octave=0., hiss=0., air=0., clean=0., clean_low=0.)
    un = np.isnan(p2) & (l2 > ref - 40); T["consonant_level"] = float(np.median(l2[un]) - ref) if un.sum() > 5 else -40.; T["consonant_share"] = float(un.sum() / max(1, un.sum() + vo.sum()))
    T["consonant_pitch"] = float(np.median((hi_ + 0 * air - low)[un])) if un.sum() > 5 else 0.; T["range"] = float(np.percentile(l2[vo], 95) - np.percentile(l2[vo], 10)) if vo.sum() > 20 else 0.
    T["centre"] = float(np.nanmedian(p)) if v.any() else 60.
    return T, dict(held=held, slides=tr, starts=on, ends=off, notes=[(a / HP, z / HP, m) for a, z, m in N])


PARTS = dict(  # which habits make up each part of the likeness
    pitch=["drift", "jitter", "tuning", "slide_time", "overshoot", "prepare", "scoop", "settle", "fall", "bend"],
    vibrato=["vib_share", "vib_depth", "vib_rate", "vib_onset", "vib_grow", "vib_even"],
    dynamics=["attack", "peak_at", "swell", "taper", "waver", "note_spread", "loud_per_octave", "range", "bright_per_db", "bright_per_octave"],
    noise=["clean", "clean_low", "hiss", "air", "shimmer", "consonant_level", "consonant_share", "consonant_pitch"])


def formants(x, t0, t1, top=5500):
    """The mouth's first resonances in a stretch of vowel, found by fitting a tube to the sound (LPC). Only steady for low voices; high notes have too few overtones to show them."""
    import librosa; r = 11025; y = resample_poly(x[int(t0 * SR):int(t1 * SR)], 1, 4); y = np.append(y[0], y[1:] - .97 * y[:-1]); out = []
    for i in range(0, len(y) - 330, 110):
        a = librosa.lpc(y[i:i + 330] * np.hamming(330), order=12); z = np.roots(a); z = z[z.imag > 0]; f = np.angle(z) * r / 2 / np.pi; bw = -np.log(np.abs(z)) * r / np.pi; f = np.sort(f[(f > 200) & (f < top) & (bw < 500)])
        if len(f) >= 3: out.append(f[:3])
    return [float(v) for v in np.median(out, 0)] if out else [0., 0., 0.]


def words_of(rec):
    J = json.load(open(WORDS)); k = os.path.basename(rec)[:-4] if rec.endswith(".wav") else rec
    return J[k]["words"] if k in J else None


def study(rec, quiet=False):
    """Measure one real vocal and save the numbers (never the sound)."""
    path = rec if os.path.exists(rec) else f"{ROOT}/singers/{rec}.wav"; A = hear(path); T, D = traits(A); W = words_of(path); out = dict(traits=T, **D)
    if W:
        x = load(path); out["words"] = []
        for w, a, z, m, o in W:
            ph = say(w); v = [q for q in ph if q in VOW][0]; f = formants(x, o + .04, min(z, o + .3)) if z - o > .12 else [0, 0, 0]
            out["words"].append(dict(word=w, lead=round(o - a, 3), vowel=v, mouth=[round(q) for q in f]))
    v = ~np.isnan(A["p"]); gaps = np.flatnonzero(np.diff(np.r_[1, v, 1])); ref = np.percentile(A["lv"][v], 90); out["breaths"] = []
    for a, z in zip(gaps[::2], gaps[1::2]):
        if z - a > .25 * HP and a > 0 and z < len(v): L = A["lv"][a + 10:z - 10]; out["breaths"].append(dict(t=round(a / HP, 2), d=round((z - a) / HP, 2), level=round(float(np.percentile(L, 90) - ref), 1)))
    os.makedirs(f"{DIR}/study", exist_ok=True); json.dump(out, open(f"{DIR}/study/{os.path.basename(path)[:-4]}.json", "w"), indent=1)
    if not quiet:
        print(f"{os.path.basename(path)}: {len(D['notes'])} notes, {len(D['held'])} held, {len(D['slides'])} slides between notes")
        for k, ks in PARTS.items(): print(f"  {k}: " + "  ".join(f"{q}={T[q]:.3g}" for q in ks))
        print(f"  centre={T['centre']:.1f} bright={T['bright']:.1f} dB   saved {DIR}/study/{os.path.basename(path)[:-4]}.json")
    return out


# ---------- making the built voice sing the same line ----------
def plan(W, own=True):
    """A real singer's word times as a line the built voice can perform: every syllable with the moment its vowel opens."""
    home = float(np.median([w[3] - TUNE[i] for i, w in enumerate(_flat(W))])) if len(_flat(W)) == len(TUNE) else None; out = []; k = 0
    for j, (w, a, z, m, o) in enumerate(W):
        sy = syllables(say(w)); sh = SPLIT.get(w, (1,) * len(sy)); nxt = W[j + 1] if j + 1 < len(W) else None; joined = nxt and nxt[1] - z < .06
        end = (nxt[4] if joined else z); span = end - o; t = o
        for (on, v, co), s in zip(sy, sh):
            d = span * s / sum(sh); note = home + TUNE[k] if home is not None else round(m); out.append(dict(on=on, v=v, co=co, t=t, d=d, notes=[(note, d)], vel=1., word=w)); t += d; k += 1
    return out


def _flat(W): return [w for w in W for _ in syllables(say(w[0]))]


def blind(A):
    """A line for a vocal whose words nobody wrote down: its own notes, sung on plain open vowels. Enough to compare colour, noise and manner, not diction."""
    return [dict(on=[], v=["AA", "EH", "OW", "IY", "AH"][i % 5], co=[], t=a, d=z - a, notes=[(m, z - a)], vel=1., word="-") for i, (a, z, m) in enumerate((a / HP, z / HP, m) for a, z, m in notes(A))]


def sing_like(rec, V, mode="own", habit=None, seed=3, copy=False):
    """The built voice sings the recording's words at the recording's times. own: its own pitch and loudness. puppet: the real singer's pitch and loudness move the built throat.
    copy (only ever for measuring, never written to a file): the voice box is handed this very take's measured spectra, which shows the best that adding overtones and noise could ever do."""
    path = rec if os.path.exists(rec) else f"{ROOT}/singers/{rec}.wav"; W = words_of(path); A = hear(path); syl = plan(W) if W else blind(A); A = A if mode == "puppet" else None; old = dict(built.HABIT)
    if habit: built.HABIT.update(habit)
    try:
        lead = .45; pup = None
        if A is not None: pup = dict(pitch=nblur(A["p"], 2), level=A["lv"] - np.percentile(A["lv"][~np.isnan(A["p"])], 90), rate=HP, track=envelope(load(path), A) if copy else None)
        y, lead = built.perform(syl, V, seed, lead, puppet=pup)
    finally: built.HABIT.clear(); built.HABIT.update(old)
    y = built.polish(y)[int(lead * SR):]
    if A is not None:  # ride the loudness so it follows the real singer's, wherever both are sounding
        n = min(len(A["lv"]), int(len(y) / SR * HP)); i = (np.arange(n) * SR / HP).astype(int); mine = 10 * np.log10(blur(y * y, .01 * SR)[i] + 1e-12); v = ~np.isnan(A["p"][:n]); g = np.where(v, (A["lv"][:n] - np.percentile(A["lv"][:n][v], 90)) - (mine - np.percentile(mine[v], 90)), 0)
        g = blur(np.clip(g, -15, 15), .04 * HP); y = y * 10 ** (np.interp(np.arange(len(y)) / SR * HP, np.arange(n), g) / 20)
    return y / (np.percentile(np.abs(y), 99.9) + 1e-9) * .5


# ---------- the voice box: spectra measured on real singers, kept as numbers ----------
def envelope(x, A):
    """Frame by frame (100 a second): how strong the overtones are across the spectrum, how much noise lies between them, and whether the folds are sounding. Levels are of the sound itself, so they can be sung back."""
    import voicebox as vb; x = np.asarray(x, float); x = x / (np.percentile(np.abs(x), 99.9) + 1e-9) * .5; n = min(len(A["mel"]), len(A["p"]) // 2); p = A["p"][:n * 2:2]; N = 2048 if np.nanmedian(p) > 55 else 4096; w = np.hanning(N); sw, sw2 = w.sum(), (w * w).sum()
    fr = np.arange(N // 2 + 1) * SR / N; H = np.full((n, vb.NG), -120.); Nz = np.full((n, vb.NG), -120.); xp = np.pad(x, N); box = np.ones(9) / 9
    for i in range(n):
        c = i * SR // HM + N; S = np.abs(rfft(xp[c - N // 2:c + N // 2] * w)) ** 2
        if not np.isnan(p[i]):
            f0 = 440 * 2 ** ((p[i] - 69) / 12); h = np.arange(1, int(14000 / f0) + 1); b = np.round(h * f0 * N / SR).astype(int); o = np.round((h + .5) * f0 * N / SR).astype(int); o0 = np.round((h - .5) * f0 * N / SR).astype(int)
            P = np.maximum(S[b - 1], np.maximum(S[b], S[b + 1])); Q = (S[o - 1] + S[o] + S[o + 1] + S[o0 - 1] + S[o0] + S[o0 + 1]) / 6; Ph = np.maximum(P - 2 * Q, 1e-3 * P)  # what stands on the overtones, less the noise that would be there anyway
            H[i] = np.interp(vb.GRID, h * f0, 20 * np.log10(2 * np.sqrt(Ph) / sw + 1e-9)); Nz[i] = np.interp(vb.GRID, h * f0, 10 * np.log10(Q / sw2 + 1e-18))
        else: Nz[i] = np.interp(vb.GRID, fr, 10 * np.log10(np.convolve(S, box, "same") / sw2 + 1e-18))
    return dict(h=H, n=Nz, v=~np.isnan(p))


def segments(k, V=None, slip=.12):
    """Where each speech sound of a known recording lies. The built voice sings the line with the drawn mouth at the real word times, and its sounds are then slid (by at most `slip` seconds) to where the real take sounds most like them."""
    from librosa.sequence import dtw
    from scipy.spatial.distance import cdist
    y = sing_like(k, dict(V or body(k), box=0), "puppet"); segs = built.perform.segs; A = hear(y); B = hear(f"{ROOT}/singers/{k}.wav")
    def prep(X): n = min(len(X["mel"]), len(X["p"]) // 2); l = X["lv"][:n * 2:2]; ref = np.percentile(l, 95); m = np.maximum(X["mel"][:n] - ref, -60); return m - m[l > ref - 40].mean(0)
    ca, cb = prep(A), prep(B); C = cdist(ca, cb, "cityblock") / 48; i, j = np.indices(C.shape); C = np.where(np.abs(i - j) > slip * HM, 1e6, C); _, wp = dtw(C=C); wp = wp[::-1]; ti = np.arange(len(ca)); tj = np.array([np.median(wp[wp[:, 0] == q, 1]) if (wp[:, 0] == q).any() else q for q in ti])
    f = lambda t: float(np.interp(t * HM, ti, blur(tj, 2)) / HM); return [(ph, f(a), max(f(z), f(a) + .01), note) for ph, a, z, note in segs]


def _learn(k):
    import voicebox as vb; path = f"{ROOT}/singers/{k}.wav"; A = hear(path); E = envelope(load(path), A); n = len(E["v"]); lv = A["lv"][:n * 2:2]; ref = np.percentile(lv[E["v"]], 90); out = []
    for ph, a, z, note in segments(k):
        for s in range(vb.STATES):
            i0 = int(round((a + (z - a) * s / vb.STATES) * HM)); i1 = max(i0 + 1, int(round((a + (z - a) * (s + 1) / vb.STATES) * HM))); i = np.arange(max(i0, 0), min(i1, n)); i = i[lv[i] > ref - 45] if len(i) else i
            if len(i): v = E["v"][i]; out.append((ph, s, note, 10 * np.log10((10 ** (E["h"][i][v] / 10)).mean(0)) if v.any() else None, E["n"][i].mean(0), float(v.mean()), len(i)))
    return k, out


def learn():
    """Teach the voice box: average, over the real singers of each sex, the overtone and noise levels of every speech sound at four moments through it (vowels at low, middle and high pitch).
    The test singers are left out, so they can show honestly how well the tables sing someone they never met. Writes research/voice/data/voice-tables.json: numbers only."""
    from concurrent.futures import ProcessPoolExecutor
    import voicebox as vb; who = [k for k in people() if k not in TEST["f"] + TEST["m"]]; T = dict(f={}, m={}); lab = crowd()
    with ProcessPoolExecutor(10) as ex: R = dict(ex.map(_learn, who))
    for sex in "fm":
        D = {}
        for k in who:
            if (lab["traits"][k]["centre"] > 57) == (sex == "f"):
                for ph, s, note, h, nz, v, c in R[k]: D.setdefault(ph, []).append((s, note, h, nz, v))
        for ph, rows in D.items():
            nts = np.array([r[1] for r in rows if r[1] is not None]); cuts = [-1e9, 1e9] if ph not in VOW or len(nts) < 60 else [-1e9, *np.percentile(nts, [33, 67]), 1e9]; o = dict(pitch=[], h=[], n=[], v=[])
            for lo, hi in zip(cuts, cuts[1:]):
                sel = [r for r in rows if r[1] is None or lo <= r[1] < hi]
                if not sel: continue
                o["pitch"].append(round(float(np.mean([r[1] for r in sel if r[1] is not None] or [0])), 1)); hs, ns, vs = [], [], []
                for s in range(vb.STATES):
                    q = [r for r in sel if r[0] == s] or sel; hh = [r[2] for r in q if r[2] is not None]; hs.append(np.round(10 * np.log10((10 ** (np.array(hh) / 10)).mean(0)), 1).tolist() if hh else [-120.] * vb.NG); ns.append(np.round(np.mean([r[3] for r in q], 0), 1).tolist()); vs.append(round(float(np.mean([r[4] for r in q])), 2))
                o["h"].append(hs); o["n"].append(ns); o["v"].append(vs)
            T[sex][ph] = o
        print(f"{sex}: {len(D)} sounds learned from {sum((lab['traits'][k]['centre'] > 57) == (sex == 'f') for k in who)} recordings: {' '.join(sorted(D))}")
    T["note"] = "made by mimic.py learn: average overtone and noise levels (dB) of each speech sound, measured on the singers in singers/ except the test singers. No audio."; T["grid"] = [round(float(g)) for g in vb.GRID]
    json.dump(T, open(vb.TABLES, "w")); vb._T = None; return T


# ---------- how alike two voices are ----------
def gap(A, B, TA=None, TB=None, spread=None):
    """Raw distances between two voices, part by part (smaller is closer)."""
    from librosa.sequence import dtw
    def prep(X):
        n = min(len(X["mel"]), len(X["p"]) // 2); l = X["lv"][:n * 2:2]; v = ~np.isnan(X["p"][:n * 2:2]); ref = np.percentile(l[v], 90); act = np.flatnonzero(l > ref - 40); a, z = act[0], act[-1] + 1
        m = X["mel"][a:z] - ref; m = np.maximum(m, m[v[a:z]].max() - 60); return m, v[a:z], l[a:z] - ref
    ma, va, la = prep(A); mb, vb, lb = prep(B); ca = ma - ma.mean(0); cb = mb - mb.mean(0)
    from scipy.spatial.distance import cdist
    C = cdist(ca[::2], cb[::2], "cityblock") / ca.shape[1]; _, wp = dtw(C=C); wp = wp[::-1]; i, j = wp[:, 0] * 2, wp[:, 1] * 2; out = dict(mel=float(C[wp[:, 0], wp[:, 1]].mean()))
    both = va[i] & vb[j]; da = dct(ma, norm="ortho", axis=1)[:, 1:13]; db = dct(mb, norm="ortho", axis=1)[:, 1:13]; out["mouth"] = float(np.sqrt(2 * ((da[i][both] - db[j][both]) ** 2).sum(1)).mean()) if both.sum() > 10 else 99.
    sa = 10 * np.log10((10 ** (ma[va] / 10)).mean(0)); sb = 10 * np.log10((10 ** (mb[vb] / 10)).mean(0)); out["colour"] = float(np.sqrt((((sa - sa.mean()) - (sb - sb.mean())) ** 2).mean()))
    if TA and TB and spread:
        for k, ks in PARTS.items(): out[k] = float(np.mean([min(4., abs(TA[q] - TB[q]) / spread[q]) for q in ks]))
    return out


def cycle(x, A):
    """How alike one swing of the folds is to the next, in the upper part of the sound (above 1.5 kHz): 1 is a machine repeating itself exactly, 0 is noise."""
    y = resample_poly(sosfiltfilt(butter(4, 1500, "high", fs=SR, output="sos"), x), 4, 1); p = A["p"]; out = []; r = SR * 4
    for i in np.flatnonzero(~np.isnan(p))[::6]:
        T = r / (440 * 2 ** ((p[i] - 69) / 12)); c = int(i * r / HP); n = int(T); best = 0.
        if c + 2 * n + 8 >= len(y): continue
        a = y[c:c + n]
        for d in range(-6, 7): b = y[c + int(round(T)) + d:c + int(round(T)) + d + n]; best = max(best, float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-12)))
        out.append(best)
    return float(np.median(out)) if out else 0.


def close(x, k, band=None):
    """Moment by moment, how far is voice x from the real take k? Each number is a distance (0 would be identical); `ab` puts them beside what another real singer of the same line scores."""
    from librosa.sequence import dtw
    from scipy.spatial.distance import cdist
    A = hear(np.asarray(x)); B = hear(f"{ROOT}/singers/{k}.wav"); xb = load(f"{ROOT}/singers/{k}.wav")
    def prep(X):
        n = min(len(X["mel"]), len(X["p"]) // 2); l = X["lv"][:n * 2:2]; v = ~np.isnan(X["p"][:n * 2:2]); ref = np.percentile(l[v], 90); m = np.maximum(X["mel"][:n] - ref, -65); return m, v, l - ref
    ma, va, la = prep(A); mb, vb_, lb = prep(B); ca = ma - ma[la > -40].mean(0); cb = mb - mb[lb > -40].mean(0); C = cdist(ca, cb, "cityblock") / 48
    if band:  # same clock already: only let it slip a little
        i, j = np.indices(C.shape); C = np.where(np.abs(i - j) > band, 1e6, C)
    _, wp = dtw(C=C); wp = wp[::-1]; i, j = wp[:, 0], wp[:, 1]; act = (la[i] > -40) | (lb[j] > -40); both = va[i] & vb_[j] & act; da = dct(ma, norm="ortho", axis=1); db = dct(mb, norm="ortho", axis=1); o = {}
    o["shape"] = float(np.sqrt(2 * ((da[i][both][:, 1:13] - db[j][both][:, 1:13]) ** 2).sum(1)).mean())  # mel-cepstral distortion: the broad shape of the spectrum, in vowels
    o["detail"] = float(np.sqrt(2 * ((da[i][both][:, 13:32] - db[j][both][:, 13:32]) ** 2).sum(1)).mean())  # the fine detail of the spectrum
    d4 = lambda m: m[4:] - m[:-4]; ok = (i > 3) & (j > 3) & both; ua = d4(ca)[i[ok] - 4]; ub = d4(cb)[j[ok] - 4]; o["movement"] = float(1 - (ua * ub).sum() / (np.sqrt((ua * ua).sum() * (ub * ub).sum()) + 1e-9))  # 0 if the tone moves exactly as the real one does, 1 if unrelated
    cn = ~vb_[j] & (lb[j] > -35); o["consonants"] = float(np.abs(ma[i][cn] - mb[j][cn]).mean()) if cn.sum() > 5 else 0.
    fa, fb = fine(np.asarray(x), A), fine(xb, B); o["overtone_noise"] = float(np.mean([abs(fa[f"clean{g}"] - fb[f"clean{g}"]) for g in range(6)])); o["cycle"] = abs(cycle(np.asarray(x), A) - cycle(xb, B)); o["_cycle"] = cycle(np.asarray(x), A); o["_clean"] = [round(fa[f"clean{g}"] - fb[f"clean{g}"], 1) for g in range(6)]
    return o


def _ab(job):
    import warnings; warnings.filterwarnings("ignore"); k, what = job
    if what in ("mouth", "box", "copy"): return close(sing_like(k, dict(body(k), box=what != "mouth"), "puppet", copy=what == "copy"), k, band=12)
    return close(load(f"{ROOT}/singers/{what}.wav"), k)


def ab(who=None):
    """The straight comparison. For singers the voice box never learned from: how far from the real take is (1) the drawn mouth, (2) the voice box, (3) the voice box copying that take's own spectra (the ceiling of the method), all moved by the real pitch and loudness,
    against (4) how far another real singer of the same sex singing the same line is. Under 1.0 in the last columns means closer to this singer than another person would be."""
    from concurrent.futures import ProcessPoolExecutor
    who = who or TEST["f"] + TEST["m"]; lab = crowd(); jobs = []
    for k in who:
        oth = [o for o in people() if o.rstrip("v") != k.rstrip("v") and (lab["traits"][o]["centre"] > 57) == (lab["traits"][k]["centre"] > 57) and o.endswith("v") == k.endswith("v")][:5]; jobs += [(k, w) for w in ("mouth", "box", "copy")] + [(k, o) for o in oth]
    with ProcessPoolExecutor(11) as ex: R = list(ex.map(_ab, jobs))
    D = {}
    for (k, w), r in zip(jobs, R): D.setdefault(w if w in ("mouth", "box", "copy") else "human", []).append(r)
    keys = ["shape", "detail", "movement", "consonants", "overtone_noise", "cycle"]; md = lambda w, q: float(np.median([r[q] for r in D[w]]))
    print(f"{len(who)} singers ({' '.join(who)}), all moved by the real pitch and loudness. Distance from the real take; in brackets, as a multiple of another real singer's distance.")
    print(f"{'':16}{'drawn mouth':>18}{'voice box':>18}{'copy (ceiling)':>18}{'another human':>16}")
    for q in keys: print(f"{q:16}" + "".join(f"{md(w, q):10.2f} ({md(w, q) / (md('human', q) + 1e-9):4.1f}x)" for w in ("mouth", "box", "copy")) + f"{md('human', q):14.2f}")
    print("overtones against noise, built minus real, dB, in six regions (0-1, 1-2, 2-3.5, 3.5-5, 5-8, 8-12 kHz):"); [print(f"  {w:6}", np.round(np.median([r["_clean"] for r in D[w]], 0), 1)) for w in ("mouth", "box", "copy")]
    print("likeness of one fold swing to the next above 1.5 kHz: " + "  ".join(f"{w} {md(w, '_cycle'):.2f}" for w in ("mouth", "box", "copy", "human")))
    return D


def people(sex=None, vib=None):
    J = json.load(open(WORDS)); return [k for k in sorted(J) if os.path.exists(f"{ROOT}/singers/{k}.wav") and (sex is None or k[0] == sex) and (vib is None or k.endswith("v") == vib)]


def _hear(k): A = hear(f"{ROOT}/singers/{k}.wav"); return k, A, traits(A)[0]


def crowd(force=False):
    """Measure every real singer against every other of the same sex and manner. That spread is the yardstick: what 'another human' means in numbers."""
    if os.path.exists(LAB) and not force: return json.load(open(LAB))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(10) as ex: R = {k: (A, T) for k, A, T in ex.map(_hear, people())}
    spread = {q: float(np.std([R[k][1][q] for k in R]) + 1e-6) for ks in PARTS.values() for q in ks}; mean = {q: float(np.mean([R[k][1][q] for k in R])) for q in spread}
    pairs = [(a, b) for a in R for b in R if a < b and a[0] == b[0] and a.endswith("v") == b.endswith("v") and a.rstrip("v") != b.rstrip("v")]
    with ProcessPoolExecutor(10) as ex: G = list(ex.map(_pair, [(a, b, spread) for a, b in pairs]))
    cal = {k: [float(np.percentile([g[k] for g in G], 50)), float(np.percentile([g[k] for g in G], 90))] for k in G[0]}
    lab = dict(note="made by mimic.py crowd from the 38 recordings in singers/: the spread between real singers. No audio.", spread=spread, mean=mean, parts=cal, traits={k: R[k][1] for k in R}, pairs=len(pairs))
    with ProcessPoolExecutor(10) as ex: FN = dict(ex.map(_fine, list(R)))
    lab["ear"] = {k: FN[k].pop("_ear") for k in FN}
    lab["fine"] = {q: [float(np.percentile([FN[k][q] for k in FN], 5)), float(np.percentile([FN[k][q] for k in FN], 95))] for q in FN["f1"]}; lab["real"] = {}
    for k in FN:  # each real singer judged against ranges made without them
        o = [j for j in FN if j.rstrip("v") != k.rstrip("v")]; lab["real"][k] = round(real(FN[k], dict(fine={q: [float(np.percentile([FN[j][q] for j in o], 5)), float(np.percentile([FN[j][q] for j in o], 95))] for q in FN[k]})), 1)
    lab["humans"] = {f"{a}/{b}": round(total(dict(rate(g, lab), human=lab["ear"][a], real=lab["real"][a]))) for (a, b), g in zip(pairs, G)}
    json.dump(lab, open(LAB, "w"), indent=1); return lab


def _pair(a): A, B = hear(f"{ROOT}/singers/{a[0]}.wav"), hear(f"{ROOT}/singers/{a[1]}.wav"); return gap(A, B, traits(A)[0], traits(B)[0], a[2])


def fine(x, A=None):
    """About 130 small measures of how a voice moves from moment to moment: how fast the tone changes, how each region of the spectrum breathes, how clean the overtones are band by band, how notes start and stop.
    No single one means much. A voice is a person's when nearly all of them fall where real singers' do; `tells` lists the ones that give a built voice away."""
    A = A or hear(x); x = np.asarray(x, float); x = x / (np.percentile(np.abs(x), 99.9) + 1e-9) * .5; n = min(len(A["mel"]), len(A["p"]) // 2); p = A["p"][:n * 2:2]; l = A["lv"][:n * 2:2]; v = ~np.isnan(p); ref = np.percentile(l[v], 90); R = {}
    M = np.maximum(A["mel"][:n] - ref, -70); Mn = M - M.mean(1, keepdims=True); pc = lambda u, q: float(np.percentile(u, q)) if len(u) else 0.; G = [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40), (40, 48)]  # six regions, low to high (edges near 300, 800, 1700, 3200, 6500 Hz)
    for lag in (1, 3, 10):  # how far the tone has moved 10, 30 and 100 ms later
        d = np.sqrt(((Mn[lag:] - Mn[:-lag]) ** 2).mean(1)); ok = v[lag:] & v[:-lag]
        for q in (5, 25, 50, 75, 95): R[f"move{lag * 10}ms_p{q}"] = pc(d[ok], q)
    run = np.flatnonzero(np.diff(np.r_[0, v, 0])); runs = [(a, z) for a, z in zip(run[::2], run[1::2]) if z - a >= 30]; gl = np.stack([10 * np.log10((10 ** (M[:, a:z] / 10)).sum(1) + 1e-9) for a, z in G], 1); gn = gl - 10 * np.log10((10 ** (M / 10)).sum(1) + 1e-9)[:, None]
    W = [gn[i:i + 30].std(0) for a, z in runs for i in range(a, z - 30, 15)]; L3 = [l[i:i + 30].std() for a, z in runs for i in range(a, z - 30, 15)]
    for g in range(6): R[f"region{g}_moves"] = float(np.median([w[g] for w in W])) if W else 0.
    R["level_moves"] = float(np.median(L3)) if L3 else 0.; R["level_moves_low"] = pc(L3, 10)
    def beat(u, nm):  # how much of a track's movement happens at each speed
        if len(u) < 64: return
        F = np.abs(rfft((u - u.mean()) * np.hanning(len(u)))) ** 2; f = np.arange(len(F)) * HM / len(u); tot = F[(f >= .5) & (f < 50)].sum() + 1e-12
        for lo, hi in ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32)): R[f"{nm}_beat{lo}-{hi}"] = float(10 * np.log10(F[(f >= lo) & (f < hi)].sum() / tot + 1e-9))
        R[f"{nm}_sd"] = float(u.std())
    if runs:
        a, z = max(runs, key=lambda r: r[1] - r[0]); cat = lambda u: np.concatenate([u[a:z] - u[a:z].mean() for a, z in runs])
        beat(cat(l), "level"); beat(cat(100 * p), "pitch")
        for g in (1, 2, 3, 4): beat(cat(gn[:, g]), f"region{g}")
    V = M[v & (l > ref - 12)]
    if len(V):
        for g, (a, z) in enumerate(G): R[f"region{g}_peaks"] = float(np.median(V[:, a:z].max(1) - V[:, a:z].min(1)))
        R["rugged"] = float(np.median(np.abs(np.diff(V, 2, axis=1)).mean(1))); R["rugged_sd"] = float(np.abs(np.diff(V, 2, axis=1)).mean(1).std())
        for g in range(6): R[f"region{g}_level"] = float(np.median(gn[v & (l > ref - 12), g]))
    # how clean the overtones are in each region: level on the overtones against level between them
    idx = np.flatnonzero(v & (l > ref - 12))[::3]; hn = [[] for _ in range(6)]; ed = [0, 1000, 2000, 3500, 5000, 8000, 12000]; w = np.hanning(4096)
    for i in idx:
        c = int(i * SR / HM)
        if c < 2048 or c + 2048 > len(x): continue
        S = np.abs(rfft(x[c - 2048:c + 2048] * w)) ** 2; f0 = 440 * 2 ** ((p[i] - 69) / 12); h = np.arange(1, int(12000 / f0)); on = np.round(h * f0 * 4096 / SR).astype(int); off = np.round((h + .5) * f0 * 4096 / SR).astype(int); P = np.maximum(S[on - 1], np.maximum(S[on], S[on + 1])); Q = (S[off - 1] + S[off] + S[off + 1]) / 3
        for g in range(6):
            k = (h * f0 >= ed[g]) & (h * f0 < ed[g + 1])
            if k.any(): hn[g].append(10 * np.log10(P[k].sum() / (Q[k].sum() + 1e-15)))
    for g in range(6): R[f"clean{g}"] = float(np.median(hn[g])) if hn[g] else 0.; R[f"clean{g}_sd"] = float(np.std(hn[g])) if hn[g] else 0.
    dl = np.diff(np.maximum(l, ref - 45)); act = l[1:] > ref - 30
    for q in (1, 5, 95, 99): R[f"level_step_p{q}"] = pc(dl[act], q)
    dp = np.abs(np.diff(p)) * HM; dp = dp[~np.isnan(dp)]
    for q in (25, 50, 75, 95): R[f"pitch_speed_p{q}"] = pc(dp, q)
    R["voiced_runs_per_s"] = len(run) / 2 / (n / HM); R["voiced_run_len"] = float(np.median((run[1::2] - run[::2]) / HM)) if len(run) else 0.; gaps = (run[2::2] - run[1:-1:2]) / HM; R["gap_len"] = float(np.median(gaps)) if len(gaps) else 0.; R["gap_len_low"] = pc(gaps, 10)
    u = ~v & (l > ref - 35)
    if u.sum() > 5:
        for g in range(6): R[f"consonant_region{g}"] = float(np.median(gn[u, g]))
        R["consonant_level_p50"] = pc(l[u] - ref, 50); R["consonant_level_p90"] = pc(l[u] - ref, 90)
    for g in (1, 3, 4):  # is the movement smooth (near 1) or jumpy (near 0)?
        d = np.diff(gn[:, g]); ok = v[1:-1] & v[2:] & v[:-2]; R[f"region{g}_smooth"] = float(np.corrcoef(d[:-1][ok], d[1:][ok])[0, 1]) if ok.sum() > 20 else 0.
    on = [a for a, z in runs if a > 12]; R["rise_time"] = float(np.median([(np.argmax(l[a:a + 30] > ref - 6)) / HM for a in on])) if on else 0.; R["rise_from"] = float(np.median([l[a] - ref for a in on])) if on else 0.; R["end_at"] = float(np.median([l[z - 1] - ref for a, z in runs]))
    R["hold_dull"] = float(np.median([np.median(gn[z - 8:z, 3]) - np.median(gn[a + (z - a) // 3:z - (z - a) // 3, 3]) for a, z in runs])) if runs else 0.; R["start_dull"] = float(np.median([np.median(gn[a:a + 8, 3]) - np.median(gn[a + (z - a) // 3:z - (z - a) // 3, 3]) for a, z in runs])) if runs else 0.
    return R


def _fine(k): x = load(f"{ROOT}/singers/{k}.wav"); return k, dict(fine(x, hear(f"{ROOT}/singers/{k}.wav")), _ear=human(x))


def real(R, lab, why=False):
    """Share of the fine measures that fall where real singers' do (between the 5th and 95th of the 38 recordings), with part credit just outside. Real singers, each judged against the others, get about 90."""
    out = {}
    for k, (lo, hi) in lab["fine"].items():
        far = max(lo - R.get(k, lo), R.get(k, lo) - hi, 0) / (hi - lo + 1e-9); out[k] = (max(0., 1 - far), far, R.get(k, lo), lo, hi)
    sc = float(100 * np.mean([v[0] for v in out.values()])); return (sc, out) if why else sc


def rate(g, lab):
    """Turn distances into likeness. 95 is the typical distance between two real singers, 90 the distance that only one pair in ten exceeds, and every 5 points lower is one more such step away."""
    return {k: float(np.clip(95 - 5 * (g[k] - lab["parts"][k][0]) / (lab["parts"][k][1] - lab["parts"][k][0]), 0, 100)) for k in g}


def human(x, soft=False):
    """The ear's verdict (tools/ear.py): the share of its checks that fall inside the range real singers cover. soft gives part credit for a near miss, so a search can climb."""
    import ear; c = ear.check(x, SR); m = c["metrics"]
    if not soft or not m: return float(c["score"])
    w = {k: ear.HUMAN[k][2] for k in m}; return float(100 * (1 - sum(w[k] * min(1., m[k]["far"] * 2) for k in m) / sum(w.values())))


def total(r):
    """One number. A third is likeness to the real singer part by part, a third the ear's checklist (tools/ear.py), a third the share of fine measures inside the human range. Without the ear's part, half and half."""
    like = float(np.mean([v for k, v in r.items() if k not in ("human", "real")])); return (like + r["human"] + r["real"]) / 3 if "human" in r else (like + r["real"]) / 2 if "real" in r else like


def score(a, b, lab=None, show=True, soft=False):
    """Likeness of voice a (a file or audio) to real voice b, part by part."""
    lab = lab or crowd(); x = load(a) if isinstance(a, str) else np.asarray(a); A = hear(x); B = hear(b if os.path.exists(b) else f"{ROOT}/singers/{b}.wav"); g = gap(A, B, traits(A)[0], traits(B)[0], lab["spread"]); r = rate(g, lab); r["human"] = human(x, soft); r["real"] = real(fine(x, A), lab)
    if show: print(f"{total(r):.0f}%  " + "  ".join(f"{k} {v:.0f}" for k, v in r.items()))
    return r


def tells(paths, lab=None, top=25):
    """What gives the built voice away: the fine measures where it falls outside every real singer, worst first."""
    lab = lab or crowd(); T = {}
    for f in paths:
        x = load(f) if isinstance(f, str) else f; sc, why = real(fine(x), lab, True)
        for k, v in why.items(): T.setdefault(k, []).append(v)
    rows = sorted(((np.mean([v[1] for v in vs]), k, np.mean([v[2] for v in vs]), vs[0][3], vs[0][4]) for k, vs in T.items()), reverse=True)
    for far, k, val, lo, hi in rows[:top]:
        if far > 0: print(f"  {k:22} built {val:8.2f}   real singers {lo:8.2f} to {hi:8.2f}   {far:.1f} ranges outside")
    return rows


# ---------- learning from the difference ----------
TRAIN = dict(f=["f1v", "f2v", "f5v", "f8v", "f3", "f7"], m=["m2v", "m6v", "m7v", "m11v", "m3", "m10"]); TEST = dict(f=["f4v", "f9v", "f6"], m=["m4v", "m5v", "m1"])  # the test singers are never searched on: they show whether what was learned carries over
THROAT = dict(mouth=(.85, 1.35), breath=(.03, 2.5), open=(.4, .8), bright=(1200, 7000), ring=(0, 1), rough=(.002, .03), lisp=(.7, 1.3), walls=(.6, 2.), centre=(40, 76))  # what a body may be, for the search
MANNER = dict(vib=(5, 120), rate=(4.6, 6.6), after=(0, .4), drift=(2, 25), scoop=(0, 2))
HABITS = dict(early=(0, .1), quick=(5, 14), damp=(.4, 1), sour=(0, 30), vib_start=(.3, 1), vib_grow=(.1, .6), vib_end=(.5, 1.1), hurry=(0, .25), vib_short=(.1, 1), vib_wander=(.05, .5), rate_wander=(.01, .12), sag=(0, .6), swell=(0, 6), peak=(.15, .6), ease=(0, 4),
              taper=(0, 10), uneven=(0, 4), waver=(0, 3), tremble=(0, 2), veil=(0, 1), sigh=(0, 5), loud_oct=(0, 18), bright_db=(0, 2.5), press=(0, .2), wander=(0, .08), flesh=(.008, .04), flicker=(0, .6), throb=(0, 3), glint=(0, .6), gape=(0, .06), squeeze=(0, .6))


def body(k, B=None, box=False):
    """The body the built voice uses for a singer: the woman's or the man's, by how high they sing."""
    B = B or {}; lab = crowd(); hi = lab["traits"][k]["centre"] > 57 if k in lab["traits"] else k[0] == "f"; return {**vocal.BODY, **vocal.BODIES[("mae" if hi else "sol") if box else ("ana" if hi else "leo")], **B.get("f" if hi else "m", {})}


def _try(job):
    """One singer, one way of singing, one set of numbers: how alike?"""
    import warnings; warnings.filterwarnings("ignore"); k, mode, B, H, soft = job; r = score(sing_like(k, body(k, B, box=(B or {}).get("box")), mode, H), k, show=False, soft=soft)
    if soft: r.pop("human")  # a search must not chase the ear's checklist: it climbs on likeness to the real singers only
    return total(r), r


def stand(B=None, H=None, who=None, show=True, soft=False):
    """Where the built voice stands: against each real singer, as a puppet (their pitch and loudness, our throat) and on its own (our performance too)."""
    from concurrent.futures import ProcessPoolExecutor
    who = who or TRAIN["f"] + TRAIN["m"] + TEST["f"] + TEST["m"]; jobs = [(k, m, B, H, soft) for k in who for m in ("puppet", "own")]
    with ProcessPoolExecutor(11) as ex: R = list(ex.map(_try, jobs))
    out = {}
    for (k, m, *_), (t, r) in zip(jobs, R): out.setdefault(k, {})[m] = dict(total=t, **r)
    if show:
        lab = crowd(); hs = {}
        for pr, v in lab["humans"].items():
            for k in pr.split("/"): hs.setdefault(k, []).append(v)
        print("singer   puppet  own   other humans   parts of own (and of puppet)")
        for k in who:
            o, p = out[k]["own"], out[k]["puppet"]; print(f"{k:7} {p['total']:5.0f}% {o['total']:4.0f}%   {np.median(hs.get(k, [0])):.0f}% ({min(hs.get(k, [0]))}-{max(hs.get(k, [0]))})   " + " ".join(f"{q} {o[q]:.0f}({p[q]:.0f})" for q in o if q != "total") + ("   test" if k in TEST["f"] + TEST["m"] else ""))
        for m in ("puppet", "own"): print(f"{m}: searched-on singers {np.mean([out[k][m]['total'] for k in who if k not in TEST['f'] + TEST['m']]):.1f}%, test singers {np.mean([out[k][m]['total'] for k in who if k in TEST['f'] + TEST['m']] or [0]):.1f}%")
    return out


def fit(rounds=6, what="all", box=False):
    """Search for the bodies and habits that bring the built voice closest to the real singers. Each round tries eleven changes to a few numbers on a fresh handful of singers and keeps the best if it beats the current numbers on those same singers.
    The state is kept between runs in the lab folder, so run it again to go on. `bake` then prints what to write into built.py."""
    from concurrent.futures import ProcessPoolExecutor
    f = f"{DIR}/fit.json"; S = json.load(open(f)) if os.path.exists(f) else dict(B=dict(f={}, m={}), H={}, step=.15, log=[]); rng = np.random.default_rng(len(S["log"]) + 1); os.makedirs(DIR, exist_ok=True); S["B"]["box"] = int(box)
    space = [("H", k, *v) for k, v in HABITS.items()] * (what != "throat") + [(s, k, *v) for s in "fm" for k, v in {**THROAT, **(MANNER if what != "throat" else {})}.items()]; modes = ("puppet",) if what == "throat" else ("own",) if what == "habit" else ("puppet", "own")
    def get(S, w, k): return (S["H"].get(k, built.HABIT[k]) if w == "H" else S["B"][w].get(k, body("f1" if w == "f" else "m1", box=S["B"].get("box"))[k]))
    with ProcessPoolExecutor(12) as ex:
        for r in range(rounds):
            t0 = time.time(); who = list(rng.choice(TRAIN["f"], 2, replace=False)) + list(rng.choice(TRAIN["m"], 2, replace=False)); C = [S]
            for _ in range(11 if len(modes) == 1 else 5):
                c = json.loads(json.dumps(dict(B=S["B"], H=S["H"])))
                for i in rng.choice(len(space), rng.integers(1, 6), replace=False):
                    w, k, lo, hi = space[i]; v = float(np.clip(get(S, w, k) + rng.normal() * S["step"] * (hi - lo), lo, hi)); (c["H"] if w == "H" else c["B"][w])[k] = round(v, 4)
                C.append(c)
            jobs = [(k, m, c["B"], c["H"], True) for c in C for k in who for m in modes]; R = [t for t, _ in ex.map(_try, jobs)]; n = len(who) * len(modes); sc = [float(np.mean(R[i * n:(i + 1) * n])) for i in range(len(C))]; b = int(np.argmax(sc))
            if b: S["B"], S["H"] = C[b]["B"], C[b]["H"]; S["step"] = min(.35, S["step"] * 1.15)
            else: S["step"] = max(.02, S["step"] * .85)
            S["log"].append([round(sc[0], 2), round(sc[b], 2)]); json.dump(S, open(f, "w"), indent=1); print(f"round {len(S['log'])}: {sc[0]:.2f} -> {sc[b]:.2f} on {' '.join(who)}  step {S['step']:.2f}  {time.time() - t0:.0f}s", flush=True)
    return S


def _fit1(job):
    import warnings; warnings.filterwarnings("ignore"); path, V, mode, known = job; r = score(sing_like(path, V, mode), path, show=False, soft=True)
    if not known: r = {k: v for k, v in r.items() if k not in ("mel", "mouth")}  # without the words, moment-by-moment comparison means nothing
    return total(r), r


def match(rec, name, rounds=6, box=False):
    """Fit a body to any isolated vocal and print it as a `body NAME ...` line for a score. Manner (how high it sits, vibrato, drift) is read straight off the recording; the throat (mouth size, breath, brightness...) is searched for."""
    from concurrent.futures import ProcessPoolExecutor
    path = rec if os.path.exists(rec) else f"{ROOT}/singers/{rec}.wav"; A = hear(path); T = traits(A)[0]; base = (("mae" if box else "ana") if T["centre"] > 57 else ("sol" if box else "leo")); V = dict(vocal.BODY, **vocal.BODIES[base]); V0 = dict(V); known = bool(words_of(path)); rng = np.random.default_rng(1)
    V["centre"] = round(T["centre"], 1); V["rate"] = round(float(np.clip(T["vib_rate"], 4.5, 7)), 2) if T["vib_share"] > .3 else V["rate"]
    for _ in range(2):  # sing, measure the built voice the same way, and correct
        t = traits(hear(sing_like(path, V, "own")))[0]; V["vib"] = round(float(np.clip(V["vib"] * T["vib_depth"] / max(t["vib_depth"], 5), 0, 150)), 1); V["drift"] = round(float(np.clip(V["drift"] * T["drift"] / max(t["drift"], 1), 1, 30)), 1)
    keys = [k for k in THROAT if k != "centre"]; step = .2
    with ProcessPoolExecutor(12) as ex:
        for r in range(rounds):
            C = [V]
            for _ in range(11):
                c = dict(V)
                for k in rng.choice(keys, rng.integers(1, 4), replace=False): lo, hi = THROAT[k]; c[k] = round(float(np.clip(V[k] + rng.normal() * step * (hi - lo), lo, hi)), 4)
                C.append(c)
            R = [t for t, _ in ex.map(_fit1, [(path, c, "puppet", known) for c in C])]; b = int(np.argmax(R)); V = C[b]; step *= 1.1 if b else .7; print(f"round {r + 1}: {R[0]:.1f} -> {R[b]:.1f}", flush=True)
        (tp, rp), (to, ro) = ex.map(_fit1, [(path, V, "puppet", known), (path, V, "own", known)])
    line = f"body {name} like={base} " + " ".join(f"{k}={V[k]:g}" for k in V if abs(V[k] - V0[k]) > 1e-9); print(line); print(f"as a puppet {tp:.0f}%, on its own {to:.0f}%" + ("" if known else "  (words unknown: sung on open vowels, so only colour, noise and manner were compared)"))
    with open(f"{ROOT}/research/voice/data/bodies.txt", "a") as f: f.write(f"# fitted to {os.path.basename(path)} by mimic.py match: puppet {tp:.0f}%, own {to:.0f}%\n{line}\n")
    return V


def held(A, least=.6):
    """What moves inside each held note: loudness, brightness and vibrato at ten points along it."""
    out = []; n2 = len(A["mel"]); tl = band(dict(mel=A["mel"]), 2000, 5000) - band(dict(mel=A["mel"]), 100, 1000); tl = np.interp(np.arange(len(A["p"])) / 2, np.arange(n2), tl); g = np.linspace(.02, .98, 10)
    for a, z, m in notes(A):
        n = z - a
        if n < least * HP: continue
        q = 100 * (A["p"][a:z] - m); w = blur(q - blur(q, .07 * HP), .015 * HP); env = np.sqrt(2 * blur(w * w, .09 * HP)); L = blur(A["lv"][a:z], .03 * HP); t = blur(tl[a:z], .03 * HP); i = (g * (n - 1)).astype(int); zc = np.flatnonzero(np.diff(np.sign(w)) > 0)
        rt = np.interp(np.arange(n), zc[1:], HP / np.maximum(np.diff(zc), 1)) if len(zc) > 3 else np.full(n, np.nan); c = slice(int(.1 * HP), n - int(.08 * HP)); fl = A["lv"][a:z] - blur(A["lv"][a:z], .1 * HP); ft = tl[a:z] - blur(tl[a:z], .1 * HP)
        out.append(dict(d=n / HP, level=L[i] - L.max(), bright=t[i] - np.median(t), depth=env[i], rate=rt[i], quick_level=fl[c].std(), quick_bright=ft[c].std(), slow_level=blur(A["lv"][a:z], .1 * HP)[c].std(), slow_bright=blur(tl[a:z], .1 * HP)[c].std(), drift=blur(q, .15 * HP)[c].std()))
    return out


def rules():
    """The numbers behind the habits in built.py: what real singers do, measured on singers/. Printed, and kept in research/voice/data/voice-lab.json under "rules"."""
    lab = crowd(); out = {}
    for nm, vib in (("with vibrato", True), ("straight tone", False)):
        P = people(vib=vib); R = [r for k in P for r in held(hear(f"{ROOT}/singers/{k}.wav"))]; md = lambda q: [round(float(v), 2) for v in np.nanmedian([r[q] for r in R], 0)] if np.ndim(R[0][q]) else round(float(np.median([r[q] for r in R])), 2)
        o = {q: md(q) for q in ("d", "level", "bright", "depth", "rate", "quick_level", "quick_bright", "slow_level", "slow_bright", "drift")}; o["traits"] = {q: round(float(np.median([lab["traits"][k][q] for k in P])), 3) for q in lab["spread"]}; out[nm] = o
        print(f"{nm}: {len(R)} held notes (0.6 s or longer, median {o['d']} s) from {len(P)} recordings. Along the note, at 2% ... 98% of its length:")
        for q, what in (("level", "loudness, dB under the note's peak"), ("bright", "brightness (2-5 kHz against under 1 kHz), dB from the note's middle"), ("depth", "vibrato depth, cents each way"), ("rate", "vibrato speed, Hz")): print(f"  {what}: " + " ".join(f"{v:g}" for v in o[q]))
        print(f"  inside a note: loudness moves {o['quick_level']} dB quickly and {o['slow_level']} dB slowly; brightness {o['quick_bright']} and {o['slow_bright']} dB; pitch drifts {o['drift']} cents")
        print("  habits (median): " + "  ".join(f"{q}={v:g}" for q, v in o["traits"].items()))
    J = json.load(open(WORDS)); lead = {}
    for k in J:
        for w, a, z, m, o in J[k]["words"]:
            c = syllables(say(w))[0][0]
            if o - a < .5: lead.setdefault(" ".join(c) or "(vowel)", []).append(o - a)
    out["lead"] = {c: round(float(np.median(v)), 3) for c, v in lead.items()}; print("seconds from the start of a word to the moment its vowel opens (the vowel is what lands on the beat): " + "  ".join(f"{c}={v:g}" for c, v in out["lead"].items()))
    lab["rules"] = out; json.dump(lab, open(LAB, "w"), indent=1); return out


def bake():
    """What the search found, as lines for built.py."""
    S = json.load(open(f"{DIR}/fit.json")); print("HABIT changes:", ", ".join(f"{k}={v:g}" for k, v in S["H"].items()))
    for s, nm in (("f", "mae" if S["B"].get("box") else "ana"), ("m", "sol" if S["B"].get("box") else "leo")): print(f"{nm}:", ", ".join(f"{k}={v:g}" for k, v in S["B"][s].items()))
    return S


if __name__ == "__main__":
    try:
        c = sys.argv[1] if len(sys.argv) > 1 else ""
        if c == "study": study(sys.argv[2])
        elif c == "crowd":
            lab = crowd(force=True); h = np.array(list(lab["humans"].values())); print(f"{lab['pairs']} pairs of real singers: likeness median {np.median(h):.0f}%, lowest tenth under {np.percentile(h, 10):.0f}%, lowest {h.min():.0f}%")
        elif c == "score": score(sys.argv[2], sys.argv[3])
        elif c == "sing-like":
            k = os.path.basename(sys.argv[2]).replace(".wav", ""); V = body(k) if len(sys.argv) < 4 else dict(vocal.BODY, **vocal.BODIES[sys.argv[3]]); os.makedirs(f"{ROOT}/sounds/lab", exist_ok=True)
            for m in ("puppet", "own"): y = sing_like(sys.argv[2], V, m); sf.write(f"{ROOT}/sounds/lab/{k}-{m}-v1-1.wav", y, SR, subtype="PCM_24"); print(f"{m:7} sounds/lab/{k}-{m}-v1-1.wav  ", end=""); score(y, sys.argv[2])
        elif c == "stand": stand(dict(box=1) if "box" in sys.argv else json.load(open(f"{DIR}/fit.json"))["B"] if "fit" in sys.argv else None, json.load(open(f"{DIR}/fit.json"))["H"] if "fit" in sys.argv else None)
        elif c == "fit": fit(int(sys.argv[2]) if len(sys.argv) > 2 else 6, sys.argv[3] if len(sys.argv) > 3 else "all", "box" in sys.argv)
        elif c == "bake": bake()
        elif c == "tells": tells(sys.argv[2:])
        elif c == "match": match(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 6, "box" in sys.argv)
        elif c == "rules": rules()
        elif c == "learn": learn()
        elif c == "ab": ab(sys.argv[2:] or None)
        else: raise ValueError(__doc__.split("\n")[1])
    except (ValueError, KeyError, OSError) as e: print(e, file=sys.stderr); sys.exit(1)
