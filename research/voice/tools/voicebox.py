"""The voice box: a second throat, built from measurements instead of drawn by hand. For every speech sound it knows how strong each overtone is and how much breath noise
lies between them, as averages measured over many real singers (research/voice/data/voice-tables.json: numbers only, no audio, made by `mimic.py learn`). It sings by adding overtones and noise.
built.py uses it for a body with box=1. A sound the tables have never met is borrowed from its nearest relative, so words outside what the singers sang are rougher."""
import json, os
import numpy as np
from numba import njit
from scipy.signal import stft, istft

SR = 44100; ROOT = os.path.abspath(os.path.join(__file__, "../../../.."))  # this file is in research/voice/tools: four steps up is the repository
TABLES = f"{ROOT}/research/voice/data/voice-tables.json"; HOP = 441; NG = 64; STATES = 4
GRID = 700 * (10 ** (np.linspace(2595 * np.log10(1 + 50 / 700), 2595 * np.log10(1 + 14000 / 700), NG) / 2595) - 1)  # 64 frequencies from 50 Hz to 14 kHz, closer together where the ear is sharper
KIN = dict(UW="OW", UH="OW", OY="OW", AA="AH", AE="EH", EY="EH", ER="AH", AO="OW", W="R", NG="N", V="DH", ZH="Z", SH="S", TH="F", HH="F", P="B", K="T", G="D", CH="JH")  # nearest relative of a sound the singers never sang
WOB = 1.; AIR = -6.; ROUGH = .15  # flutter of each overtone (dB at 4 kHz), noise level against what was measured (dB), and how uneven the fold swings are
SHARP = 1.3; DIP = 0.  # averaging many singers blurs each one's resonances and leaves too much noise between 1 and 5 kHz: how much to sharpen the peaks, and dB of noise to take out there
SWAY = .025; GLOW = 2.  # how far the resonances sway inside a held sound (share of their frequency), and dB the brightness comes and goes
_T = None


def tables():
    global _T
    if _T is None:
        if not os.path.exists(TABLES): raise ValueError("the voice box has not been taught yet: run mimic.py learn")
        _T = json.load(open(TABLES))
        for s in "fm":
            for p in _T[s].values(): p["h"] = np.array(p["h"], float); p["n"] = np.array(p["n"], float); p["v"] = np.array(p["v"], float)
    return _T


def shape(sex, ph, note):
    """What the tables say about one sound for this kind of singer at this pitch: overtone levels, noise levels and how voiced it is, at four moments through the sound."""
    T = tables()[sex]; ph = ph if ph in T else KIN.get(ph, "AH"); ph = ph if ph in T else "AH"; p = T[ph]; m = p["pitch"]
    if len(m) == 1 or note is None: return p["h"][0], p["n"][0], p["v"][0]
    i = int(np.clip(np.searchsorted(m, note) - 1, 0, len(m) - 2)); u = float(np.clip((note - m[i]) / (m[i + 1] - m[i] + 1e-9), 0, 1)); return p["h"][i] * (1 - u) + p["h"][i + 1] * u, p["n"][i] * (1 - u) + p["n"][i + 1] * u, p["v"][i] * (1 - u) + p["v"][i + 1] * u


def minphase(E):
    """The delay each frequency would have in a real tube with this response (rows of dB on a uniform grid): keeps each pulse of the voice compact instead of a click."""
    L = np.log(10) / 20 * E; full = np.concatenate([L, L[:, -2:0:-1]], 1); c = np.fft.ifft(full, axis=1).real; n = full.shape[1]; c[:, 1:n // 2] *= 2; c[:, n // 2 + 1:] = 0; return np.fft.fft(c, axis=1).imag[:, :E.shape[1]]


@njit(cache=True)
def _overtones(f0, A, TH, hop):
    n = len(f0); out = np.zeros(n); ph = 0.; K = A.shape[1]; cyc = np.zeros(n)
    for i in range(n):
        ph += 2 * np.pi * f0[i] / SR
        if ph > 2 * np.pi: ph -= 2 * np.pi
        cyc[i] = ph; j = i // hop; u = (i - j * hop) / hop; kmax = min(K, int(.45 * SR / max(f0[i], 30.))); s = 0.
        for k in range(kmax):
            a = A[j, k] * (1 - u) + A[j + 1, k] * u
            if a > 1e-7:
                d = TH[j + 1, k] - TH[j, k]; d -= 2 * np.pi * np.round(d / (2 * np.pi)); s += a * np.cos((k + 1) * ph + TH[j, k] + u * d)
        out[i] = s
    return out, cyc


def sing(segs, lead, n, f0, loud, V, seed=1, sex=None, track=None):
    """segs: (sound, start, end, note) in seconds on the performance's clock. f0 (Hz) and loud (dB around 0) come from the performer, one value per sample. V is the body.
    track (only for measuring): dict(h, n, v) of frame-by-frame levels to use instead of the tables."""
    rng = np.random.default_rng(seed); sex = sex or ("f" if V["centre"] > 57 else "m"); nf = n // HOP + 2; t = np.arange(nf) * HOP / SR - lead
    if track is None:
        ct = []; H = []; N = []; vz = []
        for ph, a, z, note in segs:
            h, nz, v = shape(sex, ph, note)
            for s in range(STATES): ct.append(a + (z - a) * (s + .5) / STATES); H.append(h[s]); N.append(nz[s]); vz.append(v[s])
        o = np.argsort(ct); ct = np.array(ct)[o]; H = np.array(H)[o]; N = np.array(N)[o]; vz = np.array(vz)[o]; sil = np.full(NG, -110.)
        ct = np.r_[ct[0] - .12, ct[0] - .06, ct, ct[-1] + .08, ct[-1] + .2]; H = np.vstack([sil, H[0] - 25, H, H[-1] - 25, sil]); N = np.vstack([sil, N[0] - 12, N, N[-1] - 12, sil]); vz = np.r_[0, vz[0], vz, vz[-1], 0]
        Eh = np.stack([np.interp(t, ct, H[:, g]) for g in range(NG)], 1); En = np.stack([np.interp(t, ct, N[:, g]) for g in range(NG)], 1); vo = np.interp(t, ct, vz)  # the mouth glides from each sound's shape to the next
        if SHARP != 1:
            from scipy.ndimage import gaussian_filter1d; sm = gaussian_filter1d(Eh, 6, axis=1); Eh = sm + SHARP * (Eh - sm)
        En = En - DIP * np.exp(-.5 * (np.log2(GRID / 2400) / .8) ** 2)[None] * np.clip(vo, 0, 1)[:, None]
    else:
        k = len(track["v"]); ix = np.clip(np.round((t + 0) * 100).astype(int), 0, k - 1); Eh = track["h"][ix]; En = track["n"][ix]; vo = track["v"][ix].astype(float)
    lf = loud[np.minimum(np.arange(nf) * HOP, n - 1)]; fm = f0[np.minimum(np.arange(nf) * HOP, n - 1)]
    r = V["mouth"] / (1.17 if sex == "f" else 1.); gw = GRID / r  # a longer or shorter throat slides every resonance down or up
    if abs(r - 1) > 1e-3: Eh = np.stack([np.interp(gw, GRID, e) for e in Eh]); En = np.stack([np.interp(gw, GRID, e) for e in En])
    up = np.clip(np.log2(GRID / 700) / np.log2(3200 / 700), 0, 1.6); Eh = Eh + (.68 * lf[:, None] + 6 * np.log2(V["bright"] / 2800)) * up[None] + V["ring"] * 5 * np.exp(-.5 * ((GRID - 3000) / 500) ** 2)[None]  # louder is brighter: 0.68 dB of upper tone for each dB, as measured
    En = En + 6 * np.log2(max(V["breath"], .02) / .3) * np.clip(vo, 0, 1)[:, None]  # a breathier body has more air between the overtones
    from scipy.ndimage import gaussian_filter1d as gb
    slow = lambda sec: (lambda u: u / (u.std() + 1e-9))(gb(rng.normal(size=nf), sec * SR / HOP)); sway = 1 + SWAY * .7 * (slow(.25) + slow(.06)); Eh = np.stack([np.interp(GRID / sway[j], GRID, Eh[j]) for j in range(nf)])  # a held mouth is never still: its resonances sway a few percent
    Eh = Eh + GLOW * .7 * (slow(.2) + slow(.05))[:, None] * up[None]  # and the brightness comes and goes: real singers move 2 to 3 dB inside one note
    Eh += lf[:, None]; En += lf[:, None] * np.clip(vo, 0, 1)[:, None]
    # overtones: sample the overtone levels at each multiple of the pitch, with the delay a real tube would give
    K = int(min(160, 13000 / max(30., np.percentile(fm, 5)))); uf = np.linspace(0, SR / 2, 513); EU = np.stack([np.interp(uf, GRID, e) for e in Eh]); PH = minphase(EU); kf = np.arange(1, K + 1)[None] * fm[:, None]
    A = np.zeros((nf, K)); TH = np.zeros((nf, K)); wob = WOB * rng.normal(size=(nf, K)) * np.clip(kf / 4000, .15, 1.5)  # no overtone holds still: each flutters, the high ones more
    for j in range(nf): A[j] = 10 ** ((np.interp(kf[j], GRID, Eh[j], right=-120) + wob[j]) / 20) * (kf[j] < 13500); TH[j] = np.interp(kf[j], uf, PH[j])
    A *= np.clip((vo - .25) / .5, 0, 1)[:, None]; jit = 1 + V["rough"] * ROUGH * np.interp(np.arange(n), np.arange(0, n, 300), rng.normal(size=len(range(0, n, 300)))); y, cyc = _overtones(f0 * jit, A, TH, HOP)
    # noise: shaped by the measured noise levels, and pulsing with the folds while they sound
    w = rng.normal(size=n + 2048); f, tt, X = stft(w, SR, nperseg=1024, noverlap=768); ti = np.clip(tt * SR / HOP - 1024 / HOP, 0, nf - 1); g = np.stack([np.interp(f, GRID, e, right=-120) for e in En]); gi = g[np.round(ti).astype(int)].T
    _, z = istft(X * 10 ** ((gi + AIR) / 20), SR, nperseg=1024, noverlap=768); z = z[1024:1024 + n]; vs = np.interp(np.arange(n), np.arange(nf) * HOP, np.clip(vo, 0, 1)); z = z * (1 + .6 * vs * np.cos(cyc + 2.))
    return y + z
