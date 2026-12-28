"""The throat: a singing voice built from nothing. A larynx makes pulses, a mouth of moving resonances shapes them, and noise makes the consonants.
No recordings and no voice models are used. built.py decides what it sings; this file only makes the sound.
ENDED: rated 1 to 2 of 5. Kept as research (research/voice/notes/voice-lab.md); nothing in the studio uses it."""
import numpy as np
from numba import njit
from scipy.ndimage import maximum_filter1d

SR = 44100
# how loud each kind of noise is next to the voice. Set by measuring real singers: an S is about 9 dB under the vowel beside it, not level with it
BREATH = .05; SIGH = .007; HISS = .30; FLAT = .09
DAMP = 2.5   # open folds let the sound leak down into the lungs: the first resonance rings this much shorter while they are apart
SKEW = 25.   # folds held closer together let each puff of air build slowly and cut it off hard, which is a firmer, brighter voice: this is how much
SKMAX = 7.   # the most lopsided a puff gets, however hard the folds press
TIGHT = .6    # how little of the sound the walls of the mouth soak up: lower rings longer after each pulse
DRIFT = 1.   # nothing in a throat holds still: brightness, loudness, breath and the mouth's shape wander a little all the time, even inside one held note
AIR = .35; FIZZ = .08     # above 5 kHz a mouth is no longer a simple pipe and lets the snap of the folds straight through: without this a voice has nothing up there and sounds shut in a box


def sing(f0, av, oq, tilt, asp, F, B, af, ffc, fbw, ab, jitter, shimmer, seed, nose=None):
    """f0 Hz, av voice level, oq how long the folds stay open (0.4 pressed, 0.8 breathy), tilt Hz (how fast the folds snap shut: lower is duller),
    asp breath noise, F and B the mouth's resonances and their widths (rows), af/ffc/fbw a hiss with a pitch and width, ab a flat hiss,
    nose 0-1 how far the passage to the nose is open (m, n, ng and the vowels beside them)."""
    n = len(f0); c = lambda x: np.ascontiguousarray(x, dtype=np.float64)
    av = _ease(c(av), 6.5, 4.5); asp = _ease(c(asp), 7., 4.5); af0, ab0 = c(af), c(ab); af = _ease(af0, 6.5, 4.5); ab = _ease(ab0, 6.5, 4.5)  # nothing a body does starts or stops like a switch
    h = af0 + ab0; on = np.flatnonzero((h > 1e-6) & (h > .8 * maximum_filter1d(h, int(.08 * SR))))  # the tongue is already in place for a hiss before any air comes, and stays until it has died away
    if len(on): k = np.clip(np.searchsorted(on, np.arange(n)), 1, len(on) - 1) if len(on) > 1 else np.zeros(n, int); k = np.where(np.abs(on[k - 1] - np.arange(n)) < np.abs(on[k] - np.arange(n)), k - 1, k) if len(on) > 1 else k; ffc = c(ffc)[on[k]]; fbw = c(fbw)[on[k]]
    k = av > .3 * av.max(); up = float(np.clip(np.sqrt(np.median(f0[k]) / 160), .7, 2.)) if k.any() else 1.  # a high voice makes more pulses a second, so it is louder: its consonants keep up, as they do in real singers
    return _sing(c(f0), c(av), c(oq), c(tilt), c(asp), c(F), c(B), c(af), c(ffc), c(fbw), c(ab), np.zeros(n) if nose is None else c(nose), float(jitter), float(shimmer), int(seed), BREATH, SIGH * up, HISS * up, FLAT * up, DAMP, AIR, FIZZ, SKEW, SKMAX, DRIFT, TIGHT)


@njit(cache=True)
def _ease(x, up, down):
    """Hold a level to the rates real singers stay within: at most `up` dB louder and `down` dB quieter per 5 ms. A rise starts early so it still arrives on time."""
    n = len(x); fl = 1e-3 * x.max() + 1e-9; y = np.maximum(x, fl); ru = 10 ** (up / 20 / (.005 * SR)); rd = 10 ** (down / 20 / (.005 * SR))
    for i in range(n - 2, -1, -1): y[i] = max(y[i], y[i + 1] / ru)
    for i in range(1, n): y[i] = max(y[i], y[i - 1] / rd)
    return y - fl


@njit(cache=True)
def _band(f, w):
    """A filter that passes a band w Hz wide around f and nothing at the very bottom or top."""
    f = min(max(f, 120.), SR * .44); w0 = 2 * np.pi * f / SR; al = np.sin(w0) * max(w, 50.) / (2 * f); return al / (1 + al), 2 * np.cos(w0) / (1 + al), -(1 - al) / (1 + al)


@njit(cache=True)
def _sing(f0, av, oq, tilt, asp, F, B, af, ffc, fbw, ab, nose, jitter, shimmer, seed, BREATH, SIGH, HISS, FLAT, DAMP, AIR, FIZZ, SKEW, SKMAX, DRIFT, TIGHT):
    n = len(f0); K = F.shape[0]; out = np.zeros(n); np.random.seed(seed)
    ph = 0.; jit = 0.; shim = 1.; jn = 0.; sn = 0.; lp = 0.; tl = .5; dtl = 0.; flut = 0.; g = 0.; ug = 0.
    y1 = np.zeros(K); y2 = np.zeros(K); b = np.zeros(K); c = np.zeros(K); db = np.zeros(K); dc = np.zeros(K); cs = 0.; dcs = 0.; bw = 80.; dbw = 0.
    w0 = 2 * np.pi * 5000. / SR; al = np.sin(w0) / 1.414; ta = (1 + np.cos(w0)) / 2 / (1 + al); tb = 2 * np.cos(w0) / (1 + al); tc = -(1 - al) / (1 + al); t1 = 0.; t2 = 0.; v1 = 0.; v2 = 0.; sk = 2.; un = 6.75
    # the nose: one resonance of its own at 270 Hz and a gap that opens above it as the passage opens
    pc = -np.exp(-2 * np.pi * 100. / SR); pb = 2 * np.exp(-np.pi * 100. / SR) * np.cos(2 * np.pi * 270. / SR); pa = 1 - pb - pc; p1 = 0.; p2 = 0.; x1 = 0.; x2 = 0.
    ga = 0.; gb = 0.; gc = 0.; ha = 0.; hb = 0.; hc = 0.; q1 = 0.; q2 = 0.; r1 = 0.; r2 = 0.; z1 = 0.; z2 = 0.; s1 = 0.; s2 = 0.; al = 0.; ah = 0.; fl = 0.; fh = 0.
    wt = 0.; wa = 0.; wb = 0.; w1 = 0.; w2 = 0.; kd = 1 - np.exp(-2 * np.pi * 4. * 8 / SR); amp = 1.; damp = 0.; bre = 1.; dbre = 0.; sf = 0.
    ka = 1 - np.exp(-2 * np.pi * 350. / SR); kh = 1 - np.exp(-2 * np.pi * 6000. / SR); kf = 1 - np.exp(-2 * np.pi * 900. / SR); kg = 1 - np.exp(-2 * np.pi * 9000. / SR); kw = 1 - np.exp(-2 * np.pi * 9. / SR)
    for i in range(n):
        if i % 8 == 0:  # where the mouth will be 8 samples on; in between it glides there, so nothing steps
            j = min(i + 8, n - 1); wt += kd * (21 * np.random.randn() - wt); wa += kd * (21 * np.random.randn() - wa); wb += kd * (21 * np.random.randn() - wb); w1 += kd * (21 * np.random.randn() - w1); w2 += kd * (21 * np.random.randn() - w2)
            for k in range(1, K):
                nc = -np.exp(-2 * np.pi * B[k, j] * TIGHT / SR); nb = 2 * np.exp(-np.pi * B[k, j] * TIGHT / SR) * np.cos(2 * np.pi * min(F[k, j] * (1 + .02 * DRIFT * (w2 if k == 1 else -w2 if k == 2 else 0.)), SR * .45) / SR)
                if i == 0: b[k] = nb; c[k] = nc
                db[k] = (nb - b[k]) / 8; dc[k] = (nc - c[k]) / 8
            sf = max(.4, min(1., av[j] * 2.))  # a voice that is only just sounding (starting, stopping, humming behind closed lips) has soft-edged pulses, never sharp ones
            ncs = np.cos(2 * np.pi * min(F[0, j] * (1 + .025 * DRIFT * w1), SR * .45) / SR); ntl = 1 - np.exp(-2 * np.pi * min(12000., 2 * tilt[j] * 2 ** (.4 * DRIFT * wt)) * sf / SR)
            namp = 1 + .03 * DRIFT * wa; nbre = 2 ** (.5 * DRIFT * wb)
            if i == 0: cs = ncs; bw = B[0, 0]; tl = ntl; amp = namp; bre = nbre
            dcs = (ncs - cs) / 8; dbw = (B[0, j] - bw) / 8; dtl = (ntl - tl) / 8; damp = (namp - amp) / 8; dbre = (nbre - bre) / 8
            sk = min(SKMAX, max(2., 2 + SKEW * (.8 - oq[i]))); un = (sk + 1) / (sk / (sk + 1)) ** sk
            ga, gb, gc = _band(ffc[i] - .35 * fbw[i], .8 * fbw[i]); ha, hb, hc = _band(ffc[i] + .35 * fbw[i], .8 * fbw[i])
        for k in range(1, K): b[k] += db[k]; c[k] += dc[k]
        cs += dcs; bw += dbw; tl += dtl; amp += damp; bre += dbre
        z = np.random.randn(); flut += kw * (z * .06 - flut)  # the slow unsteadiness every larynx has: about 2 cents, never the same twice
        dt = f0[i] * (1 + jit + flut) / SR; ph += dt
        if ph >= 1:  # a new pulse: each differs a little from the last in length, strength and shape, and neighbours differ less than strangers
            ph -= 1; jn = .6 * jn + .8 * np.random.randn(); sn = .6 * sn + .8 * np.random.randn(); jit = jn * jitter; shim = 1 + sn * shimmer
        o = min(.95, oq[i]); x = ph / o
        if x < 1: xn = x ** (sk - 1); g = sk * xn - (sk + 1) * xn * x; ug = xn * x * (1 - x) * un  # air flow through the folds, as its slope: a slow rise, a sudden shut. ug is the flow itself, 0 to 1
        else: g = 0.; ug = 0.
        d = ph - o
        if 0 <= d < dt: u = d / dt; g -= .5 * (1 - u) ** 2
        elif -dt <= d < 0: u = d / dt; g += .5 * (u + 1) ** 2
        lp += tl * (av[i] * amp * shim * g - lp)  # the folds do not shut in an instant: this rounds the corner, and is what makes a voice soft or bright
        vo = min(1., av[i] * 2.5); leak = min(1., asp[i] * .5); wide = vo * ug + (1 - vo) * leak  # how open the way down to the lungs is right now
        al += ka * (z - al); ah += kh * (z - al - ah)  # breath is air tearing past the folds: no rumble, little fizz, and it comes in puffs with each pulse
        br = asp[i] * bre * ah * (vo * (.25 + .75 * ug) * BREATH + (1 - vo) * SIGH); v = lp * 1.6 + br
        if nose[i] > .002:
            zf = 270. + 230. * nose[i]; zc = -np.exp(-2 * np.pi * 100. / SR); zb = 2 * np.exp(-np.pi * 100. / SR) * np.cos(2 * np.pi * zf / SR); za = 1 - zb - zc
            w = (v - zb * x1 - zc * x2) / za; x2 = x1; x1 = v; v = pa * w + pb * p1 + pc * p2; p2 = p1; p1 = v
        else: x2 = x1; x1 = v; p2 = p1; p1 = v
        w = lp * 1.6 * min(1., 4 * av[i] * av[i]) + 1.2 * br + ah * 1.8 * av[i] * bre * (.25 + .75 * ug) * FIZZ; top = ta * (w - 2 * v1 + v2) + tb * t1 + tc * t2; v2 = v1; v1 = w; t2 = t1; t1 = top
        r = np.exp(-np.pi * bw * (1 + DAMP * wide) / SR); b0 = 2 * r * cs; c0 = -r * r
        y = (1 - b0 - c0) * v + b0 * y1[0] + c0 * y2[0]; y2[0] = y1[0]; y1[0] = y; v = y
        for k in range(1, K):
            y = (1 - b[k] - c[k]) * v + b[k] * y1[k] + c[k] * y2[k]; y2[k] = y1[k]; y1[k] = y; v = y
        # consonant noise is made at the teeth and lips, in front of the mouth's resonances. With the voice on (z, v) it comes in puffs too
        e = np.random.randn(); q = ga * (e - z2) + gb * q1 + gc * q2; z2 = z1; z1 = e; q2 = q1; q1 = q; h = ha * (q - s2) + hb * r1 + hc * r2; s2 = s1; s1 = q; r2 = r1; r1 = h
        fl += kf * (e - fl); fh += kg * (e - fl - fh)
        out[i] = v + top * AIR + (af[i] * h * HISS + ab[i] * fh * FLAT) * (1 - .6 * vo * (1 - ug))
    return out
