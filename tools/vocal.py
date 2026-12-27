"""The singer: reads a score of words and notes and performs it with the throat, as a sound set a song can play.
vocal.py write scores/NAME.txt | try "words" [BODY] [NOTE] | judge SET | bodies
Nothing here is a recording. A body is a few numbers about a throat; a performance is pitch, breath and timing decided note by note."""
import json, os, re, sys
import numpy as np, soundfile as sf
from scipy.fft import rfft, irfft, rfftfreq, next_fast_len
from scipy.signal import butter, sosfilt, sosfiltfilt
from phones import VOW, CON, say, syllables
from throat import sing, SR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def blur(x, s):
    """Smooth a control track as flesh would (a gaussian s samples wide), done in one transform so a long phrase takes milliseconds, not seconds."""
    x = np.asarray(x, float); p = int(4 * s) + 1; n = len(x)
    if n < 2 or s <= 0: return x.copy()
    y = np.pad(x, p, mode="symmetric" if p <= n else "edge"); m = next_fast_len(len(y), real=True); f = rfftfreq(m)
    return irfft(rfft(y, m) * np.exp(-2 * (np.pi * s * f) ** 2), m)[p:p + n]

# a body: mouth (1 is a grown man, 1.17 a woman: shorter throat, higher resonances), centre (the note it is comfortable on), breath (air leaking through),
# open (how long the folds stay apart: 0.45 pressed, 0.75 soft), bright (Hz: how hard the folds snap shut), vib (cents) at rate (Hz), after (seconds before vibrato starts),
# rough (uneven pulses), drift (cents of wandering), scoop (semitones it slides up into a phrase), ring (0-1: the 3 kHz shine trained singers have), speed (consonant length),
# lisp (where the hiss of s sits), walls (how soft the mouth is: above 1 the resonances are wider and the vowels less pointed),
# box (0-1: how much of each vowel is sung by the voice box, whose spectra were measured on real singers, instead of the drawn mouth)
# Measured on 38 real takes (mimic.py rules): women sit around note 64 and men around 52; vibrato is 60-67 cents each way at 5.7 Hz when a trained singer uses it and 15-17 cents of wobble is left when
# they try to sing straight; pitch drifts about 10 cents inside a note; a phrase starts within 20 cents of its note, not a slide of a semitone or more.
BODY = dict(mouth=1.0, centre=55, breath=.25, open=.58, bright=2600, vib=45, rate=5.7, after=.05, rough=.008, drift=10, scoop=.3, ring=.3, speed=1.0, lisp=1.0, walls=1.0, box=0)
BODIES = dict(
    ana=dict(mouth=1.17, centre=64, breath=.45, open=.66, bright=2900, vib=50, rate=5.8, scoop=.4),
    leo=dict(mouth=1.0, centre=52, breath=.25, open=.56, bright=2800, vib=45, rate=5.5),
    nox=dict(mouth=.92, centre=48, breath=.2, open=.5, bright=2100, vib=30, rate=5.1, rough=.014),
    wisp=dict(mouth=1.2, centre=66, breath=.9, open=.78, bright=2000, vib=17, rate=5.4, after=.3),
    belt=dict(mouth=1.12, centre=66, breath=.12, open=.46, bright=4200, vib=65, rate=5.9, ring=.7, scoop=.6),
    mae=dict(mouth=1.17, centre=64, breath=.3, bright=2800, vib=50, rate=5.8, scoop=.4, box=1),  # the voice box: vowels from spectra measured on real women
    sol=dict(mouth=1.0, centre=52, breath=.3, bright=2800, vib=45, rate=5.5, box=1),  # the same, from real men
)
# habits: how any trained singer performs, whatever the body. Measured on real singers with mimic.py (voice-lab.md has the numbers behind each).
# early: seconds before the vowel that the pitch starts to move. quick (Hz) and damp: how fast the folds reach a new note and how much they overshoot. sour: cents each note lands off the exact pitch.
# vib_start: share of the vibrato already there as a note begins. vib_grow: seconds it takes to open fully. vib_end: share left at the end of a long note. hurry: how much faster it beats by then. vib_least: notes shorter than this (s) get only vib_short of the vibrato. sag: semitones the pitch drops as the air runs out.
# swell, peak, taper: each note rises this many dB to its loudest at this share of its length, and a note before a silence falls away by taper dB. uneven: dB each note differs from its neighbours. waver: dB the loudness wanders inside a note.
# ease: dB a note loses between its loudest moment and its last tenth. tremble: dB of quick loudness movement. veil: octaves duller the tone is as a note starts and ends. sigh: how much more breath there is at those edges.
# throb, glint, gape: what each swing of vibrato does besides pitch: dB of loudness, octaves of brightness, and how far the folds open.
# loud_oct: dB louder per octave higher. bright_db: octaves the tone opens per 12 dB louder. press: how much the folds close per 10 dB. wander: share the mouth shape drifts while a note is held. flicker: octaves the brightness drifts. squeeze: how much polish evens out loud and soft.
HABIT = dict(early=.045, quick=9., damp=.6, sour=12., vib_start=.7, vib_grow=.3, vib_end=.75, hurry=.13, vib_least=.3, vib_short=.4, vib_wander=.3, rate_wander=.08, sag=.1,
             swell=3., peak=.35, ease=1.2, taper=4., uneven=1.5, waver=1.2, tremble=.8, veil=.25, sigh=1.5, loud_oct=10., bright_db=.8, press=.07, wander=.03, flesh=.013, flicker=.15, throb=.8, glint=.12, gape=.015, squeeze=.4)
TAKE = dict(body="ana", seed=1, gain=0, pan=0, late=0, harm=0, oct=0, loose=12)
SEM = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def midi(n):
    m = re.fullmatch(r"([A-G])([#b]?)(\d)", n)
    if not m: raise ValueError(f"a note is like C4, not '{n}'")
    return SEM[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]] + 12 * int(m[3]) + 12


def scale(key):
    m = re.match(r"([A-G])([#b]?)\s*(\w*)", key); r = SEM[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]]
    return [(r + s) % 12 for s in ([0, 2, 4, 5, 7, 9, 11] if m[3].lower().startswith("maj") else [0, 2, 3, 5, 7, 8, 10])]


def degree(m, steps, key):
    """Move a note up or down the key by scale steps: how a harmony is sung."""
    ok = sorted(scale(key)); notes = [o * 12 + s for o in range(11) for s in ok]; i = min(range(len(notes)), key=lambda i: abs(notes[i] - m)); return m + notes[i + steps] - notes[i]


def phrase(text, bpm):
    """word:NOTE:BEATS. Syllables are split with /, notes inside one syllable with ~. _:BEATS rests. ! is louder, ? softer."""
    out = []; t = 0.; b = 60 / bpm
    for tok in text.split():
        w, _, rest = tok.partition(":"); w = w.replace("_", " ") if w.startswith("{") else w
        if w == "_": t += float(rest) * b; continue
        notes, _, beats = rest.partition(":"); vel = 1.25 if w.endswith("!") else .75 if w.endswith("?") else 1.; w = w.rstrip("!?")
        if not notes or not beats: raise ValueError(f"write it as word:NOTE:BEATS, not '{tok}'")
        syl = syllables(say(w)); N = notes.split("/"); Bt = beats.split("/")
        if len(N) != len(syl) or len(Bt) != len(syl): raise ValueError(f"'{w}' has {len(syl)} syllables ({' | '.join(' '.join(o + [v] + c) for o, v, c in syl)}): give it {len(syl)} notes and lengths separated by /")
        for (o, v, c), nn, bb in zip(syl, N, Bt):
            ns = [midi(x) for x in nn.split("~")]; ds = [float(x) * b for x in bb.split("~")]
            if len(ns) != len(ds): raise ValueError(f"'{tok}': as many lengths as notes")
            out.append(dict(on=o, v=v, co=c, t=t, d=sum(ds), notes=list(zip(ns, ds)), vel=vel, word=w)); t += sum(ds)
    if not out: raise ValueError("the line has no words")
    return out


def perform(syl, V, seed=1, lead=.45, puppet=None):
    """One singer, one phrase. Returns audio that starts `lead` seconds before the first beat, for the breath and the first consonant.
    puppet (only for measuring, see mimic.py): dict(pitch=midi track, level=dB track, rate=frames a second) replaces this singer's own pitch and loudness with measured ones."""
    H = HABIT; rng = np.random.default_rng(seed); s = V["mouth"]; T = syl[-1]["t"] + syl[-1]["d"] + .35; n = int((lead + T) * SR); ix = lambda t: int(np.clip((t + lead) * SR, 0, n))
    F = np.zeros((6, n)); B = np.zeros((6, n)); av = np.zeros(n); asp = np.zeros(n); af = np.zeros(n); ffc = np.full(n, 3000.); fbw = np.full(n, 2000.); ab = np.zeros(n); dyn = np.zeros(n); edge = np.zeros(n)
    neutral = (500 * s, 1500 * s, 2500 * s); F[0], F[1], F[2] = neutral; B[0], B[1], B[2] = 70, 80, 100; F[3] = 3400 * s * (1 - .1 * V["ring"]); F[4] = 4300 * s * (1 - .16 * V["ring"]); F[5] = 5400 * s; B[3] = 160 - 80 * V["ring"]; B[4] = 200 - 90 * V["ring"]; B[5] = 320; nose = np.zeros(n)
    def mouth(a, z, f, bw=(70, 80, 100)):
        for k in range(3): F[k, a:z] = f[k] * (s if k else s ** .5 + .0 * s); B[k, a:z] = bw[k]
    def hiss(a, z, h, g=1.):
        af[a:z] = h[2] * g; ab[a:z] = h[3] * g; ffc[a:z] = h[0] * (s ** .7) * V["lisp"]; fbw[a:z] = h[1]
    def cons(c, t, nxt, g=1.):
        """Paint one consonant starting at t; returns when it ends. nxt is the vowel it leans toward."""
        p = CON[c]; k = p["kind"]; sp = V["speed"]; vf = [f * 1. for f in VOW[nxt][0]] if nxt else list(neutral)
        if k == "h":
            e = t + p["dur"] * sp; a, z = ix(t), ix(e); mouth(a, z, vf); asp[a:z] = 3 + 2 * V["breath"]; av[a:z] = .0; return e
        f = list(p["F"])
        if p.get("velar"): f[1] = max(1100, min(2300, vf[1] * 1.1)); f[2] = f[1] + 550
        if k == "glide":
            e = t + p["dur"] * sp; a, z = ix(t), ix(e); mouth(a, z, f); av[a:z] = .75 * g; return e
        if k == "nasal":
            e = t + p["dur"] * sp; a, z = ix(t), ix(e); mouth(a, z, f, (60, 300, 400)); av[a:z] = .45 * g; nose[a:z] = 1; return e
        if k == "fric":
            e = t + p["dur"] * sp; a, z = ix(t), ix(e); mouth(a, z, f); hiss(a, z, p["hiss"], g); av[a:z] = .45 * g if p["v"] else 0
            m = np.arange(z - a); fd = np.clip(np.minimum(m + 1, z - a - m) / min(.03 * SR, .3 * (z - a) + 1), 0, 1); af[a:z] *= fd; ab[a:z] *= fd; return e  # a hiss swells in and dies away, it never switches
        e1 = t + p["close"] * sp; e2 = e1 + p["burst"]; e3 = e2 + p["puff"] * sp; a, b_, c_, d_ = ix(t), ix(e1), ix(e2), ix(e3)  # a stop: shut, burst, puff of air
        mouth(a, c_, f, (60, 150, 200)); av[a:b_] = .12 * g if p["v"] else 0; hs = list(p["hiss"])
        if p.get("velar"): hs[0] = f[1] * 1.15
        hiss(b_, c_, hs, g); av[b_:c_] = .3 * g if p["v"] else 0
        if d_ > c_: mouth(c_, d_, vf); asp[c_:d_] = 3.5; av[c_:d_] = 0
        return e3
    def length(cs): return sum((CON[c].get("dur", 0) or CON[c]["close"] + CON[c]["burst"] / V["speed"] + CON[c]["puff"]) * V["speed"] for c in cs)
    notes = []; segs = []  # segs: every speech sound with its start and end, for the voice box
    for i, y in enumerate(syl):
        nx = syl[i + 1] if i + 1 < len(syl) and abs(syl[i + 1]["t"] - y["t"] - y["d"]) < .02 else None
        lo, lc, ln = length(y["on"]), length(y["co"]), length(nx["on"]) if nx else 0
        room = y["d"] - lc - ln; q = 1.
        if room < .07: q = max(.3, (y["d"] - .07) / max(1e-3, lc + ln)); room = y["d"] - (lc + ln) * q
        V_ = dict(V, speed=V["speed"] * q) if q < 1 else V; sv, V = V, V_
        fresh = i == 0 or syl[i - 1]["t"] + syl[i - 1]["d"] < y["t"] - .1
        t = y["t"] - length(y["on"]) * (1 if i == 0 or not (i and abs(syl[i - 1]["t"] + syl[i - 1]["d"] - y["t"]) < .02) else 1)
        for c in y["on"]: t_ = t; t = cons(c, t, y["v"], y["vel"] ** .5); segs.append((c, t_, t, None))
        t0 = y["t"]; t1 = t0 + max(.05, room); a, z = ix(t0), ix(t1); vw = VOW[y["v"]]
        if len(vw) == 1: mouth(a, z, vw[0])
        else:  # a gliding vowel: singers hold the first shape and move late
            g = min(.16, .45 * (t1 - t0)); m = ix(t1 - g); mouth(a, m, vw[0]); mouth(m, z, vw[1])
        av[a:z] = 1.; asp[a:z] = V["breath"]; t = t1
        segs.append((y["v"], t0, t1, y["notes"][0][0]))
        for c in y["co"]: t_ = t; t = cons(c, t, None, .8 * y["vel"] ** .5); segs.append((c, t_, t, None))
        V = sv; a, z = ix(y["t"] - lo), ix(max(t, y["t"] + y["d"] - ln * q)); m = z - a; e = np.zeros(m)
        if m > 8:  # in dB: a note opens, peaks about a third of the way in, eases, and falls away at its end; short notes do less of all this
            x = np.linspace(0, 1, m); k = min(1., m / SR / .5); e = -k * (H["swell"] * (1 - np.sin(np.pi / 2 * np.minimum(1, x / H["peak"]))) + H["ease"] * np.clip((x - H["peak"]) / (.9 - H["peak"]), 0, 1) + H["taper"] * (.5 if nx else 1) * np.clip((x - .8) / .2, 0, 1) ** 2)
            ts = np.arange(m) / SR; edge[a:z] = np.maximum(edge[a:z], k * np.maximum(np.clip(1 - ts / .15, 0, 1) * (1 if fresh else .5), np.clip(1 - (m / SR - ts) / .1, 0, 1) * (.5 if nx else 1)))  # the edges of a note are duller and breathier
        dyn[a:z] = e + 20 * np.log10(y["vel"]) + rng.normal() * H["uneven"]
        tt = y["t"]
        for mm, dd in y["notes"]: notes.append((tt, tt + dd, mm)); tt += dd
    last = ix(syl[-1]["t"] + syl[-1]["d"]); dyn[last:] = dyn[last - 1] if last else 0; first = ix(syl[0]["t"] - .2); dyn[:first] = dyn[first]
    # ---- pitch: the folds overshoot, wobble, drift and settle ----
    C = 1000; m = int((lead + T) * C); tg = np.zeros(m); tg[:] = notes[0][2] - V["scoop"]; ci = lambda t: int(np.clip((t + lead) * C, 0, m)); dep = np.zeros(m); hurry = np.zeros(m)
    for j, (a, z, mm) in enumerate(notes):
        fresh = j == 0 or a - notes[j - 1][1] > .15; i0, i1 = ci(a), ci(z); x = np.arange(i1 - i0) / C
        if fresh and j: tg[ci(notes[j - 1][1]):] = mm - V["scoop"]  # after a silence the voice comes in from a little below
        tg[ci(a - H["early"]):] = mm + rng.normal() * H["sour"] / 100
        open_ = np.clip((x - (V["after"] if fresh else 0)) / H["vib_grow"], 0, 1); d = max(z - a, .05)  # vibrato is already there as a note starts, opens fully in a third of a second, then narrows and quickens toward the end
        dep[i0:i1] = (H["vib_start"] + (1 - H["vib_start"]) * open_) * (1 - (1 - H["vib_end"]) * np.clip((x - .35) / max(d - .35, .05), 0, 1)) * (0 if fresh and V["after"] > 0 else 1) ** (x < V["after"]) * (1 if d > H["vib_least"] else H["vib_short"])
        hurry[i0:i1] = H["hurry"] * np.clip((x / d - .6) / .4, 0, 1)
    p = np.zeros(m); y_ = tg[0]; v = 0.; w = 2 * np.pi * H["quick"]
    for i in range(m): v += (w * w * (tg[i] - y_) - 2 * H["damp"] * w * v) / C; y_ += v / C; p[i] = y_
    slow = lambda k, sec: (lambda u: u / (u.std() + 1e-9))(blur(rng.normal(size=k), sec * (C if k == m else SR)))  # a slow random wander, of size 1
    e1 = ci(syl[-1]["t"] + syl[-1]["d"]); dep[e1 - 90:e1] *= np.linspace(1, 0, 90)[:len(dep[e1 - 90:e1])]; dep[e1:] = 0; dep = blur(dep, 40)
    rate = V["rate"] * (1 + H["rate_wander"] * slow(m, .3) + blur(hurry, 60)); vph = np.cumsum(rate) / C * 2 * np.pi + rng.uniform(0, 6.28)
    wob = np.sin(vph) * dep; p += wob * V["vib"] / 100 * (1 + H["vib_wander"] * slow(m, .4)) + slow(m, .16) * V["drift"] / 100
    end = ci(syl[-1]["t"] + syl[-1]["d"] - .1); p[end:] -= np.linspace(0, H["sag"], m - end) if m > end else 0  # the note sags as the air runs out
    if puppet:  # measured pitch and loudness move the throat instead
        q = np.asarray(puppet["pitch"], float); tq = np.arange(len(q)) / puppet["rate"]; ok = ~np.isnan(q); tc = np.arange(m) / C - lead; p = np.interp(tc, tq[ok], q[ok]); wob = np.clip((p - blur(p, 70)) * 100 / max(20, V["vib"]), -1.5, 1.5)
        dyn = np.interp(np.arange(n) / SR - lead, tq[ok], np.clip(np.asarray(puppet["level"], float)[ok], -25, 8))
    x = np.arange(n) / SR * C; pm = np.interp(x, np.arange(m), p); wb = np.interp(x, np.arange(m), wob); f0 = 440 * 2 ** ((pm - 69) / 12)
    # ---- smooth the mouth and the levels, as flesh would ----
    for k in range(3): F[k] = blur(F[k], H["flesh"] * SR) * (1 + H["wander"] * .7 * (slow(n, .25) + slow(n, .05))); B[k] = blur(B[k], .01 * SR)  # a held mouth is never quite still
    B[:3] *= V.get("walls", 1.); edge = blur(edge, .015 * SR)
    loud = blur(dyn, .02 * SR) + (0 if puppet else H["loud_oct"] * (blur(pm, .05 * SR) - V["centre"]) / 12 + H["waver"] * slow(n, .12) + H["tremble"] * slow(n, .03)); loud = np.clip(loud, -30, 12)  # dB: high notes are sung louder
    av = blur(av, .011 * SR); asp = blur(asp, .01 * SR); af = blur(af, .007 * SR); ab = blur(ab, .007 * SR)
    f0 = f0 * (1 - .03 * blur((av < .6) * (av > .05) * 1., .01 * SR))  # voiced consonants pull the pitch down a touch
    F[0] = F[0] + np.clip((av - .3) / .4, 0, 1) * np.maximum(0, f0 * 1.02 - F[0])  # sopranos open the jaw so the first resonance follows the note
    av = av * 10 ** (loud / 20); asp = asp * (1 + H["sigh"] * edge)
    # singing louder presses the folds together and opens the tone; vibrato moves both a little
    oq = np.clip(V["open"] - H["press"] * loud / 10 - H["gape"] * wb, .32, .85); tilt = np.clip(V["bright"] * 2 ** (H["bright_db"] * loud / 12 + H["glint"] * wb + H["flicker"] * .7 * (slow(n, .2) + slow(n, .04)) - H["veil"] * edge), 500, 9000); av = av * 10 ** (H["throb"] * wb / 20)
    # a breath before the phrase, and air escaping as it ends
    b0 = ix(syl[0]["t"] - length(syl[0]["on"]) - .34); b1 = ix(syl[0]["t"] - length(syl[0]["on"]) - .05)
    if b1 - b0 > 2000: e = np.sin(np.linspace(0, np.pi, b1 - b0)) ** 1.5; asp[b0:b1] += e * (1.2 + 2 * V["breath"])
    asp[last - int(.05 * SR):last + int(.12 * SR)] += V["breath"] * 3 * np.hanning(len(asp[last - int(.05 * SR):last + int(.12 * SR)]))
    perform.segs = segs
    if puppet and puppet.get("track") is not None: import voicebox; return voicebox.sing(segs, lead, n, f0, loud, V, seed, track=puppet["track"]), lead  # only for measuring: see mimic.py
    y = sing(f0, av, oq, tilt, asp, F, B, af, ffc, fbw, ab, V["rough"], V["rough"] * 4, seed, nose=blur(nose, .02 * SR))
    if V.get("box"):  # the voice box sings the vowels, from spectra measured on real singers (voicebox.py); the drawn mouth keeps the consonants, which is what makes the words clear
        import voicebox; w = np.zeros(n)
        for ph, a, z, _ in segs:
            if ph in VOW: w[ix(a + .015):ix(z - .015)] = 1
        w = blur(w, .012 * SR) * min(1., V["box"]); yb = voicebox.sing(segs, lead, n, f0, loud, V, seed); y = y * (1 - w) + yb * w * np.sqrt((y * y * w).sum() / ((yb * yb * w).sum() + 1e-12))
    return y, lead


def polish(x):
    x = sosfilt(butter(2, 90, "high", fs=SR, output="sos"), x); e = np.sqrt(blur(x * x, .012 * SR) + 1e-9); pk = np.percentile(e, 98) + 1e-9
    x = x * (np.maximum(e, .08 * pk) / pk) ** -HABIT["squeeze"]; return x / (np.percentile(np.abs(x), 99.9) + 1e-9) * .5


def write(path):
    bpm = 120.; key = "A minor"; cur = None; S = {}; st = os.path.splitext(os.path.basename(path))[0]; own = {}
    for no, l in enumerate(open(path), 1):
        l = re.sub(r"(^|\s)#.*", "", l).strip()
        if not l: continue
        w = l.split()
        try:
            if w[0] == "bpm": bpm = float(w[1])
            elif w[0] == "key": key = " ".join(w[1:])
            elif w[0] == "body":  # body NAME like=ana breath=0.6: a singer of your own
                d = dict(a.split("=") for a in w[2:]); base = dict(BODY, **BODIES.get(d.pop("like", ""), {}), **own.get(d.get("like", ""), {}))
                if set(d) - set(BODY): raise ValueError(f"a body has: {', '.join(BODY)}")
                own[w[1]] = dict(base, **{k: float(v) for k, v in d.items()})
            elif w[0] == "sound": cur = w[1]; S[cur] = dict(lines=[], takes=[])
            elif cur is None: raise ValueError("start with: sound NAME")
            elif w[0] == "take":
                d = dict(a.split("=") for a in w[1:])
                if set(d) - set(TAKE): raise ValueError(f"a take has: {', '.join(TAKE)}")
                t = dict(TAKE, **{k: v if k == "body" else float(v) for k, v in d.items()})
                if t["body"] not in BODIES and t["body"] not in own: raise ValueError(f"no body '{t['body']}'. Bodies: {', '.join([*BODIES, *own])}")
                S[cur]["takes"].append(t)
            elif w[0].startswith("@"): S[cur]["lines"].append((float(w[0][1:]) * 60 / bpm, phrase(" ".join(w[1:]), bpm), " ".join(x.split(":")[0].strip("!?") for x in w[1:] if not x.startswith("_"))))
            else: raise ValueError("a line starts with @BEAT, take, sound, body, bpm or key")
        except (ValueError, IndexError) as e: raise ValueError(f"{path} line {no}: {e}")
    os.makedirs(f"{ROOT}/sounds/{st}", exist_ok=True); words = {}
    for f in os.listdir(f"{ROOT}/sounds/{st}"):
        if f.endswith(".wav"): os.remove(f"{ROOT}/sounds/{st}/{f}")
    for nm, d in S.items():
        if not d["lines"]: raise ValueError(f"sound {nm} has no lines")
        L = max(at + s[-1]["t"] + s[-1]["d"] for at, s, _ in d["lines"]) + 1.2; y = np.zeros((int(L * SR), 2))
        for k, t in enumerate(d["takes"] or [dict(TAKE)]):
            V = dict(BODY, **BODIES.get(t["body"], {}), **own.get(t["body"], {})); rng = np.random.default_rng(int(t["seed"]) * 77 + k)
            for j, (at, syl, _) in enumerate(d["lines"]):
                sy = [dict(s, notes=[((degree(m, int(t["harm"]), key) if t["harm"] else m) + 12 * int(t["oct"]), dd) for m, dd in s["notes"]], t=s["t"] + (rng.normal() * t["loose"] / 1000 if k else 0)) for s in syl]
                x, lead = perform(sy, V, int(t["seed"]) * 131 + j * 7 + k); x = polish(x) * 10 ** (t["gain"] / 20); i = int((at - lead + t["late"] / 1000) * SR)
                if i < 0: x = x[-i:]; i = 0
                x = x[:len(y) - i]; a = (t["pan"] + 1) * np.pi / 4; y[i:i + len(x), 0] += x * np.cos(a) * 1.414; y[i:i + len(x), 1] += x * np.sin(a) * 1.414
        y *= .8 / max(.8, np.abs(y).max()); sf.write(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav", y, SR, subtype="PCM_24"); words[nm] = " ".join(t for _, _, t in d["lines"]); print(f"{st}/{nm}: {len(d['lines'])} lines, {len(d['takes']) or 1} takes, {L * bpm / 60:.1f} beats")
    json.dump(words, open(f"{ROOT}/sounds/{st}/words.json", "w"))


def heard(x, sr=SR):
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    global _w; _w = globals().get("_w") or WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
    s, _ = _w.transcribe(resample_poly(x, 160, 441).astype("f4"), language="en", beam_size=5, condition_on_previous_text=False); return " ".join(t.text.strip() for t in s)


def match(a, b):
    import difflib
    p = lambda t: re.sub(r"[^a-z ]", "", t.lower()).split(); return difflib.SequenceMatcher(None, p(a), p(b)).ratio()


def judge(st):
    """Can a listener that has never seen the words make them out? Speech-to-text hears each sound and the share of words it got is printed."""
    W = json.load(open(f"{ROOT}/sounds/{st}/words.json")); tot = []
    for nm, t in W.items():
        x, _ = sf.read(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav"); h = heard(x.mean(1)); r = match(t, h); tot.append(r); print(f"{nm}: {r:.0%}  wrote: {t} | heard: {h}")
    print(f"words understood: {np.mean(tot):.0%}")


def attempt(text, body="ana", note="A3", out=None):
    """Sing or say a plain sentence on one note, to test a body or a word."""
    V = dict(BODY, **BODIES[body]); syl = phrase(" ".join(f"{w}:{'/'.join([note] * len(syllables(say(w))))}:{'/'.join(['0.8'] * len(syllables(say(w))))}" for w in text.split()), 120); x, _ = perform(syl, V); x = polish(x)
    if out: sf.write(out, x, SR, subtype="PCM_24")
    return x


if __name__ == "__main__":
    try:
        c = sys.argv[1]
        if c == "write": write(sys.argv[2])
        elif c == "judge": judge(sys.argv[2])
        elif c == "bodies": print("\n".join(f"{k}: {v}" for k, v in BODIES.items()))
        elif c == "try": x = attempt(*sys.argv[2:5], out=f"{ROOT}/sounds/lab/try-v1-1.wav"); h = heard(x); print(f"heard: {h} ({match(sys.argv[2], h):.0%})")
        else: raise ValueError("vocal.py write SCORE | try \"words\" [BODY] [NOTE] | judge SET | bodies")
    except (ValueError, KeyError, OSError) as e: print(e, file=sys.stderr); sys.exit(1)
