"""The booth: turns a dry sung voice into a record-ready one, the way a vocal producer would. Every stage is written here.
booth.py run CHAIN_OR_SPEC IN.wav OUT.wav [bpm] | chains | set SET CHAIN [bpm] | measure FILE [DRY] | prove [FILE] | curves
A chain is text: stages in order, each `name`, `name=amount` or `name=amount,control:value`, e.g.
  lead: clean deess=0.6 level=0.7 tone=auto warmth=0.2 space=plate:0.18,delay:0.1
A chain name can start a spec and be adjusted after it: "lead warmth=0.4 space=plate:0.3" changes those two stages, "lead space=off" drops one.
Your own chains go in recipes/booth.txt, one `name: spec  # when to use it` per line."""
import inspect, os, re, shutil, sys, time
from functools import lru_cache
import numpy as np, soundfile as sf
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.ndimage import gaussian_filter1d as blur, maximum_filter1d as hold, median_filter, minimum_filter1d as dip, uniform_filter1d as box
from scipy.signal import butter, fftconvolve, istft, resample_poly, sosfiltfilt, stft, welch

SR, H = 44100, 44  # H: levels and gains are worked out once per millisecond
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTES = []  # things a stage wants the person running it to know
db = lambda p: 10 * np.log10(np.maximum(p, 1e-12))
amp = lambda d: 10 ** (np.asarray(d) / 20)
rms = lambda v: float(np.sqrt(np.mean(np.square(v)) + 1e-20))
F3 = 80 * 2 ** (np.arange(24) / 3)  # thirds of an octave, 80 Hz to 16 kHz
# What a finished pop lead looks like over a whole song: dB in each third of an octave (80 Hz up), relative to the whole voice.
# Made by `booth.py curves`: the middle of the real dry singers of each sex, then the usual producer moves on top
# (rumble gone, 1.5 dB out of the mud at 300, 2 dB of presence at 4 kHz, 3.5 dB of air from 10 kHz).
CURVES = dict(
    male=[-44.5, -34.5, -23.5, -19.0, -18.0, -16.5, -15.0, -12.0, -9.5, -10.5, -13.0, -14.5, -13.5, -12.5, -13.0, -13.5, -19.0, -28.0, -31.5, -31.0, -32.5, -36.0, -40.5, -44.0],  # from 20 singers
    female=[-50.5, -52.5, -56.5, -53.0, -37.0, -19.0, -12.0, -9.5, -9.0, -11.0, -12.5, -13.5, -13.0, -11.0, -12.0, -14.0, -16.0, -21.0, -28.0, -30.5, -30.5, -32.0, -35.5, -39.5],  # from 18 singers
)
BANDS = dict(low=(80, 250), mud=(250, 500), body=(500, 2000), presence=(2000, 5000), bite=(5000, 10000), air=(10000, 16000))


# ---- small tools every stage shares

def load(path):
    x, sr = sf.read(path, always_2d=True, dtype="float64")
    if sr != SR: x = resample_poly(x, SR, sr, axis=0)
    return np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2].copy()


def save(path, x):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); sf.write(path, x, SR, subtype="PCM_24")


def filt(x, lo=None, hi=None, order=2):
    """Keep what is between lo and hi (Hz), without moving anything in time."""
    w, kind = ([lo, hi], "band") if lo and hi else (lo, "high") if lo else (hi, "low")
    return sosfiltfilt(butter(order, w, kind, fs=SR, output="sos"), x, axis=0)


def lev(x, ms=5):
    """Level in dB, one value per millisecond, smoothed over ms."""
    n = len(x) // H; return db(blur((x[:n * H] ** 2).reshape(n, -1).mean(1), ms * SR / 1000 / H))


up = lambda c, n: np.interp(np.arange(n), np.arange(len(c)) * H + H / 2, c)  # per-millisecond curve back to samples
sung = lambda L, under=30: L > np.percentile(L, 95) - under  # the moments somebody is singing


def loudness(x):
    L = lev(x, 50); return float(db(np.mean(10 ** (L[sung(L)] / 10))))


keep = lambda x, y: y * amp(loudness(x) - loudness(y))  # y, as loud as x was
pan = lambda p: (np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4))


def beat(note, bpm):
    """Seconds for a note length: 1/4, 1/8, 1/8d (dotted), 1/8t (triplet), or a plain number of milliseconds."""
    m = re.fullmatch(r"(\d+)/(\d+)([dt]?)", str(note))
    return 240 / bpm * int(m[1]) / int(m[2]) * {"": 1, "d": 1.5, "t": 2 / 3}[m[3]] if m else float(note) / 1000


def shape(x, curve):
    """Gentle EQ: curve(Hz) gives dB. Done on the whole take at once, so nothing shifts in time."""
    n = len(x); N = next_fast_len(n + 4096, real=True); f = np.maximum(rfftfreq(N, 1 / SR), 1)
    return irfft(rfft(x, N, axis=0) * amp(curve(f))[:, None], N, axis=0)[:n]


bell = lambda f, at, gain, wide=1.0: gain * np.exp(-.5 * (np.log2(f / at) / (wide / 2)) ** 2)  # wide in octaves
shelf = lambda f, at, gain: gain / (1 + (at / f) ** 3)  # everything above `at` moves by gain


def spectrum(x):
    """Long-term spectrum of the sung parts: dB in each third of an octave, relative to the whole voice."""
    m = x.mean(1) if x.ndim > 1 else x; m = m[sung(up(lev(m, 20), len(m)))]; f, P = welch(m, SR, nperseg=4096)
    return np.array([db(P[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].sum() / P[(f > 70) & (f < 18000)].sum()) for c in F3])


def read(m, pos):
    """The sound at fractional sample positions: a tape head that can speed up and slow down."""
    i = np.floor(pos).astype(int); t = pos - i; g = lambda k: m[np.clip(i + k, 0, len(m) - 1)]; a, b, c, d = g(-1), g(0), g(1), g(2)
    return np.where(pos < 0, 0, b + .5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))))


def wander(n, lo, hi, seed):
    """A curve that wanders at random between lo and hi times a second, never repeating; its average size is 1."""
    k = n // H + 400; w = sosfiltfilt(butter(2, [lo, hi], "band", fs=SR / H, output="sos"), np.random.default_rng(int(seed)).standard_normal(k + 4000))[2000:2000 + k]
    return up(w / rms(w), n + 400 * H)[200 * H:200 * H + n]


def drift(n, lo, hi, cents, seed):
    """A delay in samples that wanders so the pitch moves by `cents` on average. Time and pitch drift together, as they do in a second take."""
    w = wander(n, lo, hi, seed); return w * cents / max(rms(1200 / np.log(2) * np.gradient(w)), 1e-12)


def contour(mag, fine=40):
    """The outline of a spectrum (the mouth), with the harmonics (the note) smoothed away."""
    c = irfft(np.log(mag + 1e-9), axis=0); c[fine:-fine] = 0; return rfft(c, axis=0).real


def notes(x, at=None):
    """The sung note in Hz at each of the sample positions `at` (default: the 40 loudest moments); nan where there is no note."""
    m = filt(x.mean(1) if x.ndim > 1 else x, 60, 1200); L = lev(m, 30); out = []
    for i in (np.argsort(L)[::-1][::max(1, len(L) // 400)][:40] * H if at is None else at):
        g = m[i:i + 4096]; a = irfft(np.abs(rfft(g * np.hanning(len(g)), 8192)) ** 2)[:1000] if len(g) == 4096 else np.zeros(1000)
        k = 73 + int(np.argmax(a[73:735] > .85 * a[73:735].max())); k += int(np.argmax(a[k:k + 12]))  # the first strong peak, so it does not land an octave down
        out.append(SR / (k + (a[k - 1] - a[k + 1]) / (2 * (a[k - 1] - 2 * a[k] + a[k + 1]) + 1e-20)) if a[k] > .4 * a[0] > 0 else np.nan)
    return np.array(out)


def pitch(x): f = notes(x); return float(np.nanmedian(f)) if np.isfinite(f).any() else 0.0


# ---- the stages. First argument after the sound is the amount; the rest are named controls.

def clean(x, amount=1, rumble=70, click=1):
    """Take out what is not voice: everything under `rumble` Hz, and clicks (click 0-1: how eagerly)."""
    y = filt(x, lo=rumble) if amount and rumble else x.copy()
    if not (amount and click): return y
    for c in range(2):
        m = y[:, c]; d = np.abs(m - median_filter(m, 5)); far = hold(d, 561, mode="constant")  # a click stands far above everything 0.5-13 ms either side of it; a voice repeats itself there
        bad = hold(d > (5 - 2.5 * click) * np.maximum(np.roll(far, 300), np.roll(far, -300)) + 1e-5, 5)
        if bad.any() and not bad.all(): m[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), m[~bad])
    return y


def hiss(x, low=5000, high=10000):
    """Where the s sounds are: the hiss band itself, its level and the level of the body under it per millisecond, and how loud the sung vowels are."""
    band = filt(x, low, high, 4); v = lev(filt(x.mean(1), 150, 3000), 3); return band, lev(band, 3), v, float(np.percentile(v, 90))


def deess(x, amount=.6, low=5000, high=10000, most=12):
    """Split-band de-esser: turns down only the hiss band (low-high Hz), only while hiss outweighs the body, by at most `most` dB."""
    if not amount: return x
    band, b, v, ref = hiss(x, low, high); is_s = 1 / (1 + np.exp(-(b - v + 3) / 1.5))
    cut = blur(np.clip((b - (ref - 14 - 16 * amount)) * .8, 0, most) * is_s, 2)
    return x + band * (up(amp(-cut), len(x)) - 1)[:, None]


def squeeze(p, amount):
    """Gain in dB per millisecond for a power curve: a slow hand on the fader that evens out phrases, then a compressor that sees
    5 ms ahead, lets go quickly after a single loud syllable and slowly after a long loud stretch, so it never pumps."""
    L = db(blur(p, 5)); on = sung(L, 35); S = db(blur(p, 150)); i = np.maximum.accumulate(np.where(on, np.arange(len(L)), 0))
    fader = blur(np.clip((np.median(S[on]) - S) * .7 * min(amount, 1), -6, 6)[i], 150)  # held still through the gaps, so breaths and silence are not pulled up
    over = L + fader - (np.percentile((L + fader)[on], 50) - 2 - 6 * amount); knee = 8
    want = np.where(over < -knee / 2, 0, np.where(over > knee / 2, over, (over + knee / 2) ** 2 / (2 * knee))) * (1 - 1 / (1 + 4 * amount))
    want = hold(want, 11, origin=-5, mode="nearest"); gr = np.empty(len(want)); fast = slow = 0.0
    for k, g in enumerate(want.tolist()):
        fast += (g - fast) * (.4 if g > fast else .012); slow += (g - slow) * (.02 if g > slow else .0012); gr[k] = fast if fast > slow else slow
    return fader - blur(gr, 1.5)


def level(x, amount=.7, parallel=0, to=None):
    """Even out the performance (0-1). parallel 0-1 blends in a heavily squashed copy to lift quiet detail. to: loudness to land on in dB (default: as loud as it came in)."""
    n = len(x) // H; p = (filt(x, lo=120)[:n * H] ** 2).reshape(n, -1).mean(1); y = x * up(amp(squeeze(p, amount)), len(x))[:, None] if amount else x
    if parallel: y = y + parallel * keep(x, x * up(amp(squeeze(p, 2)), len(x))[:, None])
    return y * amp(to - loudness(y)) if to is not None else keep(x, y)


LOOKS = dict(pop=dict(mud=-2, presence=2, air=3), soft=dict(mud=-3, presence=-2, air=1.5, cut=140), bright=dict(presence=3, air=5), dark=dict(presence=-1, air=-4),
             male=dict(match=.5, to="male"), female=dict(match=.5, to="female"), auto=dict(match=.5, to="auto"), flat={})


def nearest(x): s = spectrum(x)[3:21]; return min(CURVES, key=lambda k: np.std(s - np.array(CURVES[k])[3:21]))


def tone(x, look="pop", match=None, to=None, mud=None, presence=None, air=None, cut=None):
    """Gentle EQ. look: pop, soft, bright, dark, flat, or male / female / auto, which nudge the long-term spectrum toward a finished pop vocal of that kind
    (match 0-1: how far). mud (300 Hz), presence (4 kHz) and air (10 kHz up) are dB; cut is a low cut in Hz."""
    if look not in LOOKS: raise ValueError(f"tone looks are {', '.join(LOOKS)}, not '{look}'")
    o = {**LOOKS[look], **{k: v for k, v in dict(match=match, to=to, mud=mud, presence=presence, air=air, cut=cut).items() if v is not None}}; fix = np.zeros(24)
    if o.get("match"):
        who = o.get("to") or "auto"; who = nearest(x) if who == "auto" else who; d = np.clip(np.array(CURVES[who]) - spectrum(x), -8, 8)
        for _ in range(2): d = np.convolve(np.pad(d, 1, "edge"), [.25, .5, .25], "valid")  # follow the broad shape, not single notes
        fix = np.clip((d - np.mean(d[6:19])) * o["match"], -6, 6); fix[F3 < 200] = np.minimum(fix[F3 < 200], 0); NOTES  # never lifts the empty space under the voice.append(f"tone: toward {who}, {np.abs(fix).max():.1f} dB at most")
    g = lambda f: np.interp(np.log(f), np.log(F3), fix) + bell(f, 300, o.get("mud", 0), 1.4) + bell(f, 4000, o.get("presence", 0), 1.6) + shelf(f, 10000, o.get("air", 0))
    y = shape(x, g); return filt(y, lo=o["cut"]) if o.get("cut") else y


def warmth(x, amount=.2):
    """Tube-like soft saturation (0-1). Only the body of the voice (under 2.5 kHz) is driven, at 4x the sample rate, and what it adds is kept under 6.5 kHz: thicker, never fizzy."""
    if not amount: return x
    low = filt(x, hi=2500); r = np.percentile(np.abs(low), 99.9) + 1e-9; u = resample_poly(low, 4, 1, axis=0) / r * (.3 + 1.7 * amount); b = .3
    s = (np.tanh(u + b) - np.tanh(b)) / (1 - np.tanh(b) ** 2) * r / (.3 + 1.7 * amount)  # leaning to one side, as a tube does: even harmonics first
    return keep(x, x + filt(resample_poly(s, 1, 4, axis=0)[:len(x)] - low, 25, 6500, 6))


def double(x, amount=.5, width=.8, cents=9, ms=20, voices=2, alone=0, seed=7):
    """A second take sung along: copies whose pitch (cents) and timing (around ms late) wander on their own, never in a cycle. width 0-1 spreads them left and right;
    the dry voice stays in the middle, so it holds up in mono. voices: how many copies. alone=1 gives only the copies."""
    n = len(x); src = deess(x, .9).mean(1); src = src - .4 * filt(src, lo=6000); out = np.zeros((n, 2)); V = max(int(voices), 1)
    for v in range(V):
        d = np.maximum(ms * (.75 + .5 * (v * .618 % 1)) * SR / 1000 + drift(n, .1, 1.3, cents, seed + v), 64)
        y = read(src, np.arange(n) - d) * amp(1.2 * wander(n, .05, .5, seed + 50 + v)); l, r = pan(width * (-1) ** v * (1 - .4 * (v // 2) / max(V // 2, 1)))
        out[:, 0] += y * l; out[:, 1] += y * r
    out *= amount / np.sqrt(V / 2); return keep(x, out if alone else x + out)


@lru_cache(maxsize=8)
def room(long=1.6, dark=.5, cut=250, seed=3):
    """A plate: a sheet of metal ringing. Dense from the first millisecond, `long` seconds to fade by 60 dB in the middle, highs fading faster (dark), nothing under `cut` Hz."""
    N = next_fast_len(int((long * 1.6 + .05) * SR), real=True); t = np.arange(N) / SR; f = np.maximum(rfftfreq(N, 1 / SR), 1); rng = np.random.default_rng(seed); out = np.zeros((N, 2))
    edge = (f / cut) ** 2 / np.sqrt(1 + (f / cut) ** 4) / np.sqrt(1 + (f / 13000) ** 4)
    for c in range(2):
        X = rfft(rng.standard_normal(N)) * edge
        for fc in 125 * 2 ** np.arange(0, 7.5, .5):
            out[:, c] += irfft(X * np.clip(1 - np.abs(np.log2(f / fc)) / .5, 0, 1), N) * np.exp(-6.908 * t * (1 + dark * fc / 4000) / (1 + dark * 1000 / 4000) / long)
        out[:, c] *= 1 - np.exp(-t / .003); out[:, c] /= np.sqrt(np.mean(np.abs(rfft(out[:, c]))[(f > 300) & (f < 3000)] ** 2))  # as loud as what goes in, where the voice lives
    return out


def ends(m, T):
    """1 during the last T seconds of each phrase (before a gap of 0.3 s or the end), 0 elsewhere."""
    on = np.flatnonzero(sung(lev(m, 10))); last = np.append(on[:-1][np.diff(on) > 300], on[-1]); g = np.zeros(len(m) // H)
    for e in last: g[max(0, e - int(T * 1000)):e + 1] = 1
    return up(blur(g, 15), len(m))


def echoes(s, T, repeat, n, lo=300, hi=3500, wide=.6):
    """Repeats every T seconds, each one quieter (repeat 0-1), duller and thinner than the last, bouncing left and right."""
    out = np.zeros((n, 2)); k = 1; e = s
    while int(k * T * SR) < n and repeat ** (k - 1) > .002:
        e = filt(e, lo, hi, 1); a = int(k * T * SR); g = e[:n - a] * repeat ** (k - 1); l, r = pan(wide * (-1) ** k); out[a:a + len(g), 0] += g * l; out[a:a + len(g), 1] += g * r; k += 1
    return out


def space(x, plate=0, delay=0, slap=0, long=1.6, pre=30, dark=.5, cut=250, duck=.5, note="1/4", repeat=.35, throws=0, slapms=110, tail=1, bpm=120):
    """Room around the voice. plate, delay and slap are how loud each return is next to the voice (0.18 is 15 dB under).
    plate: long (seconds to fade), pre (ms before it starts), dark (0-1), cut (Hz low cut). delay: note (1/4, 1/8d, 1/8t or ms), repeat (0-1), throws=1 catches only phrase ends.
    slap: one short echo slapms late. duck 0-1 holds the returns down while the voice sings, so words stay clear. tail=0 keeps the file its length."""
    n = len(x); m = x.mean(1); send = deess(x, .8).mean(1); T = beat(note, bpm)  # s sounds splash in a reverb, so the send is de-essed harder
    more = (pre / 1000 + long * 1.3 if plate else 0, T * (1 + np.log(.002) / np.log(max(min(repeat, .95), .01))) if delay else 0, slapms / 1000 + .05 if slap else 0)
    N = n + int(SR * min(max(more), 12)); wet = np.zeros((N, 2)); dry = np.zeros((N, 2)); dry[:n] = x
    if plate:
        ir = room(float(long), float(dark), float(cut)); p = int(pre * SR / 1000)
        for c in range(2): w = fftconvolve(send, ir[:, c])[:N - p]; wet[p:p + len(w), c] += plate * w
    if delay: wet += delay * echoes(send * ends(m, max(T, .25)) if throws else send, T, min(repeat, .95), N)
    if slap: k = int(slapms * SR / 1000); wet[k:k + n] += slap * filt(send, 200, 5000, 1)[:, None]
    L = lev(m, 8); q = blur(hold(np.clip((L - np.percentile(L, 95) + 25) / 20, 0, 1), 120), 50); wet *= amp(-10 * duck * np.pad(up(q, n), (0, N - n)))[:, None]
    y = dry + wet
    if not tail: y = y[:n]; y[-882:] *= np.linspace(1, 0, 882)[:, None]; return y
    quiet = np.flatnonzero(lev(y, 20) > lev(y, 20).max() - 66); return y[:max(n, min(N, (quiet[-1] + 30) * H))]


def radio(x, amount=1, grit=.5, low=450, high=3000):
    """A small speaker, a phone, an old broadcast: only the middle of the voice, with grit (0-1). amount blends it with the clean voice."""
    m = filt(x.mean(1), low, high, 3); u = resample_poly(m, 4, 1); u = np.tanh(u / (np.percentile(np.abs(u), 99.5) + 1e-9) * (1 + 5 * grit))
    y = filt(resample_poly(u, 1, 4)[:len(x)], low, high * 1.15, 3); return x * (1 - amount) + amount * keep(x, np.stack([y, y], 1))


def whisper(x, amount=.4, alone=0, seed=5):
    """A whispered copy of the same words under the voice: breath noise shaped by the mouth, with no note in it. amount is its level next to the voice; alone=1 gives only the whisper."""
    n = len(x); E = np.exp(contour(np.abs(stft(deess(x, 1).mean(1), SR, nperseg=1024, noverlap=768)[2]), 30)); rng = np.random.default_rng(seed); w = np.zeros((n, 2))
    for c in range(2): w[:, c] = filt(istft(E * stft(rng.standard_normal(n), SR, nperseg=1024, noverlap=768)[2], SR, nperseg=1024, noverlap=768)[1][:n], lo=1200, order=1)
    w = amount * keep(x, w); return w if alone else x + w


def stadium(x, amount=.6, bpm=120):
    """A voice through a big PA in a huge place: a long dark wash that starts late, and the sound coming back off the far wall."""
    return space(x, plate=.55 * amount, long=3.8, pre=70, dark=.9, cut=350, duck=.3, delay=.4 * amount, note=240, repeat=.3, bpm=bpm)


def tape(x, amount=.5, wow=None, flutter=None):
    """An old tape machine: slow pitch wobble (wow, cents), fast shimmer (flutter, cents), soft saturation, a rounder low end and a duller top."""
    n = len(x); d = 400 + drift(n, .3, 1.2, 12 * amount if wow is None else wow, 11) + drift(n, 5, 9, 4 * amount if flutter is None else flutter, 12)
    y = np.stack([read(x[:, c], np.arange(n) + 400 - d) for c in range(2)], 1)
    return keep(x, shape(warmth(y, .2 + .5 * amount), lambda f: bell(f, 90, 2 * amount, 1.5) - shelf(f, 9000, 7 * amount)))


def onset(x): L = lev(x, 5); return int(np.argmax(L > np.percentile(L, 95) - 25)) * H  # where the first word starts


def stutter(x, note="1/16", reps=4, at=None, bpm=120):
    """Repeat the first slice of the word (note long) reps times, then let the take carry on where it would have been. at: where to start, in beats from the start of the file."""
    T = int(beat(note, bpm) * SR); a = onset(x) if at is None else int(at * 60 / bpm * SR); s = x[a:a + T].copy(); f = min(130, len(s) // 2); y = x.copy()
    if f < 2: return y
    s[:f] *= np.linspace(0, 1, f)[:, None]; s[-f:] *= np.linspace(1, 0, f)[:, None]
    for k in range(int(reps)): g = y[a + k * T:a + (k + 1) * T]; g[:] = s[:len(g)]
    e = a + int(reps) * T; y[e:e + f] *= np.linspace(0, 1, f)[:len(y[e:e + f]), None]; return y


def chop(x, note="1/8", on=.5, depth=1, bpm=120):
    """Cut the voice into a rhythm: open for `on` (0-1) of every note, closed for the rest (depth 0-1: how closed). The grid starts at the start of the file."""
    T = beat(note, bpm) * SR; g = blur(((np.arange(len(x)) % T) / T < on).astype(float), 60); return x * (1 - depth * (1 - g))[:, None]


def swell(x, amount=.6, beats=2, grab=.35, early=0, bpm=120):
    """Reverse reverb: the first word's own reverb played backwards, rising into it over `beats`. It uses the silence before the word;
    early=1 adds the missing silence at the front instead (the file then starts sooner, and says by how much)."""
    m = x.mean(1); a = onset(x); g = int(grab * SR); T = int(beats * 60 / bpm * SR); ir = room(float(max(T / SR * 1.5, .4)), .3, 300.0)
    w = np.stack([fftconvolve(m[a:a + g][::-1], ir[:, c])[::-1] for c in range(2)], 1)[-(T + g):]; k = len(w) - g
    w[:k] *= (np.linspace(0, 1, k) ** .5)[:, None]; w[k:] *= (np.linspace(1, 0, len(w) - k) ** 3)[:, None]; w *= amount * rms(m[a:a + g]) / (rms(w[max(k - 4410, 0):k]) + 1e-12); at = a - k; y = x
    if at < 0 and early: y = np.concatenate([np.zeros((-at, 2)), x]); NOTES.append(f"swell: the file now starts {-at / SR * 1000:.0f} ms earlier; play it that much sooner"); at = 0
    elif at < 0: w = w[-at:]; f = min(len(w), 882); w[:f] *= np.linspace(0, 1, f)[:, None]; NOTES.append(f"swell: only {a / SR * 1000:.0f} ms of silence before the word, so the swell is that short (early=1 for the whole swell)"); at = 0
    y = y.copy(); w = w[:len(y) - at]; y[at:at + len(w)] += w; return y


def formant(x, shift=2, most=18):
    """Change the size of the mouth without changing the note: shift in semitones (up: smaller, younger; down: bigger, darker). most: the largest change in dB at any frequency."""
    if not shift: return x
    Z = stft(x.T, SR, nperseg=2048, noverlap=1536)[2]; E = contour(np.abs(Z).mean(0)); k = np.arange(1025) / 2 ** (shift / 12); i = np.minimum(k.astype(int), 1023); t = np.clip(k - i, 0, 1)[:, None]
    G = blur(np.clip(E[i] * (1 - t) + E[i + 1] * t - E, -most / 8.686, most / 8.686), 1, axis=1); return keep(x, istft(Z * np.exp(G), SR, nperseg=2048, noverlap=1536)[1].T[:len(x)])


def gain(x, by=0): """Turn it up or down by dB."""; return x * amp(by)


def ceiling(x, top=-1.0):
    """Nothing leaves the booth above `top` dBFS: peaks are eased down 5 ms ahead of time, never clipped."""
    c = amp(top); pk = np.abs(x).max(1)
    if pk.max() <= c: return x
    if pk.max() > c * 2: x = x * (c * 2 / pk.max()); pk = np.abs(x).max(1)
    NOTES.append(f"ceiling: held {20 * np.log10(pk.max() / c):.1f} dB of peaks under {top} dBFS"); return x * box(dip(np.minimum(1, c / np.maximum(pk, 1e-9)), 221), 221)[:, None]


STAGES = dict(clean=clean, deess=deess, level=level, tone=tone, warmth=warmth, double=double, space=space, radio=radio, whisper=whisper, stadium=stadium, tape=tape,
              stutter=stutter, chop=chop, swell=swell, formant=formant, gain=gain)
CHAINS = """
lead: clean deess=0.6 level=0.7 tone=auto warmth=0.2 space=plate:0.18,delay:0.1  # the main voice of a song: clear, even, up front, a little room
dry: clean deess=0.6 level=0.7 tone=auto warmth=0.2  # the lead with no room, when the song adds its own reverb and delay
double: clean deess=0.9 level=0.9 tone=soft gain=-4 space=plate:0.14  # a second take sung under the lead: flatter, darker, quieter, so it thickens without being heard as a second person
harmony: clean deess=0.8 level=0.85 tone=soft double=0.35,width:0.7 space=plate:0.26,long:2  # a line sung above or below the lead: smooth, behind it, wider and wetter
adlib: clean deess=0.6 level=0.8 tone=pop warmth=0.35 space=plate:0.2,slap:0.15,delay:0.3,throws:1  # answers and shouts between lead lines: brighter, grittier, the last word thrown into a delay
choir: clean deess=1 level=0.6 tone=soft double=0.8,width:1,voices:4,cents:14 space=plate:0.4,long:2.8,pre:45,duck:0.2  # one voice turned into a group standing in a big room
hook-wide: clean deess=0.65 level=0.8,parallel:0.3 tone=auto warmth=0.25 double=0.55,width:1 space=plate:0.22,delay:0.12,note:1/8d  # the chorus lead: doubled left and right, denser and bigger than the verse
radio: clean level=0.9 radio=1 space=slap:0.2  # a voice from a phone or an old broadcast, for an intro, a break or a call-and-answer
whisper: clean deess=0.5 level=0.6 tone=soft whisper=0.35 space=plate:0.2  # a breathy layer of the same words under the voice, for quiet verses and builds
stadium: clean deess=0.6 level=0.8 tone=pop stadium=0.6  # a voice shouted through a huge PA, for a drop call or a crowd moment
tape: clean deess=0.5 level=0.6 tape=0.6 space=plate:0.1  # worn, wobbling and warm, like a sample lifted from an old record
"""


def chains():
    """Every named chain: {name: (spec, when to use it)}. The ones in recipes/booth.txt are added to the ones above."""
    p = os.path.join(ROOT, "recipes", "booth.txt"); out = {}
    for ln in (CHAINS + (open(p).read() if os.path.exists(p) else "")).splitlines():
        m = re.match(r"\s*([\w-]+):\s+([^#]+)(?:#\s*(.*))?$", ln)
        if m: out[m[1]] = (m[2].strip(), m[3] or "")
    return out


def parse(spec, C=None):
    """Text to steps: [stage, [amount], {control: value}, came from a named chain]."""
    C = C or chains(); spec = re.sub(r"^\s*[\w-]+:\s+", "", spec); steps = []; num = lambda v: float(v) if re.fullmatch(r"-?\d*\.?\d+", v) else v
    for tok in spec.split():
        name, _, args = tok.partition("=")
        if name in C and not args: steps += [s[:3] + [True] for s in parse(C[name][0], {k: v for k, v in C.items() if k != name})]; continue
        if name not in STAGES: raise ValueError(f"'{name}' is not a stage or a chain. Stages: {', '.join(STAGES)}. Chains: {', '.join(C)}")
        if args in ("0", "off", "no"): steps = [s for s in steps if s[0] != name]; continue
        main = [num(a) for a in args.split(",") if a and ":" not in a]; kw = {a.split(":", 1)[0]: num(a.split(":", 1)[1]) for a in args.split(",") if ":" in a}
        ok = [k for k in inspect.signature(STAGES[name]).parameters][1:]; bad = [k for k in kw if k not in ok or k == "bpm"]
        if bad or len(main) > 1: raise ValueError(f"{name} has no control '{(bad or main[1:])[0]}'. It takes: {', '.join(k for k in ok if k != 'bpm')}")
        old = next((s for s in steps if s[0] == name and s[3]), None)
        if old: old[1] = main or old[1]; old[2].update(kw)
        else: steps.append([name, main, kw, False])
    return steps


def run(x, spec, bpm=120):
    """A dry voice through a chain. Whatever the chain, nothing comes out above -1 dBFS."""
    for name, main, kw, _ in parse(spec):
        f = STAGES[name]; x = f(x, *main, **kw, **(dict(bpm=bpm) if "bpm" in inspect.signature(f).parameters else {}))
    return ceiling(x)


# ---- numbers

def decay(y, lo=500, hi=2000):
    """Seconds a ringing sound takes to fade by 60 dB, read from its fade between -5 and -25 dB."""
    e = db(np.cumsum(filt(y, lo, hi) [::-1] ** 2)[::-1]); e -= e[0]; a, b = np.argmax(e < -5), np.argmax(e < -25); return 3 * (b - a) / SR


def numbers(x, dry=None):
    """What a voice file measures: how loud the s sounds are, how much the level moves, where its energy is, how long it rings, how wide it is.
    dry: the same take before the booth, so s sounds, level and loudness are read at the moments the singer made them and not in the reverb after."""
    m = x.mean(1); band, b, v, ref = hiss(x); s = (b > v) & (b > ref - 35); L = lev(x, 100); on = sung(L); E = lev(x, 10)
    if dry is not None: k = min(len(b), len(dry) // H); _, b0, v0, r0 = hiss(dry); s = np.zeros(len(b), bool); s[:k] = ((b0 > v0) & (b0 > r0 - 35))[:k]; on = np.zeros(len(b), bool); on[:k] = sung(lev(dry, 100))[:k]; ref = float(np.percentile(v[:k], 90))
    f, P = welch(m, SR, nperseg=4096); tot = P[(f > 70)].sum()
    r = dict(s_sounds=float(np.percentile(b[s], 95) - ref) if s.sum() > 20 else float("nan"), range=float(np.percentile(L[on], 95) - np.percentile(L[on], 10)), crest=float(db(np.abs(x).max() ** 2) - db(np.mean(10 ** (lev(x, 50)[on] / 10)))))
    r.update({k: float(db(P[(f >= lo) & (f < hi)].sum() / tot)) for k, (lo, hi) in BANDS.items()}); r["above_8k"] = float(db(P[f >= 8000].sum() / tot))
    q = np.flatnonzero(E > E.max() - 60); r["tail_s"] = float(q[-1] - np.flatnonzero(E > E.max() - 20)[-1]) / 1000
    r["width"] = float(db(np.mean((x[:, 0] - x[:, 1]) ** 2) / np.mean((x[:, 0] + x[:, 1]) ** 2))); r["mono_keeps"] = float(db(np.mean(m ** 2) / np.mean(x ** 2)))
    r["loudness"] = float(db(np.mean(10 ** (lev(x, 50)[on] / 10)))); r["peak"] = float(db(np.abs(x).max() ** 2)); return r


WHAT = dict(s_sounds="s sounds against the vowels, dB", range="loud to quiet while singing, dB", crest="peak over loudness, dB", low="80-250 Hz, dB of the whole", mud="250-500 Hz", body="500-2k", presence="2-5k", bite="5-10k",
            air="10-16k", above_8k="everything above 8 kHz", tail_s="rings on after the last word, s", width="sides against middle, dB (-120: mono)", mono_keeps="kept when played in mono, dB", loudness="loudness, dBFS", peak="peak, dBFS")


def report(after, before=None):
    for k, w in WHAT.items():
        a = after[k]; print(f"  {k:<11}{'' if before is None else f'{before[k]:8.1f}  ->'}{a:8.1f}{'' if before is None else f'   ({a - before[k]:+.1f})'}   {w}")


def curves():
    """The target curves, worked out again from the real dry singers in singers/ (measured only; none of their sound is kept)."""
    import glob
    for sex, name in (("m", "male"), ("f", "female")):
        S = np.array([spectrum(load(p)) for p in sorted(glob.glob(os.path.join(ROOT, "singers", sex + "*.wav")))]); s = np.median(S, 0)
        s = np.convolve(np.pad(s, 1, "edge"), [.25, .5, .25], "valid") + bell(F3, 300, -1.5, 1.4) + bell(F3, 4000, 2, 1.6) + shelf(F3, 10000, 3.5) - 6 * np.clip(np.log2(100 / F3), 0, 1)
        print(f"    {name}={[round(float(v) * 2) / 2 for v in s]},  # from {len(S)} singers")


def prove(path):
    """Each stage shown to do its job, in numbers, on one voice file."""
    x = load(path)[:SR * 12]; n = len(x); m = x.mean(1); rng = np.random.default_rng(1); print(f"{path}: {n / SR:.1f} s, middle note {pitch(x):.0f} Hz")
    # clean
    t = np.arange(n) / SR; at = rng.integers(SR // 2, n - SR // 2, 20); dirty = x + .05 * rms(m) * 8 * np.sin(2 * np.pi * 35 * t)[:, None]; dirty[at] += .5 * np.abs(x).max() * rng.choice([-1, 1], 20)[:, None]; y = clean(dirty)
    err = lambda z: db(np.mean(np.concatenate([(z - filt(x, lo=70))[a - 20:a + 20] for a in at]) ** 2) / np.mean(x ** 2))
    print(f"clean    {sum(np.abs((y - filt(x, lo=70))[a - 3:a + 4]).max() < .2 * .5 * np.abs(x).max() for a in at)} of 20 clicks taken out (the rest sit inside a consonant as loud as they are): left over {err(filt(dirty, lo=70)):.1f} -> {err(y):.1f} dB of the voice; 35 Hz rumble {db(np.mean(filt(y - clean(x), hi=50) ** 2) / np.mean(filt(dirty - x, hi=50) ** 2)):.1f} dB; an already clean voice changes by {db(np.mean((clean(x) - filt(x, lo=70)) ** 2) / np.mean(x ** 2)):.0f} dB")
    # deess
    band, b, v, ref = hiss(x); s = (b > v) & (b > ref - 35); vow = (b < v - 12) & sung(v, 20); y = deess(x, .6); b2 = hiss(y)[1]; L1, L2 = lev(x, 3), lev(y, 3)
    print(f"deess    s peaks {np.percentile(b[s], 95) - ref:.1f} -> {np.percentile(b2[s], 95) - ref:.1f} dB against the vowels ({np.percentile(b2[s], 95) - np.percentile(b[s], 95):+.1f} dB, {s.mean() * 100:.0f}% of the take is s); vowels change {np.mean(L2[vow] - L1[vow]):+.2f} dB overall, {np.mean(b2[vow] - b[vow]):+.2f} dB in the hiss band" if s.sum() > 20 else "deess    no s sounds in this take")
    # level
    a, c = numbers(x), numbers(level(x, .7)); g = squeeze((filt(x, lo=120)[:n // H * H] ** 2).reshape(n // H, -1).mean(1), .7); on = sung(lev(x, 5))
    print(f"level    loud to quiet {a['range']:.1f} -> {c['range']:.1f} dB, crest {a['crest']:.1f} -> {c['crest']:.1f} dB, loudness {c['loudness'] - a['loudness']:+.2f} dB; gain moves {np.percentile(np.abs(np.diff(g[on])) * 1000, 99):.0f} dB/s at its fastest 1%, {np.median(np.abs(np.diff(g[on])) * 1000):.1f} dB/s typically")
    # tone
    who = nearest(x); far = lambda z: rms((spectrum(z) - CURVES[who])[3:21] - np.mean((spectrum(z) - CURVES[who])[3:21])); y = tone(x, "auto")
    print(f"tone     distance from the {who} pop curve {far(x):.1f} -> {far(y):.1f} dB (match 0.5) -> {far(tone(x, 'auto', match=1)):.1f} dB (match 1); largest move {np.abs(spectrum(y) - spectrum(x)).max():.1f} dB")
    # warmth
    hi = filt(x, lo=8000, order=6); new = lambda z: (lambda w: db(np.mean((w - hi * np.sum(w * hi) / np.sum(hi * hi)) ** 2) / np.mean(hi ** 2)))(filt(z, lo=8000, order=6)); sine = np.sin(2 * np.pi * 220 * t)[:, None] * [.3, .3]; S = np.abs(rfft(warmth(sine, .5)[:SR, 0] * np.hanning(SR))); h = lambda k: 20 * np.log10(S[220 * k - 3:220 * k + 4].max() / S[217:224].max())
    print(f"warmth   new sound above 8 kHz is {new(warmth(x, .2)):.0f} dB under what was already there at 0.2, {new(warmth(x, 1)):.0f} dB under at 1.0; on a 220 Hz tone at 0.5 the 2nd harmonic is {h(2):.0f} dB, the 3rd {h(3):.0f} dB, everything above 8 kHz {20 * np.log10(S[8000:].max() / S[217:224].max()):.0f} dB")
    # double
    y = double(x, .5, 1); c = numbers(y); d = spectrum(y.mean(1)) - spectrum(m); only = double(x, 1, 1, alone=1); dr = drift(n, .1, 1.3, 9, 7)
    print(f"double   mono keeps {c['mono_keeps']:.1f} dB (dry {a['mono_keeps']:.1f}), width {c['width']:.1f} dB; in mono no third of an octave moves more than {np.abs(d[2:22] - np.mean(d[2:22])).max():.1f} dB; pitch wanders {rms(1200 / np.log(2) * np.gradient(dr)):.1f} cents, timing {dr.min() / 44.1:+.1f} to {dr.max() / 44.1:+.1f} ms; left and right copies {np.corrcoef(only[:, 0], only[:, 1])[0, 1]:.2f} alike")
    # space
    print("space    plate fades in " + ", ".join(f"{decay(room(float(k), .5, 250.0)[:, 0]):.2f} s (asked {k})" for k in (1.0, 1.6, 2.8)) + f"; at 1.6 s: {decay(room(1.6, .5, 250.0)[:, 0], 4000, 8000):.2f} s at 4-8 kHz, {db(np.mean(filt(room(1.6, .5, 250.0), hi=125) ** 2) / np.mean(room(1.6, .5, 250.0) ** 2)):.0f} dB under 125 Hz, and from 5 to 25 ms in it is {np.mean(np.abs(room(1.6, .5, 250.0)[220:1100, 0]) > np.std(room(1.6, .5, 250.0)[220:1100, 0])) / .3173:.2f} as dense as pure noise (1 is the most there can be)")
    w0 = space(x, plate=.18, duck=0) - np.pad(x, ((0, len(space(x, plate=.18, duck=0)) - n), (0, 0))); w1 = space(x, plate=.18, duck=.5); w1 = w1 - np.pad(x, ((0, len(w1) - n), (0, 0))); on = up(sung(lev(m, 10)).astype(float), n) > .5; k = min(len(w0), len(w1))
    bpm = 100; T = beat("1/4", bpm); e = space(x, delay=.3, duck=0, bpm=bpm); e = e - np.pad(x, ((0, len(e) - n), (0, 0))); cc = np.correlate(np.pad(filt(m, 300, 3500), (0, len(e) - n))[::8], e.sum(1)[::8], "full"); lag = (len(e[::8]) - 1 - np.argmax(cc)) * 8 / SR
    th = space(x, delay=.3, throws=1, duck=0, bpm=bpm); th = th - np.pad(x, ((0, len(th) - n), (0, 0))); last = np.flatnonzero(on)[-1]
    print(f"         reverb sits {db(np.mean(w0[:n][on] ** 2) / np.mean(x[on] ** 2)):.1f} dB under the voice at plate=0.18; ducking holds it {db(np.mean(w1[:n][on] ** 2) / np.mean(w0[:n][on] ** 2)):.1f} dB lower while singing and {db(np.mean(w1[n:k] ** 2) / np.mean(w0[n:k] ** 2)):+.1f} dB after; rings {numbers(space(x, plate=.18))['tail_s']:.2f} s past the last word")
    print(f"         delay lands {lag * 1000:.0f} ms late (a quarter at {bpm} is {T * 1000:.0f}); throws: the send is open {np.mean(ends(m, T) > .5) * 100:.0f}% of the take ({int(np.sum(np.diff((ends(m, T) > .5).astype(int)) > 0))} phrase ends); the last one rings {db(np.mean(th[last:] ** 2) / np.mean(e[last:] ** 2)):+.1f} dB next to a full delay")
    # formant
    def moved(z, w):
        A, B = (contour(np.abs(stft(q.mean(1), SR, nperseg=2048, noverlap=1536)[2]))[:, ::4].mean(1) for q in (z, w)); lf = np.linspace(np.log2(300), np.log2(6000), 600); fb = np.arange(1025) * SR / 2048
        A, B = (np.interp(lf, np.log2(fb[1:]), q[1:]) for q in (A, B)); A, B = A - blur(A, 80), B - blur(B, 80); lags = np.arange(-80, 81); return 12 * (lf[1] - lf[0]) * lags[np.argmax([np.sum(A[80:-80] * B[80 + j:len(B) - 80 + j]) for j in lags])]
    at = np.argsort(lev(m, 30))[::-1][::max(1, n // H // 400)][:40] * H
    for sh in (3, -3): y = formant(x, sh); print(f"formant  asked {sh:+d} semitones: the mouth moves {moved(x, y):+.1f}, the note moves {np.nanmedian(1200 * np.log2(notes(y, at) / notes(x, at))):+.1f} cents")
    # everything
    for ch in ("lead", "hook-wide", "choir"):
        t0 = time.time(); y = run(x, ch, 100); dt = time.time() - t0; c = numbers(y); print(f"{ch:<10}peak {c['peak']:.1f} dBFS, mono keeps {c['mono_keeps']:.1f} dB, above 8 kHz {c['above_8k'] - a['above_8k']:+.1f} dB, {dt:.2f} s for {n / SR:.1f} s of voice")


if __name__ == "__main__":
    a = sys.argv[1:]; cmd = a[0] if a else ""
    try:
        if cmd == "run" and len(a) >= 4:
            bpm = float(a[4]) if len(a) > 4 else 120; x = load(a[2]); t0 = time.time(); y = run(x, a[1], bpm); dt = time.time() - t0; save(a[3], y)
            print(f"{a[3]}: {' '.join(s[0] for s in parse(a[1]))} at {bpm:g} bpm, {dt:.2f} s"); report(numbers(y, x), numbers(x)); [print("  " + n) for n in dict.fromkeys(NOTES)]
        elif cmd == "chains":
            for k, (spec, use) in chains().items(): print(f"{k}: {spec}\n    {use}")
            print("\nstages and their controls (the first is what `stage=NUMBER` sets):")
            for k, f in STAGES.items(): print(f"  {k}: " + " ".join(f"{p.name}={p.default}" for p in list(inspect.signature(f).parameters.values())[1:] if p.name != "bpm") + "\n      " + " ".join(f.__doc__.split()))
        elif cmd == "set" and len(a) >= 3:
            src = os.path.join(ROOT, "sounds", a[1]); out = src + "-wet"; bpm = float(a[3]) if len(a) > 3 else 120; os.makedirs(out, exist_ok=True); t0 = time.time(); k = 0
            for fn in sorted(os.listdir(src)):
                if fn.endswith(".wav"): save(os.path.join(out, fn), run(load(os.path.join(src, fn)), a[2], bpm)); k += 1
                elif os.path.isfile(os.path.join(src, fn)): shutil.copy(os.path.join(src, fn), os.path.join(out, fn))
            print(f"sounds/{a[1]}-wet: {k} voices through '{a[2]}' at {bpm:g} bpm in {time.time() - t0:.1f} s; a song plays them with set={a[1]}-wet"); [print("  " + n) for n in dict.fromkeys(NOTES)]
        elif cmd == "measure" and len(a) >= 2: print(a[1] + (f" (against {a[2]})" if len(a) > 2 else "")); d = load(a[2]) if len(a) > 2 else None; report(numbers(load(a[1]), d), None if d is None else numbers(d))
        elif cmd == "prove": prove(a[1] if len(a) > 1 else os.path.join(ROOT, "sounds", "first", "solo-v1-1.wav"))
        elif cmd == "curves": curves()
        else: print(__doc__)
    except (ValueError, OSError, sf.LibsndfileError) as e: sys.exit(f"booth: {e}")
