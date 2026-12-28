"""The score format: how sung words and notes are written down, and how a singer reads them. It makes no sound.
A score is text: `bpm`, `key`, `sound NAME`, `take body=NAME seed=1 ...`, then lines of `@BEAT word:NOTE:BEATS ...`. The neural singer (neural.py) sings scores, steer.py writes them.
Here: notes and keys (midi, scale, degree), one line read into syllables (phrase), the bodies a take can name (BODY, BODIES, TAKE), and the words a listener makes out (heard, match).
The hand-built voice that used to sing scores from this file is ended (rated 1 to 2 of 5). It lives in research/voice/tools/built.py and nothing in the studio needs it."""
import os, re, sys
from phones import say, syllables

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SR = 44100

# a body is who sings a take (`take body=ana`). Its numbers describe a throat, and each singer reads what it can use: neural.py picks a woman's or a man's voice from `mouth` and passes on air and press.
# mouth (1 is a grown man, 1.17 a woman: shorter throat, higher resonances), centre (the note it is comfortable on), breath (air leaking through),
# open (how long the folds stay apart: 0.45 pressed, 0.75 soft), bright (Hz: how hard the folds snap shut), vib (cents) at rate (Hz), after (seconds before vibrato starts),
# rough (uneven pulses), drift (cents of wandering), scoop (semitones it slides up into a phrase), ring (0-1: the 3 kHz shine trained singers have), speed (consonant length),
# lisp (where the hiss of s sits), walls (how soft the mouth is: above 1 the resonances are wider and the vowels less pointed),
# box (0-1: only the hand-built voice reads it)
# Measured on 38 real takes: women sit around note 64 and men around 52; vibrato is 60-67 cents each way at 5.7 Hz when a trained singer uses it and 15-17 cents of wobble is left when
# they try to sing straight; pitch drifts about 10 cents inside a note; a phrase starts within 20 cents of its note, not a slide of a semitone or more.
BODY = dict(mouth=1.0, centre=55, breath=.25, open=.58, bright=2600, vib=45, rate=5.7, after=.05, rough=.008, drift=10, scoop=.3, ring=.3, speed=1.0, lisp=1.0, walls=1.0, box=0)
BODIES = dict(
    ana=dict(mouth=1.17, centre=64, breath=.45, open=.66, bright=2900, vib=50, rate=5.8, scoop=.4),
    leo=dict(mouth=1.0, centre=52, breath=.25, open=.56, bright=2800, vib=45, rate=5.5),
    nox=dict(mouth=.92, centre=48, breath=.2, open=.5, bright=2100, vib=30, rate=5.1, rough=.014),
    wisp=dict(mouth=1.2, centre=66, breath=.9, open=.78, bright=2000, vib=17, rate=5.4, after=.3),
    belt=dict(mouth=1.12, centre=66, breath=.12, open=.46, bright=4200, vib=65, rate=5.9, ring=.7, scoop=.6),
    mae=dict(mouth=1.17, centre=64, breath=.3, bright=2800, vib=50, rate=5.8, scoop=.4, box=1),
    sol=dict(mouth=1.0, centre=52, breath=.3, bright=2800, vib=45, rate=5.5, box=1),
)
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


def heard(x, sr=SR):
    """The words a listener that never saw them makes out: speech-to-text on the sound."""
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    global _w; _w = globals().get("_w") or WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
    s, _ = _w.transcribe(resample_poly(x, 160, 441).astype("f4"), language="en", beam_size=5, condition_on_previous_text=False); return " ".join(t.text.strip() for t in s)


def match(a, b):
    """How much of the written words was heard, 0 to 1."""
    import difflib
    p = lambda t: re.sub(r"[^a-z ]", "", t.lower()).split(); return difflib.SequenceMatcher(None, p(a), p(b)).ratio()


# ---------------------------------------------------------------- the one tie left to the hand-built voice
# neural.py's `pitch=curve` borrows the pitch line the hand-built voice would sing: it swaps this file's `sing` for a function that only reads the pitch, then calls `perform`.
# That performer is research now (research/voice/tools/built.py). The two names below pass the call on while that file is there. Without it `perform` raises ImportError and
# neural.py sings with its own pitch. Once neural.py stops asking, delete everything under this line.
def _built():
    d = f"{ROOT}/research/voice/tools"
    if not os.path.exists(f"{d}/built.py"): raise ImportError("the hand-built voice is not on this computer (research/voice/tools/built.py)")
    if d not in sys.path: sys.path.append(d)
    import built; return built


def sing(*a, **k):
    """The hand-built throat makes the sound (research/voice/tools/throat.py)."""
    return _built().sing(*a, **k)


_sing = sing


def perform(syl, V, seed=1, lead=.45, puppet=None):
    """One phrase as the hand-built voice performs it. Whatever this file's `sing` is when it is called makes the sound, so a caller can swap it."""
    b = _built(); keep = b.sing; b.sing = keep if sing is _sing else sing
    try: return b.perform(syl, V, seed, lead, puppet)
    finally: b.sing = keep


if __name__ == "__main__": print(__doc__)
