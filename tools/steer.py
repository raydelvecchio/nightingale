"""Steering: makes a sung vocal follow a track, the way a producer places a voice. It works on score text, rendered takes and song files, so it serves any singer: the neural one (neural.py), and the research model (research/voice/tools/own.py) while that file is there.
steer.py say "WORDS" [--who "a deep man, warm"] [--engine neural|own] [--song SONG [--bar N] | --bpm N --key "A minor"] [--bars N] [--feel chant|sung] [--seed N] [--takes 3] [--once] [--rules] [--sing] [--out NAME]
                                                            ask in words, get a line a singer can sing: rhythm on the grid, notes in the key, a voice cast from the description; --sing sings and checks it. The singer is the neural one (DiffSinger voices, rated 4) unless --engine own
                                                            (the research model, stopped on 28 Dec: research/voice/tools/own.py, which may be absent; nothing else here needs it);
                                                            what `study` learned is used by itself (and learned again when the labels have grown); --rules writes by rule alone
steer.py line SONG.song "WORDS" [--who "a deep man"] [--voice tiger] [--as f1|f3|m1|m3] [--at SECTION | --bar N] [--name NAME] [--level -9] [--bars N] [--slow 1|2|4 | --slower] [--feel chant|robot|sung] [--seed N] [--once] [--lang es] [--accent british|london|latin]
                                                            the same line written INTO a song, as `./nightingale sing` does: a `sing NAME voice=V [as=SINGER] | @BEAT word:NOTE:BEATS ...` statement,
                                                            a vox track in front and a pattern in the section; the same name again replaces the line and keeps its place. Nothing is sung here.
                                                            The notes agree with the bass and chords where the line plays and move like a hook; with --as they lie inside what that real singer sings.
                                                            Above 136 BPM (an 8th note under 0.22 s) the line is written in half time, over four bars (WEAK_S and the floors beside it); --slow N names the
                                                            setting, --slower writes the line of that name one setting slower: the cure when the gate hears it as spoken or choppy (`lines` prints `slower NAME`).
                                                            --spoken [--repeat 4] writes a `chant NAME | words` statement instead
steer.py lines SONG.song OUTDIR [--draft]                   what a render runs first: sings every `sing` statement that changed (all in one call of the neural singer, once, in its own pitch style) into
                                                            OUTDIR/NAME.wav, re-records the ones with as=SINGER in that real singer's voice, makes every changed `chant` statement (research/voice/tools/chant.py),
                                                            sends each through the vocal chain and through the gate (tools/ear.py) after every step; prints the seconds of each step, a `!` for every fault
                                                            and `held NAME` for a line that is not ready to be played. A line is sung once, at tune=vowel unless it says tune= (TUNE)
steer.py check SONG.song [--line NAME] [--fix]              every sung note against what the song plays under it: one `!` line for each note that clashes, exit 1 when any; --fix writes the nearest notes that agree
steer.py placed SONG.song [NAME]                            where a line plays and how it was made (for `./nightingale audition line`)
steer.py cast "a low husky man"                             only the casting for the own model (research): which singer and settings, what is honoured, approximated or not possible yet
steer.py study [LABELS]                                     learn how the listener's records place syllables and move between notes (counts only, never a line or a word of a record), from
                                                            TEMPORARY/steer/labels/library.jsonl; says how many clips each count rests on; safe to run again as the file grows
steer.py fit SCORE SONG [--out NEW] [--half] [--straight] [--snap] [--range A3-E5]      a copy of the score on the song's tempo, key, swing and groove
steer.py fit SCORE --bpm N --key "X minor" [--swing N]                                   the same without a song
steer.py from AUDIO [--dry]                                 any track (wav, aiff, mp3): tempo, every beat and bar line, key, loud and quiet parts; writes the numbers and a score to start from
steer.py check SCORE [SET] [SOUND] [--song SONG] [--tol 20] [--fast] [--each]           a sung take against its score: where every vowel opens against the beat (ms), every note (cents), the words heard
steer.py lock SCORE [--engine neural|own] [--tol 10] [--feel late=12|early=8|human=15|learned] [--sound A,B] [--voice V] [--rounds 5]
                                                            sing, measure, move each syllable's start (its end stays), sing again, until the vowels open on the beat; writes SCORE_lock
steer.py harmony SCORE SOUND third|fifth|octave|low [--song SONG] [--bar N]             a second voice that follows the key, and the song's chords when a song is given
steer.py double SCORE SOUND [--wide]                        the same line sung again a few ms and cents apart, to the side (--wide: one each side)
steer.py adlibs SCORE [SOUND] [--write]                     the gaps of a beat or more between phrases, where an ad-lib fits; --write adds an empty sound to fill in
steer.py place SCORE SONG [--bar N] [--write NAME] [--short] [--level -11] [--back A,B]  the track, pattern and section lines the song needs; --write saves a copy of the song with them,
                                                            renders it and measures the voice inside it (--short: only the section the voice is in)
steer.py click SCORE SET SOUND OUT.wav [--song SONG]        the take with a click on every beat, to hear whether it is on it
steer.py prove [neural|own] [--voice V] [--bpm 128,140] [--lines 12] [--takes 2]                   test lines sung once: which sounds make a vowel open early or late against the beat, at each tempo
steer.py learn [--hold SINGER] [--dry]                      teach the timing ruler from hand-marked real singers and test it on songs it never saw (log every run in research/voice/LOG.md)
A score is never changed: every command writes a new one (to songs/, which stays on this computer) and says where.
Numbers are printed with their units; a line that starts with ! is something to fix before the person hears it. (gradual start) marks a vowel after l r w y h, which no ruler times finely.
One job at a time and two processor threads at most; it waits when the computer is short of memory."""
import copy, math, os, re, sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_k, "2")  # this tool is light on purpose: it runs beside training
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = "C C# D D# E F F# G G# A A# B".split()
SEM = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
SHORT = .15  # seconds: a syllable shorter than this is hard to sing as a word
MATCHBAR = 2.  # the data agent's bar for "these sounds belong to these words" (its `match`): under it a clip is not studied
WORDTOP = 69  # A4. Lines that held notes above it lost their words on the own model: 7 of 9 takes under 72% (two sopranos, 28 Dec), against 100% on the two takes that stayed under it


# ---------------------------------------------------------------- notes and keys
def midi(n):
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d)", n)
    if not m: raise ValueError(f"a note is like C4, not '{n}'")
    return SEM[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]] + 12 * int(m[3]) + 12


def note(m): return NAMES[int(round(m)) % 12] + str(int(round(m)) // 12 - 1)


def tonic(key):
    m = re.match(r"\s*([A-G])([#b]?)\s*(\w*)", key)
    if not m: raise ValueError(f"a key is like 'A minor' or 'C major', not '{key}'")
    return (SEM[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]]) % 12, "major" if m[3].lower().startswith("maj") else "minor"


def scale(key):
    r, mode = tonic(key); return [(r + s) % 12 for s in ([0, 2, 4, 5, 7, 9, 11] if mode == "major" else [0, 2, 3, 5, 7, 8, 10])]


def num(x): return f"{x:.4f}".rstrip("0").rstrip(".") or "0"


def rel(p): return os.path.relpath(os.path.abspath(p), ROOT) if os.path.abspath(p).startswith(ROOT + os.sep) else p


def setname(path): return os.path.splitext(os.path.basename(path))[0]


def word(w): return w.strip("{}").rstrip("!?").replace("_", " ")


# ---------------------------------------------------------------- a score, kept as the text it is
class Score:
    """rows: every line of the file. A sung line holds its syllables: word, notes (midi) and edges (the beat where each note starts, and where the last one ends).
    Beats count from the start of the file, which is beat 0 of bar 1. Whatever this tool does not understand (bodies, voices, comments for one singer) is kept as written."""

    def __init__(s, path):
        s.path = path; s.bpm = 120.; s.key = "A minor"; s.rows = []; cur = None
        for no, raw in enumerate(open(path), 1):
            raw = raw.rstrip("\n"); m = re.search(r"(^|\s)#.*", raw); body = (raw[:m.start()] if m else raw).strip(); w = body.split()
            try:
                if not w: s.rows.append(dict(kind="text", raw=raw))
                elif w[0] == "bpm": s.bpm = float(w[1]); s.rows.append(dict(kind="bpm", raw=raw))
                elif w[0] == "key": s.key = " ".join(w[1:]); tonic(s.key); s.rows.append(dict(kind="key", raw=raw))
                elif w[0] == "sound": cur = w[1]; s.rows.append(dict(kind="sound", name=cur, raw=raw))
                elif w[0] == "take": s.rows.append(dict(kind="take", sound=cur, opts=dict(a.split("=", 1) for a in w[1:])))
                elif w[0].startswith("@"):
                    if cur is None: raise ValueError("start with: sound NAME")
                    s.rows.append(dict(kind="line", sound=cur, syl=s.read(float(w[0][1:]), w[1:]), note=raw[m.start():].strip() if m else ""))
                else: s.rows.append(dict(kind="text", raw=raw))
            except (ValueError, IndexError) as e: raise ValueError(f"{rel(path)} line {no}: {e}")

    @staticmethod
    def read(at, toks):
        t = at; out = []
        for tok in toks:
            w, _, rest = tok.partition(":")
            if w == "_": t += float(rest); continue
            f = rest.split(":")
            if len(f) < 2 or not f[0] or not f[1]: raise ValueError(f"write it as word:NOTE:BEATS, not '{tok}'")
            N = f[0].split("/"); B = f[1].split("/")
            if len(N) != len(B): raise ValueError(f"'{tok}': as many lengths as notes")
            for k, (nn, bb) in enumerate(zip(N, B)):
                ms = [midi(x) for x in nn.split("~")]; ds = [float(x) for x in bb.split("~")]
                if len(ms) != len(ds): raise ValueError(f"'{tok}': as many lengths as notes")
                e = [t]
                for d in ds: e.append(e[-1] + d)
                out.append(dict(word=w, k=k, of=len(N), midi=ms, edges=e, extra=":".join(f[2:]), tied=bool(out) and abs(out[-1]["edges"][-1] - t) < 1e-6)); t = e[-1]
        if not out: raise ValueError("the line has no words")
        return out

    @staticmethod
    def text(row):
        """A sung line back as text. A syllable that was joined to the one before stays joined, and no note gets shorter than a hundredth of a beat."""
        syl = row["syl"]
        for y in syl: y["edges"] = [round(e, 4) for e in y["edges"]]
        for a, b in zip(syl, syl[1:]):
            if b["tied"] or b["edges"][0] < a["edges"][-1]: a["edges"][-1] = b["edges"][0]
        for i, y in enumerate(syl):
            e = y["edges"]
            for k in range(1, len(e)): e[k] = max(e[k], round(e[k - 1] + .01, 4))
            if i + 1 < len(syl) and syl[i + 1]["edges"][0] < e[-1]: syl[i + 1]["edges"][0] = e[-1]
        out = [f"@{num(syl[0]['edges'][0])}"]; i = 0
        while i < len(syl):
            g = syl[i:i + syl[i]["of"]]; i += len(g)
            out.append(f"{g[0]['word']}:" + "/".join("~".join(note(m) for m in y["midi"]) for y in g) + ":" + "/".join("~".join(num(b - a) for a, b in zip(y["edges"], y["edges"][1:])) for y in g) + (":" + g[0]["extra"] if g[0]["extra"] else ""))
            if i < len(syl) and syl[i]["edges"][0] - g[-1]["edges"][-1] > 5e-4: out.append(f"_:{num(syl[i]['edges'][0] - g[-1]['edges'][-1])}")
        return " ".join(out) + ("  " + row["note"] if row["note"] else "")

    def sounds(s):
        """{name: dict(takes=[rows], lines=[rows])} in the order written."""
        out = {}
        for r in s.rows:
            if r["kind"] == "sound": out.setdefault(r["name"], dict(takes=[], lines=[]))
            elif r["kind"] in ("take", "line"): out[r["sound"]][r["kind"] + "s"].append(r)
        return out

    def syllables(s, sound=None): return [y for r in s.rows if r["kind"] == "line" and sound in (None, r["sound"]) for y in r["syl"]]

    def sec(s, beats): return beats * 60 / s.bpm

    def add(s, name, takes, lines, why=""):
        """A new sound at the end of the score (it replaces one of the same name)."""
        s.rows = [r for r in s.rows if not (r.get("name") == name or r.get("sound") == name or r.get("for") == name)]
        if why: s.rows.append(dict(kind="text", raw=f"# {why}", **{"for": name}))
        s.rows.append(dict(kind="sound", name=name, raw=f"sound {name}"))
        s.rows += [dict(kind="take", sound=name, opts=dict(t)) for t in takes] + [dict(kind="line", sound=name, syl=copy.deepcopy(l["syl"]), note=l.get("note", "")) for l in lines]

    def save(s, path, head=()):
        out = [f"# {h}" for h in head]
        for r in s.rows:
            k = r["kind"]; c = (lambda m: "  " + m.group(0).strip() if m else "")(re.search(r"(^|\s)#.*", r.get("raw", "")))
            out.append(f"bpm {num(s.bpm)}{c}" if k == "bpm" else f"key {s.key}{c}" if k == "key" else "take " + " ".join(f"{a}={b}" for a, b in r["opts"].items()) if k == "take" else s.text(r) if k == "line" else r["raw"])
        if not any(r["kind"] == "bpm" for r in s.rows): out.insert(len(head), f"bpm {num(s.bpm)}")
        if not any(r["kind"] == "key" for r in s.rows): out.insert(len(head) + 1, f"key {s.key}")
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True); open(path, "w").write("\n".join(out) + "\n"); s.path = path


# ---------------------------------------------------------------- a song, as far as a voice needs to know it
def song(path):
    """Tempo, key, swing, groove, tracks, patterns and sections of a .song file."""
    S = dict(path=path, title="", bpm=128., key="A minor", swing=50., groove=[0.] * 16, tracks={}, patterns={}, sections=[])
    for raw in open(path):
        l = re.sub(r"(^|\s)#.*", "", raw).strip(); w = l.split()
        if not w: continue
        if w[0] == "title": S["title"] = " ".join(w[1:])
        elif w[0] == "bpm": S["bpm"] = float(w[1])
        elif w[0] == "key": S["key"] = " ".join(w[1:])
        elif w[0] == "swing": S["swing"] = float(w[1])
        elif w[0] == "groove": S["groove"] = [float(x) for x in w[1:] if x != "|"][:16]
        elif w[0] == "track" and len(w) > 2: S["tracks"][w[1]] = dict(kind=w[2], opts=dict(a.split("=", 1) for a in w[3:] if "=" in a))
        elif w[0] == "pattern" and len(w) > 2: S["patterns"][w[1]] = dict(track=w[2], steps=w[3:])
        elif w[0] == "section" and len(w) > 2: S["sections"].append(dict(name=w[1], bars=int(w[2]), uses=w[3:]))
    if len(S["groove"]) != 16: raise ValueError(f"{rel(path)}: groove takes 16 numbers")
    return S


def steptime(p, bpm, swing=50., groove=None):
    """Seconds from a bar line to 16th step p (it may fall between steps), as the renderer plays it: every second 16th is late by the swing, and each step of the bar by its groove."""
    sp = 15 / bpm; g = groove or [0.] * 16; at = lambda k: (k + (k % 2) * (swing - 50) / 50) * sp + g[k % 16] / 1000
    a = math.floor(p + 1e-9); f = p - a
    return at(a) if f < 1e-9 else at(a) * (1 - f) + at(a + 1) * f


# ---------------------------------------------------------------- fit: a score onto a song
def fit(path, song_path=None, bpm=None, key=None, swing=None, out=None, half=False, straight=False, snap=False, span=None):
    sc = Score(path); S = song(song_path) if song_path else dict(bpm=sc.bpm, key=sc.key, swing=50., groove=[0.] * 16)
    if bpm: S["bpm"] = float(bpm)
    if key: tonic(key); S["key"] = key
    if swing: S["swing"] = float(swing)
    was = dict(bpm=sc.bpm, key=sc.key); syl = sc.syllables(); print(f"{rel(path)} -> " + (rel(song_path) if song_path else f"{num(S['bpm'])} BPM, {S['key']}"))
    # ---- tempo: beats stay beats. Half time doubles every length, for a line that would be gabbled at the song's tempo
    if half:
        for y in syl: y["edges"] = [2 * e for e in y["edges"]]
    sc.bpm = S["bpm"]; d = [(sc.sec(y["edges"][-1] - y["edges"][0]), y) for y in syl]; lo = min(d, key=lambda x: x[0]); few = [y for t, y in d if t < SHORT]
    print(f"tempo   {num(was['bpm'])} -> {num(sc.bpm)} BPM" + (f", sung {abs(sc.bpm / was['bpm'] - 1) * 100:.0f}% {'faster' if sc.bpm > was['bpm'] else 'slower'}" if sc.bpm != was["bpm"] else "") + (", at half time" if half else "") + f"; the shortest syllable lasts {lo[0] * 1000:.0f} ms ('{word(lo[1]['word'])}')")
    if few: print(f"! {len(few)} syllables last under {SHORT * 1000:.0f} ms at this tempo ({', '.join(sorted({word(y['word']) for y in few}))}): a singer gabbles them. Give them longer notes, or sing the line at half time (--half)")
    # ---- key: move every note by the same interval, so the tune is the same tune
    (r0, m0), (r1, m1) = tonic(was["key"]), tonic(S["key"]); st = (r1 - r0 + (0 if m0 == m1 else 3 if m1 == "minor" else -3)) % 12; st = st - 12 if st > 6 else st
    if span:
        lo_, hi_ = span; ms = [m for y in syl for m in y["midi"]]; best = min((st + 12 * k for k in range(-3, 4)), key=lambda x: (sum(m + x < lo_ or m + x > hi_ for m in ms), abs(x))); st = best
    for y in syl: y["midi"] = [m + st for m in y["midi"]]
    ok = scale(S["key"]); off = [(y, k) for y in syl for k, m in enumerate(y["midi"]) if m % 12 not in ok]; sc.key = S["key"]
    if snap:
        for y, k in off: y["midi"][k] = min((y["midi"][k] + x for x in (-1, 1, -2, 2)), key=lambda m: (m % 12 not in ok, abs(m - y["midi"][k])))
    ms = [m for y in syl for m in y["midi"]]
    print(f"key     {was['key']} -> {S['key']}: " + (f"every note moves {abs(st)} semitone{'s' * (abs(st) != 1)} {'up' if st > 0 else 'down'}" if st else "the notes stay where they are") + (" (the relative key: same notes, new home)" if m0 != m1 else "") + f"; they now run {note(min(ms))} to {note(max(ms))}")
    if off: print(f"! {len(off)} notes are outside {S['key']} ({', '.join(sorted({word(y['word']) + ' ' + note(y['midi'][k] if not snap else y['midi'][k]) for y, k in off}))})" + (": moved to the nearest note of the key (--snap)" if snap else ": they will rub against the chords. --snap moves them into the key"))
    if span and (min(ms) < span[0] or max(ms) > span[1]): print(f"! the notes run {note(min(ms))} to {note(max(ms))}, outside the range asked for ({note(span[0])} to {note(span[1])})")
    # ---- swing and groove: each start moves to where the song's drums put that step
    sw = S["swing"]; gr = S["groove"]; b = 60 / sc.bpm; warp = lambda x: x if straight else (steptime(4 * x, sc.bpm, sw, gr) - steptime(0, sc.bpm, sw, gr)) / b; mv = []
    for y in syl:
        e = [warp(x) for x in y["edges"]]; mv.append((e[0] - y["edges"][0]) * b * 1000); y["edges"] = e
    if straight or (sw == 50 and not any(gr)): print("feel    straight: no swing or groove applied")
    else: print(f"feel    swing {num(sw)} and the groove of the song: starts move {min(mv):+.1f} to {max(mv):+.1f} ms ({sum(abs(m) > .5 for m in mv)} of {len(mv)} syllables), the same as its drums on those steps")
    out = out or f"{ROOT}/songs/{re.sub(r'[^A-Za-z0-9]+', '_', setname(path))}_{re.sub(r'[^A-Za-z0-9]+', '_', setname(song_path) if song_path else num(sc.bpm))}.txt"
    if os.path.abspath(out) == os.path.abspath(path): raise ValueError("that would overwrite the score: give another name with --out")
    sc.save(out, [f"fitted by tools/steer.py from {rel(path)} ({num(was['bpm'])} BPM, {was['key']}) to " + (rel(song_path) if song_path else "the tempo and key below") + ": edit the source and fit again"])
    print(f"wrote   {rel(out)}  (sings into sounds/{setname(out)}/)"); return out


# ---------------------------------------------------------------- the ear: where every vowel really starts
# A singer is on the beat when the vowel opens on it; the consonants before it are sung early. So timing is measured at vowel starts.
# Two small networks look at 200 ms of sound around each 5 ms frame. One says what kind of speech sound it is, the other whether a vowel opens right there.
# They learned that from real singers whose every sound was marked by hand (GTSinger), and are tested on songs they never heard and on a singer they never heard.
# Their weights are in models/steer/ (made by `steer.py learn`, never committed).
SRA, HOP, WIN, NFFT, NMEL = 22050, 110, 441, 1024, 32
FPS = SRA / HOP
CTX = (-20, -14, -10, -7, -5, -3, -2, -1, 0, 1, 2, 3, 5, 7, 10, 14, 20)
VOWELS = set("IY IH EH AE AA AO UH UW AH ER EY AY OW AW OY AX".split())
KINDS = ("pause", "vowel", "nasal", "glide", "buzz", "hiss", "stop", "plosive")
KIND = dict({v: 1 for v in VOWELS}, **{c: 2 for c in ("M", "N", "NG")}, **{c: 3 for c in "LRWY"}, **{c: 4 for c in ("V", "DH", "Z", "ZH")}, **{c: 5 for c in ("F", "TH", "S", "SH", "HH")},
            **{c: 6 for c in ("B", "D", "G", "JH")}, **{c: 7 for c in ("P", "T", "K", "CH")}, SP=0, AP=0)
EAR = f"{ROOT}/models/steer/ear.npz"
_mel = _ear = None


def picture(x, sr):
    """The sound as the ear reads it: one row every 5 ms, 32 bands from 80 Hz to 10 kHz in dB under the loud moments of the file. Row k is centred on k * HOP / SRA seconds."""
    import numpy as np
    from scipy.signal import resample_poly
    global _mel
    if _mel is None:
        f = np.fft.rfftfreq(NFFT, 1 / SRA); mel = lambda h: 2595 * np.log10(1 + h / 700); e = 700 * (10 ** (np.linspace(mel(80), mel(10000), NMEL + 2) / 2595) - 1)
        _mel = np.array([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None) for a, b, c in zip(e, e[1:], e[2:])]).T
    x = x.mean(1) if x.ndim > 1 else x
    if sr != SRA: g = math.gcd(SRA, int(sr)); x = resample_poly(x, SRA // g, int(sr) // g)
    x = np.pad(x.astype("f4"), WIN // 2); n = 1 + (len(x) - WIN) // HOP; w = np.hanning(WIN).astype("f4"); out = np.empty((n, NMEL), "f4")
    for a in range(0, n, 4096):  # in pieces, so a long file stays small in memory
        i = np.arange(WIN)[None] + HOP * np.arange(a, min(n, a + 4096))[:, None]; out[a:a + 4096] = 10 * np.log10(np.abs(np.fft.rfft(x[i] * w, NFFT)) ** 2 @ _mel + 1e-10)
    return np.clip(out - np.percentile(out.max(1), 95), -80, 10)


def around(M, idx=None):
    """Each frame with the frames around it (100 ms each way), which is what tells a held l from the vowel after it."""
    import numpy as np
    k = max(CTX); P = np.pad(M, ((k, k), (0, 0)), mode="edge"); idx = np.arange(len(M)) if idx is None else np.asarray(idx)
    return np.concatenate([P[idx + k + c] for c in CTX], 1)


def ear():
    import numpy as np
    global _ear
    if _ear is None:
        if not os.path.exists(EAR): raise ValueError("the ear has not been trained on this computer: run `steer.py learn` (needs the real singers in models/own/data)")
        _ear = dict(np.load(EAR))
    return _ear


def hear(M):
    """For every frame, how well the sound fits each kind of speech sound: log of (how sure the ear is) over (how common that kind is), so a rare sound is not drowned by vowels."""
    import numpy as np
    W = ear(); out = []; n = sum(k.startswith("w") for k in W)
    for a in range(0, len(M), 20000):
        h = (around(M, np.arange(a, min(len(M), a + 20000))) - W["mu"]) / W["sd"]
        for k in range(n): h = h @ W[f"w{k}"] + W[f"b{k}"]; h = np.maximum(h, 0) if k < n - 1 else h
        h = h - h.max(1, keepdims=True); p = np.exp(h); out.append(np.log(np.clip(p / p.sum(1, keepdims=True), 1e-4, 1)) - np.log(W["prior"]))
    return np.concatenate(out)


def onsets(L, T, gaps, band=.15):
    """Where each vowel starts. L: what hear() gives. T: where the score expects each vowel (seconds, in order). gaps[j]: the kinds of sound the score puts between vowel j-1 and
    vowel j (a set of KINDS numbers; empty when two vowels run together, and then the join cannot be timed). The sound is split into gap, vowel, gap, vowel ... in the one way that fits
    the ear best, with every vowel starting within `band` seconds of where it was expected. Returns the start of each vowel in seconds and how sure it is (0 to 1)."""
    import numpy as np
    n = len(T); F = len(L); K = 2 * n + 1; inf = 1e18; lo = np.zeros(K, int); hi = np.full(K, F); skip = np.zeros(K, bool); E = np.empty((F, K), "f4"); E[:, 1::2] = L[:, 1:2]
    for j in range(n + 1): E[:, 2 * j] = L[:, sorted(gaps[j] | ({0} if j in (0, n) or not gaps[j] else set()))].max(1) if j < len(gaps) else L[:, 0]
    for j in range(n): lo[2 * j + 1] = int(round((T[j] - band) * FPS)); hi[2 * j + 1] = int(round((T[j] + band) * FPS)); skip[2 * j] = j > 0 and not gaps[j]
    a = max(0, lo[1] - int(.5 * FPS)); z = min(F, hi[K - 2] + int(2 * FPS))  # only the stretch that holds the singing
    D = np.full(K, -inf); D[0] = E[a, 0]; back = np.zeros((z - a, K), np.int8); sk = np.concatenate([[False], skip[:-1]])
    if lo[1] <= a: D[1] = E[a, 1]
    for t in range(a + 1, z):
        ok = (t >= lo) & (t <= hi); m1 = np.concatenate([[-inf], D[:-1]]); m2 = np.concatenate([[-inf, -inf], D[:-2]]); m1[~ok] = -inf; m2[~(ok & sk)] = -inf
        c = np.stack([D, m1, m2]); b = c.argmax(0); D = c[b, np.arange(K)] + E[t]; back[t - a] = b
    k = K - 1 if D[K - 1] >= D[K - 2] else K - 2; start = np.full(K, -1)
    for t in range(z - 1, a, -1):
        b = back[t - a, k]
        if b: start[k] = t; k -= b
    start[k] = a; out = np.full(n, np.nan); sure = np.zeros(n); onsets.ends = [(start[2 * j + 2] if start[2 * j + 2] > 0 else z) / FPS for j in range(n)]  # where each vowel stops, for whoever wants the pitch inside it
    for j in range(n):
        f = start[2 * j + 1]
        if f < 1 or f > F - 2 or (j and not gaps[j]): continue
        d = E[:, 2 * j + 1] - E[:, 2 * j]; out[j] = (f - 1 + d[f - 1] / (d[f - 1] - d[f])) / FPS if d[f - 1] < 0 <= d[f] else (f - .5) / FPS  # between two frames, where vowel overtakes what came before
        sure[j] = min((d[max(a, f - 6):f] < 0).mean(), (d[f:f + 6] > 0).mean())
    return out, sure


def last(gap, ph=None):
    """The kind of sound right before a vowel, by name: what decides how sharp its start is."""
    return KINDS[KIND[ph]] if ph else "pause"


def gts():
    """The real singers used to teach and test the ear: (singer, song, wav path, sounds, seconds of each)."""
    import json
    D = f"{ROOT}/models/own/data"; meta = f"{D}/dl/gts_en_meta.json"
    if not os.path.exists(meta): raise ValueError("no real singers here: models/own/data/dl/gts_en_meta.json is what the research model's tool downloads (research/voice/tools/own.py)")
    out = []
    for e in json.load(open(meta)):
        f = f"{D}/gts/{e['wav_fn']}"; ph = [re.sub(r"\d|_en|[<>]", "", p) for p in e["ph"]]
        if os.path.exists(f) and all(p in KIND for p in ph): out.append((e["singer"], e["item_name"].split("#")[3], f, ph, e["ph_durs"]))
    return out


def learn(per=900, hold=None, save=True, seed=1):
    """Teach the ear from real singers, then test it on what it did not hear: songs kept aside, or a whole singer (hold=NAME)."""
    import numpy as np, soundfile as sf, zlib, time, warnings
    from sklearn.neural_network import MLPClassifier
    warnings.filterwarnings("ignore"); rng = np.random.default_rng(seed); clips = gts(); by = {}
    for c in clips: by.setdefault(c[0], []).append(c)
    held = lambda c: c[0] == hold if hold else zlib.crc32(c[1].encode()) % 8 == 0
    mix = {s: [by[s][i] for i in rng.permutation(len(by[s]))] for s in by}; tr = [c for s in mix for c in [x for x in mix[s] if not held(x)][:per]]; te = [c for s in mix for c in [x for x in mix[s] if held(x)][:300 if hold else 120]]
    print(f"teaching on {len(tr)} clips of {', '.join(sorted({c[0] for c in tr}))}; testing on {len(te)} clips " + (f"of {hold}, a singer it never hears" if hold else "from songs it never hears"), flush=True)
    def read(c):
        x, sr = sf.read(c[2], dtype="float32"); M = picture(x, sr); e = np.cumsum(c[4]); t = np.arange(len(M)) / FPS; return M, np.array([KIND[p] for p in c[3]])[np.minimum(np.searchsorted(e, t, side="right"), len(e) - 1)], e
    X = []; Y = []; t0 = time.time()
    for c in tr:
        M, lab, e = read(c)
        if abs(e[-1] - len(M) / FPS) > .3: continue
        near = np.zeros(len(M), bool)
        for b in e[:-1]: near[max(0, int((b - .06) * FPS)):int((b + .06) * FPS) + 1] = True
        i = np.flatnonzero(near | (rng.random(len(M)) < .25)); X.append(around(M, i)); Y.append(lab[i])
    X = np.concatenate(X); Y = np.concatenate(Y)
    if len(X) > 520000: i = rng.choice(len(X), 520000, replace=False); X = X[i]; Y = Y[i]
    mu = X.mean(0); sd = X.std(0) + 1e-3; X -= mu; X /= sd; print(f"  {len(X)} frames read in {time.time() - t0:.0f} s; training", flush=True); t0 = time.time()
    net = MLPClassifier((256, 128), batch_size=512, max_iter=40, early_stopping=True, validation_fraction=.05, n_iter_no_change=4, random_state=seed).fit(X, Y); n = len(net.coefs_)
    W = dict(mu=mu.astype("f4"), sd=sd.astype("f4"), prior=np.maximum(np.bincount(Y, minlength=len(KINDS)) / len(Y), 1e-3).astype("f4"), bias=np.zeros(len(KINDS), "f4"), **{f"w{k}": w.astype("f4") for k, w in enumerate(net.coefs_)}, **{f"b{k}": b.astype("f4") for k, b in enumerate(net.intercepts_)})
    full = np.zeros((W[f"w{n - 1}"].shape[0], len(KINDS)), "f4"); fb = np.full(len(KINDS), -30, "f4"); full[:, net.classes_] = W[f"w{n - 1}"]; fb[net.classes_] = W[f"b{n - 1}"]; W[f"w{n - 1}"] = full; W[f"b{n - 1}"] = fb
    del X; global _ear; _ear = W; print(f"  trained in {time.time() - t0:.0f} s ({net.n_iter_} passes)", flush=True)
    # ---- the test: the score is given wrong on purpose (the whole clip up to 60 ms off, each vowel 30 ms more), and the ear has to find where the singer really was
    err = []; kind = []; unsure = 0; right = []
    for c in te:
        M, lab, e = read(c)
        if abs(e[-1] - len(M) / FPS) > .3: continue
        L = hear(M); right.append((L.argmax(1) == lab).mean()); ph = c[3]; st = np.r_[0, e[:-1]]; v = [k for k, p in enumerate(ph) if p in VOWELS and not (k and ph[k - 1] == p)]
        if not v: continue
        T = np.array([st[k] for k in v]); gaps = [{KIND[p] for p in ph[(v[i - 1] + 1 if i else 0):k] if p not in VOWELS} for i, k in enumerate(v)] + [{KIND[p] for p in ph[v[-1] + 1:] if p not in VOWELS}]
        got, sure = onsets(L, np.sort(T + rng.uniform(-.06, .06) + np.clip(rng.normal(0, .03, len(T)), -.08, .08)), gaps)
        for i, (k, t, g, s) in enumerate(zip(v, T, got, sure)):
            if i and not gaps[i]: continue
            if not np.isfinite(g) or s < .67: unsure += 1; continue
            err.append((g - t) * 1000); kind.append(KINDS[KIND[ph[k - 1]]] if k else "pause")
    err = np.array(err); kind = np.array(kind); rep = lambda e: f"{np.mean(e):+.1f} ms on average, half within {np.median(np.abs(e)):.1f} ms, 90% within {np.percentile(np.abs(e), 90):.0f} ms, mean miss {np.mean(np.abs(e)):.1f} ms"
    print(f"  frames named right: {np.mean(right):.0%}. Tested on {len(err)} vowel starts ({unsure} more it was not sure of and left out)\n  against the hand-marked start, as heard: {rep(err)}")
    for i, k in enumerate(KINDS):
        if (kind == k).sum() > 20: W["bias"][i] = np.median(err[kind == k]); print(f"    after a {k:<8}{rep(err[kind == k])}  ({(kind == k).sum()})")
    fix = err - np.array([W["bias"][KINDS.index(k)] for k in kind]); print(f"  with each kind's usual lean taken out: {rep(fix)}; within 10 ms {np.mean(np.abs(fix) < 10):.0%}, within 20 ms {np.mean(np.abs(fix) < 20):.0%}")
    if save: os.makedirs(os.path.dirname(EAR), exist_ok=True); np.savez(EAR, **W); print(f"  kept in {rel(EAR)}")
    return err, kind


# ---------------------------------------------------------------- measuring a take against its score
def spoken(w):
    """A written word as speech sounds, split into syllables: [(consonants before, vowel, consonants after)]."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from phones import say, syllables
    w = w.rstrip("!?"); return syllables(say(w.replace("_", " ") if w.startswith("{") else w))


def expected(sc, sound):
    """Every syllable of one sound in the order it is sung: its entry in the score (y), the second its vowel should open (t), the kinds of sound between the vowel before and this one (gap),
    and the consonant right before the vowel (before; None after a silence)."""
    S = sc.sounds().get(sound)
    if not S: raise ValueError(f"{rel(sc.path)} has no sound '{sound}'. Sounds: {', '.join(sc.sounds())}")
    late = float(S["takes"][0]["opts"].get("late", 0)) / 1000 if S["takes"] else 0.; out = []; prev = None
    for r in sorted(S["lines"], key=lambda r: r["syl"][0]["edges"][0]):
        i = 0; new = True
        while i < len(r["syl"]):
            g = r["syl"][i:i + r["syl"][i]["of"]]; ph = spoken(g[0]["word"]); i += len(g)
            if len(ph) != len(g): raise ValueError(f"'{word(g[0]['word'])}' has {len(ph)} syllables: give it {len(ph)} notes and lengths separated by /")
            for y, (on, v, co) in zip(g, ph):
                rest = new or y["edges"][0] - prev[0]["edges"][-1] > .06 * sc.bpm / 60; new = False
                gap = ({0} if rest else set()) | {KIND[c] for c in (prev[1] if prev else [])} | {KIND[c] for c in on}
                out.append(dict(y=y, t=sc.sec(y["edges"][0]) + late, gap=gap, before=on[-1] if on else prev[1][-1] if prev and prev[1] and not rest else None, v=v, on=on, co=co, word=word(y["word"]))); prev = (y, co)
    return out


def measure(sc, sound, wav, plan=None, at=0.):
    """Listen to a take: when each vowel opened against when the score wanted it (plus `plan`, ms per syllable, when the voice is meant to sit off the beat; `at`: the second of the file
    where the score's beat 0 falls). Returns one dict per syllable: word, beat, want and got (seconds), ms (late +, early -), sure (0-1), soft (after l r w y h the start is gradual, so less exact)."""
    import numpy as np, soundfile as sf
    ex = expected(sc, sound); x, sr = sf.read(wav, dtype="float32"); L = hear(picture(x, sr)); W = ear(); T = [e["t"] + at + (plan[i] / 1000 if plan is not None else 0) for i, e in enumerate(ex)]
    got, sure = onsets(L, T, [e["gap"] for e in ex] + [{0} | {KIND[c] for c in ex[-1]["co"]}]); rows = []
    for e, t, g, s, z in zip(ex, T, got, sure, onsets.ends):
        k = KIND[e["before"]] if e["before"] else 0; ms = (g - t) * 1000 - float(W["bias"][k]) if np.isfinite(g) else float("nan")
        rows.append(dict(word=e["word"], beat=e["y"]["edges"][0], want=t, got=t + ms / 1000, ms=ms, sure=float(s), ok=bool(np.isfinite(g) and s >= .67 and e["gap"]), vowel=(float(g) if np.isfinite(g) else t, float(z)), soft=e["before"] in ("L", "R", "W", "Y", "HH"), before=e["before"]))
    return rows


def timing(rows):
    """Mean, spread, mean miss and worst (ms) over the syllables that could be timed."""
    import numpy as np
    e = np.array([r["ms"] for r in rows if r["ok"]])
    if not len(e): return None
    w = max((r for r in rows if r["ok"]), key=lambda r: abs(r["ms"])); return dict(mean=float(e.mean()), spread=float(e.std()), miss=float(np.abs(e).mean()), worst=float(w["ms"]), word=w["word"], n=len(e), of=len(rows))


def told(t, what="vowels open"):
    return f"{what} {t['mean']:+.0f} ms from the beat on average, spread {t['spread']:.0f} ms, mean miss {t['miss']:.0f} ms, worst {t['worst']:+.0f} ms ('{t['word']}'); {t['n']} of {t['of']} timed" if t else "no vowel start could be timed"


def arrives(p, m, hop):
    """Where a note arrives, in semitones from its written pitch m (p: its pitch in note numbers, one value each hop seconds). There is one definition, tools/neural.py's `arrives`, and
    this is it: taken from that file's own text, because loading the whole singer to borrow twelve lines costs seconds on every render. A constraint on that file, said beside its
    `arrives` too: the function must stay free-standing (numpy and its own arguments). tools/ear.py takes it the same way, and takes `judged` from this file."""
    if not getattr(arrives, "f", None):
        import ast, numpy as np
        node = next(q for q in ast.parse(open(f"{ROOT}/tools/neural.py").read()).body if isinstance(q, ast.FunctionDef) and q.name == "arrives"); ns = dict(np=np)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "tools/neural.py", "exec"), ns); arrives.f = ns["arrives"]
    return arrives.f(p, m, hop)


def arrivals(x, sr, notes):
    """How far each written note ARRIVES from its pitch on a recorded sound, in cents (nan: not read), and how many whole octaves the take sits from the score. notes: (start, length,
    midi), in seconds. The recipe of research/voice/notes/fast.md ("One definition: where a note ARRIVES"): the pitch every 5 ms; for each note, from 30 ms before its start to its
    end, the longest run of frames that all have a pitch and each lie less than 100 cents from the frame before (the tracker gives f, t, k and s a pitch too, and those jump by
    hundreds of cents: the tracker's voiced flag alone is not to be trusted); a run under 30 ms is not read; then `arrives` on that run. arrivals.read: the seconds of each note's
    run, which is what `judged` asks about."""
    import numpy as np, warnings
    from scipy.signal import resample_poly
    warnings.filterwarnings("ignore"); import pyworld
    x = x.mean(1) if x.ndim > 1 else x; g = math.gcd(16000, int(sr)); y = resample_poly(x, 16000 // g, int(sr) // g).astype("f8"); f0, t = pyworld.harvest(y, 16000, f0_floor=60, f0_ceil=1200, frame_period=5); f0 = pyworld.stonemask(y, f0, t, 16000)
    p = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440), np.nan); out = []; runs = []
    for a, d, m in notes:
        i0, i1 = max(0, int(round((a - .03) / .005))), min(len(p), int(round((a + d) / .005))); best = (0, 0); s0 = None
        for i in range(i0, i1 + 1):
            ok = i < i1 and bool(np.isfinite(p[i])) and (s0 is None or abs(p[i] - p[i - 1]) < 1.)
            if ok and s0 is None: s0 = i
            elif not ok and s0 is not None:
                if i - s0 > best[1] - best[0]: best = (s0, i)
                s0 = i if i < i1 and np.isfinite(p[i]) else None
        out.append(100 * arrives(p[best[0]:best[1]], m, .005) if best[1] - best[0] >= 6 else np.nan); runs.append((best[1] - best[0]) * .005)
    arrivals.read = runs; out = np.array(out); oc = int(np.round(np.nanmedian(out) / 1200)) if np.isfinite(out).any() else 0; return out - 1200 * oc, oc


def pitches(x, sr, notes):
    """How far each written note is sung off, in cents, from the settled part of the note (start, length, midi: give the stretch where its vowel sounds);
    and how many whole octaves the take sits from the score."""
    import numpy as np, warnings
    from scipy.signal import resample_poly
    warnings.filterwarnings("ignore"); import pyworld
    x = x.mean(1) if x.ndim > 1 else x; g = math.gcd(16000, int(sr)); y = resample_poly(x, 16000 // g, int(sr) // g).astype("f8"); f0, t = pyworld.harvest(y, 16000, f0_floor=60, f0_ceil=1200, frame_period=5); f0 = pyworld.stonemask(y, f0, t, 16000); out = []
    for a, d, m in notes:
        v = f0[(t > a + .25 * d) & (t < a + .9 * d)]; v = v[v > 0]; out.append(1200 * np.log2(np.median(v) / (440 * 2 ** ((m - 69) / 12))) if len(v) > 2 else np.nan)
    out = np.array(out); oc = int(np.round(np.nanmedian(out) / 1200)) if np.isfinite(out).any() else 0; return out - 1200 * oc, oc


def understood(x, sr, text):
    """The share of the written words that speech-to-text gets back, and what it heard."""
    import numpy as np
    from scipy.signal import resample_poly
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vocal
    if not getattr(vocal, "_w", None):
        import ctranslate2, logging
        from faster_whisper import WhisperModel
        ctranslate2.set_log_level(logging.ERROR); vocal._w = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)
    x = x.mean(1) if x.ndim > 1 else x
    if sr != 44100: g = math.gcd(44100, int(sr)); x = resample_poly(x, 44100 // g, int(sr) // g)
    h = vocal.heard(x.astype("f4")); return share(text, h), h


def share(a, b):
    """How much of the written words was heard, 0 to 1: twice the longest run of words the two have in common, in order, over the words of both. (The quick matcher used before
    could count half of them when a line is sung twice and one of the two has a wrong word: it paired the good line with the wrong copy.)"""
    p = lambda t: re.sub(r"[^a-z ]", "", t.lower()).split(); A, B = p(a), p(b)
    if not A or not B: return 0.
    L = [[0] * (len(B) + 1) for _ in A] + [[0] * (len(B) + 1)]
    for i, u in enumerate(A):
        for j, v in enumerate(B): L[i + 1][j + 1] = L[i][j] + 1 if u == v else max(L[i][j + 1], L[i + 1][j])
    return 2 * L[len(A)][len(B)] / (len(A) + len(B))


def intent(path, sc=None):
    """A locked score has its starts moved so the singer lands right; what was meant is in the score it was locked from. Returns (the score to time against, ms behind the beat
    that was asked for, ms of looseness that was asked for)."""
    sc = sc or Score(path); m = re.match(r"# locked by tools/steer.py from (\S+) \((.*?)\)", open(path).readline())
    q = m and (m[1] if os.path.isabs(m[1]) else f"{ROOT}/{m[1]}")
    if not m or not os.path.exists(q): return sc, 0., 0.
    ref = Score(q); p = re.search(r"(\d+) ms (behind|ahead of) the beat", m[2]); l = re.search(r"loosened by (\d+) ms", m[2])
    if any(n not in ref.sounds() or len(ref.syllables(n)) != len(sc.syllables(n)) for n in sc.sounds()): return sc, 0., 0.
    return ref, (float(p[1]) * (1 if p[2] == "behind" else -1) if p else 0.), float(l[1]) if l else 0.


def check(path, st=None, only=None, song_path=None, tol=20., cents=30., words=True, each=False):
    """A sung take against its score: timing of every vowel, pitch of every note, and the words. Returns the number of problems."""
    import numpy as np, soundfile as sf
    st = st or setname(path); sc, push, loose = intent(path); S = sc.sounds(); bad = 0; G = song(song_path) if song_path else None; check.last = {}
    if only and only not in S: raise ValueError(f"{rel(path)} has no sound '{only}'. Sounds: {', '.join(S)}")
    def warn(m):
        nonlocal bad; bad += 1; print(f"! {m}")
    if os.path.abspath(sc.path) != os.path.abspath(path): print(f"{rel(path)} is a locked copy: timed against what {rel(sc.path)} says" + (f", where {abs(push):.0f} ms {'behind' if push > 0 else 'ahead of'} the beat was asked for" if push else "") + (f", loosened by {loose:.0f} ms" if loose else ""))
    tol_ = tol + 2 * loose
    if G:
        if abs(G["bpm"] - sc.bpm) > .01: warn(f"the score is at {num(sc.bpm)} BPM and the song at {num(G['bpm'])}: the voice drifts off the beat. Fit it: steer.py fit {rel(path)} {rel(song_path)}")
        if tonic(G["key"]) != tonic(sc.key) and set(scale(G["key"])) != set(scale(sc.key)): warn(f"the score is in {sc.key} and the song in {G['key']}. Fit it: steer.py fit {rel(path)} {rel(song_path)}")
    for nm in [only] if only else list(Score(path).sounds()):
        f = f"{ROOT}/sounds/{st}/{nm}-v1-1.wav"
        if not os.path.exists(f): warn(f"sounds/{st}/{nm}-v1-1.wav is not there: sing the score first"); continue
        rows = measure(sc, nm, f); x, sr = sf.read(f, dtype="float32"); late = float(S[nm]["takes"][0]["opts"].get("late", 0)) / 1000 if S[nm]["takes"] else 0.
        notes = []  # each note where its vowel really sounds: the consonants around it are often already on the next note
        for r, e in zip(rows, expected(sc, nm)):
            d = r["got"] - r["want"] if r["ok"] else 0.
            for m, a, b in zip(e["y"]["midi"], e["y"]["edges"], e["y"]["edges"][1:]): a_ = max(sc.sec(a) + late + d, r["vowel"][0]); b_ = min(sc.sec(b) + late + d, max(r["vowel"][1], r["vowel"][0] + .06)); notes.append((a_, max(b_ - a_, .04), m))
        cs, oc = pitches(x, sr, notes); owner = [word(y["word"]) for r in sorted(S[nm]["lines"], key=lambda r: r["syl"][0]["edges"][0]) for y in r["syl"] for _ in y["midi"]]; t = timing(rows)
        print(f"{st}/{nm} against {rel(path)} ({num(sc.bpm)} BPM, {sc.key}): {len(rows)} syllables, {len(notes)} notes")
        if each or only:
            k = 0
            for r, e in zip(rows, expected(sc, nm)):
                c = cs[k:k + len(e["y"]["midi"])]; k += len(c)
                print(f"  {r['word']:<10} beat {num(round(r['beat'], 3)):<7} " + (f"{r['ms']:+5.0f} ms" if r["ok"] else "   not timed" if not np.isfinite(r["ms"]) else f"{r['ms']:+5.0f} ms?") + ("  (gradual start)" if r["soft"] and r["ok"] else "") + "   " + " ".join(f"{note(m)} {v:+.0f}c" if np.isfinite(v) else f"{note(m)} ?" for m, v in zip(e["y"]["midi"], c)))
        print(f"  timing  {told(t)}")
        if t:
            for r in rows:
                if r["ok"] and abs(r["ms"] - push) > tol_ * (1.5 if r["soft"] else 1): warn(f"{nm}: '{r['word']}' on beat {num(round(r['beat'], 3))} opens {abs(r['ms'] - push):.0f} ms {'late' if r['ms'] > push else 'early'}{' of where the feel puts it' if push else ''} (allowed {tol_ * (1.5 if r['soft'] else 1):.0f} ms)")
            if abs(t["mean"] - push) > tol / 2: warn(f"{nm}: the whole take sits {abs(t['mean']):.0f} ms {'behind' if t['mean'] > 0 else 'ahead of'} the beat")
            if t["n"] < .6 * t["of"]: warn(f"{nm}: only {t['n']} of {t['of']} vowel starts were clear enough to time: the words may be mushy")
        else: warn(f"{nm}: no vowel start could be timed: is this the take of this score?")
        ok = np.isfinite(cs)
        if ok.any():
            print(f"  pitch   notes are {np.median(np.abs(cs[ok])):.0f} cents off typically, worst {np.abs(cs[ok]).max():.0f} ('{owner[int(np.nanargmax(np.abs(cs)))]}'); {int((np.abs(cs[ok]) <= cents).sum())} of {len(cs)} within {cents:.0f} cents" + (f"; the take sings {abs(oc)} octave{'s' * (abs(oc) > 1)} {'above' if oc > 0 else 'below'} the written notes" if oc else ""))
            for c, w, (a, d, m) in zip(cs, owner, notes):
                if np.isfinite(c) and abs(c) > cents: warn(f"{nm}: '{w}' ({note(m)}) is sung {abs(c):.0f} cents {'sharp' if c > 0 else 'flat'}")
        else: warn(f"{nm}: no pitch could be heard")
        if G:
            ok_ = scale(G["key"]); out = sorted({f"{w} {note(m)}" for w, (a, d, m) in zip(owner, notes) if m % 12 not in ok_}); b = 60 / sc.bpm
            if out: warn(f"{nm}: notes outside {G['key']}: {', '.join(out)}")
            grid = [steptime(k, G["bpm"], G["swing"], G["groove"]) - steptime(0, G["bpm"], G["swing"], G["groove"]) for k in range(int(max(r["want"] for r in rows) / b * 4) + 8)]
            d = [min(((r["got"] - g) * 1000 for g in grid), key=abs) for r in rows if r["ok"]]
            if d: print(f"  song    against the 16th steps of {rel(song_path)} as its drums play them (swing {num(G['swing'])}, groove): {np.mean(d):+.0f} ms on average, mean miss {np.mean(np.abs(d)):.0f} ms, worst {max(d, key=abs):+.0f} ms")
        if words:
            LN = sorted(S[nm]["lines"], key=lambda r: r["syl"][0]["edges"][0]); text = " ".join(word(y["word"]) for r in LN for y in r["syl"] if y["k"] == 0); r_, h = understood(x, sr, text); apart = ""
            if r_ < .8 and len(LN) > 1:  # speech-to-text often leaves out a line that repeats the one before: hear each line by itself before believing a low number
                cut = [0.] + [max(sc.sec(a["syl"][-1]["edges"][-1]) + late, (sc.sec(a["syl"][-1]["edges"][-1]) + sc.sec(b["syl"][0]["edges"][0])) / 2 + late - .1) for a, b in zip(LN, LN[1:])] + [len(x) / sr]
                hs = [understood(x[int(a * sr):int(b * sr)], sr, text)[1] for a, b in zip(cut, cut[1:])]; r2 = share(text, " ".join(hs))
                if r2 > r_: r_, h, apart = r2, " | ".join(k or "nothing" for k in hs), ", each line heard by itself"
            print(f"  words   {r_:.0%} understood (heard{apart}: {h or 'nothing'})")
            if r_ < .8: warn(f"{nm}: only {r_:.0%} of the words are understood")
        check.last[nm] = dict(timing=t, cents=cs, words=r_ if words else None, heard=h if words else "")
    return bad


# ---------------------------------------------------------------- singing: the engines, run gently
BOOT = "import sys,runpy,onnxruntime as o\nS=o.SessionOptions\ndef f():\n s=S();s.intra_op_num_threads=2;s.inter_op_num_threads=1;return s\no.SessionOptions=f;sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')"


def room(least=30, wait=600):
    """Wait while the computer is short of memory (macOS), so a render never pushes it over."""
    import subprocess, time
    t0 = time.time()
    while True:
        try: m = re.search(r"(\d+)%", subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[-1])
        except (OSError, IndexError, subprocess.SubprocessError): return
        if not m or int(m[1]) >= least or time.time() - t0 > wait: return
        print(f"  (waiting: only {m[1]}% of memory is free)", flush=True); time.sleep(20)


OWN = f"{ROOT}/research/voice/tools/own.py"  # the studio's own singing model: research, stopped on 28 Dec. `--engine own`, `cast` and `prove own` need this file and models/own; nothing else here does


def own_py():
    """The research model's file, or a plain refusal when it is not on this computer."""
    if not os.path.exists(OWN): raise ValueError(f"the own model is research and is not here ({rel(OWN)} is missing): use the neural singer, which is the default")
    return OWN


def sing(engine, path, voice=None, more=()):
    """Have a singer sing a score into sounds/SET/, where SET is the score's file name. One at a time, two threads, low priority."""
    import subprocess
    st = setname(path); own = f"{ROOT}/models/own/.venv/bin/python"
    if engine == "own": c = [own if os.path.exists(own) else sys.executable, own_py(), "write", path, "--out", st, *(["--voice", voice] if voice else []), *more]
    elif engine == "neural": c = [f"{ROOT}/.venv/bin/python", "-c", BOOT, "tools/neural.py", "write", path, "tight=0", *(["--voice", voice] if voice else []), *more]  # tight=0: sung once, as the model timed it; the locking is done here
    else: raise ValueError("singers: neural (DiffSinger voices, the default), own (the research model, while research/voice/tools/own.py is there)")
    room(); r = subprocess.run(["nice", "-n", "10", *c], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    if r.returncode: raise ValueError(f"{engine} could not sing {rel(path)}: {((r.stderr or r.stdout).strip().splitlines() or ['no message'])[-1]}")
    return r.stdout


# ---------------------------------------------------------------- lock: sing, listen, correct, until the vowels are where they should be
def lock(path, engine, tol=10., feel="", only=None, out=None, rounds=5, voice=None, seed=1):
    """Closed loop. The score is sung; the start of every vowel is measured; each syllable's start is moved by what it was off (its end stays); it is sung again. Stops when the mean miss
    is under `tol` ms or it stops getting better, and keeps the best round. feel: late=MS, early=MS, human=MS (each syllable off by a random amount of that size), joined with commas."""
    import numpy as np
    src = Score(path); names = only.split(",") if only else list(src.sounds()); rng = np.random.default_rng(int(seed))
    if set(names) - set(src.sounds()): raise ValueError(f"{rel(path)} has no sound '{', '.join(set(names) - set(src.sounds()))}'. Sounds: {', '.join(src.sounds())}")
    out = out or f"{ROOT}/songs/{re.sub(r'[^A-Za-z0-9]+', '_', setname(path))}_lock.txt"; st = setname(out)
    if os.path.abspath(out) == os.path.abspath(path): raise ValueError("that would overwrite the score: give another name with --out")
    if feel == "learned":  # sit where the listener's records sit, when they say it clearly enough
        f_ = (habits() or {}).get("feel")
        if not f_ or not f_["sure"]: raise ValueError("the listener's records do not say clearly enough yet how far from the grid their singers sit (see `steer.py study`): give a number, as in --feel late=10")
        feel = f"late={f_['ms']}" if f_["ms"] > 0 else f"early={-f_['ms']}"
    F = dict(p.split("=") for p in feel.split(",") if p)
    if set(F) - {"late", "early", "human"}: raise ValueError("feel is late=MS, early=MS or human=MS")
    push = float(F.get("late", 0)) - float(F.get("early", 0)); loose = float(F.get("human", 0)); plan = {}; shift = {}; kept = {}; step = {}
    for nm in names: n = len(expected(src, nm)); plan[nm] = push + (rng.normal(0, loose, n) if loose else np.zeros(n)); shift[nm] = np.zeros(n); kept[nm] = [None] * n; step[nm] = np.ones(n)
    aim = "on the beat" if not feel else ", ".join(([f"{abs(push):.0f} ms {'behind' if push > 0 else 'ahead of'} the beat"] if push else []) + ([f"loosened by {loose:.0f} ms"] if loose else []))
    print(f"{rel(path)} sung by {engine}{' as ' + voice if voice else ''}, aim: {aim}, until the mean miss is under {tol:.0f} ms"); best = None; first = None
    for r in range(int(rounds) + 1):
        sc = Score(path); sc.rows = [x for x in sc.rows if x.get("sound", x.get("name")) in (None, *names)]
        for nm in names:
            for e, s in zip(expected(sc, nm), shift[nm]): e["y"]["edges"][0] += s / 1000 * sc.bpm / 60
        sc.save(out, [f"locked by tools/steer.py from {rel(path)} ({aim}): starts are moved so each vowel opens where it should, as measured on the {engine} singer. Edit the source and lock again"])
        sing(engine, out, voice); got = {nm: measure(src, nm, f"{ROOT}/sounds/{st}/{nm}-v1-1.wav", plan[nm]) for nm in names}; rows = [x for nm in names for x in got[nm]]; t = timing(rows)
        if not t: raise ValueError("no vowel start could be timed in what was sung")
        print(f"  round {r}: {told(t, 'vowels open')}" + (" (as written)" if r == 0 else ""), flush=True); first = first or (t, rows)
        t["cost"] = t["miss"] + 30 * (t["of"] - t["n"]) / t["of"]  # a round is not better for having fewer starts clear enough to time
        if best is None or t["cost"] < best[0]["cost"] - .3: best = (t, r, open(out).read(), {nm: open(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav", "rb").read() for nm in names}, rows)
        if t["miss"] <= tol or r - best[1] >= 2 or r == int(rounds): break
        for nm in names:  # each syllable keeps the start that served it best so far and tries again from there, in smaller steps after a try that made it worse: the singer answers a little differently every time
            for i, x in enumerate(got[nm]):
                if not x["ok"]: shift[nm][i] = kept[nm][i][0] if kept[nm][i] else shift[nm][i]; continue
                if kept[nm][i] is None or abs(x["ms"]) < abs(kept[nm][i][1]): kept[nm][i] = (shift[nm][i], x["ms"])
                else: step[nm][i] /= 2
                s0, e0 = kept[nm][i]
                shift[nm][i] = s0 if abs(e0) <= (12 if x["soft"] else 6) else float(np.clip(s0 - np.clip(e0, -60, 60) * (.7 if x["soft"] else 1) * step[nm][i], -150, 150))  # under 6 ms is the ruler's own error
    if best[1] != r:  # a later round was worse: put the best one back
        open(out, "w").write(best[2])
        for nm, b in best[3].items(): open(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav", "wb").write(b)
    a, b = first[0], best[0]
    print(f"before  {told(a)}\nafter   {told(b)}  (round {best[1]})")
    if feel:
        e = np.array([x["ms"] + p for x, p in zip(best[4], np.concatenate([plan[nm] for nm in names])) if x["ok"]])
        print(f"feel    against the beat itself the voice now sits {e.mean():+.0f} ms on average with {e.std():.0f} ms of spread (asked: {aim})")
    if b["miss"] > tol: print(f"! the mean miss is still {b['miss']:.0f} ms (asked: under {tol:.0f}): the singer does not follow the score closely enough, or the starts are too soft to time")
    print(f"wrote   {rel(out)} and sounds/{st}/ ({', '.join(names)})"); return out


# ---------------------------------------------------------------- harmony, doubles, ad-libs
def degree(m, steps, key):
    """A note moved up or down the key by scale steps: how a harmony is sung."""
    ok = sorted(scale(key)); ns = [o * 12 + s for o in range(11) for s in ok]; i = min(range(len(ns)), key=lambda i: abs(ns[i] - m)); return m + ns[i + steps] - ns[i]


def pattern_notes(toks):
    """The notes a pattern sounds on each 16th step ([] for silence), with held notes carried."""
    out = []; last = None
    for t in toks:
        if t == "|": continue
        m = re.fullmatch(r"(.+?)\*(\d+)", t); n = int(m[2]) if m else 1; t = m[1] if m else t
        for _ in range(n):
            if t == "_": out.append(list(last) if last else [])
            elif t == ".": out.append([]); last = None
            else: q = re.match(r"[A-G][#b]?-?\d(\+[A-G][#b]?-?\d)*", t); last = [midi(x) for x in q[0].split("+")] if q else None; out.append(list(last) if last else [])
    return out


def chords(S, leads=False):
    """{16th step of the song: the notes its chord and bass tracks sound there}. Tracks that play one high note at a time (leads, arps) are left out: they are tune, not harmony.
    leads: the notes of those tracks instead."""
    P = {nm: pattern_notes(p["steps"]) for nm, p in S["patterns"].items() if S["tracks"].get(p["track"], {}).get("kind") in ("synth", "keys")}; use = set()
    for nm, seq in P.items():
        ns = [m for s in seq for m in s]
        if ns and (any(len(s) > 1 for s in seq) or sorted(ns)[len(ns) // 2] < 50): use.add(nm)
    out = {}; bar = 0
    for sec in S["sections"]:
        for u in sec["uses"]:
            nm, _, ch = u.partition("["); seq = P.get(nm) if ((bool(use) and nm not in use) if leads else nm in (use or P)) else None
            if not seq: continue
            o = dict(a.split("=", 1) for a in ch.rstrip("]").split(",") if "=" in a); on = o.get("on", "").split("/")
            for s in range(sec["bars"] * 16):
                b = s // 16 + 1
                if b < float(o.get("from", 1)) or b > float(o.get("to", 1e9)) or (len(on) == 2 and (b - 1) % int(on[1]) != int(on[0]) - 1): continue
                if seq[s % len(seq)]: out.setdefault(bar * 16 + s, set()).update(seq[s % len(seq)])
        bar += sec["bars"]
    return out


# ---------------------------------------------------------------- the key: a sung note against what the song plays under it
PENTA = dict(minor=(0, 3, 5, 7, 10), major=(0, 2, 4, 7, 9))  # the five notes of a key that a hook leans on. In minor keys they are the five the person's records sing most (`steer.py study`)
APART = {1: "a semitone", 11: "a semitone", 6: "a tritone"}  # the distances that are heard as the wrong key when a sung note is held against a note of the track


def under(C, a, b, back=8):
    """The notes a song sounds from 16th step a up to step b, and whether they sound during it (True) or are only the last ones heard before it, half a bar back at most (False)."""
    a = int(math.floor(a + 1e-6)); b = max(int(math.ceil(b - 1e-6)), a + 1); n = set()
    for s in range(a, b): n |= set(C.get(s, ()))
    if n: return n, True
    for s in range(a - 1, a - 1 - back, -1):
        if C.get(s): return set(C[s]), False
    return set(), False


def implied(notes, key):
    """The notes (0-11) of the chord that sounding notes imply: three or more different notes are the chord. With fewer, the lowest is its root and the key gives the third, fifth and
    seventh over it. Nothing sounding: the key's own chord."""
    pcs = {n % 12 for n in notes}; sc = scale(key)
    if len(pcs) >= 3: return pcs
    r = min(notes) % 12 if notes else sc[0]
    return pcs | {r} | ({sc[(sc.index(r) + k) % 7] for k in ((2, 4, 6) if notes else (2, 4))} if r in sc else {(r + 7) % 12})


def stressof(syl):
    """How strongly each syllable of a written phrase is spoken (2 stressed, 1 half, 0 weak), from its words."""
    out = []; i = 0
    while i < len(syl):
        n = max(1, syl[i]["of"]); w = word(syl[i]["word"]).replace("/", ""); lg = syl[i].get("lang", "en")
        try: st = [q["stress"] for q in (wordsof(w) if lg == "en" else wordsof(syl[i]["word"].rstrip("!?").replace("_", " ") if syl[i]["word"].startswith("{") else w, lg))]
        except ValueError: st = []
        out += (st + [0 if st else 2] * n)[:n]; i += n
    return out


PITCH_S = .3  # the key check's floor, in seconds of written length: a stressed, held or phrase-ending note is held to the strict rules of `sour` only when it lasts this long. By time, not
# by the class of the word: the hooks rated 5 sing 'let' on B4 for half a beat (0.23 s at 128 BPM, 0.21 at 140), a stressed word on a note outside the five, between C5 and A4, and
# their shortest stressed notes that carry a pitch last 0.43 to 0.47 s. The floor sits between the two; a shorter note is a passing note. The writer (settle) keeps the strict rule.


def judged(read_s, floor=.55):
    """Whether a sung note is JUDGED for its pitch: only when the unbroken sung part that was read (`arrivals`) lasts 0.55 s or more. One rule in the studio: the off-pitch `!` here
    and the gate's count of notes off their pitch (tools/ear.py lifts this function from this file's text, as both lift `arrives` from tools/neural.py: keep it free of anything else
    in this file). Why by time: from 0.55 s `arrives` takes the middle of the note, which a slide in, a fall away and vibrato do not move; a shorter part is read at its calmest
    58 ms, and on the hooks rated 5 that is the top of an arch or a small shelf: 'don't' (0.47 s) reads +74 while it rises through its note and falls back (plain middle -15), 'go'
    (0.70 s written, 0.47 s read) +107 while its first 0.4 s sits on the note; his 4s have 'hold' +84 and 'close' +67 the same way. No note read over 0.55 s or more is beyond 50
    cents in any take rated 4 or 5. Shorter notes are counted and reported, with no `!`."""
    return read_s >= floor - 1e-9


JUDGE_S = judged.__defaults__[0]


def laid(syl, at, stress=None):
    """A phrase as the key check reads it: one row per sung note with its word, note, first and last 16th step of the song, stress, and whether it ends the phrase. at: the song step of
    the line's beat 0."""
    st = stress or stressof(syl); Y = []
    for y, s in zip(syl, st):
        for j, m in enumerate(y["midi"]): Y.append(dict(word=word(y["word"]).split("/")[min(y["k"], word(y["word"]).count("/"))], m=int(m), a=at + 4 * y["edges"][j], b=at + 4 * y["edges"][j + 1], stress=s if j == 0 else 0, end=False, y=y, j=j))
    if Y: Y[-1]["end"] = True
    return Y


def sour(Y, i, H, Ld, key, sec=None):
    """Why the note of row i of a line (see laid) does not agree with the song under it: a list of (kind, words), empty when it agrees. H: chords(song), Ld: chords(song, leads=True).
    The rules: (1) a note of the key; (2) never a semitone or a tritone from a bass or chord note that sounds under it (for a stressed or held syllable also the last one heard before
    it), nor a semitone from a lead note under a stressed or held syllable; (3) a stressed or held syllable sings one of the key's five main notes or a note the track plays there, and
    a weak one leaves those only as a short passing note, by step. sec: the seconds one 16th step lasts, given by the check that judges a written line (`clashes`): a note is then
    stressed or held only when it also lasts PITCH_S or more, and a weak note is read against the bass only from that length; without it (the writer drawing notes) every stressed
    syllable counts, so the writer stays the stricter of the two."""
    y = Y[i]; m = y["m"]; pc = m % 12; t, mode = tonic(key); sc = scale(key); ln = y["b"] - y["a"]; long_ = sec is None or ln * sec >= PITCH_S - 1e-9; strong = (y["stress"] == 2 or ln >= 4 - 1e-6 or y["end"]) and long_; out = []
    if "_c" not in y:
        snd, during = under(H or {}, y["a"], y["b"]); ls = under(Ld or {}, y["a"], y["b"], 0)[0] if Ld else set(); y["_c"] = (snd, during, {n % 12 for n in snd}, ls)
    snd, during, pcs, ls = y["_c"]
    if pc not in sc: out.append(("key", f"{note(m)} is not a note of {key}"))
    if pc not in pcs and (strong or (during and ln >= 2 - 1e-6 and long_)):
        hit = next((n for n in sorted(snd) if (pc - n) % 12 in APART), None)
        if hit is not None: out.append(("clash", f"{note(m)} over {'a bass' if hit < 48 else 'a chord note'} {NAMES[hit % 12]}, {APART[(pc - hit) % 12]} apart"))
    if strong and pc not in pcs and pc not in {n % 12 for n in ls}:
        hit = next((n for n in sorted(ls) if (pc - n) % 12 in (1, 11)), None)
        if hit is not None: out.append(("clash", f"{note(m)} against the lead's {NAMES[hit % 12]}, a semitone apart"))
    if pc in sc and pc not in {(t + x) % 12 for x in PENTA[mode]} and pc not in pcs:
        five = " ".join(NAMES[(t + x) % 12] for x in PENTA[mode])
        if strong: out.append(("five", f"{note(m)} is {'held' if ln >= 4 - 1e-6 or y['end'] else 'stressed'} on a note outside the five this key leans on ({five}), and nothing in the track plays {NAMES[pc]} there"))
        elif not (ln <= 2 + 1e-6 and 0 < i < len(Y) - 1 and 0 < abs(Y[i - 1]["m"] - m) <= 2 and abs(Y[i + 1]["m"] - m) <= 2): out.append(("five", f"{note(m)} is outside the five notes this key leans on ({five}) and is not a short passing note between two of them"))
    return out


def agree(Y, i, H, Ld, key, pool):
    """The notes of pool that agree with the song under row i, best first. A stressed or held syllable takes the chord the bass and chords imply there (root, third, fifth, seventh)
    before any other note; then the nearest to the note it has, the lower one first."""
    y = Y[i]; keep = y["m"]; ok = []
    for m in pool:
        y["m"] = m
        if not sour(Y, i, H, Ld, key): ok.append(m)
    y["m"] = keep; strong = y["stress"] == 2 or y["b"] - y["a"] >= 4 - 1e-6 or y["end"]; ct = implied(y["_c"][0], key) if strong else set()
    return sorted(ok, key=lambda m: (bool(ct) and m % 12 not in ct, abs(m - keep), m))


def settle(Y, H, Ld, key, pool):
    """A drawn line made to agree with the song under it: stressed and held syllables first, each onto the nearest note of the chord there; then the weak ones between them, moved only
    when they do not agree (a weak 16th keeps repeating the note before it). Returns the notes."""
    strong = lambda y: y["stress"] == 2 or y["b"] - y["a"] >= 4 - 1e-6 or y["end"]
    for want in (True, False, None):
        for i, y in enumerate(Y):
            if want is None:
                if sour(Y, i, H, Ld, key): ok = agree(Y, i, H, Ld, key, pool); y["m"] = ok[0] if ok else y["m"]
                continue
            if strong(y) != want: continue
            if not want and i and y["b"] - y["a"] < 2 - 1e-6:
                keep = y["m"]; y["m"] = Y[i - 1]["m"]
                if not sour(Y, i, H, Ld, key): continue
                y["m"] = keep
            ok = agree(Y, i, H, Ld, key, pool)
            if ok and (want or y["m"] not in ok): y["m"] = ok[0]
    return [y["m"] for y in Y]


def clashes(song_path, only=None):
    """Every sung line of a song against what the song plays under it, where each of its patterns puts it. Returns one row per fault: dict(line, bar, section, word, note, kind, says,
    better: the nearest notes that agree there, phrase and row: where it is in the line)."""
    G = song(song_path); H = chords(G); Ld = chords(G, True); out = []; clashes.read = {}
    for ln in sunglines(song_path):
        if only and ln["name"] != only: continue
        seen = set()
        for k, sn, first, pn, off in placed(G, ln["name"]) or [(None, "", 1, "", 0)]:
            bar = first + off
            if bar in seen: continue
            seen.add(bar); at = (bar - 1) * 16; ns = [m for s in ln["syl"] for y in s for m in y["midi"]]; pool = [m for m in range(min(ns) - 5, max(ns) + 6) if m % 12 in scale(G["key"])]; got = set()
            for p, s in enumerate(ln["syl"]):
                Y = laid(s, at)
                for i, y in enumerate(Y):
                    f = sour(Y, i, H, Ld, G["key"], 15 / G["bpm"]); got |= {n % 12 for n in y["_c"][0]}
                    if f: out.append(dict(line=ln["name"], no=ln["no"], bar=bar, section=sn, word=y["word"], note=note(y["m"]), kind=f[0][0], says="; ".join(x[1] for x in f), better=[note(m) for m in agree(Y, i, H, Ld, G["key"], pool)[:2]], phrase=p, row=i, placed=k is not None))
            clashes.read[ln["name"]] = clashes.read.get(ln["name"], []) + [(bar, sn, sorted(got), k is not None)]
    clashes.spoken = {}
    for ln in chantlines(song_path):  # a chanted line is spoken on two notes chosen against the song (chantnotes): a fault only when none of the key's five main notes agrees there
        if only and ln["name"] != only: continue
        N = chantnotes(G, ln, song_path); clashes.read[ln["name"]] = [(b, sn, sorted(N["snd"]), on) for b, sn, on in N["where"]]
        clashes.spoken[ln["name"]] = "spoken on " + " and ".join(N["notes"]) + "".join(f" ({w})" for n, w in N["out"] if n not in N["notes"])
        if N["none"]: out.append(dict(line=ln["name"], no=ln["no"], bar=N["where"][0][0], section=N["where"][0][1], word=ln["words"], note=N["notes"][0], kind="clash", says="is spoken on " + " and ".join(N["notes"]) + ", and " + "; ".join(w for n, w in N["out"]) + ": none of the key's five main notes agrees with everything the track plays under this line. Move the line, or shorten it with repeat=", better=[], phrase=0, row=0, placed=N["where"][0][2]))
    return out


def keycheck(song_path, only=None, fix=False, quiet=False):
    """`steer.py check SONG.song [--line NAME] [--fix]`: prints one `!` line for every sung note that does not agree with the song under it, in plain words, with the notes that would;
    --fix writes those notes into the song. Returns the number of faults left. Nothing is sung or loaded: it reads the song's text."""
    F = clashes(song_path, only); G = song(song_path); t, mode = tonic(G["key"])
    if fix and F:
        T = open(song_path).read().rstrip("\n").split("\n"); L = {l["name"]: l for l in sunglines(song_path)}; done = []
        for name in dict.fromkeys(f["line"] for f in F if f["line"] in L):
            ln = L[name]; mine = [f for f in F if f["line"] == name and f["better"] and f["bar"] == min(x["bar"] for x in F if x["line"] == name)]
            for f in mine:
                Y = laid(ln["syl"][f["phrase"]], 0, [0] * len(ln["syl"][f["phrase"]])); r = Y[f["row"]]; r["y"]["midi"][r["j"]] = midi(f["better"][0]); done.append(f"{name}: '{f['word']}' {f['note']} -> {f['better'][0]} ({f['says']})")
            if mine: note_ = re.search(r"\s+#.*$", T[ln["no"] - 1]); T[ln["no"] - 1] = T[ln["no"] - 1].split("|")[0].rstrip() + " | " + " ".join(Score.text(dict(syl=s, note="")) for s in ln["syl"]) + (note_.group(0) if note_ and "|" not in note_.group(0) else "")
        open(song_path, "w").write("\n".join(T) + "\n")
        for d in done: print(f"changed {d}")
        F = clashes(song_path, only)
    if not quiet:
        for name, rows in clashes.read.items():
            for bar, sn, pcs, on in rows:
                n = sum(f["line"] == name and f["bar"] == bar for f in F)
                print(f"key     {name}" + (f" at bar {bar}" + (f" ({sn})" if sn else "") if on else " (in no section yet: read against the song's first bar)") + f": {G['key']}; under it the track plays {' '.join(NAMES[p] for p in sorted(pcs, key=lambda p: (p - t) % 12)) or 'no notes'}; " + ((clashes.spoken[name] + (": they agree" if not n else ": they do not agree")) if name in clashes.spoken else "every sung note agrees" if not n else f"{n} sung note{'s' * (n != 1)} do{'es' * (n == 1)} not"))
    for f in F: print(f"! {f['line']}: '{f['word']}' {f['says']}" + (f". {' or '.join(f['better'])} agrees there" if f["better"] else "") + (f" (bar {f['bar']})" if sum(1 for r in clashes.read.get(f['line'], [])) > 1 else ""))
    return len(F)


def home(S, bar=None):
    """The bar of the song where a vocal goes when none is named: the first bar of its first drop, else bar 1. Returns (bar, section name)."""
    b = 1; sec = None
    for s in S["sections"]:
        if bar is None and "drop" in s["name"].lower() or bar is not None and b <= int(bar) < b + s["bars"]: return (b if bar is None else int(bar)), s["name"]
        b += s["bars"]
    if bar is not None: raise ValueError(f"the song has {b - 1} bars: bar {bar} is past its end")
    return 1, S["sections"][0]["name"] if S["sections"] else ""


BAND = dict(third=(2, 3, 5), fifth=(4, 6, 8), low=(-2, -5, -3), octave=(7, 12, 12))


def harmony(path, sound, kind, song_path=None, bar=None, out=None, gain=-6.):
    """A second line that follows the first: a third or a fifth above, an octave above, or a third below (low), moved by steps of the key. With a song, each long note is checked against
    the chord sounding under it and moved to the nearest chord note in reach when it is not one."""
    sc = Score(path); S = sc.sounds()
    if sound not in S: raise ValueError(f"{rel(path)} has no sound '{sound}'. Sounds: {', '.join(S)}")
    if kind not in BAND: raise ValueError("a harmony is third, fifth, octave or low")
    G = song(song_path) if song_path else None; key = G["key"] if G else sc.key; C = chords(G) if G else {}; steps, lo, hi = BAND[kind]; ok = scale(key); moved = []; rub = []; pairs = []
    b0, where = home(G, bar) if G else (1, ""); lines = [dict(syl=[dict(y, midi=list(y["midi"]), edges=list(y["edges"])) for y in r["syl"]], note="") for r in S[sound]["lines"]]
    for r in lines:
        for y in r["syl"]:
            for k, m in enumerate(y["midi"]):
                h = m + 12 if kind == "octave" else degree(m, steps, key); a, z = y["edges"][k], y["edges"][k + 1]
                ch = [n for s in range(int(a * 4), max(int(a * 4) + 1, min(int(z * 4), int(a * 4) + 8))) for n in C.get((b0 - 1) * 16 + s, ())]; pcs = {n % 12 for n in ch if sum(x % 12 == n % 12 for x in ch) >= .3 * max(1, len({s for s in range(int(a * 4), max(int(a * 4) + 1, min(int(z * 4), int(a * 4) + 8))) if C.get((b0 - 1) * 16 + s)}))}
                if pcs and kind != "octave" and z - a >= .5 and h % 12 not in pcs:
                    alt = [m + d for d in range(lo, hi + 1) if (m + d) % 12 in ok and (m + d) % 12 in pcs]
                    if alt: n = min(alt, key=lambda c: abs(c - h)); moved.append(f"{word(y['word'])} {note(h)}>{note(n)}"); h = n
                    elif z - a >= 1 and any((h - p) % 12 in (1, 11) for p in pcs): rub.append(f"{word(y['word'])} {note(h)} over {' '.join(NAMES[p] for p in sorted(pcs))}")
                pairs.append(f"{note(m)}>{note(h)}"); y["midi"][k] = h
    t0 = dict(S[sound]["takes"][0]["opts"]) if S[sound]["takes"] else dict(body="ana"); t0.update(seed=str(int(float(t0.get("seed", 1))) + 10), gain=num(float(t0.get("gain", 0)) + gain)); new = f"{sound}{kind}"
    sc.add(new, [t0], lines, f"harmony by tools/steer.py: {'an octave above' if kind == 'octave' else 'a third below' if kind == 'low' else 'a ' + kind + ' above'} {sound}, in {key}" + (f", over the chords of {rel(song_path)} from bar {b0} ({where})" if G else ""))
    out = out or (path if rel(path).startswith("songs" + os.sep) else f"{ROOT}/songs/{re.sub(r'[^A-Za-z0-9]+', '_', setname(path))}_parts.txt"); sc.save(out); ms = [m for r in lines for y in r["syl"] for m in y["midi"]]
    print(f"{new}: {'an octave above' if kind == 'octave' else 'a third below' if kind == 'low' else 'a ' + kind + ' above'} {sound}, in {key}; {len(ms)} notes, {note(min(ms))} to {note(max(ms))}, {num(gain)} dB under the lead\n  {' '.join(pairs)}")
    if G: print(f"  chords  read from {rel(song_path)} from bar {b0} ({where}): {len(moved)} long notes moved onto a chord note" + (f" ({', '.join(moved)})" if moved else "") if C else f"  chords  {rel(song_path)} has no chord or bass notes to follow: the key alone was used")
    for x in rub: print(f"! the harmony rubs against the chord: {x}. Change that note by hand, or leave the harmony out there")
    off = sorted({note(m) for m in ms if m % 12 not in ok})
    if off: print(f"! harmony notes outside {key}: {', '.join(off)} (the lead is outside the key there)")
    print(f"wrote   {rel(out)}: sing it again to hear {new}"); return out


def double(path, sound, wide=False, out=None, seed=None, loose=8.):
    """A second take of a line, the way a producer doubles a hook: sung again (another seed, so pitch and tone differ as two takes of a person do), each syllable a few ms off, a touch late,
    lower and to one side. --wide writes two, left and right."""
    import numpy as np
    sc = Score(path); S = sc.sounds()
    if sound not in S: raise ValueError(f"{rel(path)} has no sound '{sound}'. Sounds: {', '.join(S)}")
    t0 = dict(S[sound]["takes"][0]["opts"]) if S[sound]["takes"] else dict(body="ana"); s0 = int(float(t0.get("seed", 1))); made = []
    for k, (tag, pan, late, gain) in enumerate([("left", -.7, 9, -8), ("right", .7, 14, -8)] if wide else [("double", .35, 10, -6)]):
        rng = np.random.default_rng(int(seed or s0) * 100 + k + 7); lines = [dict(syl=[dict(y, midi=list(y["midi"]), edges=list(y["edges"])) for y in r["syl"]], note="") for r in S[sound]["lines"]]; mv = []
        for r in lines:
            for y in r["syl"]: d = float(np.clip(rng.normal(0, loose), -2.5 * loose, 2.5 * loose)); y["edges"][0] += d / 1000 * sc.bpm / 60; mv.append(d)
        t = dict(t0, seed=str(s0 + k + 1), pan=num(pan), gain=num(float(t0.get("gain", 0)) + gain), late=num(float(t0.get("late", 0)) + late)); new = f"{sound}{tag}"; made.append(new)
        sc.add(new, [t], lines, f"double by tools/steer.py: {sound} sung again (seed {t['seed']}), {late} ms late, starts {np.std(mv):.0f} ms loose, pan {num(pan)}, {gain} dB")
        print(f"{new}: {sound} sung again with seed {t['seed']}: {late} ms behind the lead, each start {np.std(mv):.0f} ms loose (from {min(mv):+.0f} to {max(mv):+.0f} ms), pan {num(pan)}, {gain} dB under the lead")
    out = out or (path if rel(path).startswith("songs" + os.sep) else f"{ROOT}/songs/{re.sub(r'[^A-Za-z0-9]+', '_', setname(path))}_parts.txt"); sc.save(out)
    print(f"wrote   {rel(out)}: sing it again to hear {', '.join(made)}; `steer.py check` then gives the cents and ms each one really differs"); return out


def adlibs(path, only=None, write=False, out=None, least=1.):
    """The holes in a line where an ad-lib fits: a beat or more with nobody singing. --write adds a placeholder in each, to be rewritten with real words."""
    sc = Score(path); S = sc.sounds(); names = [only] if only else [n for n in S if not re.search(r"(third|fifth|octave|low|double|left|right|adlib)$", n)]; made = []
    if only and only not in S: raise ValueError(f"{rel(path)} has no sound '{only}'. Sounds: {', '.join(S)}")
    for nm in names:
        syl = sorted((y for r in S[nm]["lines"] for y in r["syl"]), key=lambda y: y["edges"][0]); end = math.ceil(syl[-1]["edges"][-1] / 4 - 1e-6) * 4; gaps = []; ok = scale(sc.key); r0 = tonic(sc.key)[0]
        for a, b in zip(syl, syl[1:] + [None]):
            g0 = a["edges"][-1]; g1 = b["edges"][0] if b else end
            if g1 - g0 >= least - 1e-6: gaps.append((g0, g1, a, b))
        pos = lambda x: f"bar {int(x // 4) + 1} beat {num(round(x % 4 + 1, 2))}"
        print(f"{nm}: {len(gaps)} hole{'s' * (len(gaps) != 1)} of a beat or more" + (":" if gaps else ""))
        for g0, g1, a, b in gaps: print(f"  {pos(g0)} to {pos(g1)}: {num(round(g1 - g0, 2))} beats ({sc.sec(g1 - g0):.2f} s) after '{word(a['word'])}'" + (f", before '{word(b['word'])}'" if b else ", to the end of the bar"))
        if write and gaps:
            lines = []
            for k, (g0, g1, a, b) in enumerate(gaps):
                st = g0 + (.5 if g1 - g0 >= 2 else .25); ln = min(g1 - st - .25, 1.5); m = min((a["midi"][-1] + d for d in range(-7, 8) if (a["midi"][-1] + d) % 12 in (r0, (r0 + 7) % 12)), key=lambda x: abs(x - a["midi"][-1] - 3))
                lines.append(dict(syl=[dict(word=("oh?", "yeah?")[k % 2], k=0, of=1, midi=[m], edges=[st, st + ln], extra="", tied=False)], note=""))
            t0 = dict(S[nm]["takes"][0]["opts"]) if S[nm]["takes"] else dict(body="ana"); t0.update(seed=str(int(float(t0.get("seed", 1))) + 20), gain=num(float(t0.get("gain", 0)) - 8), pan="-0.3")
            sc.add(f"{nm}adlib", [t0], lines, f"ad-lib placeholders by tools/steer.py in the holes of {nm}: rewrite the words and notes"); made.append(f"{nm}adlib")
    if made: out = out or (path if rel(path).startswith("songs" + os.sep) else f"{ROOT}/songs/{re.sub(r'[^A-Za-z0-9]+', '_', setname(path))}_parts.txt"); sc.save(out); print(f"wrote   {rel(out)} with placeholders ({', '.join(made)}): soft, 8 dB down, to one side. Rewrite their words before anyone hears them")
    return out if made else None


# ---------------------------------------------------------------- place: the lines a song needs to play the vocal, and proof that it lands
def spans(G):
    """[(section name, first bar counted from 1, bars, which section line it is)]."""
    out = []; b = 1
    for k, s in enumerate(G["sections"]): out.append((s["name"], b, s["bars"], k)); b += s["bars"]
    return out


def place(path, song_path, bar=None, write=None, level=-11., lead=None, back=None, short=False):
    """The track, pattern and section lines that make a song play a sung score from a given bar: the lead in front (lead=1 keeps the master from turning it down), the other sounds
    6 dB under it, each as one hit that plays the whole take. --write NAME saves a copy of the song with them in (--short: only the section the voice is in), renders it and
    measures where the vowels land in it."""
    sc = Score(path); G = song(song_path); st = setname(path); S = sc.sounds(); lead = lead or next(iter(S)); bad = 0
    backs = back.split(",") if back else [n for n in S if n != lead and n.startswith(lead)]
    def warn(m):
        nonlocal bad; bad += 1; print(f"! {m}")
    for n in [lead, *backs]:
        if n not in S: raise ValueError(f"{rel(path)} has no sound '{n}'. Sounds: {', '.join(S)}")
        if not os.path.exists(f"{ROOT}/sounds/{st}/{n}-v1-1.wav"): warn(f"sounds/{st}/{n}-v1-1.wav is not there yet: sing {rel(path)} first")
    if not re.fullmatch(r"\w{1,31}", st): warn(f"the set name '{st}' has signs a song cannot use: name the score with letters, numbers and _ only")
    if abs(G["bpm"] - sc.bpm) > .01: warn(f"the score is at {num(sc.bpm)} BPM and the song at {num(G['bpm'])}: the voice would drift off the beat. Fit it first: steer.py fit {rel(path)} {rel(song_path)}")
    if set(scale(G["key"])) != set(scale(sc.key)): warn(f"the score is in {sc.key} and the song in {G['key']}. Fit it first: steer.py fit {rel(path)} {rel(song_path)}")
    b0, where = home(G, bar); name, first, bars, k = next(x for x in spans(G) if x[1] <= b0 < x[1] + x[2]); off = b0 - first
    need = max(math.ceil(y["edges"][-1] / 4 - 1e-6) for n in [lead, *backs] for y in sc.syllables(n)); keep = min(bars, off + need + 1) if short else bars
    if keep * 16 > 1024: raise ValueError(f"section {name} is {bars} bars: a pattern can be 64 bars at most. Place the voice in a shorter section")
    free = lambda want, have: next(n for n in [want, *[f"{want}{i}" for i in range(2, 99)]] if n not in have); tl = free("sung", G["tracks"]); tb = free("sungb", [*G["tracks"], tl]); pats = {}
    for n in [lead, *backs]: pats[n] = free(f"v{n}"[:24], [*G["patterns"], *pats.values()])
    one = lambda n: " ".join(([f".*{off * 16}"] if off else []) + [n] + ([f".*{keep * 16 - off * 16 - 1}"] if keep * 16 - off * 16 - 1 else []))
    new = [f"track {tl} kit set={st} lead=1 level={num(level)} vary=0 hum=0"] + ([f"track {tb} kit set={st} lead=1 level={num(level - 6)} vary=0 hum=0"] if backs else []) + [f"pattern {pats[n]} {tl if n == lead else tb} {one(n)}" for n in [lead, *backs]]
    print(f"{st} in {rel(song_path)}: beat 0 of the score on bar {b0} (bar {off + 1} of {name}); the takes last {need} bar{'s' * (need != 1)}" + (f" and ring {off + need - bars} bar{'s' * (off + need - bars != 1)} into the next section" if off + need > bars else ""))
    print("\n".join("  " + l for l in new) + f"\n  section {name} {keep}: add  {' '.join(pats.values())}")
    print("  vary=0 hum=0 matter: a kit track otherwise plays each hit a little faster or slower, and a long take drifts off the beat; lead=1 on both keeps the master from counting the voices as part of the band's balance")
    if not write: return None
    out = write if write.endswith(".song") else f"{ROOT}/songs/{write}.song"
    if os.path.abspath(out) == os.path.abspath(song_path): raise ValueError("that would overwrite the song: give another name")
    L = open(song_path).read().rstrip("\n").split("\n"); is_ = lambda w: [i for i, l in enumerate(L) if l.split()[:1] == [w]]; si = is_("section")
    L[si[k]] = " ".join((lambda w: [w[0], w[1], str(keep), *w[3:]])(re.sub(r"(^|\s)#.*", "", L[si[k]]).split())) + " " + " ".join(pats.values())
    if short:
        for i in si: L[i] = L[i] if i == si[k] else None
        L = [(f"{l} (steer test)" if l.split()[:1] == ["title"] else l) for l in L if l is not None]
    ti = max(i for i, l in enumerate(L) if l.split()[:1] == ["track"]); L[ti + 1:ti + 1] = [l for l in new if l.startswith("track")]; pi = max(i for i, l in enumerate(L) if l.split()[:1] == ["pattern"]); L[pi + 1:pi + 1] = [l for l in new if l.startswith("pattern")]
    L.insert(0, f"# made by tools/steer.py from {rel(song_path)}: plays {rel(path)} from bar {b0}" + (", cut down to the section the voice is in" if short else ""))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); open(out, "w").write("\n".join(L) + "\n"); print(f"wrote   {rel(out)}")
    if bad: print("not rendered: fix the lines marked ! first"); return out
    proof(path, out, 1 if short and not off else (off + 1 if short else b0), lead, backs, tl, tb); return out


def render(song_file):
    """Render a song with its stems into build/NAME/, the way ./nightingale does. Returns the folder and what the renderer said."""
    import subprocess
    out = f"{ROOT}/build/{setname(song_file)}"
    for d in ("stems", "live", "vox"): os.makedirs(f"{out}/{d}", exist_ok=True)
    if not os.path.exists(f"{ROOT}/bin/tt"): raise ValueError("the renderer is not built yet: run ./nightingale render once")
    if re.search(r"^voice\s", open(song_file).read(), re.M):
        v = subprocess.run([f"{ROOT}/.venv/bin/python", "tools/voice.py", "vox", song_file, f"{out}/vox"], cwd=ROOT, capture_output=True, text=True)
        if v.returncode: raise ValueError(v.stderr.strip())
    room(); r = subprocess.run(["nice", "-n", "10", "bin/tt", rel(song_file), rel(out), rel(out) + "/vox", "--stems"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode: raise ValueError(f"the song did not render: {r.stderr.strip()}")
    return out, r.stdout.strip()


def hits(x, sr, when, reach=.04):
    """Where a drum really hits near each expected time: the moment its sound first reaches a fifth of its peak. Seconds late (+) or early (-), nan where there is no hit."""
    import numpy as np
    m = np.abs(x.mean(1) if x.ndim > 1 else x); out = []
    for t in when:
        a = int((t - reach) * sr); w = m[max(a, 0):int((t + reach) * sr)]
        if len(w) < 8 or w.max() < .02 * m.max(): out.append(np.nan); continue
        out.append((max(a, 0) + int(np.argmax(w >= .2 * w.max()))) / sr - t)
    return np.array(out)


def attacks(y, sr, when, reach=.04):
    """Where the sharpest attack near each expected time is, in any audio: the moment the sound grows most over 6 ms. Seconds late (+) or early (-), nan where nothing rises."""
    import numpy as np
    h = max(1, int(.0015 * sr)); d = np.diff(y, prepend=y[:1]); n = len(d) // h; e = np.log(np.square(d[:n * h]).reshape(n, h).mean(1) + 1e-9); c = np.cumsum(np.r_[0, e]); w = 4
    r = np.full(n, -9.); r[w:n - w] = (c[2 * w:n] - c[w:n - w]) / w - (c[w:n - w] - c[:n - 2 * w]) / w; out = []
    for t in when:
        a = int((t - reach) * sr / h); z = int((t + reach) * sr / h)
        if a < w or z > n - w or r[a:z].max() < 1.: out.append(np.nan); continue
        out.append((a + int(np.argmax(r[a:z]))) * h / sr - t)
    return np.array(out)


def proof(path, song_file, bar, lead, backs, tl, tb):
    """Render the song and measure, on the stems, where the voice's vowels and the song's kick land against the beat the song file describes."""
    import numpy as np, soundfile as sf
    sc = Score(path); G = song(song_file); out, said = render(song_file); t0 = steptime(16 * (bar - 1), G["bpm"], G["swing"], G["groove"]); b = 60 / G["bpm"]
    if "cut down to the section" in open(song_file).readline(): said = "\n".join(l for l in said.split("\n") if "silent or unused" not in l)  # the instruments of the sections that were cut away
    print(f"rendered {rel(out)}/mix.wav" + (f"\n  {said}" if said else ""))
    ev = [l.split("\t") for l in open(f"{out}/events.tsv")] if os.path.exists(f"{out}/events.tsv") else []; mine = [float(e[1]) for e in ev if e[0] == tl and e[4].strip() == lead]
    if mine: print(f"  the renderer starts '{lead}' at step {num(mine[0])} = {mine[0] * 15 / G['bpm']:.4f} s; this tool expected {t0:.4f} s ({(mine[0] * 15 / G['bpm'] - t0) * 1000:+.2f} ms)")
    if ev:
        d = np.array([float(e[1]) * 15 / G["bpm"] - steptime(round(float(e[1])), G["bpm"], G["swing"], G["groove"]) for e in ev if e[0] not in (tl, tb)]) * 1000
        if len(d): print(f"  grid    {len(d)} hits of the song's own instruments sit {np.median(d):+.2f} ms (the middle one) from where this tool puts each step, swing and groove included; half within {np.median(np.abs(d - np.median(d))):.1f} ms, which is their own looseness")
        if len(d) and abs(np.median(d)) > 1: print("! this tool and the renderer disagree on where the steps are: the timing numbers below cannot be trusted")
    kick = next((n for n, t in G["tracks"].items() if t["kind"] == "kick" or n == "kick"), None)
    if kick and os.path.exists(f"{out}/stems/{kick}.wav"):
        x, sr = sf.read(f"{out}/stems/{kick}.wav", dtype="float32"); when = [float(e[1]) * 15 / G["bpm"] for e in ev if e[0] == kick]; d = attacks(x.mean(1), sr, when, .03) * 1000; d = d[np.isfinite(d)]
        if len(d): print(f"  beat    in the sound itself the kick ({len(d)} hits) strikes {d.mean():+.1f} ms from its step, spread {d.std():.1f} ms" + ("" if abs(d.mean()) < 6 else "\n! the sound files and the steps do not line up"))
    for n, t in [(lead, tl)] + [(x, tb) for x in backs[:1]]:
        f = f"{out}/stems/{t}.wav"
        if not os.path.exists(f): continue
        rows = measure(intent(path, sc)[0], n, f, at=t0) if n == lead or len(backs) == 1 else None
        if rows:
            tm = timing(rows); print(f"  {'voice' if n == lead else 'second'}   in the song, {n}: {told(tm)}")
            for r in rows:
                if r["ok"] and abs(r["ms"]) > (30 if r["soft"] else 20): print(f"! in the song '{r['word']}' opens {abs(r['ms']):.0f} ms {'late' if r['ms'] > 0 else 'early'}")
    x, sr = sf.read(f"{out}/stems/{tl}.wav", dtype="float32"); v = x.mean(1); a = int(t0 * sr); z = min(len(v), a + int(max(y["edges"][-1] for y in sc.syllables(lead)) * b * sr)); rest = 0
    for n in G["tracks"]:
        if n not in (tl, tb) and os.path.exists(f"{out}/stems/{n}.wav"): rest = rest + sf.read(f"{out}/stems/{n}.wav", dtype="float32")[0].mean(1)[a:z]
    db = lambda q: 10 * math.log10(float(np.mean(np.square(q))) + 1e-12)
    if isinstance(rest, np.ndarray) and z > a: print(f"  level   while it sings, the lead is {db(v[a:z]) - db(rest):+.1f} dB against everything else in the song")
    return out


# ---------------------------------------------------------------- click: a take with a click on every beat, for the person's ears
def click(path, st, sound, out, song_path=None):
    """The take with a short click on every beat of its score (higher on the first beat of each bar), so a person can hear whether the voice is on it."""
    import numpy as np, soundfile as sf
    sc = Score(path); x, sr = sf.read(f"{ROOT}/sounds/{st}/{sound}-v1-1.wav", dtype="float32", always_2d=True); G = song(song_path) if song_path else dict(bpm=sc.bpm, swing=50., groove=[0.] * 16); pk = float(np.abs(x).max()) or 1.
    t = np.arange(int(.02 * sr)) / sr; y = x.copy()
    for k in range(int(len(x) / sr / (60 / sc.bpm)) + 1):
        a = int(steptime(4 * k, G["bpm"], G["swing"], G["groove"]) * sr); c = (np.sin(2 * np.pi * (2000 if k % 4 == 0 else 1200) * t) * np.exp(-t / .004) * pk * .5).astype("f4")[:max(0, len(y) - a)]; y[a:a + len(c)] += c[:, None]
    y *= min(1., .97 / float(np.abs(y).max())); os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True); sf.write(out, y, sr, subtype="PCM_24"); print(f"wrote   {out}: {st}/{sound} with a click on every beat at {num(sc.bpm)} BPM")


# ---------------------------------------------------------------- from: what a vocal needs to know about any audio track
PROFILE = dict(major=[6.6, 2.0, 3.5, 2.3, 4.6, 4.0, 2.5, 5.2, 2.4, 3.7, 2.3, 3.4], minor=[6.5, 2.7, 3.5, 5.4, 2.6, 3.5, 2.5, 5.2, 4.0, 2.7, 4.3, 3.2])  # how much each note of the scale is heard in a key, in dance music (Sha'ath, KeyFinder)


def track(path, out=None, write=True):
    """Tempo, beats, bar lines, key and loud parts of any audio file, kept as numbers (JSON) with a score header to start a vocal from. Returns the numbers."""
    import numpy as np, json, warnings
    warnings.filterwarnings("ignore"); import librosa
    y, sr = librosa.load(path, sr=22050, mono=True); dur = len(y) / sr; hop = 128; fps = sr / hop
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)); mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=40); o = np.maximum(0, np.diff(np.log1p(100 * mel), axis=1, prepend=0)).sum(0); o[:4] = 0; o -= o.mean(); del mel
    # ---- tempo: the beat length whose multiples the hits line up on
    n = len(o); ac = np.fft.irfft(np.abs(np.fft.rfft(o, 2 * n)) ** 2)[:int(4.2 * fps)]; lags = np.arange(int(60 / 185 * fps), int(60 / 78 * fps)); P0 = lags[np.argmax([ac[l] + .5 * ac[2 * l] + .25 * ac[4 * l] for l in lags])]
    def fold(P, bins=48):
        h = np.bincount((np.arange(n) % P / P * bins).astype(int), weights=np.maximum(o, 0), minlength=bins); return h
    Ps = np.linspace(P0 * .97, P0 * 1.03, 481); sc_ = [fold(P).max() for P in Ps]; P = Ps[int(np.argmax(sc_))]; h = fold(P); ph = (np.argmax(h) + .5) / 48 * P
    # ---- exact beats: find the real attack near every beat, then draw one straight line through them
    k = np.arange(int((n - ph) / P)); guess = (ph + k * P) / fps; T, t0 = P / fps, ph / fps; res = np.zeros(len(k)); ok = np.zeros(len(k), bool)
    for reach in (.05, .03):
        d = attacks(y, sr, guess, reach); ok = np.isfinite(d)
        for _ in range(4):
            if ok.sum() < 8: break
            T, t0 = np.polyfit(k[ok], (guess + d)[ok], 1); res = guess + d - (t0 + k * T); ok = np.isfinite(d) & (np.abs(res) < max(.008, 2.5 * np.nanstd(res[ok])))
        if ok.sum() < 8: T, t0 = P / fps, ph / fps; res = np.zeros(len(k)); break
        guess = t0 + k * T
    bpm = 60 / T; t0 = (t0 + .02) % T - .02; beats = np.maximum(0, t0 + T * np.arange(int((dur - t0) / T) + 1)); half = len(k) // 2; drift = 0.
    if ok[:half].sum() > 8 and ok[half:].sum() > 8: drift = abs(np.polyfit(k[:half][ok[:half]], (guess + d)[:half][ok[:half]], 1)[0] / np.polyfit(k[half:][ok[half:]], (guess + d)[half:][ok[half:]], 1)[0] - 1)
    # ---- key: which notes sound most, against how keys are heard; the bass names the home note
    del S; B = np.abs(librosa.stft(y, n_fft=8192, hop_length=2048)); f = librosa.fft_frequencies(sr=sr, n_fft=8192); fps4 = sr / 2048  # long windows: only they tell neighbouring notes apart in the bass
    tune = float(librosa.estimate_tuning(S=B, sr=sr, n_fft=8192)); C = librosa.feature.chroma_stft(S=B ** 2, sr=sr, n_fft=8192, tuning=tune); lowS = B[(f > 35) & (f < 180)]; del B
    y8 = librosa.resample(y, orig_sr=sr, target_sr=2756); Sb = np.abs(librosa.stft(y8, n_fft=2048, hop_length=512)) ** 2; fb = librosa.fft_frequencies(sr=2756, n_fft=2048); pc = np.zeros(12)
    for i in np.flatnonzero((fb > 36) & (fb < 135)): pc[int(round(12 * np.log2(fb[i] / 440) + 69)) % 12] += Sb[i].sum()
    cm = C.mean(1); cm = cm / cm.max(); pc = pc / (pc.max() + 1e-12); keys = []
    for r in range(12):
        for mode in ("major", "minor"): keys.append((float(np.corrcoef(np.roll(PROFILE[mode], r), cm)[0, 1] + .35 * pc[r]), f"{NAMES[r]} {mode}"))
    keys.sort(reverse=True); key = keys[0][1]
    # ---- bars: which beat is the one. Chords and bass change on it, and the big changes of loudness happen on it
    cb = np.array([C[:, int(a * fps4):max(int(a * fps4) + 1, int(b_ * fps4))].mean(1) for a, b_ in zip(beats, beats[1:])]); lb = np.array([lowS[:, int(a * fps4):max(int(a * fps4) + 1, int(b_ * fps4))].mean(1) for a, b_ in zip(beats, beats[1:])])
    cos = lambda A: 1 - (A[1:] * A[:-1]).sum(1) / (np.linalg.norm(A[1:], axis=1) * np.linalg.norm(A[:-1], axis=1) + 1e-9); nov = np.r_[0, cos(cb)] + np.r_[0, cos(lb)]
    e = np.array([10 * np.log10(np.mean(y[int(a * sr):int(b_ * sr)] ** 2) + 1e-10) for a, b_ in zip(beats, beats[1:])]); jump = np.r_[0, np.abs(np.diff(np.convolve(e, np.ones(4) / 4, "same")))]
    sc4 = np.array([nov[p::4].mean() / (nov.mean() + 1e-9) + jump[p::4].mean() / (jump.mean() + 1e-9) for p in range(4)]); one = int(np.argmax(sc4)); sure = float((np.sort(sc4)[-1] - np.sort(sc4)[-2]) / (np.sort(sc4)[-1] + 1e-9))
    down = beats[one::4]; bar = 4 * T
    # ---- loud and quiet parts, bar by bar
    eb = np.array([10 * np.log10(np.mean(y[int(a * sr):int(min(dur, a + bar) * sr)] ** 2) + 1e-10) for a in down if a + bar * .5 < dur]); top = np.percentile(eb, 90) if len(eb) else 0; parts = []
    for kind, mask in (("loud", eb > top - 3), ("quiet", eb < top - 9)):
        i = 0
        while i < len(eb):
            j = i
            while j < len(eb) and mask[j]: j += 1
            if j - i >= 4: parts.append(dict(kind=kind, bars=[i + 1, j], seconds=[round(float(down[i]), 2), round(float(down[i] + (j - i) * bar), 2)], db=round(float(eb[i:j].mean() - top), 1)))
            i = max(j, i + 1)
    parts.sort(key=lambda p: p["bars"][0]); nm = re.sub(r"[^A-Za-z0-9]+", "_", setname(path)).strip("_")
    J = dict(file=os.path.basename(path), seconds=round(dur, 2), bpm=round(float(bpm), 3), beat_seconds=round(float(T), 6), first_beat=round(float(beats[0]), 4), first_bar=round(float(down[0]), 4), bars=len(eb), key=key, key_other=[k for _, k in keys[1:3]], key_margin=round(keys[0][0] - keys[1][0], 3),
             beat_scatter_ms=round(float(np.nanstd(res[ok]) * 1000), 1) if ok.sum() > 8 else None, tempo_drift=round(float(drift), 5), bar_sure=round(sure, 2), parts=parts, beats=[round(float(b_), 4) for b_ in beats], downbeats=[round(float(b_), 4) for b_ in down])
    mmss = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"
    print(f"{os.path.basename(path)}: {mmss(dur)} long\n  tempo   {bpm:.2f} BPM" + (f"; its hits sit within {J['beat_scatter_ms']:.1f} ms of a steady beat" if J["beat_scatter_ms"] is not None else "") + f"; the first beat is {beats[0]:.3f} s in")
    if drift > .002: print(f"! the tempo wanders by {drift * 100:.1f}% between the two halves: one tempo will not fit the whole track")
    print(f"  key     {key} (next guesses: {', '.join(J['key_other'])})")
    if J["key_margin"] < .05: print(f"! the key is a close call between {key} and {J['key_other'][0]}: check by ear before writing a tune")
    print(f"  bars    bar 1 starts {down[0]:.3f} s in; a bar lasts {bar:.3f} s; {len(eb)} bars" + ("" if sure > .1 else "\n! which beat starts the bar is a close call: if a vocal sounds a beat off, shift it by one beat"))
    for p in parts: print(f"  {p['kind']:<7} bars {p['bars'][0]} to {p['bars'][1]} ({mmss(p['seconds'][0])} to {mmss(p['seconds'][1])})" + (f", {-p['db']:.0f} dB under the loud parts" if p["kind"] == "quiet" else ""))
    head = [f"# a vocal for {os.path.basename(path)}: {bpm:.2f} BPM, {key}; measured by tools/steer.py", f"# bar 1 starts {down[0]:.3f} s into the track and a bar lasts {bar:.3f} s. Beat 0 of each sound is the start of the bar it is placed on",
            *[f"# {p['kind']} part: bars {p['bars'][0]} to {p['bars'][1]}" for p in parts], f"bpm {num(round(float(bpm), 2))}", f"key {key}", "sound hook", "take body=ana", "# @4 word:NOTE:BEATS word:NOTE:BEATS ...   (starts on beat 4, so the take begins one bar before the singing)"]
    if write:
        jf = out or f"{ROOT}/songs/{nm}.track.json"; os.makedirs(os.path.dirname(os.path.abspath(jf)), exist_ok=True); json.dump(J, open(jf, "w")); sf_ = jf.replace(".track.json", "").replace(".json", "") + "_vocal.txt"
        if not os.path.exists(sf_): open(sf_, "w").write("\n".join(head) + "\n")
        print(f"wrote   {rel(jf)} (every beat and bar line) and {rel(sf_)} (a score to start from)")
    return J


# ---------------------------------------------------------------- prove: the ear against what a singer was told
LINES = ["hold:A4:1 me:G4:0.5 close:E4:1.5 to/night:G4/A4:0.5/2.5 _:2 don't:C5:1 let:B4:0.5 go:A4:1.5 till:G4:0.5 the:G4:0.5 light:E4:2.5",
         "life:E4:1 is:D4:0.5 but:C4:0.5 a:B3:0.5 dream:A3:1.5 _:1 when:A3:0.5 you:C4:0.5 wake:E4:1 up:D4:0.5 _:0.5 ev/er/y:C4/D4/D4:0.5/0.25/0.25 morn/ing:E4/A3:0.5/1.5",
         "run:A3:0.5 a/way:C4/E4:0.5/1 with:D4:0.5 me:C4:1.5 _:1 say:E4:0.5 my:D4:0.5 name:C4:1 real:A3:0.5 slow:G3:2",
         "ba/by:A4/G4:0.5/0.5 say:E4:1 you:G4:0.5 feel:A4:0.5 the:G4:0.5 same:E4:1.5 _:1 give:C4:0.5 me:D4:0.5 one:E4:1 more:G4:0.5 chance:A4:2",
         "sha/dows:E4/D4:0.5/0.5 fall:C4:1 and:D4:0.5 voi/ces:E4/G4:0.5/0.5 call:A4:1.5 _:1 pull:A4:0.5 me:G4:0.5 through:E4:1 the:D4:0.5 night:C4:2",
         "just:A3:0.5 hold:C4:1 on:D4:1.5 _:1 we're:E4:0.5 com/ing:G4/E4:0.5/0.5 home:D4:2.5 _:0.5 take:C4:0.5 the:B3:0.5 long:A3:1 way:C4:1 down:A3:2",
         "pic/ture:E4/D4:0.5/0.5 per/fect:C4/D4:0.5/0.5 days:E4:1.5 _:1 think:G4:0.5 of:E4:0.5 me:D4:1 and:C4:0.5 nev/er:D4/E4:0.5/0.5 change:A3:2",
         "danc/ing:A4/G4:0.5/0.5 in:E4:0.5 the:D4:0.5 kitch/en:E4/G4:0.5/0.5 light:A4:1.5 _:1 no/bod/y:G4/E4/D4:0.5/0.5/0.5 knows:C4:1 but:D4:0.5 you:E4:2",
         "zeal/ous:C4/D4:0.5/0.5 pas/sion:E4/D4:0.5/0.5 burns:C4:1.5 _:1 ver/y:A3/C4:0.5/0.5 shal/low:D4/E4:0.5/0.5 breath/ing:G4/E4:0.5/0.5 now:D4:2",
         "keep:A3:0.5 the:C4:0.5 flame:D4:1 go/ing:E4/D4:0.5/0.5 strong:C4:1.5 _:1 touch:E4:0.5 the:D4:0.5 sky:C4:1 to/geth/er:D4/E4/D4:0.5/0.5/0.5 child:A3:2",
         "voic/es:E4/D4:0.5/0.5 jump:C4:0.5 and:D4:0.5 shout:E4:1 a/bove:G4/A4:0.5/1.5 _:1 thou/sand:A4/G4:0.5/0.5 riv/ers:E4/D4:0.5/0.5 join:C4:1 the:D4:0.5 sea:E4:2",
         "give:A3:0.5 it:C4:0.5 back:D4:1 to:C4:0.5 me:A3:1.5 _:1 I:C4:0.5 can:D4:0.5 feel:E4:1 your:D4:0.5 heart/beat:C4/D4:0.5/0.5 near:A3:2"]
ASK = dict(own="""import sys, json
sys.path[:0] = ["research/voice/tools", "tools"]; import own, soundfile as sf
J = json.load(open(sys.argv[1])); out = []
for k, (bpm, text) in enumerate(J["lines"]):
    syl = own.phrase(text, bpm); x, lead = own.perform(syl, dict(own.voice(J["voice"] or "ana")), k + 1); tl = own.timeline([dict(s) for s in syl], own._durs(), .45)
    sf.write(f"{J['dir']}/{k}.wav", own.polish(x), own.SR); out.append(dict(names=[p for a, z, p, i, m in tl["seq"]], start=[float(a) + lead for a, z, p, i, m in tl["seq"]]))
json.dump(out, open(f"{J['dir']}/fed.json", "w"))""", neural="""import sys, json, onnxruntime as o
S = o.SessionOptions
def f():
    s = S(); s.intra_op_num_threads = 2; s.inter_op_num_threads = 1; return s
o.SessionOptions = f; sys.path.insert(0, "tools"); import neural, numpy as np, soundfile as sf
J = json.load(open(sys.argv[1])); out = []
for k, (bpm, text) in enumerate(J["lines"]):
    syl = neural.phrase(text, bpm); x, lead = neural.perform(syl, J["voice"] or neural.cast("ana")[0], seed=k + 1, tight=0); P = neural.perform.last
    sf.write(f"{J['dir']}/{k}.wav", neural.polish(x), neural.SR); out.append(dict(names=list(P["names"]), start=[float(v) for v in np.r_[0, np.cumsum(P["dur"])[:-1]] * P["hop"]]))
json.dump(out, open(f"{J['dir']}/fed.json", "w"))""")


def prove(engine="neural", voice=None, bpms=(128, 140), octave=0, lines=None, takes=1):
    """Test lines are sung once, as the singer times them, and the start of every vowel as the ear hears it is set against the boundary the singer was given, which is the written beat.
    The ear's own error is known from real singers (`steer.py learn`), so what is left is the singer: which sounds make a vowel open early or late, at each tempo."""
    import numpy as np, soundfile as sf, json, subprocess, tempfile, shutil
    if engine not in ASK: raise ValueError("singers: neural, own")
    if engine == "own": own_py()
    py = f"{ROOT}/models/own/.venv/bin/python" if engine == "own" else f"{ROOT}/.venv/bin/python"; d = tempfile.mkdtemp(prefix="steer"); W = ear(); rows = []
    try:
        L = [(b, " ".join(t if t.startswith("_") else ":".join([t.split(":")[0], "/".join("~".join(note(midi(n) + 12 * int(octave)) for n in s.split("~")) for s in t.split(":")[1].split("/")), t.split(":")[2]]) for t in x.split())) for b in bpms for x in LINES[:lines] for _ in range(takes)]
        json.dump(dict(lines=L, dir=d, voice=voice), open(f"{d}/job.json", "w")); room()
        r = subprocess.run(["nice", "-n", "10", py, "-c", ASK[engine], f"{d}/job.json"], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
        if r.returncode or not os.path.exists(f"{d}/fed.json"): raise ValueError(f"{engine} could not sing the test lines: {((r.stderr or r.stdout).strip().splitlines() or ['no message'])[-1]}")
        for k, ((bpm, _), F) in enumerate(zip(L, json.load(open(f"{d}/fed.json")))):
            x, sr = sf.read(f"{d}/{k}.wav", dtype="float32"); H = hear(picture(x, sr)); nm = F["names"]; st = F["start"]; v = [i for i, p in enumerate(nm) if p in VOWELS and not (i and nm[i - 1] == p)]
            gaps = [{KIND[p] for p in nm[(v[j - 1] + 1 if j else 0):i] if p not in VOWELS} for j, i in enumerate(v)] + [{KIND[p] for p in nm[v[-1] + 1:] if p not in VOWELS}]; got, sure = onsets(H, [st[i] for i in v], gaps)
            for j, (i, g, s) in enumerate(zip(v, got, sure)):
                c = nm[i - 1] if i and nm[i - 1] not in VOWELS else None
                if c is None and j: continue
                rows.append(dict(bpm=bpm, before=c or "SP", ms=(g - st[i]) * 1000 - float(W["bias"][KIND[c or "SP"]]), ok=bool(np.isfinite(g) and s >= .67), soft=c in ("L", "R", "W", "Y", "HH"), fed=(st[i] - st[i - 1]) * 1000 if i else 0))
    finally: shutil.rmtree(d, ignore_errors=True)
    tell = lambda e: f"{np.mean(e):+5.0f} ms on average, spread {np.std(e):3.0f} ms, mean miss {np.mean(np.abs(e)):3.0f} ms, worst {max(e, key=abs):+4.0f} ms ({len(e)})"
    print(f"{engine}{' as ' + voice if voice else ''}: {len(L)} test lines; where each vowel opens against the beat it was written on (+ late, - early)")
    for b in bpms:
        R = [r for r in rows if r["bpm"] == b]; ok = [r for r in R if r["ok"]]
        if not ok: print(f"! at {b} BPM no vowel start was clear enough to time"); continue
        print(f"  {b} BPM  all vowels: {tell([r['ms'] for r in ok])}; {len(R) - len(ok)} of {len(R)} too unclear to time")
        for name, pick in (("sharp starts (after p t k b d g, s f, m n ...)", lambda r: not r["soft"]), ("gradual starts (after l r w y h)", lambda r: r["soft"])):
            e = [r["ms"] for r in ok if pick(r)]
            if e: print(f"    {name}: {tell(e)}")
        by = {}
        for r in ok: by.setdefault(r["before"], []).append(r)
        print("    by the sound before the vowel (average, spread, how many, how long that sound was sung):")
        for c, q in sorted(by.items(), key=lambda kv: -abs(np.mean([r["ms"] for r in kv[1]]))):
            e = [r["ms"] for r in q]; se = np.std(e) / max(1, len(e) - 1) ** .5; real = len(e) >= 4 and abs(np.mean(e)) > max(10, 2.5 * se)
            print(f"    {'!' if real else ' '} {'silence' if c in ('SP', 'AP') else c:<8}{np.mean(e):+5.0f} ms  ±{np.std(e):3.0f}  ({len(e):2d})  {np.mean([r['fed'] for r in q]):4.0f} ms long" + ("   consistently " + ("late" if np.mean(e) > 0 else "early") if real else ""))
    return rows


# ---------------------------------------------------------------- say: words in, a sung line that sits in the track out
WEAK = set("a an the to of in on at for from and or but my your his her our their its me you he she we they it is am are was be i'm im that this with as so if oh us".split())
CDUR = dict(P=.08, B=.05, T=.074, D=.068, K=.08, G=.066, CH=.128, JH=.075, F=.1, V=.058, TH=.088, DH=.048, S=.13, Z=.096, SH=.115, ZH=.1, HH=.077, M=.075, N=.1, NG=.083, L=.079, R=.053, W=.068, Y=.085)  # seconds the own model gives each consonant (`steer.py prove`)
LATE = dict(CH=.025)  # sounds after which the own model's vowel opens late (`steer.py prove`): they get that much more room
MW = [1, .2, .45, .2, .95, .2, .45, .2, 1, .2, .45, .2, .95, .2, .45, .2]  # how strong each 16th of the bar is for a stressed syllable: the four beats, then the 8ths between, then the 16ths
WW = [.1, .9, 1, .9, .3, .9, 1, .9, .15, .9, 1, .9, .3, .9, 1, .9]  # and how well a weak syllable sits there: between the beats, never on the one
STEPS = (1, 2, 3, 4, 6, 8)  # 16ths from one syllable to the next
IOI = dict(chant={0: [.30, .55, .05, .10, 0, 0], 2: [0, .50, .15, .25, .07, .03]}, sung={0: [.10, .55, .10, .20, .05, 0], 2: [0, .25, .15, .35, .15, .10]})  # the rules: weak syllables on 16ths and 8ths, stressed ones longer
# How long a syllable lasts in the lines that read as sung, in seconds (research/voice/notes/revoice.md section 15). The hook the person rated 5 at 128 BPM and 4 at 140: unstressed
# syllables .23 and .21 s, stressed ones .47 and .43, held ones .70 and .64 and over, 74% of the singing on notes of .43 s or more (the gate hears 66 to 70% of the voice holding a
# note). The writer's own lines at house tempo, which pass by little (41 to 47% against the limit of 40): .23, .46, the last word .69, 47% on such notes; the same writing at 144 BPM
# (.21, .42) fails at 25 to 32%. So: the writer keeps the song's own 16ths while an 8th note lasts WEAK_S (the shortest that has passed in a line of its own: .2206 s, at 136 BPM).
# Faster than that it writes in half time (every length doubles in beats, a line takes four bars where house takes two), and there a stressed syllable lasts STRONG_S or more, the
# last word HELD_S or more, a light little word tucked in front of a longer one PICKUP_S at least (6% under the shortest in a rated take: the gate judges it), and LONGSHARE of the
# singing is on notes of STRONG_S or more. Nothing gets longer than the house writer's own longest either (LONG_S: a syllable inside the line, .92 s at 130 BPM; HELDMAX_S: the last
# word, 1.85 s): doubled blindly, a five-syllable line held its last word 3.3 s, and the gate warned of a flat held note, a fault the person names.
WEAK_S, PICKUP_S, STRONG_S, HELD_S, LONGSHARE, LONG_S, HELDMAX_S = .22, .2, .43, .64, .5, 1., 1.85
SLOWEST = 4  # quarter time: the slowest setting the gate's remedy goes to
TIMES = {1: "the song's own time", 2: "half time", 4: "quarter time"}
COUNT = {1: "one", 2: "two", 3: "three", 4: "four", 6: "six", 8: "eight", 12: "twelve", 16: "sixteen"}
SLOWFIX = ("spoken", "choppy")  # the gate's checks that the writing cures, not another performance: too little of the line is long notes


def slowof(bpm):
    """How many times slower than the song's own 16ths a line is written at this tempo: 1 while an 8th note lasts WEAK_S, else 2 (half time), SLOWEST at most."""
    k = 1
    while 30 * k / float(bpm) < WEAK_S - 1e-9 and k < SLOWEST: k *= 2
    return k

HABITS = f"{ROOT}/models/steer/lines.json"; LABELS = f"{ROOT}/TEMPORARY/steer/labels/library.jsonl"


def spell(w, n):
    """A written word cut into n parts for the score (to/night). A singer only needs the count; the cuts are for reading."""
    w = re.sub(r"[^A-Za-z']", "", w).lower(); g = [m.start() for m in re.finditer(r"[aeiouy]+", w)]
    back = lambda a: 2 if a > 2 and w[a - 1] in "lr" and w[a - 2] in "bcdfgkpt" and w[a - 3] not in "aeiouy" else 1 if a > 1 and w[a - 1] not in "aeiouy" else 0  # un/der/ground: gr starts the next part
    cuts = sorted({a - back(a) for a in g[1:]} - {0, len(w)})
    while len(cuts) > n - 1: cuts.pop()
    k = 1
    while len(cuts) < n - 1 and k < len(w):
        if k not in cuts: cuts = sorted([*cuts, k])
        k += 1
    return "/".join(w[a:b] for a, b in zip([0, *cuts], [*cuts, len(w)]))


def wordsin(text, lang):
    """`wordsof` for a language other than English, by that language's rules in tools/phones.py (one entry of LANG for each language): the syllables, the stress (the word's own;
    none for the small words that carry none in a phrase: de, la, sin) and the written word cut into its syllables with its accents kept (co/ra/zón: the singer reads the stress
    from them). The sounds are named here by the nearest English sound (the entry's `like`), because what the writer knows of a sound, how long it lasts and whether it closes a
    syllable, was measured on English: that is an estimate of room, not a pronunciation. The singer pronounces from the written word, with the voice's own sounds of the language."""
    import phones, unicodedata
    L = phones.tongue(lang); like = L["like"]; out = []
    for w in re.findall(r"\{[^}]*\}|[^\W\d_]+(?:'[^\W\d_]+)*", unicodedata.normalize("NFC", text)):
        spelled = w.startswith("{"); sy, _ = phones.spell(w, lang); st = [2] if spelled else phones.stresses(w, lang)
        if spelled and len(sy) > 1: raise ValueError(f"spell one syllable in each pair of braces: {w} has {len(sy)}")
        tok = w.replace(" ", "_") if spelled else "/".join(phones.written(w, lang))
        for k, (on, v, co) in enumerate(sy): out.append(dict(word=tok, k=k, of=len(sy), on=[like[c] for c in on], v=like[v], co=[like[c] for c in co], stress=st[k], lang=lang))
    if not out: raise ValueError("there are no words to sing")
    return out


def wordsof(text, lang="en"):
    """Every syllable of the words in order: its sounds, how strongly it is spoken (2 stressed, 1 half, 0 weak) and the word it belongs to. lang: the language of the words (en, or
    one of tools/phones.py's LANG, read by `wordsin`)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import phones
    if lang != "en": return wordsin(text, lang)
    out = []; unknown = []
    for w in re.findall(r"\{[^}]*\}|[A-Za-z']+", text):
        try: sy = phones.syllables(phones.say(w.replace("_", " ")))
        except ValueError: unknown.append(w); continue
        key = re.sub(r"[^a-z']", "", w.lower()); spelled = w.startswith("{")
        if spelled and len(sy) > 1: raise ValueError(f"spell one syllable in each pair of braces: {w} has {len(sy)}")
        st = [{1: 2, 2: 1, 0: 0}[int(x[-1])] for x in phones._d[key][0] if x[-1].isdigit()] if not spelled else [2]
        st = (st + [0] * len(sy))[:len(sy)]
        if len(sy) == 1: st = [0 if key in WEAK else 2]
        tok = w.replace(" ", "_") if spelled else spell(w, len(sy))
        for k, (on, v, co) in enumerate(sy): out.append(dict(word=tok, k=k, of=len(sy), on=on, v=v, co=co, stress=st[k]))
    if unknown: raise ValueError(f"I don't know how to say {', '.join(repr(w) for w in unknown)}. Spell the sounds of each syllable in braces, as in {{P AA}} {{P IY}}")
    if not out: raise ValueError("there are no words to sing")
    return out


def habits(fresh=True):
    """The tables learned from the listener's records, or None. They are learned again by themselves when the label file has grown by a tenth or by 20 clips since."""
    import json
    T = json.load(open(HABITS)) if os.path.exists(HABITS) else None
    if fresh and os.path.exists(LABELS) and os.path.getsize(LABELS):
        n = sum(1 for l in open(LABELS) if l.strip())
        if T is None or T.get("version") != 3 or n >= max(T.get("lines", 0) + 20, 1.1 * T.get("lines", 0)):
            try: T = study(quiet=True)
            except Exception as e: print(f"! the listener's records could not be studied again ({e}): " + (f"the table of {T['made']} is used" if T and T.get("version") == 3 else "this line is written by rule"))
    return T if T and T.get("version") == 3 else None


def rate(syl, o, sp, feel, L, table=None, floors=False):
    """How good a rhythm is, in parts from 0 to 1. o: the 16th step where each syllable starts, then where the last one ends. None when a syllable is shorter than its sounds can be sung,
    or a 16th would go to anything but a light syllable (weak, ending on its vowel, the next one starting with one consonant at most): at house tempo a 16th is too short for more.
    stress: how well stressed and weak syllables sit in the beat. By rule: stressed ones on a beat, or pushed ahead of one and held across it; weak ones between the beats, and short.
    Once the listener's records are studied, half of it is how often their singers start a stressed or a weak syllable on that part of the beat."""
    N = len(syl); ln = [o[i + 1] - o[i] for i in range(N)]; st = []; rec = []; need = []; first = next((i for i, y in enumerate(syl) if y["stress"] == 2), 0)
    sb = (table.get("stress4") or dict(strong=table["beat4"], weak=table["beat4"])) if table else None
    def strong(i):
        w = MW[o[i] % 16]
        for k in (1, 2):  # pushed: a 16th or an 8th ahead of a beat and held across it
            if (o[i] + k) % 4 == 0 and o[i + 1] > o[i] + k: w = max(w, .9 * MW[(o[i] + k) % 16])
        return w
    for i, y in enumerate(syl):
        if ln[i] < 2 and (y["stress"] == 2 or y["co"] or (i + 1 < N and len(syl[i + 1]["on"]) > 1)): return None  # a 16th only for a light syllable: weak, open, and not running into a cluster
        if floors and (ln[i] * sp < PICKUP_S - 1e-9 or (y["stress"] == 2 and ln[i] * sp < STRONG_S - 1e-9)): return None  # a slower setting (floors): no syllable under a pickup's length, no stressed one under STRONG_S
        short = 1 if ln[i] <= 2 or i == N - 1 else .5 if ln[i] == 3 else .2  # a weak syllable is short
        st += [strong(i)] * 2 if y["stress"] == 2 else [.5 + .5 * strong(i)] if y["stress"] == 1 else [WW[o[i] % 16] * short]
        if sb: h = sb["strong" if y["stress"] else "weak"]; k = h[o[i] % 4] / max(h); rec += [k] * 2 if y["stress"] == 2 else [k] if y["stress"] else [k * short]
        c = sum(CDUR[x] for x in y["co"]) + (sum(CDUR[x] + LATE.get(x, 0) for x in syl[i + 1]["on"]) if i + 1 < N else 0); d = ln[i] * sp
        if d < .07 + .5 * c: return None
        need.append(min(1., d / (.09 + c)))
    if floors and (ln[-1] * sp < HELD_S - 1e-9 or sum(x for x in ln if x * sp >= STRONG_S - 1e-9) / sum(ln) < LONGSHARE): return None  # and the last word is held, and enough of the line is long notes
    inword = [ln[i] <= 4 for i, y in enumerate(syl) if y["k"] < y["of"] - 1]; byrule = sum(st) / len(st)
    shape = [min(1., ln[-1] / (4 if feel == "chant" else 8)), 1. if o[N - 1] >= L - 16 else .4, 1. if o[first] % 16 == 0 else .75 if strong(first) > .6 else .4, sum(inword) / len(inword) if inword else 1., min(1., (L - o[N]) / 2)]
    out = dict(stress=(byrule + sum(rec) / len(rec)) / 2 if sb else byrule, singable=sum(need) / N * min(need) ** .5, shape=sum(shape) / len(shape))
    if sb: out["byrule"] = byrule
    if floors and (ln[-1] * sp > HELDMAX_S + 1e-9 or (feel != "chant" and any(x * sp > LONG_S + 1e-9 for x in ln[:-1]))): out["over"] = 1.  # a note held longer than the house writer ever holds one: such a rhythm is written only when no other is left (`lines`). In a chant's rhythm a long gap is a rest (`phrase` clips the note), so only its last word counts
    return out


def near_records(syl, o, table):
    """How close a written rhythm sits to the records' own habits, 0 to 1: how often they start a stressed or a weak syllable on that part of the beat, and how often they space syllables
    that far apart, each against the records' favourite. Only spacings of an 8th or more are taken from them: their 16ths did not survive the singing test."""
    N = len(syl); b = table["beat4"]; sb = table.get("stress4") or {}; q = {k: v for k, v in table["ioi"].items() if int(k) >= 2} or {"2": 1.}; a = []
    for i, y in enumerate(syl): h = sb.get("strong" if y["stress"] == 2 else "weak") or b; a.append(h[o[i] % 4] / max(h))
    s = [q.get(str(max(2, min(o[i + 1] - o[i], 8))), 0) / max(q.values()) for i in range(N - 1)]
    return (sum(a) / N + (sum(s) / len(s) if s else 1.)) / 2


SHAPES = dict(hook="moves through the key's five main notes toward a stressed word, as the records' singers move", chant="one note, stressed syllables lifted", step="moves by step, leaning on the home chord", fall="starts high and comes down to its last note", arch="rises to a peak past the middle and comes back", walk="moves the way the records' singers move from note to note")
MOVES = ((0, 0), (1, 2), (3, 4), (5, 12))  # how far a tune moves between two syllables, in semitones: not at all, a step, a third, wider


def movement(notes, table):
    """How close a tune's moves between notes are to the records' own, 0 to 1: the shares of repeated notes, steps, thirds and wider moves, laid over theirs."""
    lp = table["leaps"]; rec = [sum(v for k, v in lp.items() if a <= abs(int(k)) <= b) for a, b in MOVES]; mv = [abs(y - x) for x, y in zip(notes, notes[1:])]
    if not mv: return 1.
    mine = [sum(a <= x <= b for x in mv) / len(mv) for a, b in MOVES]; return sum(min(x, y) for x, y in zip(mine, rec)) / max(1e-9, sum(rec))


def tune(syl, shape, allowed, rng, last, ln, like=None, semi=None, table=None, mode="minor", same=False):
    """Scale steps from the home note for each syllable, in one of the SHAPES. A weak syllable only a 16th long repeats the note before it: it is too short to land a note of its own."""
    N = len(syl); near = lambda k: min(allowed, key=lambda a: (abs(a - k), a < k)); d = []; semi = semi or {k: 2 * k for k in allowed}; top = max((k for k in allowed if semi[k] <= 7), default=0)
    if like:  # the answer: the same tune, ending where it is told to (and, for a line that moves, its peak moved)
        d = list(like); pk = max(d)
        if same: return d
        if shape in ("step", "walk") and near(pk + 1) != pk and rng.random() < .7: d = [near(pk + 1) if x == pk else x for x in d]
    elif shape == "chant":
        ups = [k for k in allowed if semi[k] >= 3] or [k for k in allowed if semi[k] >= 2]; dn = max((k for k in allowed if semi[k] <= -2), default=None)  # a chant lifts by a third or more, never by a semitone
        lift = min(ups, key=lambda k: abs(k - int(rng.choice([2, 2, 2, 4, 3])))) if ups else None
        for i, y in enumerate(syl):
            if lift is not None: d.append((lift if rng.random() < .6 else 0) if y["stress"] == 2 else 0 if rng.random() < .7 or dn is None else dn if rng.random() < .5 else d[-1] if d else 0)
            else: d.append(0 if y["stress"] == 2 or dn is None or rng.random() < .4 else dn)
    elif shape == "fall":
        for i in range(N): d.append(near(round(top + (last - top) * i / max(1, N - 1) + (.6 if syl[i]["stress"] == 2 else 0))))
    elif shape == "arch":
        pk = max(1, int(round((N - 1) * float(rng.choice([.5, .6, .7]))))); bot = min((k for k in allowed if semi[k] >= -5), default=0)  # from the low end of a fifth under the home note, up, and back
        for i in range(N): d.append(near(round(bot + (top - bot) * i / pk if i <= pk else top + (last - top) * (i - pk) / max(1, N - 1 - pk))))
    elif shape == "walk" and table:  # drawn from the records' own counts of how far singers move between two syllables; stressed syllables go to the scale steps the records use most
        lp = table["leaps"]; ks = [int(k) for k in lp if abs(int(k)) <= 5]; pw = [lp[str(k)] for k in ks]; pw = [x / sum(pw) for x in pw]; fav = sorted(allowed, key=lambda k: -table["steps"][mode][semi[k] % 12])[:4]; cur = int(rng.choice(fav))
        for i, y in enumerate(syl):
            want = semi[cur] + int(rng.choice(ks, p=pw)); cur = min(allowed, key=lambda k: abs(semi[k] - want))
            if y["stress"] == 2 and rng.random() < .5: cur = min(fav, key=lambda k: abs(k - cur))
            d.append(cur)
    else:
        cur = near(int(rng.choice([0, 2, 4])))
        for i, y in enumerate(syl):
            cur = near(cur + int(rng.choice([-2, -1, -1, 0, 1, 1, 2])))
            if y["stress"] == 2 and rng.random() < .6: cur = near(min((0, 2, 4), key=lambda c: abs(c - cur) + (0 if c >= cur else .5)))
            d.append(cur)
    d[-1] = near(last)
    if N > 1 and abs(d[-2] - d[-1]) > 2: d[-2] = near(d[-1] + (1 if d[-2] > d[-1] else -1))
    for i in range(1, N - 1):
        if ln[i] < 2 and syl[i]["stress"] != 2: d[i] = d[i - 1]
    return d


def contour(notes, stress, flat=False, five=None):
    """Why a phrase's notes are not a hook's contour, in plain words ("" when they are). A hook moves: three or more different notes, no note more than twice in a row, no more than
    four moves in ten that repeat the note, a fourth or more from its lowest note to its highest, no leap wider than a fifth, and a rise or a fall onto a stressed word. five: the
    key's five main notes as 0-11 (three different ones are asked of those; without it, of any notes). From the person's words on two lines that sat on one note (E E E E D
    E G E E G and A C A C A A A A A C: "super robotic", "sounds autotuned"), the hook they rated 5 (five notes, none more than twice running) and the counts of their records (`study`:
    of 20,409 moves between two syllables 27% repeat the note, 49% are a step, 16% a third, 9% wider). flat: the line was asked to be a chant, which may sit on one note."""
    N = len(notes); mv = [abs(b - a) for a, b in zip(notes, notes[1:])]
    if flat or N < 4: return ""
    main = {m for m in notes if five is None or m % 12 in five}
    if len(main) < 3: return f"it uses {len(main)} of the key's five main notes ({' '.join(note(m) for m in sorted(main))}): a hook moves through three or more"
    if max(notes) - min(notes) < 5: return f"it stays within {max(notes) - min(notes)} semitones ({note(min(notes))} to {note(max(notes))}): a hook spans a fourth or more"
    run = max(sum(1 for _ in g) for _, g in __import__("itertools").groupby(notes))
    if run > 2: return f"it holds one note for {run} syllables in a row: twice is the most before a hook moves on"
    if sum(m == 0 for m in mv) > max(2, round(.4 * len(mv))): return f"{sum(m == 0 for m in mv)} of its {len(mv)} moves repeat the note: on the person's records 27% do"
    if max(mv) > 7: return "it leaps wider than a fifth"
    st = [i for i in range(1, N) if stress[i] == 2]; w = lambda i: notes[max(0, i - 2):i + 2]
    if st and not any((notes[i] > notes[i - 1] and notes[i] >= max(w(i))) or (notes[i] < notes[i - 1] and notes[i] <= min(w(i))) for i in st): return "it neither rises nor falls onto a stressed word"
    return ""


def hook(syl, pen, semi, rng, last, ln):
    """A hook's notes, as scale steps from the home note, drawn on the key's five main notes the way the records' singers move between two syllables (27% stay, 49% go to the next
    note, 16% skip one, 9% go wider), leaning toward one stressed word by a rise or a fall and then toward where the phrase ends. `contour` judges what comes out."""
    N = len(syl); P = sorted(pen); n = len(P); st = [i for i, y in enumerate(syl) if y["stress"] == 2] or [N - 1]; goal = int(rng.choice(st[1:] or st)); h = min(range(n), key=lambda i: abs(semi[P[i]]))
    end = min(range(n), key=lambda i: abs(P[i] - last)); up = rng.random() < .55
    g = min(n - 1, h + int(rng.choice([1, 1, 2, 2, 3]))) if up else max(0, h - int(rng.choice([0, 1, 1, 2]))); cur = max(0, g - int(rng.choice([1, 2, 2, 3]))) if up else min(n - 1, g + int(rng.choice([1, 2, 2, 3]))); d = []
    for i in range(N):
        if i == goal: cur = g
        elif i:
            k = int(rng.choice([0, 1, 2, 3], p=[.27, .52, .16, .05])); to = g if i < goal else end; sg = (1 if to > cur else -1 if to < cur else int(rng.choice([-1, 1]))) * (1 if rng.random() < .75 else -1)
            if k == 0 and len(d) >= 2 and d[-1] == d[-2]: k = 1
            nx = cur + sg * k; cur = nx if 0 <= nx < n else min(n - 1, max(0, cur - sg * k))
        d.append(P[cur])
    d[-1] = P[end]
    for i in range(1, N - 1):
        if ln[i] < 2 and syl[i]["stress"] != 2: d[i] = d[i - 1]
    return d


def rate_tune(syl, o, d, notes, C, at, last, table=None, mode="minor", t=0, moving=False):
    """How good a tune is, 0 to 1: stressed syllables are not sung under their neighbours, it moves by step, stays in a small range, uses few notes, ends where it should, its long notes
    belong to the song's chord, a tune that is meant to move does move, and (once the records are studied) it uses the scale steps and the moves between notes that they use."""
    N = len(syl); acc = [d[i] >= max(d[max(0, i - 1)], d[min(N - 1, i + 1)]) - (0 if 0 < i < N - 1 else 9) for i, y in enumerate(syl) if y["stress"] == 2]
    mv = [abs(a - b) <= 2 for a, b in zip(d, d[1:])]; span = max(notes) - min(notes); parts = [sum(acc) / len(acc) if acc else 1., sum(mv) / len(mv) if mv else 1., min(1., 7 / max(span, 1)), min(1., 4 / len(set(d))), 1. if d[-1] == last else .5]
    if moving: parts.append(min(1., span / 3))
    if C:
        long = [(i, {n % 12 for s in range(at + o[i], at + o[i + 1]) for n in C.get(s, ())}) for i in range(N) if o[i + 1] - o[i] >= 4]; long = [(i, pc) for i, pc in long if pc]
        if long: parts.append(sum(notes[i] % 12 in pc for i, pc in long) / len(long))
    if table:
        sp_ = table["steps"][mode]; parts.append(sum(sp_[(n - t) % 12] for n in notes) / N / max(sp_))
        if moving: parts.append(movement(notes, table))
    return sum(parts) / len(parts)


def lines(text, bpm, key, bars=None, feel=None, seed=1, span=(57., 69.), reg=0, C=None, at=0, n=700, once=False, usual=None, rules=False, around=False, Ld=None, top=None, slow=None, lang="en"):
    """Candidate lines for the words, best first. Each: score (0-100), its parts, steps (where each syllable starts on the 16th grid, then where the last ends), midi notes of the line and of
    its answer, and the shape of its tune. A stated score: 35% stress on strong or pushed places, 25% every syllable long enough for its sounds, 15% shape (held end, room to breathe, starts
    on the bar), 25% tune. Once the listener's records are studied, half of the stress part is how often their singers start a stressed or a weak syllable on that part of the beat,
    spacings of an 8th or more are drawn the way they space syllables, and a tune is also rated on their scale steps and moves between notes. The rules that protect the words are never
    traded: no syllable shorter than its sounds, no stressed syllable on a lone 16th, weak 16ths on a repeated note, and no rhythm less singable than the best one by rule.
    The key is never traded either: every tune is settled on the song where it will play (C: chords(song), Ld: its leads, at: the 16th step of the song where the line starts) by the
    rules of `sour`, the answer where the answer plays; with no song, on the key alone. top: the highest note unless high was asked for (where this voice is steady).
    slow: how many times slower than the song's 16ths the line is written (1, 2: half time, 4); None: what the tempo needs (`slowof`). In a slower setting the rhythm is written as
    at that fraction of the tempo, with the floors of `rate`, and takes that many times the bars; words that do not fit get twice the bars once. bars: the bars one line lasts in
    the song (None: two, times slow). At slow 1 nothing here differs from the writer before the slower settings: the same draws, the same lines.
    lang: the language of the words (`wordsof`). English is the default and nothing of it changes; another language brings its own syllables and stress and is written by the same rules."""
    import numpy as np
    K = int(slow or slowof(bpm)); sb = max(1, -(-int(bars) // K)) if bars else 2  # sb: the bars as the writer counts them (each is K bars of the song)
    syl = wordsof(text, lang); N = len(syl); L = 16 * sb; sp = 15 * K / bpm; rng = np.random.default_rng(int(seed)); flat = feel == "chant"; feel = feel or ("chant" if N / sb >= 4.5 else "sung")  # flat: a chant was asked for. A line with many syllables gets a chant's rhythm either way, and a hook's notes unless it was
    if feel not in IOI: raise ValueError("a feel is chant or sung")
    table = None if rules else habits()
    lo, hi = span[0] + (.5 if reg < 0 else 1.5), span[1] - (.5 if reg > 0 else 1); t, mode = tonic(key)
    if hi > WORDTOP and lo <= WORDTOP - 5: hi = WORDTOP + .4  # a singer who can go higher still gets a line with words she can be understood on
    if top and reg <= 0 and lo <= top - 5: hi = min(hi, top + .4)  # a hook sits in the middle of the voice, where it is steady, unless high was asked for
    target = (lo + hi) / 2 + 3 * reg - (1.5 if feel == "chant" else 2.5)  # the comfortable part of the range: its two ends are where a singer strains (the end that was asked for is opened a little)
    pick = lambda pc: min((m for m in range(int(math.ceil(lo)), int(hi) + 1) if m % 12 == pc), key=lambda m: abs(m - target), default=None)
    home_ = pick(t); fifth = pick((t + 7) % 12); what = "the key note"
    if home_ is None or (fifth is not None and abs(fifth - target) + 1 < abs(home_ - target)): home_ = fifth; what = "the fifth of the key, which sits better in this singer's range than the key note"
    side = lambda m: (m <= round(usual) if reg < 0 else m >= round(usual)) if reg and usual else True
    if reg and usual:  # low or high was asked: a home note on that side of where this singer usually sings, from the key's own chord (key note, fifth or third)
        third = (t + (3 if mode == "minor" else 4)) % 12; near_ = [(m, w) for pc, w in ((t, "the key note"), ((t + 7) % 12, "the fifth of the key"), (third, "the third of the key")) for m in range(int(math.ceil(lo)), int(hi) + 1) if m % 12 == pc and side(m)]
        if near_: home_, what = min(near_, key=lambda x: abs(x[0] - target)); what += f", {'under' if reg < 0 else 'over'} where this singer usually sings"
    elif around and usual:  # a singer picked for where they usually sing: the line sits there
        third = (t + (3 if mode == "minor" else 4)) % 12; near_ = [(m, w) for pc, w in ((t, "the key note"), ((t + 7) % 12, "the fifth of the key"), (third, "the third of the key")) for m in range(int(math.ceil(lo)), int(hi) + 1) if m % 12 == pc]
        if near_: home_, what = min(near_, key=lambda x: abs(x[0] - (usual - 1))); what += ", where this singer usually sings"
    if home_ is None: raise ValueError(f"no note of {key} lies in this singer's range")
    allowed = [k for k in range(-3, 7) if lo <= degree(home_, k, key) <= hi]
    if reg and usual:  # and every note stays on that side
        keep = [k for k in allowed if side(degree(home_, k, key))]; allowed = keep if len(keep) >= 2 and 0 in keep else allowed
    semi = {k: degree(home_, k, key) - home_ for k in allowed}; first = next((i for i, y in enumerate(syl) if y["stress"] == 2), 0); R = {}
    pool = [degree(home_, k, key) for k in allowed]; back_ = {m: k for k, m in zip(allowed, pool)}; names_ = [y["word"].split("/")[y["k"]] for y in syl]
    def fitted(o, d, at_):  # the tune settled on the song at the step where it plays: scale steps in, scale steps out
        Y = [dict(word=names_[i], m=degree(home_, k, key), a=at_ + o[i], b=at_ + o[i + 1], stress=syl[i]["stress"], end=i == N - 1) for i, k in enumerate(d)]; return [back_[m] for m in settle(Y, C, Ld, key, pool)]
    W = {f: {k: list(v) for k, v in IOI[f].items()} for f in IOI}[feel]
    if table:  # the records' own spacing from an 8th up, mixed half and half into the rules; their 16ths are not taken (they did not survive the singing test)
        for st_, who_ in ((0, "weak"), (2, "strong")):
            src = (table.get("ioi_stress") or {}).get(who_) or table["ioi"]; q = [src.get(str(s), 0) if s >= 2 else 0 for s in STEPS]; keep = W[st_][0]
            if sum(q): W[st_] = [keep] + [(1 - keep) * (a / max(1e-9, 1 - keep) + b / sum(q)) / 2 for a, b in zip(W[st_][1:], q[1:])]
    if K > 1:  # a slower setting draws no length its floors refuse
        for st_, need_ in ((0, PICKUP_S), (2, STRONG_S)):
            q = [w if s_ * sp >= need_ - 1e-9 else 0. for w, s_ in zip(W[st_], STEPS)]; W[st_] = [w / sum(q) for w in q] if sum(q) else W[st_]
    ends = [e for e in (2, 3, 4, 6, 8, 12, 16) if HELD_S - 1e-9 <= e * sp <= HELDMAX_S + 1e-9] if K > 1 else [4, 6, 8] if feel == "chant" else [8, 12, 16]  # how long the last word may be held, in steps: at slow 1 as ever; slower, by the seconds
    def rounds():  # in a slower setting, words that do not fit get twice the bars, once (fewer syllables to the bar)
        nonlocal L, sb
        yield from range(n)
        if not R and K > 1 and not bars: sb *= 2; L = 16 * sb; yield from range(n)
    for _ in rounds():
        o = [0] * N; o[first] = int(rng.choice([0, 0, 0, 0, 0, 2, 4, -1, 8]))
        for i in range(first - 1, -1, -1): o[i] = o[i + 1] - int(rng.choice([1, 2, 2, 2] if feel == "chant" else [2, 2, 4]))
        for i in range(first, N - 1): o[i + 1] = o[i] + int(rng.choice(STEPS, p=W[2 if syl[i]["stress"] else 0]))
        end = min(L - 2 + min(o[0], 0), o[-1] + int(rng.choice(ends)))
        if o[0] < -8 or end - o[-1] < 2 or o[-1] > L - 3: continue
        o = tuple(o) + (end,)
        if o not in R:
            r = rate(syl, o, sp, feel, L, table, K > 1)
            if r: R[o] = r
    if not R: raise ValueError(f"{N} syllables do not fit in {sb * K} bar{'s' * (sb * K != 1)} at {num(bpm)} BPM" + (f" in {TIMES.get(K, 'a slower setting')}" if K > 1 else "") + f" without gabbling: give it more bars (--bars {sb * K * 2})")
    if K > 1: R = {tuple(K * x for x in o): r for o, r in R.items()}; L *= K  # from here on, the song's own 16ths
    rule = lambda r, k="stress": (.35 * r[k] + .25 * r["singable"] + .15 * r["shape"]) / .75; order = sorted(R, key=lambda o: -rule(R[o]))
    if table:  # the records never buy a rhythm less singable than the best one by rule alone
        top = max(R, key=lambda o: rule(R[o], "byrule")); keep = [o for o in order if R[o]["singable"] >= R[top]["singable"] - .01]; order = keep if len(keep) >= 10 else order
    shapes = (["chant", "fall", "arch"] if flat else ["hook", "step", "fall", "arch"]) + (["walk"] if table else []); out = []; stress_ = [y["stress"] for y in syl]
    pen = [k for k in allowed if (home_ + semi[k] - t) % 12 in PENTA[mode]]; shaped = True; five_ = {(t + q) % 12 for q in PENTA[mode]}
    same = bool(table) and table["repeat"]["same_notes"] > .5 and table["repeat"].get("pairs", 0) >= 30  # do the records' repeated lines keep their notes? then so does the answer
    for strict in ((True, False) if not flat else (False,)):  # with a hook's contour; and only if no tune at all has one (a range or a bass that leaves no room), without, said with a `!`
        for o in order[:30] + [o for o in order[30:] if "over" not in R[o]][:max(0, 10 - sum("over" not in R[o] for o in order[:30]))]:  # the 30 best rhythms; in a slower setting also the next ones without an over-long note, when the 30 hold few
            ln = [(o[i + 1] - o[i]) // K for i in range(N)]
            for shape in shapes:
                best = None
                for _ in range(14 if shape == "hook" else 5):
                    lows = [k for k in allowed if -5 <= semi[k] <= -2]  # a falling line comes down under the home note, and its answer comes home
                    last = 0 if once else min(lows) if shape == "fall" and lows else int(rng.choice([k for k in allowed if 2 <= semi[k] <= 7] or [allowed[-1]]))
                    d = fitted(o, hook(syl, pen, semi, rng, last, ln) if shape == "hook" else tune(syl, shape, allowed, rng, last, ln, semi=semi, table=table, mode=mode), at); notes = [degree(home_, k, key) for k in d]
                    if shape != "chant" and max(notes) - min(notes) < 3: continue  # a tune that is meant to move and stays on one note is a chant
                    if strict and contour(notes, stress_, five=five_): continue
                    q = rate_tune(syl, o, d, notes, C, at, min(allowed, key=lambda a: abs(a - last)), table, mode, t, shape != "chant")
                    if best is None or q > best[0]: best = (q, d, notes)
                if best is None: continue
                q, d, notes = best; d2 = None
                for la in ([0] + [k for k in pen if k]) if strict and not once else [0]:  # the answer: the same tune ending somewhere else, home first
                    c2 = fitted(o, tune(syl, "hook" if strict else shape, allowed, rng, la, ln, like=d, semi=semi, same=same and not strict), at + L); n2 = [degree(home_, k, key) for k in c2]
                    if not strict or once or (n2[-1] != notes[-1] and not contour(n2, stress_, five=five_)): d2 = c2; break
                if d2 is None: continue
                r = dict(R[o], tune=q); tot = .75 * rule(r) + .25 * q
                out.append(dict(score=round(100 * tot), rank=tot, parts={k: round(100 * v) for k, v in r.items() if k not in ("byrule", "over")}, over="over" in r, steps=o, notes=notes, answer=None if once else [degree(home_, k, key) for k in d2], shape=shape))
        if out: shaped = strict; break
    out.sort(key=lambda c: -c["rank"]); out = [c for c in out if not c["over"]] or out; a = []  # the first candidates each have another shape of tune and, where there is one nearly as good, another rhythm
    for strict in (True, False):
        for c in out:
            if c not in a and c["shape"] not in {x["shape"] for x in a} and (not strict or (c["steps"] not in {x["steps"] for x in a} and c["rank"] >= out[0]["rank"] - .06)): a.append(c)
    b = [c for c in out if c not in a]
    return dict(syl=syl, feel=feel, home=home_, homeis=what, bars=sb * K, slow=K, learned=bool(table), table=table, cands=a + b, same=same, flat=flat, shaped=shaped or flat, pool=[degree(home_, k, key) for k in pen])


def drawn(syl, o):
    """The rhythm in words: each syllable with the beat it starts on (1 2 3 4, & for the 8th between, e and a for the 16ths), bars apart by |."""
    out = []; bar = None
    for i, y in enumerate(syl):
        b = o[i] // 16; p = o[i] % 16; out.append(("| " if bar is not None and b != bar else "") + f"{y['word'].split('/')[y['k']].upper() if y['stress'] == 2 else y['word'].split('/')[y['k']]} {p // 4 + 1}{['', 'e', '&', 'a'][p % 4]}"); bar = b
    return "  ".join(out)


def phrase(syl, o, notes, start, feel, slow=1):
    """One sung line of a score from a candidate. start: the beat where its step 0 falls. slow: the setting it was written in (a beat of its own is that many of the song's)."""
    toks = []; i = 0; N = len(syl)
    while i < N:
        y = syl[i]; g = range(i, i + y["of"]); ln = [(o[j + 1] - o[j]) / 4 for j in g]; rest = 0
        if feel == "chant" and ln[-1] > slow and g[-1] < N - 1: rest = ln[-1] - slow; ln[-1] = slow  # a chant is clipped: a word does not ring across a long gap
        toks.append(f"{y['word']}:{'/'.join(note(notes[j]) for j in g)}:{'/'.join(num(x) for x in ln)}")
        if rest: toks.append(f"_:{num(rest)}")
        i += y["of"]
    return f"@{num(start + o[0] / 4)} " + " ".join(toks)


# ---------------------------------------------------------------- casting: a description in words -> a voice of the own model
CASTQ = """import sys, json
sys.path[:0] = ["research/voice/tools", "tools"]; import own
M = own._models(); ck = M.get("acoustic"); net = ck["net"] if ck else None; out = dict(step=int(ck["step"]) if ck else 0, singers={}, accents=[], styles=[])
import re
for s in (ck["spk"] if ck else []):
    c = (own.voicecard(s) or {}) if re.match(r"([A-Z]{2}|NUS|VS)-", s) and "~" not in s else {}; out["singers"][s] = dict(sex=c.get("sex", ""), range=c.get("range"), hz=c.get("median_hz"), what=dict(getattr(own, "CAST", [])).get(s, ""))
try:
    acc = getattr(net, "acc", None)
    if acc is not None: out["accents"] = [a for i, a in enumerate(own.ACCENTS) if 1 < i < len(acc.weight) and float(acc.weight[i].abs().max()) > 0]
    src = getattr(net, "src", None)
    if src is not None: out["styles"] = [a for i, a in enumerate(own.SRCS) if 0 < i < len(src.weight) and float((src.weight[i] - src.weight[0]).abs().max()) > 0]
except Exception: pass
try:  # accents made by rule (English words said through the sounds of that language's own singers), where the model in use has those sounds and has not learned the accent from people
    if ck and ck.get("rel") and net.cfg.get("nph", own.NPH0) > own.NPH0: out["rules"] = {k: v.get("lang", "") for k, v in getattr(own, "ACCENT_RULES", {}).items() if k not in out["accents"]}
except Exception: pass
print("CAST" + json.dumps(out))"""
RULEAMT = dict(spanish=.6)  # how far an accent by rule goes. Spanish: measured by the training agent on the Spanish soprano and bass (28 Dec): words 85% at 0.6 against 89% plain; at 1 "shake" is heard as "take"
SEXW = dict(woman="woman women female girl lady latina she her diva soprano alto mezzo mujer chica".split(), man="man men male guy boy latino he his him tenor bass baritone hombre dude".split())
LANGW = dict(es="latina latino spanish mexican colombian cuban dominican argentinian hispanic boricua reggaeton spain".split(), it=["italian"], de=["german"], fr=["french"], ko=["korean"], ja=["japanese"], zh=["chinese"], ru=["russian"], en=["english"])
CASTABLE = re.compile(r"([A-Z]{2}|NUS|VS)-[A-Za-z0-9-]+$")  # singers recorded in a studio for research. A voice heard on the listener's records (H-, WET-) is its singer's own and is never cast by a description; nor are invented voices (~, T-)
ACCOF = dict(es="spanish")  # the accent a language's own speakers give English, as the own model names it


def langof(s):
    """The language a studio singer was recorded singing (from the singer's name), or None when they were recorded on vowels and scales only."""
    p = s.split("-")[0].lower(); return p if p in LANGN else "en" if p == "nus" else None

LANGN = dict(es="Spanish", it="Italian", de="German", fr="French", ko="Korean", ja="Japanese", zh="Chinese", ru="Russian", en="English")
ACCW = dict(london="london british uk cockney".split(), american=["american"], southern=["southern"], caribbean="caribbean jamaican".split(), westafrican="african nigerian ghanaian".split())
REGW = dict(low="low deep alto contralto bass baritone".split(), high="high soprano".split())
TONE = [("soft gentle quiet tender sweet", dict(energy=-1, tension=-.8), ""), ("breathy airy whispery whispered whisper sultry sexy intimate", dict(breath=1.5, tension=-.5, tech="breathy"), ""),
        ("belting belt belted powerful strong loud big shouting", dict(tension=1.5, energy=1.5, tech="mix"), ""), ("husky raspy smoky gravelly hoarse", dict(breath=1.2, tension=-.5), "more air and a softer press: the model has no rasp of its own"),
        ("bright sharp", dict(tension=1), ""), ("warm dark mellow smooth", dict(tension=-1), ""), ("falsetto", dict(tech="falsetto"), ""), ("vibrato operatic", dict(vibrato=1.5), ""), ("straight deadpan flat robotic", dict(vibrato=.2), ""),
        ("lively energetic excited hype", dict(energy=1, life=1.3), ""), ("calm lazy relaxed chill", dict(energy=-.5, life=.7), ""), ("young girlish boyish", dict(size=1), "a slightly smaller throat: the model has no age")]
FILL = set("a an and with very who sings singing singer voice vocal vocals in the of is that sounding sounds like kind sort bit little really so but house club accent from no without any plain".split())


def castinfo():
    """What the own model can sing right now, asked from it as a command and remembered until its checkpoints change: its singers with sex, range and what they are, the accents and styles it has learned."""
    import json, subprocess, glob
    own_py(); ck = glob.glob(f"{ROOT}/models/own/ckpt/*"); use = f"{ROOT}/models/own/ckpt/use.json"; stamp = (open(use).read() if os.path.exists(use) else "") + str(max((int(os.path.getmtime(f)) for f in ck if not (os.path.exists(use) and f.endswith(".pt"))), default=0)) + os.environ.get("OWN_ACOUSTIC", "") + os.environ.get("OWN_PITCH", "") + str(int(os.path.getmtime(OWN)))  # a checkpoint named outright for one run is another model; a new own.py may know new accents
    memo = f"{ROOT}/models/steer/cast.json"
    if os.path.exists(memo):
        J = json.load(open(memo))
        if J.get("stamp") == stamp: return J
    py = f"{ROOT}/models/own/.venv/bin/python"; room(); r = subprocess.run(["nice", "-n", "10", py if os.path.exists(py) else sys.executable, "-c", CASTQ], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    got = next((l[4:] for l in r.stdout.splitlines() if l.startswith("CAST")), None)
    if got: J = json.loads(got)
    else:  # own.py was replaced by a version this question does not fit: fall back on what `own.py voices` prints and the singers' cards on disk
        r = subprocess.run(["nice", "-n", "10", py if os.path.exists(py) else sys.executable, OWN, "voices"], cwd=ROOT, capture_output=True, text=True); m = re.search(r"singers learned: ([^|]*)\|.*?step (\d+)", r.stdout)
        if not m: raise ValueError("the own model did not say which singers it has learned (`own.py voices` failed)")
        J = dict(step=int(m[2]), singers={}, accents=[], styles=[])
        for s in [x.strip() for x in m[1].split(",") if x.strip()]:
            f = next((p for p in (f"{ROOT}/models/own/data/feat/{s}/voice.json", f"{ROOT}/models/own/data/featx/{s}/voice.json") if os.path.exists(p)), None); c = json.load(open(f)) if f else {}
            J["singers"][s] = dict(sex=c.get("sex", ""), range=c.get("range"), hz=c.get("median_hz"), what="")
    J["stamp"] = stamp; os.makedirs(os.path.dirname(memo), exist_ok=True); json.dump(J, open(memo, "w")); return J


def cast(who, info=None):
    """A description in words -> the singer, the voice settings for a score, and what was honoured, approximated (and by what) or cannot be done yet. Nothing is swapped silently."""
    info = info or castinfo(); W = re.findall(r"[a-z]+", (who or "").lower()); used = set(); ok = []; near = []; no = []; S = info["singers"]
    def has(vocab):
        hit = [w for w in W if w in vocab]; used.update(hit); return hit
    real = {s: c for s, c in S.items() if CASTABLE.match(s) and c.get("sex") and c.get("range") and c.get("hz")}
    if not real: raise ValueError("the own model has no studio singer with a known sex and range yet")
    sex = next((k for k in ("woman", "man") if has(SEXW[k])), None); lang = next((k for k in LANGW if has(LANGW[k])), None); reg = -1 if has(REGW["low"]) else 1 if has(REGW["high"]) else 0; pool = dict(real); eng = lambda s: langof(s) == "en"
    rules = info.get("rules") or {}; byrule = None; plain = bool(re.search(r"\b(no|without)( an| any)? accent\b|\bplain english\b", (who or "").lower()))
    if sex:
        p = {s: c for s, c in pool.items() if c["sex"] == sex}
        if p: pool = p; ok.append(f"{sex}: the singer is a real {sex}")
        else: no.append(f"{sex}: the model in use (step {info['step']}) has learned no {sex} with a known range; a {next(iter(pool.values()))['sex']} sings instead")
    else: p = {s: c for s, c in pool.items() if c["sex"] == "woman"}; pool = p or pool
    one = next(iter({c["sex"] for c in pool.values()})) if len({c["sex"] for c in pool.values()}) == 1 else None; many = lambda n: f"{n} {'singers' if not one else 'women' if one == 'woman' else 'men'}"; an = lambda w: ("an " if w[0] in "AEIOU" else "a ") + w
    if lang:
        p = {s: c for s, c in pool.items() if langof(s) == lang}; word_ = ", ".join(w for w in W if w in LANGW[lang])
        if p and lang == "en": pool = p; ok.append(f"{word_}: a singer recorded singing English")
        elif p:
            pool = p; a_ = ACCOF.get(lang); heard = a_ in info["accents"]
            if a_ in rules and not heard and not plain: byrule = a_; near.append(f"{word_}: {an(LANGN[lang])} singer's voice, with {an(LANGN[lang])} accent made by rule (accent={a_}:{num(RULEAMT.get(a_, .6))}): the English words are said with the sounds of this singer's own {LANGN[lang]} singing. It is not learned from {LANGN[lang]} speakers singing English; `no accent` in the description leaves it out")
            else: near.append(f"{word_}: no {LANGN[lang]} accent {'(asked)' if plain and a_ in rules else 'yet'}: this is {an(LANGN[lang])} singer's voice singing English" + (f" (the model has begun to hear that accent in its lessons, but nobody has measured it and it is not switched on: add accent={ACCOF[lang]} to the voice line to try it)" if heard else ""))
        else: no.append(f"{word_}: no {LANGN[lang]} {sex or 'singer'} is in the model in use (step {info['step']}), and accents are not trained yet. Nothing {LANGN[lang]} is in this voice")
    hz = lambda s: pool[s]["hz"]; word_ = ", ".join(w for w in W if w in REGW["low"] + REGW["high"])
    if reg:  # low or high: by the singers' own cards, over every language (it is the throat that is asked for); among those within three semitones of the edge, one recorded singing English words
        by = sorted(pool, key=lambda s: (hz(s), s)); edge = by[0] if reg < 0 else by[-1]; close = [s for s in (by if reg < 0 else by[::-1]) if abs(12 * math.log2(hz(s) / hz(edge))) <= 3]
        singer = edge if lang else next((s for s in close if s.startswith("EN-")), None) or next((s for s in close if eng(s)), None) or edge; end = "lowest" if reg < 0 else "highest"
        if len(by) > 1: notes_ = min(reg, 0); ok.append(f"{word_}: {'the ' + end if singer == edge else 'one of the ' + end} of the {many(len(by))} the model knows, usually around {hz(singer):.0f} Hz" + (f" (the very {end} sings around {hz(edge):.0f} Hz but was not recorded singing English words)" if singer != edge else "") + ("; the notes are written under where this singer usually sings" if reg < 0 else "; the notes are written where this singer usually sings (written higher still, this model loses the words)"))
        else: notes_ = reg; near.append(f"{word_}: there is only one such singer, so only the notes are written {'low' if reg < 0 else 'high'} in the range")
    else:  # nothing said about height: the studio singers recorded in English, who say English words best
        notes_ = 0
        if not lang: pool = {s: c for s, c in pool.items() if s.startswith("EN-")} or {s: c for s, c in pool.items() if eng(s)} or pool
        singer = sorted(pool)[0]
    if not lang and not eng(singer): near.append((f"this is {an(LANGN[langof(singer)])} singer's voice singing English" if langof(singer) else "this singer was recorded on vowels and scales only, so the words are said the way the model learned them from others") + ": no accent of its own is in it")
    V = {}; tech = []; CAP = dict(tension=1.5, energy=1.5, breath=2.)  # measured on this model: with tension over 1.5 no word is understood any more
    for vocab, add, how in TONE:
        hit = has(vocab.split())
        if not hit: continue
        for k, v in add.items():
            if k == "tech": tech.append(v)
            elif k in ("vibrato", "life"): V[k] = v
            else:
                want = V.get(k, 0) + v; V[k] = max(-CAP.get(k, 3.), min(CAP.get(k, 3.), want))
                if V[k] != want: near.append(f"{', '.join(hit)} on top of the rest: {k} is held at {num(V[k])} instead of {num(want)}; past that this model's words stop being understood")
        (near if how else ok).append(f"{', '.join(hit)}: " + (how + " (" if how else "") + " ".join(f"{k}={v if isinstance(v, str) else num(v)}" for k, v in add.items()) + (")" if how else ""))
    if byrule: V["accent"] = f"{byrule}:{num(RULEAMT.get(byrule, .6))}"
    if reg > 0 and V.get("tension", 0) > .5:  # measured 28 Dec: the highest soprano at tension 1 kept 0, 71, 0% of her words, 89 and 67% without it
        moved = [x for x in ok if re.search(r"tension=(?!-)", x)]; ok[:] = [x for x in ok if x not in moved]
        near.append(f"{'; '.join(moved) or 'pressed'}, but on a high voice tension is held at 0.5 instead of {num(V['tension'])}: with more, this model's high notes lose their words"); V["tension"] = .5
    for a, vocab in ACCW.items():
        hit = has(vocab)
        if hit and a in info["accents"]: V["accent"] = a; near.append(f"{', '.join(hit)}: the model has begun to hear the {a} accent in its lessons; it is switched on (accent={a}), but nobody has measured how well it speaks it")
        elif hit: no.append(f"{', '.join(hit)}: accents are not trained yet, so nothing of that accent is in this voice")
    if has(["house", "club"]) and "house" in info["styles"]: V["style"] = "house"; ok.append("house: the model's house style")
    left = [w for w in W if w not in used and w not in FILL]
    if left: no.append(f"not understood, so not used: {', '.join(left)}")
    c = pool[singer]; text = f"mix={singer}:1" + "".join(f" {k}={v if isinstance(v, str) else num(v)}" for k, v in V.items()) + (f" tech={'+'.join(dict.fromkeys(tech))}" if tech else "")
    return dict(singer=singer, sex=c["sex"], asked=sex, reg=reg, notes=notes_, range=c["range"], hz=c.get("hz"), what=S[singer].get("what") or (f"a {c['sex']}: a studio singer recorded on vowels and scales" if singer.startswith("VS-") else f"a real {c['sex']}"), voice=text, ok=ok, near=near, no=no, step=info["step"])


def say(text, who="", song_path=None, bar=None, bpm=None, key=None, bars=None, feel=None, seed=1, takes=1, do_sing=False, out=None, once=False, rules=False, engine="neural", voice=None):
    """Words in, a line a singer can sing out: a score in the studio's format with a rhythm on the grid, notes in the key, a voice cast from a description, the line answered by a varied
    repeat. engine: neural (the DiffSinger voices the listener rated 4; the default) or own (the studio's model). With do_sing that singer sings it and it is checked. Returns the numbers."""
    import numpy as np
    G = song(song_path) if song_path else None; bpm = float(G["bpm"] if G else bpm or 128); key = G["key"] if G else key or "A minor"; who_ = cast(who) if engine == "own" else ncast(who, voice); C = chords(G) if G else None; b0 = home(G, bar)[0] if G else 1
    R = lines(text, bpm, key, bars, feel, seed, tuple(who_["range"]), who_["notes"], C, (b0 - 1) * 16, once=once, usual=69 + 12 * math.log2(who_["hz"] / 440) if who_["hz"] else None, rules=rules, around=who_.get("around", who_["reg"] > 0 and not who_["notes"]), Ld=chords(G, True) if G else None, top=who_.get("top")); syl, cands, L = R["syl"], R["cands"][:max(1, int(takes))], 16 * R["bars"]
    name = re.sub(r"[^a-z0-9]+", "_", " ".join(re.findall(r"[A-Za-z']+", text)[:4]).lower()).strip("_")[:28] or "line"; out = out or f"{ROOT}/songs/{name}.txt"; out = out if out.endswith(".txt") else f"{ROOT}/songs/{out}.txt"; st = setname(out)
    print(f"\"{text}\": {len(syl)} syllables as a {R['feel'] if R['feel'] == 'chant' else 'sung line'} over {R['bars']} bar{'s' * (R['bars'] != 1)} at {num(bpm)} BPM in {key}" + ("" if once else f", answered by a varied repeat ({2 * R['bars']} bars in all)") + (f"; made for bar {b0} of {rel(song_path)}" if G else ""))
    print(f"voice   {who_['what']} ({who_['singer']}), who sings {note(round(who_['range'][0]))} to {note(round(who_['range'][1]))}; the line sits around {note(R['home'])}, {R['homeis']}")
    for head, rows in (("honoured", who_["ok"]), ("approximated", who_["near"])):
        for r in rows: print(f"  {head:<13}{r}")
    for r in who_["no"]: print(f"! cannot yet    {r}")
    if not who: print("  no description was given: " + ("the first English woman the model has learned sings" if engine == "own" else f"{who_['singer']} sings"))
    print(f"ranked  by a score out of 100: stress on strong or pushed places, every syllable long enough for its sounds, shape (held end, breath, start on the bar), tune" + (f". Half of stress is where the singers on the listener's records start stressed and weak syllables, and tunes are rated on their scale steps and moves too ({R['table']['read']} clips studied {R['table']['made']})" if R["learned"] else "; rules only" + (" (asked)" if rules else ", the listener's records are not studied yet")))
    head = [f"written by tools/steer.py say for the words: {text}", f"voice asked for: {who or 'none'}. Sung by {who_['singer']} of {'the own model' if engine == 'own' else 'the neural singer (tools/neural.py)'}. Rhythm and notes were written by rule" + (" and the listener's records" if R["learned"] else "") + f", {R['feel']}, seed {seed}",
            "beat 4 is the first beat of the line, so the file starts one bar before it: place it one bar early"]
    body = [f"bpm {num(bpm)}", f"key {key}", f"voice who {who_['voice']}" if engine == "own" else f"# neural who = {who_['voice']}"]; short = []
    for k, c in enumerate(cands):
        nm = "line" if k == 0 else f"line{k + 1}"; o = c["steps"]; ln = [(o[i + 1] - o[i]) * 15 / bpm for i in range(len(syl))]; ns = c["notes"] + (c["answer"] or [])
        print(f"{k + 1}. {nm}: {c['score']} of 100 ({', '.join(f'{a} {b}' for a, b in c['parts'].items())})\n   rhythm  {drawn(syl, o)}   (the last one held {num((o[-1] - o[-2]) / 4)} beat{'s' * (o[-1] - o[-2] != 4)})\n   tune    {c['shape']}: {SHAPES[c['shape']]}\n   notes   {' '.join(note(m) for m in c['notes'])}" + ("" if once else f"\n   answer  {' '.join(note(m) for m in c['answer'])}") + f"\n   range   {note(min(ns))} to {note(max(ns))}, {max(ns) - min(ns)} semitones")
        for i, y in enumerate(syl):
            need = .09 + sum(CDUR[x] for x in y["co"]) + (sum(CDUR[x] + LATE.get(x, 0) for x in syl[i + 1]["on"]) if i + 1 < len(syl) else 0)
            if ln[i] < need - .005 and k == 0: short.append(f"'{y['word'].split('/')[y['k']]}' gets {ln[i] * 1000:.0f} ms where its sounds want {need * 1000:.0f} ms")
        body += [f"sound {nm}", f"take body=who seed={int(seed) + k}", phrase(syl, o, c["notes"], 4, R["feel"], R["slow"])] + ([] if once else [phrase(syl, o, c["answer"], 4 + L / 4, R["feel"], R["slow"])])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); open(out, "w").write("\n".join([f"# {h}" for h in head] + body) + "\n")
    if G and (G["swing"] != 50 or any(G["groove"])):  # the song's swing and groove, as its drums play them
        tmp = out[:-4] + "_straight.txt"; os.replace(out, tmp); fit(tmp, song_path, out=out); os.remove(tmp)
    else: print(f"wrote   {rel(out)}  (sings into sounds/{st}/)")
    for s in short: print(f"! tight: {s}; the singer will hurry it")
    tb = habits(fresh=False); res = dict(path=out, set=st, cast=who_, cands=cands, feel=R["feel"], syl=syl, near=[near_records(syl, c["steps"], tb) for c in cands] if tb else None)
    if not do_sing:
        print(f"next    steer.py say ... --sing, or: python {rel(OWN) + ' write ' + rel(out) + ' --out ' + st if engine == 'own' else 'tools/neural.py write ' + rel(out)}; steer.py lock {rel(out)}{' --engine own' if engine == 'own' else ''}" + (f"; steer.py place {rel(out)[:-4]}_lock.txt {rel(song_path)} --bar {max(1, b0 - 1)} --write NAME --short" if G else "")); return res
    sing(engine, out); import soundfile as sf, warnings
    warnings.filterwarnings("ignore"); import pyworld
    from scipy.signal import resample_poly
    bad = check(out, st, None, song_path); res["takes"] = {}
    for nm, got in check.last.items():
        x, sr = sf.read(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav", dtype="float32"); x = x.mean(1) if x.ndim > 1 else x; y = resample_poly(x, 160, 441).astype("f8"); f0, t = pyworld.dio(y, 16000, f0_floor=70, f0_ceil=1100, frame_period=10); f0 = pyworld.stonemask(y, f0, t, 16000); v = f0[f0 > 0]
        hz = float(np.median(v)) if len(v) > 20 else 0.; m = 69 + 12 * math.log2(hz / 440) if hz else 0.; lo, hi = who_["range"]; c_ = cands[0 if nm == "line" else int(nm[4:]) - 1]; ns = c_["notes"] + (c_["answer"] or [])
        T = got["timing"]; cs = got["cents"]; fin = np.isfinite(cs); inside = lo - .5 <= min(ns) and max(ns) <= hi + .5; span = dict(woman=(165, 1047), man=(82, 523))[who_["sex"]]
        res["takes"][nm] = dict(words=got["words"], heard=got["heard"], cents=float(np.median(np.abs(cs[fin]))) if fin.any() else None, within=int((np.abs(cs[fin]) <= 30).sum()), notes=len(cs), mean=T["mean"] if T else None, miss=T["miss"] if T else None, timed=T["n"] if T else 0, of=T["of"] if T else 0, hz=hz, inside=inside)
        print(f"result  {nm}: words {got['words']:.0%}" + (f" | notes {np.median(np.abs(cs[fin])):.0f} cents off typically, {int((np.abs(cs[fin]) <= 30).sum())} of {len(cs)} within 30" if fin.any() else " | no pitch heard") + (f" | vowels {T['mean']:+.0f} ms from the beat, mean miss {T['miss']:.0f} ms, {T['n']} of {T['of']} timed" if T else " | no vowel timed")
              + f" | written {note(min(ns))} to {note(max(ns))}, {'inside' if inside else 'OUTSIDE'} the singer's {note(round(lo))} to {note(round(hi))}"
              + f" | sung at {hz:.0f} Hz ({note(round(m)) if hz else '?'}) by a {who_['sex']}" + (f", {'as asked' if who_['asked'] == who_['sex'] else 'NOT the ' + who_['asked'] + ' asked for'}" if who_["asked"] else "") + f"; {'women' if who_['sex'] == 'woman' else 'men'} sing {span[0]} to {span[1]} Hz" + (f"; {'low' if who_['reg'] < 0 else 'high'} was asked: the take sits {'below' if hz < (who_['hz'] or hz) else 'above'} this singer's usual {who_['hz']:.0f} Hz" if who_["reg"] and who_["hz"] and abs(12 * math.log2(hz / who_["hz"])) >= 1 else f"; {'low' if who_['reg'] < 0 else 'high'} was asked: the take sits where this singer usually sings ({who_['hz']:.0f} Hz)" if who_["reg"] and who_["hz"] else ""))
    good = {nm: v for nm, v in res["takes"].items() if v["words"] is not None and v["words"] >= .7}; rank = lambda v: .5 * v["words"] + .3 * v["within"] / max(1, v["notes"]) + .2 * (1 - min(v["miss"] if v["miss"] is not None else 30., 30.) / 30) * v["timed"] / max(1, v["of"])
    for nm, v in res["takes"].items():
        if nm not in good: print(f"! {nm}: under 70% of the words are understood: not a take to play to anyone")
    if good:
        b = max(good, key=lambda nm: rank(good[nm])); v = good[b]; res["best"] = b
        print(f"best    {b}: sounds/{st}/{b}-v1-1.wav (words {v['words']:.0%}, {v['within']} of {v['notes']} notes within 30 cents" + (f", mean miss {v['miss']:.0f} ms" if v["miss"] is not None else "") + f"; chosen among {len(good)} by words 50%, notes 30%, timing 20%)")
    else: res["best"] = None; print("! no take keeps 70% of the words: sing it again with --seed 2, or ask for a plainer voice (soft, breathy and belting cost words on this model)")
    print("could not honour: " + ("; ".join([*who_["no"], *[n.split(":")[0] + " (approximated)" for n in who_["near"]], *([f"{bad} thing{'s' * (bad != 1)} in the take marked ! above"] if bad else [])]) or "nothing: all that was asked is in the take")); return res


def study(path=None, quiet=False):
    """Learn how the listener's own records place sung syllables, as counts only: where in the beat and the bar they start, how far apart, how far from the grid, which scale steps and
    moves between notes they use against each track's key, how phrases run, repeat and answer. No line of any record is kept, and no word: a singer's melody and words are theirs.
    Every clip counts by how sure it is: not at all when its sounds fit its words too loosely (`match` under 2); half when its labels come from an aligner under its bar; half to double
    by how sure the aligner was of this clip against the middle clip (`sure`); its notes against the key by how sure the key is (`key_sure`); nothing on the grid from a clip whose tempo is unsure; nothing on where in the beat
    syllables start unless the clip's own syllables sit clearly on a 16th grid (a 1 in 20 chance by accident), and then that clip's own lean is taken out first; nothing on bar position
    from a clip whose bar line is unsure. Safe to run again as the file grows; appends one line to research/voice/LOG.md each time."""
    import json, numpy as np, time
    path = path or LABELS
    if not os.path.exists(path) or not os.path.getsize(path): raise ValueError(f"no labels yet in {rel(path)}: the data agent writes one line per separated clip there")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import phones
    phones.say("the"); D = phones._d; R = []; nlines = 0; cnt = dict(grid=0, bar=0, notes=0, moves=0, repeats=0); loose = 0
    for raw in open(path):
        nlines += bool(raw.strip())
        try: J = json.loads(raw); good = float(J["bpm"]) > 0 and len(J["syllables"]) >= 2 and all(len(s) >= 4 and float(s[1]) >= float(s[0]) for s in J["syllables"]); fit = float(J["match"]) if J.get("match") is not None else None
        except Exception: continue  # a line still being written, or one this study cannot read
        if good and fit is not None and fit < MATCHBAR: loose += 1  # its sounds fit its words too loosely: the words may be another line's
        elif good: R.append(J)
    if not R: raise ValueError(f"{rel(path)} holds no clip with a tempo and syllables")
    sure_ = sorted(float(J["sure"]) for J in R if isinstance(J.get("sure"), (int, float)) and J["sure"] > 0); med = sure_[len(sure_) // 2] if sure_ else None; back = [0, 0]; byid = {J.get("id"): J for J in R if J.get("id")}
    for J in R:  # a line that comes back later in its track (the data agent names the earlier clip): does it come back on the same notes?
        A = byid.get(J.get("repeats")) if J.get("repeats") else None
        if not A: continue
        a_ = [int(round(s[3])) for s in A["syllables"] if s[3]]; b_ = [int(round(s[3])) for s in J["syllables"] if s[3]]
        if min(len(a_), len(b_)) < 3: continue
        Lc = [[0] * (len(b_) + 1) for _ in range(len(a_) + 1)]
        for i, u_ in enumerate(a_):
            for j, v_ in enumerate(b_): Lc[i + 1][j + 1] = Lc[i][j] + 1 if u_ == v_ else max(Lc[i][j + 1], Lc[i + 1][j])
        back[1] += 1; back[0] += 2 * Lc[-1][-1] / (len(a_) + len(b_)) >= .8
    beat4 = np.zeros(4); pos = np.zeros(16); ioi = {}; st4 = dict(strong=np.zeros(4), weak=np.zeros(4)); steps = dict(minor=np.zeros(12), major=np.zeros(12)); leaps = {}; cont = dict(fall=0., rise=0., level=0.); rep = dict(same=0., part=0., new=0.)
    same_notes = [0., 0.]; psyl = []; pbeats = []; secs = 0.; nT = nB = nG = 0; Z = []; cnt.update(space=0); start16 = np.zeros(16); last16 = np.zeros(16); ioi_s = dict(strong={}, weak={}); fill = []; cnt.update(starts=0)
    for J in R:
        S = J["syllables"]; bpm = float(J["bpm"]); sp = 15 / bpm; t0 = float(J.get("first_bar") or 0); w = (1. if J.get("labels_ok") else .5) * (min(2., max(.5, float(J["sure"]) / med)) if med and isinstance(J.get("sure"), (int, float)) else 1.); T_ = J.get("tempo_sure", "high") == "high"
        wk = w * (min(1., max(0., float(J["key_sure"]))) if isinstance(J.get("key_sure"), (int, float)) else .7)  # a note against the key also counts by how sure the key is
        secs += float(S[-1][1]) - float(S[0][0]); words = [re.sub(r"[^a-z']", "", str(x).lower()) for x in (J.get("words") or [])]; k, md = tonic(J["key"]) if J.get("key") else (None, None)
        p = np.array([(float(s[0]) - t0) / sp for s in S]); z = np.exp(2j * np.pi * (p - np.round(p))).mean(); G_ = bool(T_ and len(S) * abs(z) ** 2 > 3); lean = float(np.angle(z) / (2 * np.pi)) if G_ else 0.  # does this clip sit on a grid at all?
        B_ = G_ and J.get("bar_sure", "high") == "high"; nT += T_; nG += G_; nB += B_; q = [int(round(x - lean)) for x in p]; wi = [s[4] if len(s) > 4 and s[4] is not None and s[4] < len(words) else None for s in S]; stress = [None] * len(S); i = 0
        while i < len(S):  # is each syllable a stressed or a weak one? from its word, as the dictionary stresses it
            j = i + 1
            while j < len(S) and wi[i] is not None and wi[j] == wi[i]: j += 1
            pat = [int(x[-1]) for x in D[words[wi[i]]][0] if x[-1].isdigit()] if wi[i] is not None and words[wi[i]] in D else []
            if len(pat) == j - i:
                for a in range(i, j): stress[a] = "weak" if (len(pat) == 1 and words[wi[i]] in WEAK) or (len(pat) > 1 and pat[a - i] == 0) else "strong"
            i = j
        cuts = [0] + [i for i in range(1, len(S)) if float(S[i][0]) - float(S[i - 1][1]) > 60 / bpm] + [len(S)]; prevw = prevn = None
        for a, b in zip(cuts, cuts[1:]):  # phrases: runs of syllables with less than a beat of silence inside
            if b - a < 3: continue
            if B_: start16[q[a] % 16] += w; last16[q[b - 1] % 16] += w; cnt["starts"] += 1
            m = [S[i][3] for i in range(a, b) if S[i][3]]; wl = [words[wi[i]] for i in range(a, b) if wi[i] is not None and (i == a or wi[i] != wi[i - 1])]; psyl.append(b - a); pbeats.append((float(S[b - 1][1]) - float(S[a][0])) * bpm / 60)
            if len(m) >= 3: cont["fall" if m[-1] - m[0] <= -2 else "rise" if m[-1] - m[0] >= 2 else "level"] += w
            if prevw and wl:
                kind = "same" if wl == prevw else "part" if len(set(wl) & set(prevw)) / len(set(wl) | set(prevw)) >= .5 else "new"; rep[kind] += w
                if kind != "new" and prevn and m: cnt["repeats"] += 1; same_notes[1] += w; same_notes[0] += w * (len(m) == len(prevn) and sum(x == y for x, y in zip(m, prevn)) >= .8 * len(m))
            prevw, prevn = wl, m
        for i, s in enumerate(S):
            near_ = i and float(s[0]) - float(S[i - 1][1]) <= 60 / bpm
            if G_:
                beat4[q[i] % 4] += w; cnt["grid"] += 1
                if stress[i]: st4[stress[i]][q[i] % 4] += w
            if T_:
                if near_:
                    x = min(8, max(1, q[i] - q[i - 1])); ioi[x] = ioi.get(x, 0) + w; cnt["space"] += 1
                    if stress[i - 1]: ioi_s[stress[i - 1]][x] = ioi_s[stress[i - 1]].get(x, 0) + w
            if near_ and float(s[0]) - float(S[i - 1][0]) > .03: fill.append(min(1., (float(S[i - 1][1]) - float(S[i - 1][0])) / (float(s[0]) - float(S[i - 1][0]))))
            if B_: pos[q[i] % 16] += w; cnt["bar"] += 1
            if s[3] and k is not None: steps[md][int(round(s[3] - k)) % 12] += wk; cnt["notes"] += 1
            if near_ and s[3] and S[i - 1][3]: cnt["moves"] += 1; x = int(max(-12, min(12, round(s[3] - S[i - 1][3])))); leaps[x] = leaps.get(x, 0) + w
        if G_: Z.append(lean * sp * 1000)
    norm = lambda v: [round(float(x), 4) for x in np.asarray(v) / max(1e-9, float(np.sum(v)))]; share = lambda d: {str(k): round(v / max(1e-9, sum(d.values())), 4) for k, v in sorted(d.items())}; feel = None
    ok_ = sum(bool(J.get("labels_ok")) for J in R)
    if len(Z) >= 10:  # how far from the 16th grid the vowels open: each clear clip's own lean, the middle clip and the middle half of the clips
        lo_, mid_, hi_ = np.percentile(Z, [25, 50, 75]); feel = dict(ms=round(float(mid_), 1), lo=round(float(lo_), 1), hi=round(float(hi_), 1), clips=len(Z), sure=bool(hi_ - lo_ < 20 and ok_ >= .5 * len(R)))
    T = dict(version=3, read=len(R), lines=nlines, counted=cnt, made=time.strftime("%m-%d %H:%M"), minutes=round(secs / 60, 1), used=dict(all=len(R), tempo=int(nT), grid=int(nG), bar=int(nB), labels_ok=ok_, loose=loose, weighed=bool(med)), beat4=norm(beat4) if beat4.sum() else [.25] * 4,
             pos=norm(pos) if pos.sum() else None, ioi=share(ioi) if ioi else {"2": 1.}, stress4={k: norm(v) for k, v in st4.items()} if min(v.sum() for v in st4.values()) >= 50 else None,
             steps={m_: norm(v) if v.sum() else [1 / 12] * 12 for m_, v in steps.items()}, leaps=share(leaps) if leaps else {"0": 1.}, contour={k: round(v / max(1e-9, sum(cont.values())), 3) for k, v in cont.items()},
             repeat=dict({k: round(v / max(1e-9, sum(rep.values())), 3) for k, v in rep.items()}, same_notes=round(same_notes[0] / same_notes[1], 3) if same_notes[1] else 0., counted=len(psyl), pairs=cnt["repeats"], back=dict(pairs=int(back[1]), same_notes=round(back[0] / back[1], 3) if back[1] else 0.)),
             start16=norm(start16) if cnt["starts"] >= 100 else None, last16=norm(last16) if cnt["starts"] >= 100 else None, ioi_stress={k: share(v) for k, v in ioi_s.items()} if min(sum(v.values()) for v in ioi_s.values()) >= 100 else None,
             fill=round(float(np.median(fill)), 2) if fill else None, phrase_syllables=float(np.median(psyl)) if psyl else None, phrase_beats=round(float(np.median(pbeats)), 1) if pbeats else None, feel=feel)
    os.makedirs(os.path.dirname(HABITS), exist_ok=True); json.dump(T, open(HABITS, "w")); u = T["used"]; b4 = T["beat4"]; lp = T["leaps"]; g = lambda *ks: sum(lp.get(str(k), 0) for k in ks); top = lambda v: ", ".join(f"+{i} ({v[i]:.0%})" for i in sorted(range(12), key=lambda i: -v[i])[:5])
    said = [f"studied {u['all']} clips, about {T['minutes']:.0f} minutes of singing: counts only, kept in {rel(HABITS)}" + (f" ({loose} left out because their sounds fit their words too loosely" + (f", {nlines - len(R) - loose} more could not be used: no tempo, under 2 syllables, or unreadable)" if nlines - len(R) - loose else ")") if loose else f" ({nlines - len(R)} line{'s' * (nlines - len(R) != 1)} of the file could not be used: no tempo, under 2 syllables, or unreadable)" if nlines > len(R) else ""),
            f"  rests on  tempo sure in {u['tempo']} of {u['all']} clips (spacing uses those: {cnt['space']:,} pairs of syllables); {u['grid']} of them sit clearly on their own 16th grid ({cnt['grid']:,} syllables: where in the beat uses only those); bar line also sure in {u['bar']} ({cnt['bar']:,} syllables: where in the bar uses only those); notes against the key use all {u['all']} ({cnt['notes']:,} notes, {cnt['moves']:,} moves); labels that passed the aligner's bar: {u['labels_ok']} clips (the others count half)" + ("; each clip also counts by how sure the aligner was of it (half to double, against the middle clip), and its notes by how sure its key is" if med else ""),
            f"  starts    on the beat {b4[0]:.0%}, on the 8th between {b4[2]:.0%}, on the 16ths {b4[1] + b4[3]:.0%}" + (f"; stressed syllables on the beat {T['stress4']['strong'][0]:.0%}, weak ones {T['stress4']['weak'][0]:.0%}" if T["stress4"] else "") + (f"; beats 1 to 4 of the bar take {', '.join(f'{sum(T['pos'][4 * i:4 * i + 4]):.0%}' for i in range(4))}" if T["pos"] else ""),
            "  spacing   " + ", ".join(f"{k} 16th{'s' * (k != '1')} {v:.0%}" for k, v in sorted(T["ioi"].items(), key=lambda kv: -kv[1])[:5]) + (f"; the next syllable comes a 16th after a stressed one {T['ioi_stress']['strong'].get('1', 0):.0%} of the time, after a weak one {T['ioi_stress']['weak'].get('1', 0):.0%}" if T["ioi_stress"] else "")
            + (f"; a syllable sounds for {T['fill']:.0%} of the space to the next one in the middle case" if T["fill"] else ""),
            f"  moves     same note {g(0):.0%}, a semitone or a tone {g(-2, -1, 1, 2):.0%}, a third {g(-4, -3, 3, 4):.0%}, wider {1 - g(*range(-4, 5)):.0%}",
            f"  notes     semitones above the key note, most used: minor keys {top(T['steps']['minor'])}; major keys {top(T['steps']['major'])}",
            (f"  phrases   {T['phrase_syllables']:.0f} syllables over {T['phrase_beats']} beats in the middle case; they end lower than they start {T['contour']['fall']:.0%}, higher {T['contour']['rise']:.0%}, level {T['contour']['level']:.0%}"
             + (f"; of {cnt['starts']} with a sure bar line, {T['start16'][0]:.0%} start on beat 1, {sum(T['start16'][4::4]):.0%} on beat 2, 3 or 4, {sum(T['start16'][2::4]):.0%} on an 8th between, {sum(T['start16'][1::2]):.0%} on a 16th (by chance 6, 19, 25, 50%)" if T["start16"] else "")) if psyl else "  phrases   none long enough to count",
            f"  repeats   of {T['repeat']['counted']} phrases: the next one has the same words {T['repeat']['same']:.0%}, half or more of them {T['repeat']['part']:.0%}, new words {T['repeat']['new']:.0%}; a repeated line keeps its notes {T['repeat']['same_notes']:.0%} of the time ({cnt['repeats']} repeated lines" + ("" if cnt["repeats"] >= 30 else ": too few to use") + ")" + (f"; a line that comes back later in its track comes back on the same notes {T['repeat']['back']['same_notes']:.0%} of the time ({back[1]} such lines)" if back[1] >= 10 else ""),
            (f"  feel      in the {feel['clips']} clips that sit clearly on their grid, vowels open {abs(feel['ms']):.0f} ms {'behind' if feel['ms'] > 0 else 'ahead of'} the 16th in the middle clip, and anywhere from {feel['lo']:+.0f} to {feel['hi']:+.0f} ms in the middle half of them"
             + ("" if feel["sure"] else ": not used. " + ("The clips do not agree on one feel" if feel["hi"] - feel["lo"] >= 20 else "") + ("; and m" if feel["hi"] - feel["lo"] >= 20 and ok_ < .5 * len(R) else "M" if ok_ < .5 * len(R) else "") + ("ost labels come from an aligner that did not pass its own test, which can mark every vowel a little late or early" if ok_ < .5 * len(R) else ""))) if feel else "  feel      too few clips sit clearly on a grid to say"]
    print(said[0] if quiet else "\n".join(said))
    open(f"{ROOT}/research/voice/LOG.md", "a").write(f"- {T['made']} [steering] Studied the listener's records for the line writer (steer.py study): {u['all']} clips read, about {T['minutes']:.0f} minutes; counts only, no words and no melodies kept. " + " ".join((lambda s: s[0].upper() + s[1:] + ".")(re.sub(" +", " ", s.strip())) for s in said[1:]) + "\n")
    return T


# ---------------------------------------------------------------- a sung line inside a song
# A song holds a sung line as one statement:  sing NAME voice=VOICE [as=SINGER] [lang=es] [accent=london] [controls] | @BEAT word:NOTE:BEATS ... @BEAT ...
# NAME is played like a recording, by a vox track through a pattern. Beat 0 is the step where the pattern puts NAME; beats are plain musical beats, and the song's swing and groove are
# applied when the line is sung. Before a render, `sung` makes build/SONG/vox/NAME.wav for each statement and sings again only what changed.
SUNGV = "4"  # raise it when the same statement would come out sounding different, and raise SUNG in the `nightingale` command file with it: that file decides, without starting Python, whether a render has anything to sing
BARLEAD = 4  # beats of the sung file before beat 0: room for the breath and the consonants that open the line (the renderer plays them early)
NVOICES = dict(azure=("woman", 50, 83, 64, 67), leona=("woman", 54, 71, 64, 67), tiger=("man", 46, 65, 57, 62), triton=("man", 46, 67, 57, 62), canary=("man", 45, 65, 55, 62), apollo=("man", 46, 63, 52, 59), chiaki=("woman", 62, 74, 67, 72))
# sex, lowest and highest comfortable note, the note a line sits best around, and the top of a hook unless high is asked for. From `neural.py range` (the same line sung at every height, then
# measured): azure reads best from D4 to G4 under A4, tiger 98 to 100 of 100 from E3 to D#4, triton 100 from D3 to D#4, apollo 97 to 100 from C3 to A3. A woman's hook stays under A4.
RATED = dict(azure="azure", leona="leona", tiger="tiger", triton="triton/triton_tempest", apollo="apollo/apollo-hard", chiaki="chiaki")  # the voices the person rated 4, each in the colour he heard. Any other installed voice sings with a `!` (canary's one rated take is a 3: it is used only when named, and says so)
DEEP = "deep baritone bass".split()  # asked of a man: apollo, a baritone
# chiaki: a singer of several languages, high by measure (the same five notes sung at every height were understood from D4 to F5 and not below) and rated 4 on a hook that ran E4 to C5
# ("hold me close"); a man's low line sung by it was rated 1. So its lines are written from E4 to C5, where its 4 sat. The person heard its accent in English:
FOREIGN = dict(chiaki=("en",))  # voice -> the languages it sings with an accent the person heard: there it sings only when named (--voice), never by a description alone
# A sung line has a language (lang=es on the statement; English when absent). A voice sings a language only with its own sounds of it: the dictionary its makers ship
# (models/svs/voices/NAME/.../dsdict-LANG.yaml), which the singer (tools/neural.py) reads. A voice without one refuses. Who is asked for when no voice of that sex has the language,
# or when the read-back chose so (research/voice/notes/spanish.md): the performer, and the real singer the line is re-recorded as. A re-recording copies the performance's
# pronunciation, and the words were measured after it.
VIA = dict(es=dict(woman=("tiger", "f1")))


def speaks(v, lang):
    """Whether a neural voice has its own sounds of a language (English: every voice)."""
    import glob
    return lang == "en" or bool(glob.glob(f"{ROOT}/models/svs/voices/{v.partition('/')[0]}/**/dsdict-{lang}.yaml", recursive=True))


def tongue(lang):
    """tools/phones.py's entry for a language other than English (its name, its rules), or one plain line that says which languages there are."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import phones
    return phones.tongue(lang)


def accentof(name):
    """tools/phones.py's entry for an accent as a line names it (london, london-light, london-full), or one plain line that says which accents there are. An accent is other sounds
    for the same English words (accent=london on the statement): one table per accent in phones.ACCENT, and the singer chooses the sounds from those the voice has."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import phones
    return phones.accent(name)[0]
NCTL = "gender breath tension energy voicing speed expr tune near vib air life rate push tight key keep steps depth pitch".split()  # the neural singer's controls a line may set; tools/neural.py says what each does
NTONE = [("soft gentle quiet tender sweet", dict(tension=-.4, breath=2), ""), ("breathy airy whispery whispered whisper sultry sexy intimate", dict(breath=5, tension=-.4), ""),
         ("belting belt belted powerful strong loud big shouting", dict(tension=.5), ""), ("husky raspy smoky gravelly hoarse", dict(breath=3, tension=-.3), "more air and a softer press: this singer has no rasp of its own"),
         ("bright sharp young girlish boyish", dict(gender=-.3), "a smaller, brighter throat"), ("warm dark mellow smooth", dict(gender=.3), "a larger, darker throat"),
         ("vibrato operatic", dict(vib=1.5), ""), ("straight deadpan flat", dict(vib=.3, life=.5), ""), ("lively energetic excited hype", dict(life=1.3), ""), ("calm lazy relaxed chill", dict(life=.7), "")]  # air and press as tools/neural.py sets them for its airy and belted characters; no installed voice has a loudness control
REVOICE = dict(f1="a woman", f3="a woman", m1="a man", m3="a man")  # real singers a line can be re-recorded as (as=NAME): trained singers of VocalSet, from the sung clip in singers/NAME.wav. The person rated the re-recording 5 with f1 and m1, 4 with f3 and m3
ROBOT = .3  # feel=robot on a line: this much of the singer's own pitch style is kept (expr). It is an effect, never the default: every line sung this way by default was heard as
# "super robotic" and "autotuned" (rated 2 and 3; "daft punk style hell yea" on the man). Measured on those takes: the pitch stays within 10 cents of the note for 61 to 79% of
# each held note (takes rated 4 and 5: 24 to 54%), notes sit 0.7 cents from the tempered pitch (4s and 5s: 7 to 19), and every slide between notes is over in 30 ms (4s and 5s:
# a third to two thirds of them). Every take rated 4 or 5 was sung in the singer's own pitch style, which is what a line gets
TUNE = "vowel"  # the tuning a line gets unless it says tune=. vowel: the singer's own intonation, and a note that arrives more than `near` cents (35 unless the line says near=) from its
# written pitch is moved onto it whole by a smooth shift, with the slide, the drift and the vibrato left as sung (tools/neural.py, engine/sing.c; research/voice/notes/fast.md). The
# singer's owner measured 124 notes (his sentence and the hook; azure, tiger, triton, apollo): with no tuning no note arrives more than 24 cents off; at 0.2, the default before this
# one, eight arrive beyond 50 ('shake' and 'left' 64 to 71 sharp on the woman); at 1, 32 do. A number 0-1 here is the older way (how far the middle of each whole note is pulled onto
# the score). ONE SETTING TO FLIP: if the person rates the two takes sung at 0.2 over the two with no correction, this goes back to .2 and nothing else changes
LATE_MS, SPREAD_MS = 30, 35  # a sung line whose vowels open further from the beat than this on average, or more scattered, gets a `!`. Lines sung so far measure -18 to -3 ms and 11 to 21; the
# person has not called a sung line off the beat yet, so this is a warning and not a proven limit (the gate has no beat check: this is the one)
OFFCENTS = 50.  # a JUDGED note (`judged`: sung through for JUDGE_S or more) that ARRIVES further than this from its written pitch gets a `!`. The shorter notes are counted and get none: on both hooks rated 5 one or two of them read 74 to 192 cents off
CHAIN = "lead tone=auto,air:8"  # the vocal chain every sung line goes through unless it says dry=1 or chain=NAME: the booth's `lead` (rumble out, de-ess, level, tone toward a finished lead, a little
# warmth, a plate and a quarter-note delay under the voice: the chain of the chanted hook he rated 4 in the house drop) with 8 dB of air from 10 kHz, because the singer's own top measures
# 12 dB under a released lead's (-31 dB of the voice above 8 kHz, against -17 to -19)
PRES = (-11.5, -12.)  # a voice whose 2-8 kHz is more than the first number (dB of its whole) after the chain is cut there to the second: released leads have -11 (-14.4 to -6.9), and the two
# takes rated 2 for sounding cheaper than the track poked 5 and 7 dB over the band there (a re-recorded voice measured -8.2 where the singer's own has -12)
CHAINS = "lead"  # the chain of a chanted line: the booth's lead as it is, which is how the spoken hook rated 4 was made (a speech model's voice has the top a singer's lacks)
CHAINV = "1"  # raise it when tools/booth.py would make the same chain sound different: everything kept in build/chained is then made again
ASIN = .5  # how far past the range a real singer sings in the clip a line written for them may go, in semitones: the hook rated 5 as m1 touched 0.24 over it, the line heard as "cracking" ran 2.2 over
NEXTTO = dict(f1="f3", f3="f1", m1="m3", m3="m1")  # the other real singer of the same sex: suggested when a line does not fit one, and the last remedy when a re-recording fails
STEADY = 5.  # a neural voice sings steadily from this many semitones under its usual pitch up to a semitone under the top of its range (the hooks rated 4 and 5 lie inside that); a line written
# lower or higher for a real singer is performed there, moved by whole semitones, and the re-recording's own pitch shift brings it back to the written notes
RIDE = (4., 12.)  # the level ride after a re-recording that fails as choppy: where its level falls more than 4 dB under the performance's own outline it is lifted by the rest, 12 dB at most
RV = ["seed-big", 30, .7, 0]  # the re-recording exactly as rated: Seed-VC through its own sound stage, 30 steps, guidance 0.7, seed 0 (tools/skin.py)


def ncast(who, voice=None, lang="en", accent=None):
    """A description in words -> one of the neural singer's voices (tools/neural.py), its controls, and what was honoured, approximated or left out: the shape cast() gives for the own
    model. voice: a voice named outright (tiger, azure/02BELT); the description then only colours it. lang: the language of the line. For another language than English only voices
    that have its sounds are picked, a voice named without them refuses, and `via` names the real singer the line is re-recorded as when the sex asked for is reached that way (VIA).
    accent: the accent of an English line (phones.ACCENT). One that is sung with the sounds of another language (latin: Spanish) is cast as that language is: only among the voices
    that have those sounds."""
    import glob, json
    W = re.findall(r"[a-z]+", (who or "").lower()); used = set(); ok = []; near = []; no = []
    def has(vocab):
        hit = [w for w in W if w in vocab]; used.update(hit); return hit
    have = [v for v in NVOICES if os.path.isdir(f"{ROOT}/models/svs/voices/{v}")]
    if not have: raise ValueError("the neural singer has no voice installed (models/svs/voices)")
    sex = next((k for k in ("woman", "man") if has(SEXW[k])), None); reg = -1 if has(REGW["low"]) else 1 if has(REGW["high"]) else 0
    spec = voice or next((w for w in W if w in have), None); nm = (spec or "").partition("/")[0]; used.add(nm); also = ""
    if nm and nm not in have: raise ValueError(f"no neural voice '{nm}'. Voices: {', '.join(have)}")
    Ac = accentof(accent) if accent else None; need = Ac.get("into", "en") if Ac else lang  # the language whose sounds the line is sung with
    via = None; Ln = tongue(need)["name"] if need != "en" else "English"; cap = [v for v in have if speaks(v, need)]
    if nm and nm not in cap: raise ValueError(f"{nm} has no {Ln} sounds: " + (f"the {Ac['name']} accent is sung with a voice's own {Ln} sounds" if Ac else f"it would sing {Ln} words with an English mouth, so it does not sing them") + f". Voices that have them: {', '.join(cap) or 'none installed'}")
    if not cap: raise ValueError(f"no installed voice has {Ln} sounds")
    if need != "en":  # only among the voices that have the language. No sex asked: the first of them the person rated. A sex none of them has, or that reads back better so: VIA
        if not nm and sex != "woman" and "apollo" in cap and [w for w in W if w in DEEP]: nm = "apollo"; used.update(DEEP); reg = 0; ok.append("deep: apollo, a baritone (the depth is the voice's own, so the notes are written where it sits)")
        if not nm:
            pick = [v for v in cap if v in RATED] or cap; own = [v for v in pick if NVOICES[v][0] == sex]; w_ = VIA.get(need, {}).get(sex) if sex else None
            if w_ and w_[0] in cap and os.path.exists(f"{ROOT}/singers/{w_[1]}.wav"):
                nm, via = w_; near.append(f"{sex}: sung by {nm}, a {NVOICES[nm][0]}'s voice, with its own {Ln} sounds, then re-recorded as {via}, {REVOICE.get(via, 'a real singer')} (a re-recording copies the pronunciation of the performance; the words were read back after it)"
                                          + (f". {', '.join(own)} {'is' if len(own) == 1 else 'are'} a {sex}'s voice with {Ln} sounds too, and read back less well in {Ln}: --voice {own[0]} takes it" if own else f": no {sex}'s voice here has {Ln} sounds"))
            else:
                nm = (own or pick)[0]; others = [v for v in pick if v != nm and NVOICES[v][0] == NVOICES[nm][0] and v != "apollo"]
                also = f"; picked of the voices that have {Ln} sounds ({', '.join(cap)})" + (f": --voice chooses another" if len(cap) > 1 else "") + ("" if NVOICES[nm][0] == "woman" or "apollo" not in cap else ", and 'a deep man' is apollo, a baritone")
        if not Ac: ok.append(f"{Ln}: {nm} sings it with its own {Ln} sounds (the dictionary its makers ship), not with English ones")
    if Ac: near.append(f"{accent}: the {Ac['name']} accent, made by rule: the same English words with other sounds" + (f", here {nm}'s own {Ln} sounds" if need != "en" else "") + ". Nobody recorded it and the person has not rated it")
    if not nm and sex != "woman" and "apollo" in have and [w for w in W if w in DEEP] and (sex == "man" or not has(SEXW["woman"])): nm = "apollo"; used.update(DEEP); reg = 0; ok.append("deep: apollo, a baritone (the depth is the voice's own, so the notes are written where it sits)")
    if not nm:
        pick = [v for v in have if v in RATED and lang not in FOREIGN.get(v, ())] or have; nm = next((v for v in pick if NVOICES[v][0] == (sex or "woman")), pick[0]); others = [v for v in pick if v != nm and NVOICES[v][0] == NVOICES[nm][0] and v != "apollo"]  # only voices the person rated 4 are picked by themselves
        if others: also = f"; picked of {', '.join([nm] + others)}: --voice chooses another" + ("" if NVOICES[nm][0] == "woman" or "apollo" not in have else ", and 'a deep man' is apollo, a baritone")
    if spec is None or "/" not in spec: spec = RATED.get(nm, nm) if spec is None or spec == nm else spec
    vs, lo, hi, usual, top = NVOICES[nm]
    for f in glob.glob(f"{ROOT}/models/svs/voices/{nm}/**/range.json", recursive=True)[:1]:
        d = json.load(open(f)); lo, hi = d.get("low", lo), d.get("high", hi)
    if lang in FOREIGN.get(nm, ()): near.append(f"{nm}: a singer of several languages; the person heard its accent in {Ln}")
    if sex == vs: ok.append(f"{sex}: {nm}, a voice recorded by a {vs}")
    elif sex and via: pass
    elif sex: no.append(f"{sex}: {nm} was recorded by a {vs}" + ("" if spec else f", and no {sex}'s voice is installed"))
    V = {}; wide = nm == "azure"  # the one voice with controls for air and press; the others take a little throat size and nothing else
    if reg < 0: V["gender"] = .15
    for vocab, add, how in NTONE:
        hit = has(vocab.split())
        if not hit: continue
        use = {k: v for k, v in add.items() if wide or k in ("gender", "vib", "life")}; lost = [k for k in add if k not in use]
        for k, v in use.items(): V[k] = v if k in ("vib", "life") else round(V.get(k, 0) + v, 2)
        if "gender" in V: V["gender"] = max(-1., min(1., V["gender"])) if wide else max(-.15, min(.15, V["gender"]))
        said = f"{', '.join(hit)}: " + (how + " (" if how else "") + " ".join(f"{k}={num(V[k])}" for k in use) + (")" if how else "")
        if not use: no.append(f"{', '.join(hit)}: {nm} has no control for that ({', '.join(lost)}); azure has")
        elif lost or how: near.append(said + (f"; {nm} has no control for {', '.join(lost)}" if lost else ""))
        else: ok.append(said)
    if reg: ok.append(f"{', '.join(w for w in W if w in REGW['low'] + REGW['high'])}: the notes are written {'low' if reg < 0 else 'high'} in this voice's range" + (", and the throat is a little larger (gender)" if reg < 0 else ""))
    left = [w for w in W if w not in used and w not in FILL]
    if left: no.append(f"not understood, so not used: {', '.join(left)}")
    return dict(singer=nm, spec=spec or nm, sex=vs, asked=sex, reg=reg, notes=reg, around=not reg, range=(float(lo), float(hi)), top=top, hz=440 * 2 ** ((usual - 69) / 12), what=f"the neural singer's voice {nm}, recorded by a {vs}" + also,
                voice=f"{spec or nm} " + " ".join(f"{k}={num(v)}" for k, v in dict(dict(gender=0, breath=0, tension=0), **V).items()), ctl=V, ok=ok, near=near, no=no, step=0, via=via, lang=lang)


def sunglines(song_path):
    """Every `sing` statement of a song, in order: name, voice, the real singer it is re-recorded as, seed, controls, and its phrases as text and as syllables."""
    out = []
    for no, raw in enumerate(open(song_path), 1):
        l = re.sub(r"(^|\s)#.*", "", raw).strip()
        if l.split()[:1] != ["sing"]: continue
        head, bar_, body = l[4:].partition("|"); w = head.split()
        try:
            if not bar_ or not w: raise ValueError("write it as: sing NAME voice=VOICE | @0 word:NOTE:BEATS ...")
            if not re.fullmatch(r"[A-Za-z]\w{0,23}", w[0]): raise ValueError(f"bad name '{w[0]}': a letter, then letters, numbers or _ (24 at most)")
            if any(a.count("=") != 1 for a in w[1:]): raise ValueError("settings are written key=value, before the |")
            o = dict(a.split("=") for a in w[1:]); voice = o.pop("voice", ""); as_ = o.pop("as", None); seed = int(o.pop("seed", 1)); dry = o.pop("dry", "0"); chain = o.pop("chain", None); feel = o.pop("feel", None); lang = o.pop("lang", "en"); accent = o.pop("accent", None)
            if lang != "en": tongue(lang)
            if accent and lang != "en": raise ValueError(f"an accent ({accent}) is another way of saying English words: a line in another language (lang={lang}) has none")
            if accent: accentof(accent)
            if feel not in (None, "robot", "chant"): raise ValueError("feel= is robot (the pitch held flat on every note, as an effect) or chant (the line is meant to sit on one or two notes)")
            if dry not in ("0", "1"): raise ValueError("dry=1 plays the line as it was sung, without the vocal chain; leave it out otherwise")
            if chain is not None and not re.fullmatch(r"[a-z][a-z0-9-]*", chain): raise ValueError("chain= names one of the vocal booth's chains (lead, dry, hook-wide, double, harmony, adlib, radio, whisper, stadium, choir)")
            if voice.partition("/")[0] not in NVOICES and not os.path.isdir(f"{ROOT}/models/svs/voices/{voice.partition('/')[0] or '-'}"): raise ValueError(f"voice= is one of the neural singer's voices: {', '.join(NVOICES)}")
            if set(o) - set(NCTL): raise ValueError(f"unknown setting {', '.join(sorted(set(o) - set(NCTL)))}. A sung line has: voice, as, lang, accent, seed, dry, chain, feel, {', '.join(NCTL)}")
            for k, v in o.items(): k == "pitch" or (k, v) == ("tune", "vowel") or float(v)
            if as_ and not os.path.exists(f"{ROOT}/singers/{as_}.wav"): raise ValueError(f"as={as_}: no such singer. A line can be re-recorded as {', '.join(REVOICE)}")
            cut = body.split("@"); ph = [("@" + p).split() for p in cut[1:]]
            if cut[0].strip() or not ph: raise ValueError("after the | every phrase starts with @BEAT, as in @0.5 my:E3:0.5")
            syl = [Score.read(float(p[0][1:]), p[1:]) for p in ph]
            for y in (y for s_ in syl for y in s_) if lang != "en" else (): y["lang"] = lang  # a line that is not English says so on every syllable: its stresses are read by its language
        except (ValueError, IndexError) as e: raise ValueError(f"{rel(song_path)} line {no}: {e}")
        if w[0] in {x["name"] for x in out}: raise ValueError(f"{rel(song_path)} line {no}: there are two sung lines called '{w[0]}'")
        out.append(dict(name=w[0], voice=voice, as_=as_, seed=seed, ctl=o, phrases=[" ".join(p) for p in ph], syl=syl, no=no, dry=dry == "1", chain=chain, kind="sung", feel=feel, lang=lang, accent=accent))
    return out


# A chanted line: `chant NAME [who="a description"] [repeat=4] [seed=3] [dry=1] [chain=NAME] | the words`. It is the one spoken recipe the person rated 4 ("very well timed, cool
# voice"), bound in as it was made: research/voice/tools/chant.py has a speech model say the words three times in one breath in a bored, flat delivery and keeps the middle
# statement, puts the stressed syllables on the song's 16ths, and moves each syllable to the nearer of two notes of the key. It is spoken, not sung.
CHANT = f"{ROOT}/research/voice/tools/chant.py"; CHANTPY = f"{ROOT}/models/cast/.venv/bin/python"
CHANTWHO = "A Black British man in his late twenties from South London with a deep chesty voice and a strong Multicultural London English accent, like a grime MC"  # the description
# the take rated 4 was made from, word for word (who= gives another). By measure the speech model does not give the accent it names (research/voice/notes/chant.md), so nothing
# shown to the person calls this voice by a place
CHANTV = "1"  # raise it when the same statement would come out sounding different


def chantlines(song_path):
    """Every `chant` statement of a song, in order: name, the described voice ("" is the rated one), how many times the words are said, seed, and the words."""
    out = []
    for no, raw in enumerate(open(song_path), 1):
        l = re.sub(r"(^|\s)#.*", "", raw).strip()
        if l.split()[:1] != ["chant"]: continue
        head, bar_, body = l[5:].partition("|"); m = re.search(r'\swho="([^"]*)"', head); who = " ".join(m[1].split()) if m else ""; w = (head[:m.start()] + head[m.end():] if m else head).split()
        try:
            if not bar_ or not w: raise ValueError('write it as: chant NAME | the words (and who="a description" before the | for another voice)')
            if not re.fullmatch(r"[A-Za-z]\w{0,23}", w[0]): raise ValueError(f"bad name '{w[0]}': a letter, then letters, numbers or _ (24 at most)")
            if any(a.count("=") != 1 for a in w[1:]): raise ValueError('settings are written key=value before the |, and the voice as who="a description"')
            o = dict(a.split("=") for a in w[1:]); rep = int(o.pop("repeat", 4)); seed = int(o.pop("seed", 3)); dry = o.pop("dry", "0"); chain = o.pop("chain", None); words = " ".join(re.findall(r"[A-Za-z']+", body.lower()))
            if o: raise ValueError(f"unknown setting {', '.join(sorted(o))}. A chanted line has: who, repeat, seed, dry, chain")
            if dry not in ("0", "1"): raise ValueError("dry=1 plays the line as it was made, without the vocal chain; leave it out otherwise")
            if chain is not None and not re.fullmatch(r"[a-z][a-z0-9-]*", chain): raise ValueError("chain= names one of the vocal booth's chains (lead, dry, hook-wide, double, harmony, adlib, radio, whisper, stadium, choir)")
            if not 1 <= rep <= 8: raise ValueError("repeat is how many times the words are said, 1 to 8")
            if not words: raise ValueError("after the | come the words")
        except (ValueError, IndexError) as e: raise ValueError(f"{rel(song_path)} line {no}: {e}")
        if w[0] in {x["name"] for x in out}: raise ValueError(f"{rel(song_path)} line {no}: there are two chanted lines called '{w[0]}'")
        out.append(dict(name=w[0], who=who, repeat=rep, seed=seed, words=words, no=no, dry=dry == "1", chain=chain, kind="spoken", voice="", as_=None, ctl={}, phrases=[words], syl=[]))
    return out


def chantscore(song_path, name): return f"{ROOT}/build/{setname(song_path)}/vox/{name}.score.txt"  # the notes and beats a chanted line was made on (written by chanted)


def chantnotes(G, ln, song_path, per=None):
    """The notes a chanted line is spoken on, read against the song where it plays: the key's first note and its fifth, as rated, unless one of them would sit a semitone or a tritone
    from a note the bass or the chords sound under the line; then the next of the key's five main notes that agrees takes its place. Returns dict(notes: names, where: [(bar,
    section, placed)], snd: the notes sounding under it, out: [(note, why it was left out)], bars: bars a statement lasts, none: no note of the five agrees)."""
    H = chords(G); t, mode = tonic(G["key"]); five = [(t + k) % 12 for k in PENTA[mode]]; sc = chantscore(song_path, ln["name"])
    if per is None:
        at = [float(m[1]) for m in re.finditer(r"(?m)^@(-?[\d.]+)", open(sc).read())] if os.path.exists(sc) else []; per = max(1, int(round((at[1] - at[0]) / 4))) if len(at) > 1 else 2
    where = list(dict.fromkeys((first + off, sn, True) for k, sn, first, pn, off in placed(G, ln["name"]))) or [(home(G)[0], "", False)]; snd = {}
    for b0, sn, on in where:
        for s in range((b0 - 1) * 16, (b0 - 1 + per * ln["repeat"]) * 16):
            for n in H.get(s, ()): snd.setdefault(n % 12, s // 16 + 1)
    why = lambda p: next((f"{NAMES[p]} would sit {APART[(p - q) % 12]} from the {NAMES[q]} the track plays in bar {b}" for q, b in snd.items() if (p - q) % 12 in APART), "")
    order = [t, (t + 7) % 12] + sorted([p for p in five if p not in (t, (t + 7) % 12)], key=lambda p: abs((p - t) % 12 - 6)); good = [p for p in order if not why(p)]
    return dict(notes=[NAMES[p] for p in (good[:2] or order[:2])], where=where, snd=set(snd), out=[(NAMES[p], why(p)) for p in order[:2] if why(p)], bars=per, none=not good)


def chanted(ln, song_path, outdir, G):
    """One chanted line made: OUTDIR/NAME.sung.wav (one bar of lead, like a sung line) and NAME.score.txt (its notes and beats). The readings of a voice and its words are made once
    by the speech model (minutes) and kept in cast/_chant, so a change of tempo, key or place takes seconds. Prints what it did and the seconds; returns the notes it is on."""
    import glob, hashlib, json, shutil, subprocess, time
    import soundfile as sf
    nm = ln["name"]; who = ln["who"] or CHANTWHO; words = ln["words"]; t0 = time.time(); here = f"{rel(song_path)} line {ln['no']}"
    if not os.path.exists(CHANT): raise ValueError(f"{here}: a chanted line is made by research/voice/tools/chant.py, which is not here")
    rn = "line_" + hashlib.sha1(json.dumps([who, words, ln["seed"]]).encode()).hexdigest()[:10]; d = f"{ROOT}/cast/_chant/{rn}"; ids = [f"bored-{ln['seed'] * 100 + i}x3" for i in range(3)]
    rows = lambda f: [r for r in (json.load(open(f)) if os.path.exists(f) else []) if r["id"] in ids and r.get("cut") == 1 and os.path.exists(f"{os.path.dirname(f)}/{r['id']}.wav")]
    if not rows(f"{d}/readings.json"):  # the same voice saying the same words, read before under another name: those readings are taken
        for f in sorted(glob.glob(f"{ROOT}/cast/_chant/*/readings.json")):
            R = [r for r in rows(f) if r.get("who") == who and " ".join(re.findall(r"[A-Za-z']+", r.get("words", "").lower())) == words]
            if R:
                os.makedirs(d, exist_ok=True)
                for r in R:
                    for g in glob.glob(f"{os.path.dirname(f)}/{r['id']}.*"): shutil.copy(g, d)
                json.dump(R, open(f"{d}/readings.json", "w"), indent=1, ensure_ascii=False); break
    if not rows(f"{d}/readings.json"):
        if not os.path.exists(CHANTPY): raise ValueError(f"{here}: new words for a chanted line are read by the speech model of research/voice (models/cast), which is not installed here")
        room(35); r = subprocess.run(["nice", "-n", "10", CHANTPY, CHANT, "read", rn, who, words, "styles=bored", "n=3", "rep=3", f"seed={ln['seed']}"], capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="4"))
        if not rows(f"{d}/readings.json"): raise ValueError(f"{here}: the speech model could not say '{words}' three times whole: {((r.stdout + r.stderr).strip().splitlines() or ['no message'])[-1][:200]}. Try other words or another seed=")
        print(f"read    {nm}: the words said {len(rows(f'{d}/readings.json'))} ways by the speech model in {time.time() - t0:.0f} s; kept, so these words in this voice are never read again")
    st = f"chant_{setname(song_path)}_{nm}"; sc = f"{outdir}/{nm}.score.txt"; os.path.exists(sc) and os.remove(sc); t1 = time.time(); N = chantnotes(G, ln, song_path, per=2)
    for k in (0, 1):  # made on the notes that agree under two bars a statement; when the reading takes more bars, read again over those and made again if the notes change
        r = subprocess.run([sys.executable, CHANT, "make", rn, words, "--song", os.path.abspath(song_path), "--notes", " ".join(N["notes"]), "--dial", "0.9", "--repeat", str(ln["repeat"]), "--out", st], capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="4"))
        dry = f"{ROOT}/sounds/{st}/dry-v1-1.wav"
        if r.returncode or not os.path.exists(dry): raise ValueError(f"{here}: the words could not be put on the beat: {((r.stderr or r.stdout).strip().splitlines() or ['no message'])[-1][:300]}")
        shutil.move(f"{ROOT}/songs/{st}.txt", sc); N2 = chantnotes(G, ln, song_path)
        if N2["notes"] == N["notes"]: break
        N = N2
    x, sr = sf.read(dry, dtype="float32"); sf.write(f"{outdir}/{nm}.sung.wav", x.mean(1) if x.ndim > 1 else x, sr, subtype="PCM_24"); rid = (re.search(r"from reading (\S+)", r.stdout) or [0, "?"])[1]; shutil.rmtree(f"{ROOT}/sounds/{st}", ignore_errors=True)
    print(f"chant   {nm}: \"{words}\" spoken {ln['repeat']} time{'s' * (ln['repeat'] != 1)}, {N['bars']} bar{'s' * (N['bars'] != 1)} each, stressed syllables on the 16ths, on {' and '.join(N['notes'])}; reading {rid}, {sf.info(dry if os.path.exists(dry) else f'{outdir}/{nm}.sung.wav').duration:.1f} s of sound in {time.time() - t1:.1f} s")
    for l in r.stdout.splitlines():
        if l.startswith("!"): print(f"! {nm}: {l[1:].strip()}")
    return N["notes"]


def balance(path):
    """A voice file's own balance while it sounds: how much of it lies above 8 kHz and at 2 to 8 kHz, in dB of the whole voice (measured as the reference leads were: research/voice/notes/revoice.md)."""
    import numpy as np, soundfile as sf
    from scipy.signal import welch
    x, sr = sf.read(path, dtype="float32"); m = x.mean(1) if x.ndim > 1 else x; n = int(.05 * sr); k = len(m) // n; e = np.sqrt((m[:k * n].reshape(k, n) ** 2).mean(1) + 1e-20)
    on = np.repeat(20 * np.log10(e) > 20 * np.log10(np.percentile(e, 99) + 1e-12) - 30, n); f, P = welch(m[:k * n][on], sr, nperseg=4096); tot = P[f > 70].sum() + 1e-20
    return 10 * math.log10(P[f >= 8000].sum() / tot + 1e-20), 10 * math.log10(P[(f >= 2000) & (f < 8000)].sum() / tot + 1e-20)


def chained(src, spec, bpm):
    """A line through the vocal booth (tools/booth.py). The result is kept under build/chained/ by the sound that went in, the chain and the tempo, so an unchanged line never goes
    through it twice. Returns (file, seconds it took, True when it was taken from what was kept)."""
    import hashlib, json, time
    key = hashlib.sha1(json.dumps([hashlib.sha1(open(src, "rb").read()).hexdigest(), spec, round(float(bpm), 3), CHAINV]).encode()).hexdigest(); keep = f"{ROOT}/build/chained/{key}.wav"
    if os.path.exists(keep): return keep, 0., True
    t0 = time.time(); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import booth
    try: y = booth.run(booth.load(src), spec, float(bpm))
    except ValueError as e: raise ValueError(f"the vocal chain '{spec}': {e}")
    os.makedirs(os.path.dirname(keep), exist_ok=True); booth.save(keep[:-4] + ".part.wav", y); os.replace(keep[:-4] + ".part.wav", keep); return keep, time.time() - t0, False


GATE = f"{ROOT}/tools/ear.py"  # `ear.py gate FILE.wav [--song SONG.song --line NAME] [--kind sung|spoken] [--json]`: one `!` line per failed check in a listener's words, exit 1 when a proven check fails


def gate(wav, song_path=None, name=None, kind="sung", ctx=""):
    """What the gate says about one file: a row dict(check, says, proven) for every check that failed ([] when it passes), or None when the gate is not there or could not run (the
    line then goes on unchecked, quietly). proven False is a warning: it is printed and blocks nothing. check "key" is this file's own clash check (`steer.py check`), which the gate
    runs when it is given the song and the line; "robotic" is its guard on who sings. The answer is kept beside the file (NAME.asked.json) under the file's checksum, the line's
    text and what the song plays under it (ctx), the gate's own file, the ratings and the singers' ranges: when none of those changed, nothing is started. gate.arrive[FILE]: where
    each note of the line arrives in that file, as the gate read it ([word, cents or None, judged] per note; None when it did not read them): `off` takes it from here, so the pitch
    of a file is tracked once, by the gate."""
    import hashlib, json, subprocess, time
    if not hasattr(gate, "there"): gate.there = os.path.exists(GATE) and bool(re.search(r"""["']gate["']""", open(GATE).read())); gate.took = 0.; gate.arrive = {}
    if not gate.there: return None
    t0 = time.time(); st_ = lambda f: (lambda q: f"{q.st_mtime_ns} {q.st_size}")(os.stat(f)) if os.path.exists(f) else "-"; kf = wav[:-4] + ".asked.json"
    stamp = hashlib.sha1(json.dumps([hashlib.sha1(open(wav, "rb").read()).hexdigest(), kind, name, ctx, st_(GATE), st_(f"{ROOT}/auditions/ratings.json"), st_(f"{ROOT}/build/revoiced/ranges.json")]).encode()).hexdigest()
    try: K = json.load(open(kf)); K = K if isinstance(K.get("asked"), dict) else dict(asked={})
    except (OSError, ValueError): K = dict(asked={})
    A = K.get("arrive") if isinstance(K.get("arrive"), dict) else {}; gate.arrive[os.path.abspath(wav)] = A.get(stamp)
    if ctx and stamp in K["asked"]: return K["asked"][stamp]
    ask = lambda more: subprocess.run([sys.executable, GATE, "gate", wav] + more + ["--kind", kind, "--json"], capture_output=True, text=True, cwd=ROOT)
    r = ask(["--song", song_path, "--line", name] if song_path and name else [])
    if r.returncode not in (0, 1) and kind == "spoken": r = ask([])  # a gate that does not know the chant statement yet still listens to the file (the notes are read by the clash check here either way)
    gate.took += time.time() - t0
    if r.returncode not in (0, 1): return None
    try: d = json.loads(r.stdout[r.stdout.index("{"):]); A[stamp] = gate.arrive[os.path.abspath(wav)] = (d.get("numbers") or {}).get("arrive"); rows = [dict(check=str(q.get("check") or q.get("name") or "check"), says=str(q.get("says") or q.get("name") or "").lstrip("! "), proven=bool(q.get("proven", True))) for q in d.get("fails", []) if not q.get("ok", False)]; rows += [dict(check=str(n).split(": ")[0], says=str(n).split(": ", 1)[1], proven=False, note=True) for n in d.get("notes", []) if str(n).startswith(("language: ", "accent: "))]  # and a note on a line that is not English, or has an accent (nobody has rated the voice in that language or with that accent yet): said once, and it stops nothing
    except (ValueError, AttributeError, TypeError): return [dict(check="check", says=l[1:].strip(), proven=True) for l in r.stdout.splitlines() if l.startswith("!")] if r.returncode == 1 else []
    if ctx: K["asked"][stamp] = rows; json.dump(dict(asked=dict(list(K["asked"].items())[-8:]), arrive={k: v for k, v in list(A.items())[-8:] if v}), open(kf, "w"))  # the last few sounds this name held (as re-recorded, after the level ride, ...)
    return rows


def sung(song_path, outdir, draft=False):
    """Before a render: OUTDIR/NAME.wav for every `sing` statement of the song. A line whose words, notes, settings, tempo, swing or groove changed since it was last sung is sung again
    (all such lines in one call of the neural singer); the others are left as they are. as=SINGER re-records the sung take in a real singer's voice; that result is kept under
    build/revoiced/ by the sung sound, the singer and the settings, so it is never made twice. A re-recording that fails the gate is made another way, each way once (the level ride,
    the singer's other clip, another seed, the other singer of that sex), and a line written where the performer is not steady is performed moved and shifted back (guidekey). Then the vocal chain (kept under build/chained/ the same way; dry=1 leaves it out).
    Every step that makes sound is followed by the gate (tools/ear.py gate) when it is there; a line that fails it is tried again another way (another performance, the singer's own
    voice in place of a re-recording, the chain without its room), twice at most, and what still fails is printed with `!` and a line `held NAME`, so nothing failing is played
    unannounced. Every line's notes are read against the song under it and a clash is printed with `!` (see sour). draft: a line still waiting for its re-recording plays as sung, and a
    line `draft NAME` is printed, so the person hears something at once. Prints the seconds each step took."""
    import glob, hashlib, json, shutil, subprocess, time
    L = sunglines(song_path); Lc = chantlines(song_path); both = {l["name"] for l in L} & {l["name"] for l in Lc}
    if both: raise ValueError(f"{rel(song_path)}: '{sorted(both)[0]}' is the name of a sung line and of a chanted line: rename one")
    L = sorted(L + Lc, key=lambda l: l["no"])
    if not L: return []
    import numpy as np, soundfile as sf
    G = song(song_path); os.makedirs(outdir, exist_ok=True); bpm, sw, gr = G["bpm"], G["swing"], G["groove"]; b = 60 / bpm; pending = []
    warp = lambda x: (steptime(4 * x, bpm, sw, gr) - steptime(0, bpm, sw, gr)) / b
    sha = lambda *a: hashlib.sha1(json.dumps(a).encode()).hexdigest(); was = lambda f: open(f).read() if os.path.exists(f) else ""
    text = [" ".join(re.sub(r"(^|\s)#.*", "", l).split()) for l in open(song_path)]; last_ = lambda k: next((l for l in reversed(text) if l.startswith(k + " ")), "")
    under_ = [l for l in text if l.startswith(("key ", "pattern ", "section "))]  # what a line is read against: a change here has its notes checked again, though nothing is sung again
    made = lambda no: "\n".join([SUNGV, text[no - 1], last_("bpm"), last_("swing"), last_("groove")] + under_)  # what NAME.txt holds beside a finished NAME.wav, as text the command file can compare
    st = "sung_" + re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(os.path.dirname(os.path.abspath(outdir))) or setname(song_path)); sc = f"{outdir}/{st}.txt"  # named after the song's build folder, so an older version of a song being rendered for comparison sings into the same place

    def perform(todo, seeds=None, quiet=False, only=None):  # the lines of todo sung in one call of the singer: NAME.sung.wav for each
        rows = [f"# made by tools/steer.py from {rel(song_path)}: the sung lines that changed, as the singer reads them (one bar of lead, the song's swing and groove). Edit the song, not this file", f"bpm {num(bpm)}", f"key {G['key']}"]
        for ln in todo:
            if (BARLEAD + warp(min(s[0]["edges"][0] for s in ln["syl"]))) * b < .7: raise ValueError(f"{rel(song_path)} line {ln['no']}: '{ln['name']}' starts too long before its bar for the singer to breathe in: start it later, or put it a bar earlier and add 4 to its beats")
            c = dict(dict(tight=0, **(dict(expr=ROBOT) if ln["feel"] == "robot" else {})), **ln["ctl"], **(dict(lang=ln["lang"]) if ln.get("lang", "en") != "en" else {}), **(dict(accent=ln["accent"]) if ln.get("accent") else {})); rows += [f"# neural b_{ln['name']} = {ln['voice']} gender=0 breath=0 tension=0", f"sound {ln['name']}", f"take body=b_{ln['name']} seed={(seeds or {}).get(ln['name'], ln['seed'])}"]
            for s in ln["syl"]:
                s = copy.deepcopy(s)
                for y in s: y["edges"] = [BARLEAD + warp(e) for e in y["edges"]]
                rows.append(Score.text(dict(syl=s, note="")) + "  # " + " ".join(f"{k}={v}" for k, v in c.items()))
        open(sc, "w").write("\n".join(rows) + "\n"); t0 = time.time(); said = sing("neural", sc)
        for ln in todo:
            x, sr = sf.read(f"{ROOT}/sounds/{st}/{ln['name']}-v1-1.wav", dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
            sf.write(f"{outdir}/{ln['name']}.sung.wav", x, sr, subtype="PCM_24"); open(f"{outdir}/{ln['name']}.sung.txt", "w").write(ln["stamp"])
        shutil.rmtree(f"{ROOT}/sounds/{st}", ignore_errors=True)
        for l in said.splitlines():
            m = re.match(rf"{st}/(\w+): .*?([\d.]+) s to sing ([\d.]+) s; (.*)", l)
            v = re.search(r"vowels start ([+-]?\d+) ms from the beat, spread (\d+) ms", l)
            if m and v: beat[m[1]] = (int(v[1]), int(v[2]))
            if m and not quiet: print(f"sung    {m[1]}: {m[3]} s of singing in {m[2]} s; {m[4]}")
            elif l.startswith("!"): print(l.replace(f"{st}/", ""))
        return time.time() - t0

    told = {}
    def passes(ln, wav, what, quiet=False):  # the gate on one file: prints each failed check once per line (a clash of notes is printed once for the whole song, below; its count of long notes off their pitch, key_notes, is printed note by note by `off`, from the same reading) and returns the rows
        rows = gate(wav, song_path, ln["name"], ln["kind"], made(ln["no"])) or []
        for r in rows:
            k = (ln["name"], r["check"], r["says"] if r["proven"] else "")  # a warning is said once for a line, whatever its number is after the next step
            if r.get("note"):
                if not quiet and k not in told: told[k] = 1; print(f"note    {ln['name']}: {r['says']}")
                continue
            if not quiet and r["check"] not in ("key", "key_notes") and k not in told: told[k] = 1; print(f"! {ln['name']} ({what}): {r['says'] or r['check']}" + ("" if r["proven"] else " (a warning: this check is not proven on rated takes yet)"))
        return rows
    again = lambda rows: [r for r in rows if r["proven"] and r["check"] not in ("key", "robotic")]  # what another performance could cure: not the notes, and not who sings
    new = lambda rows, before: [r for r in rows if r["proven"] and r["check"] not in {q["check"] for q in before}]  # the checks a later step fails that the sound before it passed

    def off(ln, f=None):  # how far each sung note of a line ARRIVES from its written pitch, in cents: dict(cents, strong: which notes are JUDGED (`judged`: sung through for JUDGE_S or more); words; far: [(word, cents)] the judged ones more than OFFCENTS off; others: how many of the rest are; read: how many notes could be read). The reading is the gate's when it has listened to this file (gate.arrive: the pitch of a file is tracked once), else `arrivals` here
        f = f or f"{outdir}/{ln['name']}.sung.wav"; rows = []
        for s in ln["syl"]:
            for y in s:
                for j, m in enumerate(y["midi"]):
                    a_, b_ = (BARLEAD + warp(y["edges"][j])) * b, (BARLEAD + warp(y["edges"][j + 1])) * b; rows.append((word(y["word"]).split("/")[min(y["k"], word(y["word"]).count("/"))], a_, b_ - a_, m))
        g = getattr(gate, "arrive", {}).get(os.path.abspath(f))
        if g and len(g) == len(rows): c = [float("nan") if q[1] is None else float(q[1]) for q in g]; strong = [bool(q[2]) for q in g]
        else: x, sr = sf.read(f, dtype="float32"); c, _ = arrivals(x, sr, [(a_, d_, m) for _, a_, d_, m in rows]); strong = [judged(r) for r in arrivals.read]
        read_ = int(sum(v == v for v in c)); c = [float(v) if v == v else 0. for v in c]
        return dict(cents=c, strong=strong, words=[r[0] for r in rows], far=[(r[0], v) for r, v, k in zip(rows, c, strong) if k and abs(v) > OFFCENTS], others=sum(abs(v) > OFFCENTS and not k for v, k in zip(c, strong)), read=read_, mean=float(np.mean(np.abs(c))) if c else 0., by="the gate" if g and len(g) == len(rows) else "here")
    stamp = lambda ln: sha(SUNGV, ln["voice"], sorted(ln["ctl"].items()), ln["seed"], ln["phrases"], bpm, sw, gr, ln["feel"] == "robot") if ln["kind"] == "sung" else sha(SUNGV, CHANTV, "chant", ln["who"], ln["words"], ln["repeat"], ln["seed"], bpm, sw, gr, chantnotes(G, ln, song_path)["notes"])
    for ln in L: ln["stamp"] = stamp(ln)
    stale = [ln for ln in L if not os.path.exists(f"{outdir}/{ln['name']}.sung.wav") or was(f"{outdir}/{ln['name']}.sung.txt") != ln["stamp"]]
    for ln in stale:
        if ln["kind"] != "spoken": continue
        if ln["who"]: print(f"! {ln['name']}: the person has not rated this described voice. The spoken hook they rated 4 used the studio's own description (leave who= out): put a take on the auditions page before it goes in a track")
        chanted(ln, song_path, outdir, G); ln["stamp"] = stamp(ln); open(f"{outdir}/{ln['name']}.sung.txt", "w").write(ln["stamp"])
    for ln in L: ln["bad"] = []
    for sg in {ln["as_"] for ln in L if ln["as_"] and os.path.exists(f"{ROOT}/singers/{ln['as_']}.wav")}: asrange(sg)  # build/revoiced/ranges.json: the gate reads each singer's range there too
    beat = {}  # where each new performance's vowels open against the beat (the singer measures it after singing): mean and spread in ms
    free = lambda ln: ln["feel"] != "robot" and "tune" not in ln["ctl"] and float(ln["ctl"].get("expr", 1)) >= .6 and str(ln["ctl"].get("pitch", "model")) != "notes"
    with_ = lambda ln, t, tag="": dict(ln, name=ln["name"] + tag, ctl=dict(ln["ctl"], tune=t if isinstance(t, str) else num(t)))
    if [ln for ln in stale if ln["kind"] == "sung"]:
        # The singer's own pitch style is kept (every take rated 4 or 5 has it), with the tuning at TUNE: its own intonation, and the singer itself moves a note that arrives too far
        # from its written pitch. Each line is sung once; then every note of the new performance is read where it arrives (`off`): a long one (`judged`) beyond OFFCENTS gets a `!`,
        # the others are counted. A line that says tune= or feel=robot keeps what it says. (Until 28 Dec a line was sung up to three more times to search for a tuning amount.)
        ss = [ln for ln in stale if ln["kind"] == "sung"]; dt = perform([with_(ln, TUNE) if free(ln) else ln for ln in ss])
        print(f"sung    {len(ss)} line{'s' * (len(ss) != 1)} ({', '.join(ln['name'] for ln in ss)}) in {dt:.1f} s, singer loaded once; {sum(l['kind'] == 'sung' for l in L) - len(ss)} played from what was already sung")
        for ln in ss:
            nm = ln["name"]; src = f"{outdir}/{nm}.sung.wav"; t_ = TUNE
            rows = passes(ln, src, "", quiet=True); redo = False
            for k in (1, 2):  # the gate: a fault that another performance can cure gets one, twice at most. Heard as spoken or choppy is the writing (too little of the line is long notes): its cure is a slower setting of the same words (`slower`, below)
                if not again(rows) or [r for r in rows if r["proven"] and r["check"] in SLOWFIX]: break
                keep = src[:-4] + ".first.wav"; shutil.copyfile(src, keep) if k == 1 else None; perform([with_(ln, t_) if free(ln) else ln], {nm: ln["seed"] + 100 * k}, quiet=True); r2 = passes(ln, src, "", quiet=True)
                print(f"sung    {nm} as another performance of the same notes (try {k}): " + ("it passes the checks" if not again(r2) else "it fails them too")); rows = r2 if not again(r2) else rows; redo = redo or not again(r2)
                if again(r2) and k == 2: os.replace(keep, src)
            os.path.exists(src[:-4] + ".first.wav") and os.remove(src[:-4] + ".first.wav")
            m = off(ln)
            for w, v in m["far"]: print(f"! {nm}: '{w}' arrives {abs(v):.0f} cents {'sharp' if v > 0 else 'flat'} of its written note (a long note, sung through for {JUDGE_S:g} s or more: {OFFCENTS:.0f} at most): the singer did not settle on this note here. Change the note or the ones around it, or try seed=2 on the line")
            if m["others"]: print(f"pitch   {nm}: {m['others']} of its {len(m['cents']) - sum(m['strong'])} shorter notes read{'s' * (m['others'] == 1)} more than {OFFCENTS:.0f} cents from the written pitch; only a note sung through for {JUDGE_S:g} s or more is judged, because a shorter one is read at its calmest moment (both hooks rated 5 have one or two such notes)")
            if nm in beat and beat[nm] and (abs(beat[nm][0]) > LATE_MS or beat[nm][1] > SPREAD_MS): print(f"! {nm}: off the beat: its vowels open {beat[nm][0]:+d} ms from the beat on average, spread {beat[nm][1]} ms (lines that sat well: within {LATE_MS} and {SPREAD_MS}). Try seed=2 on the line, or longer notes (a warning: no rated take sets this limit yet)")
            ln["bad"] = [r for r in passes(ln, src, "as sung") if r["proven"]]
    for ln in stale:
        if ln["kind"] == "spoken": ln["bad"] = [r for r in passes(ln, f"{outdir}/{ln['name']}.sung.wav", "as spoken") if r["proven"]]
    held = []; slower = []
    for ln in L:
        nm = ln["name"]; wav = f"{outdir}/{nm}.wav"; src = f"{outdir}/{nm}.sung.wav"; tag = made(ln["no"])
        if ln["kind"] == "sung" and ln["voice"].partition("/")[0] not in RATED and ln in stale and not getattr(gate, "there", False): print(f"! {nm}: the person has not rated the voice {ln['voice'].partition('/')[0]} 4 or more: put a take on the auditions page before it goes in a track")
        if os.path.exists(wav) and was(f"{outdir}/{nm}.txt") == tag: continue
        fresh = ln in stale or not os.path.exists(wav) or was(f"{outdir}/{nm}.txt").split("\n")[:5] != tag.split("\n")[:5]  # the sound has to be made again (and not only its notes read again)
        if not fresh: open(f"{outdir}/{nm}.txt", "w").write(tag); continue
        bad = ln["bad"] if ln in stale else [r for r in passes(ln, src, "", quiet=True) if r["proven"]]; first = list(bad)  # what the line fails as sung (asked again for a line sung on an earlier run: the answer is kept)
        if ln["kind"] == "sung" and [r for r in bad if r["check"] in SLOWFIX]: slower.append(nm)
        why = asfits(ln) if ln["as_"] else ""; sang = ""
        if why: print(f"! {nm}: {why}. Until then it plays in the singer's own voice")
        elif ln["as_"] and again(bad): why = "the performance fails"; print(f"! {nm}: not re-recorded as {ln['as_']}, because the line as sung fails a check ({', '.join(dict.fromkeys(r['check'] for r in again(bad)))}): a re-recording copies the performance, faults and all. Change the line until it passes as sung")
        if ln["as_"] and not why:
            # The re-recording, exactly as rated 5 first (the line as sung, the singer's clip, RV). What fails the gate is tried again another way, each way once, cheapest first, and
            # the first that passes is kept: the level ride (no new re-recording), the singer's other clip, another seed, the other singer of that sex. A line written outside the
            # performer's steady register is performed moved by T semitones (NAME.guide.wav) and re-recorded with the opposite pitch shift, so it sounds on its written notes.
            if ln["as_"] not in REVOICE: print(f"! {nm}: the person has not rated a line re-recorded as {ln['as_']} yet: put it on the auditions page before it goes in a track")
            T = guidekey(ln); guide = src; n0 = sf.info(src).frames; rv = f"{outdir}/{nm}.as.wav"; t_as = time.time(); wait = False; py = f"{ROOT}/models/skin/.venv/bin/python"; dur = sf.info(src).duration
            def keyof(g, clip, sd):  # where one re-recording is kept: by the performance, the clip and the settings (the rated recipe keeps the key it always had)
                h = hashlib.sha1(open(g, "rb").read()).hexdigest(); ref = f"{ROOT}/singers/{clip}.wav"
                return f"{ROOT}/build/revoiced/" + (sha(h, clip, os.path.getsize(ref), RV) if (sd, T) == (RV[3], 0) else sha(h, clip, os.path.getsize(ref), RV[:3] + [sd], -T)) + ".wav"
            if T:
                guide = f"{outdir}/{nm}.guide.wav"; gst = f"{ln['stamp']}\nmoved {T}"
                if not os.path.exists(guide) or was(guide[:-4] + ".txt") != gst:
                    if draft: wait = True
                    else:
                        tw = dict(ln, name=nm + "__k", syl=[[dict(y, midi=[m + T for m in y["midi"]]) for y in s_] for s_ in ln["syl"]]); dt = perform([with_(tw, TUNE) if free(ln) else tw], quiet=True)
                        os.replace(f"{outdir}/{nm}__k.sung.wav", guide); os.remove(f"{outdir}/{nm}__k.sung.txt"); open(guide[:-4] + ".txt", "w").write(gst)
                        print(f"sung    {nm} once more for {ln['as_']}, {abs(T)} semitone{'s' * (abs(T) != 1)} {'higher' if T > 0 else 'lower'}, where {ln['voice'].partition('/')[0]} is steady, in {dt:.1f} s: the re-recording brings it back to the written notes")
            ot = NEXTTO.get(ln["as_"]); tries = [(ln["as_"], ln["as_"], RV[3])] + [(ln["as_"], ln["as_"] + "v", RV[3])] * os.path.exists(f"{ROOT}/singers/{ln['as_']}v.wav") + [(ln["as_"], ln["as_"], RV[3] + 1)]
            if ot and os.path.exists(f"{ROOT}/singers/{ot}.wav") and not asfits(ln, ot): tries.append((ot, ot, RV[3]))
            said = []; gx = None
            for k, (sg, clip, sd) in enumerate([] if wait else tries):
                keep = keyof(guide, clip, sd); how = f"as {sg}" + (", from their other clip" if clip != sg else "") + (", as another performance of the re-recording" if sd != RV[3] else "") + (f", in place of {ln['as_']}" if sg != ln["as_"] else "")
                if not os.path.exists(keep) and draft: wait = True; break
                if not os.path.exists(keep):
                    os.makedirs(os.path.dirname(keep), exist_ok=True); t0 = time.time(); room(35); tmp = keep[:-4] + ".part.wav"
                    r = subprocess.run(["nice", "-n", "10", py if os.path.exists(py) else sys.executable, "tools/skin.py", "render", guide, tmp, "--voice", f"{ROOT}/singers/{clip}.wav", "--method", RV[0], "--steps", str(RV[1]), "--cfg", str(RV[2]), "--seed", str(sd)] + (["--shift", str(-T)] if T else []), cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4"))
                    if r.returncode or not os.path.exists(tmp): raise ValueError(f"'{nm}' could not be re-recorded {how}: {((r.stderr or r.stdout).strip().splitlines() or ['no message'])[-1]}")
                    os.replace(tmp, keep); took = f"{dur:.1f} s of singing in {time.time() - t0:.1f} s"
                else: took = "taken from what was kept (0 s)"
                x, sr = sf.read(keep, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x; x = np.pad(x, (0, max(0, n0 - len(x))))[:n0]; sf.write(rv, x, sr, subtype="PCM_24")
                fails = lambda rows: again(rows) if T else new(rows, first)  # what stops a re-recording: a proven check its performance passed (a moved performance has no gate of its own: any proven check but the notes and who sings)
                rows = passes(ln, rv, "", quiet=True); f_ = fails(rows); verdict = lambda f: "passes" if not f else "fails: " + "; ".join(r["says"] or r["check"] for r in f)
                print(f"voiced  {nm} {how} (try {k + 1} of {len(tries)}): {took}. The gate {verdict(f_)}")
                if any(r["check"] == "choppy" for r in f_):  # drops in level inside words: the level brought back to the performance's own outline, and heard again
                    if gx is None: gx, _ = sf.read(guide, dtype="float32"); gx = gx.mean(1) if gx.ndim > 1 else gx; gx = np.pad(gx, (0, max(0, n0 - len(gx))))[:n0]
                    z, share = ride(gx, x, sr); sf.write(rv, z, sr, subtype="PCM_24"); rows = passes(ln, rv, "", quiet=True); f_ = fails(rows)
                    print(f"ride    {nm}: the re-recording's level brought back to the performance's own outline where it dropped inside words ({share:.0%} of its time lifted, by {RIDE[1]:.0f} dB at most). The gate {verdict(f_)}")
                if not f_:
                    src = rv; sang = sg; passes(ln, rv, f"re-recorded {how}")
                    if T:  # a moved performance was never read against the written notes: the re-recording is, and it alone decides whether the line is held
                        bad = [r for r in rows if r["proven"]]; first = list(bad)
                        for w, v in off(ln, rv)["far"]: print(f"! {nm} (re-recorded as {sg}): '{w}' arrives {abs(v):.0f} cents {'sharp' if v > 0 else 'flat'} of its written note (a long note, sung through for {JUDGE_S:g} s or more: {OFFCENTS:.0f} at most). Change the note or the ones around it")
                    print(f"voiced  {nm}: re-recorded as {sg} on try {k + 1}, {time.time() - t_as:.1f} s for the re-recording in all; kept, so it is not made again until the line changes" + (f". ! It is {sg}, not the {ln['as_']} the line names: write as={sg} on the line to keep it, or change the line" if sg != ln["as_"] else "")); break
                said = said or f_
            else:
                if not wait:
                    for r in said: print(f"! {nm} (re-recorded as {ln['as_']}): {r['says'] or r['check']}")
                    print(f"! {nm}: no re-recording passed the checks ({len(tries)} tried in {time.time() - t_as:.1f} s: as rated, {'the other clip, ' if len(tries) > 2 else ''}another seed{', ' + ot if tries[-1][0] == ot else ''}), so the line plays in the singer's own voice. Other words or longer notes may re-record better; or leave as= out")
            if wait: pending.append(nm); print(f"draft   {nm}: plays as sung for now; the re-recording as {ln['as_']} takes about {max(20, 3.5 * dur):.0f} s more")
        dryf = src; used = ""
        if not ln["dry"]:
            spec = ln["chain"] or (CHAIN if ln["kind"] == "sung" else CHAINS); top0, pres0 = balance(src)
            for k, sp in enumerate([spec, spec + " space=off"]):  # the chain; if the gate fails what it made, once more without its room
                out, dt, kept = chained(src, sp, bpm); top1, pres1 = balance(out)
                cut = 0.
                for _ in range(3):  # too much 2-8 kHz for a lead: the same chain with that much less presence, until it is under the limit (one cut alone fell short on a re-recorded voice, which is brighter)
                    if ln["chain"] or pres1 <= PRES[0] or "tone=auto," not in sp or cut >= 6: break
                    cut = min(6., round(cut + pres1 - PRES[1], 1)); sp = re.sub(r"tone=auto,(presence:[-\d.]+,)?", f"tone=auto,presence:{num(-cut)},", sp); out, d2, kept = chained(src, sp, bpm); dt += d2; top1, pres1 = balance(out)
                print(f"chain   {nm}: through the vocal chain ({'lead, with air' if sp == CHAIN else sp}) in {dt:.1f} s" + (", taken from what was kept" if kept else "") + f"; above 8 kHz {top0:+.0f} -> {top1:+.0f} dB of the voice (released leads: -17 to -19), 2-8 kHz {pres0:+.0f} -> {pres1:+.0f} (-9 to -11)")
                if not new(passes(ln, out, "after the vocal chain" + (" without its room" if k else "")), first): src = out; used = sp; break
                if k: print(f"! {nm}: the vocal chain's result failed the check above twice, so the line plays without the chain (as dry=1)")
        if bad: held.append(nm)
        x, sr = sf.read(src, dtype="float32", always_2d=True); n0 = sf.info(f"{outdir}/{nm}.sung.wav").frames; x = np.pad(x, ((0, max(0, n0 - len(x))), (0, 0)))
        sf.write(wav, x if x.shape[1] > 1 and np.abs(x[:, 0] - x[:, 1]).max() > 1e-7 else x[:, 0], sr, subtype="PCM_24"); open(f"{outdir}/{nm}.lead", "w").write(str(int(round(BARLEAD * b * sr)))); open(f"{outdir}/{nm}.txt", "w").write("draft" if nm in pending else tag)
        json.dump(dict(kind=ln["kind"], voice=ln["voice"] or "chant", singer=sang if dryf.endswith(".as.wav") else "", dry=os.path.basename(dryf), chain=used), open(f"{outdir}/{nm}.how", "w"))  # how this line was made: read by `steer.py placed`, for the auditions page and the gate's evidence
    F = clashes(song_path)
    for f in F: print(f"! {f['line']}: '{f['word']}' {f['says']}" + (f". {' or '.join(f['better'])} agrees there" if f["better"] else ""))
    if F: print(f"! {len(F)} sung note{'s' * (len(F) != 1)} do{'es' * (len(F) == 1)} not agree with the track (the key): change them in the song, or let the tool do it: tools/steer.py check {rel(song_path)} --fix")
    five = {(tonic(G["key"])[0] + q) % 12 for q in PENTA[tonic(G["key"])[1]]}
    for ln in L:  # a hand-written line is read for a hook's contour too (the writer's own lines have one)
        for k, s_ in enumerate(ln["syl"] if ln["kind"] == "sung" and ln["feel"] != "chant" else []):
            why = contour([y["midi"][0] for y in s_], stressof(s_), five=five)
            if why: print(f"! {ln['name']}: phrase {k + 1} has no hook's contour: {why}. The person called two lines like it robotic and autotuned. Change its notes, or write feel=chant on the line if it is meant to sit on one note"); break
    if getattr(gate, "took", 0): print(f"gate    every new sound checked in {gate.took:.1f} s")
    held += [n for n in dict.fromkeys(f["line"] for f in F) if n not in held]
    for nm in slower:  # read by `nightingale sing`, which writes the line it just wrote again, slower, and sings it again
        words_ = " ".join(word(y["word"]).replace("/", "") for y in next(l for l in L if l["name"] == nm)["syl"][0] if y["word"] != "_" and not y.get("k"))
        print(f"slower  {nm}: heard as spoken or choppy as sung, which is the writing: too little of the line is long notes at this tempo. The cure is the same words in a slower setting (longer notes, more bars), not another performance: ./nightingale sing \"{words_}\" --name {nm} --slower")
    for nm in held: print(f"held    {nm}: it still fails a check above. Not ready for the person: say so before it is played")
    return pending


def asrange(singer):
    """Where a real singer sings in the clip the re-recording uses (its first 12 seconds): the 5th and 95th percentile of the pitch, as notes. Measured once and kept."""
    import json
    ref = f"{ROOT}/singers/{singer}.wav"; f = f"{ROOT}/build/revoiced/ranges.json"; d = json.load(open(f)) if os.path.exists(f) else {}; k = f"{singer}:{os.path.getsize(ref)}"
    if k not in d:
        import numpy as np, soundfile as sf, warnings
        from scipy.signal import resample_poly
        warnings.filterwarnings("ignore"); import pyworld
        x, sr = sf.read(ref, dtype="float32"); x = (x.mean(1) if x.ndim > 1 else x)[:12 * sr]; g = math.gcd(16000, int(sr)); y = resample_poly(x, 16000 // g, int(sr) // g).astype("f8"); f0, _ = pyworld.harvest(y, 16000, f0_floor=60, f0_ceil=1000, frame_period=10)
        m = 69 + 12 * np.log2(f0[f0 > 0] / 440); d[k] = [float(np.percentile(m, 5)), float(np.percentile(m, 95))] if len(m) > 50 else [0., 127.]
        os.makedirs(os.path.dirname(f), exist_ok=True); json.dump(d, open(f, "w"))
    return d[k]


def asfits(ln, singer=None):
    """Why a line is not re-recorded as the singer it names (or as `singer`), or "". The re-recording was rated 5 on a hook that lay inside what the singer sings in the clip, and "his
    voice sounds like it's cracking" on a line that went a whole tone over it (there a tenth of the vowel frames turned to noise between the harmonics; inside it none did): so a line
    is only re-recorded when its notes lie within the clip's range, give or take a semitone. The sentence names the other singer of that sex when the line fits them."""
    sg = singer or ln["as_"]; lo, hi = asrange(sg); ns = [m for s in ln["syl"] for y in s for m in y["midi"]]
    if max(ns) <= hi + 1 and min(ns) >= lo - 1: return ""
    ot = NEXTTO.get(sg); fits = bool(ot) and os.path.exists(f"{ROOT}/singers/{ot}.wav") and (lambda r: max(ns) <= r[1] + 1 and min(ns) >= r[0] - 1)(asrange(ot))
    return (f"the re-recording as {sg} is not used: the line runs {note(min(ns))} to {note(max(ns))}, and in the clip {sg} sings {note(lo)} to {note(hi)}. Outside that the re-recording breaks up (the person heard it as the voice cracking)"
            + ("" if singer else f". It fits {ot} ({note(asrange(ot)[0])} to {note(asrange(ot)[1])}): as={ot}" if fits else f". Have it written for {sg}: ./nightingale sing \"THE WORDS\" --name {ln['name']} --as {sg}"))


def steady(w):
    """Where a neural voice (as `ncast` describes it) sings steadily, as note numbers: from STEADY semitones under its usual pitch to a semitone under the top of its range."""
    return 69 + 12 * math.log2(w["hz"] / 440) - STEADY - .5, w["range"][1] - 1


def guidekey(ln):
    """How many semitones a line with as=SINGER is moved for the neural voice that performs it (0: sung as written). The written notes are the real singer's; the performer sings
    where it is steady (STEADY), and the re-recording's pitch shift undoes the move. The smallest move that fits is taken; when none fits the whole line, the one that leaves least outside."""
    lo, hi = steady(ncast("", ln["voice"])); ns = [m for s in ln["syl"] for y in s for m in y["midi"]]
    out = lambda t: max(lo - (min(ns) + t), 0) + max(max(ns) + t - hi, 0)
    return min(range(-12, 13), key=lambda t: (round(out(t), 2), abs(t)))


def ride(guide, y, sr, slack=RIDE[0], most=RIDE[1]):
    """A re-recording's level brought back to the performance's own outline where it falls under it. The voice changer sings the voiced consonants between short syllables
    ('from the', 'to the') 8 to 14 dB quieter than the performance it copies, which the gate counts as drops inside a word (choppy). Both outlines are read against their own loud
    level; where the re-recording lies more than `slack` dB under the performance it is lifted by the rest, `most` dB at most, only while the performance itself sounds. Nothing is
    turned down. Returns the sound and the share of its time that was lifted by more than 1 dB."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d as blur
    hop = int(sr * .005); w = 4 * hop; n = (min(len(guide), len(y)) - w) // hop + 1
    if n < 20: return y, 0.
    idx = np.arange(w)[None] + hop * np.arange(n)[:, None]; out = lambda x: blur(10 * np.log10((x[idx] ** 2 * np.hanning(w)[None]).mean(1) + 1e-12), 2); Lg, Ly = out(guide), out(y)
    rg, ry = Lg - np.percentile(Lg, 95), Ly - np.percentile(Ly, 95); g = blur(np.clip(rg - ry - slack, 0, most) * (rg > -30), 3)
    z = y * 10 ** (np.interp(np.arange(len(y)) / sr, (np.arange(n) * hop + 2 * hop) / sr, g) / 20); z *= np.sqrt((y ** 2).mean() / max((z ** 2).mean(), 1e-12))
    return z.astype("f4"), float((g > 1).mean())



def placed(G, name):
    """Where a sung line plays: [(which section line, section name, its first bar, pattern, bars into the section)] for every pattern on the line's track that a section uses."""
    out = []
    for sn, first, bars, k in spans(G):
        for u in G["sections"][k]["uses"]:
            pn = u.split("[")[0]; p = G["patterns"].get(pn)
            if not p or p["track"] != name: continue
            off = 0
            for t in p["steps"]:
                if t.split("%")[0].split("/")[0] == name: break
                off += int(t.split("*")[1]) if t.startswith(".*") else 0 if t == "|" else 1
            out.append((k, sn, first, pn, off // 16))
    return out


def line(song_path, text, who="", as_=None, at=None, bar=None, name=None, level=None, voice=None, bars=None, feel=None, seed=1, once=False, rules=False, spoken=False, repeat=None, slow=None, slower=False, lang=None, accent=None):
    """Words in, a sung line in the song out: the words get a rhythm on the grid and notes in the song's key (as `say` writes them), one of the neural singer's voices is cast from the
    description, and the song gets the `sing` statement, a vox track in front and a pattern in the section asked for (--at SECTION, --bar N, or the first drop). The same name again
    replaces the line and keeps its place, its voice and its track unless they are given anew. Nothing is sung here: the render does that.
    spoken: a chanted line in place of a sung one (the `chant` statement: the words spoken on the beat and on two notes of the key, by the one spoken recipe the person rated 4).
    slow: the setting (1: the song's own time, 2: half time, 4: quarter time; None: what the tempo needs, `slowof`). slower: one setting slower than the line of that name is written
    in now, which is the cure when the gate hears a line as spoken or choppy. A line in a slower setting says so in a comment at the end of its statement (`# in half time`).
    lang: the language of the words (es; None: the language the line of that name has now, else English). The statement then carries lang=es, the syllables and the stress come
    from that language's rules (`wordsin`), and only a voice that has its sounds is cast (`ncast`).
    accent: another way of saying the English words (british, london, latin; -light and -full; off takes it away; None: the accent the line of that name has now). The statement
    then carries accent=NAME: the rhythm and the notes are written as for any English line, and the singer puts the accent's sounds in place of the dictionary's (phones.ACCENT)."""
    import time, unicodedata, subprocess
    t0 = time.time(); G = song(song_path); have = {l["name"]: l for l in sunglines(song_path) + chantlines(song_path)}; kw = "chant" if spoken else "sing"
    name = name or re.sub(r"[^a-z0-9]+", "_", " ".join(re.findall(r"[A-Za-z']+", "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c)))[:3]).lower()).strip("_")[:20] or "line"
    if not re.fullmatch(r"[A-Za-z]\w{0,23}", name): raise ValueError(f"bad name '{name}': a letter, then letters, numbers or _ (24 at most)")
    lang = lang or (have[name].get("lang") if name in have else None) or "en"
    if lang != "en":
        Ln = tongue(lang)["name"]
        if spoken: raise ValueError(f"a chanted line is spoken by an English speech model: --lang {lang} is for sung lines")
    accent = None if accent in ("off", "none", "no") else accent or (have[name].get("accent") if name in have else None)
    if accent:
        Ac_ = accentof(accent)
        if spoken: raise ValueError("a chanted line is spoken by a speech model, which has the accent it has: --accent is for sung lines")
        if lang != "en": raise ValueError(f"an accent is another way of saying English words: a line in {Ln} has none (--accent off takes it away)")
    old = have.get(name); was = placed(G, name) if old else []
    m_ = re.search(r"#.*\bin (half|quarter) time", open(song_path).read().split("\n")[old["no"] - 1]) if old and not spoken and old["kind"] == "sung" else None; now_ = dict(half=2, quarter=4)[m_.group(1)] if m_ else 1
    if slow is not None and int(slow) not in TIMES: raise ValueError("--slow is 1 (the song's own time), 2 (half time) or 4 (quarter time)")
    if (slow or slower) and spoken: raise ValueError("a chanted line is spoken on the beat: --slow and --slower are for sung lines")
    if slower and not old: raise ValueError(f"--slower writes a line of this song again, one setting slower: there is no sung line '{name}' here")
    if slower and now_ >= SLOWEST: raise ValueError(f"'{name}' is already written in {TIMES[now_]}, the slowest setting. Fewer words, or longer notes written by hand (word:NOTE:BEATS), are what is left")
    slow_ = now_ * 2 if slower else int(slow) if slow is not None else None; bars = None if slower else bars
    if old and (old["kind"] == "spoken") != bool(spoken): raise ValueError(f"'{name}' is a {'chanted' if old['kind'] == 'spoken' else 'sung'} line in this song: give this one another name with --name")
    if name in G["tracks"] and not (old and G["tracks"][name]["kind"] == "vox"): raise ValueError(f"the song already has a track called '{name}': give the line another name with --name")
    S = spans(G)
    if at:
        hit = [x for x in S if x[0] == at]
        if not hit: raise ValueError(f"no section '{at}'. Sections: {', '.join(x[0] for x in S)}")
        b0 = hit[0][1]
    elif bar: b0 = home(G, bar)[0]
    elif was: b0 = was[0][2] + was[0][4]
    else: b0 = home(G)[0]
    if spoken:
        words = " ".join(re.findall(r"[A-Za-z']+", text.lower())); rep = int(repeat or (old["repeat"] if old else 4)); desc = " ".join((who or (old["who"] if old else "")).replace('"', "'").split()); need = 2 * rep; sd = int(seed) if int(seed) != 1 else (old["seed"] if old else 3)
        if not words: raise ValueError("give the words to chant")
        if as_ or voice: raise ValueError("a chanted line has one voice, described with --who; --voice and --as are for sung lines")
        stmt = f"chant {name}" + (f' who="{desc}"' if desc else "") + (f" repeat={rep}" if rep != 4 else "") + (f" seed={sd}" if sd != 3 else "") + f" | {words}"
    else:
      if old and not who and not voice: who_ = ncast("", old["voice"], lang, accent); ctl = dict(old["ctl"])
      else: who_ = ncast(who, voice, lang, accent); ctl = {k: num(v) for k, v in who_["ctl"].items()}
      as_ = None if as_ in ("off", "none", "no") else as_ or (old["as_"] if old else None) or who_["via"]
      if as_ and not os.path.exists(f"{ROOT}/singers/{as_}.wav"): raise ValueError(f"no singer '{as_}'. A line can be re-recorded as {', '.join(f'{k} ({v})' for k, v in REVOICE.items())}")
    style = feel if feel in ("robot", "chant") else None if feel else (old.get("feel") if old and not spoken else None)  # what the statement says: robot is the flat pitch effect, chant a line meant to sit on one note
    if feel and feel not in ("robot", "chant", "sung"): raise ValueError("--feel is chant (one or two notes, on purpose), robot (the pitch held flat on every note, as an effect) or sung")
    if not spoken:
        span_, usual_, top_, reg_, rr = who_["range"], 69 + 12 * math.log2(who_["hz"] / 440), who_["top"], who_["notes"], None
        if as_:  # written for the real singer: inside what they sing in the clip the re-recording copies (ASIN past it at most); and inside the performer's steady register too when the two
            # share 7 semitones or more, so the line is sung as written and re-recorded exactly as the recipe rated 5 was. Otherwise the performer sings it moved (guidekey)
            rr = asrange(as_); a_, b_ = rr[0] - ASIN, rr[1] + ASIN; st_ = steady(who_); ia, ib = max(a_, st_[0]), min(b_, st_[1])
            if not reg_ and ib - ia >= 7: a_, b_ = ia, ib
            span_ = (a_ - (.5 if reg_ < 0 else 1.5), b_ + (.5 if reg_ > 0 else 1)); usual_ = (a_ + b_) / 2 + (0 if reg_ else 1); top_ = who_["top"] if a_ + 5 <= who_["top"] <= b_ else None
        R = lines(text, G["bpm"], G["key"], bars, "chant" if style == "chant" else "sung" if feel == "sung" else None, seed, span_, reg_, chords(G), (b0 - 1) * 16, once=once, usual=usual_, rules=rules, around=who_["around"] or bool(as_), Ld=chords(G, True), top=top_, slow=slow_, lang=lang)
    if not spoken: c = R["cands"][0]; syl = R["syl"]; nb = R["bars"]; ph = [phrase(syl, c["steps"], c["notes"], 0, R["feel"], R["slow"])] + ([] if once else [phrase(syl, c["steps"], c["answer"], 4 * nb, R["feel"], R["slow"])]); need = nb * (1 if once else 2)
    if not spoken: stmt = f"sing {name} voice={who_['spec']}" + (f" as={as_}" if as_ else "") + (f" lang={lang}" if lang != "en" else "") + (f" accent={accent}" if accent else "") + (f" feel={style}" if style else "") + "".join(f" {k}={v}" for k, v in ctl.items()) + (f" seed={int(seed)}" if int(seed) != 1 else "") + " | " + " ".join(ph) + (f"  # in {TIMES[R['slow']]}" if R["slow"] > 1 else "")
    T = open(song_path).read().rstrip("\n").split("\n"); body = lambda l: re.sub(r"(^|\s)#.*", "", l); find_ = lambda w, n=None: [i for i, l in enumerate(T) if body(l).split()[:1] == [w] and (n is None or body(l).split()[1:2] == [n])]
    if old: T[find_(kw, name)[0]] = stmt
    if name in G["tracks"]:
        if level is not None: i = find_("track", name)[0]; T[i] = re.sub(r"\s+(level|gain)=\S+", "", T[i]) + f" level={num(float(level))}"
    else:
        i = (find_(kw, name) or [max(find_("track"))])[0]; new = ([] if old else [stmt]) + [f"track {name} vox lead=1 level={num(float(level if level is not None else -9))}"]
        if not old and not have: new.insert(0, "# ---- sung and chanted lines: change a word, a note (word:NOTE:BEATS), a start (@BEAT) or a setting and render; only a line that changed is made again ----")
        T[i + 1:i + 1] = new
    if not was or at or bar:
        for k, sn, first, pn, off in was:  # it moves: the old place goes
            T = [l for l in T if body(l).split()[:2] != ["pattern", pn]]; si = find_("section")
            T[si[k]] = re.sub(rf"\s{re.escape(pn)}(\[[^\]\s]*\])?(?=\s|$)", "", T[si[k]])
        sn, first, sb, k = next(x for x in S if x[1] <= b0 < x[1] + x[2]); off = b0 - first
        if sb > 64: raise ValueError(f"section {sn} is {sb} bars: a pattern can be 64 bars at most. Put the line in a shorter section")
        names_ = set(song_names(T)); pn = next(n for n in [f"{name}_{sn}"[:31], *[f"{name}_{sn}"[:28] + str(i) for i in range(2, 99)]] if n not in names_)
        steps = ([f".*{off * 16}"] if off else []) + [name] + ([f".*{sb * 16 - off * 16 - 1}"] if sb * 16 - off * 16 - 1 else [])
        pi = max(find_("pattern") or find_("track")); T[pi + 1:pi + 1] = [f"pattern {pn} {name} {' '.join(steps)}"]; si = find_("section"); m = re.search(r"(^|\s)#.*", T[si[k]]); cut = m.start() if m else len(T[si[k]])
        T[si[k]] = T[si[k]][:cut].rstrip() + f" {pn}" + T[si[k]][cut:]
        where = f"bar {b0}, " + (f"the first bar of {sn}" if not off else f"bar {off + 1} of {sn}") + f" ({sb} bars)" + (f"; the line lasts {need} bars and rings {off + need - sb} into the next section" if off + need > sb else "")
    else: where = f"bar {b0}, where it was"
    open(song_path, "w").write("\n".join(T) + "\n")
    if not spoken:
        print(f"\"{text}\": {len(syl)} syllables as a {'chant' if R['flat'] else 'sung line'} over {nb} bar{'s' * (nb != 1)} at {num(G['bpm'])} BPM in {G['key']}" + ("" if once else f", answered by a varied repeat ({2 * nb} bars in all)") + f"; rhythm and notes scored {c['score']} of 100")
        print(f"voice   {who_['what']}; the line sits around {note(R['home'])}, {R['homeis'].replace('under where this singer usually sings', f'in the low part of what {as_} sings').replace('over where this singer usually sings', f'in the high part of what {as_} sings').replace('where this singer usually sings', f'in the middle of what {as_} sings') if as_ else R['homeis']}" + (f"; re-recorded as {as_} ({REVOICE.get(as_, 'a real singer nobody has rated yet')})" if as_ else ""))
        if as_:
            new_ = next(l for l in sunglines(song_path) if l["name"] == name); ns = [m for s_ in new_["syl"] for y in s_ for m in y["midi"]]; T = guidekey(new_); was_ = [m for s_ in old["syl"] for y in s_ for m in y["midi"]] if old and old["kind"] == "sung" else []
            print(f"  register     written for {as_}, who sings {note(rr[0])} to {note(rr[1])} in the clip the re-recording copies: the line runs {note(min(ns))} to {note(max(ns))}"
                  + (f". It ran {note(min(was_))} to {note(max(was_))} before: {'the top' if max(was_) > rr[1] + ASIN else 'the bottom'} was outside what {as_} sings, where a re-recording breaks up, so the notes moved" if was_ and (max(was_) > rr[1] + ASIN or min(was_) < rr[0] - ASIN) else "")
                  + (f". {who_['singer']} performs it {abs(T)} semitone{'s' * (abs(T) != 1)} {'higher' if T > 0 else 'lower'}, where that voice is steady, and the re-recording brings it back to these notes (one more singing)" if T else f". {who_['singer']} is steady there, so it is sung as written"))
        if R["slow"] > 1 or slowof(G["bpm"]) > 1 or slower:
            sp_ = 15 * R["slow"] / G["bpm"]; ls = [(c["steps"][i + 1] - c["steps"][i]) * 15 / G["bpm"] for i in range(len(syl))]; lo_ = [x for x, y in zip(ls, syl) if y["stress"] != 2] or ls; hi_ = [x for x, y in zip(ls[:-1], syl) if y["stress"] == 2] or ls
            what_ = f"over {COUNT.get(nb, nb)} bar{'s' * (nb != 1)}: " + (f"unstressed syllables last {min(lo_):.2f} s and up, stressed ones {min(hi_):.2f} s and up, the last word {ls[-1]:.2f} s, and {100 * sum(x for x in ls if x >= STRONG_S - 1e-9) / sum(ls):.0f}% of the singing is on notes of {STRONG_S:.2f} s or more (the hook rated 5: 0.23, 0.47, 1.17 and 74%)")
            if slower: print(f"  tempo        written slower: in {TIMES[R['slow']]}, {what_}. The line as it was written before was heard as spoken or choppy, and the cure is longer notes, not another performance")
            elif R["slow"] == 1: print(f"  tempo        written in the song's own time as asked (--slow 1), {what_}. At {num(G['bpm'])} BPM an 8th note lasts {30 / G['bpm']:.2f} s, and the writer's lines have read as sung only from {WEAK_S:.2f} s up: the gate will say")
            elif slow is not None: print(f"  tempo        written in {TIMES[R['slow']]} as asked, {what_}")
            else: print(f"  tempo        at {num(G['bpm'])} BPM the line is written in {TIMES[R['slow']]}, {what_}. An 8th note lasts {30 / G['bpm']:.2f} s here, and the writer's lines have read as sung only from {WEAK_S:.2f} s up")
        if lang != "en":
            said_ = []; i_ = 0
            while i_ < len(syl): n_ = syl[i_]["of"]; q_ = syl[i_]["word"].split("/"); said_.append("-".join(a_.upper() if y_["stress"] == 2 else a_ for a_, y_ in zip(q_, syl[i_:i_ + n_])) if len(q_) == n_ else syl[i_]["word"]); i_ += n_
            print(f"  language     {Ln} (lang={lang} on the line): the syllables and the stress come from the rules of {Ln} spelling, {' '.join(said_)} (capitals: stressed), and the voice says them with its own {Ln} sounds")
        if accent:  # which sound changed in which word, as this voice has the sounds: the singer's own answer (tools/neural.py accent), since it is the one that chooses them
            ws_ = []; i_ = 0
            while i_ < len(syl): ws_.append(syl[i_]["word"].replace(" ", "_").replace("/", "")); i_ += max(1, syl[i_]["of"])
            q_ = subprocess.run([f"{ROOT}/.venv/bin/python", "tools/neural.py", "accent", accent, " ".join(ws_), who_["spec"]], cwd=ROOT, capture_output=True, text=True); ch_ = next((l[9:] for l in q_.stdout.splitlines() if l.startswith("changed: ")), None)
            print(f"  accent       {Ac_['name']} (accent={accent} on the line): the same words with other sounds, by rule. " + (f"Changed here: {ch_}" if ch_ else f"What changes could not be listed ({(q_.stderr or q_.stdout).strip().splitlines()[-1][:160] if (q_.stderr or q_.stdout).strip() else 'no answer'})"))
        for head, rows in (("honoured", who_["ok"]), ("approximated", who_["near"])):
            for r in rows: print(f"  {head:<13}{r}")
        for r in who_["no"]: print(f"! cannot       {r}")
        if not R["shaped"]: print(f"! notes        no tune with a hook's contour fits here ({contour(c['notes'], [y['stress'] for y in syl], five={(tonic(G['key'])[0] + q) % 12 for q in PENTA[tonic(G['key'])[1]]}) or 'the answer ends where the line does'}): the range or the bass leaves too few notes. Give the line more room (--bars), another place, or say --feel chant if one note is meant" + (f"; or the other singer: --as {NEXTTO[as_]}" if as_ in NEXTTO else ""))
        if style == "robot": print("  effect       feel=robot: the pitch is held flat on every note (heard as autotuned: an effect the person liked once on a man's voice, never the default)")
        if who_["singer"] not in RATED: print(f"! voice        the person has not rated {who_['singer']} 4 or more: put a take on the auditions page before it goes in a track. Rated: {', '.join(RATED)}")
    else:
        print(f"\"{words}\": a chanted line, spoken {rep} time{'s' * (rep != 1)} on the beat at {num(G['bpm'])} BPM in {G['key']} (about {need} bars). It is spoken, not sung: the person rated this recipe 4 once, on one line")
        print("voice   " + (f"described as: {desc}" if desc else "the described voice of the spoken hook rated 4, in a bored, flat delivery") + "; a speech model says the words three times in one breath and the middle one is kept")
        if desc: print("! voice        the person has not rated this described voice: put a take on the auditions page before it goes in a track")
        if not os.path.exists(CHANT) or not os.path.exists(CHANTPY): print("! cannot       make new words here: research/voice/tools/chant.py or its speech model (models/cast) is missing")
    print(f"place   {where}; track {name}" + (f" at level {num(float(level))}" if level is not None else ""))
    if not spoken and as_:
        why = asfits(next(l for l in sunglines(song_path) if l["name"] == name))
        if why: print(f"! as           {why}. Until then it plays in the singer's own voice")
    if keycheck(song_path, name, quiet=True):  # the writer settles every note on the song, so this is rare: it checks its own line as any hand-written one is checked, and corrects it
        left = keycheck(song_path, name, fix=True)
        if left: print(f"! {left} note{'s' * (left != 1)} of '{name}' still do{'es' * (left == 1)} not agree with the track: change them by hand before it is heard")
    else: keycheck(song_path, name)
    stmt = next(l for l in open(song_path).read().split("\n") if l.split()[:2] == [kw, name])
    print(f"wrote   {rel(song_path)} in {time.time() - t0:.1f} s:\n  {stmt}"); return dict(name=name, bar=b0, text=stmt)


def song_names(T):
    """Every pattern name in a song's lines."""
    return [l.split()[1] for l in T if re.sub(r"(^|\s)#.*", "", l).split()[:1] == ["pattern"] and len(l.split()) > 1]


# ---------------------------------------------------------------- command line
VALUED = ("--out", "--bpm", "--key", "--swing", "--range", "--song", "--tol", "--engine", "--feel", "--sound", "--bar", "--voice", "--write", "--seed", "--level", "--rounds", "--hold", "--back", "--oct", "--lines", "--takes", "--who", "--bars", "--as", "--at", "--name", "--line", "--repeat", "--slow", "--lang", "--accent")


def args(a):
    """Plain words and options apart: --name value for the options that take one, --name alone for the rest."""
    pos = []; opt = {}; i = 0
    while i < len(a):
        if a[i] in VALUED:
            if i + 1 >= len(a): raise ValueError(f"{a[i]} needs a value")
            opt[a[i][2:]] = a[i + 1]; i += 2
        elif a[i].startswith("--"): opt[a[i][2:]] = True; i += 1
        else: pos.append(a[i]); i += 1
    return pos, opt


def find(p, kinds=("scores", "songs")):
    """A score or song by path or by name."""
    for f in (p, f"{ROOT}/{p}", *[f"{ROOT}/{d}/{p}{e}" for d in kinds for e in ("", ".txt", ".song")]):
        if os.path.isfile(f): return f
    raise ValueError(f"no file '{p}'")


def main(a):
    pos, o = args(a[1:]); c = a[0] if a else ""
    if c == "fit" and pos:
        span = tuple(midi(x) for x in o["range"].split("-")) if o.get("range") else None
        fit(find(pos[0]), find(pos[1], ("songs", "starters")) if len(pos) > 1 else None, o.get("bpm"), o.get("key"), o.get("swing"), o.get("out"), bool(o.get("half")), bool(o.get("straight")), bool(o.get("snap")), span)
    elif c == "check" and pos and pos[0].endswith(".song"):  # a song: its sung lines against what it plays under them (the key). The gate (tools/ear.py) calls exactly this
        if keycheck(find(pos[0], ("songs", "starters")), o.get("line"), bool(o.get("fix"))): sys.exit(1)
    elif c == "check" and pos:
        bad = check(find(pos[0]), pos[1] if len(pos) > 1 else None, pos[2] if len(pos) > 2 else None, find(o["song"], ("songs", "starters")) if o.get("song") else None, float(o.get("tol", 20)), words=not o.get("fast"), each=bool(o.get("each")))
        print("nothing to fix" if not bad else f"{bad} thing{'s' * (bad != 1)} to fix")
    elif c == "lock" and pos: lock(find(pos[0]), o.get("engine", "neural"), float(o.get("tol", 10)), o.get("feel", "") if o.get("feel") is not True else "", o.get("sound"), o.get("out"), int(o.get("rounds", 5)), o.get("voice"), int(o.get("seed", 1)))
    elif c == "harmony" and len(pos) >= 3: harmony(find(pos[0]), pos[1], pos[2], find(o["song"], ("songs", "starters")) if o.get("song") else None, o.get("bar"), o.get("out"))
    elif c == "double" and len(pos) >= 2: double(find(pos[0]), pos[1], bool(o.get("wide")), o.get("out"), o.get("seed"))
    elif c == "adlibs" and pos: adlibs(find(pos[0]), pos[1] if len(pos) > 1 else None, bool(o.get("write")), o.get("out"))
    elif c == "place" and len(pos) >= 2: place(find(pos[0]), find(pos[1], ("songs", "starters")), o.get("bar"), o.get("write"), float(o.get("level", -11)), o.get("sound"), o.get("back"), bool(o.get("short")))
    elif c == "from" and pos: track(pos[0] if os.path.exists(pos[0]) else f"{ROOT}/{pos[0]}", o.get("out"), not o.get("dry"))
    elif c == "click" and len(pos) >= 4: click(find(pos[0]), pos[1], pos[2], pos[3], find(o["song"], ("songs", "starters")) if o.get("song") else None)
    elif c == "prove": prove(pos[0] if pos else "neural", o.get("voice"), tuple(int(b) for b in o.get("bpm", "128,140").split(",")), int(o.get("oct", 0)), int(o["lines"]) if o.get("lines") else None, int(o.get("takes", 1)))
    elif c == "say" and pos: say(pos[0], o.get("who") or "", find(o["song"], ("songs", "starters")) if o.get("song") else None, o.get("bar"), o.get("bpm"), o.get("key"), int(o["bars"]) if o.get("bars") else None, o.get("feel") if o.get("feel") is not True else None, int(o.get("seed", 1)), int(o.get("takes", 3)), bool(o.get("sing")), o.get("out"), bool(o.get("once")), bool(o.get("rules")), o.get("engine", "neural"), o.get("voice"))
    elif c == "line" and len(pos) >= 2: line(find(pos[0], ("songs",)), pos[1], o.get("who") or "", o.get("as"), o.get("at"), o.get("bar"), o.get("name"), o.get("level"), o.get("voice"), int(o["bars"]) if o.get("bars") else None, o.get("feel") if o.get("feel") is not True else None, int(o.get("seed", 1)), bool(o.get("once")), bool(o.get("rules")), bool(o.get("spoken")), o.get("repeat"), o.get("slow"), bool(o.get("slower")), o.get("lang") if o.get("lang") is not True else None, o.get("accent") if o.get("accent") is not True else None)
    elif c == "lines" and len(pos) >= 2: sung(pos[0], pos[1], bool(o.get("draft")))
    elif c == "placed" and pos:  # for `./nightingale audition line`: NAME, first bar, bars it lasts, seconds a bar, who sings ("tiger as m1"), and the voice alone as it was made (tab-separated)
        import json
        sp_ = find(pos[0], ("songs",)); G = song(sp_); L = sunglines(sp_) + chantlines(sp_); ln = next((l for l in L if l["name"] == pos[1]), None) if len(pos) > 1 else (L[0] if L else None)
        if not ln: raise ValueError(f"no sung or chanted line{' called ' + pos[1] if len(pos) > 1 else ''} in {rel(sp_)}")
        at = placed(G, ln["name"]); vd = f"{ROOT}/build/{setname(sp_)}/vox"; hw = json.load(open(f"{vd}/{ln['name']}.how")) if os.path.exists(f"{vd}/{ln['name']}.how") else dict(dry=f"{ln['name']}.sung.wav") if os.path.exists(f"{vd}/{ln['name']}.sung.wav") else {}
        if not at or not hw: raise ValueError(f"'{ln['name']}' is in no section yet, or was never rendered: render first")
        bars = max(1, math.ceil(max(y["edges"][-1] for s_ in ln["syl"] for y in s_) / 4)) if ln["kind"] == "sung" else ln["repeat"] * chantnotes(G, ln, sp_)["bars"]
        who = (ln["voice"] + (f" as {hw['singer']}" if hw.get("singer") else "")) if ln["kind"] == "sung" else "the chanted line's described voice"
        print("\t".join([ln["name"], str(at[0][2] + at[0][4]), str(bars), num(240 / G["bpm"]), who, f"{vd}/{hw['dry']}"]))
    elif c == "cast" and pos:
        w = cast(pos[0]); print(f"{w['what']} ({w['singer']}), who sings {note(round(w['range'][0]))} to {note(round(w['range'][1]))}; model at step {w['step']}\n  voice who {w['voice']}")
        for h, rows in (("  honoured     ", w["ok"]), ("  approximated ", w["near"]), ("! cannot yet    ", w["no"])):
            for r in rows: print(h + r)
    elif c == "study": study(pos[0] if pos else None)
    elif c == "learn": learn(hold=o.get("hold"), save=not o.get("dry"))
    else: print(__doc__)


if __name__ == "__main__":
    try: main(sys.argv[1:])
    except (ValueError, KeyError, OSError) as e: sys.exit(f"! {e}")
