"""Steering: makes a sung vocal follow a track, the way a producer places a voice. It works on score text, rendered takes and song files, so it serves every singer (neural.py, own.py).
steer.py fit SCORE SONG [--out NEW] [--half] [--straight] [--snap] [--range A3-E5]      a copy of the score on the song's tempo, key, swing and groove
steer.py fit SCORE --bpm N --key "X minor" [--swing N]                                   the same without a song
A score is never changed: every command writes a new one (to songs/, which stays on this computer) and says where.
Numbers are printed with their units; a line that starts with ! is something to fix before the person hears it."""
import copy, math, os, re, sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_k, "2")  # this tool is light on purpose: it runs beside training
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = "C C# D D# E F F# G G# A A# B".split()
SEM = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
SHORT = .15  # seconds: a syllable shorter than this is hard to sing as a word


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
    """For every frame: how sure the ear is that a vowel is sounding, and how sure it is that a vowel opens right there (both 0 to 1)."""
    import numpy as np
    W = ear(); pv = []; pe = []
    def net(h, pre):
        n = sum(k.startswith(pre + "w") for k in W)
        for k in range(n): h = h @ W[f"{pre}w{k}"] + W[f"{pre}b{k}"]; h = np.maximum(h, 0) if k < n - 1 else h
        h = h - h.max(1, keepdims=True); p = np.exp(h); return p / p.sum(1, keepdims=True)
    for a in range(0, len(M), 20000):
        X = (around(M, np.arange(a, min(len(M), a + 20000))) - W["mu"]) / W["sd"]; pv.append(net(X, "k")[:, 1]); pe.append(net(X, "e")[:, 1])
    return np.concatenate(pv), np.concatenate(pe)


def onsets(pv, pe, T, free, band=.15, lam=None):
    """Where each vowel starts. pv, pe: what hear() gives. T: where the score expects each vowel (seconds, in order). free[j]: something that is not a vowel comes before vowel j
    (if not, two vowels run together and the join cannot be timed). The sound is split into not-vowel, vowel, not-vowel ... in the one way that fits the ear best, with every vowel
    starting within `band` seconds of where it was expected. Returns the start of each vowel in seconds and how sure it is (0 to 1)."""
    import numpy as np
    lam = float(ear().get("lam", 1.)) if lam is None else lam
    n = len(T); F = len(pv); K = 2 * n + 1; lv = np.log(np.clip(pv, 1e-4, 1)); ln = np.log(np.clip(1 - pv, 1e-4, 1)); le = lam * np.log(np.clip(pe, 1e-3, 1)); inf = 1e18
    lo = np.zeros(K, int); hi = np.full(K, F); skip = np.zeros(K, bool); odd = np.arange(K) % 2 == 1
    for j in range(n): lo[2 * j + 1] = int(round((T[j] - band) * FPS)); hi[2 * j + 1] = int(round((T[j] + band) * FPS)); skip[2 * j] = j > 0 and not free[j]
    a = max(0, lo[1] - int(.5 * FPS)); z = min(F, hi[K - 2] + int(2 * FPS))  # only the stretch that holds the singing
    D = np.full(K, -inf); D[0] = ln[a]; back = np.zeros((z - a, K), np.int8); sk = np.concatenate([[False], skip[:-1]])
    if lo[1] <= a: D[1] = lv[a]
    for t in range(a + 1, z):
        ok = (t >= lo) & (t <= hi); m1 = np.concatenate([[-inf], D[:-1]]); m2 = np.concatenate([[-inf, -inf], D[:-2]]); m1[~ok] = -inf; m2[~(ok & sk)] = -inf
        m1[odd] += le[t]; m2[odd] += le[t]  # a vowel is entered where the ear hears one open
        c = np.stack([D, m1, m2]); b = c.argmax(0); D = c[b, np.arange(K)] + np.where(odd, lv[t], ln[t]); back[t - a] = b
    k = K - 1 if D[K - 1] >= D[K - 2] else K - 2; start = np.full(K, -1)
    for t in range(z - 1, a, -1):
        b = back[t - a, k]
        if b: start[k] = t; k -= b
    start[k] = a; out = np.full(n, np.nan); sure = np.zeros(n)
    for j in range(n):
        f = start[2 * j + 1]
        if f < 2 or f > F - 3 or not free[j] and j: continue
        w = pe[f - 2:f + 3]; out[j] = ((np.arange(f - 2, f + 3) * w).sum() / w.sum() - .5) / FPS if w.sum() > .3 else (f - .5) / FPS  # the middle of the moment the ear heard it open
        sure[j] = min(1 - pv[max(a, f - 6):f].mean(), pv[f:f + 6].mean(), 1 if w.max() > .25 else .4)
    return out, sure


def gts():
    """The real singers used to teach and test the ear: (singer, song, wav path, sounds, seconds of each)."""
    import json
    D = f"{ROOT}/models/own/data"; meta = f"{D}/dl/gts_en_meta.json"
    if not os.path.exists(meta): raise ValueError("no real singers here: models/own/data/dl/gts_en_meta.json is what `own.py` downloads")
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
        x, sr = sf.read(c[2], dtype="float32"); M = picture(x, sr); e = np.cumsum(c[4]); t = np.arange(len(M)) / FPS; lab = np.array([KIND[p] for p in c[3]])[np.minimum(np.searchsorted(e, t, side="right"), len(e) - 1)]
        st = np.r_[0, e[:-1]]; v = [k for k, p in enumerate(c[3]) if p in VOWELS and k and c[3][k - 1] not in VOWELS]; return M, lab, e, st[v] if v else np.zeros(0)
    X = []; Y = []; Z = []; t0 = time.time()
    for c in tr:
        M, lab, e, vs = read(c)
        if abs(e[-1] - len(M) / FPS) > .3: continue
        near = np.zeros(len(M), bool); opens = np.zeros(len(M), np.int8)
        for b in e[:-1]: near[max(0, int((b - .06) * FPS)):int((b + .06) * FPS) + 1] = True
        for b in vs: f = int(round(b * FPS + .5)); opens[max(0, f - 1):f + 1] = 1  # the two frames either side of the moment it opens
        i = np.flatnonzero(near | (rng.random(len(M)) < .25)); X.append(around(M, i)); Y.append(lab[i]); Z.append(opens[i])
    X = np.concatenate(X); Y = np.concatenate(Y); Z = np.concatenate(Z)
    if len(X) > 520000: i = rng.choice(len(X), 520000, replace=False); X = X[i]; Y = Y[i]; Z = Z[i]
    mu = X.mean(0); sd = X.std(0) + 1e-3; X -= mu; X /= sd; print(f"  {len(X)} frames read in {time.time() - t0:.0f} s ({Z.mean():.0%} of them where a vowel opens); training", flush=True); t0 = time.time()
    W = dict(mu=mu.astype("f4"), sd=sd.astype("f4"), lam=np.float32(1))
    for pre, y, size in (("k", Y, (256, 128)), ("e", Z, (192, 96))):
        net = MLPClassifier(size, batch_size=512, max_iter=40, early_stopping=True, validation_fraction=.05, n_iter_no_change=4, random_state=seed).fit(X, y); L = len(net.coefs_)
        W.update({f"{pre}w{k}": w.astype("f4") for k, w in enumerate(net.coefs_)}, **{f"{pre}b{k}": b.astype("f4") for k, b in enumerate(net.intercepts_)})
        if pre == "k": full = np.zeros((size[-1], len(KINDS)), "f4"); fb = np.full(len(KINDS), -30, "f4"); full[:, net.classes_] = W[f"kw{L - 1}"]; fb[net.classes_] = W[f"kb{L - 1}"]; W[f"kw{L - 1}"] = full; W[f"kb{L - 1}"] = fb
        elif net.coefs_[-1].shape[1] == 1: W[f"ew{L - 1}"] = np.concatenate([np.zeros_like(W[f"ew{L - 1}"]), W[f"ew{L - 1}"]], 1); W[f"eb{L - 1}"] = np.concatenate([[0], W[f"eb{L - 1}"]]).astype("f4")
        print(f"  {'kinds of sound' if pre == 'k' else 'vowel openings'} trained in {time.time() - t0:.0f} s ({net.n_iter_} passes)", flush=True); t0 = time.time()
    del X; global _ear; _ear = W
    # ---- the test: the score is given wrong on purpose (the whole clip up to 60 ms off, each vowel 30 ms more), and the ear has to find where the singer really was
    data = []
    for c in te:
        M, lab, e, _ = read(c)
        if abs(e[-1] - len(M) / FPS) > .3: continue
        pv, pe = hear(M); ph = c[3]; st = np.r_[0, e[:-1]]; v = [k for k, p in enumerate(ph) if p in VOWELS and not (k and ph[k - 1] == p)]
        if v: data.append((pv, pe, np.array([st[k] for k in v]), [k == 0 or ph[k - 1] not in VOWELS for k in v], [KINDS[KIND[ph[k - 1]]] if k else "pause" for k in v], rng.uniform(-.06, .06) + np.clip(rng.normal(0, .03, len(v)), -.08, .08)))
    def test(lam):
        err = []; kind = []; unsure = 0
        for pv, pe, T, free, kd, wrong in data:
            got, sure = onsets(pv, pe, np.sort(T + wrong), free, lam=lam)
            for t, g, s, fr, k in zip(T, got, sure, free, kd):
                if not fr: continue
                if not np.isfinite(g) or s < .5: unsure += 1; continue
                err.append((g - t) * 1000); kind.append(k)
        return np.array(err), np.array(kind), unsure
    rep = lambda e: f"{np.mean(e):+.1f} ms on average, half within {np.median(np.abs(e)):.1f} ms, 90% within {np.percentile(np.abs(e), 90):.0f} ms, mean miss {np.mean(np.abs(e)):.1f} ms"
    best = None
    for lam in (0, .5, 1, 2, 4):
        err, kind, unsure = test(lam); print(f"  weight {lam} on openings: {rep(err)} ({len(err)} vowel starts, {unsure} unsure)")
        if best is None or np.mean(np.abs(err)) < best[0]: best = (np.mean(np.abs(err)), lam)
    W["lam"] = np.float32(best[1]); err, kind, unsure = test(best[1]); print(f"  kept weight {best[1]}. Against the hand-marked start: {rep(err)}")
    for k in KINDS:
        if (kind == k).sum() > 20: print(f"    after a {k:<8}{rep(err[kind == k])}  ({(kind == k).sum()})")
    if save: os.makedirs(os.path.dirname(EAR), exist_ok=True); np.savez(EAR, **W); print(f"  kept in {rel(EAR)}")
    return err


# ---------------------------------------------------------------- command line
VALUED = ("--out", "--bpm", "--key", "--swing", "--range", "--song", "--tol", "--engine", "--feel", "--sound", "--bar", "--voice", "--write", "--seed", "--level", "--rounds", "--hold")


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
    elif c == "learn": learn(hold=o.get("hold"), save=not o.get("dry"))
    else: print(__doc__)


if __name__ == "__main__":
    try: main(sys.argv[1:])
    except (ValueError, KeyError, OSError) as e: sys.exit(f"! {e}")
