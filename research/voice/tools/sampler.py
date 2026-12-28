"""The sampler: a singer assembled in the spectrogram from pieces of real singers' sung recordings. It reads the same scores as own.py and vocal.py.
sampler.py write scores/NAME.txt [--who SINGER[:W,SINGER:W]] [--set key=value,...] [--out SET] [--only SOUND] | line "word:NOTE:BEATS ..." OUT.wav [--bpm N] [--who S] [--set ...]
           | reach SINGER [N] | singers | outline real SINGER [N] | outline take SET SOUND [SINGER] | outline file WAV SCORE SOUND SECONDS_OF_BEAT_0 [SINGER]

What it is (nothing here is learned by us, and nothing is a hand-set formant)
  1. A bank: every syllable an openly published studio singer sang (TEMPORARY/own/data/feat/SINGER: the 128-band spectrogram, the pitch curve and the
     sounds with their times, as own.py prep analysed them). Only studio and open-dataset singers; never H-, WET-, T-, SP- or invented (~) ones.
  2. Choosing: for each syllable of the score, pieces by ONE singer of the same sounds in a like context, sung within `reach` semitones of the wanted
     note and at least as long as needed. A syllable is a head (consonants + the start of the vowel) and a tail (the end of the vowel + consonants):
     one piece gives both when the singer sang that whole syllable, else two pieces meet inside the vowel. The best chain over the line is found at
     once, and pieces that followed each other in the recording cost nothing to join, so whole words and neighbours stay together when they fit.
  3. Joining in the spectrogram: pieces are cut, never stretched past `stretch`; consonants keep the length the singer gave them and the vowel opens on
     the beat; level is evened per piece and tone is matched where two pieces meet inside a vowel.
  4. ONE pitch curve for the line: wherever a piece is long enough it is that singer's own pitch, moved to the written note, not replaced (their
     way into the note, their vibrato and drift); only the joins, the short notes and notes sung over several pitches take the curve of the
     studio's performance model (own.py, `curve=model`) or smoothed notes (`curve=notes`).
  5. Sound: the published pc-nsf-hifigan generator (spectrogram + pitch in, sound out), unchanged.

Dials (each a number; --set key=value,... or `set key=value` lines are not needed in a score)
    who      SINGER or SINGER:W,SINGER:W   whose pieces; two singers are blended in the spectrogram on one timing (default EN-Alto-1)
    bright   dB per octave around 1.5 kHz: + brighter, - darker (tilt)
    breath   0..2   air: pieces the singer sang airier are preferred, and the gaps between harmonics above 1.5 kHz are filled (noise against harmonics)
    size     percent the mouth and throat are made smaller (+) or larger (-): a warp of the frequency axis; 3 to 6 makes another person of the same singer
    vib      0..2   depth of the movement inside held notes (1 = as sung, 0 = none)
    rate     0.7..1.4   speed of that movement (1 = as sung)
    attack   dB the start of every syllable (its consonants and the first 60 ms of its vowel) is raised (+) or softened (-)
    release  dB the last consonant of every word is raised (+) or lowered (-)
    push     ms the whole line sits behind (+) or ahead of (-) the beat;   late  SYLLABLE:MS/SYLLABLE:MS  per syllable (0 = the first), e.g. late=2:15/5:-10
    oct      whole octaves added to every note;   seed  another choice of pieces and another performance of the pitch
    best     N: put the line together N times (seed, seed+1, ...) and keep the take speech-to-text understands best
    lock     N: after singing, hear where every vowel opened (steer.py's timing ruler) and move each syllable by what it missed, N times (write only)
    keep     0..1   how much of each piece's own pitch is kept where the piece is long enough (1 = the singer's own curve moved to the note; 0 = the performance model's curve everywhere)
    curve    model | notes;   tune  0..1 how exactly notes are centred (performance model);   wander  semitones the performance model's curve may sit from the written path (default .7);   reach  semitones a piece may be moved (default 4);
    stretch  how far a vowel may be lengthened (default 1.3);   level  0..1 how much the loudness of whole pieces is evened (default .8);
    even     0..1 how much of each piece's own slow loudness is replaced by one line for the whole phrase (default 1; the flutter stays, and the last note of a phrase keeps its dying away);
    arc      dB the phrase's loudness line falls from its first note to its last (default 1.5);   dip  dB the line may fall through a voiced consonant between two vowels (default 3);   match  0..1 how far each piece's brightness is moved to that singer's usual for that vowel (default .7);
    hear     N: after singing, measure the air in every vowel of the take and correct each toward the middle one of its phrase, N times (default 2);
    air      0..1 how far each vowel's clearness (how deep the valleys between its harmonics are) is moved to the middle one of its phrase (default 1);
    alike    how strongly pieces must be alike in effort and brightness (default 1);   fit  how strongly a piece must have been sung about as long as the note (default 1);
    tone     0..1 how much tone is matched where two pieces meet inside a vowel;   join  what an unrelated join costs against a worse-fitting piece;
    vary     how much chance enters the choice of pieces (default .3; `best` raises it take by take)
    split    what joining two pieces inside a vowel costs against one whole syllable that fits worse (default 3);
    plain    1 = avoid pieces sung falsetto, breathy, pharyngeal, glissando, fry or trill (default), 0 = any
What it keeps: sounds/SET/NAME-v1-1.wav (the file starts at beat 0 of the score, as own.py's), words.json, notes.json and NAME.recipe.json (every
piece: which recording, which frames, how far it was moved). Notes, numbers and what failed: research/voice/notes/sampler.md."""
import glob, json, math, os, pickle, re, sys

ROOT = os.path.abspath(os.path.join(__file__, "../../../.."))  # this file is in research/voice/tools: four steps up is the repository
OWN = f"{ROOT}/models/own"; PY = f"{OWN}/.venv/bin/python"
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{OWN}/.venv"): os.execv(PY, [PY, os.path.abspath(__file__), *sys.argv[1:]])
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), f"{ROOT}/tools"]; os.environ.setdefault("OWN_THREADS", "4")  # the research tools beside this file (own), then the studio's tools (phones, steer, ear)
import numpy as np, soundfile as sf
import own
from own import FPS, PH, VOWS, SR, NMEL, box
from phones import CON, syllables

BANK = f"{ROOT}/models/sampler"  # the index of pieces (made from TEMPORARY, which is only read); never committed
STOPS = own.RELS; DB = math.log(10) / 20; FLOOR = -11.5; DIPS = ("EY", "AY", "OW", "AW", "OY")
AVOID = sum(1 << own.TECH.index(t) for t in ("falsetto", "breathy", "pharyngeal", "glissando", "fry", "trill")); AIRY = 1 << own.TECH.index("breathy")
DIALS = dict(who="EN-Alto-1", bright=0., breath=0., size=0., vib=1., rate=1., attack=0., release=0., push=0., late="", oct=0., seed=1., curve="model", tune=.7,
             best=1., lock=0., vary=.3, even=1., arc=1.5, dip=3., match=.7, air=1., hear=2., alike=1., fit=1., wander=.7, keep=1., split=3., reach=4., stretch=1.3, level=.8, tone=1., join=1., plain=1., wide=40., wpitch=.5)
kind = lambda p: "sil" if p in ("SP", "AP") else "vowel" if p in VOWS else CON[p]["kind"] if p in CON else "other"
allowed = lambda s: not s.startswith(("H-", "WET-", "T-", "SP-", "VS-")) and "~" not in s


# ---------------------------------------------------------------- the bank: every syllable a singer sang
def build(singer):
    """Read a singer's analysed clips and list every syllable: where its consonants and vowel are, what came before and after, its pitch, length, level."""
    if not allowed(singer): raise ValueError(f"'{singer}' is not a studio or open-dataset singer with words: the sampler does not use it")
    U = []; clips = []
    for f in sorted(glob.glob(f"{own.FEAT}/{singer}/*.npz")):
        z = np.load(f)
        if ("lang" in z.files and str(z["lang"]) != "en") or ("wet" in z.files and bool(z["wet"])) or "word" not in z.files: continue
        seq = [PH[i] for i in z["seq"]]; idx = z["idx"].astype(int); word = z["word"]; f0 = z["f0"]; n = len(f0)
        if len(seq) != len(word) or any(p not in CON and p not in VOWS and p not in ("SP", "AP") for p in seq): continue
        st = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan); sti = 69 + 12 * np.log2(own.interp_f0(f0) / 440); fast = sti - box(sti, 21); en = z["en"]; tl_ = z["tilt"]; br = z["br"]; tech = z["tech"]; mel = own.zmel(f, z)
        rel = np.load(f[:-4] + ".rel.npy") if os.path.exists(f[:-4] + ".rel.npy") else None
        A = np.searchsorted(idx, np.arange(len(seq)), "left"); E = np.searchsorted(idx, np.arange(len(seq)), "right"); ci = len(clips); clips.append(os.path.relpath(f, own.FEAT)[:-4]); j = 0
        while j < len(seq):
            if seq[j] in ("SP", "AP"): j += 1; continue
            k = j
            while k < len(seq) and word[k] == word[j] and seq[k] not in ("SP", "AP"): k += 1
            ph = []; span = []  # one vowel sung over several notes is written once per note: it is one syllable
            for q in range(j, k):
                if ph and seq[q] == ph[-1] and seq[q] in VOWS: span[-1][1] = q + 1
                else: ph.append(seq[q]); span.append([q, q + 1])
            try: sy = syllables(ph)
            except ValueError: j = k; continue
            c = 0
            for on, v, co in sy:
                o = span[c:c + len(on)]; vv = span[c + len(on)]; cc = span[c + len(on) + 1:c + len(on) + 1 + len(co)]; c += len(on) + 1 + len(co)
                q0 = (o or [vv])[0][0]; q1 = (cc or [vv])[-1][1]; va, ve = int(A[vv[0]]), int(E[vv[1] - 1]); s = st[va:ve]; ok = np.isfinite(s)
                if ve - va < 3 or ok.mean() < .7 or any(E[a] - A[a] < 1 for a in range(q0, q1)): continue
                m = np.asarray(mel[va + (ve - va) // 4:ve - (ve - va) // 4 or ve], "f4").mean(0); tim = m.reshape(16, 8).mean(1); last = cc[-1][0] if cc else -1
                U.append(dict(c=ci, on=tuple(on), v=v, co=tuple(co), ons=[(int(A[a]), int(E[b - 1])) for a, b in o], cos=[(int(A[a]), int(E[b - 1])) for a, b in cc], va=va, ve=ve, q0=q0, q1=q1,
                              pv=seq[q0 - 1] if q0 else "SP", nx=seq[q1] if q1 < len(seq) else "SP", st=float(np.median(s[ok])), sp=float(np.percentile(s[ok], 90) - np.percentile(s[ok], 10)), L=ve - va,
                              lev=float(np.median(en[va:ve])), br=float(np.nanmedian(br[va:ve])) if np.isfinite(br[va:ve]).any() else 0., tech=int(np.bitwise_or.reduce(tech[va:ve].astype(int))), nn=vv[1] - vv[0],
                              tim=(tim - tim.mean()).astype("f4"), vd=float(fast[va:ve].std()), ti=float(np.median(tl_[va:ve])), rel=bool(rel is not None and last >= 0 and seq[last] in STOPS and rel[A[last]:E[last]].any()), n=n))
            j = k
    if not U: raise ValueError(f"no analysed English recordings of '{singer}' in {os.path.relpath(own.FEAT, ROOT)}")
    return dict(singer=singer, U=U, clips=clips, lev0=float(np.median([u["lev"] for u in U])), br0=float(np.median([u["br"] for u in U])))


_B = {}; _C = {}
def bank(singer):
    if singer not in _B:
        p = f"{BANK}/index/{singer}-3.pkl"
        if os.path.exists(p): B = pickle.load(open(p, "rb"))
        else: B = build(singer); os.makedirs(os.path.dirname(p), exist_ok=True); pickle.dump(B, open(p, "wb"))
        B.update(head={}, tail={}, vow={}, con={}); by = {}
        for u in B["U"]: by.setdefault(u["v"], []).append((u["lev"], u["ti"], u["br"]))
        B["levv"] = {v: float(np.median([a[0] for a in x])) for v, x in by.items()}; B["tiv"] = {v: float(np.median([a[1] for a in x])) for v, x in by.items()}; B["brv"] = {v: float(np.median([a[2] for a in x])) for v, x in by.items()}  # each vowel's usual loudness and brightness in this singer: an ee is quieter than an ah at the same effort
        for i, u in enumerate(B["U"]):
            B["head"].setdefault((u["on"], u["v"]), []).append(i); B["tail"].setdefault((u["v"], u["co"]), []).append(i); B["vow"].setdefault(u["v"], []).append(i)
            for w in ("on", "co"):
                for j, c in enumerate(u[w]): B["con"].setdefault((c, w), []).append((i, j))
        _B[singer] = B
    return _B[singer]


def clip(B, c):
    """One recording's spectrogram and its pitch in semitones, split into what moves slowly and what moves fast (vibrato, flutter)."""
    k = (B["singer"], c)
    if k not in _C:
        f = f"{own.FEAT}/{B['clips'][c]}.npz"; z = np.load(f); st = 69 + 12 * np.log2(own.interp_f0(z["f0"]) / 440); slow = box(st, 21); _C[k] = dict(mel=own.zmel(f, z), slow=slow.astype("f4"), fast=(st - slow).astype("f4"), en=box(z["en"], 7).astype("f4"))
    return _C[k]


# ---------------------------------------------------------------- choosing pieces
PLACE = dict(P=0, B=0, M=0, F=0, V=0, W=0, T=1, D=1, N=1, S=1, Z=1, L=1, TH=1, DH=1, R=2, SH=2, ZH=2, CH=2, JH=2, Y=3, K=4, G=4, NG=4, HH=5)
def ctx(a, b, w):
    """How unlike two neighbouring sounds are: a vowel is coloured by what it touches, most of all by where in the mouth that is made, and a glide (y w r l) colours it for longest."""
    if a == b or kind(a) == kind(b) == "sil": return 0.
    if a in PLACE and b in PLACE: c = (.3 if kind(a) == kind(b) else .5) if PLACE[a] == PLACE[b] else .7 if kind(a) == kind(b) else 1.
    else: c = .5 if kind(a) == kind(b) else 1.
    return w * max(c, 1.2 if a in "YWRL" else 0.)


def cands(B, t, side, D, rng):
    """Pieces that can give one half of a syllable: (cost, piece, how many of its own consonants on that side are used)."""
    U = B["U"]; want = t["on"] if side == "H" else t["co"]; pool = []
    edge = (side == "H" and t["pv"] == "SP" and t["on"][:1] == ("HH",))  # a phrase that starts on an h needs one that started a phrase: an h after a vowel is that vowel, whispered
    near = lambda ids: any(abs(U[i]["st"] - t["m"]) <= D["reach"] and (not edge or U[i]["pv"] in ("SP", "AP")) for i in ids)
    levels = [(want, len(want), 0.)] + ([(want[-1:] if side == "H" else want[:1], 1, 2.5)] if len(want) > 1 else []) + [(None, 0, 3.5)]
    for cons, n_own, pen in levels:  # the whole half as the singer sang it; else (only when no such piece lies within reach) its nearest consonant; else the vowel alone, its consonants borrowed
        ids = B["vow"].get(t["v"], []) if cons is None else B["head"].get((cons, t["v"]), []) if side == "H" else B["tail"].get((t["v"], cons), [])
        if cons is None and want == (): continue
        pool += [(i, n_own, pen) for i in ids]
        if near(ids): break
    if not pool: raise ValueError(f"{B['singer']} never sang the vowel {t['v']} (in '{t['word']}')")
    out = []; avoid = AVOID if D["plain"] else 0
    for i, n_own, pen in pool:
        u = U[i]; dp = u["st"] - t["m"]; c = pen + D["wpitch"] * max(0., abs(dp) - 1.) ** 1.5 + (60. if abs(dp) > D["reach"] else 0.)
        wa = 3. if len(u["on" if side == "H" else "co"]) > n_own else 1.5  # a vowel taken without its own consonant still carries that consonant's colour at its edge
        # what lay beyond the piece matters most at the edges of a phrase (a piece that began after a silence begins cleanly; one that ended a phrase dies away as a voice does), and before an h, which takes the shape of the vowel in front of it
        if side == "H": c += ctx(u["on"][-1] if u["on"] else u["pv"], t["on"][-1] if t["on"] else t["pv"], wa) + ctx(u["pv"], t["pv"], 2.5 if t["pv"] == "SP" or t["on"][:1] == ("HH",) else .5)
        else: c += ctx(u["co"][0] if u["co"] else u["nx"], t["co"][0] if t["co"] else t["nx"], wa) + ctx(u["nx"], t["nx"], 2.5 if t["nx"] == "SP" else .5)
        if len(t["notes"]) == 1: c += .6 * max(0., u["sp"] - 1.5) + 2. * (u["nn"] > 1)
        c += .12 * max(0, sum(z - a for a, z in (u["ons"][len(u["ons"]) - n_own:] if side == "H" else u["cos"][:n_own])) - (t["room_on"] if side == "H" else t["room_co"]))  # consonants longer than the line has room for would have to be squeezed
        c += 1.5 * bool(u["tech"] & avoid & ~(AIRY if D["breath"] > 0 else 0)) + D["alike"] * (.2 * abs(u["lev"] - B["levv"][u["v"]]) + .15 * abs(u["ti"] - B["tiv"][u["v"]]) + .3 * abs(u["br"] - B["brv"][u["v"]])) - .25 * D["breath"] * float(np.clip(u["br"] - B["brv"][u["v"]], -6, 6))
        if t["L"] >= 40 and D["vib"] > 0: c += 2. * float(np.clip(1 - u["vd"] / (.2 * min(D["vib"], 1.5)), 0, 1))  # a held note: a piece whose pitch really moved (vibrato, drift), not a straight tone
        if side == "T" and t["rest"] and t["co"] and t["co"][-1] in STOPS and n_own == len(t["co"]): c += 1.5 * (not u["rel"])  # a word that ends a phrase on a stop: a piece whose stop was really released
        out.append((c + rng.random() * D["vary"], i, n_own))
    out.sort(); return out[:int(D["wide"])]


def choose(B, T, D, rng):
    """The cheapest chain of pieces for the whole line (heads and tails in turn)."""
    U = B["U"]; S = [cands(B, t, s, D, rng) for t in T for s in "HT"]; td = lambda a, b: float(np.sqrt(((a["tim"] - b["tim"]) ** 2).mean())); rl = lambda u: u["lev"] - B["levv"][u["v"]]; rt = lambda u: u["ti"] - B["tiv"][u["v"]]; rb = lambda u: u["br"] - B["brv"][u["v"]]
    def length(have, need):
        if have >= need: return D["fit"] * math.log2(have / need)  # a note wants a piece that was sung about that long: a short one cut from a long held note carries the long note's slow swell and its dying away
        r = need / max(have, 1); return 3 * math.log2(r) + (60. if r > D["stretch"] else 0.) + (4. if need >= 40 else 0.)  # a held note wants a piece that was really held
    def inner(a, b, t):
        h, e = U[a[1]], U[b[1]]; need = max(3, t["span"] - sum(z - q for q, z in e["cos"][:b[2]]) - int(sum(own.DUR0[c] for c in t["co"][b[2]:]) * FPS))  # the vowel's room once this piece's own consonants are in
        if a[1] == b[1]: return length(h["L"], need)
        return D["split"] + length(.6 * h["L"] + .45 * e["L"] if t["v"] in DIPS else h["L"] + e["L"] - 4, need) + .3 * abs(h["st"] - e["st"]) + td(h, e) + .05 * abs(h["lev"] - e["lev"])
    def outer(a, b, t, t1):
        e, h = U[a[1]], U[b[1]]
        if e["c"] == h["c"] and h["q0"] == e["q1"] and a[2] == len(e["co"]) == len(t["co"]) and b[2] == len(h["on"]) == len(t1["on"]) and not t["rest"]: return 0.  # they followed each other in the recording
        return D["join"] * (.2 if t["rest"] else 1.) + .12 * abs((t["m"] - e["st"]) - (t1["m"] - h["st"])) + D["alike"] * (.12 * abs(rl(e) - rl(h)) + .08 * abs(rt(e) - rt(h)) + .2 * abs(rb(e) - rb(h)))  # neighbours alike in effort and brightness, each against what is usual for its vowel
    best = np.array([c[0] for c in S[0]]); back = []
    for i in range(1, len(S)):
        t = T[i // 2]; tr = np.array([[inner(a, b, t) if i % 2 else outer(a, b, T[i // 2 - 1], t) for b in S[i]] for a in S[i - 1]]); tot = best[:, None] + tr
        back.append(tot.argmin(0)); best = tot.min(0) + np.array([c[0] for c in S[i]])
    j = int(best.argmin()); path = [j]
    for bk in reversed(back): j = int(bk[j]); path.append(j)
    path = path[::-1]; return [(S[2 * k][path[2 * k]][1:], S[2 * k + 1][path[2 * k + 1]][1:]) for k in range(len(T))], float(best.min())


def extra(B, c, where, near):
    """A consonant the chosen piece does not have (part of a cluster the singer never sang before that vowel): the same consonant from elsewhere."""
    U = B["U"]; w = where if (c, where) in B["con"] else "co" if where == "on" else "on"; L = B["con"].get((c, w))  # w: where in its own syllable the borrowed consonant sat
    if not L: raise ValueError(f"{B['singer']} never sang the sound {c}")
    def cost(x):
        u = U[x[0]]; j = x[1]; nb = (u[w][j + 1] if j + 1 < len(u[w]) else u["v"] if w == "on" else u["nx"]) if where == "on" else (u[w][j - 1] if j else u["v"] if w == "co" else u["pv"])
        return ctx(nb, near, 1.) + .05 * abs(u["lev"] - B["lev0"])
    i, j = min(L[:600], key=cost); u = U[i]; a, e = u[w + "s"][j]; return dict(u=i, c=u["c"], a=a, e=e, ph=c)


# ---------------------------------------------------------------- the line: targets, layout in frames, the spectrogram
def targets(syl, lead):
    T = []; n = 0
    for k, y in enumerate(syl):
        nx = syl[k + 1] if k + 1 < len(syl) and abs(syl[k + 1]["t"] - y["t"] - y["d"]) < .02 else None; pv = syl[k - 1] if k and abs(syl[k - 1]["t"] + syl[k - 1]["d"] - y["t"]) < .02 else None
        est = sum(own.DUR0[c] for c in y["co"]) + (sum(own.DUR0[c] for c in nx["on"]) if nx else 0); n += 1; span = int(round((y["d"] - (sum(min(own.DUR0[c], .3 * y["d"] / max(1, len(nx["on"]))) for c in nx["on"]) if nx else 0)) * FPS))
        wend = n >= y.get("word", "").count("/") + 1 or k + 1 == len(syl) or syl[k + 1].get("word") != y.get("word"); n = 0 if wend else n
        T.append(dict(on=tuple(y["on"]), v=y["v"], co=tuple(y["co"]), m=float(y["notes"][0][0]), notes=y["notes"], L=max(3, int(round((y["d"] - .8 * est) * FPS))), span=span, room_on=int(.4 * pv["d"] * FPS) if pv else 99, room_co=int(.3 * y["d"] * FPS) if nx else 99, rest=nx is None, pv=(pv["co"][-1] if pv["co"] else pv["v"]) if pv else "SP",
                      nx=(nx["on"][0] if nx["on"] else nx["v"]) if nx else "SP", t=y["t"], d=y["d"], vel=y.get("vel", 0), word=y.get("word", ""), wend=wend))
    return T


def spread(a, e, n):
    """n places inside a piece of e - a frames: its edges at their own speed, the middle stretched or, for a stop, the end kept."""
    L = e - a; k = min(4, L // 3)
    return np.interp(np.arange(n), [0, k, n - 1 - k, n - 1], [a, a + k, e - 1 - k, e - 1]) if n >= 6 and L >= 3 and n > L else np.linspace(a, e - 1, n) if n > 1 else np.array([(a + e - 1) / 2])


def layout(B, T, plan, D, lead, fixed=None):
    """Where every piece goes: the vowel of each syllable opens on its beat, consonants keep the length the singer gave them (shortened only when a
    syllable is too crowded), the vowel is cut to fill the rest. Returns the segments in order and, per syllable, the frames its vowel starts and ends."""
    U = B["U"]; late = dict((int(a), float(b)) for a, b in (x.split(":") for x in str(D["late"]).split("/") if x)); N = len(T); ON = []; CO = []
    for k, (t, (h, e)) in enumerate(zip(T, plan)):
        uh, ut = U[h[0]], U[e[0]]; n = h[1]; own_on = [dict(u=h[0], c=uh["c"], a=a, e=z, ph=p) for (a, z), p in zip(uh["ons"][len(uh["ons"]) - n:], uh["on"][len(uh["on"]) - n:])] if n else []
        miss = t["on"][:len(t["on"]) - n]; ON.append([extra(B, c, "on", (miss[i + 1:] + own_on_ph(own_on) + (t["v"],))[0]) for i, c in enumerate(miss)] + own_on)
        n = e[1]; own_co = [dict(u=e[0], c=ut["c"], a=a, e=z, ph=p) for (a, z), p in zip(ut["cos"][:n], ut["co"][:n])]; miss = t["co"][n:]
        CO.append(own_co + [extra(B, c, "co", ((t["v"],) + tuple(x["ph"] for x in own_co) + miss[:i])[-1]) for i, c in enumerate(miss)])
    Vs = [int(round((lead + t["t"] + (D["push"] + late.get(k, 0.)) / 1000) * FPS)) for k, t in enumerate(T)]; ln = lambda L: [x["e"] - x["a"] for x in L]
    onl = [ln(x) for x in ON]; col = [ln(x) for x in CO]
    if fixed: onl, col = fixed["onl"], fixed["col"]
    Ve = []
    for k, t in enumerate(T):
        end = Vs[k + 1] if not t["rest"] else int(round((lead + t["t"] + t["d"]) * FPS)); tot = sum(col[k]) + (sum(onl[k + 1]) if not t["rest"] else 0); lmin = min(6, max(3, (end - Vs[k]) // 2))
        if not fixed and not t["rest"] and tot > .45 * (end - Vs[k]):  # fast singing: the silence inside a stop gives way first (its burst stays), as it does when people sing fast
            cap = max(4, int(round(.45 * (end - Vs[k]) / max(1, len(col[k]) + len(onl[k + 1])))))
            col[k] = [min(x, cap) if c["ph"] in STOPS else x for x, c in zip(col[k], CO[k])]; onl[k + 1] = [min(x, cap) if c["ph"] in STOPS else x for x, c in zip(onl[k + 1], ON[k + 1])]; tot = sum(col[k]) + sum(onl[k + 1])
        if not fixed and end - Vs[k] - tot < lmin and tot:  # still crowded: every consonant gives way, down to half its length
            q = max(.45, (end - Vs[k] - lmin) / tot); col[k] = [max(1, int(round(x * q))) for x in col[k]]
            if not t["rest"]: onl[k + 1] = [max(1, int(round(x * q))) for x in onl[k + 1]]
        Ve.append(max(Vs[k] + 2, end - sum(col[k]) - (sum(onl[k + 1]) if not t["rest"] else 0)))
    segs = []
    def con(x, n, A, k, w):
        L = x["e"] - x["a"]; P = np.arange(x["a"], x["e"], dtype="f8") if n == L else np.arange(x["e"] - n, x["e"], dtype="f8") if n < L and x["ph"] in STOPS else spread(x["a"], x["e"], n)
        segs.append(dict(A=A, P=P, c=x["c"], u=x["u"], lo=x["a"], hi=x["e"] - 1, k=k, w=w, ph=x["ph"])); return A + n
    for k, (t, (h, e)) in enumerate(zip(T, plan)):
        A = Vs[k] - sum(onl[k])
        for x, n in zip(ON[k], onl[k]): A = con(x, n, A, k, "on")
        uh, ut = U[h[0]], U[e[0]]; L = Ve[k] - Vs[k]; v = lambda i, P, A, tone=None: segs.append(dict(A=A, P=np.asarray(P, "f8"), c=U[i]["c"], u=i, lo=U[i]["va"], hi=U[i]["ve"] - 1, k=k, w="v", ph=t["v"], tone=tone))
        if h[0] == e[0]:
            if uh["L"] > L and (L < 24 or uh["L"] <= 1.3 * L) and uh["L"] <= 2.5 * L: v(h[0], np.linspace(uh["va"], uh["ve"] - 1, L), Vs[k])  # a short vowel from a somewhat longer one: all of it, passing faster (its way in and out stay whole)
            elif uh["L"] > L: a1 = (L + 1) // 2; v(h[0], uh["va"] + np.arange(a1), Vs[k]); v(h[0], uh["ve"] - (L - a1) + np.arange(L - a1), Vs[k] + a1)  # cut: the real start and the real end, the middle left out
            else: v(h[0], spread(uh["va"], uh["ve"], L), Vs[k])
        else:
            # two pieces meet inside the vowel. Where: at the frame pair that sounds most alike, each piece staying inside its own vowel; a gliding vowel
            # (ay, ey, ow, aw, oy) is held on its first sound and glides late, so the head gives only its first 60% and the tail only its last 45%
            gain = lambda u: DB * D["level"] * float(np.clip(B["levv"][u["v"]] - u["lev"], -9, 9)); dip = t["v"] in DIPS; Mh = clip(B, uh["c"])["mel"]; Mt = clip(B, ut["c"])["mel"]
            hmax = max(2, int(.6 * uh["L"]) if dip else uh["L"] - 2); tmax = max(2, int(.45 * ut["L"]) if dip else ut["L"] - 2); lo_ = max(2, L - tmax); hi_ = min(L - 2, hmax)
            if lo_ <= hi_:
                c1 = np.arange(lo_, hi_ + 1); dd = ((np.asarray(Mh[uh["va"] + c1 - 1], "f4") + gain(uh) - np.asarray(Mt[ut["ve"] - (L - c1)], "f4") - gain(ut)) ** 2).mean(1); n1 = int(c1[dd.argmin()])
            else: n1 = int(np.clip(L - min(tmax, L - 1) if dip else round(L * uh["L"] / (uh["L"] + ut["L"])), 1, L - 1))
            n2 = L - n1; P1 = uh["va"] + np.arange(n1) if n1 <= hmax else spread(uh["va"], uh["va"] + hmax, n1); P2 = ut["ve"] - n2 + np.arange(n2) if n2 <= tmax else spread(ut["ve"] - tmax, ut["ve"], n2)
            m1 = np.asarray(Mh[np.clip(np.round(P1[-3:]).astype(int), 0, uh["n"] - 1)], "f4").mean(0); m2 = np.asarray(Mt[np.clip(np.round(P2[:3]).astype(int), 0, ut["n"] - 1)], "f4").mean(0)
            d = box((m2 + gain(ut)) - (m1 + gain(uh)), 15) * D["tone"] / 2  # the broad difference in tone where the two meet, after levels are evened: each side moves half way toward the other
            v(h[0], P1, Vs[k], (d, np.clip(1 - (n1 - 1 - np.arange(n1)) / 8, 0, 1))); v(e[0], P2, Vs[k] + n1, (-d, np.clip(1 - np.arange(n2) / 8, 0, 1)))
        A = Ve[k]
        for x, n in zip(CO[k], col[k]): A = con(x, n, A, k, "co")
    for i, s in enumerate(segs):  # how each piece meets its neighbours: nothing to do where the recording simply continues, a short crossfade elsewhere, the real decay at a silence
        u = U[s["u"]]; p = segs[i - 1] if i and segs[i - 1]["A"] + len(segs[i - 1]["P"]) == s["A"] else None; q = segs[i + 1] if i + 1 < len(segs) and s["A"] + len(s["P"]) == segs[i + 1]["A"] else None
        same = lambda a, b: a["c"] == b["c"] and abs(a["P"][-1] + 1 - b["P"][0]) < .01
        vo = lambda a: a["w"] == "v" or kind(a["ph"]) in ("nasal", "glide") or a["ph"] in ("V", "DH", "Z", "ZH")  # voiced all through: two such sounds from different recordings cross over 45 ms, anything else over 23
        s["xl"] = 0 if p and same(p, s) else 4 if p and vo(p) and vo(s) else 2 if p else 3; s["xr"] = 0 if q and same(s, q) else 4 if q and vo(q) and vo(s) else 2 if q else 6
        if not p and u["pv"] == "SP" and s["P"][0] <= (u["ons"][0][0] if u["ons"] else u["va"]): s["lo"] = max(0, s["lo"] - 4)
        if not p and u["pv"] not in ("SP", "AP"): s["fade"] = len(s["P"]) if s["ph"] == "HH" else min(len(s["P"]), max(3, len(s["P"]) // 2) if s["w"] == "on" else 3)  # a phrase begins on a piece that did not begin one: its first frames still carry the end of the sound before it, so it fades in
        if not q and u["nx"] in ("SP", "AP") and s["P"][-1] >= (u["cos"][-1][1] if u["cos"] else u["ve"]) - 1: s["hi"] = min(u["n"] - 1, s["hi"] + 6)
        s["g"] = DB * (D["level"] * float(np.clip(B["levv"][u["v"]] - u["lev"], -9, 9)) + 2. * T[s["k"]]["vel"]); s["lv0"] = B["levv"][u["v"]] + 2. * T[s["k"]]["vel"]; s["end"] = u["nx"] in ("SP", "AP")
        s["tilt"] = D["match"] * float(np.clip(B["tiv"][u["v"]] - u["ti"], -8, 8)) if s["w"] == "v" or s["ph"] in VOICED else 0.  # brightness: this piece's highs against its lows, moved toward the singer's usual for that vowel, so neighbours do not switch tone
    run = []  # syllable k runs on into k+1 as it did in the recording, over the same interval: the singer's real move between the two notes can be kept
    for k in range(N - 1):
        e, h = plan[k][1], plan[k + 1][0]; ue, uh = U[e[0]], U[h[0]]
        run.append(ue["c"] == uh["c"] and uh["q0"] == ue["q1"] and e[1] == len(ue["co"]) == len(T[k]["co"]) and h[1] == len(uh["on"]) == len(T[k + 1]["on"]) and not T[k]["rest"] and abs((uh["st"] - ue["st"]) - (T[k + 1]["m"] - T[k]["m"])) <= .5)
    for s in segs:  # the piece's own pitch is kept (moved to the written note) inside a vowel that is long enough and sung on one note, and across real runs; elsewhere the line's curve comes from the performance model
        k = s["k"]; t = T[k]; hu = U[plan[k][0][0]]; tu = U[plan[k][1][0]]
        if s["w"] == "v": ok = Ve[k] - Vs[k] >= 10 and len(t["notes"]) == 1 and U[s["u"]]["nn"] == 1 and (Ve[k] - Vs[k] >= 24 or U[s["u"]]["sp"] <= 1.2) and (Ve[k] - Vs[k] >= 40 or U[s["u"]]["L"] <= 1.6 * (Ve[k] - Vs[k])); s["ctr"] = U[s["u"]]["st"]  # not a short piece that was sliding between two notes of its own song, and not a short note cut out of a long held one (it would carry the long note's slow way in and its fall)
        elif s["w"] == "on": ok = k > 0 and run[k - 1] and s["u"] == plan[k][0][0]; s["ctr"] = hu["st"]
        else: ok = k < N - 1 and run[k] and s["u"] == plan[k][1][0]; s["ctr"] = tu["st"]
        s["pw"] = float(ok); s["shift"] = t["m"] - s["ctr"]
    return segs, Vs, Ve, dict(onl=onl, col=col)


def own_on_ph(L): return tuple(x["ph"] for x in L)


def lay(B, segs, n, D):
    """The pieces written into one spectrogram, with the fast pitch movement each one carries (semitones around its own slow pitch)."""
    mel = np.zeros((n, NMEL), "f4"); ws = np.zeros(n, "f4"); P4 = np.zeros((6, n), "f4"); lab = np.zeros(n, "i1"); syl = np.full(n, -1, "i4")  # P4: the piece's slow pitch, its fast movement, how far it is moved to the note, whether its own pitch is kept
    for s in segs:
        C = clip(B, s["c"]); P = s["P"]; xl, xr = s["xl"], s["xr"]; ext = np.clip(np.concatenate([P[0] - np.arange(xl, 0, -1), P, P[-1] + np.arange(1, xr + 1)]), s["lo"], s["hi"])
        w = np.concatenate([(np.arange(xl) + 1) / (xl + 1), np.ones(len(P)), np.arange(xr, 0, -1) / (xr + 1)]).astype("f4"); a0 = s["A"] - xl; i0 = max(0, a0); i1 = min(n, a0 + len(ext)); o = i0 - a0
        if i1 <= i0: continue
        lo = np.floor(ext).astype(int); hi = np.minimum(lo + 1, len(C["mel"]) - 1); fr = (ext - lo)[:, None].astype("f4"); m = np.asarray(C["mel"][lo], "f4") * (1 - fr) + np.asarray(C["mel"][hi], "f4") * fr + s["g"]
        if s.get("tone") is not None: m[xl:xl + len(P)] += s["tone"][1][:, None] * s["tone"][0][None]
        if s["tilt"]: m += DB * s["tilt"] * TILT()[None]
        if s.get("fade"): m[:xl + s["fade"]] += DB * np.linspace(-40 if s["ph"] == "HH" else -30, 0, xl + s["fade"], endpoint=False)[:, None]
        pf = ext if s["w"] != "v" or D["rate"] == 1 else np.clip(P[0] + (ext - P[0]) * D["rate"], s["lo"], s["hi"]); f = np.interp(pf, np.arange(len(C["fast"])), C["fast"])
        q = np.stack([np.interp(ext, np.arange(len(C["slow"])), C["slow"]), f, np.full(len(ext), s["shift"]), np.full(len(ext), s["pw"]), np.interp(ext, np.arange(len(C["en"])), C["en"]) + s["g"] / DB - s["lv0"], np.full(len(ext), float(s["end"]))]) * w[None]
        mel[i0:i1] += (m * w[:, None])[o:o + i1 - i0]; ws[i0:i1] += w[o:o + i1 - i0]; P4[:, i0:i1] += q[:, o:o + i1 - i0]
        a = max(0, s["A"]); z = min(n, s["A"] + len(P)); lab[a:z] = dict(on=1, v=2, co=3)[s["w"]]; syl[a:z] = s["k"]
    mel = np.where(ws[:, None] >= 1, mel / np.maximum(ws[:, None], 1e-6), mel + (1 - np.minimum(ws[:, None], 1)) * FLOOR); P4 = P4 / np.maximum(ws, 1e-6)[None]; sung = ws > .5
    P4[2] = np.interp(np.arange(n), np.flatnonzero(sung), P4[2][sung]); P4[3] *= sung; return mel, P4, lab, syl


def TILT():
    """What moves the highs (2 to 6 kHz) against the lows (0.1 to 1.5 kHz) by 1 dB: nothing under 600 Hz, 1 dB from 3.5 kHz, a straight line on the octave scale between."""
    return np.clip(np.log2(bands() / 600) / np.log2(3500 / 600), 0, 1.2).astype("f4")


_fc = None
def bands():
    global _fc
    if _fc is None: import librosa; _fc = librosa.mel_frequencies(n_mels=NMEL + 2, fmin=own.FMIN, fmax=own.FMAX)[1:-1]
    return _fc


def dials(mel, lab, syl, T, D, f0=220., lv=None):
    """Everything that is changed in the spectrogram after the pieces are joined."""
    fc = bands(); sung = lab > 0
    if D["size"]:  # the mouth and throat: only the outline of the spectrum (where its peaks lie) is moved along the frequency axis; the harmonics stay where the pitch puts them, or the sound turns hoarse
        from scipy.ndimage import maximum_filter1d, uniform_filter1d
        need = 1.2 * f0 / np.gradient(fc); W = (3, 5, 9, 13, 19, 25); pick = np.array([min(range(len(W)), key=lambda j: abs(W[j] - x)) for x in need]); env = np.zeros_like(mel)
        for j, w_ in enumerate(W):
            if (pick == j).any(): env[:, pick == j] = uniform_filter1d(maximum_filter1d(mel, w_, axis=1), w_, axis=1)[:, pick == j]
        i = np.interp(fc / (1 + D["size"] / 100), fc, np.arange(NMEL)); lo = np.floor(i).astype(int); hi = np.minimum(lo + 1, NMEL - 1); w = (i - lo).astype("f4"); mel = mel + sung[:, None] * (env[:, lo] * (1 - w) + env[:, hi] * w - env)
    if D["bright"]: mel = mel + sung[:, None] * (DB * D["bright"] * np.clip(np.log2(fc / 1500), -3, 3))[None].astype("f4")
    if D["breath"] > 0:  # air: the valleys between harmonics above 1.5 kHz are filled toward the peaks, and the top is lifted a little
        from scipy.ndimage import maximum_filter1d
        top = maximum_filter1d(mel, 7, axis=1); g = np.clip((np.log2(fc / 1500)) / 1.0, 0, 1)[None] * min(1., .45 * D["breath"])
        mel = np.where((lab == 2)[:, None], mel + g * (top - mel) + DB * 2. * D["breath"] * np.clip(np.log2(fc / 3000), 0, 2)[None] - DB * 1.5 * D["breath"], mel).astype("f4")
    if D["air"] and lv is not None:
        # ONE amount of air for the phrase. How clear a voice is shows in the spectrogram as how deep the valleys between its harmonics are (1.5 to 6 kHz);
        # each vowel's depth is brought toward the middle one of its phrase, so the tone does not switch from clear to breathy at a join.
        from scipy.ndimage import maximum_filter1d
        top = maximum_filter1d(mel, 7, axis=1); hi = (fc > 1500) & (fc < 6000); dep = (top - mel)[:, hi].mean(1); sc = np.ones(len(mel), "f4"); F = {k: np.flatnonzero((syl == k) & (lab == 2)) for k in range(len(T))}; k0 = 0
        for k, t in enumerate(T):
            if not t["rest"]: continue
            ks = [q for q in range(k0, k + 1) if len(F[q]) >= 3]; k0 = k + 1
            if len(ks) < 2: continue
            d = {q: float(np.median(dep[F[q][len(F[q]) // 4:max(len(F[q]) // 4 + 1, len(F[q]) - len(F[q]) // 4)]])) for q in ks}; mid_ = float(np.median(np.concatenate([np.full(len(F[q]), d[q]) for q in ks])))
            for q in ks: sc[syl == q] = float(np.clip(mid_ / max(d[q], 1e-3), .65, 1.5)) ** D["air"]
        sc = box(sc, 5); g = np.clip(np.log2(fc / 1000), 0, 1)[None]; mel = np.where(sung[:, None], mel + g * (1 - sc[:, None]) * (top - mel), mel).astype("f4")
    if D["even"] and lv is not None:
        # ONE loudness line for the phrase. Every piece brings the swell and the fall of the note it was cut from; a singer keeps one line of sound. So
        # each vowel's own slow loudness is taken off it, frame by frame (what moves faster than about 60 ms, the flutter of a voice, stays), and the
        # phrase's line is put on: that singer's usual level for that vowel, falling by `arc` dB from the first note of the phrase to the last.
        # Consonants keep their own shape and move with their vowel. The last note of a phrase keeps its real dying away, or is given one.
        lev = 10 * np.log10(np.exp(2 * mel).sum(1) + 1e-12); sm = box(lev, 5); g = np.zeros(len(mel), "f4"); F = {k: np.flatnonzero((syl == k) & (lab == 2)) for k in range(len(T))}; F = {k: f for k, f in F.items() if len(f) >= 2}; got = {}
        mid = {k: float(np.median(lev[f[len(f) // 4:max(len(f) // 4 + 1, len(f) - len(f) // 4)]])) for k, f in F.items()}; C = float(np.median([mid[k] - T[k]["lv0"] for k in F])) if F else 0.; k0 = 0
        for k, t in enumerate(T):
            if not t["rest"]: continue
            ks = [q for q in range(k0, k + 1) if q in F]; a0 = F[ks[0]][0] if ks else 0; z0 = F[ks[-1]][-1] if ks else 1; k0 = k + 1
            for q in ks:
                f = F[q]; gg = np.clip(C + T[q]["lv0"] - D["arc"] * (f.mean() - a0) / max(1, z0 - a0) - sm[f], -12, 9) * D["even"]
                if q == k and lv[1][f[-1]] > .5: keep = max(1, int(.6 * len(f))); gg[keep:] = gg[keep - 1]  # from a piece that ended a phrase: it dies away as it did
                elif q == k and not ((syl == q) & (lab == 3)).any(): m_ = min(8, len(f)); gg[-m_:] -= np.linspace(0, 10, m_)  # an open vowel before a rest that did not end a phrase when it was sung: let go over 90 ms, not cut
                g[f] = gg; g[(syl == q) & (lab != 2)] = float(np.median(gg)); got[q] = float(np.median(sm[f] + gg))
        for q in range(len(T) - 1):  # through an m, n, l, r, w, y, v or z between two vowels of one phrase the voice does not stop: real singers fall 2 to 3 dB there, pieces from other places fell 9
            if q in got and q + 1 in got and not T[q]["rest"] and all(c in VOICED for c in tuple(T[q]["co"]) + tuple(T[q + 1]["on"])):
                gap = np.arange(F[q][-1] + 1, F[q + 1][0]); g[gap] = np.maximum(g[gap], np.clip(min(got[q], got[q + 1]) - D["dip"] - sm[gap], -12, 7) * D["even"])
        mel = mel + DB * box(g, 3)[:, None]
    if D["attack"] or D["release"]:
        g = np.zeros(len(mel), "f4")
        for k, t in enumerate(T):
            f = np.flatnonzero(syl == k)
            if not len(f): continue
            on = f[lab[f] == 1]; v = f[lab[f] == 2]; co = f[lab[f] == 3]; g[on] += D["attack"]; g[v[:5]] += D["attack"] * (1 - np.arange(len(v[:5])) / 5)
            if t["wend"] and len(co):
                b = np.flatnonzero(np.diff(co) > 1); last = co[b[-1] + 1:] if len(b) else co; g[last if len(t["co"]) == 1 or len(last) < len(co) else co[len(co) // 2:]] += D["release"]
        mel = mel + DB * box(g, 3)[:, None]
    return mel


def curve(syl, T, Vs, Ve, P4, n, lead, V, D):
    """ONE pitch curve for the line, in semitones. Wherever a piece is long enough (a vowel of 115 ms or more on one note, and across pieces that ran
    on in the recording) it is the piece's own pitch as that singer sang it, moved to the written note (`keep`). The joins, the short notes and the
    notes sung over several pitches come from the performance model (warped so that its vowels open and close where ours do), or from smoothed notes."""
    note = np.zeros(n, "f4")
    for k, t in enumerate(T):
        a = Vs[k] - 3
        for m, d in t["notes"]: note[max(0, a):] = m; a += int(round(d * FPS))
    y = box(box(own.note_fill(note), 7), 5)  # the written path: each note from just before its vowel opens, the steps rounded over about 100 ms
    if D["curve"] == "model":
        K = {}; own.perform([dict(s) for s in syl], V, int(D["seed"]), lead=lead, keep=K, dry=True); tl = K["tl"]; y0 = 69 + 12 * np.log2(np.maximum(K["hz"], 1) / 440); mine = []; theirs = []
        for k in range(len(T)):
            ev = [(a, z) for a, z, p, i, m in tl["seq"] if i == k and p in VOWS]
            if ev: mine += [Vs[k], Ve[k]]; theirs += [(min(a for a, z in ev) + tl["lead"]) * FPS, (max(z for a, z in ev) + tl["lead"]) * FPS]
        o = np.argsort(mine); mine = np.array(mine, "f8")[o]; theirs = np.maximum.accumulate(np.array(theirs, "f8")[o]); x = np.arange(n, dtype="f8")
        src = np.interp(x, mine, theirs); src = np.where(x < mine[0], theirs[0] + x - mine[0], np.where(x > mine[-1], theirs[-1] + x - mine[-1], src)); ym = np.interp(src, np.arange(len(y0)), y0)
        y = y + D["wander"] * np.tanh((ym - y) / max(D["wander"], 1e-3))  # the model's slides, drift and timing of the moves, but never further than `wander` from the written path (its scoops into first notes ran 2 semitones deep)
    base = box(box(own.note_fill(note), 7), 5); W = box(P4[3], 7) * D["keep"]; yp = P4[0] + D["vib"] * P4[1] + box(P4[2], 9)  # the pieces' own pitch, moved to the written notes by a transposition that changes smoothly from piece to piece
    y = (1 - W) * y + W * np.where(W > 0, base + 2.5 * np.tanh((yp - base) / 2.5), y); fix = np.zeros(n, "f4")
    for k, t in enumerate(T):
        e = [Vs[k]] + [Vs[k] + int(round(sum(d for _, d in t["notes"][:i + 1]) * FPS)) for i in range(len(t["notes"]) - 1)] + [Ve[k]]
        for a, z in zip(e[:-1], e[1:]):
            z = min(z, Ve[k])
            if z - a >= 3: fix[a:z] = D["tune"] * np.median((y - base)[a + (z - a) // 3:z])  # the settled part of every vowel is centred on its note (by `tune`); the way into it and the movement inside it keep their shape
    return y - box(fix, 7)


def sing(syl, D, quiet=True):
    """One line -> (audio, seconds before the line's first beat, the recipe: which pieces, from where, moved how far)."""
    D = dict(DIALS, **D); rng = np.random.default_rng(int(D["seed"])); who = [(x.partition(":")[0], float(x.partition(":")[2] or 1)) for x in str(D["who"]).split(",")]; tot = sum(w for _, w in who)
    syl = [dict(s, notes=[(m + 12 * int(D["oct"]), d) for m, d in s["notes"]]) for s in syl]; lead = .6; T = targets(syl, lead); mels = []; fasts = []; fixed = None; rec = []
    for name, w in who:
        B = bank(name)
        for t in T: t.setdefault("lv0", B["levv"].get(t["v"], B["lev0"]) + 2. * t["vel"])
        plan, cost = choose(B, T, D, rng); segs, Vs, Ve, lens = layout(B, T, plan, D, lead, fixed); fixed = fixed or lens
        n = int(max(max(s["A"] + len(s["P"]) for s in segs) + .5 * FPS, (lead + T[-1]["t"] + T[-1]["d"] + .4) * FPS)); mel, P4, lab, sylno = lay(B, segs, n, D); mels.append((mel, w / tot, n)); fasts.append(P4 * w / tot); U = B["U"]
        for k, (t, (h, e)) in enumerate(zip(T, plan)):
            uh, ut = U[h[0]], U[e[0]]; pk = k and plan[k - 1][1]; run = bool(k and U[pk[0]]["c"] == uh["c"] and U[pk[0]]["q1"] == uh["q0"] and not T[k - 1]["rest"] and pk[1] == len(U[pk[0]]["co"]) and h[1] == len(uh["on"]))
            rec.append(dict(singer=name, syllable=k, word=t["word"], sounds=" ".join(t["on"] + (t["v"],) + t["co"]), note=t["m"], vowel_frames=Ve[k] - Vs[k], whole=h[0] == e[0], follows_previous_in_recording=run,
                            head=dict(clip=B["clips"][uh["c"]], frames=[uh["ons"][0][0] if uh["ons"] else uh["va"], uh["ve"]], sung_at=round(uh["st"], 2), moved=round(t["m"] - uh["st"], 2), vowel_len=uh["L"], own_consonants=h[1]),
                            tail=dict(clip=B["clips"][ut["c"]], frames=[ut["va"], ut["cos"][-1][1] if ut["cos"] else ut["ve"]], sung_at=round(ut["st"], 2), moved=round(t["m"] - ut["st"], 2), vowel_len=ut["L"], own_consonants=e[1])))
    n = min(m[2] for m in mels); mel = sum(m[:n] * w for m, w, _ in mels); P4 = sum(f[:, :n] for f in fasts); lab = lab[:n]; sylno = sylno[:n]
    V = None
    if D["curve"] == "model":  # whose way of moving between notes: the singer's own when the performance model learned it, else a studio singer of the same sex
        std = "EN-Tenor-1" if own.sexof(who[0][0]) == "man" else "EN-Alto-1"
        try: V = dict(own.voice(who[0][0]))
        except ValueError: V = dict(own.voice(std))
        pk = own._models().get("pitch"); V["tune"] = D["tune"]; V["oct"] = 0.
        if pk and who[0][0] not in pk["spk"]: V["pitch"] = std
    st = curve(syl, T, Vs, Ve, P4, n, lead, V, D); hz = (440 * 2 ** ((st - 69) / 12)).astype("f4"); mel = dials(mel, lab, sylno, T, D, float(np.median(hz[lab == 2])) if (lab == 2).any() else 220., P4[4:6])
    if not quiet:
        whole = sum(r["whole"] for r in rec); runs = sum(r["follows_previous_in_recording"] for r in rec); mv = [abs(r[h]["moved"]) for r in rec for h in ("head", "tail")]
        print(f"  {len(T)} syllables by {D['who']}: {whole} whole pieces, {len(rec) - whole} joined inside the vowel, {runs} follow their neighbour in the recording; moved {np.mean(mv):.1f} semitones on average, most {max(mv):.1f}")
    x = own.vocode(mel, hz)
    for _ in range(int(D["hear"])):
        # `hear`: listen to what came out and correct it. The air in each vowel (noise against harmonics, as the studio measures it on any voice) is
        # compared with the middle one of its phrase, and the valleys between that vowel's harmonics are filled or deepened by what it missed.
        from scipy.ndimage import maximum_filter1d
        br = own.analyse(x.astype("f4"))[3]; fc = bands(); top = maximum_filter1d(mel, 7, axis=1); g = np.clip(np.log2(fc / 1000), 0, 1)[None]; d = np.zeros(len(mel), "f4"); k0 = 0; mids = {}
        for k, t in enumerate(T):
            a, z = Vs[k], min(Ve[k], len(br)); q = slice(a + (z - a) // 4, max(a + (z - a) // 4 + 1, z - (z - a) // 4)); v = br[q]; mids[k] = float(np.nanmedian(v)) if np.isfinite(v).any() else None
            if not t["rest"]: continue
            ks = [j for j in range(k0, k + 1) if mids[j] is not None]; k0 = k + 1
            if len(ks) < 2: continue
            mid_ = float(np.median([mids[j] for j in ks]))
            for j in ks: d[sylno == j] = float(np.clip(mid_ - mids[j], -10, 10))
        new = mel + g * .045 * box(d, 5)[:, None] * (top - mel); hi = fc > 1000; e = lambda m: np.log(np.exp(2 * m[:, hi]).sum(1) + 1e-20) / 2
        new = new + g * (e(mel) - e(new))[:, None]  # the highs keep the strength they had: deeper valleys must not make the vowel darker
        mel = np.where((lab > 0)[:, None], new, mel).astype("f4"); x = own.vocode(mel, hz)
    return x, lead, dict(pieces=rec, mel=mel, hz=hz, lab=lab, Vs=Vs, Ve=Ve, T=T)


def best(syl, D, words):
    """`best=N`: the line is put together N times from different pieces (seed, seed+1, ...) and the take speech-to-text understands best is kept.
    A measure, not an ear: it only stops a take whose words are lost from being the one that is heard."""
    n = int(D.get("best", 1)); top = None
    for i in range(n):
        d = dict(D, seed=D.get("seed", 1) + i, vary=D.get("vary", DIALS["vary"]) + .6 * i); x, lead, R = sing(syl, d, quiet=n == 1)
        if n == 1: R["dials"] = d; return x, lead, R
        import steer; sh, heard = steer.understood(own.polish(x), SR, words); print(f"    seed {int(d['seed'])}: {sh:.0%} of the words heard ({heard})")
        if top is None or sh > top[0]: top = (sh, x, lead, R, d)
        if sh >= 1: break
    print(f"  kept seed {int(top[4]['seed'])} ({top[0]:.0%})"); top[3]["dials"] = top[4]; return top[1:4]


# ---------------------------------------------------------------- scores and files
def parse_sets(s): return {k: (v if isinstance(DIALS[k], str) else float(v)) for k, v in (a.split("=", 1) for a in (s or "").split(",") if a)}


def write(path, D, out=None, only=None):
    bpm = 120.; cur = None; S = {}; st = out or os.path.splitext(os.path.basename(path))[0]
    for l in open(path):
        l = re.sub(r"(^|\s)#.*", "", l).strip(); w = l.split()
        if not w: continue
        if w[0] == "bpm": bpm = float(w[1])
        elif w[0] == "sound": cur = w[1]; S[cur] = []
        elif w[0].startswith("@"): S[cur].append((float(w[0][1:]) * 60 / bpm, own.phrase(" ".join(w[1:]), bpm), " ".join(x.split(":")[0].strip("!?") for x in w[1:] if not x.startswith("_"))))
    os.makedirs(f"{ROOT}/sounds/{st}", exist_ok=True); words = {}; notes = {}
    for f in ("words", "notes"):
        if os.path.exists(f"{ROOT}/sounds/{st}/{f}.json"): (words if f == "words" else notes).update(json.load(open(f"{ROOT}/sounds/{st}/{f}.json")))
    for nm, lines in S.items():
        if only and nm != only: continue
        L = max(at + s[-1]["t"] + s[-1]["d"] for at, s, _ in lines) + 1.2; kept = {}; print(f"{st}/{nm}:")
        for rnd in range(1 + int(D.get("lock", DIALS["lock"]))):
            y = np.zeros(int(L * SR)); rec = []; notes[nm] = []; vow = []; btw = []; rst = []; vn = []
            for j, (at, syl, _) in enumerate(lines):
                x, lead, R = best(syl, kept.get(j) or dict(D, seed=D.get("seed", 1) + j * 7), _); kept[j] = dict(R["dials"], best=1); x = own.polish(x); i = int((at - lead) * SR); x = x[max(0, -i):]; i = max(i, 0); x = x[:len(y) - i]; y[i:i + len(x)] += x
                rec += R["pieces"]; notes[nm] += [[at + s["t"] + sum(d for _, d in s["notes"][:q]), d, m + 12 * int(D.get("oct", 0))] for s in syl for q, (m, d) in enumerate(s["notes"])]
                vow += [[at - lead + a / FPS, at - lead + z / FPS] for a, z in zip(R["Vs"], R["Ve"])]; btw += [between(tuple(s["co"]) + tuple(syl[k + 1]["on"])) if k + 1 < len(syl) else "voiced" for k, s in enumerate(syl)]; rst += [t["rest"] for t in R["T"]]; vn += [t["v"] for t in R["T"]]
            words[nm] = " ".join(t for _, _, t in lines); y *= .8 / max(.8, np.abs(y).max()); sf.write(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav", np.stack([y, y], 1), SR, subtype="PCM_24")
            if rnd < int(D.get("lock", DIALS["lock"])):  # `lock`: hear where every vowel opened (the steering layer's timing ruler) and move each syllable by what it missed, up to 40 ms; pieces stay the same
                import steer; rows = steer.measure(steer.intent(path)[0], nm, f"{ROOT}/sounds/{st}/{nm}-v1-1.wav"); k0 = 0; moved = []
                for j, (at, syl, _) in enumerate(lines):
                    late = dict((int(a), float(b)) for a, b in (x.split(":") for x in str(kept[j].get("late", "")).split("/") if x))
                    for k in range(len(syl)):
                        r = rows[k0 + k]
                        if r["ok"] and abs(r["ms"]) > 8: late[k] = late.get(k, 0.) - float(np.clip(r["ms"], -40, 40)) * (.5 if r["soft"] else 1.); moved.append(f"{r['word']} {-np.clip(r['ms'], -40, 40) * (.5 if r['soft'] else 1.):+.0f}")
                    kept[j]["late"] = "/".join(f"{a}:{b:.0f}" for a, b in late.items()); k0 += len(syl)
                print(f"  lock round {rnd + 1}: moved (ms) {', '.join(moved) or 'nothing'}")
        json.dump(dict(dials=[{k: v for k, v in dict(DIALS, **kept[j]).items()} for j in sorted(kept)], pieces=rec, vowels=vow, between=btw, rest=rst, vowel_names=vn), open(f"{ROOT}/sounds/{st}/{nm}.recipe.json", "w"), indent=1)
    json.dump(words, open(f"{ROOT}/sounds/{st}/words.json", "w")); json.dump(notes, open(f"{ROOT}/sounds/{st}/notes.json", "w"))


def line(text, out, D, bpm=128.):
    x, lead, R = best(own.phrase(text, bpm), D, " ".join(w.split(":")[0].strip("!?").replace("/", "") for w in text.split() if not w.startswith("_"))); x = own.polish(x); sf.write(out, np.stack([x, x], 1), SR, subtype="PCM_24"); json.dump(dict(dials=dict(DIALS, **D), lead=lead, pieces=R["pieces"]), open(os.path.splitext(out)[0] + ".recipe.json", "w"), indent=1)
    print(f"{out}: {len(x) / SR:.1f} s, the first beat is {lead:.2f} s in")


def reach(singer, N=12, out=None):
    """How far the sound generator can move a real piece before it stops being clean. N really held vowels of this singer (their own spectrogram, with
    a little of what surrounds them) are re-sounded at other pitches, at other lengths, and under a pitch curve that is not their own; each row is
    measured against the same pieces re-sounded unchanged: pitch followed (cents), noise against harmonics above 1.5 kHz (dB; + is hoarser), how far
    the broad tone moves (dB), the defect checker's score and what it names, and the vibrato rate. This is where `reach` and `stretch` come from."""
    import ear
    B = bank(singer); U = B["U"]; rng = np.random.default_rng(1); held = [u for u in U if u["L"] >= 70 and u["nn"] == 1 and not u["tech"] & AVOID and u["sp"] < 2.]; rng.shuffle(held); held = held[:N]
    if len(held) < 3: raise ValueError(f"{singer} has too few held notes to test")
    P = []
    for u in held: C = clip(B, u["c"]); a = max(0, (u["ons"][0][0] if u["ons"] else u["va"]) - 6); z = min(u["n"], (u["cos"][-1][1] if u["cos"] else u["ve"]) + 6); P.append((np.asarray(C["mel"][a:z], "f4"), (C["slow"] + C["fast"])[a:z], u["va"] - a, u["ve"] - a))
    from scipy.ndimage import uniform_filter1d
    env = lambda m: uniform_filter1d(m, 9, axis=1)
    def run(shift=0., stretch=1., flat=0.):
        X = []; cents = []; brs = []; tone = []; vr = []
        for mel, st, a, z in P:
            n = int(round((z - a) * stretch)); pos = np.concatenate([np.arange(a), spread(a, z, n), np.arange(z, len(mel))]) if stretch != 1 else np.arange(len(mel), dtype="f8"); lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, len(mel) - 1); w = (pos - lo)[:, None]
            m = mel[lo] * (1 - w) + mel[hi] * w; y = np.interp(pos, np.arange(len(st)), st); y = y + flat * (np.median(y[a:a + n]) - y) + shift; hz = (440 * 2 ** ((y - 69) / 12)).astype("f4"); x = own.vocode(m, hz); X.append(x)
            m2, f0, en, br, ti = own.analyse(x.astype("f4")); k = min(len(f0), len(hz)); v = np.zeros(k, bool); v[a + 4:a + n - 4] = True; v &= f0[:k] > 0
            if v.sum() > 8:
                cents.append(np.median(np.abs(1200 * np.log2(f0[:k][v] / hz[:k][v])))); brs.append(np.nanmedian(own.analyse(x.astype("f4"), hz[:k])[3][:k][v])); tone.append(np.sqrt(((env(m2[:k]) - env(m[:k]))[v][:, 20:110] ** 2).mean()) / DB)
                f = 69 + 12 * np.log2(f0[:k][v] / 440); f = f - box(f, 21); zc = np.flatnonzero(np.diff(np.sign(f)) != 0); vr.append(len(zc) / 2 / (v.sum() / FPS))
        x = np.concatenate(X); r = ear.check(own.polish(x), SR)
        return dict(cents=float(np.median(cents)), br=float(np.median(brs)), tone=float(np.median(tone)), ear=r["score"], said=[q.split(":")[0] for q in r["problems"][:3]], vib=float(np.median(vr))), x
    base, x0 = run(); rows = [("unchanged", base)]; print(f"{singer}: {len(P)} held vowels, {sum(len(p[0]) for p in P) / FPS:.0f} s; unchanged: pitch {base['cents']:.0f} cents, noise {base['br']:+.1f} dB, checker {base['ear']} ({'; '.join(base['said']) or 'nothing named'}), movement {base['vib']:.1f} a second")
    for k in (-7, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 7): rows.append((f"moved {k:+d} semitones", run(shift=k)[0]))
    for q in (1.15, 1.3, 1.5, 2., 3.): rows.append((f"held {q:g} times as long", run(stretch=q)[0]))
    for q in (.5, 1.): rows.append((f"own pitch movement {q:.0%} flattened under its own spectrogram", run(flat=q)[0]))
    for nm, r in rows[1:]: print(f"  {nm:<62} pitch {r['cents']:>3.0f} c   noise {r['br'] - base['br']:+5.1f} dB   tone {r['tone']:4.1f} dB (unchanged {base['tone']:.1f})   checker {r['ear']:>3}   movement {r['vib']:.1f}/s   {'; '.join(r['said'])}")
    if out: sf.write(out, own.polish(x0), SR)
    return rows


# ---------------------------------------------------------------- does a line hold together? (the listener's "super choppy / fading in and out", as numbers)
VOICED = ("M", "N", "NG", "L", "R", "W", "Y", "V", "DH", "Z", "ZH")
between = lambda cons: "voiced" if all(c in VOICED for c in cons) else "stop" if any(c in STOPS for c in cons) else "hiss"
OUT = dict(dip_voiced="dip at a join through voiced sound only", dip_hiss="dip at a join through a hiss (s f sh th h)", dip_stop="dip at a join through a stop (p t k b d g)", swell="a vowel starts this far under its own middle",
           fall="a vowel ends this far under its own middle", step="loudness step between neighbouring vowels", bright="brightness step between neighbours (each against its vowel's usual)", air="step in air between neighbours (each against its vowel's usual)")


def held(en, ti, br, V, kinds, rests, R=None, usual=None):
    """One phrase's line of sound, from loudness, brightness and noise per frame (11.6 ms) and where its vowels are. Per join inside the phrase: how far
    the loudness falls under the quieter of the two vowels either side, by what lies between them. Per vowel of 90 ms or more: how far under its own
    middle it starts and ends (a piece that brings its own swell and fall shows here). Between neighbours: the steps in loudness, brightness and air."""
    R = R if R is not None else {k: [] for k in OUT}; mid = lambda a, z: slice(a + (z - a) // 4, max(a + (z - a) // 4 + 1, z - (z - a) // 4)); med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
    L = [med(en[mid(a, z)]) for a, z in V]
    for k, (a, z) in enumerate(V):
        if z - a >= 8:
            if k and not rests[k - 1]: R["swell"].append(L[k] - med(en[a:a + 2]))
            if not rests[k]: R["fall"].append(L[k] - med(en[z - 2:z]))
        if k + 1 < len(V) and not rests[k]:
            a2, z2 = V[k + 1]; c = (a + z) // 2; R["dip_" + kinds[k]].append(min(L[k], L[k + 1]) - float(en[c:max((a2 + z2) // 2, c + 1)].min())); R["step"].append(abs(L[k] - L[k + 1]))
            u0, u1 = (usual[k], usual[k + 1]) if usual else ((0, 0), (0, 0))  # each vowel against what is usual for that vowel in this singer: an oh is 10 dB darker than an ee in anyone
            R["bright"].append(abs(med(ti[mid(a, z)]) - u0[0] - med(ti[mid(a2, z2)]) + u1[0])); R["air"].append(abs(med(br[mid(a, z)]) - u0[1] - med(br[mid(a2, z2)]) + u1[1]))
    return R


def real_range(singer, N=200):
    """The same measure on real phrases of this singer: runs of three or more syllables sung without a rest, from N of the singer's recordings."""
    B = bank(singer); U = B["U"]; rng = np.random.default_rng(3); by = {}
    for u in U: by.setdefault(u["c"], []).append(u)
    R = {k: [] for k in OUT}; cl = list(by); rng.shuffle(cl); n = 0
    for c in cl[:N]:
        us = sorted(by[c], key=lambda u: u["q0"]); z = np.load(f"{own.FEAT}/{B['clips'][c]}.npz"); run = [us[0]]
        for u in us[1:] + [None]:
            if u is not None and u["q0"] == run[-1]["q1"]: run.append(u); continue
            if len(run) >= 3: held(z["en"], z["tilt"], z["br"], [(q["va"], q["ve"]) for q in run], [between(a["co"] + b["on"]) for a, b in zip(run, run[1:])] + ["voiced"], [False] * (len(run) - 1) + [True], R, [(B["tiv"][q["v"]], B["brv"][q["v"]]) for q in run]); n += 1
            run = [u] if u is not None else []
    return R, n


def told(R, ref=None):
    for k, what in OUT.items():
        v = np.array([x for x in R[k] if np.isfinite(x)])
        if not len(v): print(f"  {what:<58} none"); continue
        t = f"  {what:<58} median {np.median(v):5.1f} dB, a tenth above {np.percentile(v, 90):5.1f}" + (f", over 3 dB: {int((v > 3).sum())} of {len(v)} ({(v > 3).mean():.0%})" if k.startswith("dip") or k in ("swell", "fall", "step") else f"   ({len(v)})")
        if ref is not None and len(ref[k]): r = np.array([x for x in ref[k] if np.isfinite(x)]); t += f"   | real: median {np.median(r):.1f}, a tenth above {np.percentile(r, 90):.1f}" + (f", over 3 dB {(r > 3).mean():.0%}" if k.startswith("dip") or k in ("swell", "fall", "step") else "") + ("   OUTSIDE" if np.median(v) > np.percentile(r, 75) or np.percentile(v, 90) > 1.5 * np.percentile(r, 90) + 1 else "")
        print(t)


def outline(a):
    """outline real SINGER [N] | outline take SET SOUND [SINGER] | outline file WAV SCORE SOUND SECONDS_OF_BEAT_0 [SINGER]: the measure, with the real range beside it when a singer is named."""
    if a[0] == "real": R, n = real_range(a[1], int(a[2]) if len(a) > 2 else 200); print(f"{a[1]}: {n} real phrases"); told(R); return R
    if a[0] == "take":
        J = json.load(open(f"{ROOT}/sounds/{a[1]}/{a[2]}.recipe.json")); wav = f"{ROOT}/sounds/{a[1]}/{a[2]}-v1-1.wav"; V = [(int(round(x * FPS)), int(round(y * FPS))) for x, y in J["vowels"]]; kinds = J["between"]; rests = J["rest"]; who = a[3] if len(a) > 3 else None; vs = J["vowel_names"]
    else:
        import steer; rows = steer.measure(steer.intent(a[2])[0], a[3], a[1], at=float(a[4])); ex = steer.expected(steer.intent(a[2])[0], a[3]); wav = a[1]; who = a[5] if len(a) > 5 else None
        V = [(int(round(r["vowel"][0] * FPS)), int(round(max(r["vowel"][1], r["vowel"][0] + .035) * FPS))) for r in rows]; rests = [k + 1 == len(ex) or 0 in ex[k + 1]["gap"] for k in range(len(ex))]; kinds = [between(tuple(ex[k]["co"]) + tuple(ex[k + 1]["on"])) if k + 1 < len(ex) else "voiced" for k in range(len(ex))]; vs = [e["v"] for e in ex]
    x, sr = sf.read(wav); x = x.mean(1) if x.ndim > 1 else x; mel, f0, en, br, ti = own.analyse(x.astype("f4")); R = held(en, ti, br, V, kinds, rests, None, [(bank(who)["tiv"][v], bank(who)["brv"][v]) for v in vs] if who else None); print(f"{os.path.basename(wav)}: {len(V)} syllables"); told(R, real_range(who)[0] if who else None); return R


def singers():
    for d in sorted(glob.glob(f"{own.FEAT}/*")):
        s = os.path.basename(d)
        if not allowed(s) or not glob.glob(f"{d}/*.npz"): continue
        try: B = bank(s)
        except ValueError: continue
        U = B["U"]; print(f"{s:<12} {own.sexof(s):<6} {len(B['clips']):>5} clips  {len(U):>6} syllables  {sum(u['ve'] - (u['ons'][0][0] if u['ons'] else u['va']) for u in U) / FPS / 60:6.1f} min sung  {len(B['head']):>5} kinds of head  {len(B['tail']):>5} kinds of tail  notes {np.percentile([u['st'] for u in U], 5):.0f} to {np.percentile([u['st'] for u in U], 95):.0f}")


if __name__ == "__main__":
    a = sys.argv[1:]; opt = {}
    for k in ("--who", "--set", "--out", "--only", "--bpm"):
        if k in a: i = a.index(k); opt[k[2:]] = a[i + 1]; del a[i:i + 2]
    D = parse_sets(opt.get("set"))
    if "who" in opt: D["who"] = opt["who"]
    try:
        if a[:1] == ["write"]: write(a[1], D, opt.get("out"), opt.get("only"))
        elif a[:1] == ["line"]: line(a[1], a[2], D, float(opt.get("bpm", 128)))
        elif a[:1] == ["singers"]: singers()
        elif a[:1] == ["outline"]: outline(a[1:])
        elif a[:1] == ["reach"]: reach(a[1], int(a[2]) if len(a) > 2 else 12)
        else: print(__doc__)
    except ValueError as e: print(f"! {e}"); sys.exit(1)
