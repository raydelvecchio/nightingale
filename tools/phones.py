"""Speech sounds for the throat: how each vowel and consonant is shaped, how words break into them, and into syllables."""
import re

# vowels: the first three mouth resonances in Hz for a grown man; a second row is where a gliding vowel ends.
# The front vowels (ee, ih, eh) are as trained singers shape them, measured on 20 of them: darker than in speech, the second resonance near 2000 Hz, not 2300
VOW = dict(IY=[(300, 2000, 2650)], IH=[(420, 1720, 2400)], EH=[(550, 1600, 2400)], AE=[(660, 1620, 2400)], AA=[(730, 1090, 2440)], AO=[(570, 840, 2410)], UH=[(440, 1020, 2240)], UW=[(300, 870, 2240)],
           AH=[(640, 1190, 2390)], ER=[(490, 1350, 1690)], EY=[(480, 1800, 2480), (340, 2000, 2600)], AY=[(730, 1200, 2500), (420, 1800, 2500)], OW=[(540, 1050, 2350), (380, 850, 2300)],
           AW=[(730, 1250, 2450), (430, 900, 2300)], OY=[(550, 850, 2400), (420, 1800, 2500)])
# consonants. kind: stop, fric, nasal, glide. F: where the mouth is (the locus). voiced. dur: seconds. hiss: (pitch Hz, width Hz, level, flat level).
# Levels and pitches of s, z and t are set against the same 20 singers: an s peaks 7 to 8 dB under the vowels and sits between 5 and 11 kHz; f and th are far weaker
CON = dict(
    P=dict(kind="stop", F=(400, 1100, 2150), v=0, close=.055, burst=.012, puff=.04, hiss=(900, 1800, .5, .9)),
    B=dict(kind="stop", F=(300, 1100, 2150), v=1, close=.05, burst=.008, puff=0, hiss=(800, 1500, .3, .5)),
    T=dict(kind="stop", F=(400, 1700, 2600), v=0, close=.05, burst=.014, puff=.04, hiss=(4800, 4500, .8, .2)),
    D=dict(kind="stop", F=(300, 1700, 2600), v=1, close=.045, burst=.01, puff=0, hiss=(4200, 4000, .45, .15)),
    K=dict(kind="stop", F=(350, 1900, 2400), v=0, close=.055, burst=.018, puff=.045, hiss=(2200, 1400, .9, .25), velar=1),
    G=dict(kind="stop", F=(300, 1900, 2400), v=1, close=.05, burst=.012, puff=0, hiss=(2000, 1300, .55, .15), velar=1),
    CH=dict(kind="stop", F=(350, 1800, 2700), v=0, close=.05, burst=.075, puff=.01, hiss=(3400, 2800, .9, .2)),
    JH=dict(kind="stop", F=(300, 1800, 2700), v=1, close=.045, burst=.055, puff=0, hiss=(3200, 2800, .8, .15)),
    F=dict(kind="fric", F=(340, 1100, 2080), v=0, dur=.1, hiss=(7500, 7000, .15, .45)),
    V=dict(kind="fric", F=(300, 1100, 2080), v=1, dur=.065, hiss=(7500, 7000, .08, .25)),
    TH=dict(kind="fric", F=(320, 1290, 2540), v=0, dur=.09, hiss=(7000, 6000, .1, .3)),
    DH=dict(kind="fric", F=(300, 1290, 2540), v=1, dur=.05, hiss=(7000, 6000, .05, .15)),
    S=dict(kind="fric", F=(320, 1390, 2530), v=0, dur=.11, hiss=(6500, 6000, .85, .1)),
    Z=dict(kind="fric", F=(300, 1390, 2530), v=1, dur=.08, hiss=(6500, 6000, .8, .06)),
    SH=dict(kind="fric", F=(300, 1840, 2750), v=0, dur=.115, hiss=(3400, 3000, 1.0, .1)),
    ZH=dict(kind="fric", F=(300, 1840, 2750), v=1, dur=.08, hiss=(3400, 3000, 1.0, .1)),
    HH=dict(kind="h", dur=.07),
    M=dict(kind="nasal", F=(270, 1100, 2100), dur=.075), N=dict(kind="nasal", F=(270, 1500, 2500), dur=.07), NG=dict(kind="nasal", F=(270, 2000, 2700), dur=.075),
    L=dict(kind="glide", F=(340, 1050, 2880), dur=.07), R=dict(kind="glide", F=(330, 1060, 1380), dur=.075), W=dict(kind="glide", F=(290, 610, 2150), dur=.065), Y=dict(kind="glide", F=(260, 2070, 3020), dur=.06),
)
_d = None


def say(word):
    """A word as speech sounds. {D R IY M} spells them directly."""
    global _d
    if word.startswith("{"):
        p = word.strip("{}").upper().split()
    else:
        if _d is None:
            import cmudict; _d = cmudict.dict()
        w = re.sub(r"[^a-z']", "", word.lower())
        if w not in _d: raise ValueError(f"I don't know how to say '{word}'. Spell its sounds, like {{D R IY M}}. Sounds: {' '.join([*VOW, *CON])}")
        p = [re.sub(r"\d", "", x) for x in _d[w][0]]
    for x in p:
        if x not in VOW and x not in CON: raise ValueError(f"'{x}' is not a speech sound. Sounds: {' '.join([*VOW, *CON])}")
    return p


def syllables(p):
    """[(onset, vowel, coda)]: consonants go to the next vowel when they can start a syllable in English."""
    v = [i for i, x in enumerate(p) if x in VOW]
    if not v: raise ValueError(f"no vowel in {' '.join(p)}")
    cut = [0]
    for a, b in zip(v, v[1:]):
        c = p[a + 1:b]; k = min(1, len(c))
        if len(c) >= 2 and (c[-1] in "RLWY" and CON[c[-2]]["kind"] in ("stop", "fric") or c[-2] == "S" and c[-1] in ("P", "T", "K", "M", "N", "L", "W")): k = 2
        if len(c) >= 3 and k == 2 and c[-3] == "S" and CON[c[-2]]["kind"] == "stop": k = 3
        cut.append(b - k)
    cut.append(len(p)); return [(p[cut[i]:v[i]], p[v[i]], p[v[i] + 1:cut[i + 1]]) for i in range(len(v))]


# ---------------------------------------------------------------- other languages
# One entry of LANG per language, and nothing about any language anywhere else: its sounds, in the names the singing voices' own dictionaries for that language are written in
# (models/svs/voices/NAME/dsdur/dsdict-LANG.yaml), and how a written word becomes those sounds, its syllables and its stress. English, above, is untouched and is `en` here.
#   vowels  the sounds a syllable is sung on             carry  consonants that hold the pitch like a vowel (a note can settle on them)
#   soft    consonants so near a vowel that a vowel's start after them is told apart by a few dB only
#   kind    stop, voiced, fric, glide: how long a singer keeps the consonant beside a short vowel
#   alt     other names a voice's dictionary may use for a sound, tried in order when it has not the first
#   light   words that carry no stress in a phrase (articles, prepositions, the short pronouns)
#   read    word -> (sounds, the position of the stressed vowel among them)
#   split   the consonants between two vowels -> how many of them start the next syllable
LANG = {}


def _es_read(word):
    """A Spanish word as sounds, by the rules of its spelling, and the place of its stressed vowel. Sounds: a e i o u; the glides y w (before the vowel: 'puedo' p w e D o) and I U (after it:
    'bailando' b a I l a n d o); p t k b d g and their soft forms B D G (between vowels); ch f s x (jota) z (c before e or i, and z: a voice sings it as s or as th) Y (ya, yo) ll;
    m n gn (ñ); l r (one tap) rr (rolled). Two strong vowels (a e o) are two syllables, a weak one (i u) beside another vowel glides unless it carries a written accent."""
    import unicodedata
    w = "".join(c for c in unicodedata.normalize("NFC", word).lower() if c in "abcdefghijklmnopqrstuvwxyzáéíóúüñ"); n = len(w); V = "aeiouáéíóú"; plain = dict(zip("áéíóú", "aeiou"))
    if not w: raise ValueError(f"'{word}' has no letters")
    U = []; P = []; lead = None; i = 0  # U: ("c", sound) or ("v", vowel, s strong | w weak | x with a written accent). P: the letter each begins at (a silent letter before it is its own)
    while i < n:
        c = w[i]; a = w[i + 1] if i + 1 < n else ""; j = i + 1; before = U[-1][1] if U and U[-1][0] == "c" else None; start = not U; out = []; was = len(U)
        if c in "aeo": U.append(("v", c, "s"))
        elif c in "áéíóú": U.append(("v", plain[c], "x"))
        elif c in "iuü": U.append(("v", "u" if c == "ü" else c, "w"))
        elif c == "y": out = ["Y"] if a and a in V else U.append(("v", "i", "w")) or []
        elif c == "h": pass  # silent, and it does not keep two vowels apart ('ahumar')
        elif c == "c":
            if a == "h": out = ["ch"]; j = i + 2
            else: out = ["z" if a and a in "eiéí" else "k"]
        elif c == "q": out = ["k"]; j = i + 2 if a == "u" else i + 1
        elif c == "g":
            if a and a in "eiéí": out = ["x"]
            else:
                out = ["g" if start or before == "n" else "G"]
                if a == "u" and i + 2 < n and w[i + 2] in "eiéí": j = i + 2  # gue, gui: the u is not said (güe, güi: it is)
        elif c in "bv": out = ["b" if start or before in ("m", "n") else "B"]
        elif c == "d": out = ["d" if start or before in ("n", "l") else "D"]
        elif c == "j": out = ["x"]
        elif c == "l":
            if a == "l": out = ["ll"]; j = i + 2
            else: out = ["l"]
        elif c == "ñ": out = ["gn"]
        elif c == "r":
            if a == "r": out = ["rr"]; j = i + 2
            else: out = ["rr" if start or before in ("n", "l", "s") else "r"]
        elif c == "x": out = ["s"] if start else ["k", "s"]
        elif c == "p" and start and a == "s": pass  # psicologia
        else: out = [c]  # f k m n p s t w z
        U += [("c", s) for s in out]
        if len(U) > was: P += [i if lead is None else lead] * (len(U) - was); lead = None
        elif lead is None: lead = i
        i = j
    out = []; at = []; acc = None; k = 0
    def put(s, k): out.append(s); at.append(P[k])
    while k < len(U):
        if U[k][0] == "c": put(U[k][1], k); k += 1; continue
        e = k
        while e < len(U) and U[e][0] == "v": e += 1
        while k < e:  # a run of vowels: every strong or accented one is a syllable; a weak one before another vowel glides into it, a weak one after a strong one glides off it
            if U[k][2] == "w" and k + 1 < e: put("y" if U[k][1] == "i" else "w", k); k += 1
            put(U[k][1], k); k += 1
            if U[k - 1][2] == "x": acc = len(out) - 1
            if U[k - 1][2] != "w" and k < e and U[k][2] == "w": put("I" if U[k][1] == "i" else "U", k); k += 1
    nv = [q for q, s in enumerate(out) if s in "aeiou"]
    if not nv: raise ValueError(f"'{word}' has no vowel")
    if acc is None: acc = nv[-2] if len(nv) > 1 and w[-1] in "aeiouns" else nv[-1]  # no written accent: the syllable before last when the word ends in a vowel, n or s; else the last
    return out, acc, at, w


def _es_split(c):
    return 2 if len(c) >= 2 and c[-1] in ("l", "r") and c[-2] in ("p", "b", "B", "f", "k", "g", "G", "t", "d", "D") and not (c[-1] == "l" and c[-2] in ("t", "d", "D")) else min(1, len(c))


LANG["es"] = dict(
    name="Spanish", vowels=("a", "e", "i", "o", "u"), carry=("m", "n", "gn", "l", "ll", "r", "rr", "w", "y", "I", "U"), soft=("l", "ll", "r", "w", "y", "Y", "I", "U", "B", "D", "G"),
    kind=dict(p="stop", t="stop", k="stop", ch="stop", b="voiced", d="voiced", g="voiced", B="voiced", D="voiced", G="voiced", Y="voiced", f="fric", s="fric", z="fric", x="fric",
              m="glide", n="glide", gn="glide", l="glide", ll="glide", r="glide", rr="glide", w="glide", y="glide", I="glide", U="glide"),
    glide=dict(before=("y", "w"), after=("I", "U")),
    alt=dict(gn=("ny", "nJ", "N"), ll=("Y", "y", "j"), Y=("y", "ll", "j"), I=("y", "i"), U=("w", "u"), y=("i",), w=("u",), z=("s", "th"), x=("h", "hh"), B=("b",), D=("d",), G=("g",), rr=("r",), r=("dx", "rr")),
    light=set("el la los las lo le les me te se nos os mi tu su mis tus sus de del al a en con sin por para que y e o u ni si pero mas como cuando donde desde hasta sobre entre hacia tras ante bajo "
              "contra aunque porque pues sino".split()),
    # the nearest English sound, for what was measured on English and is only an estimate here (how long a consonant lasts, what kind of sound it is): tools/steer.py's writer reads it
    like=dict(a="AA", e="EH", i="IY", o="OW", u="UW", p="P", t="T", k="K", b="B", d="D", g="G", B="V", D="DH", G="G", ch="CH", f="F", s="S", z="S", x="HH", Y="Y", ll="Y", m="M", n="N", gn="N", l="L", r="R", rr="R", w="W", y="Y", I="Y", U="W"),
    read=_es_read, split=_es_split)  # read(word) -> (sounds, the place of the stressed vowel, the letter each sound begins at, the letters); split(consonants between two vowels) -> how many start the next syllable


def tongue(lang):
    """The entry of LANG for a language, or one plain line that says which languages there are."""
    if lang not in LANG: raise ValueError(f"I have no rules for the language '{lang}'. Languages: en, {', '.join(LANG)}")
    return LANG[lang]


def _parts(word, lang):
    """A word of a language other than English: its sounds, which of them are vowels, where each syllable starts, the stressed vowel, and the letters behind the sounds."""
    L = tongue(lang); V = L["vowels"]; G = L["glide"]; at = w = None
    if word.startswith("{"):
        p = word.strip("{}").split(); acc = None
        for x in p:
            if x not in V and x not in L["kind"]: raise ValueError(f"'{x}' is not a {L['name']} sound. Sounds: {' '.join([*V, *L['kind']])}")
    else: p, acc, at, w = L["read"](word)
    v = [i for i, x in enumerate(p) if x in V]
    if not v: raise ValueError(f"no vowel in {' '.join(p)}")
    cut = [0]
    for a, b in zip(v, v[1:]):
        c = p[a + 1:b]; off = 0; on = 0
        while off < len(c) and c[off] in G["after"]: off += 1  # a glide off the vowel stays with it
        while on < len(c) - off and c[len(c) - 1 - on] in G["before"]: on += 1  # a glide into the next vowel goes with it, behind the consonants that start that syllable
        cut.append(b - on - L["split"](c[off:len(c) - on]))
    cut.append(len(p)); return p, v, cut, acc, at, w


def spell(word, lang="en"):
    """A word as syllables [(onset, vowel, coda)] in the sounds of its language, and the number of its stressed syllable (None for English: cmudict marks that, see its users).
    {p w e D o} spells the sounds directly, in that language's names."""
    if lang == "en": return syllables(say(word)), None
    p, v, cut, acc, at, w = _parts(word, lang)
    return [(p[cut[i]:v[i]], p[v[i]], p[v[i] + 1:cut[i + 1]]) for i in range(len(v))], (None if acc is None else v.index(acc))


def written(word, lang):
    """A written word of a language other than English cut into its syllables, for a score: 'corazón' -> co ra zón (lower case, the accents kept: they say where the stress falls)."""
    p, v, cut, acc, at, w = _parts(word, lang)
    if at is None: return [word]
    c = [0] + [at[k] for k in cut[1:-1]] + [len(w)]; return [w[a:b] for a, b in zip(c, c[1:])]


def stresses(word, lang):
    """For each syllable of a word of a language other than English: 2 where its stress falls, 0 elsewhere; all 0 for a word that carries none in a phrase ('de', 'la', 'sin')."""
    L = tongue(lang); syl, acc = spell(word, lang)
    if "".join(c for c in word.lower() if c.isalpha()) in L["light"] and not word.startswith("{"): return [0] * len(syl)
    return [2 if k == (len(syl) - 1 if acc is None else acc) else 0 for k in range(len(syl))]


def about(lang="en"):
    """What a singer needs to know of a language's sounds: dict(vowels, carry, soft, kind)."""
    if lang == "en": return dict(vowels=tuple(VOW), carry=("M", "N", "NG", "L", "R", "W", "Y"), soft=("L", "R", "W", "Y", "HH"), kind={k: ("glide" if c["kind"] in ("nasal", "glide") else "fric" if c["kind"] in ("fric", "h") else "voiced" if c.get("v") else "stop") for k, c in CON.items()})
    L = tongue(lang); return {k: L[k] for k in ("vowels", "carry", "soft", "kind")}


# ---------------------------------------------------------------- accents: other sounds for the same English words
# One entry of ACCENT per accent, and nothing about any accent anywhere else. An accent is, to a first approximation, other sounds for the same words: its rules rewrite the sounds of
# each English word after the dictionary (say) and before a voice's own names for them (tools/neural.py). A rule is (the sounds it is for, when, what they become, what it does in
# plain words or None for a change not worth telling[, strength]):
#   when      None (always) or a test of the sound in its place c: c.p the sound, c.prev and c.next its neighbours in the phrase (None at a pause and at the ends), c.next2 the one
#             after, c.first / c.last whether it begins / ends its word, c.slot (on: before its syllable's vowel, v: the vowel, co: after it), c.weak (its syllable carries no
#             stress), c.word the written word, c.letter the vowel letter behind its syllable's vowel where the spelling tells
#   becomes   the sounds in its place ("" for none), or a function of c that gives them. `a|b` is a, or b on a voice that has not every sound of a. A sound is named as English
#             names it, or Q (the stop in the throat of 'uh-oh'), or `es:o` for a sound of another language of LANG that the voice has (its own Spanish o). A vowel stays one
#             vowel: an accent never changes the number of syllables, so a line keeps its notes
#   strength  1 light, 2 the usual (when absent), 3 full: accent=london uses the rules up to 2, london-light up to 1, london-full all of them
# base: the accent these rules are applied on top of.  into: the language whose sounds the whole word is sung in (a name without a prefix is then that language's, English ones
# are `en:SH`, and only a voice that has the language sings the accent).  Measured in research/voice/notes/accents.md.
ACCENT = {}
_VX = {*VOW, "AX"}
_forms = lambda words: {f for b in words.split() for f in (b, b + "s", b + "es", b + "ed", b + "d", b + "ing", b + "er", b + "ers", b + "'s", *((b[:-1] + "ing", b[:-1] + "er") if b.endswith("e") else ()))}
# the words that have the broad a in the south of England (it is a list, not a rule: 'pass' has it and 'mass' has not)
_BATH = _forms("ask after afternoon answer aunt bath basket blast branch brass calf can't cast castle chance chant class clasp command craft dance daft demand disaster draft enchant enhance "
               "example fast fasten france glance glass grant grasp grass half last laugh laughter mask master nasty pass past path plant plaster raft rather sample shaft shan't slant staff stance "
               "task trance vast advance advantage")
_OF = set("from of what what's was wasn't because 'cause".split())  # said with the rounded o there, with 'uh' in America
_o = lambda c: (c.letter or ("o" if "o" in c.word else "")) == "o"  # is this vowel written with an o?

ACCENT["british"] = dict(name="southern English", rules=[
    ("R", lambda c: c.next not in _VX, "", "no r after a vowel (car, morning), unless a vowel follows"),
    ("ER", lambda c: c.next in _VX, "AX R", "er as a plain 'uh' (never, girl)"), ("ER", None, "AX", "er as a plain 'uh' (never, girl)"),
    ("AE", lambda c: not c.weak and c.word in _BATH, "AA", "the broad a of dance, last and can't"),
    ("AA", lambda c: (c.next != "R" or c.next2 in _VX) and (_o(c) or c.prev == "W"), "AO", "the rounded o of hot, body and want"),
    ("AH", lambda c: c.word in _OF, "AO", "the rounded o in from, of, what and was"),
    ("UW", lambda c: not c.first and c.prev in ("T", "D", "N") and bool(re.search("u|ew", c.word)) and "oo" not in c.word, "Y UW", "a y in new and tune")])

ACCENT["london"] = dict(name="London street", base="british", rules=[
    ("TH", lambda c: c.first, "T", "th as t at a word's start (thing)"), ("TH", None, "F", "th as f inside and at the end of a word (nothing, mouth)"),
    ("DH", lambda c: c.first, "D", "th as d at a word's start (the, that, this)"), ("DH", None, "V", "th as v inside and at the end of a word (brother, with)"),
    # the t that London stops in the throat: after a vowel, n or l, when it ends a syllable ('right', 'what a') or starts a weak one inside a word ('booty', 'water'); never 'tr'
    ("T", lambda c: not c.first and c.prev in {*_VX, "N", "L"} and c.next != "R" and (c.slot == "co" or c.weak and c.next in _VX), "Q|T", "t as a stop in the throat between vowels and at a word's end (booty, right)"),
    ("EY", None, "es:e|EH", "the long a as one vowel (shake, stay)"), ("OW", None, "es:o|AO", "the long o as one vowel (go, home)"),
    ("AY", None, "AA", "the long i as a broad a (my, right)", 3), ("NG", lambda c: c.last and c.weak and c.prev == "IH", "N", "-ing as -in (going)", 3)])

ACCENT["latin"] = dict(name="Spanish-speaking", into="es", rules=[
    ("IH", None, "i", "the short i as the i of 'si' (this, with)"), ("AE", None, "a", "the a of cat as the Spanish a"),
    ("AA", _o, "o", "the o of hot as the Spanish o"), ("AA", None, "a", None),
    ("AH", lambda c: c.weak, lambda c: c.letter or "a", "the weak vowel as the written one (the: de, tonight: tu-nait)"),
    ("AH", lambda c: c.letter == "o" and c.prev != "W", "o", "the vowel of love and come as o"), ("AH", None, "a", "the vowel of but and up as a"),
    ("ER", None, lambda c: ("o" if c.letter == "o" else c.letter if c.weak and c.letter in ("a", "u") else "e") + " r", "er as a vowel and a tapped r (never, world)"),
    ("EY", None, "e I", None), ("AY", None, "a I", None), ("OY", None, "o I", None), ("AW", None, "a U", None), ("OW", None, "o", "the long o as one vowel (go, home)"),
    ("IY", None, "i", None), ("EH", None, "e", None), ("AO", None, "o", None), ("UH UW", None, "u", None),
    ("TH", None, "t", "th as t (think, with)"), ("DH", lambda c: c.first, "d", "th as d (the, that)"), ("DH", None, "D", None),
    ("V", lambda c: c.last, "f", "v as f at a word's end (love)"), ("V", lambda c: c.first, "b", "v as b (very)"), ("V", None, "B", "v as the soft b (never)"),
    ("Z", None, "s", "z as s (is, crazy)"), ("SH", None, "ch", "sh as ch (shake)", 3), ("SH ZH", None, "en:SH", None), ("JH", None, "Y", "j as the y of 'yo' (just)"),
    ("HH", None, "x", "h as the Spanish j (hot, home)"), ("R", lambda c: c.first, "rr", "a rolled r at a word's start (right)", 3), ("R", None, "r", "r as one tap of the tongue (from, right)"),
    ("B D G", lambda c: not c.first and c.prev in _VX and c.next in _VX, lambda c: c.p, "b, d and g soft between vowels (body, lady)"),  # Spanish names its soft b, d and g B, D and G
    ("P T K", None, lambda c: c.p.lower(), "p, t and k without their puff of air"), ("NG", None, "en:NG|n", None), ("W", None, "w", None), ("Y", None, "y", None),
    ("B D G CH F S M N L", None, lambda c: c.p.lower(), None)])


def accent(name):
    """(the entry of ACCENT, the strength 1 to 3) for an accent as a line names it (london, london-light, london-full), or one plain line that says which accents there are."""
    nm, _, s = str(name or "").partition("-")
    if nm not in ACCENT or s not in ("", "light", "full"): raise ValueError(f"I have no accent '{name}'. Accents: {', '.join(ACCENT)} (and NAME-light, NAME-full)")
    return ACCENT[nm], dict(light=1, full=3).get(s, 2)


def home(sound, lang="en"):
    """(a sound's own name, the language it is a sound of): `es:o` is the Spanish o inside a line of another language; a name without a prefix is of the line's language."""
    l, _, s = sound.rpartition(":"); return s, l or lang


def _vowel(sound, lang):
    s, l = home(sound, lang); return s in _VX if l == "en" else s in LANG[l]["vowels"]


def _stress(word):
    """cmudict's mark on each vowel of an English word ('0' weak, '1' and '2' said); every vowel of a word spelled as sounds is said."""
    if word.startswith("{"): return ["1"] * sum(x in VOW for x in word.strip("{}").upper().split())
    say(word); return [x[-1] for x in _d[re.sub(r"[^a-z']", "", word.lower())][0] if x[-1].isdigit()]


def _letters(word, n):
    """The vowel letter behind each of an English word's n vowels, where its spelling has as many groups of vowel letters (a silent last e apart): 'tonight' o i, 'station' a o
    (a group's last letter), 'people' o e. None where the spelling does not tell."""
    w = re.sub(r"[^a-z]", "", word.lower()).replace("qu", "q"); g = re.findall(r"[aeiou]+|(?<=[^aeiou])y", w)
    if len(g) == n + 1 and re.search(r"[^aeiou]e$", w): g = g[:-1]
    return ["i" if x[-1] == "y" else x[-1] for x in g] if len(g) == n and not word.startswith("{") else None


class _Place:
    """One sound of a phrase as a rule sees it."""
    __slots__ = "p prev next next2 first last slot weak word letter".split()


def accented(syl, has=lambda sound, lang: True, told=None):
    """A phrase's syllables (vocal.phrase) in the sounds of the accent its line names, for a voice that `has(sound, language)`; the phrase itself when the line names none.
    told: a list that receives (what the rule does, the word) for every sound a rule changed. A phrase sung into another language's sounds carries that language on every syllable."""
    name = next((y["accent"] for y in syl if y.get("accent")), None)
    if not name: return syl
    A, level = accent(name); S = []; k = 0; wn = 0
    while k < len(syl):  # the phrase as one row of sounds, each knowing its syllable, its word and whether a pause comes before it
        w = syl[k]["word"]; st = _stress(w); n = max(1, len(st)); lt = _letters(w, n) or [None] * n
        for j in range(min(n, len(syl) - k)):
            y = syl[k + j]; i0 = len(S); nfo = dict(k=k + j, w=wn, weak=j < len(st) and st[j] == "0", word=re.sub(r"[^a-z']", "", w.lower()), letter=lt[j])
            S += [dict(nfo, p=p, slot=sl) for sl, ps in (("on", y["on"]), ("v", [y["v"]]), ("co", y["co"])) for p in ps]
            if k + j and y["t"] - (syl[k + j - 1]["t"] + syl[k + j - 1]["d"]) > .06: S[i0]["gap"] = True
        k += n; wn += 1
    chain = []; a = A
    while a: chain.insert(0, a); a = ACCENT.get(a.get("base"))
    for a in chain:
        into = a.get("into", "en"); out = []; gap = False
        for i, x in enumerate(S):
            c = _Place(); c.p = x["p"]; nx = S[i + 1] if i + 1 < len(S) and not S[i + 1].get("gap") else None; n2 = S[i + 2] if nx and i + 2 < len(S) and not S[i + 2].get("gap") else None
            c.prev = S[i - 1]["p"] if i and not x.get("gap") else None; c.next = nx and nx["p"]; c.next2 = n2 and n2["p"]; c.first = not i or S[i - 1]["w"] != x["w"]; c.last = i + 1 == len(S) or S[i + 1]["w"] != x["w"]
            c.slot = x["slot"]; c.weak = x["weak"]; c.word = x["word"]; c.letter = x["letter"]; new = [x["p"] if into == "en" else f"en:{x['p']}"]; gap = gap or bool(x.get("gap"))
            for snd, when, becomes, what, lvl in ((*r, 2)[:5] for r in a["rules"]):
                if x["p"] in snd.split() and lvl <= level and (when is None or when(c)):
                    alts = [b.split() for b in (becomes(c) if callable(becomes) else becomes).split("|")] or [[]]; got = next((b for b in alts if all(has(*home(s, into)) for s in b)), None)
                    if got is None and into != "en": raise ValueError(f"the {a['name']} accent is sung with a voice's own {LANG[into]['name']} sounds, and this voice has not '{alts[0][0]}'")
                    if got is not None and (into != "en" or got != [x["p"]]):  # (into another language every name is new: B is then its soft b)
                        new = got
                        if told is not None and what: told.append((what, x["word"]))
                    break
            if x["slot"] == "v":  # a vowel stays one vowel: what comes before it joins the consonants that lead to it, what comes after joins those that follow
                v = next((q for q, s in enumerate(new) if _vowel(s, into)), None)
                if v is None: raise ValueError(f"the {a['name']} accent leaves '{x['word']}' without a vowel ({x['p']} -> {' '.join(new) or 'nothing'})")
                slots = ["on"] * v + ["v"] + ["co"] * (len(new) - v - 1)
            else: slots = [x["slot"]] * len(new)
            for s, sl in zip(new, slots):  # a pause before a sound that is gone stands before the next one
                z = {q: v_ for q, v_ in x.items() if q != "gap"}; z.update(p=s, slot=sl)
                if gap: z["gap"] = True; gap = False
                out.append(z)
        S = out
    into = A.get("into", "en"); res = []
    for k, y in enumerate(syl):
        mine = [x for x in S if x["k"] == k]; z = {q: v for q, v in y.items() if q != "accent"}
        res.append(dict(z, on=[x["p"] for x in mine if x["slot"] == "on"], v=next(x["p"] for x in mine if x["slot"] == "v"), co=[x["p"] for x in mine if x["slot"] == "co"], spoken=name, **(dict(lang=into) if into != "en" else {})))
    return res


def changed(told):
    """What an accent did to a line, for a person: 'th as d at a word's start (the, that, this): the, the; ...' from the list `accented` fills."""
    by = {}
    for what, word in told: by.setdefault(what, []).append(word)
    return "; ".join(f"{what.split(' (')[0]}: {', '.join(dict.fromkeys(ws))}" for what, ws in by.items())
