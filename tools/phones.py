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
