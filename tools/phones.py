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
