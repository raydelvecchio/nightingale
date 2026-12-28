"""The teacher: writes sung English lines with their exact alignment, for the studio's own model to learn from.
teach.py make [N] [--voices azure,leona,tiger,canary] | check [K] | count
Each clip is a few seconds of house-style lyric sung by a DiffSinger voice through neural.py, saved as models/own/data/extra/T-VOICE/NAME.wav with NAME.json beside it, in the data contract
of research/voice/notes/own.md: the phonemes, how long each lasted, the written note under each, which word each belongs to, tempo and where the beat is. `source` is "teacher".
Clip N is always the same clip (its number decides voice, words, melody, tempo and controls), so `make` can be stopped and started again: it only writes what is missing.
What varies, because it is what the own model must learn to be steered by: tempo 90 to 150, the voice's whole comfortable range, notes from sixteenths to four-beat holds, rests,
one to four syllables a word, the bank's colours, breath and tension, and words that end in every consonant English has."""
import json, os, sys, time
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import neural
from neural import ROOT, SR, VOW
from phones import say, syllables

OUT = f"{ROOT}/models/own/data/extra"
VOICES = ["azure", "leona", "tiger", "canary"]
BLOCK = 20  # clips in a row by one voice, so only one voice's models are in memory
# colours of each bank that are worth learning, how often, and the technique the own model calls them
COLOURS = dict(azure=[("CORE", 5, None), ("GLOW", 2, None), ("AURA", 2, "breathy"), ("OPEN", 1, None), ("DUSK", 1, None)], leona=[("Core", 5, None), ("CatNap", 2, "breathy"), ("CatNip", 1, "belt")],
               tiger=[("fresh", 4, None), ("disco", 2, None), ("vinyl", 2, None), ("electric", 1, "belt"), ("glam", 1, None), ("mystic", 1, "breathy")], canary=[("arc", 4, None), ("spark", 2, None), ("voltage", 1, "belt")])
HOOKS = """hold me close tonight | don't let go | take me higher | feel the love | give it up | into the night | dance with me | let the music play | lose control | can you feel it | all night long
set me free | back to life | move your body | touch the sky | one more time | in the dark | show me love | keep on moving | your love is mine | heart of glass | never let me down | i need your love
waiting for the sun | run away with me | deep inside my soul | turn the lights down low | we are the night | stay with me | bring it back | higher and higher | feel the rhythm | lost in the sound
you make me feel alive | i can't get enough | love will find a way | take my breath away | follow the light | burning like a fire | hands up in the air | this is our time | nothing can stop us
breathe with me | i was made for this | watch the sun rise | hearts beat as one | let it all go | everybody dance | give me a reason | close your eyes and dream | we belong to the night
right here right now | til the morning comes | shake it off | over and over again | the bass is calling | i just want your touch | rise above the noise | feel the heat | walking on a dream
somebody save me | where did you go | i know you want it | believe in the magic | love is all we need | wake me up | this is how we move | caught in a wave | back to the beach | what a night
only you can save me | drop the beat | push it to the edge | stronger than before | lights on the bridge | a taste of your love | play that song again | the world is ours | hold on to the edge
smooth like the breeze | rich and strange | fresh as the dawn | with every breath | both of us | a rush of gold | watch the clock stop | pull me back | such a thrill | give us the stage
big dreams of love | the mirage is gone | pure garage | a little bit of faith | the truth is in the dance | bathe in the light | reach for the stars | cold hands warm heart | fade to black""".replace("\n", " | ")
# words by the sound they end in, so every clip can be given endings the own model is weak on
ENDS = dict(P="up stop deep keep hope drop step trip sleep top", B="club job rub web grab tribe vibe globe", T="night light heart beat heat sweet late wait hot lost", D="hold need mind good road wild blind loud world side",
            K="back dark break take look talk rock like shake wake", G="big dog bag leg drug hug vogue", CH="touch reach much catch watch each such beach", JH="edge stage change bridge age strange huge page",
            F="life love's".split()[0] + " off half safe laugh rough enough leaf", V="love give live move above save wave believe leave", TH="breath faith truth both earth mouth youth north", DH="breathe smooth bathe soothe",
            S="kiss place voice face bass loose chase dance peace this", Z="eyes days rise lose please these noise skies ways cause", SH="rush fresh wish crash push flash", ZH="garage mirage beige massage",
            M="time dream home flame name calm room come same", N="sun run alone again rain down moon line one mine", NG="long song sing bring young strong wrong thing ring",
            L="feel soul all fall call real still whole smile tell", R="fire higher more star near here together forever over", V2="free sky day you me go way true blue stay glow now why")
LINKS = "the my your a this our in on to with and for all so just".split()
NOTE = "C C# D D# E F F# G G# A A# B".split()


def known(w):
    try: return len(syllables(say(w)))
    except ValueError: return 0


def plan(n):
    """Everything about clip n, decided by its number alone."""
    rng = np.random.default_rng(n * 7919 + 13); voices = plan.voices; v = voices[(n // BLOCK) % len(voices)]; lo, hi = neural.span(v) or (48, 72); lo, hi = lo + 1, hi - 1
    cs = COLOURS.get(v, [(None, 1, None)]); col, _, tech = cs[rng.choice(len(cs), p=np.array([c[1] for c in cs], float) / sum(c[1] for c in cs))]; spec = f"{v}/{col}" if col else v
    bpm = float(rng.choice([rng.integers(90, 151), 120, 124, 126, 128, 130, 140])); beat = 60 / bpm; kind = rng.choice(["hook", "fast", "hold", "ends"], p=[.35, .25, .2, .2])
    hooks = [h.strip() for h in HOOKS.split("|") if h.strip()]; words = []; cons = [k for k in ENDS if k != "V2"]
    while len(words) < 4:  # the words: one or two hooks, often said twice, or a line built around word endings
        if kind == "ends" or rng.random() < .25:
            k = cons[(n + len(words)) % len(cons)]; pool = ENDS[k].split(); m = int(rng.integers(2, 5)); ws = []
            for _ in range(m): ws += ([str(rng.choice(LINKS))] if rng.random() < .45 else []) + [str(rng.choice(pool if rng.random() < .75 else ENDS[str(rng.choice(list(ENDS)))].split()))]
            words.append(ws)
        else:
            h = str(rng.choice(hooks)).split(); words.append(h)
            if rng.random() < .35: words.append(h[-int(rng.integers(1, len(h) + 1)):] if rng.random() < .5 else h)
    words = [[w for w in ph if known(w)] for ph in words]; words = [p for p in words if p]
    # the melody walks a scale inside the voice's range; the rhythm is of its kind
    root = int(rng.integers(0, 12)); minor = rng.random() < .7; sc = [(root + s) % 12 for s in ([0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11])]; notes = [m for m in range(int(np.ceil(lo)), int(hi) + 1) if m % 12 in sc]
    centre = rng.uniform(.15, .85); i = int(centre * (len(notes) - 1)); width = max(3, int(rng.integers(4, 9)))
    lens = dict(hook=([.5, 1, 1.5, 2], [.35, .4, .15, .1]), fast=([.25, .5, 1], [.4, .45, .15]), hold=([.5, 1, 2, 3, 4], [.2, .3, .2, .15, .15]), ends=([.5, 1, 1.5, 2], [.25, .45, .15, .15]))[kind]
    toks = []; t = 0.; limit = rng.uniform(4.5, 8.5); marks = []
    for pi, ph in enumerate(words):
        if pi:
            r = float(rng.choice([.5, 1, 1, 2])); toks.append(f"_:{r:g}"); t += r * beat
        for wi, w in enumerate(ph):
            ns = []; bs = []; k = known(w)
            for s_ in range(k):
                i = int(np.clip(i + rng.choice([-2, -1, -1, 0, 0, 1, 1, 2, 3, -3]), max(0, int(centre * (len(notes) - 1)) - width), min(len(notes) - 1, int(centre * (len(notes) - 1)) + width)))
                b = float(rng.choice(lens[0], p=lens[1])); b = float(rng.choice([2, 3, 4])) if wi == len(ph) - 1 and s_ == k - 1 and kind in ("hold", "hook") and rng.random() < .6 else b
                nm = lambda j: NOTE[notes[j] % 12] + str(notes[j] // 12 - 1)
                if b >= 1 and rng.random() < .08 and 0 < i < len(notes) - 1: j = i + int(rng.choice([-1, 1])); ns.append(f"{nm(i)}~{nm(j)}"); bs.append(f"{b / 2:g}~{b / 2:g}"); i = j  # one syllable over two notes
                else: ns.append(nm(i)); bs.append(f"{b:g}")
                t += b * beat
            toks.append(f"{w}{'!' if rng.random() < .06 else '?' if rng.random() < .06 else ''}:{'/'.join(ns)}:{'/'.join(bs)}")
        if t > limit: break
    ctl = dict(tight=0., life=float(np.round(rng.choice([1, 1, 1, .6, 1.4]), 1)), gender=float(np.round(np.clip(rng.normal(0, .12), -.3, .3), 2)), speed=float(np.round(rng.choice([1, 1, 1, .88, 1.15]), 2)))
    if rng.random() < .3: ctl["breath"] = float(rng.choice([-3, 3, 5])); tech = "breathy" if ctl["breath"] >= 3 and not tech else tech
    if rng.random() < .3: ctl["tension"] = float(rng.choice([-.5, .5]))
    return dict(n=n, voice=v, spec=spec, bpm=bpm, key=f"{NOTE[root]} {'minor' if minor else 'major'}", line=" ".join(toks), kind=kind, ctl=ctl, tech=tech, text=" ".join(w for p in words for w in p), seconds=t)


plan.voices = VOICES


def clip(P, lead=.5, tail=.35):
    """Sing a plan; returns the audio and the sidecar the own model's data contract asks for."""
    syl = neural.phrase(P["line"], P["bpm"]); x, ld = neural.perform(syl, P["spec"], P["n"] + 1, lead=lead, tail=tail, **P["ctl"]); L = neural.perform.last; hop = L["hop"]
    e = np.cumsum(np.r_[0, L["dur"]]) * hop; n = int(round(e[-1] * SR)); x = neural.polish(x); x = np.pad(x, (0, max(0, n - len(x))))[:n]
    wid = []; k = -1  # the word each syllable belongs to
    for i, y in enumerate(syl):
        if i == 0 or not same(syl, i): k += 1
        wid.append(k)
    ph, du, no, wo = [], [], [], []; nw = 0; seen = {}
    for j, (nm, o) in enumerate(zip(L["names"], L["own"])):
        a, b = float(e[j]), float(e[j + 1]); nm = "AH" if nm == "AX" else nm
        if o is None: ph.append(nm); du.append(b - a); no.append(0); wo.append(("rest", j)); continue
        y = syl[o]
        if nm == y["v"] or (nm == "AH" and y["v"] == "AH"):  # a vowel sung over several notes is written once per note
            tt = y["t"] + ld; cuts = []
            for m, d in y["notes"]: cuts.append((max(a, tt) if cuts else a, m)); tt += d
            cuts = [(s_, m) for s_, m in cuts if s_ < b - .01] or [(a, y["notes"][0][0])]
            for q, (s_, m) in enumerate(cuts): ph.append(nm); du.append((cuts[q + 1][0] if q + 1 < len(cuts) else b) - s_); no.append(int(round(m))); wo.append(("w", wid[o]))
        else:
            first = L["names"][:j].count(y["v"]) == 0 or j < next((q for q, (n2, o2) in enumerate(zip(L["names"], L["own"])) if o2 == o and (n2 == y["v"] or n2 == "AX")), 10 ** 9)
            ph.append(nm); du.append(b - a); no.append(int(round(y["notes"][0][0] if first else y["notes"][-1][0]))); wo.append(("w", wid[o]))
    for w in wo:
        if w not in seen: seen[w] = nw; nw += 1
    side = dict(ph=ph, ph_durs=[round(d, 5) for d in du], notes=no, words=[seen[w] for w in wo], source="teacher", tier="dry", bpm=P["bpm"], beat0=round(ld + syl[0]["t"], 4), key=P["key"], lang="en", text=P["text"],
                teacher=dict(model="DiffSinger", voice=P["spec"], controls=P["ctl"], line=P["line"], kind=P["kind"], n=P["n"], pitch_hop=hop, pitch_midi=[round(float(v), 2) for v in L["pitch"]]))
    if P["tech"]: side["tech"] = [P["tech"]]
    return x, side


def same(syl, i):
    """Is syllable i part of the same word as the one before? phrase() gives each word's syllables in a row with the word's text."""
    if syl[i]["word"] != syl[i - 1]["word"]: return False
    n = known(syl[i]["word"]); j = i
    while j > 0 and syl[j - 1]["word"] == syl[i]["word"]: j -= 1
    return (i - j) % max(1, n) != 0


def path(P): return f"{OUT}/T-{P['voice']}/t{P['n']:05d}"


def make(total, voices):
    plan.voices = voices; done = 0; t0 = time.time(); cur = None
    for n in range(total):
        P = plan(n); f = path(P)
        if os.path.exists(f + ".json") and os.path.exists(f + ".wav"): continue
        if cur != P["voice"]: neural._banks.clear(); cur = P["voice"]  # one voice's models in memory at a time
        try: x, side = clip(P)
        except ValueError as e: print(f"  t{n:05d} skipped: {e}", flush=True); continue
        os.makedirs(os.path.dirname(f), exist_ok=True); sf.write(f + ".wav", x, SR, subtype="PCM_16"); json.dump(side, open(f + ".json.tmp", "w")); os.replace(f + ".json.tmp", f + ".json"); done += 1
        if done % 10 == 0: print(f"t{n:05d} {P['spec']} {P['bpm']:.0f} bpm {len(x) / SR:.1f} s | {done} new in {(time.time() - t0) / 60:.1f} min", flush=True)
    link = f"{ROOT}/models/own/data/teacher"; os.makedirs(link, exist_ok=True)  # the same folders, under the name people look for
    for v in voices:
        if os.path.isdir(f"{OUT}/T-{v}") and not os.path.exists(f"{link}/T-{v}"): os.symlink(f"../extra/T-{v}", f"{link}/T-{v}")
    print(f"{done} new clips"); count()


def count():
    tot = 0
    for d in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        if not d.startswith("T-"): continue
        fs = [f for f in os.listdir(f"{OUT}/{d}") if f.endswith(".json")]; s = sum(sum(json.load(open(f"{OUT}/{d}/{f}"))["ph_durs"]) for f in fs); tot += s; print(f"{d}: {len(fs)} clips, {s / 3600:.2f} h")
    print(f"teacher clips in all: {tot / 3600:.2f} h")


def check(k):
    """A sample of what was written: are the words understood, and do the vowels in the audio start where the sidecar says?"""
    fs = sorted(f"{OUT}/{d}/{f[:-5]}" for d in os.listdir(OUT) if d.startswith("T-") for f in os.listdir(f"{OUT}/{d}") if f.endswith(".json")); rng = np.random.default_rng(1); ws = []; es = []
    for f in rng.choice(fs, min(k, len(fs)), replace=False):
        S = json.load(open(f + ".json")); x, sr = sf.read(f + ".wav"); h = neural.heard(x); w = neural.match(S["text"], h); ws.append(w); t = np.cumsum(np.r_[0, S["ph_durs"]]); when = []
        for j, p in enumerate(S["ph"]):
            if p in VOW and (j == 0 or S["ph"][j - 1] not in VOW or S["words"][j - 1] != S["words"][j]) and S["ph"][j - 1] != p: when.append((t[j], t[j + 1] - t[j], [S["ph"][j - 1]] if S["ph"][j - 1] not in ("SP", "AP") else []))
        e = neural.starts(x, when) * 1000; e[np.abs(e) > 80] = np.nan; es += list(e[np.isfinite(e)])
        print(f"{os.path.relpath(f, ROOT)}: words {w:.0%}, vowels {np.nanmean(e):+.0f} ms spread {np.nanstd(e):.0f} ms, {abs(len(x) / sr - t[-1]) * 1000:.0f} ms length difference, {S['teacher']['voice']} {S['bpm']:.0f} bpm" + ("" if w > .8 else f" | wrote: {S['text']} | heard: {h}"))
    print(f"{len(ws)} clips: words understood {np.mean(ws):.0%} (below 80% in {sum(w < .8 for w in ws)}); vowel starts against the sidecar {np.mean(es):+.0f} ms, spread {np.std(es):.0f} ms")


if __name__ == "__main__":
    a = sys.argv[1:]; vs = a.pop(a.index("--voices") + 1).split(",") if "--voices" in a else VOICES; a = [x for x in a if x != "--voices"]; c = a[0] if a else ""
    if c == "make": make(int(a[1]) if len(a) > 1 else 200, vs)
    elif c == "check": check(int(a[1]) if len(a) > 1 else 12)
    elif c == "count": count()
    elif c == "plan": print(json.dumps(plan(int(a[1])), indent=1))
    else: sys.exit("teach.py make [N] [--voices a,b] | check [K] | count | plan N")
