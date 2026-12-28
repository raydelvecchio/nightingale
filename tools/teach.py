"""The teacher: writes sung English lines with their exact alignment, for the studio's own model (tools/own.py) to learn from.
teach.py make [N] [--voices azure,leona,tiger,canary] | again [RECORD.jsonl] | check [K] | count | plan N
Each clip is a few seconds of house-style lyric sung by a DiffSinger voice through neural.py, saved as models/own/data/extra/T-VOICE/tNNNNN.wav with tNNNNN.json beside it, in the data contract
of research/voice/notes/own.md: the phonemes, how long each lasted, the written note under each, which word each belongs to, tempo and where the beat is. `source` is "teacher".
Clip N is always the same clip (its number decides voice, words, melody, tempo and controls), so `make` can be stopped and started again: it only writes what is missing.
What varies, because it is what the own model must learn to be steered by: tempo 80 to 150, the voice's whole comfortable range, notes from sixteenths to four-beat holds, rests,
one to four syllables a word, the bank's colours, breath and tension where the bank has them, and words that end in every consonant English has.
Every clip is listened to once (speech-to-text) and the share of its words that were understood is kept in the sidecar. Clips go where tools/own.py reads them (its data folder, extra/T-VOICE/);
progress is in teacher/progress.json beside that. The clips are temporary; data-record/teacher.jsonl keeps one line per clip (voice, score line, tempo, key, seed, settings), and `again` sings them from it.
It keeps to two processor threads (NEURAL_THREADS) and one voice in memory, so it can run beside training."""
import gc, json, os, re, subprocess, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the listener is already on this computer
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import neural
from neural import ROOT, SR, VOW
from phones import say, syllables

def home():
    """The folder tools/own.py reads extra clips from, read out of its source (it lives in another environment and cannot be imported here), so the two never disagree."""
    try:
        src = open(f"{ROOT}/tools/own.py").read(); d = re.search(r'f"([^"]*/extra)/\*/\*\.json"', src)[1]
        for _ in range(6):
            m = re.search(r"\{(\w+)\}", d)
            if not m: break
            d = d.replace(m[0], ROOT if m[1] == "ROOT" else re.search(rf'(?:^|;[ ]*){m[1]} = f?"([^"]*)"', src, re.M)[1])
        return d if "{" not in d else None
    except (OSError, TypeError): return None


OUT = os.environ.get("TEACH_OUT") or home() or f"{ROOT}/models/own/data/extra"  # TEACH_OUT: write somewhere else, to try things
LOG = f"{OUT}/log" if os.environ.get("TEACH_OUT") else f"{os.path.dirname(OUT)}/teacher"; RECORD = f"{OUT}/log/teacher.jsonl" if os.environ.get("TEACH_OUT") else f"{ROOT}/data-record/teacher.jsonl"
VOICES = ["azure", "leona", "tiger", "canary"]
BLOCK = 5  # clips in a row by one voice, so only one voice's models are in memory
# colours of each bank that are worth learning, how often, and the technique the own model calls them
COLOURS = dict(azure=[("CORE", 5, None), ("GLOW", 2, None), ("AURA", 2, "breathy"), ("OPEN", 2, None)], leona=[("Core", 6, None), ("CatNap", 1, None), ("CatNip", 1, None)],
               tiger=[("fresh", 6, None), ("disco", 2, None), ("vinyl", 1, None), ("glam", 1, None)], canary=[("arc", 6, None), ("spark", 2, None)])
CONTROLS = dict(azure=("breath", "tension"))  # what each bank's variance model answers to (`neural.py voices`): only azure has one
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
            F="life off half safe laugh rough enough leaf", V="love give live move above save wave believe leave", TH="breath faith truth both earth mouth youth north", DH="breathe smooth bathe soothe",
            S="kiss place voice face bass loose chase dance peace this", Z="eyes days rise lose please these noise skies ways cause", SH="rush fresh wish crash push flash", ZH="garage mirage beige massage",
            M="time dream home flame name calm room come same", N="sun run alone again rain down moon line one mine", NG="long song sing bring young strong wrong thing ring",
            L="feel soul all fall call real still whole smile tell", R="fire higher more star near here together forever over", open="free sky day you me go way true blue stay glow now why")
TOP = dict(azure=76)  # the highest note the teacher is asked for (E5): azure reaches B5, but above this a listener no longer makes out the words, and words are what it is teaching
LINKS = "the my your a this our in on to with and for all so just".split()
NOTE = "C C# D D# E F F# G G# A A# B".split()


def known(w):
    try: return len(syllables(say(w)))
    except ValueError: return 0


def plan(n):
    """Everything about clip n, decided by its number alone."""
    rng = np.random.default_rng(n * 7919 + 13); voices = plan.voices; v = voices[(n // BLOCK) % len(voices)]; lo, hi = neural.span(v) or (48, 72); lo, hi = lo + 1, min(hi - 1, TOP.get(v, 99))
    cs = COLOURS.get(v, [(None, 1, None)]); col, _, tech = cs[rng.choice(len(cs), p=np.array([c[1] for c in cs], float) / sum(c[1] for c in cs))]; spec = f"{v}/{col}" if col else v
    u = rng.random(); bpm = float(rng.integers(100, 151) if u < .6 else rng.choice([120, 124, 126, 128, 130, 140]) if u < .9 else rng.integers(80, 100)); beat = 60 / bpm
    kind = str(rng.choice(["hook", "fast", "hold", "ends"], p=[.35, .25, .2, .2])); hooks = [h.strip() for h in HOOKS.split("|") if h.strip()]; cons = [k for k in ENDS if k != "open"]
    # the melody walks a scale inside the voice's range; the rhythm is of its kind
    root = int(rng.integers(0, 12)); minor = rng.random() < .7; sc = [(root + s) % 12 for s in ([0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11])]; notes = [m for m in range(int(np.ceil(lo)), int(hi) + 1) if m % 12 in sc]
    mid = int(rng.beta(1.6, 2.2) * (len(notes) - 1)); width = int(rng.integers(3, 7)); i = mid; nm = lambda j: NOTE[notes[j] % 12] + str(notes[j] // 12 - 1)
    lens = dict(hook=([.5, 1, 1.5, 2], [.35, .4, .15, .1]), fast=([.25, .5, 1], [.4, .45, .15] if beat > .48 else [.2, .6, .2]), hold=([.5, 1, 2, 3, 4], [.2, .3, .2, .15, .15]), ends=([.5, 1, 1.5, 2], [.25, .45, .15, .15]))[kind]
    toks = []; text = []; sylw = []; t = 0.; target = rng.uniform(4., 8.); again = None; np_ = 0
    while t < target and np_ < 9:
        if again: ph, again = again, None
        elif kind == "ends" or rng.random() < .25:  # a line built to end on one sound, and to end into silence, where a missing consonant is heard
            k = cons[(n + np_) % len(cons)]; pool = ENDS[k].split(); ph = []
            for _ in range(int(rng.integers(1, 4))): ph += ([str(rng.choice(LINKS))] if rng.random() < .5 else []) + [str(rng.choice(pool if rng.random() < .7 else ENDS[str(rng.choice(list(ENDS)))].split()))]
            ph[-1] = str(rng.choice(pool))
        else:
            ph = str(rng.choice(hooks)).split()
            if rng.random() < .4: again = ph[-int(rng.integers(1, len(ph) + 1)):] if rng.random() < .5 else ph  # said again, whole or its tail, as hooks are
        ph = [w for w in ph if known(w)]; np_ += 1
        if not ph: continue
        if toks: r = float(rng.choice([.5, 1, 1, 2])); toks.append(f"_:{r:g}"); t += r * beat
        for wi, w in enumerate(ph):
            ns = []; bs = []; sy = syllables(say(w)); k = len(sy)
            for s_ in range(k):
                i = int(np.clip(i + rng.choice([-3, -2, -1, -1, 0, 0, 1, 1, 2, 3]), max(0, mid - width), min(len(notes) - 1, mid + width)))
                b = float(rng.choice(lens[0], p=lens[1])); b = float(rng.choice([2, 3, 4])) if wi == len(ph) - 1 and s_ == k - 1 and kind in ("hold", "hook", "ends") and rng.random() < (.6 if kind != "ends" else .3) else b
                b = min(b, max(.5, round((9.3 - t) / beat * 2) / 2))  # a clip stays under ten seconds
                if b * beat < .15 and len(sy[s_][0]) + len(sy[s_][2]) >= 2: b = .5  # nobody sings "hearts" in a tenth of a second
                if b >= 1 and rng.random() < .08 and 0 < i < len(notes) - 1: j = i + int(rng.choice([-1, 1])); ns.append(f"{nm(i)}~{nm(j)}"); bs.append(f"{b / 2:g}~{b / 2:g}"); i = j  # one syllable over two notes
                else: ns.append(nm(i)); bs.append(f"{b:g}")
                t += b * beat
            toks.append(f"{w}{'!' if rng.random() < .06 else '?' if rng.random() < .06 else ''}:{'/'.join(ns)}:{'/'.join(bs)}"); sylw += [len(text)] * k; text.append(w)
            if t > 8.6: break
        if t > 8.6: break
    has = CONTROLS.get(v, ()); ctl = dict(tight=0., gender=float(np.round(np.clip(rng.normal(0, .2), -.4, .4), 2)) if v == "azure" else 0., speed=float(rng.choice([1, 1, 1, .88, 1.15])))  # only azure keeps its sound when its throat is resized
    if "breath" in has and rng.random() < .3: ctl["breath"] = float(rng.choice([-3, 3, 5])); tech = "breathy" if ctl["breath"] >= 3 and not tech else tech
    if "tension" in has and rng.random() < .3: ctl["tension"] = float(rng.choice([-.5, .5]))
    return dict(n=n, id=f"t{n:05d}", voice=v, spec=spec, bpm=bpm, key=f"{NOTE[root]} {'minor' if minor else 'major'}", line=" ".join(toks), kind=kind, ctl=ctl, tech=tech, text=" ".join(text), sylw=sylw, seconds=round(t, 2))


plan.voices = VOICES


def clip(P, lead=.5, tail=.35):
    """Sing a plan; returns the audio and the sidecar the own model's data contract asks for."""
    syl = neural.phrase(P["line"], P["bpm"]); x, ld = neural.perform(syl, P["spec"], seed(P), lead=lead, tail=tail, **P["ctl"]); L = neural.perform.last; hop = L["hop"]
    e = np.cumsum(np.r_[0, L["dur"]]) * hop; n = int(round(e[-1] * SR)); x = neural.polish(x); x = np.pad(x, (0, max(0, n - len(x))))[:n]
    wid = P["sylw"]; ph, du, no, wo = [], [], [], []; nw = 0; seen = {}; passed = set()
    if len(wid) != len(syl): raise ValueError(f"{len(syl)} syllables sung for {len(wid)} planned")
    for j, (nm, o) in enumerate(zip(L["names"], L["own"])):
        a, b = float(e[j]), float(e[j + 1])
        if o is None: ph.append(nm); du.append(b - a); no.append(0); wo.append(("rest", j)); continue
        y = syl[o]; vowel = (nm == y["v"] or nm == "AX") and o not in passed; nm = "AH" if nm == "AX" else nm
        if vowel:  # a vowel sung over several notes is written once per note
            passed.add(o); tt = y["t"] + ld; cuts = []
            for m, d in y["notes"]: cuts.append((max(a, tt) if cuts else a, m)); tt += d
            cuts = [(s_, m) for s_, m in cuts if s_ < b - .01] or [(a, y["notes"][0][0])]
            for q, (s_, m) in enumerate(cuts): ph.append(nm); du.append((cuts[q + 1][0] if q + 1 < len(cuts) else b) - s_); no.append(int(round(m))); wo.append(("w", wid[o]))
        else: ph.append(nm); du.append(b - a); no.append(int(round(y["notes"][-1 if o in passed else 0][0]))); wo.append(("w", wid[o]))  # consonants carry the note of their syllable: the one they lead into, or the one they close
    for w in wo:
        if w not in seen: seen[w] = nw; nw += 1
    side = dict(ph=ph, ph_durs=[round(d, 5) for d in du], notes=no, words=[seen[w] for w in wo], source="teacher", tier="dry", bpm=P["bpm"], beat0=round(ld, 4), key=P["key"], lang="en", text=P["text"],
                teacher=dict(model="DiffSinger", voice=P["spec"], controls=P["ctl"], line=P["line"], kind=P["kind"], n=P["n"], id=ident(P), **{k: P[k] for k in ("runs", "sounds_per_second", "fastest", "from") if k in P}, pitch_hop=hop, pitch_midi=[round(float(v), 2) for v in L["pitch"]]))
    if P["tech"]: side["tech"] = [P["tech"]]
    return x, side


FIRST = dict(t="general", r="runs", h="house")  # the first letter of a clip's name says what kind of line it is


def seed(P): return P["n"] + 1 + dict(general=0, runs=50000, house=100000).get(FIRST.get(ident(P)[0], "general"), 0)


def ident(P): return P.get("id") or P.get("clip") or f"t{P['n']:05d}"  # general clips are tNNNNN, runs rNNNNN: the two sets grow side by side


def path(P): return f"{OUT}/T-{P['voice']}/{ident(P)}"


# ---------------------------------------------------------------- runs of sixteenths
# House lines are full of runs (in the listener's records two thirds of syllables are one or two sixteenths apart) and studio singers almost never sing one, so the own model could not.
# These lines put light syllables (two sounds at most: "to", "the", "in", the "dy" of body) on runs of 3 to 8 sixteenths and every stressed or heavy syllable on an eighth or longer,
# which is how people sing fast: a closed syllable on every sixteenth can only be sung by dropping sounds. Where syllables fall in the beat, how far apart they are and how the tune moves
# are drawn from counts made on those records (models/steer/lines.json, numbers only); the words are club vocabulary put together here, never a line of a record.
FUNC = set("a i oh you we me he she the to do so no go my be in on up it is at of if us as am all or are and out by an na la yeah hey".split())  # sung without stress when they carry a run
RUN_A = [c.split() for c in """to the | in the | on the | at the | of the | by the | up to the | in to the | on to the | out on the | up on the | out of the | all of the | in my | on my | to my | of my | by my
in a | on a | to a | up in the | all in the | out in the | up to my | in to my | all on the | you and the | me and the | we are the | it is the | i am the | be the | be my | you are my | you are the | so in to the
oh in to the | all up in the | me in to the | we go to the | you go to the | up and on to the | in and out of the | you and me in the | you and i on the | so we go to the | oh we go in to the""".replace("\n", " | ").split("|")]
RUN_B = [c.split() for c in """let me | let it | let us | we go | so we | do you | if you | you and i | i | you | we | we all | oh we | so i | so you | and we | and i | and you | if we | as we | do we | you do | we do
are you | are we | oh let me | so let me | so let it | we go to | you know we | i know you | you know i | oh you | oh i | no i | all we do is | all i do is | let me see you | let me see it | oh let me see you
so we all | you and me we | oh we all go | if you do it we | so if you are in to it we | you know we all | i know you are""".replace("\n", " | ").split("|")]
FILL = [c.split() for c in "oh | oh oh | na na | na na na | la la | hey | yeah | oh na na | la la la | yeah yeah | hey you | oh yeah".split("|")]
NOUNS = """floor night beat bass light sound heat club room sky sun fire groove drum crowd dark top edge stage bridge wave rush air ground street zone moon mood funk truth soul heart mind life time love dream
world rain star flame smoke haze glow flash pulse flow dance track tune song voice noise bell wall door roof hall town block booth deck kick clap snare hat synth bounce sweat skin hands hips feet lips eyes
breath touch move shake thing waist weight speed lights sounds beats nights blood blues boom cruise face fruit glue june shoes vibe""".split()
VERBS = """move feel shake dance jump bounce rock ride burn shine rise fall fly glow breathe touch need want know see go stay sweat work spin turn slide glide clap stomp sing ring swing bring lose give live
leave reach push rush crash wish watch catch change drop pump freak groove wind grind lift hold roll rave choose whine play come""".split()
ADJ = """blue cool smooth true new sweet wild good free deep dark hot cold loud slow fast hard soft raw pure real whole strange young long strong funky juicy crazy dirty easy moody pretty sexy spicy super little
beautiful electric""".split()
MULTI = """body baby lady party city music record speaker rhythm feeling moving shaking dancing higher deeper louder faster closer harder booty disco volume ocean water people energy melody memory radio
tonight alive again around away inside alone control forever together underground nobody everybody anybody avenue honey money moonlight power sugar voodoo""".split()
PAIRS = [c.split() for c in """up and down | left and right | in and out | high and low | on and off | round and round | back and forth | side to side | day and night | hot and cold | front to back | left to right
top to the floor | hands to the sky | feet on the ground | body to body | heart to heart | wall to wall | beat by beat | night by night""".replace("\n", " | ").split("|")]


THINGS = set(NOUNS) | set("""step drop hope sleep trip tribe vibe globe web job road side blind break rock dog bag leg beach watch change age page leaf laugh half faith earth mouth youth north kiss place face peace
days skies ways crash wish garage mirage massage home name calm line rain sun thing ring string call smile star""".split())  # words a phrase can end on after "the" or "my"


def lend():
    """The training agent's list of club phrases (the own model understood new club words half as often as words its singers sang) joins the hooks of the general lines."""
    try: ph = [h.strip() for l in open(f"{ROOT}/models/own/words/house_hooks.txt") if not l.startswith("#") for h in l.split("|") if h.strip()]
    except OSError: return
    global HOOKS
    HOOKS += " | " + " | ".join(h for h in ph if all(known(w) for w in h.split()))


def table():
    """What the listener's records do, as counts (the steering layer's study). Without that file, the numbers it gave on 12-28."""
    if not hasattr(table, "t"):
        t = dict(beat4=[.42, .10, .38, .10], ioi={"1": .28, "2": .35, "3": .14, "4": .13, "5": .04, "6": .024, "8": .024}, stress4=dict(strong=[.51, .08, .33, .08], weak=[.31, .14, .43, .12]),
                 ioi_stress=dict(strong={"1": .28, "2": .32, "3": .12, "4": .16, "5": .044, "6": .024, "8": .028}, weak={"1": .28, "2": .38, "3": .16, "4": .10, "5": .03, "6": .025, "8": .02}),
                 steps=dict(minor=[.17, .03, .06, .14, .025, .12, .03, .11, .10, .04, .12, .05], major=[.13, .04, .13, .09, .12, .11, .03, .12, .05, .04, .05, .07]),
                 leaps={str(k): w for k, w in zip(range(-7, 8), [.007, .007, .014, .021, .051, .105, .141, .30, .119, .104, .053, .024, .018, .003, .006])}, source="the numbers given on 12-28")
        try: t.update({k: v for k, v in json.load(open(f"{ROOT}/models/steer/lines.json")).items() if v and k in t}, source="models/steer/lines.json")
        except (OSError, ValueError): pass
        table.t = t
    return table.t


def shape(w):
    """Each syllable of a word: (number of sounds, stressed?). Words that carry runs count as unstressed whatever the dictionary says."""
    if w not in shape.c:
        sy = syllables(say(w)); n = [len(a) + 1 + len(c) for a, _, c in sy]
        if w in FUNC: st = [False] * len(sy)
        else:
            import cmudict
            shape.d = getattr(shape, "d", None) or cmudict.dict(); pr = next((p for p in shape.d.get(w.lower(), []) if sum(x[-1].isdigit() for x in p) == len(sy)), None)
            st = [x[-1] == "1" for x in pr if x[-1].isdigit()] if pr else [i == 0 for i in range(len(sy))]
            if len(sy) == 1: st = [True]
        shape.c[w] = list(zip(n, st))
    return shape.c[w]


shape.c = {}


def runs(n):
    """Everything about run clip n, decided by its number alone."""
    rng = np.random.default_rng(n * 104729 + 71); voices = plan.voices; v = voices[(n // BLOCK) % len(voices)]; lo, hi = neural.span(v) or (48, 72); lo, hi = int(np.ceil(lo + 1)), int(min(hi - 1, TOP.get(v, 99)))
    cs = COLOURS.get(v, [(None, 1, None)]); col, _, tech = cs[rng.choice(len(cs), p=np.array([c[1] for c in cs], float) / sum(c[1] for c in cs))]; spec = f"{v}/{col}" if col else v
    bpm = float(rng.integers(120, 133) if rng.random() < .75 else rng.integers(100, 141)); six = 15 / bpm; T = table(); cons = [k for k in ENDS if k != "open"]
    def pick(L):  # of the chunks that carry runs, the longer ones more often
        p = np.array([len(x) ** 1.6 if isinstance(x, list) else 1. for x in L]); return L[int(rng.choice(len(L), p=p / p.sum()))]
    def pr(tab, lo_=1, hi_=8): d = {int(k): float(w) for k, w in tab.items() if lo_ <= int(k) <= hi_}; return d
    def draw(w):
        k = list(w); p = np.array([max(1e-6, w[x]) for x in k]); return k[int(rng.choice(len(k), p=p / p.sum()))]
    def words(j):
        """One phrase of club talk: light words running into a word that lands. Its last word ends on the consonant whose turn it is."""
        t = rng.random(); land = lambda pool: " ".join(([pick(ADJ)] if rng.random() < .2 else []) + [pick(pool) if rng.random() < .75 else pick(MULTI)])
        if t < .30: w = pick(RUN_B) + [pick(VERBS)] + pick(RUN_A) + [land(NOUNS)]
        elif t < .50: w = (pick(FILL) if rng.random() < .5 else []) + pick(RUN_A) + [land(NOUNS)]
        elif t < .65: w = pick(RUN_B) + [pick(VERBS)] + [pick(["the", "my", "a", "it to the", "it in the", "it on the", "to the", "in the"])] + [land(NOUNS)]
        elif t < .78: w = [pick(MULTI)] + pick(RUN_A) + [land(NOUNS)]
        elif t < .90: w = pick(RUN_A) + [pick(NOUNS)] + pick(RUN_A) + [land(NOUNS)]
        else: w = (pick(RUN_B) + [pick(VERBS)] if rng.random() < .5 else []) + pick(PAIRS)
        w = " ".join(w).split()
        if rng.random() < .6 and t < .90:  # every final consonant, many times: on a thing where the phrase ends on a thing, else the phrase ends on the doing ("let me see you breathe")
            pool = ENDS[cons[(n + j) % len(cons)]].split(); things = [x for x in pool if x in THINGS]
            if things: w[-1] = pick(things)
            else: w = " ".join(pick(RUN_B)).split() + [pick(pool)]
        return [x for x in w if known(x)]
    root = int(rng.integers(0, 12)); mode = "minor" if rng.random() < .7 else "major"; deg = T["steps"][mode]; leap = {int(k): float(w) for k, w in T["leaps"].items()}; mid = int(lo + rng.beta(1.6, 2.2) * (hi - lo)); note = None
    nm = lambda m: NOTE[m % 12] + str(m // 12 - 1)
    for _ in range(80):  # until a line has its runs
        toks = []; text = []; sylw = []; t = 0; pos = 0; R = []; dens = []; iois = []; starts = [0, 0, 0, 0]; lands = [0, 0, 0, 0]; target = rng.uniform(4.2, 7.8) / six; note = None; ok = True; nsyl = 0
        for j in range(6):
            W = words(j); S = [(wi, k, c, st) for wi, w in enumerate(W) for k, (c, st) in enumerate(shape(w))]; N = len(S)
            light = [c <= 2 + (W[wi] == "and") and not st for wi, k, c, st in S]; cl = ["strong" if not l else "weak" for l in light]; i = 0
            while i < N:  # three or more light syllables in a row are a run; a run longer than eight is broken in two
                e = i
                while e < N and light[e]: e += 1
                if e - i >= 3:
                    for q in range(i, e): cl[q] = "run"
                    if e - i > 8: cl[i + (e - i) // 2] = "weak"
                i = max(e, i + 1)
            # where the first syllable falls: after a rest that puts the first landing where the records put stressed syllables
            def aim(q, p):
                """How well syllable q would sit at place p of the beat: a run is judged by where it lands."""
                e = q
                while e < N and cl[e] == "run": e += 1
                return T["stress4"]["strong"][(p + e - q) % 4] if e > q and e < N else T["stress4"]["strong" if cl[q] == "strong" else "weak"][p % 4]
            gap = draw({g: aim(0, pos + g) for g in ((0, 1, 2, 3) if not toks else (2, 3, 4, 5, 6, 8))})
            if gap: toks.append(f"_:{gap / 4:g}"); t += gap; pos += gap
            d_ = []
            for q in range(N):
                if q == N - 1: d = draw({4: .25, 6: .2, 8: .3, 12: .17, 16: .08})  # a phrase ends held
                elif cl[q] == "run": d = 1
                else:
                    w = pr(T["ioi_stress"]["strong" if cl[q] == "strong" else "weak"], 2 if cl[q] == "strong" or S[q][2] > 2 else 1, 6); d = draw({k: x * aim(q + 1, pos + sum(d_) + k) for k, x in w.items()})
                d_.append(d)
            # the tune: the records' moves, on the notes they favour in this key
            ns = []
            for q in range(N):
                if note is None: c = {m: deg[(m - root) % 12] for m in range(max(lo, mid - 4), min(hi, mid + 4) + 1)}
                else: c = {m: leap.get(m - note, 0) * deg[(m - root) % 12] for m in range(max(lo, mid - 8, note - 7), min(hi, mid + 8, note + 7) + 1)}
                note = draw(c) if sum(c.values()) > 0 else note; ns.append(note)
            for wi, w in enumerate(W):
                qs = [q for q in range(N) if S[q][0] == wi]; last = qs[-1]; d = d_[last]; g = 0; sung = "an" if w == "and" and cl[last] == "run" else w  # in a run "and" is sung as people sing it there
                if last == N - 1: g = 0
                elif cl[last] == "strong" and d >= 3 and rng.random() < .6: g = 1 if d <= 5 else 2  # the word is let go before the next: its last consonant sounds into a little silence
                toks.append(f"{sung}:{'/'.join(nm(ns[q]) for q in qs)}:{'/'.join(f'{(d_[q] - (g if q == last else 0)) / 4:g}' for q in qs)}"); sylw += [len(text)] * len(qs); text.append(w)
                if g: toks.append(f"_:{g / 4:g}")
            p_ = pos
            for q in range(N): starts[p_ % 4] += 1; lands[p_ % 4] += cl[q] == "strong"; iois.append(d_[q]) if q < N - 1 else None; p_ += d_[q]
            i = 0
            while i < N:
                e = i
                while e < N and cl[e] == "run": e += 1
                if e > i: R.append(e - i); dens.append(sum(min(2, S[q][2]) for q in range(i, e)) / ((e - i) * six))
                i = max(e, i + 1)
            t += sum(d_); pos += sum(d_); nsyl += N
            if t >= target or (t + 14) * six > 9.3: break
        if len(R) >= 2 and 3.2 <= t * six <= 9.4 and (not CAP or max(dens) <= CAP): break
    ctl = dict(tight=0., gender=float(np.round(np.clip(rng.normal(0, .15), -.3, .3), 2)) if v == "azure" else 0., speed=1.)
    return dict(n=n, id=f"r{n:05d}", voice=v, spec=spec, bpm=bpm, key=f"{NOTE[root]} {mode}", line=" ".join(toks), kind="runs", ctl=ctl, tech=tech, text=" ".join(text), sylw=sylw, seconds=round(t * six, 2),
                runs=R, sounds_per_second=round(float(np.mean(dens)), 1) if dens else 0., fastest=round(float(max(dens)), 1) if dens else 0., spacing=iois, places=starts, landings=lands)


lend()
CAP = float(os.environ.get("TEACH_RUNCAP", 0))  # the most sounds a second a run may ask for (0: whatever two sounds a sixteenth come to at the tempo)
KINDS = dict(general=plan, runs=runs)


def free():
    """Percent of this computer's memory that is free."""
    try: return int(re.search(r"(\d+)%", subprocess.run("memory_pressure | tail -1", shell=True, capture_output=True, text=True, timeout=30).stdout)[1])
    except Exception: return 100


def make(total, voices, plans=None, kind="general"):
    """Write every clip that is not there yet: clips 0 to total-1 as plan() decides them, or the plans given (the lines of data-record/teacher.jsonl, to make a deleted set again)."""
    try: os.nice(max(0, 10 - os.nice(0)))  # never in the way of whoever is listening or training
    except OSError: pass
    plan.voices = voices; os.makedirs(LOG, exist_ok=True); os.makedirs(os.path.dirname(RECORD), exist_ok=True); t0 = time.time(); cur = None; new = 0; by = {}; ws = []; bad = 0; kd = {}; wk = []
    for d in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:  # what is already there
        for f in os.listdir(f"{OUT}/{d}") if d.startswith("T-") else []:
            if f.endswith(".json"):
                S = json.load(open(f"{OUT}/{d}/{f}")); c = by.setdefault(d, [0, 0.]); c[0] += 1; c[1] += sum(S["ph_durs"]); ws.append(S["teacher"].get("words_heard")); k_ = FIRST.get(f[0], "general"); c = kd.setdefault(k_, [0, 0.]); c[0] += 1; c[1] += sum(S["ph_durs"])
                if k_ == kind: wk.append(S["teacher"].get("words_heard"))
    total = len(plans) if plans else total
    def note(last):
        n_ = sum(c[0] for c in by.values()); w = [x for x in ws if x is not None]
        w2 = [x for x in wk if x is not None]
        json.dump(dict(making=kind, target=total, of_this_kind=kd.get(kind, [0, 0.])[0], words_understood_this_kind=round(float(np.mean(w2)), 3) if w2 else None, kinds={k: dict(clips=c[0], hours=round(c[1] / 3600, 3)) for k, c in kd.items()},
                       written=n_, hours=round(sum(c[1] for c in by.values()) / 3600, 3), voices={k: dict(clips=c[0], hours=round(c[1] / 3600, 3)) for k, c in by.items()}, words_understood=round(float(np.mean(w)), 3) if w else None,
                       new_this_run=new, failed_this_run=bad, clips_per_hour=round(new / max(1e-6, time.time() - t0) * 3600), updated=time.strftime("%Y-%m-%d %H:%M:%S"), last=last, running=last != "done",
                       resume="nohup nice -n 10 .venv/bin/python tools/teach.py make TARGET >> LOGFOLDER/make.log 2>&1 &".replace("TARGET", str(total) + ("" if kind == "general" else f" --kind {kind}")).replace("LOGFOLDER", os.path.relpath(LOG, ROOT))), open(f"{LOG}/progress.json.tmp", "w"), indent=1)
        os.replace(f"{LOG}/progress.json.tmp", f"{LOG}/progress.json")
    for n in range(total):
        P = plans[n] if plans else KINDS[kind](n); f = path(P)
        if os.path.exists(f + ".json") and os.path.exists(f + ".wav"): continue
        while free() < 30: note("paused: under 30% of memory free"); time.sleep(60)
        if new and new % 25 == 0 and not plans:  # hours of singing must not grow in memory: past 2.5 GB it starts itself again, and carries on where it was
            try: big = int(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout) > 2.5e6
            except ValueError: big = False
            if big: print("  starting again to give memory back", flush=True); os.execv(sys.executable, [sys.executable, *sys.argv])
        if cur != P["voice"]: neural._banks.clear(); gc.collect(); cur = P["voice"]  # one voice's models in memory at a time
        try: x, side = clip(P)
        except Exception as e: bad += 1; print(f"  {ident(P)} {P['spec']} not written: {repr(e)[:200]}", flush=True); continue
        h = neural.heard(x); side["teacher"]["words_heard"] = round(float(neural.match(P["text"], h)), 2); side["teacher"]["heard"] = h
        os.makedirs(os.path.dirname(f), exist_ok=True); sf.write(f + ".wav", x, SR, subtype="PCM_16"); json.dump(side, open(f + ".json.tmp", "w")); os.replace(f + ".json.tmp", f + ".json")
        if not plans:  # the record that outlives the clips: enough to sing each one again
            with open(RECORD, "a") as r: r.write(json.dumps(dict(P, singer=f"T-{P['voice']}", clip=ident(P), seed=seed(P), seconds=round(len(x) / SR, 2), words_heard=side["teacher"]["words_heard"], made=time.strftime("%Y-%m-%d %H:%M"), by="tools/teach.py, DiffSinger through tools/neural.py")) + "\n")
        new += 1; c = by.setdefault(f"T-{P['voice']}", [0, 0.]); c[0] += 1; c[1] += len(x) / SR; ws.append(side["teacher"]["words_heard"]); c = kd.setdefault(kind, [0, 0.]); c[0] += 1; c[1] += len(x) / SR; wk.append(side["teacher"]["words_heard"]); note(ident(P))
        if kind != "general" and c[0] == 100 and not plans and not os.environ.get("TEACH_OUT"):  # whoever trains on them is told when the first hundred are there
            with open(f"{ROOT}/research/voice/LOG.md", "a") as r: r.write(f"- {time.strftime('%m-%d %H:%M')} [data] teacher clips, kind `{kind}`: the first 100 are written ({c[1] / 60:.0f} minutes, files {ident(P)[0]}NNNNN in the T- folders of the own model's extra data; speech-to-text understood {np.mean([x for x in wk if x is not None]):.0%} of their words). More are being made.\n")
        print(f"{ident(P)} {P['spec']} {P['bpm']:.0f} bpm {P['kind']} {len(x) / SR:.1f} s, words {side['teacher']['words_heard']:.0%} | {new} new in {(time.time() - t0) / 60:.1f} min", flush=True)
    note("done"); print(f"{new} new clips"); count()
    w = [x for x in ws if x is not None]
    if new and not os.environ.get("TEACH_OUT"):  # the studio's log of everything done to training data: one line, added, never rewritten
        with open(f"{ROOT}/research/voice/LOG.md", "a") as r: r.write(f"- {time.strftime('%m-%d %H:%M')} [data] teacher clips: a run of `tools/teach.py make {total}{'' if kind == 'general' else ' --kind ' + kind}` ended with {new} new clips ({bad} failed; {', '.join(f'{k} {c[0]}' for k, c in sorted(kd.items()))}); the set is now {sum(c[0] for c in by.values())} clips, {sum(c[1] for c in by.values()) / 3600:.2f} hours ({', '.join(f'{k} {c[0]}' for k, c in sorted(by.items()))}), words understood by speech-to-text {np.mean(w):.0%}. Each clip is recorded in `data-record/teacher.jsonl`.\n")


def count():
    tot = 0; n = 0
    for d in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        if not d.startswith("T-"): continue
        S = [json.load(open(f"{OUT}/{d}/{f}")) for f in os.listdir(f"{OUT}/{d}") if f.endswith(".json")]; s = sum(sum(x["ph_durs"]) for x in S); tot += s; n += len(S); w = [x["teacher"]["words_heard"] for x in S if x["teacher"].get("words_heard") is not None]
        col = {}
        for x in S: col.setdefault(x["teacher"]["voice"], []).append(x["teacher"].get("words_heard") or 0)
        print(f"{d}: {len(S)} clips, {s / 3600:.2f} h, words understood {np.mean(w):.0%} ({', '.join(f'{k.split(chr(47))[-1]} {np.mean(v):.0%} of {len(v)}' for k, v in sorted(col.items()))})" if w else f"{d}: {len(S)} clips, {s / 3600:.2f} h")
    print(f"teacher clips in all: {n}, {tot / 3600:.2f} h")


def check(k, kind="general"):
    """A sample of what was written: do the lengths add up, are the sounds ones the own model knows, were the words understood, and do the vowels in the audio start where the sidecar says?"""
    OK = set("IY IH EH AE AA AO UH UW AH ER EY AY OW AW OY P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y SP AP".split())
    fs = sorted(f"{OUT}/{d}/{f[:-5]}" for d in os.listdir(OUT) if d.startswith("T-") for f in os.listdir(f"{OUT}/{d}") if f.endswith(".json") and FIRST.get(f[0], "general") == kind); rng = np.random.default_rng(1); ws = []; es = []; wrong = 0
    for f in sorted(rng.choice(fs, min(k, len(fs)), replace=False)):
        S = json.load(open(f + ".json")); x, sr = sf.read(f + ".wav"); T = S["teacher"]; w = T["words_heard"] if T.get("words_heard") is not None else neural.match(S["text"], neural.heard(x)); ws.append(w); t = np.cumsum(np.r_[0, S["ph_durs"]]); when = []
        for j, p in enumerate(S["ph"]):
            if p in VOW and S["ph"][j - 1] != p: when.append((t[j], t[j + 1] - t[j], [S["ph"][j - 1]] if S["ph"][j - 1] not in ("SP", "AP") and S["ph"][j - 1] not in VOW else []))
        e = neural.starts(x, when) * 1000; e[np.abs(e) > 80] = np.nan; es += list(e[np.isfinite(e)]); gap = abs(len(x) / sr - t[-1]) * 1000
        fault = [m for m, c in (("lengths differ", not len(S["ph"]) == len(S["ph_durs"]) == len(S["notes"]) == len(S["words"])), ("unknown sound", set(S["ph"]) - OK), ("durations do not add up", gap > 20), ("a rest carries a note", any(n and p in ("SP", "AP") for p, n in zip(S["ph"], S["notes"]))),
                                 ("a sound has no note", any(not n and p not in ("SP", "AP") for p, n in zip(S["ph"], S["notes"]))), ("clips", np.abs(x).max() > .999), ("not 3 to 15 s", not 3 <= len(x) / sr <= 15)) if c]; wrong += bool(fault)
        print(f"{os.path.relpath(f, OUT)}: {T['voice']} {S['bpm']:.0f} bpm, {len(x) / sr:.1f} s, {len(S['ph'])} sounds, shortest vowel {min(d for p, d in zip(S['ph'], S['ph_durs']) if p in VOW) * 1000:.0f} ms, words {w:.0%}, vowels {np.nanmean(e):+.0f} ms from the sidecar (spread {np.nanstd(e):.0f}), lengths differ by {gap:.0f} ms" + (f" ! {', '.join(fault)}" if fault else "") + ("" if w > .6 else f" | wrote: {S['text']} | heard: {T.get('heard')}"))
    print(f"{len(ws)} clips, {wrong} with a fault: words understood {np.mean(ws):.0%} (below 60% in {sum(w < .6 for w in ws)}); vowel starts against the sidecar {np.mean(es):+.0f} ms, spread {np.std(es):.0f} ms ({len(es)} vowels)")


if __name__ == "__main__":
    a = sys.argv[1:]; vs = a.pop(a.index("--voices") + 1).split(",") if "--voices" in a else VOICES; kind = a.pop(a.index("--kind") + 1) if "--kind" in a else "general"; a = [x for x in a if x not in ("--voices", "--kind")]; c = a[0] if a else ""
    if kind not in KINDS: sys.exit(f"! kinds are: {', '.join(KINDS)}")
    if c == "make": make(int(a[1]) if len(a) > 1 else 200, vs, kind=kind)
    elif c == "again":  # the same clips once more, from the record
        seen = {}
        for l in open(a[1] if len(a) > 1 else RECORD): P = json.loads(l); seen[ident(P)] = P
        make(0, vs, [seen[k] for k in sorted(seen)])
    elif c == "check": check(int(a[1]) if len(a) > 1 else 12, kind)
    elif c == "count": count()
    elif c == "plan": plan.voices = vs; print(json.dumps(KINDS[kind](int(a[1])), indent=1))
    else: sys.exit("teach.py make [N] [--kind general|runs] [--voices a,b] | again [RECORD.jsonl] | check [K] [--kind K] | count | plan N [--kind K]")
