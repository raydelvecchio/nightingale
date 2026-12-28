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
    return dict(n=n, voice=v, spec=spec, bpm=bpm, key=f"{NOTE[root]} {'minor' if minor else 'major'}", line=" ".join(toks), kind=kind, ctl=ctl, tech=tech, text=" ".join(text), sylw=sylw, seconds=round(t, 2))


plan.voices = VOICES


def clip(P, lead=.5, tail=.35):
    """Sing a plan; returns the audio and the sidecar the own model's data contract asks for."""
    syl = neural.phrase(P["line"], P["bpm"]); x, ld = neural.perform(syl, P["spec"], P["n"] + 1, lead=lead, tail=tail, **P["ctl"]); L = neural.perform.last; hop = L["hop"]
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
    side = dict(ph=ph, ph_durs=[round(d, 5) for d in du], notes=no, words=[seen[w] for w in wo], source="teacher", tier="dry", bpm=P["bpm"], beat0=round(ld + syl[0]["t"], 4), key=P["key"], lang="en", text=P["text"],
                teacher=dict(model="DiffSinger", voice=P["spec"], controls=P["ctl"], line=P["line"], kind=P["kind"], n=P["n"], pitch_hop=hop, pitch_midi=[round(float(v), 2) for v in L["pitch"]]))
    if P["tech"]: side["tech"] = [P["tech"]]
    return x, side


def path(P): return f"{OUT}/T-{P['voice']}/t{P['n']:05d}"


def free():
    """Percent of this computer's memory that is free."""
    try: return int(re.search(r"(\d+)%", subprocess.run("memory_pressure | tail -1", shell=True, capture_output=True, text=True, timeout=30).stdout)[1])
    except Exception: return 100


def make(total, voices, plans=None):
    """Write every clip that is not there yet: clips 0 to total-1 as plan() decides them, or the plans given (the lines of data-record/teacher.jsonl, to make a deleted set again)."""
    try: os.nice(max(0, 10 - os.nice(0)))  # never in the way of whoever is listening or training
    except OSError: pass
    plan.voices = voices; os.makedirs(LOG, exist_ok=True); os.makedirs(os.path.dirname(RECORD), exist_ok=True); t0 = time.time(); cur = None; new = 0; by = {}; ws = []; bad = 0
    for d in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:  # what is already there
        for f in os.listdir(f"{OUT}/{d}") if d.startswith("T-") else []:
            if f.endswith(".json"): S = json.load(open(f"{OUT}/{d}/{f}")); c = by.setdefault(d, [0, 0.]); c[0] += 1; c[1] += sum(S["ph_durs"]); ws.append(S["teacher"].get("words_heard"))
    total = len(plans) if plans else total
    def note(last):
        n_ = sum(c[0] for c in by.values()); w = [x for x in ws if x is not None]
        json.dump(dict(target=total, written=n_, hours=round(sum(c[1] for c in by.values()) / 3600, 3), voices={k: dict(clips=c[0], hours=round(c[1] / 3600, 3)) for k, c in by.items()}, words_understood=round(float(np.mean(w)), 3) if w else None,
                       new_this_run=new, failed_this_run=bad, clips_per_hour=round(new / max(1e-6, time.time() - t0) * 3600), updated=time.strftime("%Y-%m-%d %H:%M:%S"), last=last, running=last != "done",
                       resume="nohup nice -n 10 .venv/bin/python tools/teach.py make TARGET >> LOGFOLDER/make.log 2>&1 &".replace("TARGET", str(total)).replace("LOGFOLDER", os.path.relpath(LOG, ROOT))), open(f"{LOG}/progress.json.tmp", "w"), indent=1)
        os.replace(f"{LOG}/progress.json.tmp", f"{LOG}/progress.json")
    for n in range(total):
        P = plans[n] if plans else plan(n); f = path(P)
        if os.path.exists(f + ".json") and os.path.exists(f + ".wav"): continue
        while free() < 30: note("paused: under 30% of memory free"); time.sleep(60)
        if new and new % 25 == 0 and not plans:  # hours of singing must not grow in memory: past 2.5 GB it starts itself again, and carries on where it was
            try: big = int(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout) > 2.5e6
            except ValueError: big = False
            if big: print("  starting again to give memory back", flush=True); os.execv(sys.executable, [sys.executable, *sys.argv])
        if cur != P["voice"]: neural._banks.clear(); gc.collect(); cur = P["voice"]  # one voice's models in memory at a time
        try: x, side = clip(P)
        except Exception as e: bad += 1; print(f"  t{P['n']:05d} {P['spec']} not written: {repr(e)[:200]}", flush=True); continue
        h = neural.heard(x); side["teacher"]["words_heard"] = round(float(neural.match(P["text"], h)), 2); side["teacher"]["heard"] = h
        os.makedirs(os.path.dirname(f), exist_ok=True); sf.write(f + ".wav", x, SR, subtype="PCM_16"); json.dump(side, open(f + ".json.tmp", "w")); os.replace(f + ".json.tmp", f + ".json")
        if not plans:  # the record that outlives the clips: enough to sing each one again
            with open(RECORD, "a") as r: r.write(json.dumps(dict(P, singer=f"T-{P['voice']}", clip=f"t{P['n']:05d}", seed=P["n"] + 1, seconds=round(len(x) / SR, 2), words_heard=side["teacher"]["words_heard"], made=time.strftime("%Y-%m-%d %H:%M"), by="tools/teach.py, DiffSinger through tools/neural.py")) + "\n")
        new += 1; c = by.setdefault(f"T-{P['voice']}", [0, 0.]); c[0] += 1; c[1] += len(x) / SR; ws.append(side["teacher"]["words_heard"]); note(f"t{P['n']:05d}")
        print(f"t{P['n']:05d} {P['spec']} {P['bpm']:.0f} bpm {P['kind']} {len(x) / SR:.1f} s, words {side['teacher']['words_heard']:.0%} | {new} new in {(time.time() - t0) / 60:.1f} min", flush=True)
    note("done"); print(f"{new} new clips"); count()
    w = [x for x in ws if x is not None]
    if new and not os.environ.get("TEACH_OUT"):  # the studio's log of everything done to training data: one line, added, never rewritten
        with open(f"{ROOT}/research/voice/LOG.md", "a") as r: r.write(f"- {time.strftime('%m-%d %H:%M')} [data] teacher clips: a run of `tools/teach.py make {total}` ended with {new} new clips ({bad} failed); the set is now {sum(c[0] for c in by.values())} clips, {sum(c[1] for c in by.values()) / 3600:.2f} hours ({', '.join(f'{k} {c[0]}' for k, c in sorted(by.items()))}), words understood by speech-to-text {np.mean(w):.0%}. Each clip is recorded in `data-record/teacher.jsonl`.\n")


def count():
    tot = 0; n = 0
    for d in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        if not d.startswith("T-"): continue
        S = [json.load(open(f"{OUT}/{d}/{f}")) for f in os.listdir(f"{OUT}/{d}") if f.endswith(".json")]; s = sum(sum(x["ph_durs"]) for x in S); tot += s; n += len(S); w = [x["teacher"]["words_heard"] for x in S if x["teacher"].get("words_heard") is not None]
        col = {}
        for x in S: col.setdefault(x["teacher"]["voice"], []).append(x["teacher"].get("words_heard") or 0)
        print(f"{d}: {len(S)} clips, {s / 3600:.2f} h, words understood {np.mean(w):.0%} ({', '.join(f'{k.split(chr(47))[-1]} {np.mean(v):.0%} of {len(v)}' for k, v in sorted(col.items()))})" if w else f"{d}: {len(S)} clips, {s / 3600:.2f} h")
    print(f"teacher clips in all: {n}, {tot / 3600:.2f} h")


def check(k):
    """A sample of what was written: do the lengths add up, are the sounds ones the own model knows, were the words understood, and do the vowels in the audio start where the sidecar says?"""
    OK = set("IY IH EH AE AA AO UH UW AH ER EY AY OW AW OY P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y SP AP".split())
    fs = sorted(f"{OUT}/{d}/{f[:-5]}" for d in os.listdir(OUT) if d.startswith("T-") for f in os.listdir(f"{OUT}/{d}") if f.endswith(".json")); rng = np.random.default_rng(1); ws = []; es = []; wrong = 0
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
    a = sys.argv[1:]; vs = a.pop(a.index("--voices") + 1).split(",") if "--voices" in a else VOICES; a = [x for x in a if x != "--voices"]; c = a[0] if a else ""
    if c == "make": make(int(a[1]) if len(a) > 1 else 200, vs)
    elif c == "again":  # the same clips once more, from the record
        seen = {}
        for l in open(a[1] if len(a) > 1 else RECORD): P = json.loads(l); seen[P["n"]] = P
        make(0, vs, [seen[k] for k in sorted(seen)])
    elif c == "check": check(int(a[1]) if len(a) > 1 else 12)
    elif c == "count": count()
    elif c == "plan": print(json.dumps(plan(int(a[1])), indent=1))
    else: sys.exit("teach.py make [N] [--voices a,b] | again [RECORD.jsonl] | check [K] | count | plan N")
