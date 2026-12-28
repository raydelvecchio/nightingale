#!/usr/bin/env python3
"""Chant: a spoken or chanted hook on the beat and on the song's notes, from a described voice. A GUIDE VOCAL: the listener rated these voices 2 to 3 of 5
("the ai generated tiktok voice, not sang, just spoken"), so a hook made here marks where a hook goes and is replaced by a real or re-voiced singer before a track is finished.

chant.py hook NAME "who" "words" --song house|FILE.song [--dial 0.9] [--notes key|"A E"|spoken] [--reading ID] [--hz LO-HI] [--more] [--repeat 4] [--chain lead] [--level -9] [--write NAME]
        the one command: readings (made once, kept in cast/_chant/NAME), the best one put on the song's grid and notes, checked, and placed in the song's first drop as the lead
        -> build/SET_SONG/mix.wav, sounds/SET/line-v1-1.wav, songs/SET.txt. "who" is a sentence for the first speech model ("A deep-voiced man from London ...") or, when it begins
        with male or female, a list of attributes for the second ("male, low pitch, british accent"): only the second gave a measured accent.
chant.py read NAME "who" "words" [styles=bored,shout,chant] [n=3] [rep=3] [seed=0] [heat=0.9] [text="how it is written for the speaker"]
        the described voice says the line several ways (research/voice/tools/cast.py's voice-design model, Qwen3-TTS). styles: hype cool chant tease whisper sung plain bored shout breath, or any
        sentence. rep=3: the line is said three times in one breath and the middle one kept (no sentence start, no falling end). Each reading is measured. -> cast/_chant/NAME/
chant.py omni NAME "male, low pitch, british accent" "words" [n=3] [rep=3] [seconds=7] [seed=0]     the same by the second speech model (OmniVoice, models/omnivoice)
chant.py take NAME FILE ["words"]          a recording of a real person as a reading (a control, or a recorded line to put on the grid)
chant.py readings NAME                     the table of what was made
chant.py make NAME "words" [--song house | --bpm 128 --key "A minor"] [--dial 0] [--notes spoken|key|"A E"|one] [--reading ID] [--hz LO-HI] [--via psola|nsf] [--repeat 2] [--chain lead]
          [--steps "-3 0 1 4 ..."] [--tight stress|all] [--rhythm spoken|written] [--out SET]
        the reading that needs the least handling and is most like a chant (narrow pitch range, no falling end, strong stresses) is put on the grid: its stressed syllables on
        16ths, the weak ones between as spoken; pauses cut or opened only where the recording is silent, vowels stretched at most 1.3 times, consonants untouched. Then the dial
        moves its pitch toward the notes. --dial 0,0.5,1 gives each statement its own setting. -> songs/SET.txt (a score steer.py can place) and sounds/SET/
chant.py check SET                          stressed vowels against their 16ths (a loudness ruler, and the aligner run again), words heard, share of voiced moments on the key's notes
chant.py scale NAME "words" [--reading ID] [--dials 0,0.5,1]     the dial by both ways against the clip as spoken: what each setting costs (slow: about 2 minutes)
chant.py accent NAME...                     does a description steer the accent? readings of the test sentence (PROBE) scored on cues measured in the sound
chant.py gang OUT_SET SET_A SET_B ...       several hooks on one rhythm as a crowd. Rated 1 of 5: kept for the record, not for use.

The dial, 0 to 1
  0    the speech melody as spoken (only timing moves): rated "key mismatch" in a track
  0.5  each syllable's pitch is centred on its note; its own movement inside the syllable stays
  0.9  the default of hook: a third of the movement stays, 77 to 84% of voiced moments within 30 cents of a note of the key
  1    the note is held: movement flattened to a tenth, with a short glide between notes (93% within 30 cents; a dead-flat pitch is what "monotone" means)
Notes: key = the key's first note and fifth, each syllable to the nearer (never more than about 3.5 semitones); names ("A", "A C E"); spoken = the speech melody on the key's five
chant notes; one = one note with the last two stresses lifted a third.
Two ways to move pitch and time: psola (Praat's overlap-add: the recording's own samples re-spaced, consonants untouched; the default) and nsf (the sound generator
pc-nsf-hifigan: fewer ticks, but it softens consonant starts by about 10 dB on these voices).
Nothing here is a singing model. Notes and what failed: research/voice/notes/chant.md
"""
import glob, json, math, os, re, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(__file__, "../../../.."))  # this file is in research/voice/tools: four steps up is the repository
LAB = os.path.dirname(os.path.abspath(__file__)); TOOLS = f"{ROOT}/tools"; HOME = f"{ROOT}/cast/_chant"  # LAB: the research tools beside this file (cast, own, align). TOOLS: the studio's (steer, booth, phones)
CASTPY = f"{ROOT}/models/cast/.venv/bin/python"; OWNPY = f"{ROOT}/models/own/.venv/bin/python"; PY = f"{ROOT}/.venv/bin/python"; OMNIPY = f"{ROOT}/models/omnivoice/.venv/bin/python"; OMNIW = f"{ROOT}/models/omnivoice/weights"
for _k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_k, "4")
os.environ["MallocLargeCache"] = "0"
_want = {"read": CASTPY, "_voc": OWNPY, "_omni": OMNIPY}.get(sys.argv[1] if len(sys.argv) > 1 else "", PY)
if __name__ == "__main__" and os.path.exists(_want) and os.path.realpath(sys.prefix) != os.path.realpath(os.path.dirname(os.path.dirname(_want))):
    os.execv(_want, [_want, os.path.abspath(__file__), *sys.argv[1:]])  # each step runs where its model lives: speech in models/cast, the sound generator in models/own
try: os.nice(10) if __name__ == "__main__" else None
except OSError: pass
sys.path[:0] = [LAB, TOOLS]
import numpy as np, soundfile as sf

SR = 44100
say = lambda *a: print(*a, flush=True); _s = {}
# How a line is delivered: what the voice-design model is told after the person's own description. The written text carries the phrasing (commas are pauses, ! is force).
STYLES = dict(
    hype="Shouting to a club crowd like an MC on a house record: loud, punchy and rhythmic, every word hit hard and evenly spaced, full of energy.",
    cool="Low, deadpan and unhurried, almost bored, close to the microphone: a spoken hook on a house record, steady and rhythmic.",
    chant="Chanting in a strict steady rhythm, nearly on one note, like a crowd chanting together: strong and even, every syllable the same length.",
    tease="Playful, teasing and confident, with a smile in the voice, bouncing on the rhythm.",
    whisper="Whispering close to the microphone: breathy, no voice at all, slow and rhythmic.",
    sung="Half singing it on a simple catchy melody, the vowels drawn out, in time.",
    plain="Speaking clearly and naturally at an even pace.",
    # performance directions for a hook that must not sound like someone reading a sentence aloud
    bored="Bored, flat and cool, as if they could not care less: short clipped words, almost on one note, and the voice never drops at the end.",
    shout="Shouting across a loud club, raw and a little hoarse: every word punched hard on the same note and cut short.",
    breath="Half whispered right at the microphone, breathy and secretive: short clipped words, flat, on one note.")
MARK = dict(hype="!", chant="!", tease="!", cool=".", whisper=".", sung=".", plain=".", bored=".", shout="!", breath=".")


def room(least=35, wait=900):
    """Other jobs share this computer: wait until enough memory is free before a model is loaded."""
    t = time.time()
    while True:
        try: p = int(re.search(r"(\d+)%", subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[-1])[1])
        except Exception: return
        if p >= least: return
        if time.time() - t > wait: raise SystemExit(f"only {p}% of memory is free after {wait} s of waiting: other jobs are running, try again later")
        say(f"  {p}% of memory free: waiting for {least}%"); time.sleep(20)


def slug(s): return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ---------------------------------------------------------------- readings: the described voice says the line (runs in models/cast)
def read(name, who, words, styles=("hype", "cool", "chant"), n=3, seed=0, heat=.9, text=None, rep=1):
    """rep=3: the speaker says the line three times in one breath and the middle one is kept (cut_middle): it has no sentence start and no falling end, and a line said
    again and again is said like a chant."""
    import cast
    d = f"{HOME}/{name}"; os.makedirs(d, exist_ok=True); room(); md = cast.model(cast.DESIGN); rows = json.load(open(f"{d}/readings.json")) if os.path.exists(f"{d}/readings.json") else []
    nsyl = syllable_count(words)
    for st in styles:
        how = STYLES.get(st, st); tx = text or (", ".join([(words[0].upper() + words[1:]).rstrip(".!?")] + [words.rstrip(".!?")] * (rep - 1)) + MARK.get(st, ".")); ins = f"{who.strip().rstrip('.')}. {how} Recorded close in a dry, silent studio."
        for i in range(n):
            sd = seed * 100 + i; x, sr = cast.speak(md, tx, "english", sd, heat, instruct=ins)
            if len(x) < sr * .6: say(f"  {st} {sd}: nothing came out"); continue
            x = cast.tidy(x, sr); got = cast.heard(x, sr, "english") or ""; lost = cast.missed(" ".join([words] * rep), got, "english"); m = cast.measure(x, sr, "speech"); p = m.get("pitch", {})
            sec = len(x) / sr - .32; rid = f"{slug(st)[:10]}-{sd}" + (f"x{rep}" if rep > 1 else ""); sf.write(f"{d}/{rid}" + (".full.wav" if rep > 1 else ".wav"), np.clip(cast.to(x, sr, SR), -1, 1), SR, subtype="PCM_24")
            e = cast.embed(x, sr)
            if e is not None: np.save(f"{d}/{rid}.emb.npy", e)
            r = dict(id=rid, who=who, style=st, told=ins, text=tx, words=words, seed=sd, heat=heat, rep=rep, heard=got, lost=round(lost, 2), seconds=round(sec, 2), syl_per_s=round(nsyl / max(.2, sec), 2),
                     hz=p.get("median_hz"), low=p.get("low"), high=p.get("high"), median=p.get("median"), move_st=p.get("move_st"), tilt=m.get("brightness", {}).get("tilt_db"), hnr=m.get("breathiness", {}).get("hnr_db"), on=time.strftime("%Y-%m-%d %H:%M"))
            rows = [q for q in rows if q["id"] != rid] + [r]; json.dump(rows, open(f"{d}/readings.json", "w"), indent=1, ensure_ascii=False)
            say(f"  {rid:16s} {sec:4.1f} s  {r['syl_per_s'] * rep:4.1f} syl/s  pitch {r['median']} ({r['low']}-{r['high']})  words lost {lost:.0%}  heard: {got}")
    if rep > 1: del md; subprocess.run([PY, os.path.abspath(__file__), "_cut", name])
    return rows


def cut_middle(name):
    """Readings that said the line several times in one breath: one statement from the middle becomes the reading (the whole breath stays beside it as ID.full.wav)."""
    import parselmouth, steer
    d = f"{HOME}/{name}"; rows = readings(name)
    for r in rows:
        k = int(r.get("rep") or 1); full = f"{d}/{r['id']}.full.wav"
        if k < 2 or r.get("cut") is not None or not os.path.exists(full): continue
        line = clean_words(r["words"]); S, segs, al = syllables_of(full, " ".join([line] * k)); x, _ = sf.read(full, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
        if S is None or len(S) % k: r["cut"] = "failed"; r["lost"] = 1.; say(f"  {r['id']:16s} could not be cut: the line was not said {k} times whole"); continue
        n = len(S) // k; w = 1 if k >= 3 else 0; A = S[w * n]; B = S[(w + 1) * n - 1]; i0 = A["on"][0] if A["on"] else A["v"]; i1 = B["co"][-1] if B["co"] else B["v"]
        prev = max([g["b"] for g in segs[:i0] if g["kind"] != "G"], default=0.); nxt = min([g["a"] for g in segs[i1 + 1:] if g["kind"] != "G"], default=len(x) / SR)
        a0 = max(prev, segs[i0]["a"] - .08); b0 = max(min(nxt, segs[i1]["b"] + .15), segs[i1]["b"]); y = x[int(a0 * SR):int(b0 * SR)].copy(); f = int(.008 * SR); y[:f] *= np.linspace(0, 1, f) ** 2; y[-f:] *= np.linspace(1, 0, f) ** 2
        y = np.concatenate([np.zeros(int(.16 * SR), "f4"), y.astype("f4"), np.zeros(int(.16 * SR), "f4")]); wav = f"{d}/{r['id']}.wav"; sf.write(wav, y, SR, subtype="PCM_24")
        if os.path.exists(wav + ".align.json"): os.remove(wav + ".align.json")
        got, share = heard_words(y, line); lo, hi = pitch_range(r.get("hz")); fz = parselmouth.Sound(y.astype("f8"), SR).to_pitch_ac(time_step=.01, pitch_floor=lo, pitch_ceiling=hi).selected_array["frequency"]; v = fz[fz > 0]; nt = lambda h: steer.note(69 + 12 * math.log2(h / 440))
        r.update(cut=w, heard=got or "", lost=round(1 - (share or 0.), 2), seconds=round(b0 - a0, 2), syl_per_s=round(syllable_count(line) / max(.2, b0 - a0), 2), gap_before=round(segs[i0]["a"] - prev, 3), gap_after=round(nxt - segs[i1]["b"], 3))
        if len(v) > 5: r.update(hz=float(np.median(v)), median=nt(np.median(v)), low=nt(np.percentile(v, 5)), high=nt(np.percentile(v, 95)))
        say(f"  {r['id']:16s} statement {w + 1} of {k} kept: {r['seconds']:4.1f} s  {r['syl_per_s']:4.1f} syl/s  pitch {r['median']} ({r['low']}-{r['high']})  words lost {r['lost']:.0%}  pause before {r['gap_before'] * 1000:.0f} ms, after {r['gap_after'] * 1000:.0f} ms  heard: {got}")
    json.dump(rows, open(f"{d}/readings.json", "w"), indent=1, ensure_ascii=False); return rows


def syllable_count(words):
    try:
        from phones import say as ph, syllables
        return sum(len(syllables(ph(w))) for w in re.findall(r"[A-Za-z']+", words))
    except Exception: return max(1, len(re.findall(r"[aeiouy]+", words.lower())))


def readings(name):
    p = f"{HOME}/{name}/readings.json"
    if not os.path.exists(p): raise SystemExit(f"no readings for '{name}': chant.py read {name} \"who\" \"words\"")
    return json.load(open(p))


# ---------------------------------------------------------------- where every sound of a reading is (research/voice/tools/align.py)
VOWS = set("IY IH EH AE AA AO UH UW AH ER EY AY OW AW OY".split()); STOPS = set("P B T D K G CH JH".split())
def clean_words(words): return " ".join(re.findall(r"[A-Za-z']+", words.lower()))

def aligned(wav, words):
    """Phonemes with times for a spoken clip (cached beside it). The aligner is the studio's own (13 ms on clean speech by its test)."""
    j = wav + ".align.json"; words = clean_words(words)
    if os.path.exists(j) and os.path.getmtime(j) >= os.path.getmtime(wav):
        r = json.load(open(j))
        if r.get("_words") == words: return r
    q = subprocess.run([PY, f"{LAB}/align.py", wav, words], capture_output=True, text=True)
    if not os.path.exists(j) or os.path.getmtime(j) < os.path.getmtime(wav): raise SystemExit(f"the aligner could not place the words in {wav}:\n{q.stdout[-600:]}{q.stderr[-600:]}")
    r = json.load(open(j)); r["_words"] = words; json.dump(r, open(j, "w")); return r


def syllables_of(wav, words):
    """The reading as syllables: each with its onset consonants, vowel and coda as (sound, start, end), and the flat list of segments (kind V vowel, C consonant, G pause)."""
    import steer
    r = aligned(wav, words); W = steer.wordsof(clean_words(words)); nw = len(clean_words(words).split()); by = [[] for _ in range(nw)]; segs = []
    for ph, a, b, w in zip(r["ph"], r["starts"], r["ends"], r["word"]):
        segs.append(dict(ph=ph, a=a, b=b, kind="G" if ph in ("SP", "AP") else "V" if ph in VOWS else "C", syl=None))
        if w >= 0: by[w].append(len(segs) - 1)
    out = []; wi = -1
    for y in W:
        if y["k"] == 0: wi += 1; vs = [i for i in by[wi] if segs[i]["kind"] == "V"]
        if len(vs) != y["of"]: return None, segs, r   # a vowel swallowed or added: this reading cannot be placed syllable by syllable
        v = vs[y["k"]]; lo = by[wi][0] if y["k"] == 0 else vs[y["k"] - 1] + 1; hi = by[wi][-1] if y["k"] == y["of"] - 1 else vs[y["k"] + 1] - 1
        on = [i for i in range(lo, v) if segs[i]["kind"] == "C"]; co = [i for i in range(v + 1, hi + 1) if segs[i]["kind"] == "C"]
        if y["k"] > 0: on = on[max(0, len(on) - len(y["on"])):]          # between two vowels of one word the dictionary says which consonants begin the next syllable
        if y["k"] < y["of"] - 1: nxt = W[W.index(y) + 1]; co = co[:max(0, len(co) - len(nxt["on"]))]
        k = len(out)
        for i in [*on, v, *co]: segs[i]["syl"] = k
        out.append(dict(word=y["word"], k=y["k"], of=y["of"], stress=y["stress"], on=on, v=v, co=co, t=segs[v]["a"], first=y["k"] == 0, stop=bool(on) and segs[on[0]]["ph"] in STOPS))
    return out, segs, r


# ---------------------------------------------------------------- the rhythm: written by steer.py say, or the reading's own, snapped to the 16ths
def written(words, who, bpm, key, st, feel="chant", bars=2, once=False):
    """steer.py say writes the rhythm and the notes (its three candidates line, line2, line3) into songs/ST.txt."""
    q = subprocess.run([PY, f"{TOOLS}/steer.py", "say", clean_words(words), "--who", who or "", "--bpm", str(bpm), "--key", key, "--feel", feel, "--takes", "3", "--bars", str(bars), "--out", f"{ROOT}/songs/{st}.txt"] + (["--once"] if once else []), capture_output=True, text=True)
    if q.returncode or not os.path.exists(f"{ROOT}/songs/{st}.txt"): raise SystemExit("steer.py say could not write a rhythm:\n" + q.stdout[-800:] + q.stderr[-800:])
    return f"{ROOT}/songs/{st}.txt"


def targets(score, sound):
    """From a score: for every syllable in order the second its vowel opens, the second it ends, its written note (midi), and which phrase it belongs to."""
    import steer
    sc = steer.Score(score); ex = steer.expected(sc, sound); out = []; ph = -1; prev = None
    for e in ex:
        y = e["y"]
        if prev is None or y["edges"][0] - prev > 1.01 or (y["k"] == 0 and False): pass
        out.append(dict(t=sc.sec(y["edges"][0]), end=sc.sec(y["edges"][-1]), midi=float(y["midi"][0]), beat=y["edges"][0], word=e["word"])); prev = y["edges"][-1]
    return out, sc


SCALES = dict(minor=[0, 3, 5, 7, 10], major=[0, 2, 4, 7, 9])   # the five notes a chant leans on in each kind of key
def anchors_of(S, tight="stress"):
    """Which syllables are pinned to the grid: every one (tight=all), or the stressed ones (tight=stress; the weak ones between keep the reading's own spacing, as people chant)."""
    A = [i for i, y in enumerate(S) if tight == "all" or y["stress"] >= 1]; return A if len(A) >= 2 else list(range(len(S)))


def reach(S, segs, a, b):
    """How short and how long the stretch from the vowel of syllable a to the vowel of syllable b can be made within the rules: consonants as they are,
    vowels 1/VMAX to VMAX times, pauses cut to nothing or opened by up to 150 ms at each silent moment."""
    idx = range(S[a]["v"], S[b]["v"]); ln = lambda k: segs[k]["b"] - segs[k]["a"]; v = sum(ln(k) for k in idx if segs[k]["kind"] == "V"); g = sum(ln(k) for k in idx if segs[k]["kind"] == "G"); c = sum(ln(k) for k in idx if segs[k]["kind"] == "C")
    return c + v / VMAX, c + v * VMAX + g + .15 * sum("dip" in segs[k] for k in idx)


def spoken_rhythm(S, segs, bpm, pace=None, steps=None, tight="stress"):
    """The reading's own rhythm, snapped to the 16ths at the pace nearest to how it was said. The pinned syllables (anchors_of) are drawn to the beats, then the 8ths, then the 16ths,
    and no stretch between two of them is asked to be shorter or longer than `reach` allows. Returns the step of every syllable (16ths from the first beat of the line's first bar,
    negative for a pick-up; for unpinned syllables the nearest step to where they fall), the bars one statement takes, the pace against the reading, and the pinned syllables."""
    d = 15. / bpm; t = np.array([y["t"] for y in S]); A = anchors_of(S, tight); n = len(A); st = [S[i]["stress"] for i in A]
    def fill(qa):   # every syllable's nearest step, in order
        q = np.round(np.interp(t, t[A], qa) if len(A) > 1 else (t - t[A[0]]) / d).astype(int)
        for i in range(len(S)):
            if t[i] < t[A[0]]: q[i] = min(qa[0] - 1, int(round(qa[0] + (t[i] - t[A[0]]) / d)))
            if t[i] > t[A[-1]]: q[i] = max(qa[-1] + 1, int(round(qa[-1] + (t[i] - t[A[-1]]) / d)))
        for i, k in zip(A, qa): q[i] = k
        for i in range(1, len(S)): q[i] = max(q[i], q[i - 1] + 1) if i not in A else q[i]
        return q
    bars_of = lambda q: max(1, math.ceil((q[-1] + 6 - min(0, q[0])) / 16))
    if steps is not None:
        q = np.array(steps, int); return q, bars_of(q), float(np.median(np.diff(q) * d / np.maximum(np.diff(t), 1e-3))), A
    lim = [reach(S, segs, A[i], A[i + 1]) for i in range(n - 1)]
    where = lambda k, s_: ((0. if k % 4 == 0 else .6 if k % 2 == 0 else 2.5) if s_ >= 1 else (.3 if k % 4 == 0 else 0.))
    best = None
    for r in ([pace] if pace else np.arange(.8, 1.26, .01)):
        p = (t[A] - t[A[0]]) * r / d; cand = [sorted({int(math.floor(x)) + k for k in (-2, -1, 0, 1, 2, 3)}) for x in p]; cand[0] = [0]
        C = [{0: where(0, st[0])}]; B = [{}]
        for i in range(1, n):
            ci = {}; bi = {}; lo, hi = lim[i - 1]
            for k in cand[i]:
                for j, cj in C[-1].items():
                    if k <= j: continue
                    L = (k - j) * d; c_ = cj + .5 * (k - p[i]) ** 2 + where(k, st[i]) + 3 * math.log((k - j) / max(.2, p[i] - p[i - 1])) ** 2 + 12 * max(0., lo - L) / d + 8 * max(0., L - hi) / d
                    if k not in ci or c_ < ci[k]: ci[k] = c_; bi[k] = j
            C.append(ci); B.append(bi)
        if not C[-1]: continue
        k = min(C[-1], key=C[-1].get); tot = C[-1][k] + 25 * abs(math.log(r)); q = [k]
        for i in range(n - 1, 0, -1): q.append(B[i][q[-1]])
        if best is None or tot < best[0]: best = (tot, q[::-1], float(r))
    _, qa, r = best; q = fill(qa); return q, bars_of(q), r, A


def write_score(path, words, S, beats, bars, bpm, key, notes, answer, repeat=2, how="", hold=2.):
    """A score in the studio's format (the one steer.py reads). beats: where each syllable's vowel opens in the first statement, counted from the start of the file;
    beat 4 is the first beat of the line, so the file starts one bar before it. A swung or grooved grid is written as the beats it really falls on."""
    import steer
    L = [f"# written by research/voice/tools/chant.py for the words: {clean_words(words)}", f"# {how}", "# beat 4 is the first beat of the line, so the file starts one bar before it: place it one bar early", f"bpm {steer.num(bpm)}", f"key {key}", "sound line"]
    for n in range(repeat):
        ns = answer if (n % 2 == 1 and answer) else notes; sh = n * bars * 4; row = []; i = 0
        while i < len(S):
            g = list(range(i, i + S[i]["of"])); ln = [(beats[j + 1] - beats[j]) if j + 1 < len(S) else hold for j in g]
            row.append(f"{S[i]['word']}:" + "/".join(steer.note(ns[j]) for j in g) + ":" + "/".join(steer.num(x) for x in ln)); i += len(g)
        L.append(f"@{steer.num(beats[0] + sh)} " + " ".join(row))
    os.makedirs(os.path.dirname(path), exist_ok=True); open(path, "w").write("\n".join(L) + "\n"); return path


# ---------------------------------------------------------------- onto the grid: pauses cut or opened, vowels stretched, consonants untouched
VMAX = 1.3
def level(x):
    """Loudness every 2 ms (dB, smoothed over 10 ms)."""
    h = 88; n = len(x) // h; e = (x[:n * h].astype("f8").reshape(n, h) ** 2).mean(1); w = np.hanning(5); return 10 * np.log10(np.convolve(e, w / w.sum(), mode="same") + 1e-12), h / SR


def dips(x, S, segs, deep=30.):
    """Where a pause can be opened or cut without cutting into a sound: for every pause the aligner found, and between any two vowels, the quietest moment,
    kept only if it lies `deep` dB under the louder of the two vowels around it. Marks segs[k]['dip'] = second."""
    L, dt = level(x)
    for i in range(len(S) - 1):
        va, vb = segs[S[i]["v"]], segs[S[i + 1]["v"]]; a, b = int(va["b"] / dt), int(vb["a"] / dt)
        if b - a < 3: continue
        top = max(L[int(va["a"] / dt):a + 1].max(), L[b:int(vb["b"] / dt) + 1].max()); k = a + int(np.argmin(L[a:b])); t = k * dt
        if L[k] > top - deep: continue
        j = next((q for q in range(S[i]["v"] + 1, S[i + 1]["v"]) if segs[q]["a"] <= t < segs[q]["b"]), None)
        if j is not None: segs[j]["dip"] = float(t)
    for q in segs:   # a pause the aligner found is cut or opened at its own quietest moment
        if q["kind"] == "G" and "dip" not in q: a = min(len(L) - 1, int(q["a"] / dt)); b = min(len(L), max(a + 1, int(q["b"] / dt))); q["dip"] = float(np.clip((a + int(np.argmin(L[a:b]))) * dt, q["a"], q["b"]))


def plan(S, segs, T, last_end, A=None):
    """New length for every segment so the vowel of each pinned syllable (A; all when not given) opens at its target second. Per stretch from one pinned vowel to the next:
    consonants keep their length; pauses are cut, or opened where the recording dips to near silence (see dips); the vowels share the rest evenly, up to VMAX either way.
    Where that is not enough the vowels go past VMAX, counted as `over`. Sounds before the first pinned vowel are left as spoken."""
    A = list(range(len(S))) if A is None else list(A); ln = [s["b"] - s["a"] for s in segs]; new = list(ln); add = {}; rep = []
    for a, b in zip(A, A[1:]):
        idx = list(range(S[a]["v"], S[b]["v"])); V = [k for k in idx if segs[k]["kind"] == "V"]; G = [k for k in idx if segs[k]["kind"] == "G"]; D = [k for k in idx if "dip" in segs[k]]
        sv = sum(ln[k] for k in V); g = sum(ln[k] for k in G); c = sum(ln[k] for k in idx) - sv - g; L = T[b] - T[a]; F = L - c; pause = 0.; words = "-".join(dict.fromkeys(S[i]["word"].split("/")[S[i]["k"]] for i in range(a, b)))
        if F < .025 * len(V):   # the consonants alone are longer than the space: pauses go and everything else is hurried evenly (reported)
            for k in G: add[k] = -ln[k]
            kk = L / (sv + c)
            for k in idx:
                if segs[k]["kind"] != "G": new[k] = ln[k] * kk
            rep.append(dict(word=words, k=kk, pause=-g, over=1 / kk - 1, squeezed=True)); continue
        if F >= sv + g:   # room to spare: hold the vowels a little, then open pauses where the recording is silent
            k = min(VMAX, (F - g) / sv) if D else (F - g) / sv; rest = F - g - k * sv
            if rest > 1e-4:
                DG = [q for q in D if segs[q]["kind"] == "G"] or D
                for q in DG: add[q] = add.get(q, 0.) + rest / len(DG)
                pause = rest
        else:             # too long: cut the pauses first, then hurry the vowels
            cut = min(g, sv + g - F)
            for q in G: add[q] = add.get(q, 0.) - cut * ln[q] / g
            k = (F - (g - cut)) / sv; pause = -cut
        for q in V: new[q] = ln[q] * k
        rep.append(dict(word=words, k=k, pause=pause, over=max(0., (k if k >= 1 else 1 / k) - VMAX)))
    y = S[A[-1]]
    if A[-1] == len(S) - 1:   # the last vowel is held toward its written length, never hurried
        v = y["v"]; c = sum(ln[k] for k in y["co"]); new[v] = float(np.clip(last_end - T[A[-1]] - c, ln[v], ln[v] * VMAX)); rep.append(dict(word=y["word"].split("/")[y["k"]], k=new[v] / ln[v], pause=0., over=0.))
    return new, add, rep


def cost(rep): return sum(r["over"] for r in rep) + .5 * sum(max(0., r["pause"] - .12) for r in rep) + .2 * sum(abs(math.log(r["k"])) for r in rep)


def edit(x, segs, new, add):
    """The pauses cut or opened in the recording itself, each at its quietest moment, with the sound faded out before and in after. Returns the edited clip and where each segment now starts."""
    out = []; at = []; n = 0; joins = []
    def put(z):
        nonlocal n; out.append(z); n += len(z)
    for i, s in enumerate(segs):
        a, b = int(round(s["a"] * SR)), int(round(s["b"] * SR)); z = x[a:b]; at.append(n / SR); d = add.get(i, 0.)
        if abs(d) < 1e-4 or "dip" not in s: put(z); continue
        p = int(np.clip(round(s["dip"] * SR) - a, 0, len(z)))
        if d > 0: put(z[:p]); joins.append((n, "out")); put(np.zeros(int(round(d * SR)), "f4")); joins.append((n, "in")); put(z[p:])
        else:
            c = min(len(z), int(round(-d * SR))); p0 = int(np.clip(p - c // 2, 0, len(z) - c)); put(z[:p0]); joins.append((n, "out")); joins.append((n, "in")); put(z[p0 + c:])
    e = np.concatenate(out).astype("f4").copy(); fo, fi = int(.012 * SR), int(.008 * SR)
    for p, kind in joins:
        if kind == "out": k = min(fo, p); e[p - k:p] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
        else: k = min(fi, len(e) - p); e[p:p + k] *= np.sin(np.linspace(0, np.pi / 2, k)) ** 2
    return e, at


def dial_curve(times, hz, spans, notes, d, vowels=None):
    """The dial on a pitch curve. times, hz: voiced points. spans: (start, end) of each syllable in the same clock. notes: Hz per syllable. vowels: (start, end) of each
    syllable's vowel: its middle pitch is the syllable's centre (a long l or r before the vowel often sits far under it and would drag the centre down).
    lf' = lf + c * (note - centre) - (1 - m) * (lf - centre): c goes 0 to 1 over the first half of the dial, m (how much of the syllable's own movement stays) 1 to 0.1 over the second."""
    lf = np.log2(np.asarray(hz, float)); t = np.asarray(times, float); c = min(1., 2 * d); m = 1. if d <= .5 else 1 - 1.8 * (d - .5); cen = []
    for i, (a, b) in enumerate(spans):
        k = (t >= vowels[i][0]) & (t < vowels[i][1]) if vowels else np.zeros(len(t), bool)
        if k.sum() < 2: k = (t >= a) & (t < b)
        cen.append(float(np.median(lf[k])) if k.sum() >= 2 else None)
    known = [x for x in cen if x is not None]; base = float(np.median(known)) if known else 0.
    cen = [x if x is not None else base for x in cen]; off = [math.log2(n) - x for n, x in zip(notes, cen)]; mid = [(a + b) / 2 for a, b in spans]; g = .03
    xs = []; oc = []; cc = []   # level inside each syllable, a short glide (2 * g seconds) across each boundary
    for i, (a, b) in enumerate(spans): xs += [a + g, max(a + g + 1e-4, b - g)]; oc += [off[i]] * 2; cc += [cen[i]] * 2
    o = np.interp(t, xs, oc); ce = np.interp(t, xs, cc); return 2 ** (lf + c * o - (1 - m) * (lf - ce)), cen, off


def psola(e, vow, spans, notes, d, lo, hi):
    """One pass of Praat's overlap-add over the edited clip: vowels stretched by their factors, pitch moved by the dial. vow: [(start, end, factor)] in the clip's clock."""
    import parselmouth; from parselmouth.praat import call
    snd = parselmouth.Sound(e.astype("f8"), SR); mn = call(snd, "To Manipulation", .01, lo, hi); info = {}
    if d > 0 and notes:
        pt = call(mn, "Extract pitch tier"); n = int(call(pt, "Get number of points"))
        if n > 4:
            tt = [call(pt, "Get time from index", i) for i in range(1, n + 1)]; hz = [call(pt, "Get value at index", i) for i in range(1, n + 1)]; nh, cen, off = dial_curve(tt, hz, spans, notes, d, [(a, b) for a, b, _ in vow])
            call(pt, "Remove points between", 0, len(e) / SR + 1)
            for a, b in zip(tt, nh): call(pt, "Add point", a, float(b))
            call([pt, mn], "Replace pitch tier"); info = dict(centres=cen, moved_st=[12 * o * min(1., 2 * d) for o in off])
    dt = call(mn, "Extract duration tier"); eps = .0005; any_ = False
    for a, b, k in vow:
        if abs(k - 1) > .004 and b - a > 4 * eps: call(dt, "Add point", a - eps, 1.); call(dt, "Add point", a + eps, k); call(dt, "Add point", b - eps, k); call(dt, "Add point", b + eps, 1.); any_ = True
    if any_: call([dt, mn], "Replace duration tier")
    if not any_ and not info: return e.astype("f4"), info
    return call(mn, "Get resynthesis (overlap-add)").values[0].astype("f4"), info


def pitch_range(hz): return (max(50., hz / 2.3), min(900., hz * 2.6)) if hz else (60., 600.)
def midi_hz(m): return 440. * 2 ** ((m - 69) / 12)


def place_reading(x, S, segs, T, last_end, notes, d, hz, via="psola", A=None):
    """One statement of the hook: the clip with every vowel on its target, and the second of the clip where the first vowel opens. T: target vowel seconds; notes: midi per syllable."""
    new, add, rep = plan(S, segs, T, last_end, A); e, at = edit(x, segs, new, add); vow = []; spans = []
    for i, y in enumerate(S):
        s = segs[y["v"]]; vow.append((at[y["v"]], at[y["v"]] + (s["b"] - s["a"]), new[y["v"]] / (s["b"] - s["a"])))
        a = at[y["on"][0]] if y["on"] else at[y["v"]]; b = (at[S[i + 1]["on"][0]] if S[i + 1]["on"] else at[S[i + 1]["v"]]) if i + 1 < len(S) else len(e) / SR; spans.append((a, b))
    lo, hi = pitch_range(hz)
    if via == "nsf": y_, info = nsf(e, vow, spans, [midi_hz(n) for n in notes], d, lo, hi)
    else: y_, info = psola(e, vow, spans, [midi_hz(n) for n in notes], d, lo, hi)
    a0 = (A or [0])[0]; first = at[S[a0]["v"]]   # nothing before the first pinned vowel is stretched, so it opens where it did in the edited clip
    grew = 0.; opens = []                          # where every vowel opens in the finished clip: its place in the edited clip plus what the vowels before it grew by
    for (a, b, k) in vow: opens.append(a + grew); grew += (b - a) * (k - 1)
    return y_, first, rep, info, opens


def octave(S_cen, notes):
    """Whole octaves to move the written notes so they sit where this voice speaks."""
    c = np.median([x for x in S_cen if x is not None]); return int(round((c - np.median([math.log2(midi_hz(n)) for n in notes]))))


def speech_centres(x, S, segs, hz):
    """Median pitch (log2 Hz) of every syllable's vowel as spoken, or None where it has no voice."""
    import parselmouth
    lo, hi = pitch_range(hz); p = parselmouth.Sound(x.astype("f8"), SR).to_pitch_ac(time_step=.005, pitch_floor=lo, pitch_ceiling=hi); f = p.selected_array["frequency"]; t = p.xs(); out = []
    for y in S:
        s = segs[y["v"]]; k = (t >= s["a"]) & (t < s["b"]) & (f > 0); out.append(float(np.median(np.log2(f[k]))) if k.sum() >= 2 else None)
    return out


def delivery(x, S, segs, hz):
    """How chant-like a reading is, by measure: the pitch range across its vowels (semitones, 5th to 95th percentile), where the last syllable sits against the middle of the
    line and how far it slides inside itself (a falling end is how a read sentence closes), and how much louder the stressed vowels are than the weak ones (dB)."""
    import parselmouth
    lo, hi = pitch_range(hz); p = parselmouth.Sound(x.astype("f8"), SR).to_pitch_ac(time_step=.005, pitch_floor=lo, pitch_ceiling=hi); f = p.selected_array["frequency"]; t = p.xs(); av = []; cen = []; lev = []
    for y in S:
        g = segs[y["v"]]; k = (t >= g["a"]) & (t < g["b"]) & (f > 0); v = 12 * np.log2(f[k] / 440.) if k.sum() >= 2 else np.array([]); av.append(v); cen.append(float(np.median(v)) if len(v) else None)
        z = x[int(g["a"] * SR):int(g["b"] * SR)]; lev.append(10 * math.log10(float(np.mean(z ** 2)) + 1e-10) if len(z) else -100.)
    known = [c for c in cen if c is not None]
    if len(known) < 3: return dict(range_st=0., end_st=0., end_slide_st=0., stress_db=0.)
    vv = np.concatenate([v for v in av if len(v)]); mid = float(np.median(known)); li = max(i for i, c in enumerate(cen) if c is not None); lv = av[li]; n3 = len(lv) // 3
    strong = [l for l, y in zip(lev, S) if y["stress"] >= 1]; weak = [l for l, y in zip(lev, S) if y["stress"] < 1]
    return dict(range_st=float(np.percentile(vv, 95) - np.percentile(vv, 5)), end_st=float(cen[li] - mid), end_slide_st=float(np.median(lv[-n3:]) - np.median(lv[:n3])) if n3 >= 2 else 0., stress_db=float(np.mean(strong) - np.mean(weak)) if strong and weak else 0.)


PC = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
def pcs_of(notes, key):
    """The notes a chant is asked to sit on, as pitch classes: 'key' is the key's first note and its fifth (A and E in A minor); or note names, 'A' or 'A E'."""
    import steer
    if notes == "key": t = steer.tonic(key)[0]; return [t % 12, (t + 7) % 12]
    names = str(notes).replace(",", " ").split()
    if names and all(re.match(r"^[A-G][#b]?$", n) for n in names): return [(PC[n[0]] + (1 if n.endswith("#") else -1 if n.endswith("b") else 0)) % 12 for n in names]
    return None


def on_notes(cen, pcs):
    """A chant's notes: every syllable goes to the nearest of the named notes (A and E: never more than about 3.5 semitones away, so the voice is moved as little as the
    key allows), leaning toward the note the middle of the voice is nearest, so a flat reading stays on one note and only a clearly lifted or dropped word takes the other."""
    known = [c for c in cen if c is not None]; med = 69 + 12 * ((float(np.median(known)) if known else math.log2(220.)) - math.log2(440.))
    allc = [12 * o + p for o in range(1, 9) for p in pcs]; main = min(allc, key=lambda n: abs(n - med)); out = []
    for c in cen:
        m = 69 + 12 * (c - math.log2(440.)) if c is not None else main; out.append(float(min(allc, key=lambda n: abs(n - m) + (0 if n == main else .75))))
    return out


def nearest_in_key(cen, key, base=None):
    """Each syllable's own spoken pitch moved to the nearest of the key's five chant notes: the melody the speech already has, in the key."""
    import steer
    tonic = steer.tonic(key)[0]; sc = SCALES["major" if "major" in key.lower() else "minor"]; known = [c for c in cen if c is not None]; med = float(np.median(known)) if known else math.log2(220.); out = []
    for c in cen:
        m = 69 + 12 * ((c if c is not None else med) - math.log2(440.)); cand = [12 * o + tonic + s for o in range(0, 9) for s in sc]; out.append(float(min(cand, key=lambda n: abs(n - m))))
    return out


def make(name, words, bpm=128., key="A minor", dial=0., reading=None, via="psola", line="line", out=None, rhythm="spoken", notes=None, repeat=2, who=None, quiet=False, steps=None, tight="stress", song=None, chain=None, low=None):
    """A hook from the readings of a voice: the reading that needs the least handling is put on the grid and the dial applied. Writes songs/SET.txt and sounds/SET/:
    dry-v1-1.wav (the hook as made) and line-v1-1.wav (the same through a vocal chain of tools/booth.py when `chain` is given)."""
    import steer
    G = steer.song(song) if song else None; bpm = float(G["bpm"]) if G else float(bpm); key = G["key"] if G else key; swing = G["swing"] if G else 50.; groove = G["groove"] if G else None
    R = readings(name); who = who or R[0]["who"]; st = out or f"chant_{slug(name)}"; d = f"{HOME}/{name}"; notes = notes or ("spoken" if rhythm == "spoken" else "written"); cands = []
    grid = lambda k: steer.steptime(k % 16, bpm, swing, groove) + (k // 16) * 240. / bpm   # seconds from the start of the file to a 16th step
    if rhythm == "written": score = written(words, who, bpm, key, st); Tg, sc = targets(score, line)
    for r in R:
        if reading and r["id"] != reading: continue
        if not reading and (r["lost"] > .15 or (low and r.get("hz") and not low[0] <= r["hz"] <= low[1])): continue
        wav = f"{d}/{r['id']}.wav"; S, segs, al = syllables_of(wav, words)
        if S is None: continue
        S[-1]["end"] = segs[S[-1]["co"][-1] if S[-1]["co"] else S[-1]["v"]]["b"]; dips(sf.read(wav, dtype="float32")[0], S, segs)
        if rhythm == "spoken":
            q, bars, pace, A = spoken_rhythm(S, segs, bpm, steps=steps, tight=tight); T = [grid(16 + int(k)) for k in q]; last_end = T[-1] + max(S[-1]["end"] - S[-1]["t"], .2)
        else:
            n = len(S)
            if len(Tg) % n: raise SystemExit(f"the score has {len(Tg)} syllables and the words {n}")
            T = [g["t"] for g in Tg[:n]]; last_end = Tg[n - 1]["end"]; q = None; bars = None; pace = None; A = anchors_of(S, tight)
        dl = delivery(sf.read(wav, dtype="float32")[0], S, segs, r.get("hz")); flat = .1 * max(0., dl["range_st"] - 4) + .12 * max(0., -dl["end_st"] - 1) + .12 * max(0., -dl["end_slide_st"] - 1) - .03 * min(6., max(0., dl["stress_db"]))
        new, add, rep = plan(S, segs, T, last_end, A); cands.append(dict(r=r, S=S, segs=segs, al=al, T=T, A=A, last_end=last_end, q=q, bars=bars, pace=pace, rep=rep, dl=dl, cost=flat + cost(rep) + (.3 * abs(math.log(pace)) + .25 * sum((0 if k % 4 == 0 else .6 if k % 2 == 0 else 2.5) for k, y in zip(q, S) if y["stress"] >= 1) if pace else 0) + max(0, .6 - al["sure"]) + (5. if q is not None and any(b_ <= a_ for a_, b_ in zip(q, q[1:])) else 0.)))
    if not cands: raise SystemExit("no reading could be placed: make more with chant.py read")
    cands.sort(key=lambda c: c["cost"]); c = cands[0]; r = c["r"]; S = c["S"]; segs = c["segs"]; x, sr_ = sf.read(f"{d}/{r['id']}.wav", dtype="float32"); cen = speech_centres(x, S, segs, r["hz"])
    if not quiet:
        for k in cands[:12]: say(f"  reading {k['r']['id']:14s} cost {k['cost']:.2f}  vowels {min(q_['k'] for q_ in k['rep']):.2f} to {max(q_['k'] for q_ in k['rep']):.2f} times as spoken, pauses opened {sum(max(0, q_['pause']) for q_ in k['rep']) * 1000:.0f} ms, cut {-sum(min(0, q_['pause']) for q_ in k['rep']) * 1000:.0f} ms" + (f", steps {' '.join(str(v) for v in k['q'])}" if k["pace"] else "") + f", speaks around {k['r']['median']}, range {k['dl']['range_st']:.1f} st, end {k['dl']['end_st']:+.1f} st (slide {k['dl']['end_slide_st']:+.1f}), stresses {k['dl']['stress_db']:+.1f} dB, aligner sure {k['al']['sure']:.2f}")
    tonic = steer.tonic(key)[0]; home = lambda m: float(min([12 * o + tonic for o in range(9)], key=lambda n: abs(n - m)))
    pcs = pcs_of(notes, key) if notes not in ("spoken", "written", "one") else None
    if rhythm == "spoken":
        if pcs: nt = on_notes(cen, pcs); ans = list(nt)
        elif notes == "spoken": nt = nearest_in_key(cen, key); ans = list(nt); ans[-1] = home(nt[-1])
        else:
            tn = home(69 + 12 * (np.median([v for v in cen if v is not None]) - math.log2(440))); third = 3 if "major" not in key.lower() else 4; top = [i for i, y in enumerate(S) if y["stress"] >= 1][-2:]; nt = [tn + (third if i in top else 0) for i in range(len(S))]; ans = list(nt); ans[-1] = tn
        beats = [t * bpm / 60 for t in c["T"]]
        score = write_score(f"{ROOT}/songs/{st}.txt", words, S, beats, c["bars"], bpm, key, nt, ans, repeat, f"voice asked for: {who}. Spoken by a voice made from that description (reading {r['id']}); the rhythm is the reading's own, snapped to the 16ths" + (f" of {os.path.basename(song)} (swing {swing:g})" if G else "") + f"; notes: {'the line on one or two notes of the song, where the voice already sits' if pcs else 'the speech melody moved to the nearest notes of the key' if notes == 'spoken' else 'one note, the last two stresses lifted a third'}")
        Tg, sc = targets(score, line)
    n = len(S); phrases = [Tg[i:i + n] for i in range(0, len(Tg), n)]; total = phrases[-1][-1]["end"] + 1.2; buf = np.zeros(int(total * SR), "f4"); shift = 0
    if rhythm != "spoken": shift = octave(cen, [g["midi"] for g in Tg])
    infos = []; placed = []; dials = list(dial) if isinstance(dial, (list, tuple)) else [dial]   # one dial for the whole hook, or one per statement in turn
    for pi, ph in enumerate(phrases):
        T = [g["t"] for g in ph]; nts = [g["midi"] + 12 * shift for g in ph]; y_, first, rep, info, at = place_reading(x, S, segs, T, ph[-1]["end"] if rhythm != "spoken" else T[-1] + max(S[-1]["end"] - S[-1]["t"], .2), nts, dials[pi % len(dials)], r["hz"], via, c["A"])
        a = int(round((T[c["A"][0]] - first) * SR)); z = y_
        if a < 0: z = z[-a:]; a = 0
        z = z[:len(buf) - a]; buf[a:a + len(z)] += z; infos.append((rep, info)); placed.append([round(float(T[c["A"][0]] - first + v_), 4) for v_ in at])
    pk = float(np.abs(buf).max()); buf = buf * min(1., .89 / (pk + 1e-9)); os.makedirs(f"{ROOT}/sounds/{st}", exist_ok=True); fd = f"{ROOT}/sounds/{st}/dry-v1-1.wav"; f = f"{ROOT}/sounds/{st}/{line}-v1-1.wav"; sf.write(fd, np.stack([buf, buf], 1), SR, subtype="PCM_24")
    finish(fd, f, chain, bpm); rep = infos[0][0]; mv = infos[0][1].get("moved_st") or []
    json.dump(dict(name=name, words=clean_words(words), who=who, reading=r, bpm=bpm, key=key, dial=dial, via=via, rhythm=rhythm, notes=notes, octave=shift, pace=c["pace"], tight=tight, pinned=c["A"], placed=placed, chain=chain, song=os.path.relpath(song, ROOT) if song else None,
                   plan=rep, moved_st=mv, delivery=c["dl"], score=os.path.relpath(score, ROOT), wav=os.path.relpath(f, ROOT), dry=os.path.relpath(fd, ROOT), on=time.strftime("%Y-%m-%d %H:%M")), open(f"{ROOT}/sounds/{st}/chant.json", "w"), indent=1)
    if not quiet:
        say(f"made    sounds/{st}/{line}-v1-1.wav from reading {r['id']} ({r['style']}): {len(phrases)} statements at {bpm:g} BPM, dial {dial}, via {via}" + (f", chain {chain}" if chain else ", dry") + (f", notes moved {shift:+d} octave{'s' * (abs(shift) != 1)} to where the voice speaks" if shift else ""))
        say("  vowel lengths (times as spoken) and pauses opened or cut (ms), per stretch: " + "  ".join(f"{q_['word']}:{q_['k']:.2f}" + (f"({q_['pause'] * 1000:+.0f})" if abs(q_["pause"]) > .001 else "") for q_ in rep)); ov = [q_ for q_ in rep if q_["over"] > .01]
        for q_ in ov: say(f"! '{q_['word']}' is stretched or hurried {q_['over'] * 100:.0f}% past the {VMAX} limit" + (" (the consonants too)" if q_.get("squeezed") else ""))
        if mv: say("  pitch moved per syllable (semitones): " + " ".join(f"{v:+.1f}" for v in mv))
    return dict(set=st, wav=f, dry=fd, score=score, reading=r, rep=rep, moved=mv)


def finish(dry, out, chain=None, bpm=128.):
    """The vocal chain of tools/booth.py over a dry hook (or a plain copy when no chain is asked)."""
    import shutil
    if not chain: shutil.copyfile(dry, out); return
    q = subprocess.run([PY, f"{TOOLS}/booth.py", "run", chain, dry, out, str(bpm)], capture_output=True, text=True)
    if q.returncode or not os.path.exists(out): raise SystemExit("the vocal chain failed:\n" + q.stdout[-600:] + q.stderr[-800:])


def gang(out, sets, whisper=None, level=-3., spread=.7, chain=None, lead=0):
    """Several hooks made on the same rhythm, as one crowd: the lead in the middle, the others `level` dB under it and spread left and right; a whispered hook goes under them all.
    Each voice was placed on the grid by itself, so they land together the way people do, a few ms apart. Writes sounds/OUT/ and songs/OUT.txt (the lead's score)."""
    import shutil
    infos = [json.load(open(f"{ROOT}/sounds/{s_}/chant.json")) for s_ in sets]; X = [sf.read(f"{ROOT}/{i['dry']}", dtype="float32")[0][:, 0] for i in infos]; n = max(len(x) for x in X)
    if whisper: wi = json.load(open(f"{ROOT}/sounds/{whisper}/chant.json")); wx = sf.read(f"{ROOT}/{wi['dry']}", dtype="float32")[0][:, 0]; n = max(n, len(wx))
    mix = np.zeros((n, 2), "f4"); rms = lambda v: float(np.sqrt(np.mean(v[np.abs(v) > 1e-4] ** 2)) + 1e-9); ref = rms(X[lead]); others = [k for k in range(len(X)) if k != lead]
    for j, k in enumerate([lead, *others]):
        g = ref / rms(X[k]) * (1. if k == lead else 10 ** (level / 20)); pan = 0. if k == lead else spread * (1 if j % 2 else -1) * (1 if len(others) <= 2 else (1 + (j - 1) // 2) / math.ceil(len(others) / 2))
        mix[:len(X[k]), 0] += X[k] * g * math.cos((pan + 1) * math.pi / 4) * 1.414; mix[:len(X[k]), 1] += X[k] * g * math.sin((pan + 1) * math.pi / 4) * 1.414
    if whisper: g = ref / rms(wx) * 10 ** ((level - 3) / 20); mix[:len(wx), 0] += wx * g; mix[:len(wx), 1] += wx * g
    mix *= min(1., .89 / (float(np.abs(mix).max()) + 1e-9)); os.makedirs(f"{ROOT}/sounds/{out}", exist_ok=True); fd = f"{ROOT}/sounds/{out}/dry-v1-1.wav"; f = f"{ROOT}/sounds/{out}/line-v1-1.wav"; sf.write(fd, mix, SR, subtype="PCM_24")
    finish(fd, f, chain, infos[lead]["bpm"]); shutil.copyfile(f"{ROOT}/{infos[lead]['score']}", f"{ROOT}/songs/{out}.txt")
    json.dump({**infos[lead], "gang": sets, "whisper": whisper, "chain": chain, "score": f"songs/{out}.txt", "wav": os.path.relpath(f, ROOT), "dry": os.path.relpath(fd, ROOT)}, open(f"{ROOT}/sounds/{out}/chant.json", "w"), indent=1)
    say(f"gang    sounds/{out}/line-v1-1.wav: {len(sets)} voices ({', '.join(i['name'] + '/' + i['reading']['id'] for i in infos)})" + (f" over a whisper ({wi['name']}/{wi['reading']['id']})" if whisper else "") + (f", chain {chain}" if chain else ", dry")); return f

# ---------------------------------------------------------------- our own ruler: where a vowel opens, by the rise of loudness in the vowel band
def vowel_opens(x, T, reach=.09, sr=SR):
    """Our ruler. For each expected second in T: the moment the band where vowels are strong (250 to 2500 Hz) comes within 6 dB of that syllable's loudest point.
    Against the aligner's labels on 180 spoken syllables it sits +2 ms after a stop (spread 10 ms) and +2 ms after a hiss (spread 20): two unrelated methods that agree.
    After m n l r w y, or no consonant, the rise is gradual and it reads 10 ms early with a spread of 25: those are reported apart."""
    from scipy.signal import butter, sosfiltfilt
    y = sosfiltfilt(butter(4, [250, 2500], btype="band", fs=sr, output="sos"), x.astype("f8")); h = int(.002 * sr); n = len(y) // h; e = (y[:n * h].reshape(n, h) ** 2).mean(1)
    w = np.hanning(7); L = 10 * np.log10(np.convolve(e, w / w.sum(), mode="same") + 1e-10); dt = h / sr; out = []
    for t in T:
        a = max(0, int(t / dt) - 5); b = min(len(L), int((t + .12) / dt) + 1)
        if b <= a + 2: out.append(float("nan")); continue
        i = a + int(np.argmax(L[a:b])); thr = L[i] - 6; k0 = max(0, int((t - reach) / dt))
        while i > k0 and L[i - 1] >= thr: i -= 1
        out.append(float(i * dt))
    return out


def heard_words(x, words):
    """What speech-to-text hears, and the share of the wanted words it gives back in order."""
    try:
        from faster_whisper import WhisperModel; from scipy.signal import resample_poly
        if "w" not in _s: _s["w"] = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)
        got = " ".join(q.text for q in _s["w"].transcribe(resample_poly(x, 160, 441).astype("f4"), language="en", beam_size=1)[0]).strip()
    except Exception: return None, None
    a, b = clean_words(words).split(), clean_words(got).split(); dd = list(range(len(b) + 1))
    for i, p_ in enumerate(a, 1):
        prev, dd[0] = dd[0], i
        for j, q_ in enumerate(b, 1): prev, dd[j] = dd[j], min(dd[j] + 1, dd[j - 1] + 1, prev + (p_ != q_))
    return got, max(0., 1 - dd[-1] / max(1, len(a)))


def check(st, line="line", quiet=False):
    """A made hook against its score: every vowel against its 16th by our own ruler and by the aligner run again on the result; the words heard; pitch against the written notes."""
    info = json.load(open(f"{ROOT}/sounds/{st}/chant.json")); Tg, sc = targets(f"{ROOT}/{info['score']}", line); f = f"{ROOT}/{info.get('dry') or info['wav']}"; x, sr = sf.read(f, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
    import steer
    W = steer.wordsof(clean_words(info["words"])); n1 = len(W); kinds = [("none" if not y["on"] else "sharp" if y["on"][-1] in STOPS or y["on"][-1] in ("S", "SH", "F", "TH", "HH", "Z", "V", "DH") else "soft") for y in W] * (len(Tg) // n1)
    put = [v for row in info.get("placed") or [] for v in row]; put = put if len(put) == len(Tg) else [g["t"] for g in Tg]   # where each vowel was put (unpinned ones are not on their written 16th)
    got = vowel_opens(x, put); ms = np.array([(a - g["t"]) * 1000 for a, g in zip(got, Tg)]); sharp = np.array([k == "sharp" for k in kinds]); res = dict(n=len(Tg), ms=[round(float(v), 1) for v in ms])
    pin = np.zeros(len(Tg), bool)
    for k in range(len(Tg) // n1): pin[[k * n1 + i for i in info.get("pinned") or range(n1)]] = True
    for nm, k in (("sharp", sharp & pin), ("soft", ~sharp & pin), ("free", ~pin)):
        if k.any(): res[nm] = dict(n=int(k.sum()), mean=float(ms[k].mean()), spread=float(ms[k].std()), miss=float(np.abs(ms[k]).mean()), worst=float(ms[k][np.argmax(np.abs(ms[k]))]), within15=int((np.abs(ms[k]) <= 15).sum()))
    words = " ".join([clean_words(info["words"])] * (len(Tg) // n1)); S2, segs2, al2 = syllables_of(f, words)
    if S2 is not None and len(S2) == len(Tg): m2 = np.array([(y["t"] - g["t"]) * 1000 for y, g in zip(S2, Tg)])[pin]; res["aligner"] = dict(n=int(pin.sum()), mean=float(m2.mean()), spread=float(m2.std()), miss=float(np.abs(m2).mean()), worst=float(m2[np.argmax(np.abs(m2))]), within15=int((np.abs(m2) <= 15).sum()), sure=al2["sure"])
    hs = []; ws = []
    for k in range(len(Tg) // n1):   # each statement is heard by itself: speech-to-text drops a line that repeats
        a_ = int(max(0, Tg[k * n1]["t"] - .45) * SR); b_ = int(min(len(x) / SR, Tg[(k + 1) * n1 - 1]["end"] + .7) * SR) if k + 1 < len(Tg) // n1 else len(x)
        if k + 1 < len(Tg) // n1: b_ = min(b_, int((Tg[(k + 1) * n1]["t"] - .3) * SR))
        h_, w_ = heard_words(x[a_:b_], info["words"]); hs.append(h_ or ""); ws.append(w_ if w_ is not None else float("nan"))
    res["heard"] = " | ".join(hs); res["words"] = float(np.nanmean(ws)) if ws and not all(np.isnan(ws)) else None
    import parselmouth
    lo, hi = pitch_range(info["reading"].get("hz")); pp = parselmouth.Sound(x.astype("f8"), SR).to_pitch_ac(time_step=.005, pitch_floor=lo, pitch_ceiling=hi); fz = pp.selected_array["frequency"]; tt = pp.xs(); cents = []; move = []
    for i, g in enumerate(Tg):
        t0 = put[i]; b_ = put[i + 1] if i + 1 < len(Tg) and put[i + 1] > t0 else t0 + .3; k = (tt >= t0) & (tt < min(b_, t0 + .25)) & (fz > 0)
        if k.sum() >= 3: lf = 12 * np.log2(fz[k] / midi_hz(g["midi"] + 12 * info.get("octave", 0))); cents.append(100 * float(np.median(lf))); move.append(float(np.percentile(lf, 90) - np.percentile(lf, 10)))
    if cents: res["cents"] = float(np.median(np.abs(cents))); res["move_st"] = float(np.median(move)); res["voiced_syllables"] = len(cents); res["cents_each"] = [round(v) for v in cents]
    v = fz[fz > 0]; res["range_st"] = float(12 * np.log2(np.percentile(v, 95) / np.percentile(v, 5))) if len(v) > 10 else 0.
    if len(v) > 10:   # is the voice on the song's notes? every voiced moment against the key's seven notes, and against the notes this hook was written on
        tonic = steer.tonic(info["key"])[0]; sc7 = [0, 2, 4, 5, 7, 9, 11] if "major" in info["key"].lower() else [0, 2, 3, 5, 7, 8, 10]; m = 69 + 12 * np.log2(v / 440.)
        dk = np.min([np.abs(((m - tonic - s_ + 6) % 12) - 6) for s_ in sc7], 0); used = sorted({g["midi"] + 12 * info.get("octave", 0) for g in Tg}); dn = np.min([np.abs(m - u) for u in used], 0)
        res["in_key"] = float((dk <= .3).mean()); res["on_notes"] = float((dn <= .3).mean()); res["off_cents"] = float(np.median(dn) * 100); res["notes_used"] = [steer.note(u) for u in used]
    json.dump(res, open(f"{ROOT}/sounds/{st}/check.json", "w"), indent=1)
    if not quiet:
        say(f"{st}: {len(Tg)} syllables, dial {info['dial']}, via {info['via']}, reading {info['reading']['id']}")
        say(f"  pinned to the grid: {int(pin.sum())} of {len(Tg)} syllables" + ("" if pin.all() else " (the stressed ones; the others keep the reading's own spacing between them)"))
        if "sharp" in res: r = res["sharp"]; say(f"  timing  our ruler, pinned vowels after a stop or a hiss ({r['n']}): {r['mean']:+.0f} ms from their 16th on average, spread {r['spread']:.0f}, mean miss {r['miss']:.0f}, worst {r['worst']:+.0f}; {r['within15']} of {r['n']} within 15 ms")
        if "soft" in res: r = res["soft"]; say(f"  timing  our ruler, pinned vowels with a gradual start ({r['n']}; it reads these about 10 ms early, spread 25): {r['mean']:+.0f} ms on average, mean miss {r['miss']:.0f}, worst {r['worst']:+.0f}")
        if "aligner" in res: r = res["aligner"]; say(f"  timing  the aligner, run again on the result, pinned vowels: {r['mean']:+.0f} ms on average, mean miss {r['miss']:.0f}, worst {r['worst']:+.0f}; {r['within15']} of {r['n']} within 15 ms (sure {r['sure']:.2f})")
        if "free" in res: r = res["free"]; say(f"  timing  the {r['n']} unpinned vowels fall {r['miss']:.0f} ms from the nearest written 16th on average, worst {r['worst']:+.0f} (not a fault: they are not pinned)")
        if res.get("words") is not None: say(f"  words   {res['words']:.0%} heard, each statement by itself: {res['heard']}")
        if "in_key" in res: say(f"  key     {res['in_key']:.0%} of the voiced moments are within 30 cents of a note of {info['key']} (35% would be by chance), {res['on_notes']:.0%} within 30 cents of the hook's own notes ({' '.join(res['notes_used'])}); the middle distance from them is {res['off_cents']:.0f} cents")
        if cents: say(f"  pitch   {res['cents']:.0f} cents from the written notes in the middle case; inside a syllable the pitch moves {res['move_st']:.1f} semitones (10th to 90th percentile), over the whole hook {res['range_st']:.1f}")
    return res


# ---------------------------------------------------------------- the other way to move pitch and time: the published sound generator (runs in models/own)
def nsf(e, vow, spans, notes, d, lo, hi, uv="true"):
    """The edited clip's spectrogram, re-timed in the vowels, sung by pc-nsf-hifigan on the dialled pitch curve. One pass over the whole clip, no joins."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        sf.write(f"{td}/in.wav", e, SR, subtype="FLOAT"); json.dump(dict(wav=f"{td}/in.wav", out=f"{td}/out.wav", vow=vow, spans=spans, notes=notes, d=d, lo=lo, hi=hi, uv=uv), open(f"{td}/job.json", "w"))
        room(); q = subprocess.run([OWNPY, os.path.abspath(__file__), "_voc", f"{td}/job.json"], capture_output=True, text=True, env={**os.environ, "OWN_DEVICE": "cpu", "OWN_THREADS": "4"})
        if not os.path.exists(f"{td}/out.wav"): raise SystemExit("the sound generator did not answer:\n" + q.stdout[-600:] + q.stderr[-1200:])
        y, _ = sf.read(f"{td}/out.wav", dtype="float32"); info = json.load(open(f"{td}/info.json")) if os.path.exists(f"{td}/info.json") else {}
    return y, info


def _voc(job):
    import own, parselmouth
    j = json.load(open(job)); e, _ = sf.read(j["wav"], dtype="float32"); mel, _ = own.melspec(e); n = len(mel); HOP = own.HOP; lo, hi = j["lo"], j["hi"]
    lp = int(np.ceil(1.5 / lo * SR)); rp = HOP * ((len(e) - 1) // HOP + 1) - len(e) + lp + 1
    f = parselmouth.Sound(np.pad(e.astype("f8"), (lp, rp)), SR).to_pitch_ac(time_step=HOP / SR, pitch_floor=lo, pitch_ceiling=hi).selected_array["frequency"]; f = np.pad(f, (0, max(0, n - len(f))))[:n]; t = np.arange(n) * HOP / SR; v = f > 0; info = {}
    if j["d"] > 0 and j["notes"] and v.sum() > 4:
        nh, cen, off = dial_curve(t[v], f[v], j["spans"], j["notes"], j["d"], [(a, b) for a, b, _ in j["vow"]]); f = f.copy(); f[v] = nh; info = dict(centres=cen, moved_st=[12 * o * min(1., 2 * j["d"]) for o in off])
    k = np.ones(n)   # how much longer each frame's stretch of sound becomes
    for a, b, q in j["vow"]: k[(t >= a) & (t < b)] = q
    to = np.concatenate([[0.], np.cumsum(k)]) * HOP / SR; m = int(to[-1] * SR / HOP); src = np.interp(np.arange(m) * HOP / SR, to[:-1], np.arange(n)); i0 = np.clip(np.floor(src).astype(int), 0, n - 1); i1 = np.clip(i0 + 1, 0, n - 1); w = (src - i0)[:, None]
    M = mel[i0] * (1 - w) + mel[i1] * w; lf = np.where(v, np.log(np.maximum(f, 1.)), 0.); both = v[i0] & v[i1]; near = np.where(w[:, 0] < .5, i0, i1)
    F = np.where(both, np.exp(lf[i0] * (1 - w[:, 0]) + lf[i1] * w[:, 0]), np.where(v[near], f[near], 0.))
    if j.get("uv") == "fill" and (F > 0).any(): i = np.arange(m); F = np.exp(np.interp(i, i[F > 0], np.log(F[F > 0])))
    y = own.vocode(M, F.astype("f4")); sf.write(j["out"], y.astype("f4"), SR, subtype="FLOAT"); json.dump(info, open(os.path.join(os.path.dirname(j["out"]), "info.json"), "w"))


# ---------------------------------------------------------------- what a path costs: measures of a processed sound, read against the same clip untouched
def defects(x, hz=None):
    """Numbers that move when a voice has been handled: how clean the vowels are (harmonics against noise, dB), how uneven one cycle is from the next in time (jitter, %)
    and in size (shimmer, %), the sharpest spike in the highs (click, dB), how fast the highs switch on (dB per 5 ms), loudness flutter 10 to 30 times a second (chatter, dB).
    The last three are tools/ear.py's own formulas; its ranges are for singers, so here every number is read against the same clip before it was touched."""
    import parselmouth; from parselmouth.praat import call
    from scipy.signal import butter, sosfiltfilt, stft
    from scipy.ndimage import median_filter
    lo, hi = pitch_range(hz); m = x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * .1; snd = parselmouth.Sound(m.astype("f8"), SR); r = {}
    h = call(snd, "To Harmonicity (cc)", .01, lo, .1, 1.); hv = h.values[0]; hv = hv[hv > -100]; r["hnr"] = float(np.median(hv)) if len(hv) else float("nan")
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", lo, hi); r["jitter"] = 100 * float(call(pp, "Get jitter (local)", 0, 0, 1 / hi / 1.3, 1 / lo * 1.3, 1.3)); r["shimmer"] = 100 * float(call([snd, pp], "Get shimmer (local)", 0, 0, 1 / hi / 1.3, 1 / lo * 1.3, 1.3, 1.6))
    except Exception: r["jitter"] = r["shimmer"] = float("nan")
    H = 220; e = np.abs(sosfiltfilt(butter(4, 5000, "high", fs=SR, output="sos"), m)); e = e[: len(e) // 44 * 44].reshape(-1, 44).mean(1); r["click"] = float(20 * np.log10(np.percentile(e / (median_filter(e, 21) + 1e-5 * e.max()), 99.9)))
    f, _, Z = stft(m, SR, "hann", 2048, 2048 - H, boundary="zeros", padded=False); P = np.abs(Z) ** 2; L = 10 * np.log10(np.maximum(P[(f >= 70) & (f < 16000)].sum(0), 1e-12)); top = np.percentile(L, 95)
    fs, _, Z = stft(m, SR, "hann", 512, 512 - H, boundary="zeros", padded=False); Ps = np.abs(Z) ** 2; Lh = np.maximum(10 * np.log10(np.maximum(Ps[fs >= 5000].sum(0), 1e-12)), top - 55); d = np.diff(Lh); r["hiss_jump"] = float(np.percentile(d[Lh[1:] > np.percentile(Lh, 97) - 15], 99))
    n = len(L); Lc = np.maximum(L, top - 45); F = np.abs(np.fft.rfft((Lc - Lc.mean()) * np.hanning(n))) ** 2; ff = np.fft.rfftfreq(n, H / SR); r["chatter"] = float(10 * np.log10(F[(ff >= 10) & (ff < 30)].sum() / F[(ff >= 1) & (ff < 10)].sum()))
    return r


def scale(name, words, reading=None, bpm=128., key="A minor", dials=(0, .5, 1.), vias=("psola", "nsf"), notes="spoken", keep=None):
    """The dial from 0 to 1 on one reading, by both ways, with what each step costs. The first row is the reading as it was spoken."""
    R = readings(name); r = next((q for q in R if q["id"] == reading), None) or R[0]; x, _ = sf.read(f"{HOME}/{name}/{r['id']}.wav", dtype="float32"); d0 = defects(x, r["hz"]); rows = [("as spoken", "", d0, None)]
    say(f"{name} / {r['id']} ({r['style']}): the dial by both ways. Every number is to be read against the first row.")
    say(f"  {'':22s} {'clean dB':>8s} {'jitter %':>8s} {'shimmer %':>9s} {'click dB':>8s} {'highs on':>8s} {'chatter':>8s} {'cents off':>9s} {'moves st':>8s} {'words':>6s} {'sharp vowels ms':>16s}")
    line = lambda nm, d, c: say(f"  {nm:22s} {d['hnr']:8.1f} {d['jitter']:8.2f} {d['shimmer']:9.2f} {d['click']:8.1f} {d['hiss_jump']:8.1f} {d['chatter']:8.1f} " + (f"{c['cents']:9.0f} {c['move_st']:8.1f} {c['words']:6.0%} {c['sharp']['miss']:8.0f} (worst {c['sharp']['worst']:+.0f})" if c else ""))
    line("as spoken", d0, None); out = []
    for via in vias:
        for d in dials:
            st = f"{keep or 'chant_scale'}_{via}_{int(round(d * 100)):03d}"; m = make(name, words, bpm, key, d, r["id"], via, out=st, notes=notes, quiet=True); c = check(st, quiet=True); y, _ = sf.read(m["wav"], dtype="float32"); y = y[:, 0]
            k = np.flatnonzero(np.abs(y) > 1e-4); dd = defects(y[k[0]:k[-1]], r["hz"]); line(f"{via} dial {d:g}", dd, c); out.append(dict(via=via, dial=d, set=st, defects=dd, check=c))
    json.dump(dict(name=name, reading=r["id"], spoken=d0, rows=out), open(f"{HOME}/{name}/scale-{r['id']}.json", "w"), indent=1); return out


def take(name, path, words=None, who="a recording of a real person"):
    """A real recording as a reading (for controls, or to put a recorded line on the grid): cast/_chant/NAME/real-0.wav. The words are heard by speech-to-text when not given."""
    import parselmouth; from scipy.signal import resample_poly
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1)
    if sr != SR: g = math.gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype("f4")
    got, _ = heard_words(x, words or ""); words = clean_words(words or got or ""); f = parselmouth.Sound(x.astype("f8"), SR).to_pitch_ac(time_step=.01, pitch_floor=60, pitch_ceiling=600).selected_array["frequency"]; v = f[f > 0]
    import steer
    hz = float(np.median(v)) if len(v) else None; d = f"{HOME}/{name}"; os.makedirs(d, exist_ok=True); rows = [q for q in (json.load(open(f"{d}/readings.json")) if os.path.exists(f"{d}/readings.json") else []) if q["id"] != "real-0"]
    sf.write(f"{d}/real-0.wav", x, SR, subtype="PCM_24"); r = dict(id="real-0", who=who, style="real", told=None, text=words, words=words, seed=None, heard=got, lost=0., seconds=round(len(x) / SR, 2), syl_per_s=round(syllable_count(words) / (len(x) / SR), 2), hz=hz,
        median=steer.note(69 + 12 * math.log2(hz / 440)) if hz else None, low=steer.note(69 + 12 * math.log2(np.percentile(v, 5) / 440)) if hz else None, high=steer.note(69 + 12 * math.log2(np.percentile(v, 95) / 440)) if hz else None, on=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(rows + [r], open(f"{d}/readings.json", "w"), indent=1); say(f"  real-0  {r['seconds']} s, {r['syl_per_s']} syl/s, speaks around {r['median']}; words: {words}"); return r


# ---------------------------------------------------------------- does a description steer the accent? cues a speech recogniser can hear (runs in models/corpus)
PROBE = "i can't park the car over there this water is very hot it is better than last night"
PROBE_TEXT = "I can't park the car over there. This water is very hot, it is better than last night."
# Cues read from the sound itself (resonances and voicing, by Praat), not from a recogniser: a recogniser taught on dictionary labels answers with the dictionary's sound
# whatever was said (tried: its odds were the same -9 to -10 for every accent). Word numbers count from 0 in PROBE.
CUES = dict(
    r_colour=("how far the third resonance dips at the end of park, car, there, over, water, better, against the speaker's usual: an r pulls it down. American about 0.65 to 0.8, England and Nigeria (no r) 0.9 to 1", "ratio"),
    t_gap=("ms without voice inside the t of water and better: American (a flap) near 0, English or Nigerian t 40 to 100", "ms"),
    broad_a=("can't and last: second minus first resonance (Hz). The American a about 1000 and over, the long ah of southern England about 500", "Hz"),
    hot=("hot: second minus first resonance (Hz). American ah about 450 to 600, the rounded o of England lower, about 300 to 400", "Hz"),
    i_as_ee=("this, is, it: second resonance against the same speaker's ee in very. English speakers about 0.8 to 0.9; a Spanish accent says ee, near 1", "ratio"),
    z_voice=("share of the z of is, twice, that is voiced: English about 0.5 to 1, a Spanish accent (s for z) near 0", "share"),
    d_for_th=("the, there, this, than: how sudden the start is, dB in 10 ms. A soft th under about 6, a d (street London, Nigerian, Spanish accent) over about 10", "dB"))


def accent_of(wav, hz=None):
    """The cues of one reading of the test sentence, or None when its sounds could not be placed."""
    import parselmouth
    r = aligned(wav, PROBE); x, _ = sf.read(wav, dtype="float32"); snd = parselmouth.Sound(x.astype("f8"), SR); seg = {}
    for ph, a, b, w in zip(r["ph"], r["starts"], r["ends"], r["word"]): seg.setdefault((w, ph), (a, b))
    fm = snd.to_formant_burg(time_step=.005, max_number_of_formants=5, maximum_formant=5500 if (hz or 0) > 165 else 5000); lo, hi = pitch_range(hz); pit = snd.to_pitch_ac(time_step=.005, pitch_floor=lo, pitch_ceiling=hi); pf = pit.selected_array["frequency"]; pt = pit.xs()
    F = lambda k, a, b: np.array([fm.get_value_at_time(k, t) for t in np.arange(a, b, .005)]); med = lambda v: float(np.nanmedian(v)) if len(v) and np.isfinite(v).any() else None
    def mid(w, ph, k):   # a resonance over the middle half of a sound
        if (w, ph) not in seg: return None
        a, b = seg[(w, ph)]; return med(F(k, a + (b - a) * .25, b - (b - a) * .25))
    V = [(a, b) for (w, ph), (a, b) in seg.items() if ph in VOWS]; usual3 = med(np.concatenate([F(3, a + (b - a) * .25, b - (b - a) * .25) for a, b in V])) if V else None; out = {}
    v = []
    for w, ph in ((2, "R"), (4, "R"), (6, "R"), (5, "ER"), (8, "ER"), (14, "ER")):   # the lowest the third resonance gets in the r, or in the last half of an r-coloured vowel
        if (w, ph) in seg and usual3:
            a, b = seg[(w, ph)]; a = a if ph == "R" else a + (b - a) * .4; f3 = F(3, a - (.03 if ph == "R" else 0), b); f3 = f3[np.isfinite(f3)]
            if len(f3): v.append(float(np.percentile(f3, 20)) / usual3)
    out["r_colour"] = float(np.mean(v)) if v else None; v = []
    for w in (8, 14):
        if (w, "T") in seg: a, b = seg[(w, "T")]; k = (pt >= a - .02) & (pt < b + .02); v.append(float((pf[k] == 0).sum() * 5.))
    out["t_gap"] = float(np.mean(v)) if v else None
    d = [mid(w, "AE", 2) - mid(w, "AE", 1) for w in (1, 16) if mid(w, "AE", 1) and mid(w, "AE", 2)]; out["broad_a"] = float(np.mean(d)) if d else None
    out["hot"] = (mid(11, "AA", 2) - mid(11, "AA", 1)) if mid(11, "AA", 1) and mid(11, "AA", 2) else None
    ee = mid(10, "IY", 2); d = [mid(w, "IH", 2) / ee for w in (7, 9, 12, 13) if ee and mid(w, "IH", 2)]; out["i_as_ee"] = float(np.mean(d)) if d else None; v = []
    for w in (9, 13):
        if (w, "Z") in seg: a, b = seg[(w, "Z")]; k = (pt >= a) & (pt < b); v.append(float((pf[k] > 0).mean()) if k.any() else 0.)
    out["z_voice"] = float(np.mean(v)) if v else None; L, dt = level(x); v = []
    for w in (3, 6, 7, 15):
        if (w, "DH") in seg: a, b = seg[(w, "DH")]; i, j = max(5, int((a - .01) / dt)), int((b + .02) / dt); v.append(float(max(L[k] - L[k - 5] for k in range(i, min(j, len(L))))) if j > i else 0.)
    out["d_for_th"] = float(np.mean(v)) if v else None; out["sure"] = r["sure"]; return out


def accent(names):
    """Does a description steer the accent? Each voice's readings of the test sentence (chant.py read NAME "who" "PROBE words" styles=plain text="...") scored on cues measured
    in the sound. It says whether the description moved the pronunciation the way that accent would, not whether a person would call it that accent."""
    say(f"{'voice':10s} {'takes':>5s} " + " ".join(f"{c:>11s}" for c in CUES) + "   who"); res = {}
    for n in names:
        R = [r for r in readings(n) if clean_words(r["words"]) == PROBE and r["lost"] <= .2]; rows = [accent_of(f"{HOME}/{n}/{r['id']}.wav", r["hz"]) for r in R]; m = {c: [x[c] for x in rows if x and x.get(c) is not None] for c in CUES}
        res[n] = dict(who=R[0]["who"] if R else "", takes=len(R), **{c: (float(np.mean(v)), float(np.std(v))) if v else None for c, v in m.items()})
        fmt = lambda c, v: (f"{np.mean(v):6.2f}±{np.std(v):4.2f}" if CUES[c][1] in ("ratio", "share") else f"{np.mean(v):6.0f}±{np.std(v):4.0f}") if v else "          -"
        say(f"{n:10s} {len(R):5d} " + " ".join(fmt(c, v) for c, v in m.items()) + f"   {R[0]['who'][:64] if R else ''}")
    for c, (what, _) in CUES.items(): say(f"  {c}: {what}")
    json.dump(res, open(f"{HOME}/accent.json", "w"), indent=1); return res


# ---------------------------------------------------------------- the other speech model, OmniVoice (runs in models/omnivoice): a voice from a short list of attributes
def _omni(job):
    import torch; from omnivoice import OmniVoice; from scipy.signal import resample_poly
    j = json.load(open(job)); torch.set_num_threads(4); dev = "mps" if torch.backends.mps.is_available() else "cpu"; t0 = time.time()
    m = OmniVoice.from_pretrained(j["weights"], device_map=dev, dtype=torch.float16 if dev == "mps" else torch.float32); say(f"  the speech model loaded in {time.time() - t0:.0f} s ({dev})")
    for it in j["items"]:
        torch.manual_seed(it["seed"]); np.random.seed(it["seed"]); kw = dict(text=it["text"], instruct=it["instruct"]); t0 = time.time()
        if it.get("seconds"): kw["duration"] = float(it["seconds"])
        elif it.get("speed"): kw["speed"] = float(it["speed"])
        try: a = np.asarray(m.generate(**kw)[0], "f8").reshape(-1)
        except Exception as e: say(f"  {it['id']}: nothing came out ({type(e).__name__}: {str(e)[:200]})"); continue
        x = resample_poly(a, 147, 80); x = x / max(1e-9, float(np.abs(x).max())) * .7; z = np.zeros(int(.16 * SR)); sf.write(it["out"], np.concatenate([z, x, z]).astype("f4"), SR, subtype="PCM_24")
        say(f"  {it['id']}: {len(x) / SR:.1f} s of speech in {time.time() - t0:.1f} s")


def omni(name, instruct, words, n=3, rep=1, seconds=None, seed=0, text=None, speed=None):
    """Readings by OmniVoice. instruct is a list of its attributes, not a sentence: male|female, child|teenager|young adult|middle-aged|elderly, very low|low|moderate|high|very high
    pitch, whisper, and one accent of american, british, australian, canadian, indian, chinese, korean, japanese, portuguese, russian (no Spanish, no Nigerian, no London).
    seconds sets the exact length of what is said (all `rep` statements together), so a line can be asked to fill its bars."""
    import tempfile, parselmouth, steer
    d = f"{HOME}/{name}"; os.makedirs(d, exist_ok=True); rows = json.load(open(f"{d}/readings.json")) if os.path.exists(f"{d}/readings.json") else []; line = words.rstrip(".!?")
    tx = text or (", ".join([line[0].upper() + line[1:]] + [line] * (rep - 1)) + "."); items = []
    for i in range(n): sd = seed * 100 + i; rid = f"omni-{sd}" + (f"x{rep}" if rep > 1 else ""); items.append(dict(id=rid, seed=sd, text=tx, instruct=instruct, seconds=seconds, speed=speed, out=f"{d}/{rid}" + (".full.wav" if rep > 1 else ".wav")))
    for it in items:
        if os.path.exists(it["out"]): os.remove(it["out"])
    with tempfile.TemporaryDirectory() as td:
        json.dump(dict(weights=OMNIW, items=items), open(f"{td}/job.json", "w")); room(); subprocess.run([OMNIPY, os.path.abspath(__file__), "_omni", f"{td}/job.json"])
    for it in items:
        if not os.path.exists(it["out"]): continue
        x, _ = sf.read(it["out"], dtype="float32"); got, share = heard_words(x, " ".join([clean_words(words)] * rep)); fz = parselmouth.Sound(x.astype("f8"), SR).to_pitch_ac(time_step=.01, pitch_floor=60, pitch_ceiling=600).selected_array["frequency"]; v = fz[fz > 0]
        nt = lambda h: steer.note(69 + 12 * math.log2(h / 440)); sec = len(x) / SR - .32
        r = dict(id=it["id"], who=instruct, style="omni", told=instruct, text=tx, words=words, seed=it["seed"], rep=rep, engine="omnivoice", asked_seconds=seconds, heard=got or "", lost=round(1 - (share or 0.), 2), seconds=round(sec, 2), syl_per_s=round(syllable_count(words) * rep / max(.2, sec), 2),
                 hz=float(np.median(v)) if len(v) > 5 else None, median=nt(np.median(v)) if len(v) > 5 else None, low=nt(np.percentile(v, 5)) if len(v) > 5 else None, high=nt(np.percentile(v, 95)) if len(v) > 5 else None, on=time.strftime("%Y-%m-%d %H:%M"))
        rows = [q for q in rows if q["id"] != r["id"]] + [r]; say(f"  {r['id']:16s} {sec:4.1f} s  {r['syl_per_s']:4.1f} syl/s  pitch {r['median']} ({r['low']}-{r['high']})  words lost {r['lost']:.0%}  heard: {got}")
    json.dump(rows, open(f"{d}/readings.json", "w"), indent=1, ensure_ascii=False)
    if rep > 1: cut_middle(name)
    return rows


# ---------------------------------------------------------------- one command: words, a described voice and a song in, a guide hook placed in the song out
def hook(name, who, words, song, styles=("bored", "shout", "chant"), n=3, dial=.9, notes="key", chain="lead", repeat=4, level=-9., write=None, low=None, more=False, reading=None):
    """Readings are made once and kept (cast/_chant/NAME): a second run with another dial, notes or song starts from them and takes seconds. `more` adds new readings (new speakers)."""
    t0 = time.time(); song = song if os.path.exists(song) else f"{ROOT}/starters/{song}.song"; have = os.path.exists(f"{HOME}/{name}/readings.json")
    if more or not have:
        sd = int(time.time()) % 9000 if more else 3
        if re.match(r"^\s*(male|female)\b", who.lower()) and os.path.exists(OMNIPY): omni(name, who, words, n=2 * n, rep=3, seed=sd)   # a list of attributes: the second speech model
        else: subprocess.run([CASTPY, os.path.abspath(__file__), "read", name, who, words, f"styles={','.join(styles)}", f"n={n}", "rep=3", f"seed={sd}"])
        say(f"  readings made in {time.time() - t0:.0f} s (kept: the next run starts from them)")
    t1 = time.time(); m = make(name, words, dial=dial, notes=notes, repeat=repeat, song=song, chain=chain, low=low, reading=reading); say(f"  on the beat and on the notes in {time.time() - t1:.0f} s"); t1 = time.time()
    c = check(m["set"]); say(f"  checked in {time.time() - t1:.0f} s"); t1 = time.time(); wr = write or f"{m['set']}_{slug(os.path.splitext(os.path.basename(song))[0])}"
    q = subprocess.run([PY, f"{TOOLS}/steer.py", "place", m["score"], song, "--write", wr, "--short", "--level", str(level)], capture_output=True, text=True, cwd=ROOT)
    for l in (q.stdout + q.stderr).splitlines():
        if l.strip() and "Warn" not in l and "pkg_res" not in l and "in the song '" not in l and not l.strip().startswith("voice "): say("  " + l.strip()[:300])   # steer's timing lines are for sung vowels: on speech its ruler is off by up to 130 ms, and weak syllables here are not pinned
    say(f"hook    build/{wr}/mix.wav (in the song, {time.time() - t1:.0f} s) and {os.path.relpath(m['wav'], ROOT)} (alone); {time.time() - t0:.0f} s in all. A guide vocal: the listener rated this kind of voice 2 to 3 of 5, so it marks where a hook goes and is replaced before a track is finished.")
    return dict(mix=f"{ROOT}/build/{wr}/mix.wav", **m, check=c)


def opts(a):
    pos = []; o = {}; i = 0
    while i < len(a):
        if a[i].startswith("--"):
            if i + 1 < len(a) and not a[i + 1].startswith("--"): o[a[i][2:]] = a[i + 1]; i += 2
            else: o[a[i][2:]] = True; i += 1
        elif re.match(r"^[a-z]+=", a[i]) and len(pos) >= 1: k, v = a[i].split("=", 1); o[k] = v; i += 1
        else: pos.append(a[i]); i += 1
    return pos, o


def main(a):
    if not a: print(__doc__); return
    c = a[0]; pos, o = opts(a[1:])
    if c == "_voc": _voc(pos[0])
    elif c == "accent" and pos: accent(pos)
    elif c == "read" and len(pos) >= 3: read(pos[0], pos[1], pos[2], tuple((o.get("styles") or "hype,cool,chant").split(",")), int(o.get("n", 3)), int(o.get("seed", 0)), float(o.get("heat", .9)), o.get("text"), int(o.get("rep", 1)))
    elif c == "_cut" and pos: cut_middle(pos[0])
    elif c == "_omni" and pos: _omni(pos[0])
    elif c == "omni" and len(pos) >= 3: omni(pos[0], pos[1], pos[2], int(o.get("n", 3)), int(o.get("rep", 1)), float(o["seconds"]) if o.get("seconds") else None, int(o.get("seed", 0)), o.get("text"), float(o["speed"]) if o.get("speed") else None)
    elif c == "hook" and len(pos) >= 3 and o.get("song"):
        hook(pos[0], pos[1], pos[2], o["song"], tuple((o.get("styles") or "bored,shout,chant").split(",")), int(o.get("n", 3)), float(o.get("dial", .9)), o.get("notes", "key"), o.get("chain", "lead"), int(o.get("repeat", 4)), float(o.get("level", -9)), o.get("write"),
             [float(v) for v in o["hz"].split("-")] if o.get("hz") else None, bool(o.get("more")), o.get("reading"))
    elif c == "readings" and pos:
        for r in readings(pos[0]): say(f"  {r['id']:16s} {r['seconds']:4.1f} s  {r['syl_per_s']:4.1f} syl/s  pitch {r['median']} ({r['low']}-{r['high']})  words lost {r['lost']:.0%}  heard: {r['heard']}")
    elif c == "make" and len(pos) >= 2:
        make(pos[0], pos[1], float(o.get("bpm", 128)), o.get("key", "A minor"), (lambda v: v[0] if len(v) == 1 else v)([float(k) for k in str(o.get("dial", 0)).split(",")]), o.get("reading"), o.get("via", "psola"), o.get("line", "line"), o.get("out"), o.get("rhythm", "spoken"), o.get("notes"), int(o.get("repeat", 2)), o.get("who"),
             steps=[int(k) for k in o["steps"].replace(",", " ").split()] if o.get("steps") else None, tight=o.get("tight", "stress"), song=(o["song"] if os.path.exists(o["song"]) else f"{ROOT}/starters/{o['song']}.song") if o.get("song") else None, chain=o.get("chain"),
             low=[float(v) for v in o["hz"].split("-")] if o.get("hz") else None)
    elif c == "gang" and len(pos) >= 3: gang(pos[0], pos[1:], o.get("whisper"), float(o.get("level", -3)), float(o.get("spread", .7)), o.get("chain"))
    elif c == "take" and len(pos) >= 2: take(pos[0], pos[1], pos[2] if len(pos) > 2 else None)
    elif c == "check" and pos: check(pos[0], o.get("line", "line"))
    elif c == "scale" and len(pos) >= 2: scale(pos[0], pos[1], o.get("reading"), float(o.get("bpm", 128)), o.get("key", "A minor"), notes=o.get("notes", "spoken"), keep=o.get("keep"), dials=[float(k) for k in o.get("dials", "0,0.5,1").split(",")])
    else: print(__doc__)


if __name__ == "__main__": main(sys.argv[1:])
