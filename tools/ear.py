"""The ear: listens to a sung voice for the things a person hears at once, scratchy highs and a mechanical delivery, and says so in plain words.
ear.py check FILE.wav [...] | compare A.wav B.wav | learn [SYNTH.wav ...]
ear.py gate FILE.wav [--song SONG.song --line NAME] [--kind sung|spoken] [--json] [--words] | prove | uncovered
Every measure is judged against the range real, dry, professional singers cover (38 recordings, measured once with `learn`; only the numbers are kept here).
A real take of 12 s or more scores 90 to 100 (a 6 s one now and then 80); a built voice under 85 will be heard as built.
The score has been wrong about the listener's ear, so nothing is decided by it. What decides is `gate`: one check for every fault he has named, each proven on the takes he rated."""
import glob, hashlib, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ================================================================ the gate, first part: what needs no listening
# Every fault the listener has named in a voice is a row here, and `gate` runs the rows on every line before he hears it. What a row is worth is measured, not believed: `prove`
# runs every check over every take he has rated on this computer, and `uncovered` lists the notes no row answers (a new comment that needs a check). The ratings, his notes and the
# audio stay on this computer; this file keeps general words and numbers only. This part comes before the heavy libraries so that a file whose result is kept is answered at once.
GATEV = "5"  # raise it when a measure or a limit changes: every kept result is then made again
KEEP = f"{ROOT}/build/gate"; RATINGS = f"{ROOT}/auditions/ratings.json"; EVIDENCE = f"{KEEP}/evidence.json"
LEAD = 4  # beats of silence a sung file has before its beat 0 (as tools/steer.py writes it)
PRAISE = r"well timed|good|great|awesome|cool|better|nice|love|perfect|fixable"
MIXED = r"in (a|the) [\w ]*(beat|drop)|click on every beat"  # a take whose title says this was rated inside a track: its file is no voice alone
ALSO = dict(triton="english man", apollo="baritone", nishiren="contralto", liee="husky alto")  # how a take's title names a singer voice when it does not use its name
USAGE = "ear.py check FILE.wav [...] | compare A.wav B.wav | learn [SYNTH.wav ...] | gate FILE.wav [--song SONG.song --line NAME] [--kind sung|spoken] [--json] [--words] | prove | uncovered"


def _row(id, name, words=None, n=None, side=">", lim=None, src="", proof="unproven", say="", do="", kinds=("sung", "spoken"), of=None, loose=False, rule=False, dry=False, why=""):
    return dict(id=id, name=name, words=words, n=n, side=side, lim=lim, src=src, proof=proof, say=say, do=do, kinds=kinds, of=of or id, loose=loose, rule=rule, dry=dry, why=why)


# One row for each check. name: what a listener calls the fault. words: what in a note means it (general words, never a sentence of his). n: the number it reads (see numbers).
# side and lim: the number fails beyond this limit. src: where the limit comes from. proof: what `prove` found on the rated takes (proven: a failure stops the line, exit 1;
# partly: it prints a `!` and does not stop the line; unproven: its number is a note, nothing more). say: the `!` line. do: what to try. kinds: sung, spoken or both.
# of: the fault a second check belongs to. loose: only for a file given without its song line. rule: a rule, not a tuned number. dry: only for one voice with nothing added (the
# vocal chain's room and levelling change the number, so it is read before the chain). why: for a row that has no number, or one for only part of the fault, what guards the rest.
FAULTS = [
    _row("key", "wrong key", r"\bkey\b|out of tune|mismatch|sour|pitchy", n="clash", lim=0, rule=True, kinds=("sung",), proof="proven", src="a rule, not a tuned number: no sung note a semitone or a tritone from what the track plays under it, held notes on the notes the key leans on",
         do="other notes: change them in the song, or let `tools/steer.py check SONG.song --fix` do it. Singing the same notes again changes nothing"),
    _row("key_notes", "wrong key", of="key", proof="unproven", n="far_share", lim=0, kinds=("sung",), src="any long note, sung through for 0.55 s or more; his 4s and 5s with a known score have none that far off, and no take he called off key has a long note that is", say="{far_says}", do="another performance (seed=N on the line), or change the note the singer leans away from, or the ones around it"),
    _row("bleed", "music or another voice in the file", r"in the background|background (sound|song|music|noise|voice)|bleed|isolat", proof="partly", n="low", lim=-16, src="real singers: -18 at most", say="there is music under the voice: the sound below 60 Hz is {v:.0f} dB of it",
         do="use the voice alone: a line the studio sang, or a cleaner separation"),
    _row("bleed_wide", "music or another voice in the file", of="bleed", proof="proven", n="sep", lim=.03, loose=True, src="one dry voice: 0", say="left and right differ by {v:.2f} of the sound, so this is not one dry voice: other sound is left in it",
         do="use the voice alone: a line the studio sang, or a cleaner separation"),
    _row("choppy", "choppy", r"chopp|fading in and out|cuts? (in and )?out|drop(s|ping)? out", proof="proven", n="dip6", lim=1.2, kinds=("sung",), dry=True, src="real singers: 97 in 100 under 1.2; his sung 4s and 5s: 1.15 at most", say="the level drops {dip_where}; {v:.1f} drops of 6 dB or more in each second of singing",
         do="another seed; if it came with the re-recording, keep the singer's own voice (no re-recording)"),
    _row("jumpy", "spiky and jumpy", r"spik|jump", proof="partly", n="hiss_jump", lim=12.4, src="real singers: 97 in 100 under 12.4", say="the highs jump {v:.0f} dB in 5 ms", do="another seed; never the assembled singer"),
    _row("static", "static", r"static|scratch|hiss|fizz|crackl|nois[ye]", n="rasp", lim=8.3, src="his 4s and 5s: 8.3 at most; real singers: 6.4", say="the highs crackle {v:.1f} dB during the vowels", do="chain on (its de-esser); no re-recording; another seed"),
    _row("cracking", "cracking", r"crack|voice breaks?", proof="partly", n="over_range", lim=1, rule=True, kinds=("sung",), src="a rule: a re-recording stays inside the notes the real singer sings in the clip, a semitone either way", say="{range_says}",
         do="lower in the range: write the line inside the singer's notes, or leave the re-recording out (the singer's own voice)"),
    _row("crack_pitch", "cracking", of="cracking", proof="partly", n="glide", lim=52, kinds=("sung",), src="his 4s and 5s: 51 at most", say="the pitch breaks: it moves {v:.0f} semitones a second inside a note", do="another seed; lower in the range; no re-recording"),
    _row("autotune", "autotuned or pitch too flat", r"auto-?tun|pitch[- ]correct|too flat|flat pitch", proof="proven", n="still", lim=.475, kinds=("sung",), src="his 4s and 5s: 47% at most", say="{v:.0%} of the singing holds its pitch inside a fifth of a semitone, as a hard pitch correction does",
         do="the singer's own pitch style (take `expr` off the line), and a line with a contour: fewer repeats of one note"),
    _row("shaky", "shaky", r"shak|wobbl|trembl|waver|quiver", n="vib_even", lim=1.7, kinds=("sung",), src="his 4s and 5s: 1.7 at most; real singers: 1.1", say="the vibrato is uneven ({v:.2f})", do="`vib` down; another seed"),
    _row("endings", "too soft, word endings missing", r"consonant|ends? of (the )?words|word endings|too soft|mumbl|slurr", proof="proven", n="roll99", side="<", lim=2700, src="his 4s and 5s: never under 2700", say="99% of the sound lies under {v:.0f} Hz, so the ends of words (t, s, k) are not there",
         do="chain on (its tone and air); another voice; never the studio's own model"),
    _row("high", "too high or childlike", r"child|high[- ]pitch|too high|spee?n?d(ed)? up|chipmunk|squeak|shrill", n="high", lim=76.2, kinds=("sung",), src="his 4s and 5s: E5 at most", say="the top of the line is around {top_note}", do="lower in the range: write the line a third to an octave down, or move it with `key=`"),
    _row("deep", "too deep", r"too deep|too low(?! for the track)", why="too deep for whom: the file does not say who was meant to be singing"),
    _row("dull", "duller or quieter than the track", r"lower quality|mudd|dull|muffl|too quiet|volume is too low|too low for the track|drowned|buried", n="top8", side="<", lim=-37, src="his 4s and 5s, heard alone: -37 at least; released lead vocals in a track: -17 to -19", say="only {v:.0f} dB of the voice lies above 8 kHz",
         do="chain on (its tone and air); `level` up on the track"),
    _row("echo", "echoey", r"echo|reverb|roomy|far away|distant", n="tail", side="<", lim=11, src="his 4s and 5s: 11 at least", say="the sound rings on: it is only {v:.0f} dB down 0.2 s after a phrase ends", do="chain with space=off; `rev` and `dly` down on the track"),
    _row("peaking", "peaking", r"peak|clip|distort|too loud", n="clip", lim=1, src="his 4s and 5s: 1 at most", say="{v:.0f} moments are stuck at full level", do="`level` down; chain on"),
    _row("skipping", "skipping", r"skip|glitch|stutter", n="holes", lim=.73, src="his 4s and 5s: 0.73 at most", say="{v:.1f} holes a second (drops of 9 dB shorter than 40 ms)", do="another seed; no re-recording"),
    _row("beat", "off the beat", r"unnatural timing|off[- ]?beat|off the beat|out of time|too late|too early|rushed|dragging", why="where the vowels start against the beat is measured when a line is sung (tools/steer.py prints it), not here: a number read from the file alone was 176 ms out on a line that was in time"),
    _row("words", "words lost", r"can'?t understand|words? (are |get )?(lost|drowned)|lyrics|unintelligible|garbled|gibberish", n="words", side="<", lim=.72, src="the studio's bar for words", say="only {v:.0%} of the words come back from the speech recogniser",
         do="lower in the range (under A4 for a woman); another seed"),
    _row("held", "flat held notes", r"monoton|held notes?|holds? (the )?notes?|note hold|drone|lifeless", proof="partly", n="frozen", side="<", lim=2.27, kinds=("sung",), src="real singers: 97 in 100 at 2.3 or more", say="the tone moves only {v:.1f} dB inside held notes", do="`life` and `vib` up; shorter held notes"),
    _row("spoken", "spoken, not sung", r"didn'?t sing|not (sang|sung|singing)|spoken|speaking|talking", proof="proven", n="on_notes", side="<", lim=.39, kinds=("sung",), src="his 4s and 5s: 40% at least; real singers: 55%", say="only {v:.0%} of the voice holds a note", do="have the singing engine sing it: a spoken voice is not a sung line"),
    _row("robotic", "robotic", r"robot|\bai\b|generated|tiktok|machine|synthetic|unnatural|fake|vocoder|computer", proof="partly", n="still", lim=.475, kinds=("sung",), src="his 4s and 5s: 47% at most",
         say="{v:.0%} of the singing holds its pitch inside a fifth of a semitone, as a hard pitch correction does", do="the singer's own pitch style (take `expr` off the line), and a line with a contour: fewer repeats of one note",
         why="only one part of it has a number (pitch held too still). For the rest the guard is who sang: only a voice and a re-recording singer he rated 4 or more"),
    _row("nasal", "nasal", r"nasal|nose", why="one take, and no number that means nasal singles it out; guarded by who sang"),
    _row("accent", "wrong accent", r"accent|not [\w ]+ at all|foreign|pronounc|\bis s?he (a |an )?\w+", why="an accent needs a listener; guarded by who sang"),
    _row("same", "sounds the same as another", r"sounds the same|same style|converg|alike|identical|no difference", why="a remark about two takes, not a fault of one file"),
    _row("vague", "disliked, no fault named", r"^eh\W*$|\bass\b|awful|terrible|trash|garbage|sucks", why="nothing is named, so nothing can be measured; guarded by who sang"),
    _row("praise", "praise", PRAISE, why="not a fault"),
]
ROW = {r["id"]: r for r in FAULTS}


def named(note):
    """The faults a note names: ids of the first row of each. Praise is taken out first, so 'well timed' is not read as a timing fault; a note of praise alone is 'praise'."""
    t = note.lower().strip(); bare = re.sub(PRAISE, " ", t); out = [r["id"] for r in FAULTS if r["words"] and r["id"] != "praise" and re.search(r["words"], bare)]
    return out or (["praise"] if re.search(PRAISE, t) else [])


def midi(n):
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d+)", n); return 12 * (int(m.group(3)) + 1) + dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)[m.group(1).upper()] + (m.group(2) == "#") - (m.group(2) == "b") if m else None


def notename(m):
    m = int(round(m)); return "C C# D D# E F F# G G# A A# B".split()[m % 12] + str(m // 12 - 1)


def line_of(song, name):
    """What a check needs from a song about one line: tempo, key, swing, groove, the line's settings and, for a sung one, its notes as (word, beat, beats, midi, first of a phrase)
    and, beside each note in `syl`, (the word as written, which of its syllables, of how many, which note of that syllable, which phrase, which word of the line). None when the song has no such line."""
    S = dict(bpm=128., key="A minor", swing=50., groove=[0.] * 16, text="", set={}, notes=[], words=[], syl=[])
    for raw in open(song):
        l = re.sub(r"(^|\s)#.*", "", raw).strip(); w = l.split()
        if not w: continue
        if w[0] in ("bpm", "swing") and len(w) > 1: S[w[0]] = float(w[1])
        elif w[0] == "key": S["key"] = " ".join(w[1:])
        elif w[0] == "groove": S["groove"] = ([float(x) for x in w[1:] if x != "|"] + [0.] * 16)[:16]
        elif w[0] in ("sing", "chant", "voice") and len(w) > 1 and w[1] == name:
            head, _, body = l.partition("|"); S["text"] = l; S["set"] = dict(a.split("=", 1) for a in head.split()[2:] if "=" in a); beat = 0.; first = True; ph = 0
            for tok in body.split() if w[0] == "sing" else []:
                if tok.startswith("@"): beat = float(tok[1:]); first = True; ph += 1; continue
                p = tok.split(":")
                if p[0] == "_" and len(p) > 1: beat += float(p[1]); continue
                if len(p) < 3: continue
                S["words"].append(p[0].replace("/", ""))
                for k, (nt, bt) in enumerate(zip(p[1].split("/"), p[2].split("/"))):
                    for j, (n1, b1) in enumerate(zip(nt.split("~"), bt.split("~"))): S["notes"].append((p[0].replace("/", ""), beat, float(b1), midi(n1), first)); S["syl"].append((p[0], k, p[1].count("/") + 1, j, ph, len(S["words"]))); beat += float(b1); first = False
    return S if S["text"] or name is None else None


def steptime(p, bpm, swing, groove):
    """Seconds from a bar line to 16th step p, as the renderer plays it (the same sum as tools/steer.py): every second 16th late by the swing, each step of the bar by its groove."""
    sp = 15 / bpm; at = lambda k: (k + (k % 2) * (swing - 50) / 50) * sp + groove[k % 16] / 1000; a = int(p // 1); f = p - a
    return at(a) if f < 1e-9 else at(a) * (1 - f) + at(a + 1) * f


def take_text(key):
    """The title of a rated take and the line on how it was made, lower case (its name when it has neither)."""
    g, n = key.split("/", 1); t = n.replace("-", " ")
    for d in ("auditions", "auditions/.shelf"):
        try: j = json.load(open(f"{ROOT}/{d}/{g}/{n}.json")); return (j.get("title") or t).lower() + "\n" + (j.get("line") or "").lower()
        except (OSError, ValueError): pass
    return t + "\n"


def rated():
    """Who the listener has rated: {name: his best stars} for every singer voice and re-recording singer that a rated take's title or line names. None with no ratings here."""
    if not os.path.exists(RATINGS): return None
    voices = sorted(os.path.basename(d) for d in glob.glob(f"{ROOT}/models/svs/voices/*") if os.path.isdir(d)); st = os.stat(RATINGS); tag = f"{GATEV} {st.st_mtime_ns} {st.st_size} {' '.join(voices)}"
    try:
        K = json.load(open(f"{KEEP}/rated.json"))
        if K["tag"] == tag: return K["best"]
    except (OSError, ValueError, KeyError): pass
    best = {}
    for key, r in json.load(open(RATINGS)).items():
        t = take_text(key).replace("_", " ")
        for w in {v for v in voices if re.search(rf"(?<![a-z]){v}(?![a-z])", t) or ALSO.get(v, "\n\n") in t} | set(re.findall(r"(?<![a-z0-9])([fm][1-9])(?![a-z0-9])", t)): best[w] = max(best.get(w, 0), int(r.get("stars") or 0))
    os.makedirs(KEEP, exist_ok=True); json.dump(dict(tag=tag, best=best), open(f"{KEEP}/rated.json", "w")); return best


def spoken_in(sc):
    """The language of a line: lang= on its statement, English when it has none."""
    return (sc["set"].get("lang") or "en") if sc else "en"


def rated_in(lang, word=None):
    """{voice: his best stars} over the rated takes whose title or line says they are sung in that language, by its name ('In Spanish - man'), or that name the word given
    (an accent, as its line names it: 'london'). None with no ratings here."""
    if not os.path.exists(RATINGS): return None
    sys.path.insert(0, f"{ROOT}/tools"); import phones
    nm = word or phones.tongue(lang)["name"].lower(); voices = sorted(os.path.basename(d) for d in glob.glob(f"{ROOT}/models/svs/voices/*") if os.path.isdir(d)); best = {}
    for key, r in json.load(open(RATINGS)).items():
        t = take_text(key).replace("_", " ")
        if not int(r.get("stars") or 0) or not re.search(rf"(?<![a-z]){nm}(?![a-z])", t): continue
        for v in voices:
            if re.search(rf"(?<![a-z]){v}(?![a-z])", t) or ALSO.get(v, "\n\n") in t: best[v] = max(best.get(v, 0), int(r["stars"]))
    return best


def tongue_note(sc):
    """A note, never a stop, on a line that is not English: nobody has rated its voice in that language yet. It goes when a take that names the voice and the language has a rating."""
    lang = spoken_in(sc); v = sc["set"].get("voice", "").split("/")[0] if sc else ""
    if lang == "en" or not v: return []
    try: B = rated_in(lang); sys.path.insert(0, f"{ROOT}/tools"); import phones; nm = phones.tongue(lang)["name"]
    except ValueError as e: return [f"language: {e}"]
    return [] if B is None or v in B else [f"language: nobody has rated {v} in {nm} yet, so how it sounds in {nm} is not known (this note goes when a take that names {v} and {nm} has a rating)"]


def accent_note(sc):
    """The same for a line with an accent (accent=london on its statement): a note, never a stop, until a take that names the voice and the accent has a rating."""
    acc = sc["set"].get("accent") if sc else None; v = sc["set"].get("voice", "").split("/")[0] if sc else ""
    if not acc or not v: return []
    try: sys.path.insert(0, f"{ROOT}/tools"); import phones; A = phones.accent(acc)[0]; B = rated_in(None, acc.split("-")[0])
    except ValueError as e: return [f"accent: {e}"]
    return [] if B is None or v in B else [f"accent: nobody has rated {v} with the {A['name']} accent (accent={acc}) yet. It is made by rule, as other sounds for the same words, so how it sounds is not known (this note goes when a take that names {v} and {acc.split('-')[0]} has a rating)"]


def made(sc):
    """The guard for the faults no number catches (robotic first of all): a line may be sung only by a voice, and re-recorded only as a singer, that he rated 4 or more.
    Returns (failures, notes) as sentences."""
    if sc is None: return [], []
    B = rated(); v = sc["set"].get("voice", "").split("/")[0]; a = sc["set"].get("as", "")
    if B is None: return [], ["who sings is not checked: there are no ratings on this computer"]
    if not v and not a: return [], ["who sings is not checked: the line names no voice"]
    ok = ", ".join(sorted(k for k, s in B.items() if s >= 4)) or "none yet"
    return [f"{what} {w}, " + (f"whose best rating from him is {B[w]}" if w in B else "which he has never rated") + f" (rated 4 or more: {ok})" for what, w in (("sung by", v), ("re-recorded as", a)) if w and B.get(w, 0) < 4], []


def reach(sc):
    """What a line's own text says before any sound: how far its notes run outside what the real singer sings in the clip a re-recording (as=) copies, in semitones (tools/steer.py
    measures each clip once and keeps it in build/revoiced/ranges.json). Outside that range the re-recording breaks up."""
    a = sc and sc["set"].get("as"); ns = [n[3] for n in sc["notes"] if n[3] is not None] if sc else []
    try: lo, hi = next(v for k, v in json.load(open(f"{ROOT}/build/revoiced/ranges.json")).items() if k.split(":")[0] == a)
    except (OSError, ValueError, StopIteration): return {}
    return dict(over_range=max(max(ns) - hi, lo - min(ns), 0.), range_says=f"the line runs {notename(min(ns))} to {notename(max(ns))}, and in the clip {a} sings {notename(lo)} to {notename(hi)}") if a and ns else {}


def keep_path(wav, sha):
    """Where a file's result is kept: beside it when it is one of the studio's own (in build/), else in build/gate, so nothing is ever written among the rated takes."""
    p = os.path.abspath(wav); return os.path.splitext(p)[0] + ".gate.json" if p.startswith(f"{ROOT}/build/") and not p.startswith(KEEP) else f"{KEEP}/keep/{sha}.json"


def judge(N, kind, sc):
    """The rows of the table against one file's numbers: (failures, notes, passed). A failure is a dict the caller can read: check, name, says, proven, value, limit, do."""
    fails = []; notes = []; passed = []; said = set()
    for r in FAULTS:
        if r["n"] is None or r["id"] == "key" or kind not in r["kinds"] or (r["loose"] and sc) or (r["dry"] and N.get("sep", 0) > .03) or N.get(r["n"]) is None or r["n"] in said: continue
        v = N[r["n"]]; lim = r["lim"]; bad = v > lim if r["side"] == ">" else v < lim
        if not bad:
            if r["proof"] != "unproven" and r["name"] not in passed: passed.append(r["name"])
            continue
        said.add(r["n"])
        text = f"{r['name']}: " + r["say"].format(v=v, **{k: x for k, x in N.items() if isinstance(x, str)}) + f" ({r['src']})"
        if r["proof"] == "unproven": notes.append(text + ". Not proven on his takes, so it does not stop the line")
        else: fails.append(dict(check=r["id"], name=r["name"], says=text, ok=False, proven=r["proof"] == "proven", value=round(v, 3), limit=lim, do=r["do"]))
    return fails, notes, [p for p in passed if p not in {f["name"] for f in fails}]


def gate(argv, listen=False):
    """`gate FILE.wav [--song SONG.song --line NAME] [--kind sung|spoken] [--json] [--words]`: every check on one file. Prints one `!` line for each that fails, then one line with
    what passed, and returns 1 when a proven check failed (0 otherwise). Its numbers are kept by the file's checksum, so an unchanged file is not listened to twice. Returns None
    when the file must be listened to and listen is False (the caller loads the libraries and asks again)."""
    o = dict(kind="sung"); pos = []; i = 0; t0 = time.time()
    while i < len(argv):
        if argv[i] in ("--song", "--line", "--kind") and i + 1 < len(argv): o[argv[i][2:]] = argv[i + 1]; i += 2
        elif argv[i] in ("--json", "--words"): o[argv[i][2:]] = True; i += 1
        else: pos.append(argv[i]); i += 1
    if len(pos) != 1 or o["kind"] not in ("sung", "spoken"): raise ValueError(USAGE)
    wav = pos[0]; sha = hashlib.sha1(open(wav, "rb").read()).hexdigest(); song = o.get("song"); sc = None
    if song and o.get("line"):
        song = next((p for p in (song, f"{ROOT}/{song}", f"{ROOT}/songs/{song}") if os.path.exists(p)), None)
        if not song: raise OSError(f"{o['song']}: no such song")
        sc = line_of(song, o["line"])
        if sc is None: raise ValueError(f"{o['song']} has no line called {o['line']}")
    kp = keep_path(wav, sha)
    try: K = json.load(open(kp))
    except (OSError, ValueError): K = {}
    if K.get("v") != GATEV or K.get("sha") != sha: K = dict(v=GATEV, sha=sha, audio={}, clash={}, words={})
    akey = hashlib.sha1(repr((o["kind"], sc and (sc["text"], sc["bpm"], sc["key"], sc["swing"], sc["groove"], "judged by time"))).encode()).hexdigest()[:16]; N = K["audio"].get(akey); kept = N is not None
    lang = spoken_in(sc); wkey = hashlib.sha1(" ".join(sc["words"] + ([] if lang == "en" else [f"lang={lang}"])).encode()).hexdigest()[:16] if sc and sc["words"] else None; W = K["words"].get(wkey) if wkey else None
    if (N is None or (o.get("words") and wkey and W is None)) and not listen: return None
    sung = sc is not None and sc["text"].startswith("sing ") and o["kind"] == "sung"; skey = hashlib.sha1(open(song, "rb").read()).hexdigest()[:16] + " " + o["line"] if sung else None; C = K["clash"].get(skey) if skey else None; ask = None
    if sung and C is None: ask = subprocess.Popen([sys.executable, f"{ROOT}/tools/steer.py", "check", song, "--line", o["line"]], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=ROOT)  # the notes against the track, while this listens
    if N is None: N = numbers_of(wav, sc); K["audio"] = dict(list(K["audio"].items())[-3:], **{akey: N})  # the last few readings of this sound stay: `prove` keeps its own beside the gate's
    if o.get("words") and wkey and W is None: t1 = time.time(); W = dict(zip(("share", "heard"), heard_words(wav, sc["words"], lang))); W["seconds"] = round(time.time() - t1, 1); W["new"] = True; K["words"] = {wkey: dict(W, new=False)}
    N = dict(N, **reach(sc)); notes = []
    if W: N["words"] = W["share"]
    if N.get("far_err"): notes.append(f"wrong key: where the notes arrive could not be read ({N['far_err']}), so this is not checked")
    if sc and sc["set"].get("feel") == "robot" and N.pop("still", None) is not None: notes.append("autotuned or pitch too flat: not checked, the line asks for a flat pitch by name (feel=robot)")
    if ask:
        out = ask.communicate()[0]
        if ask.returncode in (0, 1): C = list(dict.fromkeys(re.sub(rf"^!\s*{re.escape(o['line'])}:\s*", "", l) for l in out.splitlines() if l.startswith("!"))); K["clash"] = {skey: C}
        else: notes.append("wrong key: the notes could not be read against the track (tools/steer.py check failed), so this is not checked")
    fails, more, passed = judge(N, o["kind"], sc); notes += more; row = ROW["key"]
    fails = [dict(check="key", name=row["name"], says=f"{row['name']}: {c}", ok=False, proven=True, value=len(C), limit=0, do=row["do"]) for c in C or []] + fails
    if C == [] and row["name"] not in passed: passed.insert(0, row["name"])
    passed = [p for p in passed if p not in {f["name"] for f in fails}]
    who, more = made(sc); notes += more; notes += tongue_note(sc) + accent_note(sc); r = ROW["robotic"]
    fails += [dict(check="robotic", name=r["name"], says=f"{r['name']} (the guard: no number catches it, so only rated voices sing): {w}", ok=False, proven=True, value=None, limit=4, do="use a voice and a singer he rated 4 or more, or line this one up for him to rate first") for w in who]
    if sc and not who and not more: passed.append("who sings")
    if not sc: notes.append("not checked without --song and --line: the notes against the track, who sings")
    if wkey and not W: notes.append("words lost: not checked (add --words: the speech recogniser takes a few seconds, once for each file)")
    os.makedirs(os.path.dirname(kp), exist_ok=True); json.dump(K, open(kp + ".part", "w")); os.replace(kp + ".part", kp)
    res = dict(file=os.path.relpath(wav), kind=o["kind"], ok=not any(f["proven"] for f in fails), fails=fails, notes=notes, passed=passed, numbers={k: v for k, v in N.items() if not isinstance(v, str)}, kept=kept, seconds=round(time.time() - t0, 2))
    if o.get("json"): print(json.dumps(res))
    else:
        for f, nx in zip(fails, fails[1:] + [None]): print(f"! {f['says']}" + ("" if f["proven"] else ". Seen too few times to stop the line: a warning") + ("" if nx and nx["do"] == f["do"] else f"\n  try: {f['do']}"))
        for n in notes: print(f"note  {n}")
        if W: print(f"words {W['share']:.0%} of the words heard" + (f" in {W['seconds']:.1f} s" if W.get("new") else " (kept)") + f": \"{W['heard']}\"")
        bad = sum(f["proven"] for f in fails); print((f"failed {os.path.relpath(wav)}: {bad} check{'s' * (bad != 1)} failed. Passed: " if bad else f"passed {os.path.relpath(wav)}: ") + (", ".join(passed) or "nothing") + f"  ({'kept' if kept else 'listened'}, {res['seconds']:.2f} s" + (f"; {N['far_s']:.1f} of them following the pitch through the written notes" if not kept and N.get("far_s") else "") + ")")
    return 0 if res["ok"] else 1


if __name__ == "__main__" and sys.argv[1:2] == ["gate"]:  # a kept result is answered here, before numpy and scipy load
    try:
        _c = gate(sys.argv[2:])
        if _c is not None: sys.exit(_c)
    except (ValueError, OSError, RuntimeError) as e: print(e, file=sys.stderr); sys.exit(2)

import numpy as np, soundfile as sf
from scipy.ndimage import gaussian_filter1d as blur, maximum_filter1d, median_filter, minimum_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, stft

SR = 44100; H = 220; FR = SR / H  # one frame every 5 ms
EDGES = 100 * 2 ** (np.arange(23) / 3)  # third-octave bands from 100 Hz to 16 kHz
db = lambda p: 10 * np.log10(np.maximum(p, 1e-12))
pct = np.percentile


_PITCH = {}


def pitch(m):
    """The note (Hz) and how periodic the sound is (0-1) every 5 ms. Autocorrelation with the window divided out, then the smoothest path through the candidates."""
    key = hashlib.sha1(np.ascontiguousarray(m).tobytes()).digest()  # the last answer is kept: `measure` and the gate ask about the same file (every sample is in the key: two lines of one length that both start and end in silence are different files)
    if _PITCH.get("key") == key: return _PITCH["out"]
    y = resample_poly(m, 1, 2); sr = SR // 2; W = 992; h = H // 2; N = 4096; n = 1 + len(m) // H; K = 6
    y = np.pad(y, (W // 2, W // 2 + h)); w = np.hanning(W); fr = y[np.arange(n)[:, None] * h + np.arange(W)]; fr = (fr - fr.mean(1, keepdims=True)) * w
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, N)) ** 2)[:, :W // 2]; wa = np.fft.irfft(np.abs(np.fft.rfft(w, N)) ** 2)[:W // 2]
    r = (ac / (ac[:, :1] + 1e-12) / (wa / wa[0]))[:, :int(sr / 62) + 2]; pk = (r[:, 1:-1] > r[:, :-2]) & (r[:, 1:-1] >= r[:, 2:]); pk[:, :int(sr / 900)] = False
    sc = np.where(pk, r[:, 1:-1] - .04 * np.log2(np.arange(1, r.shape[1] - 1) + 1.), -9.); idx = np.argsort(-sc, 1)[:, :K]; ok = np.take_along_axis(sc, idx, 1) > -8
    a, b, c = (np.take_along_axis(r, idx + d, 1) for d in (0, 1, 2)); dl = np.clip(.5 * (a - c) / (a - 2 * b + c - 1e-12), -1, 1); lag = np.maximum(idx + 1. + dl, 1); val = b - .25 * (a - c) * dl
    ll = np.log2(lag); cost = np.where(ok, val - .04 * ll, -9.); best = np.zeros((n, K)); back = np.zeros((n, K), int); best[0] = cost[0]
    for t in range(1, n):
        tr = best[t - 1][:, None] - .6 * np.minimum(np.abs(ll[t - 1][:, None] - ll[t][None]), 1.); back[t] = tr.argmax(0); best[t] = tr.max(0) + cost[t]
    p = np.zeros(n, int); p[-1] = best[-1].argmax()
    for t in range(n - 1, 0, -1): p[t - 1] = back[t, p[t]]
    j = np.arange(n); _PITCH.update(key=key, out=(sr / lag[j, p], np.clip(val[j, p], 0, .9999))); return _PITCH["out"]


def runs(v, least):
    d = np.diff(np.r_[0, v.astype(int), 0]); return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= least]


def measure(x, sr=SR):
    """Every raw number for one voice. Silence is treated as a quiet room (levels stop 45 dB under the voice), so digital silence is not a defect."""
    m = x.mean(1) if x.ndim > 1 else x
    if sr != SR: m = resample_poly(m, SR, sr)
    m = m / (np.sqrt(np.mean(m ** 2)) + 1e-12) * .1; r = {}
    if len(m) < SR // 2: return dict(voiced=0.)
    f, _, Z = stft(m, SR, "hann", 2048, 2048 - H, boundary="zeros", padded=False); P = np.abs(Z) ** 2; n = P.shape[1]; hz = f[1]
    fs, _, Z = stft(m, SR, "hann", 512, 512 - H, boundary="zeros", padded=False); Ps = np.abs(Z) ** 2  # short frames for sudden things
    band = lambda lo, hi: P[(f >= lo) & (f < hi)].sum(0); tot = band(70, 16000); L = db(tot); top = pct(L, 95); act = L > top - 40
    f0, per = pitch(m); f0, per = f0[:n], per[:n]; V = act & (per > .6) & (L > top - 25) & (np.abs(np.log2(f0 / median_filter(f0, 5))) < .03)
    R = [(a + 4, b - 4) for a, b in runs(V, int(.2 * FR))]; V = np.zeros(n, bool)  # R: stretches of singing, 0.2 s or longer
    for a, b in R: V[a:b] = True
    r["voiced"] = V.sum() / FR
    if r["voiced"] < 1: return r
    r["note"] = float(np.median(f0[V])); vl = np.median(L[V]); hf = db(band(5000, 16000)); ti = np.flatnonzero(V)
    # ---- scratch: where the highs are, how loud, how sudden ----
    r["air"] = np.median(db(band(6000, 16000) / tot)[V]); r["fizz"] = db(band(6000, 16000)[act].sum() / tot[act].sum())
    r["hiss"] = pct(hf[act], 99) - vl
    k = act & (band(4000, 16000) > band(70, 4000))  # moments that are more hiss than voice
    if k.sum() >= 6: S = P[:, k].mean(1); k = f >= 2000; r["hiss_hz"] = (f[k] * S[k]).sum() / S[k].sum()
    Lh = np.maximum(db(Ps[fs >= 5000].sum(0)), top - 55); d = np.diff(Lh); r["hiss_jump"] = pct(d[Lh[1:] > pct(Lh, 97) - 15], 99)
    e = np.abs(sosfiltfilt(butter(4, 5000, "high", fs=SR, output="sos"), m)); e = e[: len(e) // 44 * 44].reshape(-1, 44).mean(1); r["click"] = 20 * np.log10(pct(e / (median_filter(e, 21) + 1e-5 * e.max()), 99.9))
    c = []
    for t in ti[::3]:  # how far the harmonics stand above what lies between them, 5 to 12 kHz: a real voice is mostly breath up there
        k = np.arange(np.ceil(5000 / f0[t]), np.floor(12000 / f0[t])); c.append(db(np.interp(k * f0[t] / hz, np.arange(len(f)), P[:, t]).mean()) - db(np.interp((k + .5) * f0[t] / hz, np.arange(len(f)), P[:, t]).mean()))
    r["buzz"] = np.median(c)
    q = np.maximum(db(Ps[(fs >= 4000) & (fs < 12000)].sum(0))[:n], top - 55); k = V[:len(q)]; r["rasp"] = pct(np.abs(q[2:] - q[:-2])[k[2:] & k[:-2]], 95)
    y = sosfiltfilt(butter(4, [1500, 5000], "band", fs=SR, output="sos"), m); fr = y[np.clip(ti[::2][:, None] * H + np.arange(-512, 512), 0, len(y) - 1)]; r["pulse"] = np.median(20 * np.log10(np.abs(fr).max(1) / (np.sqrt((fr ** 2).mean(1)) + 1e-12)))
    # ---- robot: what moves, and how, while a note is held and between notes ----
    M = db(np.stack([band(a, b) for a, b in zip(EDGES[:-1], EDGES[1:])])); M = np.maximum(M, M.max(1, keepdims=True) - 45); Mn = (M - M.mean(0))[:17]  # tone below 5 kHz, loudness taken out
    k = 6; D = np.sqrt(np.mean((Mn[:, k:] - Mn[:, :-k]) ** 2, 0)); r["lurch"] = pct(D[act[k:] & act[:-k]], 98)
    w = int(.3 * FR); fz = []; fl = []; st = []; J = []; Wb = []; G = []; hd = []; sh = []; c = 1200 * np.log2(f0 / 440); e = int(.05 * FR)
    for a, b in R:
        for i in range(a, b - w, w // 2): fz.append(np.mean(np.std(Mn[3:, i:i + w], 1))); fl.append(np.std(L[i:i + w]))
        if b - a < 2 * e + 10: continue
        cc = c[a:b]; s1 = blur(cc, .015 * FR); s2 = blur(cc, .1 * FR); J.append(np.std((cc - s1)[e:-e])); Wb.append(np.std((s1 - s2)[e:-e])); G.append(np.abs(np.diff(s1)) * FR / 100)
        v = (s1 - s2)[e:-e]; z = np.flatnonzero(np.diff(np.sign(v)) != 0); hd += [(j - i) / FR for i, j in zip(z[:-1], z[1:]) if np.abs(v[i:j + 1]).max() > 6]
        l = L[a:b]; sh.append(np.std((l - blur(l, .05 * FR))[e:-e]))
    if fz: r["frozen"] = np.median(fz); r["flat"] = np.median(fl)
    if J: r["jitter"] = np.median(J); r["wobble"] = np.median(Wb); r["glide"] = pct(np.concatenate(G), 95); r["shimmer"] = np.median(sh)
    if len(hd) > 5: r["vib_rate"] = .5 / np.median(hd); r["vib_even"] = (pct(hd, 75) - pct(hd, 25)) / np.median(hd)
    Lc = np.maximum(L, top - 45); F = np.abs(np.fft.rfft((Lc - Lc.mean()) * np.hanning(n))) ** 2; ff = np.fft.rfftfreq(n, 1 / FR); r["chatter"] = db(F[(ff >= 10) & (ff < 30)].sum() / F[(ff >= 1) & (ff < 10)].sum())
    Ls = np.maximum(db(Ps[fs >= 70].sum(0)), top - 45); d = Ls[2:] - Ls[:-2]; lim = pct(Ls, 95) - 25; r["edge_in"] = pct(d[Ls[2:] > lim], 99); r["edge_out"] = -pct(d[Ls[:-2] > lim], 1)
    r["clean"] = pct(db(per / (1 - per))[V], 90)
    # ---- tone: the long-term colour of the sung notes ----
    r["ring"] = db(band(2400, 3600)[V].sum() / tot[V].sum()); r["tilt"] = db(band(1000, 5000)[V].sum() / band(70, 1000)[V].sum())
    lt = db(np.stack([band(a, b)[V].mean() for a, b in zip(EDGES[7:-1], EDGES[8:])])); r["lt"] = lt - lt[:9].mean()  # from 500 Hz, above the sung notes themselves
    return {k: (v if k == "lt" else float(v)) for k, v in r.items()}


def colour(lt, ref):
    """How far the long-term spectrum is from the nearer of the two human averages (women, men), in their own spreads; and the band that is furthest off."""
    z = min(((lt - np.array(a)) / np.array(s) for a, s in ref.values()), key=lambda z: np.mean(z ** 2)); i = int(np.argmax(np.abs(z))); g = [a for a, s in ref.values() if np.allclose((lt - np.array(a)) / np.array(s), z)][0]
    return float(np.sqrt(np.mean(z ** 2))), float(EDGES[7 + i] * 2 ** (1 / 6)), float(lt[i] - g[i])


# name: (the range 95 in 100 real takes fall inside, weight: how far the first built voice fell outside it, 1 to 4)
HUMAN = dict(air=(-39.1, -28.68, 4), fizz=(-35.3, -22.08, 2), hiss=(-20.84, -4.22, 1.4), hiss_hz=(5907, 9817, 1), hiss_jump=(4.156, 12.399, 4), click=(8.766, 17.001, 1), buzz=(1.2, 13.95, 1), rasp=(3.409, 6.438, 1), pulse=(8.222, 11.149, 1.4), frozen=(2.27, 5.708, 1.8), lurch=(10.093, 14.066, 1.9), chatter=(-16.701, -10.437, 3.7), edge_in=(4.284, 13.609, 1), edge_out=(5.09, 10.043, 1.5), flat=(0.651, 3.044, 1.1), shimmer=(0.33, 1.622, 1), jitter=(2.09, 14.82, 1), wobble=(8.55, 73.02, 1), vib_rate=(3.83, 6.337, 1), vib_even=(0.1304, 1.0985, 1), glide=(10.99, 59.79, 1), clean=(17.62, 33.07, 1.8), ring=(-21.85, -5.77, 2.3), tilt=(-11.64, 2.61, 1.2), colour=(0.685, 1.793, 2.8))
# the average long-term spectrum of the women and of the men, and its spread, dB per third octave from 500 Hz to 16 kHz
LTAS = dict(f=([6.5, 2.5, -3.0, 0.3, 1.8, 1.6, -1.6, -2.7, -5.6, -13.2, -25.9, -22.2, -25.9, -25.0, -31.9], [3.0, 2.6, 2.1, 3.2, 3.0, 3.1, 2.1, 2.0, 3.0, 3.2, 4.0, 3.9, 3.1, 3.8, 3.6]), m=([6.9, 3.7, -1.5, -0.6, 2.1, -0.2, 1.4, -0.8, -10.8, -23.2, -24.8, -20.2, -25.9, -28.9, -34.4], [2.9, 2.7, 2.9, 3.4, 2.0, 2.2, 3.3, 4.4, 6.7, 5.9, 4.5, 3.9, 3.9, 2.8, 3.6]))
PITCHED = ("jitter", "wobble", "glide", "vib_rate", "vib_even", "clean", "shimmer")
# name: (group, what it is, unit, what to do when it is under the human range, and when over). {d} is how far outside, {v} the value, {lo} {hi} the human range.
SAY = dict(
    air=("scratch", "energy above 6 kHz inside the vowels", "dB", "muffled: the sung vowels have {d} dB less energy above 6 kHz than real singers, so the voice is dull and every consonant hiss sticks out of it; let the voice itself reach up there (a brighter, less filtered source and breath noise that passes through the mouth)", "fizzy vowels: {d} dB more energy above 6 kHz in the sung vowels than real singers; lower the breath noise or darken the voice"),
    fizz=("scratch", "energy above 6 kHz over the whole take", "dB", "dull: {d} dB less energy above 6 kHz than real singers; consonants and breath are missing", "hiss: {d} dB more energy above 6 kHz than real singers; lower consonant hiss or breath"),
    hiss=("scratch", "loudest hiss against the vowels", "dB", "no consonants: the loudest s or t is {d} dB weaker against the vowels than in real singers; raise consonant noise", "harsh consonants: the loudest s, sh or t is {d} dB stronger against the vowels than in real singers; lower consonant noise"),
    hiss_hz=("scratch", "where the hiss sits", "Hz", "the hiss sits at {v:.0f} Hz, lower than real singers ({lo:.0f} to {hi:.0f} Hz): consonants sound like thuds; move their noise up", "whistling hiss: consonant noise is centred at {v:.0f} Hz, real singers' is at {lo:.0f} to {hi:.0f} Hz; move it down and make it wider"),
    hiss_jump=("scratch", "how fast the highs switch on", "dB/5ms", None, "scratches: the highs jump {v:.0f} dB in 5 ms, real singers at most {hi:.0f}; fade consonant noise in and out over 15 to 30 ms and keep some air in the vowels so hiss does not start from nothing"),
    click=("scratch", "sharpest spike in the highs", "dB", None, "clicks: a spike {d} dB sharper than real singers make; look for jumps in level or filter settings"),
    buzz=("scratch", "how clean the harmonics are above 5 kHz", "dB", None, "buzz: above 5 kHz the harmonics stand {d} dB clearer than in a real voice, where that region is mostly breath; mix noise into the highs or soften the fold closure"),
    rasp=("scratch", "crackle in the highs during vowels", "dB", None, "crackle: the highs flicker {d} dB more during vowels than in real singers; smooth the breath noise"),
    pulse=("scratch", "how sharp each fold pulse is", "dB", "smeared: the voice has no pulse to it ({d} dB under any real singer); it will sound like noise shaped as a vowel", "buzzy: each pulse of the folds is {d} dB sharper than in real singers; soften the closure or add breath between pulses"),
    frozen=("robot", "how much the tone moves inside held notes", "dB", "frozen notes: the tone moves {v:.1f} dB inside a held note, real singers never less than {lo:.1f}; let the mouth shape, brightness and breath drift while a note is held", "restless notes: the tone moves {d} dB more inside held notes than in real singers; hold the mouth steadier"),
    lurch=("robot", "fastest change of mouth shape", "dB", None, "lurching: the sound switches from one shape to the next {d} dB harder than real singers; make consonants shorter in level change and the moves between sounds slower (40 to 80 ms)"),
    chatter=("robot", "fast flutter in loudness (10-30 per second)", "dB", None, "chatter: loudness flickers {d} dB more than in real singers, from the voice being cut dead between sounds; keep it sounding through consonants and soften the gaps"),
    edge_in=("robot", "how hard notes start", "dB/10ms", None, "notes start like a switch: {v:.0f} dB in 10 ms, real singers at most {hi:.0f}; let them fade in"),
    edge_out=("robot", "how hard notes stop", "dB/10ms", None, "notes stop like a switch: {v:.0f} dB in 10 ms, real singers at most {hi:.0f}; let them die away"),
    flat=("robot", "how much loudness moves inside held notes", "dB", "flat notes: loudness moves {v:.1f} dB inside a held note, real singers never less than {lo:.1f}; let notes swell and fade", "loudness lurches inside held notes, {d} dB more than real singers"),
    shimmer=("robot", "quick unevenness in loudness", "dB", "too even: loudness is steadier from moment to moment than a real voice; add shimmer", "trembling: loudness shakes {d} dB more than a real voice; lower shimmer"),
    jitter=("robot", "quick unevenness in pitch", "cents", "machine pitch: the pitch is steadier from moment to moment ({v:.1f} cents) than a real voice ({lo:.1f}); add roughness", "gargling: pitch shakes {v:.0f} cents from moment to moment, real voices at most {hi:.0f}; lower roughness"),
    wobble=("robot", "slow pitch movement (vibrato and drift)", "cents", "ruler-straight pitch: it moves {v:.0f} cents, real singers never less than {lo:.0f}; add drift or vibrato", "seasick pitch: it swings {v:.0f} cents, real singers at most {hi:.0f}; lower vibrato or drift"),
    vib_rate=("robot", "vibrato speed", "Hz", "vibrato is slower ({v:.1f} a second) than real singers' ({lo:.1f} to {hi:.1f})", "vibrato is faster ({v:.1f} a second) than real singers' ({lo:.1f} to {hi:.1f})"),
    vib_even=("robot", "how uneven the vibrato is", "", "clockwork vibrato: every swing takes the same time; let its speed and depth wander", None),
    glide=("robot", "fastest pitch movement", "st/s", "pitch never slides: add scoops and glides between notes", "pitch snaps between notes {d} semitones a second faster than real singers; slow the glide"),
    clean=("robot", "how perfectly each cycle repeats", "dB", "hoarse: the voice is {d} dB noisier than real singers' clearest notes", "too perfect: each cycle repeats {d} dB more exactly than in a real voice; add breath and roughness inside the vowels"),
    ring=("tone", "the 3 kHz ring of a singer", "dB", "no ring: {d} dB less energy around 3 kHz than real singers; the voice will sound hooty and far away, so raise the upper resonances", "piercing: {d} dB more energy around 3 kHz than real singers"),
    tilt=("tone", "upper mids against the body", "dB", "woolly: the upper mids are {d} dB weaker against the body than in real singers; brighten the voice", "thin: the upper mids are {d} dB stronger against the body than in real singers; darken it"),
    colour=("tone", "distance from a real singer's overall tone", "", None, "wrong colour: furthest from real singers around {hz:.0f} Hz, by {off:+.0f} dB"),
)


def check(x, sr=SR):
    """Judge one voice. Returns score (0-100), problems (plain sentences, worst first) and metrics: name -> value, lo, hi, ok, far (how many range-widths outside), group."""
    r = measure(x, sr); out = dict(score=0, voiced=r["voiced"], note=r.get("note"), metrics={}, problems=[], notes=[])
    if r["voiced"] < 1: out["problems"].append("no singing found: less than a second of clear pitch"); return out
    lt = r.pop("lt"); r["colour"], hz, off = colour(lt, LTAS)
    if r.get("jitter", 0) > 3 * HUMAN["jitter"][1]:
        out["notes"].append("the pitch cannot be followed (several voices at once, or a very unstable one): pitch measures are left out"); r = {k: v for k, v in r.items() if k not in PITCHED}
    num = den = 0; bad = []
    for k, (lo, hi, w) in HUMAN.items():
        if k not in r: continue
        v = r[k]; g, what, unit, under, over = SAY[k]; lo_ = lo if under else -np.inf; hi_ = hi if over else np.inf; d = max(lo_ - v, v - hi_, 0); ok = d == 0; far = d / (hi - lo)
        out["metrics"][k] = dict(value=round(v, 2), lo=lo, hi=hi, ok=ok, far=round(far, 2), group=g, what=what, unit=unit); den += w; num += w * ok
        if not ok: bad.append((-w * min(far, 3), (under if v < lo else over).format(v=v, d=f'{d:.0f}' if d >= 3 else f'{d:.1f}', lo=lo, hi=hi, hz=hz, off=off)))
    out["score"] = round(100 * num / den); out["problems"] = [t for _, t in sorted(bad)]; return out


def load(path):
    x, sr = sf.read(path); return x, sr


fmt = lambda v: f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"
head = lambda p, c: f"{os.path.relpath(p)}: human score {c['score']}/100" + (f"   ({c['voiced']:.1f} s sung, around {c['note']:.0f} Hz)" if c["note"] else "")


def show(paths):
    for p in paths:
        c = check(*load(p)); print(head(p, c)); g = None
        for k, d in c["metrics"].items():
            if d["group"] != g: g = d["group"]; print(f" {g}")
            print(f"  {'!' if not d['ok'] else ' '} {k:<10}{fmt(d['value']):>7} {d['unit']:<8} human {fmt(d['lo'])} to {fmt(d['hi'])}   {d['what']}")
        for t in c["notes"]: print(f"note: {t}")
        for t in c["problems"]: print(f"! {t}")


def compare(a, b):
    A, B = check(*load(a)), check(*load(b)); print(f"A {head(a, A)}\nB {head(b, B)}\n{'':<12}{'A':>8}{'B':>8}   human           closer"); won = [0, 0]
    for k, (lo, hi, w) in HUMAN.items():
        x, y = A["metrics"].get(k), B["metrics"].get(k)
        if not x or not y: continue
        mid = (lo + hi) / 2; da, db_ = (d["far"] if not d["ok"] else 0 for d in (x, y)); best = " " if da == db_ else "A" if da < db_ else "B"; won[0] += w * (best == "A"); won[1] += w * (best == "B")
        print(f"{k:<12}{fmt(x['value']) + ('!' if not x['ok'] else ' '):>8}{fmt(y['value']) + ('!' if not y['ok'] else ' '):>8}   {fmt(lo) + ' to ' + fmt(hi):<16}{best}   {x['what'] if best != ' ' or not x['ok'] else ''}")
    print(f"{'A' if (A['score'], won[0]) >= (B['score'], won[1]) else 'B'} is closer to a real singer" if (A["score"], won[0]) != (B["score"], won[1]) else "neither is closer")
    for n, c in (("A", A), ("B", B)):
        for t in c["problems"]: print(f"! {n}: {t}")


def learn(synth=()):
    """Measure the real singers in singers/ (whole, and each half, so short takes are judged fairly) and print HUMAN and LTAS to paste above."""
    from concurrent.futures import ProcessPoolExecutor
    ps = sorted(glob.glob(f"{ROOT}/singers/*.wav")); jobs = [(p, a) for p in ps for a in (0, 1, 2)] + [(p, 0) for p in synth]
    with ProcessPoolExecutor(8) as ex: got = list(ex.map(_part, jobs))
    Hm = got[:len(ps) * 3]; who = [os.path.basename(p)[:-4].rstrip("v") for p in ps for _ in range(3)]; full = [h for h in Hm[::3]]
    ref = lambda skip=None: {g: (np.mean(v, 0).round(1).tolist(), np.maximum(np.std(v, 0), 2).round(1).tolist()) for g in "fm" for v in [[h["lt"] for h, p in zip(full, ps) if os.path.basename(p)[0] == g and os.path.basename(p)[:-4].rstrip("v") != skip]]}
    for h, w in zip(Hm, who): h["colour"] = colour(h["lt"], ref(w))[0]  # each singer against the average of the others
    R = ref(); print("LTAS = dict(" + ", ".join(f"{g}=({a}, {s})" for g, (a, s) in R.items()) + ")\nHUMAN = dict(")
    for k in SAY:
        v = np.array([h[k] for h in Hm if k in h]); lo, hi = pct(v, 2.5), pct(v, 97.5); q = 3 - int(np.floor(np.log10(hi - lo))); lo, hi = round(lo, q), round(hi, q); sep = []
        for s in got[len(ps) * 3:]:
            if k == "colour": s[k] = colour(s["lt"], R)[0]
            if k in s and not (k in PITCHED and s.get("jitter", 0) > 3 * 20): sep.append(max(lo - s[k] if SAY[k][3] else 0, s[k] - hi if SAY[k][4] else 0, 0) / (pct(v, 90) - pct(v, 10)) * 2.56)
        w = round(1 + min(3., float(np.mean(sep))), 1) if sep else 1.
        print(f"    {k}=({lo:g}, {hi:g}, {w:g})," + (f"  # synth: {', '.join(fmt(s[k]) for s in got[len(ps) * 3:] if k in s)}; real median {fmt(np.median(v))}" if synth else ""))
    print(")")


def _part(job):
    p, a = job; x, sr = load(p); n = len(x); return measure(x[(0, 0, n // 2)[a]:(n, n // 2, n)[a]], sr)


# ================================================================ the gate, second part: listening
def spans(v, least=1, bridge=0):
    """Runs of True in v as (start, end): runs `bridge` frames or fewer apart are joined, and those of `least` frames or more are kept."""
    d = np.diff(np.r_[0, v.astype(int), 0]); out = []
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if out and s - out[-1][1] <= bridge: out[-1][1] = e
        else: out.append([s, e])
    return [(s, e) for s, e in out if e - s >= least]



def arrive(x, sr, sc):
    """Where each written note of a line ARRIVES in a recorded sound, in cents from its written pitch: (word, cents or None when it cannot be read, strong) for every note. There is
    one reading of "is this note on pitch" in the studio (research/voice/notes/fast.md, "One definition: where a note ARRIVES"), and this is the same sum as `arrivals` and the
    check in tools/steer.py, step for step, so both print one number. The pitch every 5 ms (harvest, then stonemask, on the sound at 16 kHz, 60 to 1200 Hz); for each note, from
    30 ms before its start to its end, the longest run of frames that each have a pitch and lie less than 100 cents from the frame before (the tracker gives f, t, k and s a pitch
    too, and those jump); a run under 30 ms is not read; then `arrives`, taken from tools/neural.py's own text: the middle of a long note, the calm stretch nearest the written
    pitch on a short one, so a slide into a note is not counted against it. Whole octaves between the take and the score are taken off. strong: the note is JUDGED, which is
    `judged` of tools/steer.py, lifted from that file's text (one rule, so the two tools cannot drift): the run that was read lasts 0.55 s or more, so the reading is the middle of
    the note. By time, not by the class of the word: a shorter note is read at its calmest 58 ms, and on both hooks rated 5 that is 74 to 192 cents off on one or two notes
    ('don't', 'let', 'go'); it is counted, not judged."""
    import warnings
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); import pyworld
    ns = dict(np=np); exec(re.search(r"^def arrives\(.*?(?=^\S)", open(f"{ROOT}/tools/neural.py").read(), re.S | re.M).group(0), ns); arrives = ns["arrives"]
    exec(re.search(r"^def judged\(.*?(?=^\S)", open(f"{ROOT}/tools/steer.py").read(), re.S | re.M).group(0), ns); judged = ns["judged"]
    m = x.astype("f4"); m = m.mean(1) if m.ndim > 1 else m; g = int(np.gcd(16000, int(sr))); y = resample_poly(m, 16000 // g, int(sr) // g).astype("f8")
    f0, t = pyworld.harvest(y, 16000, f0_floor=60, f0_ceil=1200, frame_period=5); f0 = pyworld.stonemask(y, f0, t, 16000); p = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440), np.nan)
    b = 60 / sc["bpm"]; at0 = steptime(0, sc["bpm"], sc["swing"], sc["groove"]); T = lambda beat: (sc.get("lead", LEAD) + (steptime(4 * beat, sc["bpm"], sc["swing"], sc["groove"]) - at0) / b) * b
    out = []
    for (_, beat, beats, mid, _), (tok, k, of, j, ph, wi) in zip(sc["notes"], sc["syl"]):
        ws = tok.strip("{}").rstrip("!?").replace("_", " ").split("/"); a = T(beat); d = T(beat + beats) - a; strong = False; c = np.nan
        if mid is not None:
            i0, i1 = max(0, int(round((a - .03) / .005))), min(len(p), int(round((a + d) / .005))); best = (0, 0); s0 = None
            for i in range(i0, i1 + 1):
                ok = i < i1 and bool(np.isfinite(p[i])) and (s0 is None or abs(p[i] - p[i - 1]) < 1.)
                if ok and s0 is None: s0 = i
                elif not ok and s0 is not None:
                    if i - s0 > best[1] - best[0]: best = (s0, i)
                    s0 = i if i < i1 and np.isfinite(p[i]) else None
            if best[1] - best[0] >= 6: c = 100 * arrives(p[best[0]:best[1]], mid, .005)
            strong = judged((best[1] - best[0]) * .005)
        out.append([ws[min(k, len(ws) - 1)], c, bool(strong)])
    cs = np.array([q[1] for q in out]); oc = int(np.round(np.nanmedian(cs) / 1200)) if np.isfinite(cs).any() else 0
    return [(w, float(c - 1200 * oc) if np.isfinite(c) else None, s) for w, c, s in out]


def numbers(x, sr, sc=None):
    """Every number the gate judges, from one file (sc: what line_of read about its line, or None). The words in it (dip_where, top_note) go into the `!` lines.
    sep: how far left and right differ. clip: moments stuck at the file's top level. low: sound under 60 Hz against the voice. dip6: drops of 6 dB or more that come back inside
    one stretch of voice, in each second of it. still: the share of the voice whose pitch stays inside a fifth of a semitone for a tenth of a second. holes: drops of 9 dB shorter than 40 ms. roll99: the frequency 99% of the sound lies under. top8: the share above 8 kHz. high and
    note: the top and the middle of the pitch, as note numbers. tail: how far the level has fallen 0.2 s after a phrase ends. on_notes: the share of the voice that holds a pitch
    for 0.15 s (inside 80 cents, vibrato smoothed out). far: how many of the line's judged notes (sung through for 0.55 s or more) ARRIVE more than half a semitone from their written pitch (`arrive`;
    far_of: how many of them could be read, far_share: the one over the other, which is what is judged, far_worst: the furthest, in cents, far_others: how many of the other notes are that far, far_s: the seconds the reading took). The
    rest are `measure`'s. arrive: every note of the line as [word, cents from its written pitch or None, judged or not], for a tool that wants the reading without making it again."""
    N = {}; raw = x.mean(1) if x.ndim > 1 else x; pk = float(np.abs(raw).max()) if len(raw) else 0.
    N["sep"] = float(np.sqrt(np.mean((x[:, 0] - x[:, 1]) ** 2)) / (np.sqrt(np.mean(x ** 2)) + 1e-12)) if x.ndim > 1 and x.shape[1] > 1 else 0.
    N["clip"] = float(len(spans(np.abs(raw) >= .985 * pk, 3))) if pk > 0 else 0.
    if sr != SR: raw = resample_poly(raw, SR, sr)
    if len(raw) < SR // 2: return N
    r = measure(x, sr)
    for k in ("hiss_jump", "rasp", "glide", "frozen", "vib_even"): N[k] = r.get(k)
    m = raw / (np.sqrt(np.mean(raw ** 2)) + 1e-12) * .1; f, _, Z = stft(m, SR, "hann", 2048, 2048 - H, boundary="zeros", padded=False); P = np.abs(Z) ** 2; n = P.shape[1]
    fs, _, Z = stft(m, SR, "hann", 512, 512 - H, boundary="zeros", padded=False); Ps = np.abs(Z) ** 2
    band = lambda lo, hi: P[(f >= lo) & (f < hi)].sum(0); tot = band(70, 16000); L = db(tot); top = pct(L, 95); act = L > top - 40
    f0, per = pitch(m); f0, per = f0[:n], per[:n]; c = 1200 * np.log2(f0 / 440); vo = act & (per > .5) & (L > top - 30); vs = vo.sum() / FR; N["sung"] = float(vs)
    if vs < .5: return N
    Lc = np.maximum(L, top - 70); N["low"] = float(db(band(20, 60)[act].sum() / tot[act].sum()))
    Ls = blur(np.maximum(L, top - 50), 2); S = spans(vo, int(.12 * FR), 3); dips = []  # choppy: the outline of the loudness inside each stretch of voice
    for a, b in S:
        k, pr = find_peaks(-Ls[a:b], prominence=2); dips += [(float(p), (a + i) / FR) for i, p in zip(k, pr["prominences"])]
    N["dip6"] = float(sum(d > 6 for d, _ in dips) / vs); dd, at = max(dips) if dips else (0., 0.); N["dip_where"] = f"{dd:.0f} dB and comes back at {at:.1f} s"
    q = np.maximum(db(Ps[fs >= 70].sum(0))[:n], top - 50); loc = median_filter(q, 15); hole = (q < loc - 9) & (maximum_filter1d(vo.astype(int), 13) > 0) & (loc > top - 20); N["holes"] = float(len([1 for a, b in spans(hole) if b - a <= 8]) / vs)
    cs = np.cumsum(P[:, act].sum(1)); N["roll99"] = float(f[np.searchsorted(cs, .99 * cs[-1])]); N["top8"] = float(db(P[f >= 8000][:, act].sum() / P[f >= 70][:, act].sum()))
    N["high"] = float(69 + pct(c[vo], 95) / 100); N["top_note"] = notename(N["high"]); N["note"] = float(69 + np.median(c[vo]) / 100)
    S2 = spans(vo, int(.08 * FR), 2); tails = [np.median(L[max(a, b - 10):b]) - Lc[b + 30:b + 40].mean() for (a, b), nx in zip(S2, [s[0] for s in S2[1:]] + [n]) if nx - b >= int(.3 * FR) and b + 40 < n]
    if tails: N["tail"] = float(np.median(tails))
    s1 = blur(c, .015 * FR); s5 = blur(c, .05 * FR); w = int(.15 * FR); ok = minimum_filter1d(vo.astype(int), w) > 0  # s5: vibrato smoothed out, so a real singer's wide vibrato still counts as a held note
    N["on_notes"] = float((ok & (maximum_filter1d(s5, w) - minimum_filter1d(s5, w) < 80)).sum() / max(ok.sum(), 1))
    w = int(.1 * FR); ok = minimum_filter1d(vo.astype(int), w) > 0; N["still"] = float((ok & (maximum_filter1d(s1, w) - minimum_filter1d(s1, w) < 20)).sum() / max(ok.sum(), 1))
    if sc and sc["notes"]:  # the line's own notes: where each one lies in the file
        T = lambda beat: sc.get("lead", LEAD) * 60 / sc["bpm"] + steptime(4 * beat, sc["bpm"], sc["swing"], sc["groove"]); W = []
        for word, beat, beats, mid, first in sc["notes"]:
            a, b = T(beat), T(beat + beats); W.append((a, b, word))
        i = next((k for k, (a, b, w) in enumerate(W) if a <= at < b), None)
        if i is not None and dips:
            a, b, w = W[i]; N["dip_where"] = f"{dd:.0f} dB " + (f"between '{W[i - 1][2]}' and '{w}'" if at - a < .06 and i and W[i - 1][2] != w else f"between '{w}' and '{W[i + 1][2]}'" if b - at < .06 and i + 1 < len(W) and W[i + 1][2] != w else f"inside '{w}'")
        try:  # where the line's notes arrive (the long ones are judged): read where the pitch is made, on a voice in one channel (the vocal chain adds a room and changes no pitch), and on any file for `prove`
            if not (sc.get("arrive") or N["sep"] <= .03): return N
            t1 = time.time(); R = arrive(x, sr, sc); N["arrive"] = [[w, None if v is None else round(v, 1), s] for w, v, s in R]; S = [(w, v) for w, v, s in R if s]; rd = [(w, v) for w, v in S if v is not None]; how = lambda v: f"{abs(v):.0f} cents {'sharp' if v > 0 else 'flat'}"
            N["far_others"] = float(sum(v_ is not None and abs(v_) > 50 for _, v_, s in R if not s))
            if rd and len(rd) >= len(S) / 2:
                far = [(w, v) for w, v in rd if abs(v) > 50]; w, v = max(rd, key=lambda q: abs(q[1])); N["far"] = float(len(far)); N["far_of"] = float(len(rd)); N["far_share"] = len(far) / len(rd); N["far_worst"] = float(abs(v))
                N["far_s"] = round(time.time() - t1, 2)
                N["far_says"] = (f"{len(far)} of the {len(rd)} long notes (sung through for 0.55 s or more) arrive{'s' * (len(far) == 1)} more than half a semitone from {'its' if len(far) == 1 else 'their'} written pitch: " + ", ".join(f"'{w_}' {how(v_)}" for w_, v_ in far)) if far else f"none of the {len(rd)} long notes (sung through for 0.55 s or more) arrives more than half a semitone from its written pitch: the furthest, '{w}', is {how(v)}"
        except Exception as e: N["far_err"] = f"{type(e).__name__}: {e}"
    return N


def numbers_of(wav, sc=None):
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings(): warnings.simplefilter("ignore"); x, sr = sf.read(wav); N = numbers(x, sr, sc)  # digital silence divides by nothing: not a fault
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v if isinstance(v, (str, list)) else float(v) if v is not None else None) for k, v in N.items()}


def heard_words(wav, words, lang="en"):
    """The slow check: the share of the written words that speech-to-text gets back from the file, and what it heard. It loads the recogniser (seconds), so `gate` runs it only
    when asked (--words) and keeps the answer. lang: the language of the line (lang= on its statement). The recogniser listens in that language, and for a language other than
    English a written accent is not counted (corazón and corazon are one word: the recogniser writes accents as it pleases)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); from faster_whisper import WhisperModel
    x, sr = sf.read(wav, dtype="float32"); m = x.mean(1) if x.ndim > 1 else x
    s, _ = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4).transcribe(resample_poly(m, 16000, sr).astype("f4"), language=lang, beam_size=5, condition_on_previous_text=False)
    got = " ".join(t.text.strip() for t in s)
    if lang != "en":
        import unicodedata
        fold = lambda t: "".join(c for c in unicodedata.normalize("NFD", t.lower()) if not unicodedata.combining(c)); h = re.findall(r"[^\W\d_]+", fold(got)); w = [re.sub(r"[\W\d_]", "", fold(x)) for x in words]
        return sum(x in h for x in w) / max(len(w), 1), got
    h = re.findall(r"[a-z']+", got.lower()); w = [re.sub(r"[^a-z']", "", x.lower()) for x in words]; return sum(x in h for x in w) / max(len(w), 1), got


def _kept_numbers(job):
    """The numbers of one file for `prove`, kept by its checksum as `gate` keeps them."""
    if not job: return None
    wav, song, line, lead = job; sc = line_of(song, line) if song else None; sha = hashlib.sha1(open(wav, "rb").read()).hexdigest(); kp = keep_path(wav, sha)
    if sc: sc["arrive"] = True
    if sc and lead is not None: sc["lead"] = lead
    akey = hashlib.sha1(repr(("sung", sc and (sc["text"], sc["bpm"], sc["key"], sc["swing"], sc["groove"], "arrive, judged by time") + ((lead,) if lead is not None else ()))).encode()).hexdigest()[:16]
    try: K = json.load(open(kp))
    except (OSError, ValueError): K = {}
    if K.get("v") != GATEV or K.get("sha") != sha: K = dict(v=GATEV, sha=sha, audio={}, clash={}, words={})
    if akey not in K["audio"]: K["audio"][akey] = numbers_of(wav, sc); os.makedirs(os.path.dirname(kp), exist_ok=True); json.dump(K, open(kp + ".part", "w")); os.replace(kp + ".part", kp)
    return K["audio"][akey]


def takes():
    """Every rated take on this computer: its stars, the faults its note names, and the file to measure. A take rated inside a track is measured on its voice alone when
    build/gate/evidence.json names one ({"GROUP/NAME": {"voice": FILE, "song": SONG, "line": NAME, "lead": BEATS, "alone": true}}, paths from the studio's folder; lead: the beats of the file
    before the line's beat 0, when they are not the studio's four; alone: the take was heard with no track under it, so its notes are not read against one), and not at all
    when it does not. A take the evidence names that has no rating yet comes too, marked `new`:
    it counts for nothing until it is rated, and from that moment it counts by itself."""
    try: E = json.load(open(EVIDENCE))
    except (OSError, ValueError): E = {}
    out = []; R = json.load(open(RATINGS))
    for key, r in [*R.items()] + [(k, None) for k in E if k not in R]:
        new = r is None; r = r or {}
        g, nm = key.split("/", 1); wav = next((p for p in (f"{ROOT}/auditions/{g}/{nm}.wav", f"{ROOT}/auditions/.shelf/{g}/{nm}.wav") if os.path.exists(p)), None); e = E.get(key, {}); text = take_text(key)
        mixed = bool(re.search(MIXED, text.split("\n")[0])); voice = f"{ROOT}/{e['voice']}" if e.get("voice") and os.path.exists(f"{ROOT}/{e['voice']}") else None; song = f"{ROOT}/{e['song']}" if e.get("song") and os.path.exists(f"{ROOT}/{e['song']}") else None
        out.append(dict(key=key, stars=int(r.get("stars") or 0), note=r.get("note") or "", faults=named(r.get("note") or ""), text=text, wav=voice or (None if mixed else wav), own=not voice and not mixed, song=song, line=e.get("line"), lead=e.get("lead"), alone=bool(e.get("alone")), new=new))
    return out


def beyond(r, v):
    return v > r["lim"] if r["side"] == ">" else v < r["lim"]


def prove(only=None):
    """`prove [CHECK]`: every check over every take the listener has rated on this computer. For each: how many of the takes whose note names its fault it catches, how many of
    his 4s and 5s (whose notes do not name it) it flags, how many of the real singers in singers/, and a verdict. proven: it catches two or more and two thirds of the named
    takes it can measure, and flags at most 1 in 20 of the 4s and 5s. partly: it catches one or more and flags at most 1 in 10. unproven: anything else, and any tuned number
    that no 4 or 5 can be measured with (a rule, such as the notes against the track, needs no 4 or 5 to set it). With a CHECK, every
    named take and every flagged 4 or 5 is listed with its number, which is what a limit is set from."""
    if not os.path.exists(RATINGS): print("no ratings on this computer (auditions/ratings.json): nothing to prove the checks on"); return 0
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); T = takes(); real = sorted(glob.glob(f"{ROOT}/singers/*.wav"))
    with ProcessPoolExecutor(4, initializer=os.nice, initargs=(10,)) as ex: got = list(ex.map(_kept_numbers, [(t["wav"], t["song"], t["line"], t["lead"]) if t["wav"] else None for t in T] + [(p, None, None, None) for p in real]))
    RN = got[len(T):]; seen = {}
    for t, N in zip(T, got):
        t["N"] = dict(N or {}, **(reach(line_of(t["song"], t["line"])) if t["song"] and t["line"] else {}))
        if t["song"] and t["line"] and not t["alone"]:
            k = (t["song"], t["line"])
            if k not in seen: q = subprocess.run([sys.executable, f"{ROOT}/tools/steer.py", "check", t["song"], "--line", t["line"]], capture_output=True, text=True, cwd=ROOT); seen[k] = sum(l.startswith("!") for l in q.stdout.splitlines()) if q.returncode in (0, 1) else None
            t["N"]["clash"] = seen[k]
    U = [t for t in T if t["new"]]; T = [t for t in T if not t["new"]]; more = lambda t, r: f"  ({t['N']['far_says']})" if r["n"] == "far_share" and t["N"].get("far_says") else ""
    notes = sum(bool(t["note"].strip()) for t in T); print(f"{len(T)} rated takes, {notes} with a note, {sum(t['wav'] is not None for t in T)} that can be measured, {sum(t['stars'] >= 4 for t in T)} rated 4 or 5; {len(real)} real singers" + (f"; {len(U)} more in the evidence, not rated yet" if U else "") + f"  ({time.time() - t0:.1f} s)\n")
    print(f"{'fault':<36}{'check':<12}{'caught':<16}{'4s and 5s flagged':<19}{'real flagged':<14}{'verdict':<10}limit"); drift = []
    for r in FAULTS:
        nm = [t for t in T if r["of"] in t["faults"]]
        if r["n"] is None:
            if only in (None, r["id"]): print(f"{r['name']:<36}{'-':<12}{f'named {len(nm)} times':<16}no check: {r['why']}")
            continue
        val = lambda t: None if (r["loose"] and not t["own"]) or (r["dry"] and t["N"].get("sep", 0) > .03) else t["N"].get(r["n"]); ms = [t for t in nm if val(t) is not None]; hit = [t for t in ms if beyond(r, val(t))]
        good = [t for t in T if t["stars"] >= 4 and r["of"] not in t["faults"] and val(t) is not None]; fl = [t for t in good if beyond(r, val(t))]; rv = [N[r["n"]] for N in RN if N and N.get(r["n"]) is not None]; rf = sum(beyond(r, v) for v in rv)
        c, n, f, g = len(hit), len(ms), len(fl), len(good)
        v = "proven" if c >= 2 and c / n >= 2 / 3 and (f / g <= .05 if g else r["rule"]) else "partly" if c >= 1 and (f / g <= .1 if g else r["rule"]) else "unproven"
        if v != r["proof"]: drift.append(f"! {r['id']}: the table in tools/ear.py says {r['proof']}, these takes say {v}. Change its `proof` (and say so in research/voice/notes/gate.md)")
        if only not in (None, r["id"]): continue
        print(f"{r['name']:<36}{r['id']:<12}{f'{c} of {n}' + (f' (+{len(nm) - n})' if len(nm) > n else ''):<16}{f'{f} of {g}':<19}{f'{rf} of {len(rv)}' if rv else '-':<14}{v:<10}{'over' if r['side'] == '>' else 'under'} {r['lim']:g} ({r['src']})")
        if only:
            for t in sorted(ms, key=lambda t: val(t)): print(f"   named  {t['stars']}*  {val(t):10.3f}  {'caught' if t in hit else 'missed'}  {t['key']}{more(t, r)}")
            for t in nm:
                if t not in ms: print(f"   named  {t['stars']}*  {'-':>10}  cannot be measured ({'no file' if not t['wav'] else 'needs its song line'})  {t['key']}")
            for t in fl: print(f"   4 or 5 {t['stars']}*  {val(t):10.3f}  flagged {t['key']}{more(t, r)}")
            for t in U:
                if val(t) is not None: print(f"   not rated yet  {val(t):7.3f}  {'over' if beyond(r, val(t)) else 'inside'} the limit  {t['key']}{more(t, r)}")
            gv = [val(t) for t in good]
            for who, a in (("his 4s and 5s", gv), ("real singers", rv)):
                if a: print(f"   {who}: lowest {min(a):.3f}, 1 in 20 under {pct(a, 5):.3f}, middle {pct(a, 50):.3f}, 1 in 20 over {pct(a, 95):.3f}, highest {max(a):.3f}")
    if only in (None, "robotic") and (B := rated()) is not None:  # the guard: who sang
        voices = [os.path.basename(d) for d in glob.glob(f"{ROOT}/models/svs/voices/*") if os.path.isdir(d)]; nm = [t for t in T if "robotic" in t["faults"]]
        who = lambda t: {v for v in voices if re.search(rf"(?<![a-z]){v}(?![a-z])", t["text"].replace("_", " ")) or ALSO.get(v, "\n\n") in t["text"]} | set(re.findall(r"(?<![a-z0-9])([fm][1-9])(?![a-z0-9])", t["text"].replace("_", " ")))
        st = [t for t in nm if not who(t) or any(B.get(w, 0) < 4 for w in who(t))]
        print(f"{'robotic':<36}{'who sang':<12}{f'{len(st)} of {len(nm)}':<16}the guard, not a number: these takes were made with something he has not rated 4 or more. Rated 4 or more: {', '.join(sorted(k for k, s in B.items() if s >= 4))}" + (f". Under 4: {', '.join(f'{k} ({s})' for k, s in sorted(B.items()) if s < 4)}" if any(s < 4 for s in B.values()) else ""))
    for d in drift: print(d)
    return 1 if drift else 0


def uncovered():
    """`uncovered`: every note in the ratings that names something no row of the table answers. It must print none: a note listed here is a comment that needs a check."""
    if not os.path.exists(RATINGS): print("no ratings on this computer (auditions/ratings.json)"); return 0
    R = json.load(open(RATINGS)); N = [(k, r["note"].strip()) for k, r in R.items() if (r.get("note") or "").strip()]; bad = [(k, n) for k, n in N if not named(n)]
    for k, n in bad: print(f"{k}: {n}")
    print(f"{len(bad)} of {len(N)} notes name something no row of the table answers" + (": add its words to a row of FAULTS in tools/ear.py, or a new row with a check, then run `prove`" if bad else "")); return 1 if bad else 0


if __name__ == "__main__":
    try:
        c = sys.argv[1] if len(sys.argv) > 1 else ""
        if c == "check" and len(sys.argv) > 2: show(sys.argv[2:])
        elif c == "compare" and len(sys.argv) == 4: compare(*sys.argv[2:])
        elif c == "learn": learn(sys.argv[2:])
        elif c == "gate": sys.exit(gate(sys.argv[2:], listen=True))
        elif c == "prove": sys.exit(prove(sys.argv[2] if len(sys.argv) > 2 else None))
        elif c == "uncovered": sys.exit(uncovered())
        else: raise ValueError(USAGE)
    except (ValueError, OSError, RuntimeError) as e: print(e, file=sys.stderr); sys.exit(2 if c == "gate" else 1)
