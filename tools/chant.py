#!/usr/bin/env python3
"""Chant: a spoken or chanted hook on the beat, from a described voice. Description + words + tempo + key in, a hook on the 16th grid out, with a dial from speech toward song.

chant.py read NAME "who" "words" [styles=hype,cool,chant] [n=3] [seed=0] [heat=0.9] [text="how it is written for the speaker"]
        the described voice says the line several ways (tools/cast.py's voice-design model). Each reading is measured: words heard, pace, pitch. -> cast/_chant/NAME/
chant.py readings NAME                     the table of what was made
chant.py make NAME "words" --bpm 128 --key "A minor" [--dial 0] [--reading ID] [--via psola|nsf] [--line line] [--out SET] [--bars 2] [--once]
        the reading whose own pace is nearest the written rhythm is put on the grid (gaps cut or opened, vowels stretched at most 1.3 times, consonants untouched),
        then the dial moves its pitch toward the written notes. -> songs/SET.txt (the score) and sounds/SET/line-v1-1.wav (starts one bar before the line, like every score of steer.py)
chant.py gang OUT_SET SET_A SET_B [SET_C ...] [--whisper SET] [--double] [--level -4]   several hooks on the same rhythm as one crowd: a lead and the others under it, spread left and right
chant.py check SET                          vowels against the 16th grid (our own ruler, from the aligner), words heard, pitch against the written notes, defects (tools/ear.py)
chant.py control FILE [--dial 0.5] [--via psola|nsf]   a real spoken clip through the same path: what the path itself costs

The dial, 0 to 1
  0    the speech melody as spoken (only timing moves)
  0.5  each syllable's pitch is centred on its written note; its own movement inside the syllable stays
  1    the note is held: movement inside the syllable is flattened to a tenth, with a short glide between notes (a dead-flat pitch is what "monotone" means)
Two ways to move pitch and time, both whole-clip and seamless:
  psola  Praat's pitch-synchronous overlap-add (parselmouth): the recording's own samples, re-spaced. Cleanest near 0; the default.
  nsf    the published sound generator pc-nsf-hifigan: the reading's spectrogram, re-timed, sung on the new pitch curve.
Nothing here is a singing model. The voice is speech from a described speaker; the rhythm is written by tools/steer.py say; the timing comes from tools/align.py.
"""
import glob, json, math, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TOOLS = f"{ROOT}/tools"; HOME = f"{ROOT}/cast/_chant"
CASTPY = f"{ROOT}/models/cast/.venv/bin/python"; OWNPY = f"{ROOT}/models/own/.venv/bin/python"; PY = f"{ROOT}/.venv/bin/python"
for _k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_k, "4")
os.environ["MallocLargeCache"] = "0"
_want = {"read": CASTPY, "_voc": OWNPY}.get(sys.argv[1] if len(sys.argv) > 1 else "", PY)
if __name__ == "__main__" and os.path.exists(_want) and os.path.realpath(sys.prefix) != os.path.realpath(os.path.dirname(os.path.dirname(_want))):
    os.execv(_want, [_want, os.path.abspath(__file__), *sys.argv[1:]])  # each step runs where its model lives: speech in models/cast, the sound generator in models/own
try: os.nice(10) if __name__ == "__main__" else None
except OSError: pass
sys.path.insert(0, TOOLS)
import numpy as np, soundfile as sf

SR = 44100
say = lambda *a: print(*a, flush=True)
# How a line is delivered: what the voice-design model is told after the person's own description. The written text carries the phrasing (commas are pauses, ! is force).
STYLES = dict(
    hype="Shouting to a club crowd like an MC on a house record: loud, punchy and rhythmic, every word hit hard and evenly spaced, full of energy.",
    cool="Low, deadpan and unhurried, almost bored, close to the microphone: a spoken hook on a house record, steady and rhythmic.",
    chant="Chanting in a strict steady rhythm, nearly on one note, like a crowd chanting together: strong and even, every syllable the same length.",
    tease="Playful, teasing and confident, with a smile in the voice, bouncing on the rhythm.",
    whisper="Whispering close to the microphone: breathy, no voice at all, slow and rhythmic.",
    sung="Half singing it on a simple catchy melody, the vowels drawn out, in time.",
    plain="Speaking clearly and naturally at an even pace.")
MARK = dict(hype="!", chant="!", tease="!", cool=".", whisper=".", sung=".", plain=".")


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
def read(name, who, words, styles=("hype", "cool", "chant"), n=3, seed=0, heat=.9, text=None):
    import cast
    d = f"{HOME}/{name}"; os.makedirs(d, exist_ok=True); room(); md = cast.model(cast.DESIGN); rows = json.load(open(f"{d}/readings.json")) if os.path.exists(f"{d}/readings.json") else []
    nsyl = syllable_count(words)
    for st in styles:
        how = STYLES.get(st, st); tx = text or (words[0].upper() + words[1:]).rstrip(".!?") + MARK.get(st, "."); ins = f"{who.strip().rstrip('.')}. {how} Recorded close in a dry, silent studio."
        for i in range(n):
            sd = seed * 100 + i; x, sr = cast.speak(md, tx, "english", sd, heat, instruct=ins)
            if len(x) < sr * .6: say(f"  {st} {sd}: nothing came out"); continue
            x = cast.tidy(x, sr); got = cast.heard(x, sr, "english") or ""; lost = cast.missed(words, got, "english"); m = cast.measure(x, sr, "speech"); p = m.get("pitch", {})
            sec = len(x) / sr - .32; rid = f"{slug(st)[:10]}-{sd}"; sf.write(f"{d}/{rid}.wav", np.clip(cast.to(x, sr, SR), -1, 1), SR, subtype="PCM_24")
            e = cast.embed(x, sr)
            if e is not None: np.save(f"{d}/{rid}.emb.npy", e)
            r = dict(id=rid, who=who, style=st, told=ins, text=tx, words=words, seed=sd, heat=heat, heard=got, lost=round(lost, 2), seconds=round(sec, 2), syl_per_s=round(nsyl / max(.2, sec), 2),
                     hz=p.get("median_hz"), low=p.get("low"), high=p.get("high"), median=p.get("median"), move_st=p.get("move_st"), tilt=m.get("brightness", {}).get("tilt_db"), hnr=m.get("breathiness", {}).get("hnr_db"), on=time.strftime("%Y-%m-%d %H:%M"))
            rows = [q for q in rows if q["id"] != rid] + [r]; json.dump(rows, open(f"{d}/readings.json", "w"), indent=1, ensure_ascii=False)
            say(f"  {rid:16s} {sec:4.1f} s  {r['syl_per_s']:4.1f} syl/s  pitch {r['median']} ({r['low']}-{r['high']})  words lost {lost:.0%}  heard: {got}")
    return rows


def syllable_count(words):
    try:
        from phones import say as ph, syllables
        return sum(len(syllables(ph(w))) for w in re.findall(r"[A-Za-z']+", words))
    except Exception: return max(1, len(re.findall(r"[aeiouy]+", words.lower())))


def readings(name):
    p = f"{HOME}/{name}/readings.json"
    if not os.path.exists(p): raise SystemExit(f"no readings for '{name}': chant.py read {name} \"who\" \"words\"")
    return json.load(open(p))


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
    if c == "read" and len(pos) >= 3: read(pos[0], pos[1], pos[2], tuple((o.get("styles") or "hype,cool,chant").split(",")), int(o.get("n", 3)), int(o.get("seed", 0)), float(o.get("heat", .9)), o.get("text"))
    elif c == "readings" and pos:
        for r in readings(pos[0]): say(f"  {r['id']:16s} {r['seconds']:4.1f} s  {r['syl_per_s']:4.1f} syl/s  pitch {r['median']} ({r['low']}-{r['high']})  words lost {r['lost']:.0%}  heard: {r['heard']}")
    else: print(__doc__)


if __name__ == "__main__": main(sys.argv[1:])
