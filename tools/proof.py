#!/usr/bin/env python3
"""Proves that the whole vocal path still works. Run it after any change to the writer, the singer, the vocal chain, the gate or the renderer.

proof.py [--all] [--keep] [N ...]
  Each test line goes through `./nightingale sing` exactly as a person's line does: written to the song's tempo and key, sung, sent through the chain, checked,
  its level set against the band, rendered. It works in a throwaway copy of a starter that is never made the current song (NIGHTINGALE_TEST), plays nothing and
  leaves no master. Then the gate hears the take once more with the speech recogniser on, in the line's language.
  One row per line: what the checks said, the words heard back, the voice against the band, the seconds. Exit 1 when a line is held back, fails a proven
  check, loses its words, or the command itself fails.
  The quick set is six lines: English and Spanish, the house starter and the two fast ones. --all is every voice the person rated 4 at both tempos, the
  Spanish voices, and one re-recording as a real singer in each language (about seven minutes). --keep leaves the test songs and their builds for a look.
  Numbers run only those rows of the set. A row says "written slower" when the command itself cured a first attempt the gate heard as spoken or choppy.
"""
import json, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EN = ["stay with me tonight", "hold me close until the morning light", "we came to dance all night and we are never going home"]
ES = ["no puedo dormir sin ti", "bailando sin dormir hasta el amanecer"]
QUICK = [("house", EN[0], ["--voice", "azure"]), ("house", EN[1], ["--voice", "tiger"]), ("melodic", EN[0], ["--voice", "azure"]), ("dubstep", EN[2], ["--voice", "apollo", "--once"]),
         ("house", ES[0], ["--lang", "es", "--who", "a man"]), ("house", ES[1], ["--lang", "es", "--who", "a deep man"])]
ALL = QUICK + [(st, t, ["--voice", v]) for v in ("azure", "leona", "tiger", "triton", "apollo") for st in ("house", "melodic") for t in EN[:2] if (st, t, ["--voice", v]) not in QUICK] + [
    ("melodic", ES[0], ["--lang", "es", "--who", "a man"]), ("house", ES[0], ["--lang", "es", "--voice", "triton"]),
    ("house", EN[1], ["--voice", "azure", "--as", "f1"]), ("house", ES[0], ["--lang", "es", "--who", "a woman"]),
    ("house", EN[1], ["--voice", "tiger", "--accent", "london"])]  # an accent: other sounds for the same words (tools/phones.py ACCENT), off unless a line asks for it
WORDS = .72  # the gate's own bar for words heard back (its `words` row)


def one(k, starter, text, args):
    """One line through the command and the gate; a row of what happened."""
    song = f"zz-proof-{k}"; src = f"{ROOT}/songs/{song}.song"; os.makedirs(f"{ROOT}/songs", exist_ok=True)
    open(src, "w").write(re.sub(r"(?m)^title .*", f"title Proof {k}", open(f"{ROOT}/starters/{starter}.song").read(), count=1))
    env = {**os.environ, "NIGHTINGALE_TEST": song, "OMP_NUM_THREADS": "4", "NEURAL_THREADS": "4"}; t0 = time.time()
    r = subprocess.run(["./nightingale", "sing", text, *args, "--name", "p", "--quiet"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    out = r.stdout + r.stderr; row = dict(k=k, starter=starter, text=text, args=" ".join(args), seconds=time.time() - t0, bad=[], warn=[], words=None, front=None, level=None)
    row["how"] = "half time" if re.search(r"(?m)^sing p\b.*# in half time", open(src).read()) else "quarter time" if re.search(r"(?m)^sing p\b.*# in quarter time", open(src).read()) else "own time"
    if r.returncode: row["bad"].append("the command failed: " + (out.strip().split("\n")[-1][:160] if out.strip() else f"exit {r.returncode}"))
    if re.search(r"(?m)^! not played", out): row["bad"].append("held back, not played")  # the command's last word. A `held` line earlier in its output is an attempt it then cured (a slower setting, another performance)
    m = re.findall(r"(?m)^front .*?it sits ([+-]?[\d.]+) dB against the band", out); row["front"] = float(m[-1]) if m else None
    m = re.findall(r"(?m)^level\s+p (\S+) -> (\S+)", out); row["level"] = f"{m[-1][0]} to {m[-1][1]}" if m else None
    cured = len(re.findall(r"(?m)^\s+tempo\s+written slower", out)); row["cured"] = cured  # how many times the command wrote the line slower to pass
    last = out[out.rindex("\nwrote "):] if "\nwrote " in out else out  # only what the last attempt printed: the `!` of an attempt that was cured is not news
    row["warn"] += [l[2:140] for l in dict.fromkeys(re.findall(r"(?m)^! .*", last)) if "not played" not in l]
    vox = f"{ROOT}/build/{song}/vox"; take = next((f for f in (f"{vox}/p.as.wav", f"{vox}/p.sung.wav") if os.path.exists(f)), None)
    if not take: row["bad"].append("nothing was sung")
    else:
        g = subprocess.run([f"{ROOT}/.venv/bin/python", "tools/ear.py", "gate", take, "--song", src, "--line", "p", "--json", "--words"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        try:
            d = json.loads(g.stdout[g.stdout.index("{"):]); row["words"] = (d.get("numbers") or {}).get("words")
            row["bad"] += [f"{f['name']}: {f['says'][:110]}" for f in d.get("fails", []) if f.get("proven")]
            row["warn"] += [f"{f['name']} (a warning)" for f in d.get("fails", []) if not f.get("proven")]
        except Exception: row["bad"].append("the gate gave no answer: " + (g.stderr.strip().split("\n")[-1][:140] if g.stderr.strip() else f"exit {g.returncode}"))
        if row["words"] is not None and row["words"] < WORDS: row["bad"].append(f"only {row['words']:.0%} of the words heard back")
    return row, song


def main(a):
    cases = ALL if "--all" in a else QUICK; keep = "--keep" in a; rows = []; songs = []; t0 = time.time(); only = [int(x) for x in a if x.isdigit()]
    cases = [(k, c) for k, c in enumerate(cases, 1) if not only or k in only]
    print(f"{len(cases)} lines through ./nightingale sing, each in a copy of a starter; nothing plays and the current song is left alone")
    try:
        for k, (st, text, args) in cases:
            row, song = one(k, st, text, args); rows.append(row); songs.append(song)
            w = "words not read" if row["words"] is None else f"words {row['words']:.0%}"; f = "" if row["front"] is None else f", {row['front']:+.1f} dB against the band" + (f" (level {row['level']})" if row["level"] else "")
            print(f"{'!' if row['bad'] else ' '} {k:2d}  {st:8s} {row['args']:34s} \"{text}\": {'FAILS' if row['bad'] else 'passes'}, in {row['how']}{' (written slower by the command)' if row.get('cured') else ''}, {w}{f}, {row['seconds']:.0f} s")
            for b in row["bad"]: print(f"!       {b}")
            for b in dict.fromkeys(row["warn"]): print(f"        note: {b}")
    finally:
        if not keep:
            for s in songs: os.path.exists(f"{ROOT}/songs/{s}.song") and os.remove(f"{ROOT}/songs/{s}.song"); shutil.rmtree(f"{ROOT}/build/{s}", ignore_errors=True)
    bad = [r for r in rows if r["bad"]]
    print(f"{len(rows) - len(bad)} of {len(rows)} lines pass in {time.time() - t0:.0f} s" + ("" if not bad else f"; {len(bad)} fail: fix what the lines above name before anyone hears a new line"))
    return 1 if bad or len(rows) < len(cases) else 0


if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
