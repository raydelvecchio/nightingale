"""Keeps the guide and skill honest: every command, setting and layer must be documented, every recipe and song must build, and nothing to be committed names this computer or its owner."""
import glob, json, os, re, subprocess, sys
import forge

read = lambda p: open(p, encoding="utf8").read(); bad = []
K = ".claude/skills/nightingale/"; docs = read("GUIDE.md") + "".join(read(f) for f in glob.glob(K + "*.md")); sound = read(K + "sound-design.md"); guide = read("GUIDE.md"); cli, c = read("nightingale"), read("engine/tt.c")
has = lambda w, t: re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", t)
for m in re.findall(r"^  (?:async )?(\w+)\(", cli.split("const C:")[1], re.M):
    if m not in ("help", "stop_server") and not has(f"nightingale {m}", docs) and not re.search(rf"\| {m}\b", guide): bad.append(f"command '{m}' is not in the docs")
for w in re.findall(r"what === \"(list|fetch|add|chop|resample|pack)\"|\"(make|vary|keep|info|all)\"", cli): w = w[0] or w[1]; has(w, sound) or bad.append(f"'sound {w}' is not in sound-design.md")
tk = " ".join(re.findall(r'"([^"]*)"', c.split("static const char *TK =")[1].split(";")[0])).split(); sec = re.search(r'known\(&u->o, "([^"]*)"\)', c)[1].split(); kinds = re.search(r'strstr\(" (kick [^"]*)"', c)[1].split()
for w in {*tk, *sec, *kinds}: has(w, guide) or bad.append(f"song setting '{w}' is not in GUIDE.md")
for w in re.findall(r'!strcmp\(w, "(\w+)"\)', c): has(w, guide) or bad.append(f"song statement '{w}' is not in GUIDE.md")
vk = re.search(r"KEYS = \{([^}]*)\}", read("tools/voice.py"))[1]
for w in re.findall(r'"(\w+)"', vk): has(w, docs) or bad.append(f"voice setting '{w}' is not in the docs")
for w in {*forge.LAYER, *forge.OUT, *forge.KINDS, *forge.SHAPES, *(k for d in forge.KINDS.values() for k in d)}: has(w, sound) or bad.append(f"recipe word '{w}' is not in sound-design.md")
for f in glob.glob("recipes/*/*.txt"):
    try: forge.parse(read(f))
    except ValueError as e: bad.append(f"{f}: {e}")
for f in glob.glob(K + "*.md") + ["README.md", "AGENTS.md", "GUIDE.md"]:
    for l in re.findall(r"\]\((?!http)([^)#]+)\)", read(f)):
        if not os.path.exists(os.path.join(os.path.dirname(f), l)): bad.append(f"{f} links to missing {l}")
# the repository is public: nothing that would be committed may name this computer or its owner
me = {os.path.expanduser("~"): "the home folder of this computer", subprocess.run(["git", "config", "user.email"], capture_output=True, text=True).stdout.strip(): "the email of the git user"}
for f in subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True).stdout.split("\n"):
    if not f or not os.path.isfile(f) or os.path.getsize(f) > 3_000_000: continue
    try: t = read(f)
    except Exception: continue
    for w, what in me.items():
        if len(w) > 5 and w in t: bad.append(f"{f} holds {what}: take it out before it is committed")
def song(f):
    n = os.path.basename(f)[:-5]; out = f"build/doctor/{os.path.basename(os.path.dirname(f))}-{n}"; os.makedirs(out, exist_ok=True); r = subprocess.run(["bin/tt", f, out, f"build/{n}/vox"], capture_output=True, text=True)
    if r.returncode: return [f"{f}: {r.stderr.strip()}"]
    # every setting of the master line must come back from the renderer as written: one that is silently ignored (it happened, to tone and drive) fails here
    m = re.search(r"^master\s+(.*)$", read(f), re.M); want = dict(w.split("=", 1) for w in (m[1].split() if m else []) if "=" in w); got = json.load(open(out + "/info.json"))
    lost = [f"{f}: the master line says {k}={v} and the renderer read {got.get(k)!r}" for k, v in want.items() if k in ("drive", "punch", "ceil", "tone") and (got.get(k) != v if k == "tone" else abs(float(got.get(k, 1e9)) - float(v)) > .011)]
    wall = []  # a starter that asks for punch must have it: its drop is held to what released records of its kind measure, so an edit cannot turn the low end back into a wall or the hats into a hiss
    if f.startswith("starters") and float(want.get("punch", 0)) > 0 and want.get("tone"): import yardstick; wall = [f"{f}: {l}" for l in yardstick.held(out, {"house": "house", "techno": "techno"}.get(want["tone"], "heavy"))]
    return lost + wall + ([f"{f}: {l}" for l in r.stdout.splitlines() if l.startswith("!")] if f.startswith("starters") else [])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(3) as p: bad += sum(p.map(song, glob.glob("songs/*.song") + glob.glob("starters/*.song")), [])
# the reader that puts a track next to released records must still read the starters as they are written: bar line, sections, bass notes
import crate; bad += [f"tools/crate.py: {l[2:]}" for l in crate.prove({n: f"build/doctor/starters-{n}" for n in ("house", "dubstep")}, quiet=True)]
# the map stays whole: every tool is in AGENTS.md, by name
bad += [f"{f} is not in AGENTS.md: add it to 'Where things are'" for f in sorted(glob.glob("tools/*.py")) if f not in read("AGENTS.md")]
print("\n".join(bad) if bad else "all good: tools, docs, recipes and songs agree"); sys.exit(bool(bad))
