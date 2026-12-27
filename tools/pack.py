"""Takes Nightingale into other music software.
pack.py sounds OUT_DIR [SET ...]   one-shots as WAV, plus an SFZ instrument per set (default: every set we made)
pack.py midi SONG OUT_DIR          one MIDI file per track, plus the whole arrangement with tempo and section markers
pack.py sheet SONG OUT_DIR         every track's settings in the words a DAW uses, as text and JSON
Each sound in a set sits on its own key, starting at C1 (MIDI 36). The SFZ and MIDI files use the same keys."""
import glob, json, math, os, re, shutil, struct, sys

WORDS = {1: ["hard"], 2: ["soft", "hard"], 3: ["soft", "medium", "hard"], 4: ["softest", "soft", "medium", "hard"]}


def files(st):
    out = {}
    for f in glob.glob(f"sounds/{st}/*.wav"):
        m = re.fullmatch(r"(.+)-v(\d+)-(\d+)\.wav", os.path.basename(f))
        if m: out.setdefault(m[1], {}).setdefault(int(m[2]), []).append((int(m[3]), f))
    if not out: raise ValueError(f"no sound set '{st}'")
    return out


def keys(st):
    if all(re.fullmatch(r"n\d+", a) for a in files(st)): return {a: int(a[1:]) for a in files(st)}  # a playable instrument keeps its real notes
    return {a: 36 + i for i, a in enumerate(sorted(files(st)))}


def span(k, art):
    """A drum answers one key; an instrument's note also covers its neighbours up to halfway."""
    if not all(re.fullmatch(r"n\d+", a) for a in k): return k[art], k[art]
    v = sorted(k.values()); i = v.index(k[art]); return (0 if i == 0 else (v[i - 1] + v[i]) // 2 + 1), (127 if i + 1 == len(v) else (v[i] + v[i + 1]) // 2)


def sounds(out, *sets):
    sets = sets or [os.path.basename(d[:-1]) for d in sorted(glob.glob("recipes/*/"))]
    for st in sets:
        d = f"{out}/{st}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); k = keys(st); sfz = [f"// Nightingale {st}: keys " + ", ".join(f"{n}={a}" for a, n in k.items()), "<control> default_path=", "<global> loop_mode=one_shot ampeg_release=0.05 amp_veltrack=60"]; n = 0
        for art, vels in sorted(files(st).items()):
            vs = sorted(vels); L = len(vs); lo_, hi_ = span(k, art); sfz.append(f"<group> lokey={lo_} hikey={hi_} pitch_keycenter={k[art]}" + (" loop_mode=no_loop ampeg_release=0.3" if hi_ > lo_ else "") + f" // {art}")
            for i, v in enumerate(vs):
                lo, hi = (i * 127 // L) + 1, (i + 1) * 127 // L
                for r, (take, f) in enumerate(sorted(vels[v])):
                    w = f"{art} {WORDS.get(L, [str(q) for q in range(1, L + 1)])[i]} {r + 1}.wav"; shutil.copy(f, f"{d}/{w}"); n += 1
                    sfz.append(f"<region> sample={w} lovel={lo} hivel={hi} seq_length={len(vels[v])} seq_position={r + 1}")
        sfz[1] = ""; open(f"{d}/{st}.sfz", "w").write("\n".join(x for x in sfz if x) + "\n"); print(f"{st}: {len(k)} sounds, {n} WAVs")


def vlq(n):
    b = [n & 127]
    while n := n >> 7: b.append(n & 127 | 128)
    return bytes(reversed(b))


def head(kind, n): return b"MThd" + struct.pack(">IHHH", 6, kind, n, 480)
def chunk(body): body += b"\0\xff\x2f\0"; return b"MTrk" + struct.pack(">I", len(body)) + body
def tempo(bpm): return b"\0\xff\x51\x03" + round(6e7 / bpm).to_bytes(3, "big") + b"\0\xff\x58\x04\x04\x02\x18\x08"


def track(name, msg, bpm):
    nm = name.encode(); body = b"\0\xff\x03" + vlq(len(nm)) + nm + (tempo(bpm) if bpm else b""); last = 0
    for a, on, n, vel in sorted(msg, key=lambda m: (m[0], m[1])): body += vlq(a - last) + bytes([0x90 if on else 0x80, n, vel]); last = a
    return chunk(body)


def midi(song, out):
    txt = open(f"songs/{song}.song").read(); bpm = float(re.search(r"^bpm\s+(\S+)", txt, re.M)[1]); shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    setof = {m[1]: m[2] for m in re.finditer(r"^track\s+(\S+)\s+kit\s.*?set=(\S+)", txt, re.M)}; ev, fixed, chunks = {}, {}, []
    for l in open(f"build/{song}/events.tsv"): t, at, ln, v, what = l.rstrip("\n").split("\t"); ev.setdefault(t, []).append((float(at), float(ln), float(v), what))
    for t, es in ev.items():
        names = keys(setof[t]) if t in setof else None; msg = []; used = {}
        for at, ln, v, what in es:
            if re.match(r"\d", what) and "." in what: ns = [round(69 + 12 * math.log2(float(h) / 440)) for h in what.split("+")]
            else: ns = [names[what] if names else fixed.setdefault(t, {}).setdefault(what, 36 + len(fixed[t]))]
            a = round(at * 120); b = max(a + 10, round((at + max(ln * .95, .1)) * 120)); vel = max(1, min(127, round(v * 100)))
            for n in ns: msg += [(a, 1, n, vel), (b, 0, n, 0)]; used[what] = n
        body = track(t, msg, bpm); chunks.append((t, track(t, msg, 0))); open(f"{out}/{t}.mid", "wb").write(head(0, 1) + body)
        if names or t in fixed: open(f"{out}/keys.txt", "a").write(f"{t}" + (f" (sound set {setof[t]})" if t in setof else "") + ": " + ", ".join(f"{n}={w}" for w, n in sorted(used.items(), key=lambda x: x[1])) + "\n")
    d = json.load(open(f"build/{song}/info.json")); cond = tempo(bpm); last = 0
    for x in d["sections"]: at = x["bar"] * 1920; nm = x["name"].encode(); cond += vlq(at - last) + b"\xff\x06" + vlq(len(nm)) + nm; last = at
    order = {t["name"]: i for i, t in enumerate(d["tracks"])}; chunks.sort(key=lambda c: order[c[0]])
    open(f"{out}/_arrangement.mid", "wb").write(head(1, len(chunks) + 1) + chunk(cond) + b"".join(c for _, c in chunks)); print(f"{len(ev)} MIDI files and _arrangement.mid")


def sheet(song, out):
    txt = open(f"songs/{song}.song").read(); d = json.load(open(f"build/{song}/info.json")); bpm = d["bpm"]; step = 15000 / bpm; tracks = []; os.makedirs(out, exist_ok=True)
    say = {"gain": "volume {} dB", "pan": "pan {} (-1 left, 1 right)", "hp": "high-pass filter {} Hz", "lp": "low-pass filter {} Hz", "drive": "saturation amount {}", "crush": "sample rate reduced to {} Hz", "wow": "tape wobble {} ms", "wave": "oscillator {}", "uni": "{} unison voices", "det": "detune {} cents", "sub": "sine sub level {}", "cut": "filter cutoff {} Hz", "res": "filter resonance {} (0-1)", "env": "filter envelope {} octaves", "fd": "filter decay {} s", "a": "attack {} s", "d": "decay {} s", "s": "sustain {}", "r": "release {} s", "gate": "note length x{}", "glide": "glide {} s", "loose": "random timing up to {} ms", "push": "{} ms late (minus is early)", "vary": "random tone change per hit {}", "drift": "slow filter drift {} octaves", "pitch": "pitch {} semitones", "set": "sounds from the {} folder", "width": "stereo width {}", "fm": "FM amount {}", "ratio": "FM ratio {}", "tune": "tuned to {} Hz", "decay": "decay {} s", "tone": "tone {} Hz", "lfo": "filter LFO every {} sixteenths", "lfoamt": "LFO depth {} octaves", "loop": "looped", "trigger": "drives the sidechain", "len": "{} bars long"}
    for l in txt.splitlines():
        w = l.split()
        if len(w) < 3 or w[0] != "track": continue
        o = dict(x.split("=", 1) for x in w[3:]); words = [say[k].format(v) for k, v in o.items() if k in say]
        if "duck" in o: words.append(f"sidechain from the kick: dips {-20 * math.log10(max(.01, 1 - float(o['duck']))):.0f} dB, back in {float(o.get('rel', .18)) * 1000:.0f} ms")
        if "dly" in o: words.append(f"ping-pong delay: send {o['dly']}, {float(o.get('dtime', 3)) * step:.0f} ms ({o.get('dtime', 3)} sixteenths), feedback {o.get('dfb', .4)}")
        if "rev" in o: words.append(f"reverb: send {o['rev']}, about {.35 + 1.6 * float(o.get('size', .5)):.1f} s")
        tracks.append(dict(name=w[1], kind=w[2], settings=o, in_words=words))
    g = re.search(r"^groove\s+(.+)$", txt, re.M); sw = re.search(r"^swing\s+(\S+)", txt, re.M)
    json.dump(dict(title=d["title"], bpm=bpm, key=d["key"], swing=float(sw[1]) if sw else 50, groove_ms=[float(x) for x in g[1].split()] if g else [0] * 16, sections=d["sections"], tracks=tracks), open(f"{out}/settings.json", "w"), indent=1)
    L = [d["title"], f"{bpm:g} BPM, {d['key']}, swing {sw[1] if sw else 50}%", "", "SECTIONS"] + [f"  bar {s['bar'] + 1:<4} {s['name']} ({s['bars']} bars)" for s in d["sections"]] + ["", "TRACKS"]
    for t in tracks: L += [f"  {t['name']} ({t['kind']})"] + [f"      {x}" for x in t["in_words"]]
    open(f"{out}/settings.txt", "w").write("\n".join(L) + "\n")
    open(f"{out}/START HERE.txt", "w").write(f"""{d['title']}: {bpm:g} BPM, {d['key']}

ABLETON LIVE
1. Set the tempo to {bpm:g}. Drag everything in "stems" into an empty Arrangement at 1.1.1, holding Cmd (Ctrl on Windows) to get one track each. Turn Warp off on the clips.
2. For editable parts, drag midi/_arrangement.mid in at 1.1.1 and import its tempo if asked.
3. For the drums, drop a Drum Rack on a MIDI track and drag that sound folder's "hard" WAVs onto it, starting at C1. midi/keys.txt says which key is which sound.

FL STUDIO
1. Set the tempo to {bpm:g}. Drag the stems into the Playlist at bar 1.
2. For editable parts, use File > Import > MIDI file and choose midi/_arrangement.mid.
3. Drag WAVs from "sounds" into the Channel Rack or FPC.

KEEPING THE HUMAN FEEL
Each sound folder has an SFZ instrument with every loudness layer and alternate take. An SFZ player plugin (sforzando is free) loads it on the same keys as the MIDI.

SETTINGS
settings.txt lists every track's volume, filters, sidechain, delay and reverb, so you can rebuild it with your own plugins.
Stems include their effects, come before mastering and are 6 dB down. The MIDI already has the swing and loose timing.
""")
    print(f"settings for {len(tracks)} tracks")


if __name__ == "__main__":
    try: {"sounds": sounds, "midi": midi, "sheet": sheet}[sys.argv[1]](*sys.argv[2:])
    except (ValueError, KeyError) as e: print(e, file=sys.stderr); sys.exit(1)
