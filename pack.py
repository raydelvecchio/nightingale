"""Takes Nightingale into other music software.
pack.py sounds OUT_DIR [SET ...]   one-shots as WAV, plus an SFZ instrument per set (default: every set we made)
pack.py midi SONG OUT_DIR          one MIDI file per track, with its timing and loudness
Each sound in a set sits on its own key, starting at C1 (MIDI 36). The SFZ and MIDI files use the same keys."""
import glob, math, os, re, shutil, struct, sys

WORDS = {1: ["hard"], 2: ["soft", "hard"], 3: ["soft", "medium", "hard"], 4: ["softest", "soft", "medium", "hard"]}


def files(st):
    out = {}
    for f in glob.glob(f"sounds/{st}/*.wav"):
        m = re.fullmatch(r"(.+)-v(\d+)-(\d+)\.wav", os.path.basename(f))
        if m: out.setdefault(m[1], {}).setdefault(int(m[2]), []).append((int(m[3]), f))
    if not out: raise ValueError(f"no sound set '{st}'")
    return out


def keys(st): return {a: 36 + i for i, a in enumerate(sorted(files(st)))}


def sounds(out, *sets):
    sets = sets or [os.path.basename(d[:-1]) for d in sorted(glob.glob("recipes/*/"))]
    for st in sets:
        d = f"{out}/{st}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); k = keys(st); sfz = [f"// Nightingale {st}: keys " + ", ".join(f"{n}={a}" for a, n in k.items()), "<control> default_path=", "<global> loop_mode=one_shot ampeg_release=0.05 amp_veltrack=60"]; n = 0
        for art, vels in sorted(files(st).items()):
            vs = sorted(vels); L = len(vs); sfz.append(f"<group> key={k[art]} // {art}")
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


def midi(song, out):
    txt = open(f"songs/{song}.song").read(); bpm = float(re.search(r"^bpm\s+(\S+)", txt, re.M)[1]); shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    setof = {m[1]: m[2] for m in re.finditer(r"^track\s+(\S+)\s+kit\s.*?set=(\S+)", txt, re.M)}; ev, fixed = {}, {}
    for l in open(f"build/{song}/events.tsv"): t, at, ln, v, what = l.rstrip("\n").split("\t"); ev.setdefault(t, []).append((float(at), float(ln), float(v), what))
    for t, es in ev.items():
        names = keys(setof[t]) if t in setof else None; msg = []; used = {}
        for at, ln, v, what in es:
            if re.match(r"\d", what) and "." in what: ns = [round(69 + 12 * math.log2(float(h) / 440)) for h in what.split("+")]
            else: ns = [names[what] if names else fixed.setdefault(t, {}).setdefault(what, 36 + len(fixed[t]))]
            a = round(at * 120); b = max(a + 10, round((at + max(ln * .95, .1)) * 120)); vel = max(1, min(127, round(v * 100)))
            for n in ns: msg += [(a, 1, n, vel), (b, 0, n, 0)]; used[what] = n
        msg.sort(key=lambda m: (m[0], m[1])); nm = t.encode(); body = b"\0\xff\x03" + vlq(len(nm)) + nm + b"\0\xff\x51\x03" + round(6e7 / bpm).to_bytes(3, "big") + b"\0\xff\x58\x04\x04\x02\x18\x08"; last = 0
        for a, on, n, vel in msg: body += vlq(a - last) + bytes([0x90 if on else 0x80, n, vel]); last = a
        body += b"\0\xff\x2f\0"; open(f"{out}/{t}.mid", "wb").write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(body)) + body)
        if names or t in fixed: open(f"{out}/keys.txt", "a").write(f"{t}" + (f" (sound set {setof[t]})" if t in setof else "") + ": " + ", ".join(f"{n}={w}" for w, n in sorted(used.items(), key=lambda x: x[1])) + "\n")
    print(f"{len(ev)} MIDI files")


if __name__ == "__main__":
    try: {"sounds": sounds, "midi": midi}[sys.argv[1]](*sys.argv[2:])
    except (ValueError, KeyError) as e: print(e, file=sys.stderr); sys.exit(1)
