"""Crate: what a whole collection of released records does from its first bar to its last, so a new track can be built the way they are.
crate.py scan DIR...        list the audio under these folders by the genre, tempo and key written in each file (prints counts, never a name)
crate.py dig [N]            every house record of the list, bar by bar: kick, bass, top, the notes of the bass, the harmony (N processes, 4 unless given)
crate.py strip [K]          K records as one line of letters each, a letter for a bar: to check by eye that the bars are read right
crate.py voices RECORD      where a voice sings in each track, from the record of an earlier search for singing (optional: the report then says where voices sit)
crate.py report             what the records have in common -> tools/crate.json (numbers only) and a table
crate.py show [FAMILY...]   the table again (families: tech house melodic afro deep bass untagged)
crate.py song NAME [FAMILY] a rendered song from its first bar to its last, next to the records: the last part of ./nightingale check
crate.py prove              the reader against the house and dubstep starters, whose bars and notes are written down: run it after any change to the reading
Nothing a record is called is kept anywhere: what each one measured stays on this computer in refs/crate/ under a number."""
import hashlib, json, os, subprocess, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__)); LOCAL = os.path.join(HERE, "..", "refs", "crate"); LIST = os.path.join(LOCAL, "library.json"); DUG = os.path.join(LOCAL, "dug"); TABLE = os.path.join(HERE, "crate.json")
sys.path.insert(0, HERE)
import yardstick as Y
SR = Y.SR
EB = ((30, 60), (60, 150), (150, 500), (500, 2000), (2000, 6000), (6000, 16000)); EBN = ("sub", "bass", "lowmid", "mid", "pres", "top")  # the six bands whose energy is kept for every 16th
CLEAR = 1.6  # a beat's bass note counts as read when its strongest pitch stands this far over the middle of all the pitches tried
AUDIO = (".mp3", ".m4a", ".aiff", ".aif", ".wav", ".flac")
# the genre written in a file -> the family it is counted in. A file without one is judged by what it measures (house when the kick is on every beat at 116 to 134 BPM)
STYLES = {"tech house": "tech", "minimal / deep tech": "tech", "house": "house", "funky house": "house", "jackin house": "house", "nu disco / disco": "house", "bass house": "bass", "future house": "bass", "electro house": "bass",
          "deep house": "deep", "organic house / downtempo": "deep", "afro house": "afro", "melodic house & techno": "melodic", "progressive house": "melodic", "indie dance": "melodic"}
ident = lambda p: hashlib.sha1(os.path.abspath(p).encode()).hexdigest()[:10]


def scan(*roots):
    import collections
    from concurrent.futures import ThreadPoolExecutor
    files = [os.path.join(d, f) for root in roots for d, _, fs in os.walk(os.path.expanduser(root)) for f in fs if f.lower().endswith(AUDIO) and not f.startswith("._")]
    def tag(p):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:format_tags=genre,TBPM,bpm,BPM,TKEY,initialkey,key,title,artist", "-of", "json", p], capture_output=True, text=True)
        try: j = json.loads(r.stdout)["format"]
        except Exception: return None
        t = {k.lower(): v for k, v in (j.get("tags") or {}).items()}
        try: b = float(t.get("tbpm") or t.get("bpm") or 0)
        except ValueError: b = 0
        same = (t.get("artist", "") + "|" + t["title"]).lower().strip() if t.get("title") else os.path.splitext(os.path.basename(p))[0].lower()  # the same track found in two folders is counted once
        return dict(path=p, genre=(t.get("genre") or "").strip(), seconds=round(float(j.get("duration") or 0), 1), bpm=b, key=(t.get("tkey") or t.get("initialkey") or t.get("key") or "").strip(), same=hashlib.sha1(same.encode()).hexdigest()[:12])
    with ThreadPoolExecutor(6) as ex: rows = [r for r in ex.map(tag, files) if r]
    seen = {}
    for r in sorted(rows, key=lambda r: -r["seconds"]):
        k = seen.setdefault((r["same"], round(r["seconds"] / 3)), r)
        if k is not r: k.setdefault("also", []).append(r["path"])  # the other places the same track lies
    rows = list(seen.values()); os.makedirs(LOCAL, exist_ok=True); json.dump(rows, open(LIST, "w"))
    print(f"{len(files)} audio files, {len(rows)} different tracks; {sum(1 for r in rows if r['bpm'])} with a tempo written in them, {sum(1 for r in rows if r['key'])} with a key")
    for k, v in collections.Counter(r["genre"] or "(no genre written)" for r in rows).most_common(40): print(f"{v:5d}  {k}  {'-> ' + STYLES[k.lower()] if k.lower() in STYLES else ''}")


def voices(record):
    """Where a voice sings in each listed file, from a record of an earlier search for singing: one JSON row a line with `path` and `regions` ([[start s, end s, ...], ...]),
    and `status` starting with "skip: no singing" for a file searched and found to have none (research/voice/tools/corpus.py writes such a record). Kept in refs/crate/sung.json under each file's number."""
    R = {}
    for l in open(record):
        j = json.loads(l)
        if j.get("regions"): R[j["path"]] = [[q[0], q[1]] for q in j["regions"]]
        elif str(j.get("status", "")).startswith("skip: no singing"): R[j["path"]] = []
    out = {}
    for r in json.load(open(LIST)):
        for p in [r["path"]] + r.get("also", []):
            if p in R: out[ident(r["path"])] = R[p]; break
    json.dump(out, open(os.path.join(LOCAL, "sung.json"), "w")); print(f"{len(out)} of the listed tracks were searched for singing: {sum(1 for v in out.values() if v)} have some, {sum(1 for v in out.values() if not v)} have none")


def read(x, bpm, a0, i0):
    """Every 16th of a stereo signal, counted from sample a0 (a 16th line; i0 is the 16th where the drop was found, which lies on a beat): energy in six bands, how hard the low end,
    the mids and the top hit, the note of the bass, and for every beat the energy of the twelve notes."""
    m = x.mean(1); T16 = 15 / bpm * SR; ns = int((len(m) - a0) / T16) - 1; edge = np.maximum(0, (a0 + np.arange(ns + 1) * T16)).astype(np.int64); E = np.zeros((ns, 6), np.float32)
    for k, (lo, hi) in enumerate(EB): c = np.concatenate([[0.], np.cumsum(sosfiltfilt(butter(4, [lo, hi], "band", fs=SR, output="sos"), m) ** 2)]); E[:, k] = (c[edge[1:]] - c[edge[:-1]]) / T16
    c = np.concatenate([[0.], np.cumsum(m ** 2)]); A = ((c[edge[1:]] - c[edge[:-1]]) / T16).astype(np.float32)
    d = x[:, 0] - x[:, 1]; c = np.concatenate([[0.], np.cumsum(d ** 2)]); W = ((c[edge[1:]] - c[edge[:-1]]) / T16 / 4).astype(np.float32)  # the side, for how wide each bar is
    O = Y.onsets(m); S = np.zeros((ns, 3), np.float32); a, z = int(.03 * SR / Y.H), int(.055 * SR / Y.H)
    for k, name in enumerate(("low", "mid", "top")):
        o = O[name]
        for q in range(ns):
            g = (a0 + q * T16) / Y.H; w = o[max(0, int(g) - a): int(g) + z]
            if len(w): S[q, k] = w.max()
    # the note of the bass on every beat, read between the kicks (the off-beat 8th to the next beat): the pitch whose first six harmonics are strongest from 30 to 700 Hz.
    # The fundamental alone cannot be read: a 16th lasts an eighth of a second and a semitone down there is 3 Hz wide. On tracks whose notes are written down this reads the written note on 9 beats of 10.
    q = 16; lp = sosfiltfilt(butter(4, [30, 700], "band", fs=SR, output="sos"), m)[::q]; sr = SR / q; p4 = i0 % 4; nbt = (ns - p4) // 4; n = int(2 * T16 / q); pad = 4096; fq = np.fft.rfftfreq(pad, 1 / sr)
    cand = 440 * 2 ** ((np.arange(240, 460) / 10 - 69) / 12); cand = cand[(cand >= 36) & (cand <= 112)]; at = np.clip(((a0 + (p4 + 4 * np.arange(nbt) + 2) * T16) / q).astype(int), 0, max(0, len(lp) - n - 1))
    X = np.sqrt(np.abs(np.fft.rfft(lp[at[:, None] + np.arange(n)[None, :]] * np.hanning(n), pad, axis=1))); sal = sum(np.stack([np.interp(cand * h, fq, X[k]) for k in range(nbt)]) / np.sqrt(h) for h in range(1, 7))
    f0 = cand[np.argmax(sal, axis=1)].astype(np.float32); clear = (sal.max(1) / (np.median(sal, axis=1) + 1e-12)).astype(np.float32)
    # the harmony of every beat: energy of the twelve notes from 130 to 2000 Hz, three quarters of a second around the middle of the beat
    mm = m[::4]; n = 8192; bi = np.clip(((a0 + (p4 + 4 * np.arange(nbt) + 2) * T16) / 4).astype(int) - n // 2, 0, max(0, len(mm) - n - 1)); fq = np.fft.rfftfreq(n, 4 / SR); ok = (fq > 130) & (fq < 2000)
    pc = np.round(12 * np.log2(fq[ok] / 440) + 69).astype(int) % 12; C = np.zeros((nbt, 12), np.float32); win = np.hanning(n)
    for b0 in range(0, nbt, 128):
        P = np.abs(np.fft.rfft(mm[bi[b0: b0 + 128, None] + np.arange(n)[None, :]] * win, axis=1))[:, ok] ** 2
        for t in range(12): C[b0: b0 + 128, t] = P[:, pc == t].sum(1)
    return dict(bpm=bpm, first16=i0, lead=a0 / SR, E=E, A=A, W=W, S=S, f0=f0, clear=clear, C=C)


def one(job):
    """One record: the yardstick finds its tempo, its beat and its drop, and every 16th of it is read."""
    path, tag = job
    try:
        x = Y.decode(path); s0, bpm = Y.find(x, Y.tempo(x.mean(1), tag=tag)); T16 = 15 / bpm * SR; drop, steps = Y.measure(x, s0, bpm)  # the yardstick's reading of the loudest 16 bars goes along
        i0 = int(s0 / T16); a0 = s0 - i0 * T16
        if (len(x) - a0) / T16 < 16 * 48: return ident(path), "under 48 bars"
        os.makedirs(DUG, exist_ok=True); np.savez_compressed(os.path.join(DUG, ident(path) + ".npz"), drop=json.dumps(dict(drop, steps=steps)), **read(x, bpm, a0, i0)); return ident(path), ""
    except Exception as e: return ident(path), str(e)[:80] or type(e).__name__


def family(r):
    """the family a listed file is counted in, from the genre written in it; '?' when none is written"""
    return STYLES.get(r["genre"].lower(), "?" if not r["genre"] else "")


def dig(procs=4):
    from concurrent.futures import ProcessPoolExecutor
    rows = [r for r in json.load(open(LIST)) if family(r) and 150 <= r["seconds"] <= 720]; have = {f[:-4] for f in os.listdir(DUG)} if os.path.isdir(DUG) else set()
    jobs = [(r["path"], r["bpm"]) for r in rows if ident(r["path"]) not in have]; ok = bad = 0; why = {}
    print(f"{len(rows)} records to read bar by bar, {len(rows) - len(jobs)} already read", flush=True)
    with ProcessPoolExecutor(procs) as ex:
        for i, (_, err) in enumerate(ex.map(one, jobs)):
            ok += not err; bad += bool(err); why[err] = why.get(err, 0) + 1
            if (i + 1) % 25 == 0: print(f"  {i + 1} of {len(jobs)}", flush=True)
    print(f"read {ok}, could not read {bad}: " + ", ".join(f"{v} {k}" for k, v in why.items() if k))


def spans(mask):
    """runs of True: (start, length)"""
    out = []; i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]: j += 1
            out.append((i, j - i)); i = j
        else: i += 1
    return out


def bars(z, known=None):
    """What each bar of a read record is: is the kick on its four beats, is there bass between them, how loud is it. Everything is read against the record's own drop.
    The bar line is not taken from the drop finder, which lands a beat or two early when a fill leads into the drop: it is where the kick comes back after a break,
    and those returns vote (a rendered song knows its own bar line: known=0)."""
    S = z["S"].astype(np.float64); i0 = int(z["first16"]); p4 = i0 % 4; ns = len(S); nbt = (ns - p4) // 4; kb = S[p4: p4 + 4 * nbt: 4, 0]; d0 = (i0 - p4) // 4  # the low end's hit on every beat; d0 is the beat where the drop was found
    ref = np.median(kb[d0: d0 + 64]) + 1e-9; on = kb > .35 * ref; A = z["A"].astype(np.float64); lvb = 10 * np.log10(A[p4: p4 + 4 * nbt].reshape(nbt, 4).mean(1) + 1e-12); lvb -= np.median(lvb[d0: d0 + 64])
    for s, n in spans(~on):
        if n == 1 and 0 < s < nbt - 1: on[s] = True  # one beat without a kick is a fill
    back = [(s, n) for s, n in spans(on) if n >= 16 and s >= 8 and (lvb[max(0, s - 64): s] > -30).any()]; vote = np.zeros(4); w8 = {}
    for s, n in back: gap = next((m for q, m in spans(~on) if q + m == s), 0); vote[s % 4] += min(gap, 64) + 1; w8[s] = min(gap, 64) + 1
    beta = int(np.argmax(vote)) if vote.sum() else d0 % 4
    if known is not None: beta = known
    start = p4 + 4 * beta; nb = (ns - start) // 16; sl = slice(start, start + nb * 16); E = z["E"].astype(np.float64)[sl].reshape(nb, 16, 6); S = S[sl].reshape(nb, 16, 3); A = A[sl].reshape(nb, 16); first = int(round((d0 - beta) / 4))
    ret = sorted({(s - beta) // 4 for s in w8 if (s - beta) % 4 == 0}); near = [q for q in ret if abs(q - first) <= 2]
    if near: first = min(near, key=lambda q: abs(q - first))  # the drop is the kick's return next to where the finder landed
    first = max(0, min(first, nb - 16)); dr = slice(first, first + 16); beat = S[:, ::4, 0]; kicks = (beat > .35 * (np.median(beat[dr]) + 1e-9)).sum(1)  # on how many of the four beats the low end hits as it does in the drop
    late = [2, 3, 6, 7, 10, 11, 14, 15]; low = E[:, :, :2].sum(2); B = 10 * np.log10(low[:, late].mean(1) + 1e-12); B -= np.median(B[dr])  # the low end in the second half of each beat, where a kick has died away: the bass
    lv = 10 * np.log10(A.mean(1) + 1e-12); lv -= np.median(lv[dr]); top = 10 * np.log10(E[:, :, 5].mean(1) + 1e-12); top -= np.median(top[dr])
    kind = np.where(kicks >= 3, np.where(B > -9, "F", "D"), np.where(lv < -30, "_", np.where(B > -9, "b", ".")))  # F full: kick and bass. D drums: kick without bass. b: bass without kick. . neither. _ silence
    nc = (len(z["C"]) - beta) // 4; C = np.zeros((nb, 12)); C[: min(nb, nc)] = z["C"].astype(np.float64)[beta: beta + 4 * nc].reshape(nc, 4, 12).sum(1)[:nb]
    perbeat = lambda v: np.concatenate([v[beta: beta + 4 * nc], np.zeros(max(0, 4 * (nb - nc)))])[: 4 * nb].reshape(nb, 4)
    return dict(nb=nb, first=first, kind=kind, kicks=kicks, bass=B, level=lv, top=top, E=E, S=S, A=A, C=C, f0=perbeat(z["f0"].astype(np.float64)), clear=perbeat(z["clear"].astype(np.float64)), t0=float(z["lead"]) + start * 15 / float(z["bpm"]), sure=bool(vote.sum()), returns=ret)


def keytag(t):
    """the key written in a file -> (its first note 0-11 from C, True when minor). DJ software writes 8A, 1m or Am."""
    import re
    t = t.strip(); q = re.fullmatch(r"(\d{1,2})([ABmd])", t)
    if q: n = int(q[1]); minor = q[2] in "Am"; base = 8 if q[2] in "AB" else 9; pc = (base + 7 * (n - 1)) % 12; return ((pc if minor else pc + 3) % 12, minor)
    q = re.fullmatch(r"([A-Ga-g])([#b♯♭]?)\s*(m|min|minor|maj|major|M)?", t)
    if not q: return None
    pc = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[q[1].lower()] + (1 if q[2] in ("#", "♯") else -1 if q[2] in ("b", "♭") else 0); return (pc % 12, q[3] in ("m", "min", "minor"))


def facts(z, sung=None, key=None, known=None):
    """One record as numbers: how it is laid out, how its phrases end, what changes from phrase to phrase, the build, the bass line, the harmony, where the voice sings."""
    b = bars(z, known); kind, nb, first, E, S = b["kind"], b["nb"], b["first"], b["E"], b["S"]; bpm = float(z["bpm"]); r = dict(sure=b["sure"]); kc = b["kicks"]
    live = np.where(kind != "_")[0]
    if not len(live): return None
    a, e = int(live[0]), int(live[-1]) + 1; kick = np.isin(kind, ("F", "D")); k = kick.copy()
    for s, n in spans(~kick):
        if n <= 2 and s > a and s + n < e: k[s: s + n] = True  # a bar or two without the kick inside a groove is a fill, not a break
    ks = np.where(k[a:e])[0] + a
    if len(ks) < 16 or first + 16 > nb: return None
    r["four"] = float((kc[first: first + 16] >= 4).mean())  # the share of the drop's bars with a kick on all four beats
    r["bpm"] = bpm; r["bars"] = e - a; r["minutes"] = (e - a) * 240 / bpm / 60; r["kick_in"] = int(ks[0] - a); r["kick_out"] = int(e - 1 - ks[-1])
    bassy = b["bass"] > -9; full = kind == "F"; r["bass_in"] = int(np.argmax(bassy[a:e])); r["full_in"] = int(np.argmax(full[a:e]))
    br = [(s, n) for s, n in spans(~k) if s > ks[0] and s + n <= ks[-1] and n >= 4]; r["breaks"] = len(br); r["break_share"] = sum(n for _, n in br) / (e - a); r["break_long"] = max((n for _, n in br), default=0)
    r["break_first_at"] = br[0][0] - a if br else None; r["break_lens"] = [n for _, n in br]; r["full_share"] = float(full[a:e].mean()); r["drum_share"] = float((kind[a:e] == "D").mean())
    r["drop_at"] = first - a; r["drop_at_min"] = (first - a) * 240 / bpm / 60; r["drop_at_share"] = (first - a) / (e - a)
    gr = [(s, n) for s, n in spans(k) if n >= 8 and s >= a]; r["groove_lens"] = [n for _, n in gr]; r["groove_long"] = max(n for _, n in gr) if gr else 0
    cuts = [ks[0]] + [v for s, n in br for v in (s, s + n)] + [ks[-1] + 1]; r["form"] = [int(ks[0] - a)] + [int(cuts[i + 1] - cuts[i]) for i in range(len(cuts) - 1)] + [int(e - 1 - ks[-1])]  # bars before the kick; kick, break, kick, ...; bars after it
    nk = 0
    while nk < first - a and not k[first - 1 - nk]: nk += 1
    r["break_before_drop"] = nk  # bars without the kick straight before the biggest drop
    # phrases of 8 bars, counted from where each groove begins. Where a groove loses a kick for one bar, which bar of the phrase is it?
    where = np.zeros(8, int)
    for s, n in gr:
        for i in range(s + 1, s + n - 1):
            if kc[i] < 4 and kc[i - 1] >= 4 and kc[i + 1] >= 4: where[(i - s) % 8] += 1
    r["fill_where"] = [int(v) for v in where]
    # how a phrase ends: its last bar against its first six
    blocks = [(i, ((i - s) // 8) % 2 == 1, s) for s, n in gr for i in range(s, s + n - 7, 8) if kick[i: i + 6].sum() >= 5]; L = 10 * np.log10(E.mean(1) + 1e-12); thr = .3 * np.percentile(S[first: first + 16, :, 1], 95); hits = (S[:, :, 1] > thr).sum(1); lowdb = 10 * np.log10(E[:, :, :2].sum(2).mean(1) + 1e-12)
    if len(blocks) >= 4:
        B = [i for i, _, _ in blocks]; last = np.array([kc[i + 7] for i in B]); six = np.array([kc[i + 5] for i in B]); is16 = np.array([q for _, q, _ in blocks])
        r["end8_kick"] = float((last < 4).mean()); r["end8_kick_gone"] = float((last <= 1).mean()); r["body_kick"] = float((six < 4).mean()); r["end4_kick"] = float(np.mean([kc[i + 3] < 4 for i in B]))
        if is16.any() and (~is16).any(): r["end16_kick"] = float((last[is16] < 4).mean()); r["end8only_kick"] = float((last[~is16] < 4).mean())
        r["end8_roll"] = float(np.mean([hits[i + 7] - np.median(hits[i: i + 6]) >= 3 for i in B])); r["body_roll"] = float(np.mean([hits[i + 5] - np.median(hits[i: i + 5]) >= 3 for i in B]))
        r["end8_top"] = float(np.mean([abs(L[i + 7, 5] - np.median(L[i: i + 6, 5])) >= 2 for i in B])); r["body_top"] = float(np.mean([abs(L[i + 5, 5] - np.median(L[i: i + 5, 5])) >= 2 for i in B]))
        r["end8_low"] = float(np.mean([lowdb[i + 7] - np.median(lowdb[i: i + 6]) <= -3 for i in B])); r["body_low"] = float(np.mean([lowdb[i + 5] - np.median(lowdb[i: i + 5]) <= -3 for i in B]))
        r["end8_any"] = float(np.mean([kc[i + 7] < 4 or hits[i + 7] - np.median(hits[i: i + 6]) >= 3 or abs(L[i + 7, 5] - np.median(L[i: i + 6, 5])) >= 2 or lowdb[i + 7] - np.median(lowdb[i: i + 6]) <= -3 for i in B]))
        r["body_any"] = float(np.mean([kc[i + 5] < 4 or hits[i + 5] - np.median(hits[i: i + 5]) >= 3 or abs(L[i + 5, 5] - np.median(L[i: i + 5, 5])) >= 2 or lowdb[i + 5] - np.median(lowdb[i: i + 5]) <= -3 for i in B]))
        # what changes from one phrase to the next inside a groove: the level of each of the six bands, the first six bars of each
        pairs = [(i, j, q) for (i, _, s1), (j, q, s2) in zip(blocks, blocks[1:]) if j == i + 8 and s1 == s2]
        if len(pairs) >= 3:
            d = np.array([np.median(L[j: j + 6], 0) - np.median(L[i: i + 6], 0) for i, j, _ in pairs]); ch = np.abs(d).max(1) >= 2; r["change8"] = float(ch.mean()); r["change8_bands"] = [float(v) for v in (np.abs(d) >= 2).mean(0)]
            at16 = np.array([not q for _, _, q in pairs])  # the phrase that begins is the first of a pair: a 16-bar line
            if at16.any() and (~at16).any(): r["change16"] = float(ch[at16].mean()); r["change8only"] = float(ch[~at16].mean())
            r["still_bars"] = 8 * (1 + max((n for _, n in spans(~ch)), default=0))  # the longest stretch of groove in which no band moves by 2 dB
    # the 8 bars before the biggest drop
    if first - a >= 8:
        top = b["top"]; A = b["A"]; dl = 10 * np.log10(A[first: first + 16].mean() + 1e-12); r["build_top"] = float(top[first - 2: first].mean() - top[first - 8: first - 6].mean()); r["build_roll"] = float(hits[first - 2: first].mean() - hits[first - 8: first - 6].mean())
        r["build_low"] = float(lowdb[first - 4: first].mean() - np.median(lowdb[first: first + 16])); r["build_last_beat"] = float(10 * np.log10(A[first - 1, 12:].mean() + 1e-12) - dl); r["build_last_half"] = float(10 * np.log10(A[first - 1, 8:].mean() + 1e-12) - dl)
        r["build_level"] = float(10 * np.log10(A[first - 8: first].mean() + 1e-12) - dl); nq = 0
        while nq < 8 and not kick[first - 1 - nq]: nq += 1
        r["build_nokick"] = nq; r["build_curve"] = [float(b["level"][first - 8 + i]) for i in range(8)]; r["build_topcurve"] = [float(top[first - 8 + i]) for i in range(8)]
    # the bass of the drop: where it sounds inside the beat, and its notes, read once a beat between the kicks
    low = E[first: first + 16, :, :2].sum(2).reshape(16, 4, 4).mean((0, 1)); r["bass_s1"], r["bass_s2"], r["bass_s3"] = (float(10 * np.log10(low[i] / low[0])) for i in (1, 2, 3))
    f0 = b["f0"][first: first + 16]; cl = b["clear"][first: first + 16]; lb = E[first: first + 16, :, :3].sum(2).reshape(16, 4, 4)[:, :, 2:].mean(2); ok = (cl > CLEAR) & (lb > .06 * np.median(lb)); n = np.round(69 + 12 * np.log2(np.maximum(f0, 1) / 440)).astype(int); r["bass_read"] = float(ok.mean())
    if ok.sum() >= 24:
        cnt = np.bincount(n[ok] % 12, minlength=12) / ok.sum(); root = int(np.argmax(cnt)); r["bass_root"] = root; r["bass_root_share"] = float(cnt[root]); r["bass_notes"] = int((cnt >= .06).sum()); r["bass_hz"] = float(np.median(f0[ok & (n % 12 == root)]))
        used = [v for v in np.unique(n[ok]) if (n[ok] == v).mean() >= .06]; r["bass_span"] = int(max(used) - min(used)) if used else 0; seq = np.where(ok, n, -1).reshape(-1); r["bass_loop"] = 16
        for Lb in (8, 4, 2, 1):
            both = (seq[: -4 * Lb] >= 0) & (seq[4 * Lb:] >= 0)
            if both.sum() >= 8 and (seq[: -4 * Lb] == seq[4 * Lb:])[both].mean() >= .9: r["bass_loop"] = Lb
        both = (seq[:-1] >= 0) & (seq[1:] >= 0); r["bass_moves"] = float((seq[:-1] != seq[1:])[both].mean()) if both.sum() else 0.; r["bass_seq"] = [int(v) for v in seq]
        if key: r["root_over_key"] = (root - key[0]) % 12; r["minor"] = int(key[1])
    # the harmony of the drop, bar by bar: how far each bar's twelve notes lie from the drop's average, and after how many bars that returns
    c = b["C"][first: first + 16]; c = c / (c.sum(1, keepdims=True) + 1e-12); res = c - c.mean(0); r["chord_move"] = float(np.sqrt((res ** 2).sum(1).mean() / (c.mean(0) ** 2).sum()))
    cos = lambda u, v: float((u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-12))
    for Lb in (1, 2, 4, 8): r[f"chord_back{Lb}"] = float(np.mean([cos(res[i], res[i + Lb]) for i in range(16 - Lb)]))
    # the grooves that follow a break: how many, and the last against the first
    dr = [(s, n) for s, n in gr if any(s == bs + bn for bs, bn in br)]; r["drops"] = len(dr); r["drop_lens"] = [n for _, n in dr]
    if len(dr) >= 2: (s1, _), (s2, _) = dr[0], dr[-1]; r["last_drop_level"] = float(b["level"][s2: s2 + 8].mean() - b["level"][s1: s1 + 8].mean()); r["last_drop_top"] = float(b["top"][s2: s2 + 8].mean() - b["top"][s1: s1 + 8].mean())
    # the first phrases of 8 bars: the share of each with the kick, and with the bass
    r["t_kick"] = [float(k[a + 8 * i: a + 8 * i + 8].mean()) if a + 8 * i + 8 <= e else None for i in range(28)]; r["t_bass"] = [float(bassy[a + 8 * i: a + 8 * i + 8].mean()) if a + 8 * i + 8 <= e else None for i in range(28)]
    r["strip"] = "".join(kind[a:e])
    if sung is not None:  # where a voice sings, bar by bar
        bs = 240 / bpm; t0 = b["t0"]; v = np.zeros(nb)
        for q in sung:
            i0, i1 = (q[0] - t0) / bs, (q[1] - t0) / bs
            for i in range(max(0, int(i0)), min(nb, int(i1) + 1)): v[i] += max(0, min(i + 1, i1) - max(i, i0))
        v = np.minimum(1, v); mid = np.zeros(nb, bool); mid[ks[0]: ks[-1] + 1] = True; r["sung_share"] = float(v[a:e].mean()); r["sung_groove"] = float(v[k & mid].mean()); r["sung_drop"] = float(v[first: first + 16].mean())
        if (~k & mid).any(): r["sung_break"] = float(v[~k & mid].mean())
        if first - a >= 8: r["sung_build"] = float(v[first - 8: first].mean())
        r["t_sung"] = [float(v[a + 8 * i: a + 8 * i + 8].mean()) if a + 8 * i + 8 <= e else None for i in range(28)]
    d = json.loads(str(z["drop"])) if "drop" in z else {}; st = d.pop("steps", None); r.update({k2: v2 for k2, v2 in d.items() if k2 != "bpm"})
    if st: r["steps"] = st
    return r


def strip(k=8):
    fs = sorted(os.listdir(DUG))[:: max(1, len(os.listdir(DUG)) // k)][:k]
    for f in fs:
        z = np.load(os.path.join(DUG, f)); b = bars(z); s = "".join(b["kind"]); print(f"{float(z['bpm']):6.2f} BPM, {b['nb']} bars, the drop at bar {b['first'] + 1}"); [print("   ", " ".join(s[i: i + 8] for i in range(j, min(len(s), j + 64), 8))) for j in range(0, len(s), 64)]


def gather():
    """facts of every read record, with the family each is counted in"""
    rows = {ident(r["path"]): r for r in json.load(open(LIST))}; sung = json.load(open(os.path.join(LOCAL, "sung.json"))) if os.path.exists(os.path.join(LOCAL, "sung.json")) else {}; out = []
    for f in sorted(os.listdir(DUG)):
        i = f[:-4]; row = rows.get(i)
        if not row: continue
        z = np.load(os.path.join(DUG, f)); r = facts(z, sung.get(i), keytag(row["key"]) if row["key"] else None)
        if r: r["family"] = family(row); r["tagged"] = row["genre"] != ""; r["has_sung"] = i in sung; r["id"] = i; out.append(r)
    return out


HOUSE = lambda r: 116 <= r["bpm"] <= 134 and r["four"] >= .7  # what is counted: a kick on all four beats in the drop, at house tempo
FAMS = ("tech", "house", "melodic", "afro", "deep", "bass")
# each measure: what it is called; what to say when a song is under the records; when it is over. None: no line. The order is the order of the table.
SAY = dict(
    bpm=("tempo (BPM)", None, None), bars=("length (bars)", None, None), minutes=("length (minutes)", None, None), kick_in=("bars before the kick comes in", None, None), bass_in=("bars before the bass comes in", None, None),
    full_share=("share of the track with kick and bass together", None, None),
    drum_share=("share with the kick and no bass", None, None), breaks=("breaks (4 bars or more without the kick)", None, None),
    break_share=("share of the track without the kick", None, None), break_long=("longest break (bars)", None, None),
    break_first_at=("bar where the first break begins", None, None), groove_long=("longest stretch of kick without a break (bars)", None, None),
    drop_at=("bar of the biggest drop", None, None), break_before_drop=("bars without the kick before the biggest drop", None, None), drops=("times the kick comes back after a break", None, None),
    end8_any=("8-bar phrases whose last bar does something (share)", "phrases end the way they began: let the last bar of every 8 change (`gap=8/4` on the kick or the bass, a fill, an open hat, a rest)", None),
    end8_kick=("  the kick leaves in the last bar", None, None), end8_kick_gone=("  the kick is gone for the whole last bar", None, None), end16_kick=("  the kick leaves in bar 16", None, None), end8only_kick=("  the kick leaves in bar 8 and not 16", None, None),
    end8_low=("  the low end drops 3 dB in the last bar", None, None), end8_top=("  the top moves 2 dB in the last bar", None, None), end8_roll=("  three more mid hits in the last bar (a fill)", None, None),
    body_any=("the same, counted on bar 6 (how often a bar is odd anyway)", None, None), end4_kick=("the kick leaves in bar 4", None, None),
    change8=("phrase starts where a band moves 2 dB (share)", "nothing enters or leaves from one phrase to the next: add or take away a part every 8 or 16 bars", None), change16=("  at a 16-bar line", None, None), change8only=("  at an 8-bar line between", None, None),
    still_bars=("longest stretch where no band moves 2 dB (bars)", None, "too long with nothing entering or leaving: change a part at the next 8-bar line"),
    build_level=("the 8 bars before the drop (dB under it)", None, None), build_low=("low end in the 4 bars before the drop (dB under the drop's)", None, None), build_last_half=("the last half bar before the drop (dB under it)", None, None),
    build_nokick=("bars without the kick straight before the drop (8 is 8 or more)", None, None), build_top=("top in the last 2 bars of the build against its first 2 (dB)", None, None), build_roll=("mid hits a bar, end of the build against its start", None, None),
    bass_s1=("low end on the 16th after the beat (dB under the beat)", None, None), bass_s2=("low end on the off-beat 8th", None, None), bass_s3=("low end on the 16th before the beat", None, None),
    bass_hz=("the bass's main note (Hz)", None, None), bass_notes=("notes the bass line uses", None, None), bass_root_share=("share of beats on its main note", None, None), bass_span=("from its lowest note to its highest (semitones)", None, None),
    bass_loop=("bars until the bass line comes round (16: not within 8)", None, None), bass_moves=("share of beats where the bass changes note", None, None),
    chord_move=("how far the harmony moves from bar to bar (0 still)", None, None), chord_back1=("harmony like the bar before (1 the same)", None, None), chord_back2=("  like 2 bars before", None, None), chord_back4=("  like 4 bars before", None, None), chord_back8=("  like 8 bars before", None, None),
    last_drop_level=("the last drop against the first (dB)", None, None), last_drop_top=("the last drop's top against the first's (dB)", None, None),
    sung_share=("share of the track with a voice singing", None, None), sung_break=("  of the breaks", None, None), sung_build=("  of the 8 bars before the drop", None, None), sung_drop=("  of the drop's first 16 bars", None, None), sung_groove=("  of everything with the kick", None, None),
    lufs=("loudness of the drop (LUFS)", None, None), plr=("peak over loudness (dB)", None, None), lift_low=("kick stands above the low bed (dB)", None, None), move_low=("low end falls back between hits (dB)", None, None), lift_top=("hats stand above the top (dB)", None, None),
    low_between=("low end between the beats (dB of all low end)", None, None), offbeat=("share of the top on the off-beats", None, None), swing=("swing of the 16ths", None, None), top_hits=("steps of the bar where the top hits", None, None), mid_hits=("steps where the mids hit", None, None),
    side_mid=("width of the mids (dB)", None, None), rise=("drop over the 8 bars before it (dB)", None, None))
SMALL = ("share", "end", "body", "change", "chord", "bass_root", "bass_moves", "offbeat", "sung", "full", "drum", "break_share")


def report():
    """tools/crate.json: for the house records as a whole and for each family, how many, and the 10th, 50th and 90th of every measure; and what is counted over all of them together."""
    import collections
    G = gather(); H = [r for r in G if HOUSE(r)]; groups = {"all": H, **{f: [r for r in H if r["family"] == f] for f in FAMS}, "untagged": [r for r in H if r["family"] == "?"]}; T = {}
    pct = lambda R, k: [round(float(v), 2) for v in np.percentile([r[k] for r in R if r.get(k) is not None], (10, 50, 90))] if sum(r.get(k) is not None for r in R) >= max(3, len(R) // 3) else None
    for name, R in groups.items():
        if len(R) < 5: continue
        t = dict(n=len(R), measures={k: v for k in SAY if (v := pct(R, k))}); pool = lambda k: [v for r in R for v in r.get(k, [])]; c = collections.Counter
        w = np.sum([r["fill_where"] for r in R], 0); t["fill_where"] = [round(float(v), 3) for v in w / max(1, w.sum())]; t["fills_counted"] = int(w.sum())  # of the bars where a groove loses a kick for one bar, which bar of the phrase
        near = lambda L, grid: c(min(grid, key=lambda g: abs(g - v)) for v in L); bl = pool("break_lens"); gl = pool("groove_lens")
        t["break_lens"] = {str(k): round(v / max(1, len(bl)), 3) for k, v in sorted(near(bl, (4, 8, 12, 16, 24, 32, 48)).items())}; t["groove_lens"] = {str(k): round(v / max(1, len(gl)), 3) for k, v in sorted(near(gl, (8, 16, 24, 32, 48, 64, 96)).items())}
        t["break_on4"] = round(float(np.mean([v % 4 == 0 for v in bl])), 3) if bl else None; t["break_on8"] = round(float(np.mean([v % 8 == 0 for v in bl])), 3) if bl else None
        B = [r for r in R if "bass_loop" in r]; t["bass_read_n"] = len(B)
        if B: t["bass_loop"] = {str(k): round(v / len(B), 3) for k, v in sorted(c(r["bass_loop"] for r in B).items())}; t["bass_notes"] = {str(k): round(v / len(B), 3) for k, v in sorted(c(min(5, r["bass_notes"]) for r in B).items())}
        K = [r for r in B if "root_over_key" in r]
        if len(K) >= 5: t["keyed_n"] = len(K); t["minor"] = round(float(np.mean([r["minor"] for r in K])), 3); t["root_over_key"] = {str(k): round(v / len(K), 3) for k, v in sorted(c(r["root_over_key"] for r in K).items())}
        V = [r for r in R if r["has_sung"]]
        if len(V) >= 5: t["voice_n"] = len(V); t["no_voice"] = round(float(np.mean(["sung_share" not in r or r["sung_share"] < .03 for r in V])), 3)
        for lab, RR in (("short", [r for r in R if r["bars"] < 128]), ("long", [r for r in R if r["bars"] >= 128])):  # phrase by phrase from the first bar: the share of records with the kick, with the bass, with a voice
            if len(RR) < 8: continue
            row = lambda k: [round(float(np.mean([r[k][i] for r in RR if k in r and r[k][i] is not None])), 2) if sum(1 for r in RR if k in r and r[k][i] is not None) >= max(4, len(RR) // 2) else None for i in range(28)]
            t["timeline_" + lab] = dict(n=len(RR), bars=round(float(np.median([r["bars"] for r in RR]))), kick=row("t_kick"), bass=row("t_bass"), voice=row("t_sung"))
        t["forms"] = {}
        for nbk in (1, 2, 3):  # records with that many breaks: the middle length of each stretch in turn, short ones and long ones apart
            for lab, RR in (("short", [r for r in R if r["breaks"] == nbk and r["bars"] < 128]), ("long", [r for r in R if r["breaks"] == nbk and r["bars"] >= 128])):
                if len(RR) >= 6: t["forms"][f"{nbk} {lab}"] = dict(n=len(RR), bars=[round(float(v)) for v in np.median([r["form"] for r in RR], 0)])
        C = [r for r in R if "build_curve" in r]
        if C: t["build_curve"] = [round(float(v), 1) for v in np.median([r["build_curve"] for r in C], 0)]; t["build_top_curve"] = [round(float(v), 1) for v in np.median([r["build_topcurve"] for r in C], 0)]
        T[name] = t
    T["_counted"] = dict(read=len(G), house=len(H), sure=int(sum(r["sure"] for r in H)), left_out=len(G) - len(H)); json.dump(T, open(TABLE, "w"), indent=1); show(T)
    made = []  # the yardstick gets the drop of each family with 15 records or more as a kind of its own (house-tech, house-melodic, ...), beside the `house` it already has
    for f in FAMS:
        R = [r for r in H if r["family"] == f]
        if f == "house" or len(R) < 15: continue
        os.makedirs(Y.LOCAL, exist_ok=True)
        with open(os.path.join(Y.LOCAL, f"house-{f}.jsonl"), "w") as o:
            for r in R: o.write(json.dumps(dict(id=r["id"], steps=r["steps"], **{k: r[k] for k in Y.SAY if k in r})) + "\n")
        made.append(f"house-{f} ({len(R)})")
    if made: Y.table(); print("\nthe yardstick now also knows: " + ", ".join(made))
    return T


def show(T=None, cols=None):
    T = T or json.load(open(TABLE)); cols = cols or [k for k in ("all", *FAMS, "untagged") if k in T]; c = T["_counted"]
    print(f"{c['read']} records read, {c['house']} of them house (a kick on all four beats of the drop at 116 to 134 BPM); the bar line is sure in {c['sure']}. The middle record of each family, and for all of them where four fifths lie:")
    print(f"{'':<58}" + "".join(f"{k + ' ' + str(T[k]['n']):>13}" for k in cols) + "   all: 10th to 90th")
    for k, (what, _, _) in SAY.items():
        if k not in T["all"]["measures"]: continue
        f = (lambda v: f"{v:13.2f}") if k.startswith(SMALL) else (lambda v: f"{v:13.1f}"); lo, _, hi = T["all"]["measures"][k]
        print(f"{what:<58}" + "".join(f(T[q]["measures"][k][1]) if k in T[q]["measures"] else f"{'':>13}" for q in cols) + (f"   {lo:.2f} to {hi:.2f}" if k.startswith(SMALL) else f"   {lo:.1f} to {hi:.1f}"))
    a = T["all"]; print(f"\nwhere a groove loses its kick for one bar, the bar of the 8-bar phrase (1 to 8), over {a['fills_counted']} such bars: " + " ".join(f"{v:.2f}" for v in a["fill_where"]))
    print("breaks by length, bars: " + ", ".join(f"{k}: {v:.0%}" for k, v in a["break_lens"].items()) + f"; a multiple of 4 bars {a['break_on4']:.0%}, of 8 {a['break_on8']:.0%}"); print("stretches of kick by length, bars: " + ", ".join(f"{k}: {v:.0%}" for k, v in a["groove_lens"].items()))
    if "bass_loop" in a: print(f"the bass line (read in {a['bass_read_n']}): comes round after bars " + ", ".join(f"{k}: {v:.0%}" for k, v in a["bass_loop"].items()) + "; notes it uses " + ", ".join(f"{k}: {v:.0%}" for k, v in a["bass_notes"].items()))
    if "root_over_key" in a: print(f"of {a['keyed_n']} with a key written in the file: minor {a['minor']:.0%}; the bass's main note, in semitones above the key's first note: " + ", ".join(f"{k}: {v:.0%}" for k, v in sorted(a["root_over_key"].items(), key=lambda q: -q[1])[:6]))
    if "no_voice" in a: print(f"of {a['voice_n']} searched for singing: no voice in {a['no_voice']:.0%}")
    for lab in ("short", "long"):
        t = a.get("timeline_" + lab)
        if t: print(f"\n{lab} records ({t['n']}, the middle one {t['bars']} bars): of each 8 bars from the first, the share with the kick, with the bass, with a voice"); [print(f"  {what:<6}" + " ".join(f"{v * 100:3.0f}" if v is not None else "  ." for v in t[k])) for k, what in (("kick", "kick"), ("bass", "bass"), ("voice", "voice"))]
    for k, f in a.get("forms", {}).items(): print(f"records with {k.split()[0]} break{'s' if k[0] != '1' else ''}, {k.split()[1]} ({f['n']}): {f['bars'][0]} bars before the kick, then " + ", ".join(f"{n} {'kick' if i % 2 == 0 else 'break'}" for i, n in enumerate(f["bars"][1:-1])) + f", {f['bars'][-1]} after")
    if "build_curve" in a: print("\nthe 8 bars before the biggest drop, the middle record, dB against the drop: level " + " ".join(f"{v:5.1f}" for v in a["build_curve"]) + " | top " + " ".join(f"{v:5.1f}" for v in a["build_top_curve"]))


def song(name, kind=None, quiet=False):
    """A rendered song from its first bar to its last, next to the house records: the same reading, with the bar line known."""
    import re, soundfile as sf
    d = json.load(open(f"build/{name}/info.json")); T = json.load(open(TABLE)) if os.path.exists(TABLE) else {}; src = open(f"songs/{name}.song").read() if os.path.exists(f"songs/{name}.song") else ""
    q = re.search(r"^master\b.*\btone=(\w+)", src, re.M); tone = q[1] if q else "house" if d["bpm"] < 136 else "heavy"
    if tone != "house" or "all" not in T: return []  # only house has records enough, from first bar to last
    q = re.search(r"^#\s*Kind:\s*(.+)$", src, re.M | re.I); kind = kind or next((f for f in FAMS if q and f != "house" and f in q[1].lower() and T.get(f, {}).get("n", 0) >= 15), None)  # `# Kind: tech house` at the top of a song: its family, when 15 records or more of it were read
    kind = kind if kind in T else "all"; x, _ = sf.read(f"build/{name}/mix.wav", always_2d=True); z = read(x, d["bpm"], 0, Y.drop(d, x)["bar"] * 16); r = facts(z, known=0)
    if not r: return []
    M = T[kind]["measures"]; bad = []; out = [f"{d['title']} from its first bar to its last, against {T[kind]['n']} released {'house' if kind == 'all' else kind + ' house'} records: the song, then the records' middle and where four fifths of them lie"]; s = r["strip"]
    out += ["  " + " ".join(s[i: i + 8] for i in range(j, min(len(s), j + 64), 8)) for j in range(0, len(s), 64)] + ["  (a letter a bar. F: kick and bass. D: kick, no bass. b: bass, no kick. A dot: neither)"]
    fm = r["form"]; out.append("  the form in bars: " + (f"{fm[0]} before the kick, " if fm[0] else "") + ", ".join(f"{n} {'of kick' if i % 2 == 0 else 'without it'}" for i, n in enumerate(fm[1:-1])) + (f", {fm[-1]} after it" if fm[-1] else ""))
    for k, (what, under, over) in SAY.items():
        if r.get(k) is None or k not in M or k in ("lufs", "plr", "lift_low", "move_low", "lift_top", "low_between", "offbeat", "swing", "top_hits", "mid_hits", "side_mid", "rise") or k.startswith("sung"): continue  # the drop's own measures are the yardstick's table
        lo, mid, hi = M[k]; small = k.startswith(SMALL); slack = max(.05 if small else .5, .15 * (hi - lo)); v = r[k]; mark = "<" if v < lo - slack else ">" if v > hi + slack else " "; say = under if mark == "<" else over if mark == ">" else None
        if say: bad.append(f"! {what.strip()}: {v:.2f}, records {lo:g} to {hi:g}. {say[0].upper() + say[1:]}" if small else f"! {what.strip()}: {v:g}, records {lo:g} to {hi:g}. {say[0].upper() + say[1:]}")
        out.append(f"  {mark} {what:<58} {v:7.2f}   {mid:7.2f}   {lo:.2f} to {hi:.2f}" if small else f"  {mark} {what:<58} {v:7.1f}   {mid:7.1f}   {lo:.1f} to {hi:.1f}")
    if not quiet: print("\n".join(out + bad))
    return bad


def prove(have=None, quiet=False):
    """The reader against tracks whose bars and notes are written down: the house and dubstep starters, rendered here. Three things must hold for each:
    the bar line it finds by itself is the true one even when it is told the drop two beats early, the sections the song calls a drop read as kick and bass,
    and the bass notes of the first drop read as written."""
    import re, subprocess, soundfile as sf
    root = os.path.join(HERE, ".."); good = True; said = []; N = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    def written(src, sec):  # the notes of the bass (or, without one, the sub) in a section, one for every 16th; None is a rest
        pats = {m[1]: (m[2], m[3]) for m in re.finditer(r"^pattern\s+(\S+)\s+(\S+)\s+(.+)$", src, re.M)}; names = [u.split("[")[0] for u in re.search(rf"^section\s+{sec}\s+\d+\s+(.+)$", src, re.M)[1].split()]
        steps = next(pats[n][1] for want in ("bass", "sub") for n in names if n in pats and pats[n][0] == want); out = []; cur = None
        for t in (t for t in steps.split() if t != "|"):
            m = re.match(r"([._])\*(\d+)$", t)
            if m: cur = None if m[1] == "." else cur; out += [cur] * int(m[2]); continue
            t = re.sub(r"[!?~^<]|/\d+|%\d+|:\d+|@[\d.]+", "", t).split("+")[0]; q = re.fullmatch(r"([A-G])(#?)(\d)", t)
            cur = None if t == "." else cur if t == "_" else 12 * (int(q[3]) + 1) + N[q[1]] + bool(q[2]) if q else None; out.append(cur)
        return out
    for name in ("house", "dubstep"):
        song = os.path.join(root, "starters", name + ".song"); out = (have or {}).get(name)  # `have`: folders where the starters are already rendered (the doctor's)
        if not out:
            out = os.path.join(root, "build", "prove-" + name); os.makedirs(out, exist_ok=True); r = subprocess.run(["bin/tt", song, out, out + "/vox"], capture_output=True, text=True, cwd=root)
            if r.returncode: said.append(f"! {name}: {r.stderr.strip()[-200:]}"); good = False; continue
        d = json.load(open(out + "/info.json")); x, _ = sf.read(out + "/mix.wav", always_2d=True); sec = next(q for q in d["sections"] if q["name"].startswith("drop")); z = read(x, d["bpm"], 0, sec["bar"] * 16); given = bars(z, 0)
        found = bars(dict(z, first16=sec["bar"] * 16 - 8))  # told the drop two beats early, the mistake the drop finder makes on records after a fill: the bar line must come out right all the same
        line = found["t0"] == given["t0"] and found["first"] == given["first"] == sec["bar"]; k = given["kind"]; full = float(np.mean([c == "F" for q in d["sections"] if re.match(r"drop|peak|double", q["name"]) for c in k[q["bar"]: q["bar"] + q["bars"] - 1]]))
        W = written(open(song).read(), sec["name"]); f0 = given["f0"][sec["bar"]: sec["bar"] + 16].reshape(-1); got = np.round(69 + 12 * np.log2(f0 / 440)).astype(int); hit = tot = 0
        for bt in range(64):
            want = {v for v in (W[(bt * 4 + i) % len(W)] for i in (2, 3)) if v is not None}
            if want: tot += 1; hit += int(got[bt]) in want
        ok = line and full >= .9 and hit >= .85 * tot; good &= ok
        said.append(f"{'ok' if ok else '! '} {name} starter: the bar line and the drop are {'found where they are written' if line else 'NOT found where they are written'}; {full:.0%} of the bars the song calls a drop read as kick and bass; the written bass note is read on {hit} of {tot} beats of {sec['name']}")
    if not quiet: print("\n".join(said))
    return [l for l in said if l.startswith("!")] if have is not None else 0 if good else 1


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "scan": scan(*sys.argv[2:])
    elif c == "dig": dig(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif c == "strip": strip(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif c == "voices": voices(sys.argv[2])
    elif c == "report": report()
    elif c == "show": show(cols=sys.argv[2:] or None)
    elif c == "song": song(*sys.argv[2:4])
    elif c == "prove": sys.exit(prove())
    else: print(__doc__)
