"""The listener: ears that can talk. An open audio-language model hears a vocal and says, in words, whether it sounds like a real person singing and what is off.
listener.py hear FILE ["question"] | verdict FILE... | compare A B | agree | calibrate [GROUP=GLOB ...] | setup [MODEL]   (any of them: --model moss|lfm3|qwen2, --ab N, --json, --out FILE)
`hear` asks five questions one at a time (real or synthetic, the voice, what sounds unnatural, the words, a producer's rating) or the one you give.
`verdict` prints one line per file: HUMAN / SYNTHETIC / UNSURE, a 0-100 "sounds human" number, the parts it is made of, and the biggest complaint. The number never comes from one answer:
  open  the same question asked many ways (both word orders, yes/no in both polarities, lettered choices swapped, a 1-5 rating), read from the model's own odds for each answer rather than from one sampled word;
  a/b   the file and a real singer from singers/ joined with a beep, in both orders, asked which is the real one and which is the fake one. A real singer is picked about half the time, so 50 here means "as real as a real one".
`compare` puts two files through the same forced choice against each other and asks for the differences in words.
`agree` runs verdict on every take on the auditions page and prints how well its order matches the stars the person gave. That, not a score, says whether these ears are worth anything.
`calibrate` runs verdict over known real and known built voices and prints how often it is right; read that before trusting a line. It writes the measured ranges to models/listener/calib-MODEL.json, which `verdict` then uses.
WHERE THIS STANDS: paused before a model earned trust. See TRUST below and research/voice/notes/listener.md. The person's ratings on the auditions page stay the only judge.
Lives in its own environment (models/listener/.venv: mlx-audio); `setup` builds it and fetches the weights (ModelScope by default, LISTENER_HUB=hf for Hugging Face). Apple silicon only. Nothing is downloaded while listening."""
import glob, hashlib, json, os, re, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(__file__, "../../../.."))  # this file is in research/voice/tools: four steps up is the repository
HOME = f"{ROOT}/models/listener"; PY = f"{HOME}/.venv/bin/python"; W = f"{HOME}/w"
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{HOME}/.venv") and not (len(sys.argv) > 1 and sys.argv[1] == "setup"):
    os.execv(PY, [PY, os.path.abspath(__file__), *sys.argv[1:]])
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
try:
    import numpy as np, soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
except ImportError: np = None

SR = 16000
REPOS = {"moss": "mlx-community/MOSS-Music-8B-Thinking-4bit", "lfm3": "LiquidAI/LFM3-Audio-2B-MLX-8bit", "qwen2": "mlx-community/Qwen2-Audio-7B-Instruct-4bit"}
DEFAULT = os.environ.get("LISTENER_MODEL", "lfm3")  # the only one whose weights are complete and that has run; moss is the one to try next
TRUST = {  # what `calibrate` and `agree` showed for each model, said on every verdict so nobody steers by a number that has not earned it
    "lfm3": "lfm3 is not a judge of singing voices: it told real singers from speech and a sawtooth (0.99) but not from the built formant voice (0.59, where 0.50 is a coin toss), its a/b choice is pure position (0.50 for every file), and on 17 rated audition takes its order agreed with the person's at only +0.35",
    "moss": "moss has never been run here: its numbers are untested",
    "qwen2": "qwen2 has never been run here: its numbers are untested",
}
wdir = lambda k: f"{W}/{REPOS[k].split('/')[-1]}"


# ---------- sound in ----------
def norm(x, db=-20.0):
    x = x * (10 ** (db / 20) / (np.sqrt(np.mean(x ** 2)) + 1e-9)); p = np.abs(x).max()
    return (x * (.97 / p) if p > .97 else x).astype(np.float32)


def load(path, cap=60.0):
    """Mono, 16 kHz, silence trimmed off both ends, levelled: every file meets the model at the same loudness."""
    x, r = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1)
    if r != SR: g = gcd(r, SR); x = resample_poly(x, SR // g, r // g).astype(np.float32)
    on = np.flatnonzero(np.abs(x) > np.abs(x).max() * .01)
    if len(on): x = x[max(0, on[0] - SR // 10): on[-1] + SR // 5]
    if len(x) < SR // 2: raise SystemExit(f"{path}: under half a second of sound")
    return norm(x[: int(cap * SR)])


def window(x, n, rng):
    """n samples of x from somewhere it is being sung, not a gap."""
    if len(x) <= n: return x
    st = np.arange(0, len(x) - n + 1, SR // 4); e = np.array([np.mean(x[s: s + n] ** 2) for s in st]); ok = st[e >= .7 * e.max()]
    s = int(rng.choice(ok)); return norm(x[s: s + n])


def beep():
    t = np.arange(int(.22 * SR)) / SR; b = .1 * np.sin(2 * np.pi * 1000 * t) * np.minimum(1, np.minimum(t, t[-1] - t) / .01); z = np.zeros(int(.3 * SR), np.float32)
    return np.concatenate([z, b.astype(np.float32), z])


join = lambda a, b: np.concatenate([a, beep(), b])


# ---------- the models: each takes clips and a question, and gives either words or its odds for the next word ----------
class Base:
    pre = ""  # put in front of the answer (a thinking model is told it has finished thinking)
    multi = True  # takes several clips in one question

    def __init__(self, key):
        self.key = key; self.dir = wdir(key); self._ids = {}
        if not os.path.exists(f"{self.dir}/config.json"): raise SystemExit(f"no weights for {key} in {self.dir}: run research/voice/tools/listener.py setup {key}")
        t = time.time(); self.load(); self.load_s = time.time() - t

    def first(self, words):
        """The token ids an answer starting with any of these words could begin with."""
        k = tuple(words)
        if k not in self._ids:
            s = set()
            for w in words:
                for v in {w, w.capitalize(), w.upper(), " " + w, " " + w.capitalize()} if len(w) > 1 else {w, " " + w}:
                    t = self.tok.encode(v, add_special_tokens=False)
                    if t and self.tok.decode(t[:1]).strip(): s.add(int(t[0]))
            self._ids[k] = s
        return self._ids[k]

    def odds(self, clips, q, opts):
        """{label: share of the model's belief}, and how much of its whole belief was on these answers at all."""
        lg = self.logits(clips, q).astype(np.float64); p = np.exp(lg - lg.max()); p /= p.sum()
        ids = {k: self.first(w) for k, w in opts.items()}; both = [i for i in set().union(*ids.values()) if sum(i in v for v in ids.values()) > 1]
        raw = {k: float(p[[i for i in v if i not in both]].sum()) for k, v in ids.items()}; tot = sum(raw.values()) + 1e-12
        return {k: v / tot for k, v in raw.items()}, tot


class Moss(Base):
    """MOSS-Music 8B (OpenMOSS): trained on music, answers questions about a clip, knows where it is in time."""
    pre = "<think>\n\n</think>\n\n"; A = "<|audio_bos|><|AUDIO|><|audio_eos|>"

    def load(self):
        from mlx_audio.stt import load as ld
        self.m = ld(self.dir); self.p = self.m._ensure_processor(); self.tok = self.p.tokenizer

    def prompt(self, n, q, pre):
        a = self.A if n == 1 else "\n".join(f"Clip {i + 1}: {self.A}" for i in range(n))
        return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{a}\n{q}<|im_end|>\n<|im_start|>assistant\n{pre}"

    def logits(self, clips, q):
        import mlx.core as mx
        pr = self.p(text=self.prompt(len(clips), q, self.pre), audio=list(clips)); ids, emb, ds, _ = self.m._build_prompt_embeddings(pr)
        out = self.m(ids[None], input_embeddings=emb, deepstack_embeddings=ds)[0, -1].astype(mx.float32); mx.eval(out); r = np.array(out); mx.clear_cache(); return r

    def say(self, clips, q, n=320, think=False):
        r = self.m.generate(list(clips), prompt=self.prompt(len(clips), q, "" if think else self.pre), max_tokens=n + (600 if think else 0), temperature=0.0, repetition_penalty=1.1)
        return r.text.strip()


class Lfm3(Base):
    """LFM3-Audio 2B (Liquid): small and quick, built for speech first."""
    SYS = "Answer questions about the provided audio clip. Base every answer only on what can be heard."

    def load(self):
        from mlx_audio.sts import load as ld
        self.m = ld(self.dir); self.p = self.m.processor; self.tok = self.p.tokenizer

    def msgs(self, clips, q):
        return [{"role": "system", "content": self.SYS}, {"role": "user", "content": [{"type": "audio", "audio": c} for c in clips] + [{"type": "text", "text": q}]}]

    def logits(self, clips, q):
        import mlx.core as mx
        i = self.p.prepare(self.msgs(clips, q), sample_rate=SR); ids = i.pop("input_ids")
        out = self.m(ids, cache=self.m.make_cache(), **i)[0, -1].astype(mx.float32); mx.eval(out); r = np.array(out); mx.clear_cache(); return r

    def say(self, clips, q, n=320, think=False):
        return self.m.generate(messages=self.msgs(clips, q), task="chat", max_new_tokens=n + (600 if think else 0), temperature=0.0, repetition_penalty=1.1, thinking=think).text.strip()


class Qwen2(Base):
    """Qwen2-Audio 7B (Alibaba): the general-purpose baseline; hears 30 seconds of each clip at most. Never downloaded or run here."""

    def load(self):
        from mlx_audio.stt.utils import load_model as ld
        self.m = ld(self.dir); self.tok = getattr(self.m, "tokenizer", None) or self.m._processor.tokenizer

    def logits(self, clips, q):  # never run: written from the mlx-audio source, check it against `say` before trusting it
        import mlx.core as mx
        _, emb, _ = self.m.get_input_embeddings([c[: 30 * SR] for c in clips], q); out = self.m(None, input_embeddings=emb)[0, -1].astype(mx.float32); mx.eval(out); r = np.array(out); mx.clear_cache(); return r

    def say(self, clips, q, n=320, think=False):
        return self.m.generate([c[: 30 * SR] for c in clips], prompt=q, max_tokens=n, temperature=0.0).text.strip()


KINDS = {"moss": Moss, "lfm3": Lfm3, "qwen2": Qwen2}


def ask(be, clips, q, n=320, think=False):
    """Words from the model, with any thinking-aloud taken out. A model that starts thinking unasked gets room to finish."""
    t = be.say(clips, q, n, think)
    if "<think>" in t and "</think>" not in t: t = be.say(clips, q, n + 900, think)
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    return re.sub(r"<think>.*", "", t, flags=re.S).strip() or "(no answer)"


def backend(key):
    if key not in KINDS: raise SystemExit(f"no model called {key}: {' | '.join(KINDS)}")
    try:
        free = int(re.search(r"(\d+)%", subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip().splitlines()[-1]).group(1))
        if free < 15: print(f"! only {free}% of memory is free: loading {key} may push other work into swap", file=sys.stderr)
    except Exception: pass
    be = KINDS[key](key); print(f"! {TRUST[key]}", file=sys.stderr); return be


# ---------- the questions ----------
H, S = ["human", "real"], ["synthetic", "computer", "artificial", "synthesized", "fake"]
OPEN = [  # (question, the answers that mean a person, the answers that mean a machine): every bias a model has for a word, a position or "yes" appears once on each side
    ("Is the singer in this recording a real human or a synthetic, computer-generated voice? Answer with one word: human or synthetic.", H, S),
    ("Is the voice in this recording synthetic (computer-generated) or a real human? Answer with one word: synthetic or human.", H, S),
    ("Was this vocal made by a voice synthesizer or a text-to-speech system instead of a person? Answer yes or no.", ["no"], ["yes"]),
    ("Is this a recording of a real person singing into a microphone? Answer yes or no.", ["yes"], ["no"]),
    ("Does this voice sound robotic or artificial? Answer yes or no.", ["no"], ["yes"]),
    ("Does this voice sound natural and human? Answer yes or no.", ["yes"], ["no"]),
    ("Which describes this vocal? A. A real human singer. B. A computer-synthesized voice. Answer with the letter only.", ["A"], ["B"]),
    ("Which describes this vocal? A. A computer-synthesized voice. B. A real human singer. Answer with the letter only.", ["B"], ["A"]),
]
RATE = "Rate how natural and human this voice sounds, from 1 (completely robotic) to 5 (completely natural, a real person). Answer with one digit."
TWO = "This recording has two singing clips with a beep between them. One is a real human singer and the other is a computer-synthesized voice. "
SEP = "You are given two singing clips. One is a real human singer and the other is a computer-synthesized voice. "
ENDS = [("Which clip is the real human? Answer with one word: first or second.", True), ("Which clip is the computer-synthesized voice? Answer with one word: first or second.", False)]
WORST = "In one short sentence: what is the single most unnatural or weakest thing about this vocal?"
HEAR = [
    ("Real or synthetic", "Is this a real human singing, or a synthetic, computer-generated voice? Say which, and what in the sound tells you."),
    ("The voice", "Describe the voice: gender, age impression, tone, breathiness and singing style."),
    ("What sounds unnatural", "List anything that sounds unnatural in this vocal: robotic or stepped pitch, notes held with no movement, a buzzy or metallic tone, flat dynamics, odd consonants, noisy breaths, glitches. Give rough times in seconds where you can. If nothing is wrong, say so."),
    ("The words", "Transcribe the words that are sung."),
    ("A producer's rating", "You are an experienced vocal producer. Rate this vocal take from 1 to 10 and say what you would fix first."),
]


def open_score(be, x):
    """0-1: the model's belief that a person is singing, averaged over every way of asking. Also each answer, for anyone who wants to look."""
    ps = [be.odds([x], q, {"h": h, "s": s})[0]["h"] for q, h, s in OPEN]
    r, _ = be.odds([x], RATE, {str(i): [str(i)] for i in range(1, 6)}); rate = (sum(int(k) * v for k, v in r.items()) - 1) / 4
    return float(np.mean(ps)), float(rate), [round(p, 3) for p in ps]


def singers(path=None):
    """The real singers to stand next to a file, never the one in the file itself."""
    me = re.match(r"[fm]\d+", os.path.basename(path)).group(0) if path and os.path.dirname(os.path.realpath(path)) == os.path.realpath(f"{ROOT}/singers") and re.match(r"[fm]\d+", os.path.basename(path)) else None
    return [f for f in sorted(glob.glob(f"{ROOT}/singers/*.wav")) if not me or re.match(r"[fm]\d+", os.path.basename(f)).group(0) != me]


def versus(be, a, b, rng, n=7.0):
    """0-1 twice: how strongly the model takes clip a, not clip b, for the real singer; once with the two joined by a beep, once handed over as two separate clips (None if the model takes one clip only).
    Both orders and both ways of asking, so a taste for "first" or "second" cancels: a model that only has that taste lands on exactly 0.5 for everything."""
    k = int(min(len(a), len(b), n * SR)); a, b = window(a, k, rng), window(b, k, rng); out = {"ab": [], "ab2": []}
    for a_first in (True, False):
        pair = [a, b] if a_first else [b, a]
        for end, real in ENDS:
            for how, clips, q in (("ab", [join(*pair)], TWO + end), ("ab2", pair, SEP + end)):
                if how == "ab2" and not be.multi: continue
                p = be.odds(clips, q, {"first": ["first", "1", "one"], "second": ["second", "2", "two"]})[0]["first"]
                out[how].append(p if a_first == real else 1 - p)
    return {k: float(np.mean(v)) for k, v in out.items() if v}


def ab_score(be, x, path, rounds, seed=0):
    refs = singers(path)
    if not refs or rounds < 1: return {}
    rng = np.random.default_rng(int(hashlib.md5(f"{os.path.basename(path)}{seed}".encode()).hexdigest()[:8], 16))
    vs = [versus(be, x, load(refs[i]), rng) for i in rng.choice(len(refs), min(rounds, len(refs)), replace=False)]
    return {k: float(np.mean([v[k] for v in vs])) for k in vs[0]}


def calib(key):
    """Which parts to trust for this model and where voices known to be built and known to be real landed on each: {part: [built, real, weight]}."""
    try: return json.load(open(f"{HOME}/calib-{key}.json"))
    except Exception: return BUILT_IN.get(key)


BUILT_IN = {"lfm3": {"open": [.33, .88, 1], "rate": [.2, .8, 1]}}  # measured by `calibrate` on 38 real singers, 5 formant renders, 6 speech and sawtooth controls; a/b left out for lfm3 because it never moves off 0.50


PARTS = ("open", "rate", "ab", "ab2")


def judge(parts, c):
    """The 0-100 number and the word. With calibration, each trusted part is placed between where built voices and real singers landed; without it, the raw parts, a/b doubled because a real singer scores a half there."""
    c = c or {k: [0, .5 if k.startswith("ab") else 1, 1] for k in parts}; use = [k for k in c if parts.get(k) is not None]
    n = 100 * float(np.average([np.clip((parts[k] - c[k][0]) / (c[k][1] - c[k][0] + 1e-9), 0, 1) for k in use], weights=[c[k][2] for k in use]))
    return round(n), "HUMAN" if n >= 65 else "SYNTHETIC" if n <= 35 else "UNSURE"


def verdict_one(be, path, rounds=3, worst=True):
    t = time.time(); x = load(path, 30.0); o, rate, each = open_score(be, x); parts = {"open": round(o, 3), "rate": round(rate, 3), **{k: round(v, 3) for k, v in ab_score(be, x, path, rounds).items()}}; n, word = judge(parts, calib(be.key))
    return {"file": path, "verdict": word, "human": n, **parts, "each": each, "complaint": re.sub(r"\s+", " ", ask(be, [x], WORST, 60)) if worst else "", "seconds": round(time.time() - t, 1)}


def line(r):
    return f"{r['verdict']:9s} {r['human']:3d}  " + "  ".join(f"{k} {r[k]:.2f}" for k in PARTS if r.get(k) is not None) + f"  {r['seconds']:5.1f}s  {os.path.basename(r['file'])}" + (f"  |  {r['complaint']}" if r["complaint"] else "")


# ---------- commands ----------
def hear(be, path, q=None, think=False):
    t = time.time(); x = load(path); print(f"{os.path.basename(path)}: {len(x) / SR:.1f} s heard by {be.key}")
    for head, qq in ([("Answer", q)] if q else HEAR): print(f"\n## {head}\n{ask(be, [x], qq, 400, think)}", flush=True)
    print(f"\n{time.time() - t:.1f} s")


def compare(be, a, b):
    t = time.time(); xa, xb = load(a, 30.0), load(b, 30.0); rng = np.random.default_rng(1); vs = [versus(be, xa, xb, rng) for _ in range(2)]; p = float(np.mean([np.mean(list(v.values())) for v in vs])); oa, ob = open_score(be, xa)[0], open_score(be, xb)[0]
    na, nb = os.path.basename(a), os.path.basename(b); k = int(min(len(xa), len(xb), 10 * SR))
    print(f"forced choice (both orders, asked both ways): {na} is taken for the real singer {100 * p:.0f}% of the time, {nb} {100 * (1 - p):.0f}%")
    print(f"asked alone, belief that a person is singing: {na} {oa:.2f}, {nb} {ob:.2f}")
    print(f"more human: {na if p + oa - ob > .5 else nb}" + ("  (close: do not lean on it)" if abs(p - .5) < .1 and abs(oa - ob) < .1 else ""))
    print(f"\n## In its words (first clip is {na}, second is {nb})\n" + ask(be, [join(window(xa, k, rng), window(xb, k, rng))], "This recording has two singing clips with a beep between them. Which one sounds more like a real human singer, the first or the second, and why? Describe the specific differences you hear in pitch, tone, breath and consonants.", 400))
    print(f"\n{time.time() - t:.1f} s")


def auc(pos, neg):
    """Chance that a real singer outscores a built voice: 1 is perfect, .5 is a coin."""
    if not len(pos) or not len(neg): return float("nan")
    return float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg]))


def calibrate(be, groups, rounds, out=None):
    """Runs verdict on groups of files (the first group must be the real singers) and prints how well each part tells the others from them."""
    res = {}; t = time.time()
    for g, files in groups.items():
        res[g] = []
        for f in files:
            r = verdict_one(be, f, rounds); r["group"] = g; res[g].append(r); print(f"{g:8s} {line(r)}", flush=True)
            if out: json.dump(res, open(out, "w"), indent=1)
    real = res[next(iter(res))]; ps = [k for k in PARTS if real[0].get(k) is not None]
    print(f"\n{be.key}: {sum(map(len, res.values()))} files in {time.time() - t:.0f} s\n\nchance that a real singer outscores a file of each group (1.00 perfect, 0.50 a coin toss):")
    for g, rs in list(res.items())[1:]: print(f"  {g:10s} n={len(rs):2d}   " + "   ".join(f"{k} {auc([r[k] for r in real], [r[k] for r in rs]):.2f}" for k in ps))
    print("\nmean (lowest to highest) of each part:")
    for g, rs in res.items(): print(f"  {g:10s} " + "   ".join(f"{k} {np.mean([r[k] for r in rs]):.2f} ({min(r[k] for r in rs):.2f}-{max(r[k] for r in rs):.2f})" for k in ps))
    return res


def rho(a, b):
    """Spearman rank agreement, ties sharing a rank: 1 the same order, 0 no relation, -1 backwards."""
    rk = lambda v: (lambda v, o: np.array([np.mean(np.flatnonzero(v[o] == x)) for x in v]))(np.asarray(v, float), np.argsort(v))
    ra, rb = rk(a), rk(b); return float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) and np.std(rb) else float("nan")


def agree(be, rounds, out=None, old=None):
    """Verdict on every take on the auditions page, next to the stars the person gave (1 a robot, 5 a person), and how well each part ranks them the way the person did."""
    stars = json.load(open(f"{ROOT}/auditions/ratings.json")) if os.path.exists(f"{ROOT}/auditions/ratings.json") else {}
    done = {r["file"]: r for r in (json.load(open(old)) if old and os.path.exists(old) else [])}; rs = []
    for f in sorted(glob.glob(f"{ROOT}/auditions/*/*.wav")):
        k = os.path.relpath(f, f"{ROOT}/auditions")[:-4]; r = done.get(k) or {**verdict_one(be, f, rounds), "file": k}; r.update(stars=stars.get(k, {}).get("stars"), note=stars.get(k, {}).get("note", "")); rs.append(r)
        print(f"{r['stars'] or '-'}  {line(r)}" + (f"  ||  person: {r['note']}" if r["note"] else ""), flush=True)
        if out: json.dump(rs, open(out, "w"), indent=1)
    got = [r for r in rs if r["stars"]]
    if len(got) > 3:
        print(f"\n{be.key}: rank agreement with the person over {len(got)} rated takes (1.00 same order, 0 none, negative backwards):")
        for k in ("human",) + PARTS:
            if got[0].get(k) is not None: print(f"  {k:6s} {rho([r[k] for r in got], [r['stars'] for r in got]):+.2f}   mean by stars: " + "  ".join(f"{st}*: {np.mean([r[k] for r in got if r['stars'] == st]):.2f}" for st in sorted({r["stars"] for r in got})))
    return rs


def fetch(key):
    """Weights from ModelScope in ranged pieces that survive a bad line, or from Hugging Face with LISTENER_HUB=hf."""
    import queue, threading, urllib.request
    rid, dest = REPOS[key], wdir(key)
    if os.environ.get("LISTENER_HUB") == "hf":
        subprocess.run([PY, "-c", f"from huggingface_hub import snapshot_download as d; d({rid!r}, local_dir={dest!r})"], env={**os.environ, "HF_HUB_OFFLINE": "0"}, check=True); return
    get = lambda u, h={}, t=90: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "modelscope/1.20", **h}), timeout=t)

    def again(f):
        for i in range(60):
            try: return f()
            except Exception as e: time.sleep(min(20, 2 + i)); err = e
        raise SystemExit(f"download failed: {err}")
    fs = [f for f in again(lambda: json.load(get(f"https://www.modelscope.cn/api/v1/models/{rid}/repo/files?Revision=master&Recursive=true")))["Data"]["Files"] if f.get("Type") != "tree"]
    tot = sum(f["Size"] for f in fs); CH = 8 << 20; jobs = queue.Queue(); done = [0]
    for f in fs:
        p = f"{dest}/{f['Path']}"; os.makedirs(p + ".parts", exist_ok=True)
        if os.path.exists(p) and os.path.getsize(p) == f["Size"]: done[0] += f["Size"]; continue
        for i in range(max(1, -(-f["Size"] // CH))):
            a, b = i * CH, min(f["Size"], (i + 1) * CH) - 1; pp = f"{p}.parts/{i:05d}"
            if os.path.exists(pp) and os.path.getsize(pp) == b - a + 1: done[0] += b - a + 1
            else: jobs.put((f"https://www.modelscope.cn/models/{rid}/resolve/master/{f['Path']}", a, b, pp))

    def work():
        while True:
            try: u, a, b, pp = jobs.get_nowait()
            except queue.Empty: return
            def one():
                if os.path.exists(pp) and os.path.getsize(pp) == b - a + 1: return  # another copy of setup got there first
                d = get(u, {"Range": f"bytes={a}-{b}"} if b >= a else {}).read()
                if len(d) != b - a + 1: raise IOError("short read")
                open(pp + ".tmp", "wb").write(d); os.replace(pp + ".tmp", pp)
            again(one); done[0] += b - a + 1
    ts = [threading.Thread(target=work, daemon=True) for _ in range(int(os.environ.get("LISTENER_THREADS", 6)))]; [t.start() for t in ts]
    while any(t.is_alive() for t in ts): time.sleep(20); print(f"  {key}: {done[0] / 1e9:.2f} of {tot / 1e9:.2f} GB", flush=True)
    for f in fs:
        p = f"{dest}/{f['Path']}"
        if os.path.isdir(p + ".parts"):
            if not (os.path.exists(p) and os.path.getsize(p) == f["Size"]):
                with open(p + ".tmp", "wb") as o: [o.write(open(f"{p}.parts/{q}", "rb").read()) for q in sorted(os.listdir(p + ".parts")) if re.fullmatch(r"\d{5}", q)]
                os.replace(p + ".tmp", p)
            [os.remove(f"{p}.parts/{q}") for q in os.listdir(p + ".parts")]; os.rmdir(p + ".parts")


def setup(keys):
    os.makedirs(HOME, exist_ok=True)
    if not os.path.exists(PY): subprocess.run(["uv", "venv", f"{HOME}/.venv", "--python", "3.12"], check=True)
    subprocess.run(["uv", "pip", "install", "--python", PY, "mlx-audio==0.6.13", "soundfile", "numpy", "scipy"], check=True)
    for k in keys or [DEFAULT]: print(f"fetching {REPOS[k]}"); fetch(k)
    print("ready")


def main():
    a = sys.argv[1:]; opt = {}
    for flag, n in (("--model", 1), ("--ab", 1), ("--json", 0), ("--think", 0), ("--out", 1), ("--reuse", 1)):
        if flag in a: i = a.index(flag); opt[flag] = a[i + 1] if n else True; del a[i: i + 1 + n]
    if not a: raise SystemExit(__doc__)
    cmd, r = a[0], a[1:]; key = opt.get("--model", DEFAULT); rounds = int(opt.get("--ab", 3))
    if cmd == "setup": return setup(r)
    if np is None: raise SystemExit("run research/voice/tools/listener.py setup first")
    if cmd == "hear" and r: be = backend(key); return hear(be, r[0], r[1] if len(r) > 1 else None, "--think" in opt)
    if cmd == "verdict" and r:
        be = backend(key); t = time.time(); out = []
        for f in r:
            out.append(verdict_one(be, f, rounds))
            if "--json" not in opt: print(line(out[-1]), flush=True)
        if "--json" in opt: print(json.dumps(out, indent=1))
        else: print(f"{len(r)} file{'s' * (len(r) > 1)}, {(time.time() - t) / len(r):.1f} s each after {be.load_s:.0f} s to load {be.key}" + ("" if calib(be.key) else "  (not calibrated: the number is raw)"), file=sys.stderr)
        return
    if cmd == "compare" and len(r) == 2: return compare(backend(key), *r)
    if cmd == "agree": return agree(backend(key), rounds, opt.get("--out"), opt.get("--reuse"))
    if cmd == "calibrate":
        gl = lambda s: sorted(f for g in s.split(",") for f in glob.glob(os.path.expanduser(g)))
        groups = {k: gl(v) for k, v in (x.split("=", 1) for x in r)} if r else {"real": gl(f"{ROOT}/singers/*.wav"), "built": gl(f"{ROOT}/sounds/first/*-v1-1.wav,{ROOT}/auditions/built-voice/*.wav"), "controls": gl(f"{HOME}/controls/*.wav")}
        return calibrate(backend(key), {k: v for k, v in groups.items() if v}, rounds, opt.get("--out"))
    raise SystemExit(__doc__)


if __name__ == "__main__": main()
