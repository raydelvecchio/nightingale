#!/usr/bin/env python3
"""Align: words and speech sounds, each with a start and an end, for any sung recording.

align.py FILE ["the words, if known"]   words (by speech-to-text when not given) and phonemes with times; writes FILE.align.json
align.py train [--hold SINGER] [--steps N]   teach the listener from the hand-aligned studio singers (the own model's analysed clips)
align.py test [--hold]                  boundary error in ms on clips it never saw: clean, and after a real separation (the truth test of corpus.py)
align.py read                           the labels of read speech against timings made by hand (the read takes of NUS-48E), as the speech sets are labelled
align.py said                           does hearing the sounds as said bring the labels nearer to sounds written down by hand
align.py es                             Spanish sounds by spelling rules and the English listeners, against the Spanish studio singers' hand timings

How it works
  1. words: faster-whisper, with a time for each word (or the words you give).
  2. sounds: each word becomes ARPABET by tools/phones.py (cmudict). A word it does not know makes the clip unusable, and it says so.
  3. times: a small network (models/corpus/align.pt) hears, for each 11.6 ms frame, which of the 39 sounds, silence (SP) or breath (AP) it is.
     It was taught on singing aligned by hand (GTSinger), with the same sound list and the same spectrogram the own model trains on, so its
     labels mean what that model expects. The best path through the known order of sounds (Viterbi) gives each sound its start and end.
What it cannot do: chopped or re-pitched vocals, vocoders, stacked harmonies, words speech-to-text gets wrong, languages other than English.
It reports how sure it is (`sure`, the mean probability along the path) so a caller can refuse a clip."""
import glob, json, math, os, re, sys, time, warnings

ROOT = os.path.abspath(os.path.join(__file__, "../../../.."))  # this file is in research/voice/tools: four steps up is the repository
C = f"{ROOT}/models/corpus"; PY = f"{C}/.venv/bin/python"
THREADS = os.environ.get("CORPUS_THREADS", "3")
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[k] = THREADS
# macOS keeps large blocks of memory a process has freed inside the process (1.3 GB of a listener's 3.2 GB, measured 12-28 03:45 with vmmap). With
# this setting they go back to the system at once. It is read when a process starts, so a job started without it starts itself once more with it.
_again = os.environ.get("MallocLargeCache") != "0"; os.environ["MallocLargeCache"] = "0"
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{C}/.venv") and sys.argv[1:2] not in (["mlxhear"], ["mlxserve"]):
    os.execv(PY, [PY, os.path.abspath(__file__), *sys.argv[1:]])
elif _again and __name__ == "__main__": os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]])
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")
try: os.nice(10) if __name__ == "__main__" else None
except OSError: pass
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), f"{ROOT}/tools"]  # the research tools beside this file (corpus), then the studio's tools (phones)
import numpy as np

# the same picture of sound and the same list of sounds as research/voice/tools/own.py, so labels made here mean what that model expects
SR = 44100; HOP = 512; NFFT = 2048; NMEL = 128; FMIN = 40; FMAX = 16000; FPS = SR / HOP
VOWS = "IY IH EH AE AA AO UH UW AH ER EY AY OW AW OY".split()
CONS = "P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y".split()
PH = ["SP", "AP"] + VOWS + CONS; PID = {p: i for i, p in enumerate(PH)}
FEAT = f"{ROOT}/TEMPORARY/own/data/feat"; CK = f"{C}/align.pt"
log = lambda *a: print(*a, flush=True)
_mb = None


def melspec(y):
    """ln mel spectrogram, exactly as research/voice/tools/own.py analyses a recording."""
    global _mb
    import librosa
    if _mb is None: _mb = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=NMEL, fmin=FMIN, fmax=FMAX)
    p = (NFFT - HOP) // 2; S = np.abs(librosa.stft(np.pad(y, (p, p + 1), mode="reflect"), n_fft=NFFT, hop_length=HOP, win_length=NFFT, window="hann", center=False))
    return np.log(np.clip(_mb @ S, 1e-5, None)).T.astype("f4")


def norm(mel):
    """Take the recording chain out: per mel band, the level of the louder half of the frames becomes zero."""
    e = mel.mean(1); m = mel[e >= np.median(e)].mean(0, keepdims=True); return (mel - m) / 2.


# ---------------------------------------------------------------- the listener
def net():
    import torch, torch.nn as nn

    class Res(nn.Module):
        def __init__(s, d, dil):
            super().__init__(); s.c1 = nn.Conv1d(d, d, 5, padding=2 * dil, dilation=dil); s.c2 = nn.Conv1d(d, d, 1); s.n = nn.GroupNorm(8, d); s.a = nn.GELU()
        def forward(s, x): return x + s.c2(s.a(s.n(s.c1(x))))

    class Net(nn.Module):
        def __init__(s, d=256):
            super().__init__(); s.inp = nn.Conv1d(NMEL, d, 5, padding=2); s.blocks = nn.ModuleList([Res(d, 2 ** i) for i in (0, 1, 2, 3, 0, 1, 2)])
            s.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True); s.drop = nn.Dropout(.1); s.out = nn.Linear(d, len(PH))
        def forward(s, x):  # x: batch, frames, mel
            h = s.inp(x.transpose(1, 2))
            for b in s.blocks: h = b(h)
            h, _ = s.gru(s.drop(h.transpose(1, 2))); return s.out(h)
    return Net()


_M = {}
def listener(path=None):
    import torch
    path = path or CK
    if path not in _M:
        if not os.path.exists(path): raise SystemExit(f"! the aligner is not trained yet ({os.path.relpath(path, ROOT)}): run `python research/voice/tools/align.py train`")
        torch.set_num_threads(int(THREADS)); m = net(); m.load_state_dict(torch.load(path, map_location="cpu")["net"]); _M[path] = m.eval()
    return _M[path]


SPEECH = f"{C}/charsiu"   # charsiu/en_w2v2_fc_10ms: a wav2vec 2.0 that names the English sound in every 10 ms of speech. It never heard singing, but it has heard
                          # a thousand hours of people, so it knows a new voice where the studio's own listener (three singers) loses its way
def _adopted_mix():
    try: return float(json.load(open(f"{C}/align-state.json")).get("mix") or 1.)
    except Exception: return 1.
MIX = float(os.environ.get("CORPUS_MIX") or _adopted_mix())   # the studio's own listener's share when the two are put together; 1 = alone (as before 12-28 03:00).
                                                             # What `adopt` wrote is used; CORPUS_MIX is for tests
MIX_SPEECH = float(os.environ.get("CORPUS_MIX_SPEECH", "0.0"))   # the same for talking instead of singing: the studio's own listener never heard speech, the speech model heard little else
LAG = float(os.environ.get("CORPUS_LAG", "0.0"))    # seconds the speech model's frames are moved later before the two are put together (measured, see notes/data.md)


def with_speech(): return MIX < 1 and os.path.exists(f"{SPEECH}/pytorch_model.bin")


def labels_by(speech=False):
    """What placed the sounds, for a clip's record."""
    st = state()
    if speech and MIX_SPEECH <= 0: return "the speech recogniser (charsiu en_w2v2_fc_10ms), the dictionary's sounds with the vowel heard"
    return f"aligner after {st.get('steps')} steps" + (" with the speech recogniser" if with_speech() else "")


def ok_for(clean):
    """Are the sound timings of a clip to be trusted? clean: the clip is one voice alone and dry (a studio take, a dry acapella, read speech). The aligner
    in use has a bar for each kind (BAR): it can have passed on clean voices and not yet on voices pulled out of a band."""
    st = state(); return bool(st.get("passed") or (clean and st.get("passed_clean")))


def speech_posteriors(y):
    """log probability of each sound per frame from the speech model, on this tool's frames and in its order of sounds. It has no breath: its
    silence stands for both silence and breath. Long audio goes through in pieces of 20 s (its cost grows with the square of the length)."""
    import torch
    from scipy.signal import resample_poly
    if "speech" not in _M:
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        torch.set_num_threads(int(THREADS)); sd = torch.load(f"{SPEECH}/pytorch_model.bin", map_location="cpu"); cfg = Wav2Vec2Config.from_pretrained(SPEECH); w2 = Wav2Vec2Model(cfg); head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size)
        w2.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("wav2vec2.")}, strict=False); head.load_state_dict(dict(weight=sd["lm_head.weight"], bias=sd["lm_head.bias"]))
        V = json.load(open(f"{SPEECH}/vocab.json")); _M["speech"] = (w2.eval(), head.eval(), np.array([V["[SIL]"], V["[SIL]"]] + [V[q] for q in PH[2:]]))
    w2, head, order = _M["speech"]; z = resample_poly(np.asarray(y, "f4"), 160, 441).astype("f4"); z = (z - z.mean()) / (z.std() + 1e-9); P = 20 * 16000; O = 16000; out = []; a = 0
    while a < len(z):
        b = min(len(z), a + P + O)
        with torch.no_grad(): lg = torch.log_softmax(head(w2(torch.from_numpy(z[a:b])[None]).last_hidden_state)[0], -1).numpy()
        if a: lg = lg[O // 320:]          # the first half of the overlap belongs to the piece before
        if b < len(z): lg = lg[:len(lg) - O // 320]
        out.append(lg); a = b - O if b < len(z) else b
    lg = np.concatenate(out); n = int(len(y) / SR * FPS) + 1; idx = np.clip(np.round((np.arange(n) / FPS - LAG) * 100).astype(int), 0, len(lg) - 1); return lg[idx][:, order]


def posteriors(y, path=None, both=None, mix=None):
    """log probability of each sound for each frame of mono 44.1 kHz audio: the studio's own listener, put together with the speech model when it is
    there (a weighted mean of the two in the log, made to sum to one again). mix: the studio's listener's share for this call (0 = the speech model alone)."""
    import torch
    mix = MIX if mix is None else mix
    if mix <= 0: return speech_posteriors(y)
    m = listener(path); x = torch.from_numpy(norm(melspec(np.asarray(y, "f4"))))[None]
    with torch.no_grad(): lp = torch.log_softmax(m(x)[0], -1).numpy()
    if (with_speech() if both is None else both) and mix < 1:
        c = speech_posteriors(y); n = min(len(lp), len(c)); lp = mix * lp[:n] + (1 - mix) * c[:n]; lp = lp - np.logaddexp.reduce(lp, 1, keepdims=True)
    return lp


# ---------------------------------------------------------------- the best path through a known order of sounds
def viterbi(lp, seq, opt, win=None):
    """lp: frames x classes log probabilities. seq: for each state the classes it may be (a tuple, e.g. (SP, AP) for a gap). opt: may the state be skipped.
    win: per state (first frame, last frame) it may occupy, or None. Returns for each state (start frame, end frame); skipped states get start == end."""
    T, S = len(lp), len(seq); em = np.full((T, S), -1e9, "f4")
    for j, cl in enumerate(seq):
        if isinstance(cl, dict): e = np.max(np.stack([lp[:, c] + pen for c, pen in cl.items()]), axis=0)   # the sound the dictionary gives, or (at a price) another one of its kind
        else: e = lp[:, cl[0]] if len(cl) == 1 else np.logaddexp.reduce(lp[:, list(cl)], axis=1)
        if win and win[j]: a, b = win[j]; e = e.copy(); e[:max(0, a)] = -1e9; e[max(a + 1, b):] = -1e9
        em[:, j] = e
    D = np.full((T, S), -1e18); bp = np.zeros((T, S), "i2"); D[0, 0] = em[0, 0]
    if S > 1 and opt[0]: D[0, 1] = em[0, 1]; bp[0, 1] = 1
    for t in range(1, T):
        stay = D[t - 1]; nxt = np.concatenate([[-1e18], D[t - 1, :-1]]); best = np.where(nxt > stay, nxt, stay); src = np.where(nxt > stay, 1, 0)
        if S > 2:
            sk = np.concatenate([[-1e18, -1e18], D[t - 1, :-2]]); can = np.concatenate([[False, False], np.array(opt[1:-1], bool)]); sk = np.where(can, sk, -1e18)
            src = np.where(sk > best, 2, src); best = np.where(sk > best, sk, best)
        D[t] = best + em[t]; bp[t] = src
    j = S - 1
    if S > 1 and opt[-1] and D[T - 1, S - 2] > D[T - 1, S - 1]: j = S - 2
    score = float(D[T - 1, j]); st = np.zeros(T, "i4")
    for t in range(T - 1, -1, -1): st[t] = j; j -= int(bp[t, j])
    out = []
    for j in range(S):
        f = np.flatnonzero(st == j); out.append((int(f[0]), int(f[-1]) + 1) if len(f) else None)
    last = 0
    for j in range(S):
        if out[j] is None: out[j] = (last, last)
        last = out[j][1]
    return out, score / T


def say(word):
    """A word as ARPABET sounds, or None when the dictionary does not have it."""
    import phones
    w = re.sub(r"[^a-z']", "", word.lower().replace("’", "'")).strip("'")
    for c in (w, w.replace("in'", "ing"), w + "g" if w.endswith("in") else w, w.replace("'", ""), re.sub(r"'s$", "", w)):
        if not c: continue
        try: return phones.say(c)
        except Exception: pass
    return None


def spell(word):
    """The sounds of a word the dictionary lacks (a name, a place, slang), guessed from its spelling by a small trained guesser (g2p_en, in this
    tool's own environment). None when it cannot. The caller notes the word as guessed."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if len(w) < 2 or len(w) > 24: return None
    try:
        if "g2p" not in _M:
            os.environ.setdefault("NLTK_DATA", f"{C}/nltk_data")
            from g2p_en import G2p
            _M["g2p"] = G2p()
        p = [re.sub(r"\d", "", x) for x in _M["g2p"].predict(w)]; return p if p and all(x in PID for x in p) else None
    except Exception: return None


STOPS = set("P B T D K G".split()); VID = [PID[v] for v in VOWS]; PRICE = -3.  # another vowel than the dictionary's must be about 20 times likelier (per frame) to be taken


# Sounds as said (said=True; for talking and wherever the accent is the point). The dictionary is American; people from Lagos, London or Bogota say
# other sounds, and a label that forces the dictionary's teaches the model that their sound is an American one said strangely. So every consonant
# may be heard as another of its kind (stop, hiss, nasal, glide) or as one of the swaps accents are known for, at a price per frame; an H at the
# start of a word and an R after a vowel may be left out. The recogniser decides, the price keeps it from flipping on a whim (set by measurement
# against sounds written down by hand: `python research/voice/tools/align.py said`).
KINDS = ["P B T D K G".split(), "F V TH DH S Z SH ZH HH CH JH".split(), "M N NG".split(), "L R W Y".split()]
ALSO = dict(TH="T D", DH="D T", V="B W", B="V", W="V", Y="JH", JH="Y", L="W", T="CH", D="JH")
PRICE_V = float(os.environ.get("ALIGN_PRICE_V", "-3."))   # the price of another vowel when said=True
PRICE_C = float(os.environ.get("ALIGN_PRICE_C", "-3."))   # the price of another consonant when said=True


def _others(q):
    k = next(k for k in KINDS if q in k); return [PID[x] for x in dict.fromkeys(k + ALSO.get(q, "").split()) if x != q]


def lattice(phs, flex=True, said=False):
    """The states for one word's sounds. With flex, what was sung may differ from the dictionary's American pronunciation: a vowel may be heard as another
    vowel when the sound says so clearly, and a stop at the end of the word may be left out (singin', las' night). With said, see above."""
    seq = []; opt = []
    for k, q in enumerate(phs):
        last = k == len(phs) - 1
        if flex and q in VOWS: seq.append({PID[q]: 0., **{v: (PRICE_V if said else PRICE) for v in VID if v != PID[q]}}); opt.append(False)
        elif flex and said and q in CONS:
            seq.append({PID[q]: 0., **{c: PRICE_C for c in _others(q)}})
            opt.append(bool((last and q in STOPS and len(phs) > 2) or (q == "HH" and k == 0 and len(phs) > 1) or (q == "R" and k > 0 and phs[k - 1] in VOWS and (last or phs[k + 1] not in VOWS))))
        else: seq.append((PID[q],)); opt.append(bool(flex and last and q in STOPS and len(phs) > 2))
    return seq, opt


# every sound swapped for another of its kind (vowel for a far vowel, consonant for a far consonant): the yardstick for "do these words fit at all"
SWAP = {**{v: VOWS[(i + 5) % len(VOWS)] for i, v in enumerate(VOWS)}, **{c_: CONS[(i + 9) % len(CONS)] for i, c_ in enumerate(CONS)}}


PAD = float(os.environ.get("ALIGN_PAD", ".5"))   # how far (s) a word's sounds may lie from where speech-to-text heard the word
MIND = (int(os.environ.get("ALIGN_MINV", "4")), int(os.environ.get("ALIGN_MINC", "2")))   # the least frames (11.6 ms each) a vowel and a consonant last


def align(y, words, path=None, lp=None, flex=True, swap=False, match=False, pad=None, mind=None, said=False):
    """y: mono 44.1 kHz. words: [(text, start s or None, end s or None)]. Returns dict: ph, starts, ends (seconds), word (index per phoneme, -1 for gaps),
    sure (0-1, mean probability along the path over sung frames), unknown (words the dictionary lacks), heard (sounds that were sung differently from
    the dictionary: [index, dictionary sound, sound heard]), or None when no word could be said.
    match=True adds `match`: sure divided by the sure of the same words with every sound swapped for another of its kind. Near 1 the listener cannot
    tell these words from nonsense of the same shape (wrong words, or a voice it cannot read); it does not depend on how bold the listener's numbers are."""
    lp = posteriors(y, path) if lp is None else lp; T = len(lp); pad = PAD if pad is None else pad; mind = MIND if mind is None else mind; vset = {PID[v] for v in VOWS}; guessed = []
    def build(mind):
        seq = [(PID["SP"], PID["AP"])]; opt = [True]; wi = [-1]; win = [None]; grp = [0]; unknown = []; g = 0; guessed.clear()
        for i, (w, a, b) in enumerate(words):
            p = say(w)
            if p is None:
                p = spell(w)
                if p is None: unknown.append(w); continue
                guessed.append(w)
            if swap: p = [SWAP.get(x, x) for x in p]
            sq, op = lattice(p, flex and not swap, said); ww = None if a is None else (int((a - pad) * FPS), int((b + pad) * FPS))
            for cl, o in zip(sq, op):  # a sound that must be sung lasts a few frames at least: it is laid out as that many states in a row
                g += 1; first = next(iter(cl)) if isinstance(cl, dict) else cl[0]; k = 1 if o else mind[0] if first in vset else mind[1]
                seq += [cl] * k; opt += [o] * k; wi += [i] * k; win += [ww] * k; grp += [g] * k
            g += 1; seq.append((PID["SP"], PID["AP"])); opt.append(True); wi.append(-1); win.append(None); grp.append(g)
        return seq, opt, wi, win, grp, unknown
    seq, opt, wi, win, grp, unknown = build(mind)
    if T < len(seq): seq, opt, wi, win, grp, unknown = build((1, 1))   # sung faster than that: no least lengths
    if len(seq) < 3 or T < len(seq): return None
    st0, score = viterbi(lp, seq, opt, win); st = []; sq2 = []; wi2 = []; j = 0
    while j < len(seq):  # the states of one sound become one stretch again
        k = j
        while k + 1 < len(seq) and grp[k + 1] == grp[j]: k += 1
        st.append((st0[j][0], st0[k][1])); sq2.append(seq[j]); wi2.append(wi[j]); j = k + 1
    seq, wi = sq2, wi2; ph = []; S = []; E = []; W = []; ps = []; heard = []
    for (a, b), cl, w in zip(st, seq, wi):
        if b <= a: continue
        if isinstance(cl, dict):
            best = max(cl, key=lambda c: lp[a:b, c].mean() + cl[c]); dic = next(c for c, pen in cl.items() if pen == 0.); nm = PH[best]
            if best != dic: heard.append([len(ph), PH[dic], nm])
            ps.append(np.exp(lp[a:b, best]).mean())
        elif len(cl) == 1: nm = PH[cl[0]]; ps.append(np.exp(lp[a:b, cl[0]]).mean())
        else: nm = "AP" if lp[a:b, PID["AP"]].mean() > lp[a:b, PID["SP"]].mean() and b - a >= 8 else "SP"
        if ph and ph[-1] == nm and nm in ("SP", "AP") and W[-1] == -1: E[-1] = b / FPS; continue
        ph.append(nm); S.append(a / FPS); E.append(b / FPS); W.append(w)
    out = dict(ph=ph, starts=[round(float(x), 4) for x in S], ends=[round(float(x), 4) for x in E], word=W, sure=round(float(np.mean(ps)) if ps else 0., 3), unknown=unknown, heard=heard, guessed=list(guessed))
    if match:  # like against like: the dictionary's sounds only, against the swapped ones
        a0 = out if not flex else align(y, words, path, lp, False, pad=pad, mind=mind); o = align(y, words, path, lp, False, swap=True, pad=pad, mind=mind); out["match"] = round(a0["sure"] / max(1e-4, o["sure"]), 2) if a0 and o else None
    return out


# ---------------------------------------------------------------- words by speech-to-text
_W = {}
STT = os.environ.get("CORPUS_STT", "cpu")    # which speech-to-text hears the words: "cpu" (faster-whisper small, on the processor), "mlx" (Whisper large-v3-turbo
MLXPY = f"{ROOT}/models/mlx/.venv/bin/python"  # through MLX on the graphics chip, in a helper process), "auto" (mlx when its model and environment are there)
TURBO = f"{C}/whisper-turbo-mlx"
SOCK = f"{ROOT}/TEMPORARY/corpus/tmp/hear.sock"   # where the one shared helper answers (started by `corpus.py start`): the model is in memory once, not once per job,
                                                  # and the jobs' requests are served one after another, so speech-to-text never takes more than one turn on the chip


def heard_by():
    """Which speech-to-text heard the last words (written into each clip)."""
    return _W.get("by", "nothing yet")


def _stt():
    return "mlx" if STT == "mlx" or (STT == "auto" and os.path.exists(f"{TURBO}/weights.safetensors") and os.path.exists(MLXPY)) else "cpu"


def _pick(top, p_top, p_en):
    """Speech-to-text guesses the language of singing badly (English house vocals come back as Korean or Welsh), so unless it is very sure of another
    language the words are heard as English. Returns (language, how sure)."""
    if top != "en" and p_top >= .85 and p_en < .05: return top, float(p_top)
    return "en", float(max(p_en, 1 - p_top) if top != "en" else p_top)


def lyric_words(text):
    """The words of a text that may hold lyrics among other things (an uploader's notes), in order, plain and lower case."""
    t = re.sub(r"<[^>]+>|https?://\S+", " ", text or "").replace("’", "'")
    return [w for w in (re.sub(r"[^a-z']", "", x.lower()).strip("'") for x in re.split(r"[\s/\-–—,.;:!?()\[\]\"]+", t)) if w]


def mend(W, lyrics, least=.4):
    """Words heard by speech-to-text, put right from written lyrics where the two clearly run side by side. W: [(text, start, end, probability)];
    lyrics: list of words (lyric_words). A heard word the lyrics confirm keeps its time; a heard stretch between two confirmed ones takes the lyrics'
    words for that place, spread over its time; words the lyrics have and nobody heard go in where there is room for them (0.2 s a word). Nothing is
    changed unless 40% of the heard words are confirmed (else these are not the lyrics of this stretch).
    Returns (words, share of the heard words confirmed, number of words changed or added)."""
    import difflib
    if not W or not lyrics: return list(W), 0., 0
    nw = lambda w: re.sub(r"[^a-z']", "", w.lower().replace("’", "'")).strip("'")
    H = [nw(w[0]) for w in W]; ops = difflib.SequenceMatcher(a=H, b=lyrics, autojunk=False).get_opcodes(); eq = sum(i2 - i1 for t, i1, i2, j1, j2 in ops if t == "equal")
    if eq < max(2, least * len(H)): return list(W), eq / max(1, len(H)), 0
    out = []; changed = 0
    for k, (t, i1, i2, j1, j2) in enumerate(ops):
        inner = 0 < k < len(ops) - 1; n = j2 - j1
        if t == "equal": out += [(lyrics[j1 + d], W[i1 + d][1], W[i1 + d][2], max(W[i1 + d][3], .9)) for d in range(i2 - i1)]
        elif t == "replace" and inner and n <= 2 * (i2 - i1) + 1 and W[i2 - 1][2] - W[i1][1] >= .15 * n:
            a, b = W[i1][1], W[i2 - 1][2]; out += [(lyrics[j1 + d], a + (b - a) * d / n, a + (b - a) * (d + 1) / n, .5) for d in range(n)]; changed += n
        elif t == "insert" and inner and out and i1 < len(W) and n <= 6 and W[i1][1] - out[-1][2] >= .2 * n:
            a, b = out[-1][2], W[i1][1]; out += [(lyrics[j1 + d], a + (b - a) * d / n, a + (b - a) * (d + 1) / n, .5) for d in range(n)]; changed += n
        elif t in ("replace", "delete"): out += [tuple(w) for w in W[i1:i2]]
    return out, eq / max(1, len(H)), changed


HEAR = dict(drop=os.environ.get("CORPUS_STT_DROP", "0") == "1", temps=(0.,), prompt=None)   # how speech-to-text is asked, set by measurement (12-28, notes/data.md): raising the temperature, telling it "this is a song" and dropping stretches it doubts each measured the same or worse, so none is on


def _keep(seg):
    """Is a stretch speech-to-text wrote down worth keeping? Not when it says itself that it is probably not speech, or when the text repeats
    (the usual ways it goes wrong on singing: words made up over a held note or over an instrumental gap)."""
    return not (seg.get("no_speech", 0) > .6 and seg.get("logp", 0) < -1.) and seg.get("comp", 1.) <= 2.4


def hear(y, lang=None, stt=None, opts=None, raw=False):
    """Words with times and how sure the listener is of each. y: mono 44.1 kHz. Returns (words [(text, start, end, probability)], language, its probability).
    A language given by the caller (the source states it) is used as it is. Words that were not in the language heard show up as low probabilities
    and as sounds the aligner cannot place. stt: "cpu" or "mlx" (default: the setting); opts: changes to HEAR; raw: also return the segments."""
    from scipy.signal import resample_poly
    o = {**HEAR, **(opts or {})}; z = resample_poly(np.asarray(y, "f4"), 160, 441).astype("f4"); z = z / (np.abs(z).max() + 1e-9) * .7; p_top = 1.; segs = None
    if (stt or _stt()) == "mlx" and not _W.get("mlx-broken"):
        try: segs, lang, p_top = _hear_mlx(z, lang, o); _W["by"] = "Whisper large-v3-turbo"
        except Exception as e:
            if stt: raise
            _W["mlx-broken"] = True; print(f"! speech-to-text on the graphics chip failed ({str(e)[:120]}); this job goes on with the processor's", flush=True)
    if segs is None:
        from faster_whisper import WhisperModel
        name = os.environ.get("CORPUS_WHISPER", "small"); _W["by"] = f"Whisper {name}"
        if name not in _W: _W[name] = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=int(THREADS))
        if lang is None:
            lang = "en"
            try: top, p_top, allp = _W[name].detect_language(z); lang, p_top = _pick(top, p_top, dict(allp).get("en", 0.))
            except Exception: pass
        seg, info = _W[name].transcribe(z, language=lang, beam_size=5, temperature=list(o["temps"]) if len(o["temps"]) > 1 else o["temps"][0], condition_on_previous_text=False, word_timestamps=True, vad_filter=False, initial_prompt=o["prompt"])
        segs = [dict(no_speech=float(s.no_speech_prob), comp=float(s.compression_ratio), logp=float(s.avg_logprob), words=[(w.word.strip(), float(w.start), float(w.end), float(w.probability)) for w in (s.words or []) if w.word.strip()]) for s in seg]
    W = [tuple(w) for s in segs if not o["drop"] or _keep(s) for w in s["words"]]
    return (W, lang, float(p_top), segs) if raw else (W, lang, float(p_top))


def _hear_mlx(z, lang, o):
    """Through the helper (Whisper large-v3-turbo on the graphics chip): the shared one when it is running, else one of this job's own.
    Returns (segments, language, its probability)."""
    import subprocess, socket, soundfile as sf
    os.makedirs(f"{ROOT}/TEMPORARY/corpus/tmp", exist_ok=True)
    f = f"{ROOT}/TEMPORARY/corpus/tmp/hear-{os.getpid()}.wav"; sf.write(f, z, 16000, subtype="FLOAT"); req = json.dumps(dict(file=f, lang=lang, temps=list(o["temps"]), prompt=o["prompt"])) + "\n"; r = None
    if os.path.exists(SOCK) and not _W.get("own-helper"):
        try:
            c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); c.settimeout(900); c.connect(SOCK)
            with c, c.makefile("rw") as io: io.write(req); io.flush(); l = io.readline()
            r = json.loads(l[2:]) if l.startswith("@@") else None
        except (OSError, ValueError): r = None
        if r is None: print("! the shared speech-to-text helper did not answer; this job starts one of its own", flush=True); _W["own-helper"] = time.time()
    if r is None:
        if _W.get("own-helper") and time.time() - _W["own-helper"] > 600: _W.pop("own-helper")   # look for the shared one again later
        w = _W.get("mlx")
        if w is None or w.poll() is not None:
            w = _W["mlx"] = subprocess.Popen([MLXPY, os.path.abspath(__file__), "mlxhear", TURBO], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{ROOT}/TEMPORARY/corpus/tmp/mlx-hear.log", "a"), text=True)
        w.stdin.write(req); w.stdin.flush()
        while True:
            l = w.stdout.readline()
            if not l: raise RuntimeError("the MLX speech-to-text helper stopped (see TEMPORARY/corpus/tmp/mlx-hear.log)")
            if l.startswith("@@"): r = json.loads(l[2:]); break
    try: os.remove(f)
    except OSError: pass
    if r.get("error"): raise RuntimeError(f"MLX speech-to-text: {r['error']}")
    return r["segs"], r["lang"], float(r["p"])


def _mlx_answer(q, model):
    """The helper's side of one request (runs under models/mlx/.venv): Whisper large-v3-turbo through MLX."""
    import mlx.core as mx, mlx_whisper, soundfile as sf
    from mlx_whisper.transcribe import ModelHolder
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
    try:
        z, _ = sf.read(q["file"], dtype="float32"); lang = q.get("lang"); p = 1.
        if lang is None:
            m = ModelHolder.get_model(model, mx.float16); mel = log_mel_spectrogram(z, n_mels=m.dims.n_mels, padding=N_SAMPLES)
            _, pr = m.detect_language(pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)); top = max(pr, key=pr.get); lang, p = _pick(top, float(pr[top]), float(pr.get("en", 0.)))
        t = tuple(q.get("temps") or (0.,)); r = mlx_whisper.transcribe(z, path_or_hf_repo=model, language=lang, temperature=t if len(t) > 1 else t[0], condition_on_previous_text=False, word_timestamps=True, verbose=None, initial_prompt=q.get("prompt"))
        S = [dict(no_speech=float(s.get("no_speech_prob", 0.)), comp=float(s.get("compression_ratio", 1.)), logp=float(s.get("avg_logprob", 0.)),
                  words=[(w["word"].strip(), float(w["start"]), float(w["end"]), float(w["probability"])) for w in s.get("words", []) if w["word"].strip()]) for s in r["segments"]]
        return dict(segs=S, lang=lang, p=p)
    except Exception as e: return dict(error=f"{type(e).__name__}: {e}")


def mlx_tidy(first=False, say=None):
    """MLX keeps freed memory for reuse and the pile grows with every stretch of another length (7 GB in ten minutes, 12-28). Capped at 512 MB and
    emptied after each request. say: a label, to print what is held (in use now, the most ever, kept for reuse)."""
    import mlx.core as mx
    if first: mx.set_cache_limit(512 * 1024 ** 2)
    else: mx.clear_cache()
    if say: print(f"{say}: memory in use {mx.get_active_memory() / 2 ** 30:.2f} GB, most so far {mx.get_peak_memory() / 2 ** 30:.2f} GB, kept for reuse {mx.get_cache_memory() / 2 ** 30:.2f} GB", flush=True)


def mlx_hear_worker(model):
    """A helper of one job's own: one line in and one line out per stretch of singing."""
    mlx_tidy(True)
    for l in sys.stdin: sys.stdout.write("@@" + json.dumps(_mlx_answer(json.loads(l), model)) + "\n"); sys.stdout.flush(); mlx_tidy()


def mlx_hear_server(model):
    """The shared helper: answers every job at SOCK, one request at a time. Ends when the jobs were told to stop (data-record/STOP-corpus) and nobody
    has asked for a minute, or when nobody has asked for half an hour."""
    import socket
    os.makedirs(os.path.dirname(SOCK), exist_ok=True)
    if os.path.exists(SOCK):
        try: c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); c.settimeout(2); c.connect(SOCK); c.close(); print("a shared speech-to-text helper is already running", flush=True); return
        except OSError: os.remove(SOCK)
    _mlx_answer(dict(file=None), model); mlx_tidy(True)   # nothing to read: only brings the packages in before the door opens
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.bind(SOCK); s.listen(32); s.settimeout(20); last = time.time(); n = 0; busy = 0.
    print(f"shared speech-to-text helper ready ({os.path.basename(model)})", flush=True)
    try:
        while True:
            try: c, _ = s.accept()
            except socket.timeout:
                idle = time.time() - last
                if (os.path.exists(f"{ROOT}/data-record/STOP-corpus") and idle > 60) or idle > 1800: break
                continue
            t = time.time()
            try:
                c.settimeout(600)
                with c, c.makefile("rw") as io:
                    l = io.readline()
                    if not l.strip(): continue   # someone only knocked to see whether the helper is alive
                    io.write("@@" + json.dumps(_mlx_answer(json.loads(l), model)) + "\n"); io.flush()
            except Exception as e: print(f"! a request failed: {type(e).__name__}: {e}", flush=True)
            last = time.time(); n += 1; busy += last - t; mlx_tidy(say=f"{n} stretches heard, {busy / n:.1f} s each" if n % 25 == 0 or n in (1, 5) else None)
    finally:
        try: os.remove(SOCK)
        except OSError: pass
    print(f"shared speech-to-text helper ended after {n} stretches", flush=True)


# ---------------------------------------------------------------- teaching it
def clips(hold=None):
    """The hand-aligned clips: (file, singer). Originals only: no invented people (~) and no clips of the separator's truth test."""
    out = []
    for f in sorted(glob.glob(f"{FEAT}/*/*.npz")):
        s = os.path.basename(os.path.dirname(f))
        if "~" in s or f.endswith(".tmp.npz"): continue
        out.append((f, s))
    return out


def heldout():
    """Clips nobody trains on: every 25th, and every clip used in the separator's truth test (their phoneme times identify them)."""
    tr = set(); S = json.load(open(f"{ROOT}/TEMPORARY/corpus/truth/set.json")) if os.path.exists(f"{ROOT}/TEMPORARY/corpus/truth/set.json") else []
    sig = set()
    for it in S:
        L = it.get("labels") or []
        for i in range(len(L) - 5): sig.add(tuple(round(L[i + k][2] - L[i + k][1], 2) for k in range(1, 5)))
    return sig


BANDS = f"{ROOT}/TEMPORARY/corpus/align-bands.npy"


def bands(per=3, sec=20.):
    """align.py bands: music without its voice, for teaching the aligner what a separator leaves behind. From the 50 MUSDB18-HQ test songs (the mix
    minus the true voice), three stretches of 20 s each, as mel pictures. None of it is in the truth test."""
    import soundfile as sf
    rng = np.random.default_rng(3); out = []
    for f in sorted(glob.glob(f"{ROOT}/TEMPORARY/web/stems/musdb18hq/test/*/mixture.wav")):
        v = f.replace("mixture.wav", "vocals.wav")
        if not os.path.exists(v): continue
        info = sf.info(f); n = int(sec * info.samplerate)
        for a in rng.integers(0, max(1, info.frames - n), per):
            x, sr = sf.read(f, start=int(a), frames=n, dtype="float32", always_2d=True); y, _ = sf.read(v, start=int(a), frames=n, dtype="float32", always_2d=True); z = (x - y).mean(1)
            if sr != SR or np.sqrt(np.mean(z ** 2)) < 3e-3: continue
            out.append(melspec(z).astype("f2"))
    if not out: log("! no band material found (TEMPORARY/web/stems/musdb18hq/test)"); return 0
    np.save(BANDS, np.concatenate(out)); log(f"band material for the aligner: {len(out)} stretches, {sum(len(o) for o in out) / FPS / 60:.0f} minutes ({os.path.relpath(BANDS, ROOT)})"); return len(out)


def _as_separated(x, band, rng):
    """What a separator hands back, imitated on the mel picture. x: the voice (ln amplitude, frames x mel); band: music of the same shape. The voice
    gets a delay or not, the band is put under it at some level, and a mask made from blurred, biased guesses of the two is laid over the sum: band
    comes through where the voice is strong, the voice is thinned where the band is."""
    from scipy.ndimage import uniform_filter
    V = np.exp(2 * x.astype("f8")); act = V.sum(1) > .1 * np.median(V.sum(1)[V.sum(1) > np.median(V.sum(1))]) if len(V) else None
    if rng.random() < .35:   # a delay: the line again, an eighth or a quarter later, twice
        k = int(rng.integers(13, 46)); g = 10 ** (-rng.uniform(6, 14) / 10); E = np.zeros_like(V); E[k:] += g * V[:-k]
        if 2 * k < len(V): E[2 * k:] += g * g * V[:-2 * k]
        V = V + E
    Bp = np.exp(2 * band.astype("f8")); r = rng.uniform(-12, 9); Bp = Bp * (V[act].mean() / (Bp.mean() + 1e-12)) / 10 ** (r / 10)   # the voice r dB over the band
    a = rng.uniform(.7, 1.6); c = np.exp(rng.uniform(-.5, 1.2)); Vh = uniform_filter(V, (3, 3)) * np.exp(rng.normal(0, .3, V.shape)); Bh = uniform_filter(Bp, (5, 3))
    M = Vh ** a / (Vh ** a + (c * Bh) ** a + 1e-20); S = M * (V + Bp)
    return (.5 * np.log(S + 1e-10)).astype("f4")


def train(hold=None, steps=4000, B=24, Tn=384, lr=2e-3, init=None, more=False):
    """more: also the teacher's lines (exact timings, sixteenth notes) and, on half of the examples, the voice as a separator would hand it back
    (`_as_separated`, band material from `align.py bands`). init: start from a saved aligner instead of from nothing.
    NUS-48E is never used here: its twelve singers are the test."""
    import torch, torch.nn.functional as F
    torch.set_num_threads(int(THREADS)); torch.manual_seed(1); rng = np.random.default_rng(1); sig = heldout(); X = []; Y = []; kept = 0; out = 0; BD = None
    if more:
        if not os.path.exists(BANDS): bands()
        BD = np.load(BANDS, mmap_mode="r") if os.path.exists(BANDS) else None
    for i, (f, s) in enumerate(clips()):
        if hold and s == hold: out += 1; continue
        if not (s.startswith("EN-") or (more and s.startswith("T-"))): continue
        try: z = np.load(f); ph = z["ph"]; d = z["dur"]; mf = f[:-4] + ".mel.npy"; mel = np.load(mf, mmap_mode="r") if os.path.exists(mf) else z["mel"]
        except Exception: continue
        if s.startswith("EN-") and (i % 25 == 0 or any(tuple(round(float(d[j + k]), 2) for k in range(4)) in sig for j in range(1, max(1, len(d) - 4)))): out += 1; continue
        if len(mel) < 60 or ph.max() >= len(PH): continue
        q = np.asarray(mel[::4], "f4"); e = q.mean(1); m0 = q[e >= np.median(e)].mean(0, keepdims=True).astype("f4")   # the clip's level per band, from every fourth frame (what norm() takes out)
        X.append((mel, m0)); Y.append(ph.astype("i8")); kept += 1   # the pictures stay on disk and are read where needed: the job holds little
    hrs = sum(len(x) for x, _ in X) / FPS / 3600; log(f"teaching the aligner on {kept} clips, {hrs:.1f} hours ({out} held out{', singer ' + hold + ' not used at all' if hold else ''}{'; teacher lines in; half of the examples as a separator would hand them back' if more and BD is not None else ''})")
    dev = torch.device(os.environ.get("CORPUS_DEVICE", "cpu")); m = net().to(dev); st0 = 0
    if init: ck0 = torch.load(init, map_location="cpu"); m.load_state_dict(ck0["net"]); st0 = int(ck0.get("steps") or 0); log(f"starting from {os.path.relpath(init, ROOT)} ({st0} steps)")
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.05)
    lens = np.array([len(x) for x, _ in X]); p = lens / lens.sum(); t0 = time.time(); run = 0.; acc = 0.
    def crop(i, n=None):
        mel, m0 = X[i]; a = int(rng.integers(0, max(1, len(mel) - Tn))); return np.asarray(mel[a:a + Tn], "f4") - m0, a
    for step in range(1, steps + 1):
        xb = np.zeros((B, Tn, NMEL), "f4"); yb = np.full((B, Tn), -100, "i8")
        for b in range(B):
            i = int(rng.choice(len(X), p=p)); x, a = crop(i); y = Y[i][a:a + Tn]; n = len(x)
            if BD is not None and rng.random() < .5 and n > 40:
                k0 = int(rng.integers(0, len(BD) - n)); x = _as_separated(x, np.asarray(BD[k0:k0 + n], "f4") - X[i][1], rng)
            # what a voice from a record brings and a studio take does not: another tone, a floor of noise, a band left underneath, a room
            k = int(rng.integers(-4, 5)); x = np.roll(x, k, 1) if k else x
            x = x + rng.uniform(-1.2, 1.2) * (np.arange(NMEL) / NMEL - .5)[None, :]
            if rng.random() < .6:
                j = int(rng.choice(len(X), p=p)); o, _ = crop(j); o = np.roll(o, int(rng.integers(0, len(o))), 0); o = np.resize(o, (n, NMEL)) if len(o) < n else o[:n]
                x = .5 * np.logaddexp(2 * x, 2 * o - rng.uniform(3.5, 8))
            if rng.random() < .5:
                from scipy.signal import lfilter
                pw = np.exp(2 * x); rho = rng.uniform(.9, .985); x = .5 * np.log(pw + rng.uniform(.02, .15) * (1 - rho) * lfilter([1], [1, -rho], pw, axis=0) * 8 + 1e-12)
            x = np.logaddexp(x, x.max() - rng.uniform(4, 9))
            e = x.mean(1); x = (x - x[e >= np.median(e)].mean(0, keepdims=True)) / 2.
            xb[b, :n] = x; yb[b, :n] = y
        yt = torch.from_numpy(yb).to(dev); out_ = m(torch.from_numpy(xb).to(dev)); loss = F.cross_entropy(out_.reshape(-1, len(PH)), yt.reshape(-1), ignore_index=-100, label_smoothing=.05)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sched.step()
        ok = yt >= 0; a_ = float((out_.argmax(-1)[ok] == yt[ok]).float().mean()); run = float(loss) if step == 1 else .98 * run + .02 * float(loss); acc = a_ if step == 1 else .98 * acc + .02 * a_
        if step % 100 == 0: log(f"  step {step}/{steps}  loss {run:.3f}  frames right {acc:.0%}  {(time.time() - t0) / step:.2f} s/step")
        if step % 500 == 0 or step == steps:
            path = CK.replace(".pt", "-hold.pt") if hold else CK.replace(".pt", "-new.pt"); torch.save(dict(net={k: v.detach().cpu() for k, v in m.state_dict().items()}, hold=hold, steps=st0 + step, hours=hrs, more=bool(more and BD is not None)), path + ".tmp"); os.replace(path + ".tmp", path)
    log(f"aligner saved: {os.path.relpath(path, ROOT)}")


# ---------------------------------------------------------------- how good is it
def _errs(pred, true):
    """ms between predicted and true starts of the same sounds, in order. pred, true: [(ph, start)]"""
    return [(p[0], (p[1] - t[1]) * 1000) for p, t in zip(pred, true) if p[0] == t[0]]


def _report(name, E):
    if not E: log(f"{name:46s} nothing to compare"); return None
    a = np.abs([e for _, e in E]); v = np.abs([e for p, e in E if p in VOWS]); c = np.abs([e for p, e in E if p in CONS])
    log(f"{name:46s} {len(a):6d} boundaries: median {np.median(a):5.1f} ms, 90% within {np.percentile(a, 90):5.1f} ms, within 20 ms {np.mean(a <= 20):4.0%}, 50 ms {np.mean(a <= 50):4.0%}"
        f" | vowel starts {np.median(v):5.1f} / {np.percentile(v, 90):5.1f} | consonant starts {np.median(c):5.1f} / {np.percentile(c, 90):5.1f}")
    return dict(n=int(len(a)), median=round(float(np.median(a)), 1), p90=round(float(np.percentile(a, 90)), 1), in20=round(float(np.mean(a <= 20)), 3), vowel_median=round(float(np.median(v)), 1), vowel_p90=round(float(np.percentile(v, 90)), 1))


# what the aligner must reach before its labels count as good: on twelve singers it never heard (sounds timed by hand), and on voices pulled out of a band
BAR = dict(unseen_median=20., unseen_p90=100., stem_median=40.)
UNSEEN = "twelve singers it never heard (NUS-48E, sounds timed by hand)"; STEM = "pulled out of a band by kimbl"


def state():
    """Which aligner is in use: steps, its test numbers, passed (True, False, or None when it was never tested)."""
    try: return json.load(open(f"{C}/align-state.json"))
    except Exception: return {}


def test(hold=None, n=250):
    """Boundary error on clips the aligner never saw. With --hold, on a singer it never heard at all. A newly trained aligner (align-new.pt) is
    copied to align-cand.pt first and that copy is tested, so training can go on writing; `adopt` then puts the tested copy to use."""
    import shutil
    new = CK.replace(".pt", "-new.pt"); cand = CK.replace(".pt", "-cand.pt")
    if not hold and os.path.exists(new): shutil.copyfile(new, cand)
    path = CK.replace(".pt", "-hold.pt") if hold else cand if os.path.exists(cand) else CK; sig = heldout(); rng = np.random.default_rng(2); R = {}
    if hold is None:
        import torch
        hold_s = torch.load(path, map_location="cpu").get("hold")
    else: hold_s = hold
    import torch
    A = list(enumerate(clips())); groups = [(f"a singer it never heard ({hold_s})", [(f, s) for i, (f, s) in A if s == hold_s])] if hold_s else [
        ("held-out clips of singers it knows", [(f, s) for i, (f, s) in A if i % 25 == 0 and s.startswith("EN-")]),
        ("twelve singers it never heard (NUS-48E, sounds timed by hand)", [(f, s) for i, (f, s) in A if s.startswith("NUS-")])]
    for who, C_ in groups:
      rng.shuffle(C_); E = []; sure = []
      for f, s in C_[:n if not (with_speech() and "NUS" in who) else 150]:
        z = np.load(f); mel = (z["mel"] if "mel" in z.files else np.load(f[:-4] + ".mel.npy") if os.path.exists(f[:-4] + ".mel.npy") else None); seq = z["seq"]; d = z["dur"].astype("f8"); st = np.concatenate([[0], np.cumsum(d)])[:-1]
        if mel is None or seq.max() >= len(PH): continue
        mel = mel.astype("f4"); wav = f"{ROOT}/TEMPORARY/own/data/extra/{s}/{os.path.basename(f)[:-4]}.wav"
        if with_speech() and os.path.exists(wav):   # the two listeners together need the sound itself, as on real clips
            import soundfile as sf
            y, sr_ = sf.read(wav, dtype="float32", always_2d=True); y = y.mean(1)
            if sr_ != SR:
                from scipy.signal import resample_poly
                g = math.gcd(sr_, SR); y = resample_poly(y, SR // g, sr_ // g).astype("f4")
            lp = posteriors(y, path)
        else:
            with torch.no_grad(): lp = torch.log_softmax(listener(path)(torch.from_numpy(norm(mel))[None])[0], -1).numpy()
        # the true order of sounds is given, as it is when words are known; gaps (SP, AP) are optional states
        sq = []; op = []; idx = []
        for j, p in enumerate(seq):
            if PH[p] in ("SP", "AP"):
                if not sq or len(sq[-1]) == 1: sq.append((PID["SP"], PID["AP"])); op.append(True); idx.append(-1)
            else: sq.append((int(p),)); op.append(False); idx.append(j)
        if not sq or len(sq[0]) == 1: sq.insert(0, (PID["SP"], PID["AP"])); op.insert(0, True); idx.insert(0, -1)
        if len(sq[-1]) == 1: sq.append((PID["SP"], PID["AP"])); op.append(True); idx.append(-1)
        if len(lp) < len(sq): continue
        al, sc = viterbi(lp, sq, op); pred = [(PH[seq[j]], al[k][0] / FPS) for k, j in enumerate(idx) if j >= 0]; true = [(PH[seq[j]], st[j]) for j in idx if j >= 0]
        E += _errs(pred, true); sure.append(np.exp(sc))
      if E: R["clean" if not R else who] = _report(f"clean studio singing, {who}:", E)
    # after a real separation: the truth test's voices are GTSinger clips, mixed into a band and pulled out again
    T = f"{ROOT}/TEMPORARY/corpus/truth"; S = json.load(open(f"{T}/set.json")) if os.path.exists(f"{T}/set.json") else []
    import soundfile as sf
    for nm, pat in (("the same voices, true voice with reverb/delay", "voice/{}.wav"), ("pulled out of a band by htdemucs", "stems/htdemucs/{}.flac"), ("pulled out of a band by bs1296", "stems/bs1296/{}.flac"), ("pulled out of a band by kimbl", "stems/kimbl/{}.flac")):
        E = []
        for it in S:
            if not it.get("labels") or (hold_s and hold_s not in it["voice"]) or not os.path.exists(f"{T}/{pat.format(it['id'])}"): continue
            if "voice/" in pat and not it["wet"]: continue
            y, _ = sf.read(f"{T}/{pat.format(it['id'])}", dtype="float32", always_2d=True); y = y.mean(1); lp = posteriors(y, path); L = [l for l in it["labels"] if l[2] <= len(y) / SR]
            sq = []; op = []; idx = []
            for j, (p, a, b) in enumerate(L):
                if p in ("SP", "AP"):
                    if not sq or len(sq[-1]) == 1: sq.append((PID["SP"], PID["AP"])); op.append(True); idx.append(-1)
                elif p in PID: sq.append((PID[p],)); op.append(False); idx.append(j)
            if not sq: continue
            if len(sq[0]) == 1: sq.insert(0, (PID["SP"], PID["AP"])); op.insert(0, True); idx.insert(0, -1)
            if len(sq[-1]) == 1: sq.append((PID["SP"], PID["AP"])); op.append(True); idx.append(-1)
            al, sc = viterbi(lp, sq, op); E += _errs([(L[j][0], al[k][0] / FPS) for k, j in enumerate(idx) if j >= 0], [(L[j][0], L[j][1]) for j in idx if j >= 0])
        R[nm] = _report(nm + ":", E)
    u = R.get(UNSEEN) or {}; k = R.get(STEM) or {}; why = []
    if not u or u["median"] > BAR["unseen_median"]: why.append(f"new singers: middle error {u.get('median')} ms, wanted {BAR['unseen_median']:.0f} or less")
    if not u or u["p90"] > BAR["unseen_p90"]: why.append(f"new singers: 90% within {u.get('p90')} ms, wanted {BAR['unseen_p90']:.0f} or less")
    if not k or k["median"] > BAR["stem_median"]: why.append(f"voices pulled out of a band: middle error {k.get('median')} ms, wanted {BAR['stem_median']:.0f} or less")
    R["steps"] = int(torch.load(path, map_location="cpu").get("steps") or 0); R["passed"] = not why; R["why"] = why; R["tested"] = time.strftime("%Y-%m-%d %H:%M"); R["with_speech"] = with_speech(); R["mix"] = MIX
    R["passed_clean"], R["passed_stems"] = _parts(R)
    nm_ = f"the aligner after {R['steps']} steps" + (f" with the speech recogniser ({MIX:.1f} to {1 - MIX:.1f}; the held-out clips of its own singers are heard by the studio's listener alone)" if with_speech() else "")
    if not hold: log(f"{nm_} passes its bar" if not why else f"! {nm_} is under its bar: " + "; ".join(why) + (". It passes the part for one voice alone (new singers), so dry voice-only clips and speech can be marked as trusted" if R["passed_clean"] else ""))
    json.dump(R, open(f"{C}/align-test{'-hold' if hold else ''}.json", "w"), indent=1); return R


def said_test():
    """align.py said: does hearing the sounds as said (instead of forcing the American dictionary's) bring the labels nearer to what people wrote down
    by hand? On 60 clips of the twelve NUS-48E singers (Singapore; sounds named and timed by hand), with the words known and no word times, as for
    read speech. For each way: the share of the hand-written sounds that the labels contain (found), the share of the labels' sounds that the hand
    labels contain (right), and the timing of the ones both have."""
    import difflib, pickle, soundfile as sf
    T = f"{ROOT}/TEMPORARY/corpus/truth"; N = json.load(open(f"{T}/nus/set.json")); cache = f"{T}/said-cache.pkl"; nw = lambda w: re.sub(r"[^a-z']", "", w.lower())
    def words_of(it):
        sg, cl = it["id"][4:].split("-"); m = json.load(open(f"{ROOT}/TEMPORARY/own/data/extra/NUS-{sg}/{cl}.json")); a, b = float(m["start"]), float(m["end"])
        d = json.load(open(f"{ROOT}/TEMPORARY/web/sets/nus48e/whisper_align/{sg}/sing/{os.path.basename(m['made_from'])[:-4]}.json")); out = []
        for w in d["whisper_words"]:
            t = (w["start"] + w["end"]) / 2 if isinstance(w, dict) else (w[1] + w[2]) / 2; tx = w["word"] if isinstance(w, dict) else w[0]
            if a <= t <= b and nw(tx): out.append(nw(tx))
        return out
    D = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    for it in N:
        if it["id"] in D: continue
        y, _ = sf.read(it["voice"], dtype="float32", always_2d=True); y = y.mean(1); a = posteriors(y, mix=1.); c = speech_posteriors(y); n = min(len(a), len(c)); D[it["id"]] = (a[:n].astype("f4"), c[:n].astype("f4"), words_of(it), len(y))
    pickle.dump(D, open(cache, "wb")); g = globals(); rows = []
    ways = [("the dictionary's sounds, forced", False, False, 0, 0), ("another vowel allowed, as for singing until now", True, False, 0, 0)] + [(f"sounds as said, price {pv:g} for a vowel and {pc:g} for a consonant", True, True, pv, pc) for pv, pc in ((-3, -3), (-2, -2), (-1.5, -1.5), (-1, -1), (-.5, -.5), (-2, -3), (-1, -3), (-3, -1.5), (-1.5, -2.5))]
    for mixn, mix in (("the speech recogniser alone", 0.), ("both listeners, 0.6 of the studio's", .6)):
        log(mixn)
        for nm, flex, said, pv, pc in ways:
            g["PRICE_V"], g["PRICE_C"] = pv, pc; E = []; nt = 0; npred = 0; hit = 0; changed = 0
            for it in N:
                a, c, W, ny = D[it["id"]]; lp = c if mix == 0 else mix * a + (1 - mix) * c; lp = lp - np.logaddexp.reduce(lp, 1, keepdims=True)
                al = align(np.zeros(ny, "f4"), [(w, None, None) for w in W], lp=lp, flex=flex, said=said)
                if not al: continue
                true = [(p_, t_) for p_, t_, _ in it["labels"] if p_ not in ("SP", "AP")]; pred = [(p_, t_) for p_, t_ in zip(al["ph"], al["starts"]) if p_ not in ("SP", "AP")]; nt += len(true); npred += len(pred); changed += len(al["heard"])
                for blk in difflib.SequenceMatcher(a=[p_ for p_, _ in pred], b=[p_ for p_, _ in true], autojunk=False).get_matching_blocks():
                    hit += blk.size; E += [(pred[blk.a + k][1] - true[blk.b + k][1]) * 1000 for k in range(blk.size)]
            e = np.abs(E); r = dict(way=nm, mix=mix, found=round(hit / nt, 3), right=round(hit / npred, 3), median=round(float(np.median(e)), 1), p90=round(float(np.percentile(e, 90)), 1), changed=round(changed / npred, 3)); rows.append(r)
            log(f"  {nm:62s} found {r['found']:.1%}, right {r['right']:.1%}, middle error {r['median']:5.1f} ms, 90% within {r['p90']:6.1f} ms; {r['changed']:.1%} of sounds heard differently from the dictionary")
    json.dump(rows, open(f"{C}/align-said.json", "w"), indent=1); return rows


# ---------------------------------------------------------------- Spanish (measured 12-28 04:20; not yet used for clips)
# Spanish spelling is close to its sounds, so the words become sounds by rule (Latin American: c and z as S, ll as Y), in the own model's sound names
# (its Spanish singers' e, o, the tap and the trill are tokens of their own; the rest are the English names). There is no listener that has heard
# Spanish, so the English ones hear each Spanish sound as its nearest English ones. On the two Spanish studio singers (60 clips, hand timings): 93% of
# the hand-written sounds are in the rule's, middle error 25 ms, 63% within 50 ms, 90% within 436 ms: labels of the "best available" kind only.
NEAR_ES = {"e": ("EH", "EY"), "o": ("OW", "AO"), "ɾ": ("R", "D", "T"), "r": ("R",), "V": ("V", "B"), "DH": ("DH", "D"), "HH": ("HH", "K"), "JH": ("JH", "Y"), "Y": ("Y", "IY", "JH"), "W": ("W", "UW"), "AA": ("AA", "AH", "AE"), "IY": ("IY", "IH"), "UW": ("UW", "UH")}


def es_sounds(word):
    """A Spanish word -> its sounds, in the own model's names."""
    import unicodedata
    L = [ch for ch in unicodedata.normalize("NFC", word.lower()) if ch.isalpha()]; n = len(L); out = []; i = 0; V = "aeiouáéíóúü"
    while i < n:
        ch = L[i]; nx = L[i + 1] if i + 1 < n else ""; n2 = L[i + 2] if i + 2 < n else ""; pv = L[i - 1] if i else ""; k = 1; t = None
        if ch == "c" and nx == "h": t, k = "CH", 2
        elif ch == "l" and nx == "l": t, k = ("JH" if i == 0 else "Y"), 2
        elif ch == "r" and nx == "r": t, k = "r", 2
        elif ch == "q": t, k = "K", (2 if nx == "u" else 1)
        elif ch == "g" and nx == "u" and n2 and n2 in "eiéí": t, k = "G", 2
        elif ch == "g": t = "HH" if nx and nx in "eiéí" else "G"
        elif ch == "c": t = "S" if nx and nx in "eiéí" else "K"
        elif ch == "z": t = "S"
        elif ch == "j": t = "HH"
        elif ch == "ñ": t = "N"
        elif ch in "bv": t = "B" if i == 0 or pv in "mn" else "V"
        elif ch == "d": t = "D" if i == 0 or pv in "nl" else "DH"
        elif ch == "r": t = "r" if i == 0 or pv in "nls" else "ɾ"
        elif ch == "x": out.append("K"); t = "S"
        elif ch == "y": t = "IY" if n == 1 or not (nx and nx in V) and not (pv and pv in V) else ("JH" if i == 0 or pv in "nl" else "Y")
        elif ch == "w": t = "W"
        elif ch == "n": t = "NG" if nx and (nx in "gkjq" or (nx == "c" and not (n2 and n2 in "eiéí"))) else "N"
        elif ch in "aá": t = "AA"
        elif ch in "eé": t = "e"
        elif ch in "oó": t = "o"
        elif ch == "í": t = "IY"
        elif ch == "ú": t = "UW"
        elif ch == "ü": t = "W"
        elif ch == "i": t = "Y" if (nx and nx in V and nx not in "ií") or (pv and pv in "aeoáéó") else "IY"
        elif ch == "u": t = "W" if (nx and nx in V and nx not in "uú") or (pv and pv in "aeoáéó") else "UW"
        elif ch in "klmpstf": t = ch.upper()
        if t: out.append(t)   # h is silent; a letter Spanish does not have is left out
        i += k
    return out


def align_es(y, words, lp=None, pad=None):
    """Spanish words [(word, start s or None, end s or None)] -> the same answer as align(), with Spanish sounds. Best available only (see above)."""
    lp = posteriors(y) if lp is None else lp; pad = PAD if pad is None else pad; sq = [(PID["SP"], PID["AP"])]; op = [True]; win = [None]; tok = [None]; wi = [-1]
    for i, (w, a, b) in enumerate(words):
        snd = es_sounds(w)
        if not snd: continue
        for t in snd: sq.append(tuple(PID[x] for x in NEAR_ES.get(t, (t,)))); op.append(False); tok.append(t); wi.append(i); win.append(None if a is None else (int((a - pad) * FPS), int((b + pad) * FPS)))
        sq.append((PID["SP"], PID["AP"])); op.append(True); win.append(None); tok.append(None); wi.append(-1)
    if len(sq) < 3 or len(lp) < len(sq): return None
    st, score = viterbi(lp, sq, op, win if any(win) else None); ph = []; S = []; E = []; W = []; ps = []
    for (a, b), cl, t, w in zip(st, sq, tok, wi):
        if b <= a: continue
        if t: nm = t; ps.append(np.exp(np.logaddexp.reduce(lp[a:b, list(cl)], axis=1)).mean())
        else: nm = "AP" if lp[a:b, PID["AP"]].mean() > lp[a:b, PID["SP"]].mean() and b - a >= 8 else "SP"
        if ph and ph[-1] == nm and nm in ("SP", "AP") and W[-1] == -1: E[-1] = b / FPS; continue
        ph.append(nm); S.append(a / FPS); E.append(b / FPS); W.append(w)
    return dict(ph=ph, starts=[round(float(x), 4) for x in S], ends=[round(float(x), 4) for x in E], word=W, sure=round(float(np.mean(ps)) if ps else 0., 3), unknown=[], heard=[], guessed=[])


def es_test(n=60):
    """align.py es: Spanish sounds by spelling rules and the English listeners, against the two Spanish studio singers' hand timings."""
    import difflib, random, unicodedata, soundfile as sf
    from scipy.signal import resample_poly
    GT = {"a": "AA", "e": "e", "i": "IY", "o": "o", "u": "UW", "s": "S", "n": "N", "ɾ": "ɾ", "t̪": "T", "m": "M", "l": "L", "k": "K", "d̪": "D", "p": "P", "ð": "DH", "c": "K", "j": "Y", "b": "B", "r": "r", "w": "W", "β": "V", "f": "F",
          "θ": "TH", "ɟʝ": "JH", "ɣ": "G", "x": "HH", "ʝ": "Y", "ɲ": "N", "ɡ": "G", "ŋ": "NG", "tʃ": "CH", "ç": "HH", "ʎ": "L", "ɟ": "G"}   # as research/voice/tools/own.py reads GTSinger's Spanish
    same = lambda q: {"TH": "S", "JH": "Y", "V": "B", "DH": "D", "NG": "N"}.get(q, q)   # one letter's variants (c and z by region, ll, b and v, d, n before k) count as found
    mf = f"{ROOT}/TEMPORARY/own/data/dl/gts_Spanish_meta.json"
    if not os.path.exists(mf): return log("! the Spanish studio singers are not on disk (TEMPORARY/own/data/dl/gts_Spanish_meta.json)")
    rng = random.Random(7); by = {}; E = []; nt = 0
    for it in json.load(open(mf)):
        w = f"{ROOT}/TEMPORARY/own/data/gts/{it['wav_fn']}"
        if os.path.exists(w) and 4 <= sum(it["ph_durs"]) <= 16: by.setdefault(it["singer"], []).append((it, w))
    items = []
    for sg in sorted(by): rng.shuffle(by[sg]); items += by[sg][:n // len(by)]
    for it, w in items:
        y, sr = sf.read(w, dtype="float32", always_2d=True); y = y.mean(1)
        if sr != SR: g_ = math.gcd(sr, SR); y = resample_poly(y, SR // g_, sr // g_).astype("f4")
        words = [(re.sub(r"[^a-záéíóúüñ]", "", t.lower()), None, None) for t in it["txt"] if t not in ("<SP>", "<AP>")]; al = align_es(y, [q for q in words if q[0]]); true = []; t = 0.
        for q, d in zip(it["ph"], it["ph_durs"]):
            if q not in ("<SP>", "<AP>"): true.append((GT.get(unicodedata.normalize("NFC", q[:-3]), q[:-3]), t))
            t += d
        nt += len(true)
        if not al: continue
        pred = [(q, t_) for q, t_ in zip(al["ph"], al["starts"]) if q not in ("SP", "AP")]
        for blk in difflib.SequenceMatcher(a=[same(q) for q, _ in pred], b=[same(q) for q, _ in true], autojunk=False).get_matching_blocks(): E += [(pred[blk.a + j][1] - true[blk.b + j][1]) * 1000 for j in range(blk.size)]
    e = np.abs(E); log(f"Spanish, {len(items)} clips of {len(by)} studio singers: hand-written sounds found {len(e) / max(1, nt):.0%}, middle error {np.median(e):.1f} ms, 90% within {np.percentile(e, 90):.0f} ms, within 20 ms {np.mean(e <= 20):.0%}, within 50 ms {np.mean(e <= 50):.0%}")


def read_test(per=4):
    """align.py read: how well are spoken sentences labelled? The read takes of NUS-48E (twelve people reading song words aloud, every sound named
    and timed by hand), cut at their pauses into clips of 3 to 12 s as `corpus.py spoken` cuts the speech sets; the words given, no word times,
    exactly as for those. Writes models/corpus/align-read.json."""
    import difflib, pickle, soundfile as sf
    from scipy.signal import resample_poly
    W = f"{ROOT}/TEMPORARY/web/sets/nus48e"; cache = f"{ROOT}/TEMPORARY/corpus/truth/read-cache.pkl"; nw = lambda w: re.sub(r"[^a-z']", "", w.lower().replace("\u2019", "'"))
    D = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}; takes = sorted(glob.glob(f"{W}/corpus/*/read/*.wav"))
    if not takes: return log("! the read takes of NUS-48E are not on disk (TEMPORARY/web/sets/nus48e/corpus/SINGER/read/)")
    for f in takes:
        sg, sn = f.split("/")[-3], os.path.basename(f)[:-4]; wj = f"{W}/whisper_align/{sg}/read/{sn}.json"
        if (sg, sn, 0) in D or not os.path.exists(f[:-4] + ".txt") or not os.path.exists(wj): continue
        L = [(float(a), float(b), q.upper()) for a, b, q in (l.split() for l in open(f[:-4] + ".txt") if len(l.split()) == 3)]
        L = [(a, b, "SP" if q in ("SIL", "SP") else q) for a, b, q in L]; ww = [(nw(w["word"]), (w["start"] + w["end"]) / 2) for w in json.load(open(wj))["whisper_words"] if nw(w["word"])]
        gaps = [(a + b) / 2 for a, b, q in L if q == "SP" and b - a >= .25]; cuts = []; a = gaps[0] if gaps else 0.   # cut in the middle of a pause, as a read sentence comes
        for g_ in gaps[1:]:
            if g_ - a >= 3.:
                if g_ - a <= 12.: cuts.append((a, g_))
                a = g_
        y, sr = sf.read(f, dtype="float32", always_2d=True); y = y.mean(1)
        if sr != SR: g_ = math.gcd(sr, SR); y = resample_poly(y, SR // g_, sr // g_).astype("f4")
        for k, (a, b) in enumerate(cuts[::max(1, len(cuts) // per)][:per]):
            x = y[int(a * SR):int(b * SR)]; lab = [(q, max(0., s_ - a)) for s_, e_, q in L if e_ > a and s_ < b and PH_OK(q)]; words = [w for w, t in ww if a <= t <= b]
            if len(words) < 2 or len(lab) < 5: continue
            oa = posteriors(x, mix=1.); c = speech_posteriors(x); n = min(len(oa), len(c)); D[(sg, sn, k)] = (oa[:n].astype("f4"), c[:n].astype("f4"), words, lab, len(x))
        D.setdefault((sg, sn, 0), None); pickle.dump(D, open(cache, "wb"))
    rows = []; items = [(k, v) for k, v in sorted(D.items()) if v]
    log(f"read speech with hand timings: {len(items)} clips of {len({k[0] for k, _ in items})} people, {sum(v[4] for _, v in items) / SR / 60:.1f} minutes")
    for nm, mix in (("the speech recogniser alone (as the speech sets are labelled)", 0.), ("0.3 of the studio's own listener", .3), ("0.6 of the studio's own (as singing is labelled)", .6), ("the studio's own listener alone", 1.)):
        E = []; nt = npred = hit = 0; S = []
        for _, (oa, c, words, lab, ny) in items:
            lp = c if mix == 0 else oa if mix == 1 else mix * oa + (1 - mix) * c; lp = lp - np.logaddexp.reduce(lp, 1, keepdims=True)
            al = align(np.zeros(ny, "f4"), [(w, None, None) for w in words], lp=lp)
            if not al: continue
            true = [(q, t) for q, t in lab if q not in ("SP", "AP")]; pred = [(q, t) for q, t in zip(al["ph"], al["starts"]) if q not in ("SP", "AP")]; nt += len(true); npred += len(pred); S.append(al["sure"])
            for blk in difflib.SequenceMatcher(a=[q for q, _ in pred], b=[q for q, _ in true], autojunk=False).get_matching_blocks():
                hit += blk.size; E += [(pred[blk.a + j][1] - true[blk.b + j][1]) * 1000 for j in range(blk.size)]
        e = np.abs(E); r = dict(way=nm, mix=mix, clips=len(S), found=round(hit / max(1, nt), 3), right=round(hit / max(1, npred), 3), median=round(float(np.median(e)), 1), p90=round(float(np.percentile(e, 90)), 1), in20=round(float(np.mean(e <= 20)), 3), in50=round(float(np.mean(e <= 50)), 3)); rows.append(r)
        log(f"  {nm:62s} hand-written sounds found {r['found']:.1%}, middle error {r['median']:5.1f} ms, 90% within {r['p90']:6.1f} ms, within 20 ms {r['in20']:.0%}, within 50 ms {r['in50']:.0%}")
    json.dump(dict(clips=len(items), people=len({k[0] for k, _ in items}), minutes=round(sum(v[4] for _, v in items) / SR / 60, 1), rows=rows, when=time.strftime("%Y-%m-%d %H:%M")), open(f"{C}/align-read.json", "w"), indent=1); return rows


PH_OK = lambda q: q in PID


def _parts(R):
    """The bar has two parts: one voice alone (singers it never heard), and voices pulled out of a band. (clean passed, stems passed)."""
    u = R.get(UNSEEN) or R.get("unseen") or {}; k = R.get(STEM) or R.get("stem") or {}
    return bool(u and u["median"] <= BAR["unseen_median"] and u["p90"] <= BAR["unseen_p90"]), bool(k and k["median"] <= BAR["stem_median"])


def adopt():
    """Put the aligner that `test` last tested to use (align-cand.pt -> align.pt) and note its numbers beside it, so every label says which aligner made it."""
    cand = CK.replace(".pt", "-cand.pt")
    if not os.path.exists(cand): log("! nothing to adopt: run `python research/voice/tools/align.py test` on a newly trained aligner first"); return
    try: R = json.load(open(f"{C}/align-test.json"))
    except Exception: R = {}
    pc, ps = _parts(R)
    os.replace(cand, CK); json.dump(dict(steps=R.get("steps"), passed=R.get("passed"), passed_clean=pc, passed_stems=ps, why=R.get("why"), unseen=R.get(UNSEEN), stem=R.get(STEM), with_speech=R.get("with_speech"), mix=R.get("mix"), adopted=time.strftime("%Y-%m-%d %H:%M")), open(f"{C}/align-state.json", "w"), indent=1)
    log(f"the aligner after {R.get('steps')} steps" + (f" with the speech recogniser ({R.get('mix')} to {round(1 - R.get('mix'), 2)})" if R.get("with_speech") else "") + " is now the one in use"
        + ("" if R.get("passed") else ": trusted on one voice alone (dry voice-only clips), not yet on voices pulled out of a band (those stay marked as the best available)" if pc else " (under its bar: its labels are marked as the best available, not as good)"))


def main():
    a = sys.argv[1:]
    if not a: print(__doc__); return
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else d
    if a[0] == "mlxhear": mlx_hear_worker(a[1])
    elif a[0] == "mlxserve": mlx_hear_server(a[1] if len(a) > 1 else TURBO)
    elif a[0] in ("train", "test"):
        import corpus
        corpus.guard(f"aligner {a[0]}", room=1.8 if a[0] == "test" else 1.3)   # experiments run one at a time, make room for themselves, and end themselves when memory is short
        if a[0] == "train": train(hold=opt("--hold"), steps=int(opt("--steps", 4000)), B=int(opt("--batch", 24)), lr=float(opt("--lr", 2e-3)), init=opt("--init"), more="--more" in a)
        else: test(hold=opt("--hold") if "--hold" in a else None)
    elif a[0] == "adopt": adopt()
    elif a[0] == "said":
        import corpus
        corpus.guard("sounds as said", room=1.5); said_test()
    elif a[0] == "es":
        import corpus
        corpus.guard("Spanish sounds against hand timings", room=1.5); es_test()
    elif a[0] == "read":
        import corpus
        corpus.guard("labels of read speech against hand timings", room=1.5); read_test(int(opt("--per", 4)))
    elif a[0] == "bands": bands()
    else:
        import soundfile as sf
        y, sr = sf.read(a[0], dtype="float32", always_2d=True); y = y.mean(1)
        if sr != SR:
            from scipy.signal import resample_poly
            g = math.gcd(sr, SR); y = resample_poly(y, SR // g, sr // g).astype("f4")
        if len(a) > 1: W = [(w, None, None) for w in a[1].split()]; lang = "given"
        else: H, lang, lpb = hear(y); W = [(w, s, e) for w, s, e, _ in H]; log(f"heard ({lang}): " + " ".join(w for w, *_ in W))
        r = align(y, W)
        if r is None: log("! no sound could be placed: no known words"); return
        if r["unknown"]: log("! words the dictionary does not have (left out): " + ", ".join(r["unknown"]))
        for p, s, e in zip(r["ph"], r["starts"], r["ends"]): log(f"  {s:7.3f} {e:7.3f}  {p}")
        log(f"how sure: {r['sure']:.2f} (under 0.5 the words or the sounds are probably wrong)"); json.dump(r, open(a[0] + ".align.json", "w"), indent=1)


if __name__ == "__main__": main()
