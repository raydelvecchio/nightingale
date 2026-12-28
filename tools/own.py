"""The studio's own singer: a singing model trained on this computer from recordings of real singers. It reads the same scores as vocal.py.
own.py write scores/NAME.txt [--voice V] [--set key=value,...] [--stage bank|net] [--out SET] | try "words" [VOICE] [NOTE] | voices | train [acoustic|pitch|all] [--steps N] [--only house] [--as NAME] [--batch B] [--lr R] | check SET | verify [VOICE] [NOTE] | data | prep | setup

What it is
  Nothing here is a hand-set formant. Three learned parts, all in models/own (never committed):
  1. an acoustic model (ckpt/acoustic.pt): phonemes + timing + pitch curve + singer + technique + expression curves -> a mel spectrogram, by rectified flow.
  2. a performance model (ckpt/pitch.pt): the written notes -> a human pitch curve (slides, overshoot, vibrato, drift) together with how loudness, breath
     and tension move inside each note and phrase; drawn afresh for every take (seed), so two takes differ as two takes of a person do.
  3. a vocoder (voc/): the published openvpi pc-nsf-hifigan (44.1 kHz), used as is. It turns mel + pitch into sound.
  Before the networks are trained, `--stage bank` sings from the voicebank: real phoneme units of one singer (their analysed spectra, never their audio),
  chosen by context and pitch, stretched to the score's timing and joined; their own pitch movement is laid over the written notes.

Voices
  A voice is a mix of the singers the model learned plus default expression. `own.py voices` lists them. Write your own in models/own/voices/NAME.voice
  or in a score (`voice NAME like=ana mix=EN-Alto-1:0.5,EN-Alto-2:0.5 breath=1 ...`). Keys:
    mix      SINGER:WEIGHT,...   whose throat: weights are normalised; mixing two singers invents a third
    pitch    SINGER              whose way of moving between notes (default: the heaviest singer in mix that the pitch model knows)
    breath   -3..3   air in the tone, in standard deviations from that singer's usual (0)      tension  -3..3  pressed, bright tone against soft, dark
    energy   -3..3   effort / loudness of the tone itself                                       vibrato  0..2   scale on the vibrato the pitch model sings (1 = as learned)
    tech     any of mix falsetto breathy pharyngeal vibrato glissando belt fry straight (joined with +)
    oct      whole octaves added to every note (a man reading a woman's line)                   steps    solver steps (quality against time, default 24)
    life     0..2    how much loudness, breath and tension move inside notes and phrases (1 = as the singers did, 0 = held still)
    tune     0..1    how exactly each note sits on its written pitch (0 = wherever the singer landed, 1 = dead centre; slides and vibrato stay)
    clarity  -2..3   how firmly consonants are made (0 = as that singer usually does)            sharp    1..3   pushes the sound away from the average (crisper, more contrast; 1 = off)
    style    studio | house | teacher, with an optional amount (house:1.5, house:.5): which world the take is sung in, both how it is voiced and how it moves
    depth    0..1    how much of the sound the flow decoder re-imagines from the smooth first guess (0 = smooth and plain, 1 = everything; default .5)
  In a score, `take body=NAME` picks the voice (ana, leo, nox, wisp, belt exist, so every vocal.py score sings unchanged), and a take may override
  breath= tension= energy= vibrato= tech= (any voice key) for that take alone. A word ending in ! is sung with more effort, ? with less,
  and one word can set its own: hold:A4:2:energy=2,vibrato=0,breath=1,clarity=1,tech=falsetto (added to the voice's settings; vibrato multiplies).

Making it better (repeatable; every run continues from the last checkpoint)
  1. put more singing in TEMPORARY/own/data (training data is temporary: `own.py forget` empties it when training is over): GTSinger (any language folder with its processed metadata.json; `python models/own/src/dl_gts.py`), VocalSet (data/vocalset),
     or aligned recordings (the data contract is in research/voice/notes/own.md) as data/extra/SINGER/NAME.wav + NAME.json {"ph": [...ARPABET...], "ph_durs": [...seconds...], "notes": [...midi or 0...]}.
  2. `own.py prep` analyses whatever is new into data/feat (mel, pitch, breathiness, tilt, loudness per frame).
  3. `own.py train all --steps 20000` trains both models further (new singers get a new voice slot automatically); logs/train-*.log has the loss,
     ckpt/*.pt is rewritten every 1000 steps and a test phrase is rendered to models/own/renders/ at every checkpoint so you can hear progress.
  More data and more steps both help: the acoustic model keeps sharpening for 100k+ steps; new singers and techniques become new voices and controls.
"""
import glob, json, math, os, random, re, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWN = f"{ROOT}/models/own"; PY = f"{OWN}/.venv/bin/python"
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{OWN}/.venv") and not (len(sys.argv) > 1 and sys.argv[1] == "setup"):
    os.execv(PY, [PY, os.path.abspath(__file__), *sys.argv[1:]])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, soundfile as sf

SR = 44100; HOP = 512; NFFT = 2048; NMEL = 128; FMIN = 40; FMAX = 16000; FPS = SR / HOP
VOWS = "IY IH EH AE AA AO UH UW AH ER EY AY OW AW OY".split()
CONS = "P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y".split()
# sounds English does not have, from the other languages the singers sing in: their own tokens, so they teach timbre without bending English vowels
XVOW = ["e", "o", "y", "ø", "œ", "ʏ", "ɨ", "ɯ", "ʉ", "ɵ", "ɑ̃", "ɔ̃", "ɛ̃", "ɰ̃"] + ["zh:" + x for x in "an ang e en eng ia ian iang iao ie in ing iong iou ong ua uai uan uang uei uen uo van ve vn".split()]
XCON = ["ts", "dz", "pf", "r", "ɾ", "ʁ", "ɥ", "ʔ", "zh:r"]
PH = ["SP", "AP"] + VOWS + CONS + XVOW + XCON; PID = {p: i for i, p in enumerate(PH)}; NPH0 = 2 + len(VOWS) + len(CONS); NPH = 128
ISV = np.zeros(NPH, bool); ISC = np.zeros(NPH, bool)
for _i, _p in enumerate(PH): ISV[_i] = _p in VOWS or _p in XVOW; ISC[_i] = _p in CONS or _p in XCON
IPA = {'p': 'P', 'b': 'B', 't': 'T', 'd': 'D', 'k': 'K', 'g': 'G', 'ɡ': 'G', 'c': 'K', 'ɟ': 'G', 'm': 'M', 'n': 'N', 'ŋ': 'NG', 'ɴ': 'NG', 'ɲ': 'N', 'f': 'F', 'v': 'V', 's': 'S', 'z': 'Z', 'ʃ': 'SH', 'ʒ': 'ZH', 'ɕ': 'SH', 'ʑ': 'ZH',
       'ʂ': 'SH', 'ʐ': 'ZH', 'h': 'HH', 'ɦ': 'HH', 'x': 'HH', 'ç': 'HH', 'ɸ': 'F', 'β': 'V', 'θ': 'TH', 'ð': 'DH', 'ɣ': 'G', 'l': 'L', 'ɫ': 'L', 'ɭ': 'L', 'ʎ': 'L', 'j': 'Y', 'ʝ': 'Y', 'w': 'W', 'ɰ': 'W', 'tʃ': 'CH', 'dʒ': 'JH',
       'tɕ': 'CH', 'dʑ': 'JH', 'ɟʝ': 'JH', 'a': 'AA', 'ɑ': 'AA', 'ɐ': 'AH', 'ə': 'AH', 'ʌ': 'AH', 'ɛ': 'EH', 'æ': 'AE', 'i': 'IY', 'ɪ': 'IH', 'ɔ': 'AO', 'u': 'UW', 'ʊ': 'UH', 'aj': 'AY', 'aw': 'AW', 'ɔʏ': 'OY'}
ZHP = dict(b='B', p='P', m='M', f='F', d='D', t='T', n='N', l='L', g='G', k='K', h='HH', j='JH', q='CH', x='SH', zh='JH', ch='CH', sh='SH', s='S', z='ts', c='ts', a='AA', i='IY', u='UW', ai='AY', ei='EY', ao='AW', ou='OW', er='ER', o='o', v='y')
TECH = ["mix", "falsetto", "breathy", "pharyngeal", "vibrato", "glissando", "belt", "fry", "straight", "trill", "spare1", "spare2"]
NSPK = 96
LANGS = ["en", "it", "es", "de", "fr", "zh", "ja", "ko", "ru", "xx"]; SRCS = ["real", "teacher", "house"]  # also the styles a voice can be asked to sing in ("studio" = "real")
GLANG = dict(English="en", Italian="it", Spanish="es", German="de", French="fr", Chinese="zh", Japanese="ja", Korean="ko", Russian="ru")
DATA = f"{ROOT}/TEMPORARY/own/data"  # every recording, altered copy and analysed feature: temporary by the studio's rule, emptied when training ends (own.py forget)
FEAT = f"{DATA}/feat"; FEATX = f"{DATA}/featx"; CK = f"{OWN}/ckpt"  # featx: clips with non-English sounds (only models built for them read it)
SPKM = f"{ROOT}/models/cast/spk/campplus.onnx"  # CAM++: 192 numbers that say whose voice a recording is
SEM = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


# ---------------------------------------------------------------- analysis: a recording -> what the models learn from
_mb = None
def melspec(y, key=0., speed=1.):
    """ln mel spectrogram exactly as the vocoder was trained on, and the linear magnitudes it came from.
    key: semitones the whole spectrum is moved up (analysed through a longer window, so every harmonic and formant lands that much higher: the same singing,
    transposed, body and all). speed: above 1 the frames are taken further apart, so the same singing passes faster. Both are exact, not interpolated."""
    global _mb
    import librosa
    if _mb is None: _mb = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=NMEL, fmin=FMIN, fmax=FMAX)
    nf = int(round(NFFT * 2 ** (key / 12))); hop = int(round(HOP * speed)); p = (nf - hop) // 2
    S = np.abs(librosa.stft(np.pad(y, (p, nf - hop - p + 1), mode="reflect"), n_fft=nf, hop_length=hop, win_length=nf, window="hann", center=False))
    if nf != NFFT: S = (np.pad(S, ((0, max(0, NFFT // 2 + 1 - len(S))), (0, 0)))[:NFFT // 2 + 1]) * (NFFT / nf)
    return np.log(np.clip(_mb @ S, 1e-5, None)).T.astype("f4"), S.T


PEOPLE = 2  # invented people made from each real singer
def person(name):
    """What makes an invented person (SINGER~1, SINGER~2 ...) differ from the singer they are made from; always the same for the same name.
    form: semitones the formants move (a longer or shorter throat) while the notes stay; tilt: dB per octave darker or brighter; vib: vibrato depth scale.
    All small: within what real voices of one kind span, so it stays a believable person."""
    import zlib
    k = int(name.rpartition("~")[2]); r = np.random.default_rng(zlib.crc32(name.encode())); big = k <= 2
    return dict(form=(1 if k % 2 else -1) * (r.uniform(1.3, 2.3) if big else r.uniform(.6, 1.2)), tilt=float(r.uniform(-.6, .6)), vib=float(r.uniform(.75, 1.3)))


def alter(y, f0, P):
    """The same performance from a different body. The spectrum is stretched and tilted, then sung again by the vocoder on the pitch that was sung
    (so the notes, the words, the timing and the breath stay), with the vibrato a little deeper or shallower. Returns the audio and its pitch track."""
    import librosa
    mel = melspec(y, P["form"])[0]; fr = librosa.mel_frequencies(NMEL, fmin=FMIN, fmax=FMAX)
    mel = mel + P["tilt"] * np.log2(np.clip(fr, 150, 9000) / 1000)[None] * math.log(10) / 20; n = len(mel); f0 = np.asarray(f0[:n], "f4")
    v = f0 > 0; st = 12 * np.log2(interp_f0(f0)); sm = box(st, 21); f2 = np.where(v, 2 ** ((sm + P["vib"] * (st - sm)) / 12), 0).astype("f4")
    x = vocode(np.maximum(mel, math.log(1e-5)), f2)[:len(y)]; return x * (np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(x ** 2)) + 1e-9)), f2


def pitch(y, n):
    import parselmouth
    lo = 65; lp = int(np.ceil(1.5 / lo * SR)); rp = HOP * ((len(y) - 1) // HOP + 1) - len(y) + lp + 1
    f = parselmouth.Sound(np.pad(y, (lp, rp)), SR).to_pitch_ac(time_step=HOP / SR, voicing_threshold=.6, pitch_floor=lo, pitch_ceiling=1100).selected_array["frequency"]
    f = np.pad(f, (0, max(0, n - len(f))))[:n]; return f.astype("f4")


def analyse(y):
    """mel, f0 (0 where unvoiced), and three raw expression tracks: loudness dB, noise-to-harmonic dB (breath), spectral tilt dB (tension)."""
    mel, S = melspec(y); n = len(mel); f0 = pitch(y, n); P = S ** 2 + 1e-12
    en = 10 * np.log10(P.mean(1)); fr = np.arange(P.shape[1]) * SR / NFFT
    tilt = 10 * np.log10(P[:, (fr > 2000) & (fr < 6000)].mean(1)) - 10 * np.log10(P[:, (fr > 100) & (fr < 1500)].mean(1))
    br = np.full(n, np.nan, "f4"); v = f0 > 0; band = (fr > 1500) & (fr < 8000)
    if v.any():
        ph = fr[None, band] / f0[v, None]; d = np.abs(ph - np.round(ph)); Pb = P[v][:, band]
        br[v] = 10 * np.log10(((Pb * (d > .3)).sum(1) + 1e-12) / ((Pb * (d < .2)).sum(1) + 1e-12))
    return mel, f0, en.astype("f4"), br, tilt.astype("f4")


def load_wav(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True); y = y.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = math.gcd(sr, SR); y = resample_poly(y, SR // g, sr // g).astype("f4")
    return y


def norm_ph(p):
    """A phoneme label from a corpus -> ours. English: ARPABET without stress. Other languages (GTSinger's IPA, pinyin): the English sound when there is one, else its own token."""
    if p in ("<SP>", "<AP>", "sp", "ap", "SP", "AP"): return p.strip("<>").upper()
    m = re.fullmatch(r"(.+)_([a-z]{2})", p)
    if not m or m[2] == "en": return re.sub(r"\d", "", m[1] if m else p)
    if m[2] == "zh": return ZHP.get(m[1], "zh:" + m[1])
    import unicodedata
    b = "".join(ch for ch in unicodedata.normalize("NFD", m[1]) if ch not in "ːˑʰʷʲ" and unicodedata.name(ch, "") not in ("COMBINING RING BELOW", "COMBINING BRIDGE BELOW", "COMBINING DOUBLE VERTICAL LINE BELOW", "COMBINING VERTICAL LINE BELOW", "COMBINING LEFT ANGLE ABOVE", "COMBINING DOUBLE INVERTED BREVE"))
    b = unicodedata.normalize("NFC", b); return IPA.get(b, b)


_E = {}
def embed(y):
    """Whose voice: the CAM++ speaker embedding (length 1) of mono 44.1 kHz audio; None when the model file is not on this machine."""
    if not os.path.exists(SPKM): return None
    from scipy.signal import resample_poly
    if "s" not in _E:
        import onnxruntime as ort
        o = ort.SessionOptions(); o.log_severity_level = 3; o.intra_op_num_threads = 1; _E["s"] = ort.InferenceSession(SPKM, o, providers=["CPUExecutionProvider"])
        mel = lambda f: 1127 * np.log(1 + f / 700); e = np.linspace(mel(20), mel(8000), 82); f = mel(np.arange(256) * 16000 / 512); W = np.zeros((80, 256))
        for i in range(80): l, c, r = e[i:i + 3]; W[i] = np.clip(np.minimum((f - l) / (c - l), (r - f) / (r - c)), 0, None)
        _E["mel"] = W
    x = resample_poly(y, 160, 441); x = x / (np.abs(x).max() + 1e-9) * .5
    if len(x) < 8000: return None
    x = x[:16000 * 20]; k = 1 + (len(x) - 400) // 160; F = x[np.arange(400)[None] + 160 * np.arange(k)[:, None]].astype(np.float64); F = F - F.mean(1, keepdims=True)
    F = np.concatenate([F[:, :1] * .03, F[:, 1:] - .97 * F[:, :-1]], 1) * (.5 - .5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** .85
    M = np.log(np.maximum((np.abs(np.fft.rfft(F, 512, axis=1)[:, :256]) ** 2) @ _E["mel"].T, 1.19e-7)); M = (M - M.mean(0)).astype(np.float32)
    v = _E["s"].run(None, {"x": M[None]})[0][0]; return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


def vowel_notes(f0, en, vowel):
    """A take that is one vowel sung over a scale, an arpeggio or a long tone (VocalSet) needs no aligner: where there is sound it is that vowel,
    and each steady stretch of pitch is one note. Returns phonemes, their lengths in seconds, notes and word numbers."""
    n = len(f0); act = box((en > en.max() - 32).astype(float), 5) > .5; fi = interp_f0(f0); st = 69 + 12 * np.log2(fi / 440); v = (f0 > 0) & act
    off = 0.
    if v.sum() > 20: fr = st[v] - np.round(st[v]); off = float(np.angle(np.mean(np.exp(2j * np.pi * fr))) / (2 * np.pi))  # how far the singer's tuning sits from A440
    from scipy.ndimage import median_filter
    q = np.round(median_filter(st, 15) - off); seg = []  # (start, end, phoneme, note)
    b = np.flatnonzero(np.diff(np.where(act, q, -1), prepend=-2, append=-2))
    for a, z in zip(b[:-1], b[1:]):
        nt = q[a] if act[a] else 0
        if seg and (z - a < 7 or (seg[-1][3] == nt and seg[-1][2] != "SP" and act[a])) and (act[a] or z - a < 7): seg[-1][1] = z  # too short to be a note: part of the one before
        else: seg.append([a, z, vowel if act[a] else "SP", float(nt)])
    if not seg or seg[0][0] != 0: seg.insert(0, [0, seg[0][0] if seg else n, "SP", 0.])
    seg[-1][1] = n; w = np.cumsum([1] + [int(seg[i][2] == "SP" or seg[i - 1][2] == "SP") for i in range(1, len(seg))])
    return [x[2] for x in seg], [(x[1] - x[0]) / FPS for x in seg], [x[3] if x[2] != "SP" else 0. for x in seg], [int(x) for x in w]


def _prep_one(job):
    wav, out, singer, ph, durs, notes, tech, words, src, lang = job[:10]; more = job[10] if len(job) > 10 else {}
    try:
        ef = out[:-4] + ".emb.npy"
        if os.path.exists(out):
            if not os.path.exists(ef) and os.path.exists(SPKM):
                e = embed(load_wav(wav)); np.save(ef, e if e is not None else np.zeros(192, "f4"))
            return 0
        y = load_wav(wav); pk = np.abs(y).max()
        if pk > .98: y = y * .98 / pk
        mel, f0, en, br, tilt = analyse(y); n = len(mel)
        if ph[0].startswith("@"): ph, durs, notes, words = vowel_notes(f0, en, ph[0][1:]); tech = [tech[0]] * len(ph)
        ed = np.cumsum([0] + list(durs)); tot = ed[-1]
        if abs(tot - len(y) / SR) > .5: ed = ed * (len(y) / SR) / tot
        b = np.clip(np.round(ed * FPS).astype(int), 0, n); pf = np.zeros(n, "u1"); nf = np.zeros(n, "f4"); tf = np.zeros(n, "u2"); idx = np.zeros(n, "i2")
        for i, p in enumerate(ph):
            pf[b[i]:b[i + 1]] = PID[p]; nf[b[i]:b[i + 1]] = notes[i]; tf[b[i]:b[i + 1]] = tech[i]; idx[b[i]:b[i + 1]] = i
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out + ".tmp.npz", mel=mel.astype("f2"), f0=f0, en=en, br=br, tilt=tilt, ph=pf, note=nf, tech=tf, idx=idx, seq=np.array([PID[p] for p in ph], "u1"), dur=np.diff(ed).astype("f4"), word=np.array(words, "i2"), singer=singer, source=src, lang=lang,
                 wet=more.get("tier", "dry") != "dry", bpm=float(more.get("bpm") or 0), beat0=float(more.get("beat0") or 0))
        if os.path.exists(SPKM): e = embed(y); np.save(ef, e if e is not None else np.zeros(192, "f4"))
        os.replace(out + ".tmp.npz", out); return 1
    except Exception as e:
        print("skip", wav, repr(e)[:200], flush=True); return 0


def jobs():
    """Every aligned recording on disk, from each kind of source."""
    J = []
    for mf in glob.glob(f"{DATA}/dl/gts_*_meta.json") + glob.glob(f"{DATA}/gts/processed/*/metadata.json"):
        for it in json.load(open(mf)):
            wav = f"{DATA}/gts/{it['wav_fn']}"
            if not os.path.exists(wav): continue
            ph = [norm_ph(p) for p in it["ph"]]
            if any(p not in PID for p in ph): continue
            fd = FEAT if all(PID[p] < NPH0 for p in ph) and it.get("language", "English") == "English" else FEATX
            tb = [sum(int(it.get(f"{t}_tech", [0] * len(ph))[i] or 0) << k for k, t in enumerate(TECH[:6])) for i in range(len(ph))]
            J.append((wav, f"{fd}/{it['singer']}/{it['item_name'].replace('#', '_').replace(' ', '-').replace('/', '_')}.npz", it["singer"], ph, it["ph_durs"], it["ep_pitches"], tb, it["ph2words"], "real", GLANG.get(it.get("language"), "xx")))
    VT = dict(belt="belt", breathy="breathy", vocal_fry="fry", straight="straight", vibrato="vibrato", trill="trill", trillo="trill"); VV = dict(a="AA", e="EH", i="IY", o="OW", u="UW")
    for wav in glob.glob(f"{DATA}/vocalset/**/*.wav", recursive=True):  # VocalSet: 20 trained singers, each vowel on scales, arpeggios and long tones in many techniques
        q = wav.split("/"); nm = os.path.basename(wav)[:-4]; v = nm.split("_")[-1]
        if "excerpts" in q or v not in VV or any(t in q for t in ("lip_trill", "inhaled", "spoken")): continue
        sg = "VS-" + nm.split("_")[0]; t = next((VT[x] for x in q if x in VT), None)
        J.append((wav, f"{FEAT}/{sg}/{nm}.npz", sg, ["@" + VV[v]], [], [], [1 << TECH.index(t) if t else 0], [], "real", "en"))
    for js in glob.glob(f"{DATA}/extra/*/*.json") + glob.glob(f"{DATA}/house/*/*.json"):
        it = json.load(open(js)); wav = js[:-5] + ".wav"; s = os.path.basename(os.path.dirname(js)); ph = [norm_ph(p) for p in it["ph"]]
        if not os.path.exists(wav) or any(p not in PID for p in ph): continue
        tb = [sum(1 << TECH.index(t) for t in it.get("tech", []))] * len(ph)
        J.append((wav, f"{FEAT}/{s}/{os.path.basename(js)[:-5]}.npz", s, ph, it["ph_durs"], it.get("notes", [0] * len(ph)), tb, it.get("words", list(range(len(ph)))), {"studio": "real"}.get(it.get("source", "real"), it.get("source", "real")), it.get("lang", "en"), it))
    return J


def prep(workers=8):
    import multiprocessing as mp
    J = [j for j in jobs() if not os.path.exists(j[1]) or (os.path.exists(SPKM) and not os.path.exists(j[1][:-4] + ".emb.npy"))]; print(f"prep: {len(J)} recordings to analyse", flush=True)
    if not J: return
    with mp.get_context("spawn").Pool(workers) as p:
        k = 0
        for i, r in enumerate(p.imap_unordered(_prep_one, J, chunksize=4)):
            k += r
            if i % 200 == 0: print(f"  {i}/{len(J)}", flush=True)
    print(f"prep: analysed {k}", flush=True)


# ---------------------------------------------------------------- the training set in memory
def interp_f0(f0):
    v = f0 > 0
    if v.sum() < 2: return np.full(len(f0), 220., "f4")
    return np.interp(np.arange(len(f0)), np.flatnonzero(v), f0[v]).astype("f4")


def box(x, k):
    if k < 2: return x
    return np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def vib_depth(st):
    """Semitones of vibrato around a slowly moving pitch, as a smooth track."""
    d = st - box(st, 31); d = d - box(d, 5) * 0 ; return np.sqrt(2 * box(np.clip(d, -2, 2) ** 2, 27)).astype("f4")


class Data:
    def __init__(s):
        s.items = []; s.seen = set(); s.spk = {}; s.stats = {}; s.durs = {}; s.nspk = NSPK; s.only = None; s.nph = NPH0; s.semb = {}; s.rng = {}

    def scan(s, spk=None):
        """Load every analysed recording not yet in memory. Returns how many were added."""
        if spk: s.spk = dict(spk)
        new = [f for f in sorted(glob.glob(f"{FEAT}/*/*.npz") + (glob.glob(f"{FEATX}/*/*.npz") if s.nph > NPH0 else [])) if f not in s.seen and not f.endswith(".tmp.npz")]
        for f in new:
            s.seen.add(f)
            try: z = np.load(f)
            except Exception: continue
            n = len(z["mel"])
            if n < 40: continue
            nm = str(z["singer"])
            if nm not in s.spk:
                if len(s.spk) >= s.nspk: continue
                s.spk[nm] = len(s.spk)
            f0 = z["f0"]; fi = interp_f0(f0); st = 69 + 12 * np.log2(fi / 440); note = z["note"].astype("f4").copy(); ok = (note > 0) & (f0 > 0)
            noteok = False
            if ok.sum() > 20:  # scores are often written an octave or a key away from what was sung: move them onto the singing
                off = np.median(st[ok] - note[ok]); note[note > 0] += round(off); noteok = np.median(np.abs(st[ok] - note[ok])) < 1.2
            src = SRCS.index(str(z["source"])) if "source" in z.files and str(z["source"]) in SRCS else 0; lang = LANGS.index(str(z["lang"])) if "lang" in z.files and str(z["lang"]) in LANGS else 0
            if src == 1: noteok = False  # a teacher's pitch is a machine's: the performance model learns from people only
            ef = f[:-4] + ".emb.npy"; emb = np.load(ef) if os.path.exists(ef) else np.zeros(192, "f4")
            s.items.append(dict(f=f, emb=emb, src=src, lang=lang, wet=bool(z["wet"]) if "wet" in z.files else False, bpm=float(z["bpm"]) if "bpm" in z.files else 0., spk=s.spk[nm], mel=z["mel"], f0=fi, uv=(f0 <= 0), st=st.astype("f4"), ph=z["ph"].astype("i8"), note=note, noteok=noteok, tech=z["tech"], idx=z["idx"], en=z["en"], br=z["br"], tilt=z["tilt"],
                                seq=z["seq"], dur=z["dur"], word=z["word"], n=n))
        if new: s.finish()
        ok = lambda it: s.only is None or SRCS[it["src"]] == s.only  # wet clips (effects, separation residue) never teach the sound of a voice
        s.real = [i for i, it in enumerate(s.items) if it["src"] != 1 and not it["wet"] and ok(it)]; s.teach = [i for i, it in enumerate(s.items) if it["src"] == 1 and ok(it)]
        s.notes = [i for i, it in enumerate(s.items) if it["noteok"] and ok(it)]; s.house = [i for i in s.real if s.items[i]["src"] == 2]; s.hnotes = [i for i in s.notes if s.items[i]["src"] == 2]
        return len(new)

    def finish(s):
        """Expression tracks become 'standard deviations from what this singer usually does on this phoneme', so 0 always means natural."""
        acc = {}
        for it in s.items:
            for k in ("en", "br", "tilt"):
                x = it[k]; key = it["spk"] * 256 + it["ph"]
                for u in np.unique(key):
                    m = (key == u) & np.isfinite(x); a = acc.setdefault((k, int(u)), [0, 0., 0.])
                    if m.any(): a[0] += m.sum(); a[1] += x[m].sum(); a[2] += (x[m] ** 2).sum()
        st = {k: (v[1] / v[0], max(1., math.sqrt(max(1e-6, v[2] / v[0] - (v[1] / v[0]) ** 2)))) for k, v in acc.items() if v[0] > 30}
        for it in s.items:
            C = np.zeros((it["n"], 4), "f4"); key = it["spk"] * 256 + it["ph"]
            for j, k in enumerate(("en", "br", "tilt")):
                mu = np.array([st.get((k, int(u)), (np.nan, 1.))[0] for u in key]); sd = np.array([st.get((k, int(u)), (0., 1.))[1] for u in key])
                zc = (it[k] - mu) / sd; zc[~np.isfinite(zc)] = 0; C[:, j] = box(np.clip(zc, -3, 3), 27)
                if j == 0: raw = np.clip(zc, -3, 3)
            # where in its phoneme each frame is, and how long that phoneme lasts; and, for consonants, how firmly each one was made (articulation)
            b = np.flatnonzero(np.diff(it["idx"], prepend=-1, append=-1)); pos = np.zeros((it["n"], 2), "f4")
            for a, z_ in zip(b[:-1], b[1:]):
                pos[a:z_, 0] = (np.arange(z_ - a) + .5) / (z_ - a); pos[a:z_, 1] = math.log(z_ - a) / 4
                if ISC[it["ph"][a]]: C[a:z_, 3] = raw[a:z_].mean()
            it["ctrl"] = C
            it["pos"] = pos; it["vib"] = vib_depth(it["st"])
        # how long real singers hold each consonant before and after a vowel, and how that shrinks when the syllable is short (fast songs):
        # log(seconds) = a + b * log(seconds of the syllable), fitted per consonant, so quick lines get quick consonants instead of squeezed vowels
        D = {}; E = {}; R = {}
        for it in s.items:  # who each singer is (mean embedding) and where their voice lives (pitch range), kept with the model for rendering
            if np.any(it["emb"]) and not it["wet"]: E.setdefault(it["spk"], []).append(it["emb"])
            v = it["st"][~it["uv"]]
            if len(v) > 20 and not it["wet"]: R.setdefault(it["spk"], []).append(np.percentile(v, [5, 50, 95]))
        inv = {v: k for k, v in s.spk.items()}; s.semb = {inv[k]: (lambda m: (m / (np.linalg.norm(m) + 1e-9)).tolist())(np.mean(v, 0)) for k, v in E.items()}; s.rng = {inv[k]: np.median(v, 0).round(1).tolist() for k, v in R.items()}
        for it in s.items:
            if it["lang"] or it["src"] == 1: continue  # consonant lengths are learned from people singing English
            seq, dur, w = it["seq"], it["dur"], it["word"]; nw = {}; wd = {}
            for i, p in enumerate(seq):
                wd[w[i]] = wd.get(w[i], 0) + float(dur[i]); nw[w[i]] = nw.get(w[i], 0) + (bool(ISV[p]) and (i == 0 or seq[i - 1] != p or w[i - 1] != w[i]))
            for i, p in enumerate(seq):
                nm = PH[p]
                if nm not in CONS or not nw.get(w[i]): continue
                vs = [j for j in range(max(0, i - 8), min(len(seq), i + 9)) if w[j] == w[i] and ISV[seq[j]]]
                if not vs: continue
                D.setdefault((nm, "on" if i < vs[0] else "co"), []).append((wd[w[i]] / nw[w[i]], float(dur[i])))
        s.durs = {}
        for k, v in D.items():
            if len(v) < 8: continue
            x = np.log(np.clip([q[0] for q in v], .08, 3)); y = np.log(np.clip([q[1] for q in v], .02, .4)); b = float(np.clip(np.polyfit(x, y, 1)[0], 0, .7)) if len(v) >= 40 else 0.
            s.durs[f"{k[0]}:{k[1]}"] = [float(np.median(y - b * x)), b]

    def hours(s): return sum(it["n"] for it in s.items) / FPS / 3600

    def table(s):
        t = {}; inv = {v: k for k, v in s.spk.items()}
        for it in s.items: k = (inv[it["spk"]], SRCS[it["src"]] + (" wet" if it["wet"] else ""), LANGS[it["lang"]]); a = t.setdefault(k, [0, 0., 0]); a[0] += 1; a[1] += it["n"] / FPS / 3600; a[2] += it["noteok"]
        return "\n".join(f"{k[0]:16s} {k[1]:11s} {k[2]}  {v[0]:5d} clips  {v[1]:5.2f} h  {v[2]:5d} with usable notes" for k, v in sorted(t.items())) + f"\ntotal {s.hours():.2f} h, {len(s.spk)} singers"


def techvec(t):
    return ((t[:, None].astype("i4") >> np.arange(len(TECH))) & 1).astype("f4")


# ---------------------------------------------------------------- the networks
import torch, torch.nn as nn, torch.nn.functional as F
DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
MMU, MSD = -5., 3.   # mel is trained as (mel - MMU) / MSD


class Block(nn.Module):
    def __init__(s, d, k=9, dil=1, mult=2, cd=0):
        super().__init__(); s.dw = nn.Conv1d(d, d, k, padding=(k // 2) * dil, dilation=dil, groups=d); s.n = nn.LayerNorm(d)
        s.f = nn.Sequential(nn.Linear(d, d * mult), nn.GELU(), nn.Linear(d * mult, d)); s.c = nn.Linear(cd, d) if cd else None
        nn.init.zeros_(s.f[2].weight); nn.init.zeros_(s.f[2].bias)

    def forward(s, x, c=None):
        h = s.dw(x.transpose(1, 2)).transpose(1, 2)
        if s.c is not None: h = h + s.c(c)
        return x + s.f(s.n(h))


def temb(t, d):
    f = torch.exp(torch.arange(d // 2, device=t.device) * (-math.log(10000) / (d // 2 - 1))); a = t[:, None] * 1000 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class Flow(nn.Module):
    """Rectified flow over a frame sequence: learns the straight path from noise to data, given conditioning."""
    def __init__(s, dim, cd, w, layers, k=31):
        super().__init__(); s.w = w; s.i = nn.Linear(dim, w); s.c = nn.Linear(cd, w); s.t = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))
        s.b = nn.ModuleList([Block(w, k, 1, 2, w) for _ in range(layers)]); s.n = nn.LayerNorm(w); s.o = nn.Linear(w, dim)

    def forward(s, x, t, c):
        c = s.c(c) + s.t(temb(t, s.w))[:, None]; h = s.i(x)
        for b in s.b: h = b(h, c)
        return s.o(s.n(h))

    def loss(s, x1, c, w, shallow=False, drop=0.):
        t = torch.rand(len(x1), device=x1.device)
        if drop: c = c * (torch.rand(len(x1), 1, 1, device=x1.device) > drop)  # sometimes sing with no instructions at all: this is what lets `sharp` push the sound away from the average later
        if shallow: t = torch.where(torch.rand_like(t) < .7, .5 + .5 * t, t)  # most of the practice goes to the half that is used when singing: refining a rough mel
        x0 = torch.randn_like(x1); xt = t[:, None, None] * x1 + (1 - t[:, None, None]) * x0
        return (((s(xt, t, c) - (x1 - x0)) ** 2).mean(-1) * w).sum() / w.sum()

    @torch.no_grad()
    def sample(s, c, dim, steps=24, x1=None, start=0., gen=None, g=1.):
        x = torch.randn(c.shape[0], c.shape[1], dim, device=c.device, generator=gen)
        if x1 is not None and start > 0: x = start * x1 + (1 - start) * x
        ts = torch.linspace(start, 1, steps + 1, device=c.device)
        def vel(x, t):
            v = s(x, t.expand(len(x)), c)
            return v if g == 1 else (lambda u: u + g * (v - u))(s(x, t.expand(len(x)), torch.zeros_like(c)))
        for a, b in zip(ts[:-1], ts[1:]):  # midpoint rule: half as many errors as plain Euler for the same cost x2
            xm = x + (b - a) / 2 * vel(x, a); x = x + (b - a) * vel(xm, (a + b) / 2)
        return x


class Acoustic(nn.Module):
    def __init__(s, d=256, w=384, layers=6, nctrl=3, dom=False, drop=0., nspk=NSPK, nph=NPH0, emb=0, shift=False):
        super().__init__(); s.cfg = dict(d=d, w=w, layers=layers, nctrl=nctrl, dom=dom, drop=drop, nspk=nspk, nph=nph, emb=emb, shift=shift); s.ph = nn.Embedding(nph, d); s.spk = nn.Embedding(nspk, d); s.f0 = nn.Linear(1, d)
        if emb: s.se = nn.Sequential(nn.Linear(emb, d), nn.GELU(), nn.Linear(d, d))  # a voice from its speaker embedding: any recording can be a singer
        if shift: s.sh = nn.Linear(1, d, bias=False)  # how far the whole spectrum was moved (octaves): a bigger or smaller body
        s.tech = nn.Linear(len(TECH), d, bias=False); s.ctrl = nn.Linear(nctrl, d, bias=False); s.pos = nn.Linear(2, d)
        if dom: s.lang = nn.Embedding(len(LANGS), d); s.src = nn.Embedding(len(SRCS), d); nn.init.zeros_(s.lang.weight); nn.init.zeros_(s.src.weight)
        s.enc = nn.ModuleList([Block(d, 9, dl, 2) for dl in (1, 2, 4, 1, 2, 4)]); s.aux = nn.Linear(d, NMEL); s.flow = Flow(NMEL, d + NMEL, w, layers)

    def who(s, ids, emb=None, keep=None):
        """The voice vector: the learned table entry of a known singer (unless dropped) plus what the speaker embedding says."""
        e = s.spk(ids) if keep is None else s.spk(ids) * keep[:, None]
        return e + s.se(emb) if s.cfg["emb"] and emb is not None else e

    def cond(s, ph, f0, spk, tech, ctrl, pos, lang=None, src=None, shift=None):
        """spk: ids [B] or ready vectors [B,D] (a mix of singers). lang, src: ids [B] (None = English, a real singer). shift [B]: octaves the spectrum is moved."""
        e = s.spk(spk) if spk.dtype == torch.long else spk
        if s.cfg["shift"] and shift is not None: e = e + s.sh(shift[:, None])
        if s.cfg["dom"]: z = torch.zeros(len(ph), dtype=torch.long, device=ph.device); e = e + s.lang(z if lang is None else lang) + (s.src(z if src is None else src) if src is None or src.dtype == torch.long else src)
        h = s.ph(ph) + s.f0((1127 * torch.log1p(f0 / 700) / 500)[..., None]) + e[:, None] + s.tech(tech) + s.ctrl(ctrl[..., :s.cfg["nctrl"]]) + s.pos(pos)
        for b in s.enc: h = b(h)
        a = s.aux(h); return torch.cat([h, a.detach()], -1), a

    def loss(s, mel, w, *a):
        c, aux = s.cond(*a); x = (mel - MMU) / MSD
        return ((aux - x).abs().mean(-1) * w).sum() / w.sum(), s.flow.loss(x, c, w, True, s.cfg["drop"])

    @torch.no_grad()
    def sing(s, *a, steps=24, start=.5, gen=None, aux_only=False, g=1.):
        c, aux = s.cond(*a)
        if aux_only: return aux * MSD + MMU
        return s.flow.sample(c, NMEL, steps, aux, start, gen, g if s.cfg["drop"] else 1.) * MSD + MMU


PSC = 2.  # pitch is trained as semitones away from the written note, / PSC
class Pitcher(nn.Module):
    """The performance: how the pitch moves around the written notes, and how loudness, breath and tension move with it, drawn together so a held note lives as one gesture."""
    def __init__(s, d=192, w=256, layers=6, dom=False, nspk=NSPK, nph=NPH0):
        super().__init__(); s.cfg = dict(d=d, w=w, layers=layers, dom=dom, nspk=nspk, nph=nph); s.ph = nn.Embedding(nph, d); s.spk = nn.Embedding(nspk, d); s.src = nn.Embedding(len(SRCS), d) if dom else None; s.num = nn.Linear(8, d); s.tech = nn.Linear(len(TECH), d, bias=False)
        s.enc = nn.ModuleList([Block(d, 9, dl, 2) for dl in (1, 2, 4, 8)]); s.flow = Flow(4, d, w, layers)

    def cond(s, ph, num, spk, tech, src=None):
        e = s.spk(spk) if spk.dtype == torch.long else spk
        if s.src is not None: e = e + (s.src(torch.zeros(len(ph), dtype=torch.long, device=ph.device) if src is None else src) if src is None or src.dtype == torch.long else src)
        h = s.ph(ph) + s.num(num) + e[:, None] + s.tech(tech)
        for b in s.enc: h = b(h)
        return h


def notefeat(note, vib=None):
    """What the pitch model knows about the score at each frame: the note, the notes before and after, where in the note we are, and (optionally) how much vibrato is wanted."""
    n = len(note); has = note > 0; nf = note.copy()
    if has.any(): i = np.flatnonzero(has); nf = np.interp(np.arange(n), i, note[i]); nf = note_fill(note)
    b = np.flatnonzero(np.diff(nf, prepend=-1e3, append=-1e3) != 0) if n else np.array([0, 0]); b = np.unique(np.concatenate([b, np.flatnonzero(np.diff(has.astype(int), prepend=0)), [0, n]]))
    since = np.zeros(n, "f4"); left = np.zeros(n, "f4"); prv = np.zeros(n, "f4"); nxt = np.zeros(n, "f4"); L = np.zeros(n, "f4")
    for k, (a, z) in enumerate(zip(b[:-1], b[1:])):
        since[a:z] = np.arange(z - a) / FPS; left[a:z] = (z - a - np.arange(z - a)) / FPS; L[a:z] = (z - a) / FPS
        prv[a:z] = nf[a - 1] - nf[a] if a > 0 else 0; nxt[a:z] = nf[z] - nf[a] if z < n else 0
    X = np.stack([(nf - 60) / 12, np.minimum(since, 2), np.minimum(left, 2), np.minimum(L, 4) / 2, np.clip(prv, -12, 12) / 6, np.clip(nxt, -12, 12) / 6, (~has).astype("f4"),
                  np.zeros(n) if vib is None else vib], 1).astype("f4")
    return X, nf.astype("f4")


def note_fill(note):
    """Rests take the note that follows them (the singer is already aiming at it), or the last one."""
    n = len(note); out = note.copy(); nxt = 0
    for i in range(n - 1, -1, -1):
        if note[i] > 0: nxt = note[i]
        else: out[i] = nxt
    last = 0
    for i in range(n):
        if out[i] > 0: last = out[i]
        else: out[i] = last
    return out if out.max() > 0 else np.full(n, 60., "f4")


# ---------------------------------------------------------------- the vocoder (openvpi pc-nsf-hifigan, published weights, unchanged)
class _Res(nn.Module):
    def __init__(s, ch, k, d):
        super().__init__(); wn = nn.utils.weight_norm
        s.convs1 = nn.ModuleList([wn(nn.Conv1d(ch, ch, k, 1, dilation=x, padding=(k * x - x) // 2)) for x in d]); s.convs2 = nn.ModuleList([wn(nn.Conv1d(ch, ch, k, 1, padding=(k - 1) // 2)) for _ in d])

    def forward(s, x):
        for a, b in zip(s.convs1, s.convs2): x = b(F.leaky_relu(a(F.leaky_relu(x, .1)), .1)) + x
        return x


class _Sine(nn.Module):
    def __init__(s, sr, harm=8): super().__init__(); s.sr = sr; s.dim = harm + 1
    def forward(s, f0, upp):
        f0 = f0.unsqueeze(-1); rad = f0 / s.sr * torch.arange(1, upp + 1, device=f0.device); rad2 = torch.fmod(rad[..., -1:].float() + .5, 1.) - .5
        rad = rad + F.pad(rad2.cumsum(1).fmod(1.)[:, :-1, :], (0, 0, 1, 0)); rad = rad.reshape(f0.shape[0], -1, 1) * torch.arange(1, s.dim + 1, device=f0.device).reshape(1, 1, -1)
        ri = torch.rand(1, 1, s.dim, device=f0.device); ri[..., 0] = 0; sn = torch.sin(2 * np.pi * (rad + ri)) * .1
        uv = F.interpolate((f0 > 0).float().transpose(2, 1), scale_factor=upp, mode="nearest").transpose(2, 1)
        return sn * uv + (uv * .003 + (1 - uv) * .1 / 3) * torch.randn_like(sn)


class _Src(nn.Module):
    def __init__(s, sr): super().__init__(); s.l_sin_gen = _Sine(sr); s.l_linear = nn.Linear(9, 1)
    def forward(s, x, upp): return torch.tanh(s.l_linear(s.l_sin_gen(x, upp)))


class Vocoder(nn.Module):
    def __init__(s, h):
        super().__init__(); wn = nn.utils.weight_norm; s.h = h; s.mini = h.get("mini_nsf", False); ur = h["upsample_rates"]; s.nk = len(h["resblock_kernel_sizes"]); s.sigma = h.get("noise_sigma", 0) or 0
        if s.mini: s.source_sr = h["sampling_rate"] / int(np.prod(ur[2:])); s.upp = int(np.prod(ur[:2]))
        else: s.source_sr = h["sampling_rate"]; s.upp = int(np.prod(ur)); s.m_source = _Src(h["sampling_rate"]); s.noise_convs = nn.ModuleList()
        ch = h["upsample_initial_channel"]; s.conv_pre = wn(nn.Conv1d(h["num_mels"], ch, 7, 1, padding=3)); s.ups = nn.ModuleList(); s.resblocks = nn.ModuleList()
        for i, (u, k) in enumerate(zip(ur, h["upsample_kernel_sizes"])):
            ch //= 2; s.ups.append(wn(nn.ConvTranspose1d(2 * ch, ch, k, u, padding=(k - u) // 2)))
            for kk, d in zip(h["resblock_kernel_sizes"], h["resblock_dilation_sizes"]): s.resblocks.append(_Res(ch, kk, d))
            if not s.mini:
                if i + 1 < len(ur): sf0 = int(np.prod(ur[i + 1:])); s.noise_convs.append(nn.Conv1d(1, ch, sf0 * 2, sf0, padding=sf0 // 2))
                else: s.noise_convs.append(nn.Conv1d(1, ch, 1))
            elif i == 1: s.source_conv = nn.Conv1d(1, ch, 1)
        s.conv_post = wn(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def fastsine(s, f0):
        n = torch.arange(1, s.upp + 1, device=f0.device); s0 = f0.unsqueeze(-1) / s.source_sr; ds0 = F.pad(s0[:, 1:, :] - s0[:, :-1, :], (0, 0, 0, 1))
        rad = s0 * n + .5 * ds0 * n * (n - 1) / s.upp; rad2 = torch.fmod(rad[..., -1:].float() + .5, 1.) - .5
        rad = rad + F.pad(rad2.cumsum(1).fmod(1.)[:, :-1, :], (0, 0, 1, 0)); return torch.sin(2 * np.pi * rad.reshape(f0.shape[0], 1, -1))

    @torch.no_grad()
    def forward(s, mel, f0):
        """mel [B,128,T] (ln), f0 [B,T] Hz -> [B, T*512]"""
        src = s.fastsine(f0) if s.mini else s.m_source(f0, s.upp).transpose(1, 2); x = s.conv_pre(mel)
        if s.sigma > 0: x = x + s.sigma * torch.randn_like(x)
        for i in range(len(s.ups)):
            x = s.ups[i](F.leaky_relu(x, .1))
            if not s.mini: x = x + s.noise_convs[i](src)
            elif i == 1: x = x + s.source_conv(src)
            x = sum(s.resblocks[i * s.nk + j](x) for j in range(s.nk)) / s.nk
        return torch.tanh(s.conv_post(F.leaky_relu(x)))[:, 0]


_V = {}
def vocoder():
    if "v" not in _V:
        d = glob.glob(f"{OWN}/voc/**/config.json", recursive=True)
        if not d: raise ValueError("the vocoder is not installed: own.py setup")
        d = os.path.dirname(d[0]); h = json.load(open(f"{d}/config.json")); v = Vocoder(h); ck = [f for f in glob.glob(f"{d}/*") if f.endswith((".ckpt", ".pt", ".pth"))][0]
        v.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["generator"]); _V["v"] = v.eval().to(DEV)
    return _V["v"]


def vocode(mel, f0):
    """mel [T,128] ln, f0 [T] Hz -> mono float audio at 44.1 kHz."""
    v = vocoder(); m = torch.as_tensor(np.asarray(mel, "f4"), device=DEV).T[None]; f = torch.as_tensor(np.asarray(f0, "f4"), device=DEV)[None]
    return v(m, f)[0].float().cpu().numpy()


# ---------------------------------------------------------------- training
def load_ck(name):
    p = f"{CK}/{name}.pt"
    return torch.load(p, map_location="cpu", weights_only=False) if os.path.exists(p) else None


HOUSE = 3.  # house vocals are drawn this many times more often than their share of the recordings (never more than half of a batch): the flavour the person asked for
CW = 2.5  # a consonant frame counts this much against a vowel frame: vowels are long and easy, the words are in the consonants
def batch_ac(D, B, T, rng):
    X = dict(mel=np.zeros((B, T, NMEL), "f4"), w=np.zeros((B, T), "f4"), ph=np.zeros((B, T), "i8"), f0=np.full((B, T), 220., "f4"), spk=np.zeros(B, "i8"), tech=np.zeros((B, T, len(TECH)), "f4"), ctrl=np.zeros((B, T, 4), "f4"),
             pos=np.zeros((B, T, 2), "f4"), lang=np.zeros(B, "i8"), src=np.zeros(B, "i8"))
    for b in range(B):
        pool = D.teach if D.teach and (not D.real or rng.random() < min(.35, len(D.teach) / len(D.items))) else D.real  # teachers never take more than a third of the lesson
        if pool is D.real and D.house and rng.random() < min(.5, HOUSE * len(D.house) / len(D.real)): pool = D.house
        it = D.items[pool[rng.integers(len(pool))]]; n = it["n"]; a = rng.integers(0, max(1, n - T + 1)); z = min(n, a + T); L = z - a
        X["mel"][b, :L] = it["mel"][a:z]; X["w"][b, :L] = np.where(it["ph"][a:z] >= 2 + len(VOWS), CW, 1.); X["ph"][b, :L] = it["ph"][a:z]; X["f0"][b, :L] = it["f0"][a:z]; X["spk"][b] = it["spk"]; X["pos"][b, :L] = it["pos"][a:z]
        X["lang"][b] = it["lang"]; X["src"][b] = it["src"]
        X["ctrl"][b, :L] = it["ctrl"][a:z] * (rng.random(4) > .15) * (rng.random() > .4)  # often no expression is given at all, so "all zeros" sings naturally
        if rng.random() > .15: X["tech"][b, :L] = techvec(it["tech"][a:z])
    return {k: torch.as_tensor(v, device=DEV) for k, v in X.items()}


def batch_pi(D, B, T, rng, pool):
    X = dict(y=np.zeros((B, T, 4), "f4"), w=np.zeros((B, T), "f4"), ph=np.zeros((B, T), "i8"), num=np.zeros((B, T, 8), "f4"), spk=np.zeros(B, "i8"), tech=np.zeros((B, T, len(TECH)), "f4"), src=np.zeros(B, "i8"))
    for b in range(B):
        if D.hnotes and rng.random() < min(.5, HOUSE * len(D.hnotes) / len(pool)): pool = D.hnotes
        it = D.items[pool[rng.integers(len(pool))]]; n = it["n"]; a = rng.integers(0, max(1, n - T + 1)); z = min(n, a + T); L = z - a
        if "nf" not in it: it["nf"] = notefeat(it["note"])
        num, nf = it["nf"]; num = num[a:z].copy(); num[:, 7] = it["vib"][a:z] + 1 if rng.random() > .3 else 0  # 0 = no vibrato wish given; otherwise depth in semitones + 1
        X["num"][b, :L] = num; X["y"][b, :L, 0] = np.clip(it["st"][a:z] - nf[a:z], -12, 12) / PSC; X["y"][b, :L, 1:] = it["ctrl"][a:z, :3]; X["w"][b, :L] = np.where((it["note"][a:z] > 0) & ~it["uv"][a:z], 1., .05)
        X["ph"][b, :L] = it["ph"][a:z]; X["spk"][b] = it["spk"]; X["src"][b] = it["src"]
        if rng.random() > .15: X["tech"][b, :L] = techvec(it["tech"][a:z])
    return {k: torch.as_tensor(v, device=DEV) for k, v in X.items()}


NEW = dict(d=256, w=512, layers=6, nctrl=4, dom=True, drop=.1, nspk=1024)  # what a new acoustic model is built as (an old checkpoint keeps its own shape)
def train(which="acoustic", steps=20000, B=16, T=256, lr=4e-4, only=None, name=None):
    os.makedirs(CK, exist_ok=True); os.makedirs(f"{OWN}/logs", exist_ok=True); os.makedirs(f"{OWN}/renders", exist_ok=True)
    name = name or which; ck = load_ck(name) or load_ck(which); D = Data(); other = load_ck("pitch" if which == "acoustic" else "acoustic")
    spk0 = dict(ck["spk"]) if ck else {}
    if other:  # both models must agree on which slot is which singer
        for k, v in other["spk"].items(): spk0.setdefault(k, v)
    cfg = ck["cfg"] if ck else NEW if which == "acoustic" else dict(dom=True, nspk=NEW["nspk"]); D.nspk = cfg.get("nspk", NSPK); D.only = only; D.scan(spk0)
    if not D.items: raise ValueError("no analysed recordings yet: own.py prep")
    M = (Acoustic if which == "acoustic" else Pitcher)(**cfg).to(DEV); ema = {}
    opt = torch.optim.AdamW(M.parameters(), lr=lr, betas=(.9, .98), weight_decay=.01); step = 0
    if ck: M.load_state_dict(ck["model"]); step = ck["step"]; ema = {k: v.to(DEV) for k, v in ck["ema"].items()}; opt.load_state_dict(ck["opt"])
    else: ema = {k: v.detach().clone() for k, v in M.state_dict().items()}
    rng = np.random.default_rng(step + 1); log = open(f"{OWN}/logs/train-{name}.log", "a"); t0 = time.time(); end = step + steps; run = []
    def say(m): print(m, flush=True); log.write(m + "\n"); log.flush()
    say(f"# {time.strftime('%F %T')} {which}: from step {step} to {end}, {len(D.items)} recordings, {D.hours():.2f} h, {len(D.spk)} singers, {sum(p.numel() for p in M.parameters()) / 1e6:.1f}M weights, {DEV}")
    def save():
        torch.save(dict(cfg=M.cfg, model=M.state_dict(), ema=ema, opt=opt.state_dict(), step=step, spk=D.spk, durs=D.durs, hours=D.hours(), tech=TECH, ph=PH), f"{CK}/{name}.tmp"); os.replace(f"{CK}/{name}.tmp", f"{CK}/{name}.pt")
    while step < end:
        for g in opt.param_groups: g["lr"] = lr * min(1, (step + 1) / 500) * (.5 ** (step / 60000))
        if which == "acoustic":
            X = batch_ac(D, B, T, rng); la, lf = M.loss(X["mel"], X["w"], X["ph"], X["f0"], X["spk"], X["tech"], X["ctrl"], X["pos"], X["lang"], X["src"]); loss = la + lf; run.append((la.item(), lf.item()))
        else:
            X = batch_pi(D, B, T, rng, D.notes); c = M.cond(X["ph"], X["num"], X["spk"], X["tech"], X["src"]); loss = M.flow.loss(X["y"], c, X["w"]); run.append((loss.item(), 0.))
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); step += 1
        with torch.no_grad():
            dk = min(.999, (1 + step) / (10 + step))
            for k, v in M.state_dict().items():
                if v.dtype.is_floating_point: ema[k].mul_(dk).add_(v.detach(), alpha=1 - dk)
                else: ema[k].copy_(v)
        if step % 100 == 0:
            r = np.mean(run, 0); run = []; say(f"{step} loss {r[0]:.4f} {r[1]:.4f}  {(time.time() - t0) / 100:.3f} s/step  {D.hours():.2f} h"); t0 = time.time()
        if step % 1000 == 0 or step == end:
            save()
            if D.scan():  # recordings analysed since we started join the training set at once
                say(f"# now {len(D.items)} recordings, {D.hours():.2f} h, {len(D.spk)} singers")
            if step % 5000 == 0 or step == end:
                try:
                    import shutil, subprocess
                    shutil.copy(f"{CK}/{name}.pt", f"{CK}/{name}-{step}.pt")
                    subprocess.Popen(["nice", "-n", "10", PY, os.path.abspath(__file__), "snap", str(step)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception as e: say(f"# snapshot failed: {e}")
    save(); say(f"# done at step {step}")


# ---------------------------------------------------------------- the score: words and notes -> phonemes on a timeline
def midi(n):
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d)", n)
    if not m: raise ValueError(f"a note is like C4, not '{n}'")
    return SEM[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]] + 12 * int(m[3]) + 12


def scale(key):
    m = re.match(r"([A-G])([#b]?)\s*(\w*)", key); r = SEM[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]]
    return [(r + s) % 12 for s in ([0, 2, 4, 5, 7, 9, 11] if m[3].lower().startswith("maj") else [0, 2, 3, 5, 7, 8, 10])]


def degree(m, steps, key):
    ok = sorted(scale(key)); notes = [o * 12 + s for o in range(11) for s in ok]; i = min(range(len(notes)), key=lambda i: abs(notes[i] - m)); return m + notes[i + steps] - notes[i]


def phrase(text, bpm):
    """word:NOTE:BEATS, as in vocal.py. Syllables are split with /, notes inside one syllable with ~. _:BEATS rests. ! is louder, ? softer."""
    from phones import say, syllables
    out = []; t = 0.; b = 60 / bpm
    for tok in text.split():
        w, _, rest = tok.partition(":"); w = w.replace("_", " ") if w.startswith("{") else w
        if w == "_": t += float(rest) * b; continue
        notes, _, beats = rest.partition(":"); beats, _, ctl = beats.partition(":"); vel = 1 if w.endswith("!") else -1 if w.endswith("?") else 0; w = w.rstrip("!?")
        ctl = dict(a.split("=") for a in ctl.split(",") if a)
        if set(ctl) - set(WKEYS): raise ValueError(f"'{tok}': a word can set {', '.join(WKEYS)}")
        if not notes or not beats: raise ValueError(f"write it as word:NOTE:BEATS, not '{tok}'")
        syl = syllables(say(w)); N = notes.split("/"); Bt = beats.split("/")
        if len(N) != len(syl) or len(Bt) != len(syl): raise ValueError(f"'{w}' has {len(syl)} syllables ({' | '.join(' '.join(o + [v] + c) for o, v, c in syl)}): give it {len(syl)} notes and lengths separated by /")
        for (o, v, c), nn_, bb in zip(syl, N, Bt):
            ns = [midi(x) for x in nn_.split("~")]; ds = [float(x) * b for x in bb.split("~")]
            if len(ns) != len(ds): raise ValueError(f"'{tok}': as many lengths as notes")
            out.append(dict(on=o, v=v, co=c, t=t, d=sum(ds), notes=list(zip(ns, ds)), vel=vel, word=w, ctl=ctl)); t += sum(ds)
    if not out: raise ValueError("the line has no words")
    return out


WKEYS = ("energy", "breath", "tension", "clarity", "vibrato", "tech")  # what one word can set for itself: word:NOTE:BEATS:energy=2,vibrato=0
DUR0 = dict(P=.08, B=.07, T=.08, D=.06, K=.09, G=.07, CH=.11, JH=.09, F=.1, V=.07, TH=.09, DH=.05, S=.12, Z=.09, SH=.12, ZH=.09, HH=.08, M=.08, N=.07, NG=.08, L=.07, R=.07, W=.07, Y=.06)
def timeline(syl, durs, lead=.45, tail=.4):
    """Where every phoneme starts and ends (seconds from the start of the audio, which is `lead` before the first beat), and the written note under each frame.
    The vowel lands on the beat: consonants before it are sung ahead of the beat, as singers do. Consonant lengths are the medians measured on the training singers."""
    def cd(c, w, d):
        v = durs.get(f"{c}:{w}", durs.get(f"{c}:{'co' if w == 'on' else 'on'}", DUR0[c]))
        return float(np.clip(math.exp(v[0] + v[1] * math.log(min(max(d, .08), 3))), .025, .22)) if isinstance(v, (list, tuple)) else min(.22, v)
    ev = []  # (start, end, phoneme, syllable index)
    for i, y in enumerate(syl):
        nx = syl[i + 1] if i + 1 < len(syl) and abs(syl[i + 1]["t"] - y["t"] - y["d"]) < .02 else None
        on = [cd(c, "on", y["d"]) for c in y["on"]]; co = [max(.05, cd(c, "co", y["d"] if nx else max(y["d"], 1.))) for c in y["co"]]; nxo = sum(cd(c, "on", nx["d"]) for c in nx["on"]) if nx else 0
        room = y["d"] - sum(co) - nxo; q = 1.
        if room < .07: q = max(.5, (y["d"] - .07) / max(1e-3, sum(co) + nxo)); room = max(.045, y["d"] - (sum(co) + nxo) * q)  # a crowded syllable gives up vowel before it gives up consonants
        y["_q"] = q; qp = syl[i - 1].get("_q", 1.) if i and abs(syl[i - 1]["t"] + syl[i - 1]["d"] - y["t"]) < .02 else 1.
        t = y["t"] - sum(on) * qp; n0 = y["notes"][0][0]; n1 = y["notes"][-1][0]
        for c, d in zip(y["on"], on): ev.append([t, t + d * qp, c, i, n0]); t += d * qp
        ve = y["t"] + room; t = y["t"]
        for j, (m, d) in enumerate(y["notes"]):  # several notes on one syllable: the vowel is sung again on each, as in the training singers' scores
            z = ve if j == len(y["notes"]) - 1 else min(ve, t + d)
            if z - t > .03: ev.append([t, z, y["v"], i, m])
            t = max(t, z)
        for c, d in zip(y["co"], co): ev.append([t, t + d * q, c, i, n1]); t += d * q
    t0 = min(e[0] for e in ev); lead = max(lead, .12 - t0 + .3); T = max(e[1] for e in ev) + tail; n = int(round((lead + T) * FPS)); fr = lambda t: int(np.clip(round((t + lead) * FPS), 0, n))
    seq = []; cur = -lead
    for a, z, p, i, m in ev:
        a = max(a, cur)
        if a - cur > .03:
            gap = a - cur
            if gap > .3: seq.append((cur, a - .28, "SP", -1, 0)); seq.append((a - .28, a, "AP", -1, 0))  # a breath before a phrase
            else: seq.append((cur, a, "SP", -1, 0))
        if z > a: seq.append((a, z, p, i, m))
        cur = max(cur, z)
    seq.append((cur, T, "SP", -1, 0))
    ph = np.zeros(n, "i8"); idx = np.zeros(n, "i2"); note = np.zeros(n, "f4"); vel = np.zeros(n, "f4"); k = 0; wc = np.zeros((n, 4), "f4"); vibm = np.ones(n, "f4"); wtech = np.zeros((n, len(TECH)), "f4")
    for a, z, p, i, m in seq:
        A, Z = fr(a), fr(z); ph[A:Z] = PID[p]; idx[A:Z] = k; k += 1
        if i >= 0:
            note[A:Z] = m; vel[A:Z] = syl[i]["vel"]
            for kk, v in syl[i].get("ctl", {}).items():
                if kk == "vibrato": vibm[A:Z] = float(v)
                elif kk == "tech":
                    for t_ in v.split("+"): wtech[A:Z, TECH.index(t_)] = 1
                else: wc[A:Z, WKEYS.index(kk)] = float(v)
    b = np.flatnonzero(np.diff(idx, prepend=-1, append=-1)); pos = np.zeros((n, 2), "f4")
    for a, z in zip(b[:-1], b[1:]): pos[a:z, 0] = (np.arange(z - a) + .5) / (z - a); pos[a:z, 1] = math.log(z - a) / 4
    for j in range(3): wc[:, j] = box(wc[:, j], 9)
    return dict(ph=ph, pos=pos, note=note, vel=vel, lead=lead, n=n, seq=seq, wc=wc, vibm=box(vibm, 9), wtech=wtech)


# ---------------------------------------------------------------- voices
VKEYS = dict(mix="", pitch="", breath=0., tension=0., energy=0., vibrato=1., tech="", oct=0., steps=24., depth=.5, life=1., clarity=0., sharp=1., tune=.7, style="", like="")
BUILTIN = dict(  # the names vocal.py scores already use, sung by learned singers; replaced by better ones as more singers are trained
    ana="mix=EN-Alto-1:1", leo="mix=EN-Tenor-1|IT-Bass-2|DE-Tenor-1|ES-Bass-1|EN-Alto-1:1", wisp="mix=EN-Alto-2:1 breath=1.5 tension=-1 tech=breathy", nox="mix=IT-Bass-1|ES-Bass-1|EN-Tenor-1|EN-Alto-1:1 tension=-1 energy=-.5", belt="mix=EN-Alto-2:1 tension=1.5 energy=1.5 tech=mix",
    alto1="mix=EN-Alto-1:1", alto2="mix=EN-Alto-2:1", tenor="mix=EN-Tenor-1|DE-Tenor-1|EN-Alto-1:1", duo="mix=EN-Alto-1:.5,EN-Alto-2:.5",
    husky="mix=EN-Alto-1:.7,EN-Tenor-1|DE-Tenor-1|EN-Alto-2:.3 breath=1.2 tension=-.5", bright="mix=EN-Tenor-1|DE-Tenor-1|EN-Alto-2:1 tension=1.5 energy=.8", soft="mix=EN-Alto-2:1 breath=2 energy=-1 tension=-1 tech=breathy+falsetto",
)


def parse_voice(text, own=None):
    d = dict(a.split("=", 1) for a in text.split()); bad = set(d) - set(VKEYS)
    if bad: raise ValueError(f"a voice has: {', '.join(VKEYS)} (not {', '.join(bad)})")
    base = dict(VKEYS)
    if d.get("like"): base = voice(d["like"], own)
    for k, v in d.items(): base[k] = v if isinstance(VKEYS[k], str) else float(v)
    return base


def voices(own=None):
    V = {k: v for k, v in BUILTIN.items()}
    for f in sorted(glob.glob(f"{OWN}/voices/*.voice")): V[os.path.basename(f)[:-6]] = " ".join(l.split("#")[0].strip() for l in open(f) if l.split("#")[0].strip())
    return V


def voice(name, own=None):
    if own and name in own: return own[name]
    V = voices()
    if name in V: return parse_voice(V[name], own)
    ck = _models().get("acoustic")
    if ck and name in ck["spk"]: return parse_voice(f"mix={name}:1")
    raise ValueError(f"no voice '{name}'. Voices: {', '.join([*V, *(own or {})])}; or any singer: {', '.join(ck['spk']) if ck else 'none trained yet'}")


_M = {}
def _models():
    if not _M:
        for nm, cls in (("acoustic", Acoustic), ("pitch", Pitcher)):
            ck = load_ck(os.environ.get(f"OWN_{nm.upper()}", nm))
            if ck: m = cls(**ck.get("cfg", {})); m.load_state_dict(ck["ema"]); ck["net"] = m.eval().to(DEV); _M[nm] = ck
        _M["_"] = 1
    return _M


def _durs():
    d = (_models().get("acoustic") or {}).get("durs", {})
    if (not d or not isinstance(next(iter(d.values())), list)) and os.path.exists(f"{OWN}/durs.json"): d = json.load(open(f"{OWN}/durs.json"))
    return d


def spkvec(net, ck, mix):
    w = {}
    for part in mix.split(","):
        nm, _, x = part.partition(":"); nm = next((q for q in nm.split("|") if q in ck["spk"]), nm)
        if nm not in ck["spk"]: raise ValueError(f"the model has not learned a singer '{nm}'. Singers: {', '.join(ck['spk'])}")
        w[nm] = float(x or 1)
    tot = sum(w.values()); return sum(net.spk.weight[ck["spk"][nm]] * (x / tot) for nm, x in w.items())[None], max(w, key=w.get)


# ---------------------------------------------------------------- singing
def rule_pitch(note, rng):
    """Only used until the pitch model exists: the written notes, smoothed, with a plain vibrato."""
    nf = note_fill(note); n = len(nf); p = box(box(nf, 7), 5); t = np.arange(n) / FPS
    return p + .25 * np.sin(2 * np.pi * 5.6 * t + rng.uniform(0, 6)) * np.clip(box((np.abs(np.diff(nf, prepend=nf[0])) < .1).astype(float), 41), 0, 1) ** 4


def sing_pitch(tl, V, seed, own=None):
    """The written notes -> a pitch curve in semitones (midi), as this singer would move through them."""
    M = _models(); rng = np.random.default_rng(seed); note = tl["note"] + 12 * V["oct"] * (tl["note"] > 0)
    if "pitch" not in M: return rule_pitch(note, rng), np.zeros((tl["n"], 3), "f4")
    ck = M["pitch"]; net = ck["net"]; who = V["pitch"] or None
    if not who:
        cand = sorted(((float(x.partition(":")[2] or 1), x.partition(":")[0]) for x in V["mix"].split(",")), reverse=True); who = next((nm for _, nm in cand if nm in ck["spk"]), None) or next(iter(ck["spk"]))
    num, nf = notefeat(note); num[:, 7] = 0
    tech = np.zeros((tl["n"], len(TECH)), "f4")
    for t in filter(None, V["tech"].split("+")): tech[tl["note"] > 0, TECH.index(t)] = 1
    tech = np.maximum(tech, tl["wtech"])
    g = torch.Generator(device=DEV).manual_seed(int(seed)); e, _ = spkvec(net, ck, f"{who}:1")
    c = net.cond(torch.as_tensor(tl["ph"], device=DEV)[None], torch.as_tensor(num, device=DEV)[None], e, torch.as_tensor(tech, device=DEV)[None], _style(V, net))
    Y = net.flow.sample(c, 4, 24, gen=g)[0].cpu().numpy(); y = Y[:, 0] * PSC; C = Y[:, 1:] * (tl["note"] > 0)[:, None]
    slow = box(y, 21); y = slow + (y - slow) * V["vibrato"] * tl["vibm"]  # the vibrato control scales what moves faster than a quarter second
    # a sung note may wander, but must be the written note: `tune` pulls the settled part of each note toward it (0 = as sampled, 1 = centred exactly;
    # the slide into the note, the vibrato and the drift inside it stay), and nothing is allowed to sit more than a fifth of a semitone off
    b = np.flatnonzero(np.diff(nf, prepend=-1e3, append=-1e3) != 0)
    for a, z in zip(b[:-1], b[1:]):
        if z - a >= 6 and note[a] > 0:
            m = np.median(y[a + (z - a) // 3:z]); ex = V["tune"] * m; r = m - ex; ex += r - np.clip(r, -.2, .2)
            if ex: y[a:z] -= ex * np.clip(np.minimum((np.arange(z - a) + 1) / 5, 1), 0, 1)
    return nf + y, C


def _style(V, net):
    """A style is a direction, so it has an amount: house:1.5 goes further into house than any house record, house:.5 half way from studio."""
    nm, _, k = V["style"].partition(":"); nm = {"studio": "real", "": "real"}.get(nm, nm)
    if nm not in SRCS: raise ValueError(f"a style is one of: studio, house, teacher, with an optional amount as in house:1.5 (not '{V['style']}')")
    w = getattr(net, "src", None)
    if w is None: return None
    return (w.weight[0] + float(k or 1) * (w.weight[SRCS.index(nm)] - w.weight[0]))[None]


def controls(tl, V, live):
    """What the acoustic model is told besides words and pitch: energy, breath, tension (the movement the performance model drew, scaled by `life`,
    plus the voice's own settings, the score's accents and each word's own wishes) and, on consonants, how firmly they are made (`clarity`)."""
    n = tl["n"]; C = np.zeros((n, 4), "f4"); C[:, :3] = np.asarray(live, "f4") * V["life"]; sung = tl["ph"] > 1; cons = tl["ph"] >= 2 + len(VOWS)
    C[:, 0] += V["energy"] + 1.2 * tl["vel"]; C[:, 1] += V["breath"]; C[:, 2] += V["tension"] + .6 * tl["vel"]; C[:, :3] += tl["wc"][:, :3]
    C[:, 3] = (V["clarity"] + tl["wc"][:, 3]) * cons
    return np.clip(C, -3.5, 3.5) * sung[:, None]


def perform(syl, V, seed=1, lead=.45, stage="net", f0=None):
    """One singer, one phrase -> (audio, seconds of audio before the first beat)."""
    M = _models(); rng = np.random.default_rng(seed)
    if stage == "bank" or "acoustic" not in M: return bank_perform(syl, V, seed, lead)
    ck = M["acoustic"]; net = ck["net"]; tl = timeline([dict(s) for s in syl], _durs(), lead)
    st, live = sing_pitch(tl, V, seed) if f0 is None else (f0, np.zeros((tl["n"], 3), "f4")); hz = (440 * 2 ** ((st - 69) / 12)).astype("f4")
    tech = np.zeros((tl["n"], len(TECH)), "f4")
    for t in filter(None, V["tech"].split("+")): tech[tl["ph"] > 1, TECH.index(t)] = 1
    tech = np.maximum(tech, tl["wtech"])
    e, _ = spkvec(net, ck, V["mix"]); g = torch.Generator(device=DEV).manual_seed(int(seed)); T = lambda a: torch.as_tensor(a, device=DEV)[None]
    mel = net.sing(T(tl["ph"]), T(hz), e, T(tech), T(controls(tl, V, live)), T(tl["pos"]), None, _style(V, net), steps=int(V["steps"]), start=1 - float(os.environ.get("OWN_DEPTH", V["depth"])), gen=g, aux_only=float(os.environ.get("OWN_DEPTH", V["depth"])) <= 0, g=float(os.environ.get("OWN_SHARP", V["sharp"])))[0].cpu().numpy()
    return vocode(mel, hz), tl["lead"]


# ---------------------------------------------------------------- stage 1: the voicebank (no network): real units of one singer, re-timed and re-pitched
_B = {}
def bank(singer):
    """Every phoneme this singer recorded, with what came before and after, its pitch and its length."""
    if singer not in _B:
        U = {}
        for f in sorted(glob.glob(f"{FEAT}/{singer}/*.npz")):
            if "Control" not in f and "control" not in f and len(glob.glob(f"{FEAT}/{singer}/*Control*")) > 50: continue
            z = np.load(f); idx = z["idx"]; seq = z["seq"]; b = np.flatnonzero(np.diff(idx, prepend=-1, append=-1)); f0 = z["f0"]
            for k, (a, e) in enumerate(zip(b[:-1], b[1:])):
                i = idx[a]; p = PH[seq[i]]
                if e - a < 2: continue
                v = f0[a:e]; v = v[v > 0]
                U.setdefault(p, []).append(dict(f=f, a=a, e=e, prev=PH[seq[i - 1]] if i else "SP", next=PH[seq[i + 1]] if i + 1 < len(seq) else "SP", st=69 + 12 * np.log2(np.median(v) / 440) if len(v) > (e - a) / 2 else 0))
        if not U: raise ValueError(f"no analysed recordings of '{singer}': own.py prep")
        _B[singer] = U
    return _B[singer]


_Z = {}
def _npz(f):
    if f not in _Z: z = np.load(f); _Z[f] = dict(mel=z["mel"].astype("f4"), f0=z["f0"])
    return _Z[f]


def bank_perform(syl, V, seed=1, lead=.45):
    rng = np.random.default_rng(seed); singer = max(((float(x.partition(":")[2] or 1), x.partition(":")[0]) for x in V["mix"].split(",")))[1]; U = bank(singer)
    tl = timeline([dict(s) for s in syl], _durs(), lead); n = tl["n"]; fr = lambda t: int(np.clip(round((t + tl["lead"]) * FPS), 0, n))
    note = tl["note"] + 12 * V["oct"] * (tl["note"] > 0); nf = note_fill(note); mel = np.full((n, NMEL), -11.5, "f4"); wsum = np.zeros(n, "f4"); dev = np.zeros(n, "f4"); seq = tl["seq"]; last = None
    for k, (a, z, p, i, _m) in enumerate(seq):
        A, Z = fr(a), fr(z); L = Z - A
        if L < 1 or p == "SP": continue
        pv = seq[k - 1][2] if k else "SP"; nx = seq[k + 1][2] if k + 1 < len(seq) else "SP"; tgt = nf[(A + Z) // 2]; best = None
        for u in U.get(p, []):
            c = 2. * (u["prev"] != pv) + 2. * (u["next"] != nx) + (.25 * abs(u["st"] - tgt) if u["st"] and p in VOWS else 0) + 1.5 * abs(math.log((u["e"] - u["a"]) / L)) + rng.random() * .3
            if last and u["f"] == last[0] and u["a"] == last[1]: c -= 3  # the unit that really followed the last one joins without a seam
            if best is None or c < best[0]: best = (c, u)
        if best is None: continue
        u = best[1]; d = _npz(u["f"]); x0 = max(0, u["a"] - 2); x1 = min(len(d["mel"]), u["e"] + 2); last = (u["f"], u["e"])
        # stretch the unit to the score's length: consonants and the edges of vowels keep their speed, the middle of a vowel stretches
        src = np.linspace(u["a"], u["e"] - 1, L) if p not in VOWS or L < 6 else np.interp(np.arange(L), [0, min(4, L // 3), L - 1 - min(4, L // 3), L - 1], [u["a"], u["a"] + min(4, (u["e"] - u["a"]) // 3), u["e"] - 1 - min(4, (u["e"] - u["a"]) // 3), u["e"] - 1])
        ext = np.concatenate([[src[0] - 2, src[0] - 1], src, [src[-1] + 1, src[-1] + 2]]); ext = np.clip(ext, x0, x1 - 1); lo = np.floor(ext).astype(int); hi = np.minimum(lo + 1, x1 - 1); w = (ext - lo)[:, None]
        m = d["mel"][lo] * (1 - w) + d["mel"][hi] * w; win = np.concatenate([[.33, .67], np.ones(L), [.67, .33]]); a0 = A - 2; sl = slice(max(0, a0), min(n, a0 + L + 4)); o = sl.start - a0
        mel[sl] = np.where(wsum[sl, None] > 0, mel[sl], 0) + m[o:o + sl.stop - sl.start] * win[o:o + sl.stop - sl.start, None]; wsum[sl] += win[o:o + sl.stop - sl.start]
        if u["st"]:  # the unit's own pitch movement around its note, laid over ours
            fo = d["f0"][np.clip(np.round(src).astype(int), 0, len(d["f0"]) - 1)]; dv = np.where(fo > 0, 69 + 12 * np.log2(np.maximum(fo, 1) / 440) - u["st"], 0); dev[A:Z] = np.clip(dv, -1.5, 1.5) * (1 if p in VOWS else .3)
    mel = np.where(wsum[:, None] > 0, mel / np.maximum(wsum[:, None], 1e-6), -11.5)
    st = box(box(nf, 9), 5) + box(dev, 3) * V["vibrato"]; hz = (440 * 2 ** ((st - 69) / 12)).astype("f4")
    return vocode(mel, hz), tl["lead"]


# ---------------------------------------------------------------- writing a score to sounds/, as vocal.py does
def polish(x):
    from scipy.signal import butter, sosfilt
    x = sosfilt(butter(2, 70, "high", fs=SR, output="sos"), x); return x / (np.percentile(np.abs(x), 99.9) + 1e-9) * .5


TAKE = dict(body="ana", seed=1, gain=0, pan=0, late=0, harm=0, oct=0, loose=12)
def write(path, force=None, stage="net", out=None, sets=None):
    bpm = 120.; key = "A minor"; cur = None; S = {}; st = out or os.path.splitext(os.path.basename(path))[0]; own = {}
    for no, l in enumerate(open(path), 1):
        l = re.sub(r"(^|\s)#.*", "", l).strip()
        if not l: continue
        w = l.split()
        try:
            if w[0] == "bpm": bpm = float(w[1])
            elif w[0] == "key": key = " ".join(w[1:])
            elif w[0] == "voice": own[w[1]] = parse_voice(" ".join(w[2:]), own)
            elif w[0] == "body":  # a vocal.py body: keep the name working, sung by the voice it is like, with its breath carried over
                d = dict(a.split("=") for a in w[2:]); own[w[1]] = dict(voice(d.get("like", "ana"), own)); own[w[1]]["breath"] += (float(d["breath"]) - .4) * 3 if "breath" in d else 0
            elif w[0] == "sound": cur = w[1]; S[cur] = dict(lines=[], takes=[])
            elif cur is None: raise ValueError("start with: sound NAME")
            elif w[0] == "take":
                d = dict(a.split("=") for a in w[1:]); ex = {k: d.pop(k) for k in list(d) if k in VKEYS and k not in TAKE}
                if set(d) - set(TAKE): raise ValueError(f"a take has: {', '.join([*TAKE, *VKEYS])}")
                t = dict(TAKE, **{k: v if k == "body" else float(v) for k, v in d.items()}); t["v"] = dict(voice(force or t["body"], own)); t["v"].update({k: v if isinstance(VKEYS[k], str) else float(v) for k, v in {**ex, **(sets or {})}.items()})
                S[cur]["takes"].append(t)
            elif w[0].startswith("@"): S[cur]["lines"].append((float(w[0][1:]) * 60 / bpm, phrase(" ".join(w[1:]), bpm), " ".join(x.split(":")[0].strip("!?") for x in w[1:] if not x.startswith("_"))))
            else: raise ValueError("a line starts with @BEAT, take, sound, voice, body, bpm or key")
        except (ValueError, IndexError) as e: raise ValueError(f"{path} line {no}: {e}")
    os.makedirs(f"{ROOT}/sounds/{st}", exist_ok=True); words = {}; wrote = {}; phones = {}
    for f in os.listdir(f"{ROOT}/sounds/{st}"):
        if f.endswith(".wav"): os.remove(f"{ROOT}/sounds/{st}/{f}")
    for nm, d in S.items():
        if not d["lines"]: raise ValueError(f"sound {nm} has no lines")
        L = max(at + s[-1]["t"] + s[-1]["d"] for at, s, _ in d["lines"]) + 1.2; y = np.zeros((int(L * SR), 2))
        for k, t in enumerate(d["takes"] or [dict(TAKE, v=dict(voice(force or "ana", own), **{k: v if isinstance(VKEYS[k], str) else float(v) for k, v in (sets or {}).items()}))]):
            rng = np.random.default_rng(int(t["seed"]) * 77 + k)
            for j, (at, syl, _) in enumerate(d["lines"]):
                sy = [dict(s, notes=[((degree(m, int(t["harm"]), key) if t["harm"] else m) + 12 * int(t["oct"]), dd) for m, dd in s["notes"]], t=s["t"] + (rng.normal() * t["loose"] / 1000 if k else 0)) for s in syl]
                if k == 0: wrote.setdefault(nm, []).extend([at + s_["t"] + sum(d_ for _, d_ in s_["notes"][:q]), dd, m + 12 * t["v"]["oct"]] for s_ in sy for q, (m, dd) in enumerate(s_["notes"]))
                if k == 0:
                    tl_ = timeline([dict(s_) for s_ in sy], _durs()); phones.setdefault(nm, dict(singer=_main(t["v"]), seq=[]))["seq"] += [[at + a_, at + z_, p_] for a_, z_, p_, _, _ in tl_["seq"]]
                x, lead = perform(sy, t["v"], int(t["seed"]) * 131 + j * 7 + k, stage=stage); x = polish(x) * 10 ** (t["gain"] / 20); i = int((at - lead + t["late"] / 1000) * SR)
                if i < 0: x = x[-i:]; i = 0
                x = x[:len(y) - i]; a = (t["pan"] + 1) * np.pi / 4; y[i:i + len(x), 0] += x * np.cos(a) * 1.414; y[i:i + len(x), 1] += x * np.sin(a) * 1.414
        y *= .8 / max(.8, np.abs(y).max()); sf.write(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav", y, SR, subtype="PCM_24"); words[nm] = " ".join(t for _, _, t in d["lines"]); print(f"{st}/{nm}: {len(d['lines'])} lines, {len(d['takes']) or 1} takes, {L * bpm / 60:.1f} beats")
    json.dump(words, open(f"{ROOT}/sounds/{st}/words.json", "w")); json.dump(wrote, open(f"{ROOT}/sounds/{st}/notes.json", "w")); json.dump(phones, open(f"{ROOT}/sounds/{st}/phones.json", "w"))


def _main(V):
    """The singer a voice is mostly made of."""
    sp = (_models().get("acoustic") or {}).get("spk", {}); c = sorted(((float(x.partition(":")[2] or 1), x.partition(":")[0]) for x in V["mix"].split(",")), reverse=True)[0][1]
    return next((q for q in c.split("|") if q in sp), c.split("|")[0])


_mf = None
def tone(mel, ph):
    """Four numbers about the sound of the vowels: contrast (peaks against valleys, 300-3000 Hz), air (6-12 kHz against 300-3000 Hz), definition (how sharply
    neighbouring bands differ under 2.5 kHz: clear harmonics against a smear) and movement (change from frame to frame). Low contrast and definition is what 'muddy' measures as."""
    global _mf
    if _mf is None: import librosa; _mf = librosa.mel_frequencies(n_mels=NMEL + 2, fmin=FMIN, fmax=FMAX)[1:-1]
    v = (ph >= 2) & (ph < 2 + len(VOWS)); m = mel[v]
    if len(m) < 8: return None
    lo = (_mf > 300) & (_mf < 3000); air = (_mf > 6000) & (_mf < 12000); low = _mf < 2500; vv = v[1:] & v[:-1]
    return [float(np.mean(np.percentile(m[:, lo], 90, 1) - np.percentile(m[:, lo], 10, 1))), float(m[:, air].mean() - m[:, lo].mean()), float(np.abs(np.diff(m[:, low], axis=1)).mean()), float(np.abs(np.diff(mel, axis=0))[vv].mean())]


def conlev(en, ph):
    """For every consonant: (phoneme, first frame, last frame, its loudness in dB against the vowel beside it)."""
    b = np.flatnonzero(np.diff(ph, prepend=-1, append=-1)); seg = [(a, z, ph[a]) for a, z in zip(b[:-1], b[1:])]; out = []; isv = lambda p: 2 <= p < 2 + len(VOWS)
    for k, (a, z, p) in enumerate(seg):
        if p < 2 + len(VOWS): continue
        nb = [seg[j] for j in (k - 1, k + 1, k - 2, k + 2) if 0 <= j < len(seg) and isv(seg[j][2])]
        if nb: out.append((PH[p], int(a), int(z), float(np.mean(en[a:z]) - np.mean(en[nb[0][0]:nb[0][1]]))))
    return out


def realstats():
    """What the same measures read on the real recordings, per singer (tone) and per consonant (loudness against its vowel). Cached; rebuilt when the data grows."""
    fs = sorted(glob.glob(f"{FEAT}/*/*.npz")); p = f"{OWN}/realstats.json"
    if os.path.exists(p):
        R = json.load(open(p))
        if R["n"] > .8 * len(fs): return R
    T = {}; C = {}
    for f in fs[::8]:
        try: z = np.load(f)
        except Exception: continue
        if "wet" in z.files and bool(z["wet"]): continue
        t = tone(z["mel"].astype("f4"), z["ph"])
        if t: T.setdefault(str(z["singer"]), []).append(t)
        for nm, a, e, d in conlev(z["en"], z["ph"]): C.setdefault(nm, []).append(d)
    R = dict(n=len(fs), tone={k: [np.mean(v, 0).tolist(), (np.std(v, 0) + 1e-6).tolist()] for k, v in T.items() if len(v) > 5}, cons={k: [float(np.mean(v)), float(np.std(v) + 1e-6)] for k, v in C.items() if len(v) > 10})
    json.dump(R, open(p, "w")); return R


def measure(x, seq, singer=None):
    """Tone against real singers (in their standard deviations) and consonants that came out much weaker than people make them. x: mono audio, seq: [(start s, end s, phoneme)]."""
    R = realstats(); mel, f0, en, br, tilt = analyse(x.astype("f4")); n = len(mel); ph = np.zeros(n, "i8")
    for a, z, p in seq: ph[int(round(a * FPS)):int(round(z * FPS))] = PID[p]
    t = tone(mel, ph); ref = R["tone"].get(singer) or [np.mean([v[0] for v in R["tone"].values()], 0).tolist(), np.mean([v[1] for v in R["tone"].values()], 0).tolist()]
    zt = [(t[i] - ref[0][i]) / ref[1][i] for i in range(4)] if t else [0] * 4; weak = []; last = {int(round(z * FPS)) for (a, z, p), nx in zip(seq, seq[1:] + [(0, 0, "SP")]) if nx[2] in ("SP", "AP")}; zs = []
    for nm, a, e, d in conlev(en, ph):
        if nm in R["cons"]:
            zc = (d - R["cons"][nm][0]) / R["cons"][nm][1]; zs.append(zc)
            if zc < -1.5: weak.append(f"{nm}@{a / FPS:.2f}s{' (word end)' if e in last else ''} {zc:+.1f}")
    return zt, weak, float(np.mean(zs)) if zs else 0.


def check(st):
    """For every sound of a set written by this file: the share of words speech-to-text gets back, how far the sung pitch is from the written notes,
    how the tone measures against the real recordings of that singer, and which consonants came out weak."""
    W = json.load(open(f"{ROOT}/sounds/{st}/words.json")); N = json.load(open(f"{ROOT}/sounds/{st}/notes.json")); P = json.load(open(f"{ROOT}/sounds/{st}/phones.json")) if os.path.exists(f"{ROOT}/sounds/{st}/phones.json") else {}; tot = []; out = []
    for nm, t in W.items():
        x, _ = sf.read(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav"); x = x.mean(1); h = heard(x); r = match(t, h); f0 = pitch(x.astype("f4"), len(x) // HOP); stt = 69 + 12 * np.log2(np.maximum(f0, 1) / 440); e = []
        for at, d, m in N[nm]:
            a = int((at + .3 * d) * FPS); z = int((at + .9 * d) * FPS); v = stt[a:z][f0[a:z] > 0]
            if len(v) > 2: e.append(abs(100 * (np.median(v) - m)))
        tot.append(r); l = f"{nm}: words {r:.0%} (heard: {h}); pitch {np.median(e):.0f} cents off, {np.mean(np.array(e) < 50):.0%} of {len(e)} notes within 50"
        if nm in P:
            zt, weak, zc = measure(x, P[nm]["seq"], P[nm]["singer"]); l += f"\n   tone against real {P[nm]['singer']} (sd): contrast {zt[0]:+.1f}, air {zt[1]:+.1f}, definition {zt[2]:+.1f}, movement {zt[3]:+.1f}; consonants {zc:+.1f}" + (f"; weak: {', '.join(weak)}" if weak else "")
        print(l, flush=True); out.append(l)
    print(f"words understood: {np.mean(tot):.0%}"); return out, float(np.mean(tot))


def verify(vname="ana", note="A4"):
    """Does each control do what it says? One line is sung with each control low, neutral and high (same seed), and the thing it should change is measured."""
    V0 = voice(vname); m0 = midi(note); nn_ = lambda k: f"{'CCDDEFFGGAAB'[(m0 + k) % 12]}{'#' if (m0 + k) % 12 in (1, 3, 6, 8, 10) else ''}{(m0 + k) // 12 - 1}"
    syl = phrase(f"hold:{nn_(0)}:1 me:{nn_(-2)}:1 close:{nn_(-5)}:1 to/night:{nn_(-2)}/{nn_(0)}:1/4", 100); isv = lambda ph: (ph >= 2) & (ph < 2 + len(VOWS))
    def run(**kw):
        V = dict(V0, **kw); x, lead = perform([dict(s_) for s_ in syl], V, 5); tl = timeline([dict(s_) for s_ in syl], _durs()); mel, f0, en, br, tilt = analyse(x.astype("f4")); n = min(len(mel), tl["n"]); ph = tl["ph"][:n]; v = isv(ph)
        held = np.zeros(n, bool); a = int((syl[-1]["t"] + tl["lead"] + .5) * FPS); z = int((syl[-1]["t"] + syl[-1]["d"] + tl["lead"] - .2) * FPS); held[a:z] = True; st = 69 + 12 * np.log2(np.maximum(f0[:n], 1) / 440); hv = held & (f0[:n] > 0)
        cl = [d for _, _, _, d in conlev(en[:n], ph)]
        return dict(loud=float(en[:n][v].mean()), noise=float(np.nanmean(br[:n][v])), tilt=float(tilt[:n][v].mean()), cons=float(np.mean(cl)), vib=float(100 * np.sqrt(2) * np.std(st[hv] - box(st[hv], 15))) if hv.sum() > 30 else 0.,
                    move=float(np.std(box(en[:n], 9)[held])), contrast=tone(mel[:n], ph)[0], pitch=float(np.median(st[hv])) if hv.sum() else 0.)
    tests = [("energy", (-2, 0, 2), "loud", "dB loudness of the vowels as sung (before levelling)"), ("breath", (-2, 0, 2), "noise", "dB of noise between the harmonics"), ("tension", (-2, 0, 2), "tilt", "dB brighter (2-6 kHz against 0.1-1.5 kHz)"),
             ("clarity", (-2, 0, 2), "cons", "dB consonants against their vowels"), ("vibrato", (0, 1, 2), "vib", "cents of vibrato on the held note"), ("life", (0, 1, 2), "move", "dB of loudness movement inside the held note"),
             ("sharp", (1, 1.5, 2.5), "contrast", "contrast of the vowels (ln units)"), ("oct", (-1, 0, 0), "pitch", "midi note of the held note")]
    rows = []
    for key, vals, what, unit in tests:
        r = [run(**{key: float(v)})[what] for v in vals]; d = r[-1] - r[0]; mono = (r[1] - r[0]) * (r[2] - r[1]) >= 0
        verdict = "works" if d > (.5 if what != "vib" else 8) and mono else "works, not evenly" if d > .5 else "backwards" if d < -.5 else "no clear effect"
        l = f"{key:8s} {' / '.join(f'{v:g}' for v in vals):12s} -> {' / '.join(f'{v:.1f}' for v in r):22s} {unit}: {verdict}"; print(l, flush=True); rows.append(l)
    open(f"{OWN}/logs/verify.log", "a").write(f"# {time.strftime('%F %T')} {vname} acoustic step {_models()['acoustic']['step']}\n" + "\n".join(rows) + "\n"); return rows


def heard(x, sr=SR):
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    global _w; _w = globals().get("_w") or WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
    s, _ = _w.transcribe(resample_poly(x, 160, 441).astype("f4"), language="en", beam_size=5, condition_on_previous_text=False); return " ".join(t.text.strip() for t in s)


def match(a, b):
    import difflib
    p = lambda t: re.sub(r"[^a-z ]", "", t.lower()).split(); return difflib.SequenceMatcher(None, p(a), p(b)).ratio()


def pitch_check(x, syl, lead, octv=0):
    """Median cents off the written note over the middle of every note, and the share of notes within 50 cents."""
    f0 = pitch(x.astype("f4"), len(x) // HOP); st = 69 + 12 * np.log2(np.maximum(f0, 1) / 440); errs = []
    for y in syl:
        t = y["t"]
        for m, d in y["notes"]:
            a = int((t + lead + .3 * d) * FPS); z = int((t + lead + .9 * d) * FPS); v = st[a:z][f0[a:z] > 0]; t += d
            if len(v) > 2: errs.append(100 * (np.median(v) - m - 12 * octv))
    e = np.abs(errs); return (float(np.median(e)), float((e < 50).mean()), [round(float(v)) for v in errs]) if len(e) else (None, 0., [])


def attempt(text, vname="ana", note="A3", out=None, stage="net"):
    from phones import say, syllables
    V = voice(vname); syl = phrase(" ".join(f"{w}:{'/'.join([note] * len(syllables(say(w))))}:{'/'.join(['1'] * len(syllables(say(w))))}" for w in text.split()), 110)
    x, lead = perform(syl, V, stage=stage); x = polish(x)
    if out: os.makedirs(os.path.dirname(out), exist_ok=True); sf.write(out, np.stack([x, x], 1), SR, subtype="PCM_24")
    return x, syl, lead


FIRST = [("ana", "hold:E4:1 me:G4:1 close:A4:2 to/night:G4/E4:1/3", "hold me close tonight"), ("leo", "life:E3:1 is:D3:1 but:C3:1 a:B2:1 dream:A2:4", "life is but a dream")]
def snap(tag, stage="net", dl=False):
    """Sing the test lines with the current checkpoints and log words, pitch, tone and weak consonants: the two lines of scores/first.txt, then scores/grid.txt
    (to sounds/grid-own). With dl=LABEL the grid hook and the first-line takes are also copied to ~/Downloads as 'own model - LABEL ... (N steps).wav'."""
    os.makedirs(f"{OWN}/renders", exist_ok=True); out = []; steps = (_models().get("acoustic") or {}).get("step", 0); D = os.path.expanduser("~/Downloads")
    for vn, line, words in FIRST:
        syl = phrase(line, 100); V = voice(vn); x, lead = perform(syl, V, 1, stage=stage); tl = timeline([dict(s_) for s_ in syl], _durs()); zt, weak, zc = measure(x, [(a + tl["lead"], z + tl["lead"], p) for a, z, p, _, _ in tl["seq"]], _main(V))
        x = polish(x); f = f"{OWN}/renders/{tag}-{vn}.wav"; sf.write(f, np.stack([x, x], 1), SR, subtype="PCM_24"); h = heard(x); c, ok, errs = pitch_check(x, syl, lead)
        r = f"{tag} {vn}: heard '{h}' ({match(words, h):.0%}); pitch {c:.0f} cents off, {ok:.0%} of notes within 50; tone sd contrast {zt[0]:+.1f} air {zt[1]:+.1f} definition {zt[2]:+.1f} movement {zt[3]:+.1f}; consonants {zc:+.1f}" + (f"; weak: {', '.join(weak)}" if weak else "")
        print(r, flush=True); out.append(r)
        if dl: sf.write(f"{D}/own model - {dl} {vn} first line ({steps} steps).wav", np.stack([x, x], 1), SR, subtype="PCM_24")
    if os.path.exists(f"{ROOT}/scores/grid.txt"):
        write(f"{ROOT}/scores/grid.txt", stage=stage, out="grid-own"); o, w = check("grid-own"); out += [f"{tag} grid {l}" for l in o] + [f"{tag} grid words understood {w:.0%}"]
        if dl:
            import shutil
            for nm in ("hook", "soft", "belt", "man"):
                if os.path.exists(f"{ROOT}/sounds/grid-own/{nm}-v1-1.wav"): shutil.copy(f"{ROOT}/sounds/grid-own/{nm}-v1-1.wav", f"{D}/own model - {dl} {nm} ({steps} steps).wav")
    open(f"{OWN}/logs/renders.log", "a").write("\n".join(out) + "\n")


def people_check(wav, dl=False):
    """Hear and measure the alteration that invents people: one real line, and the same line as three other people. Prints how different each voice is
    (speaker-embedding similarity: 1 = the same voice) and whether anything else moved (words, pitch, breath, noise floor)."""
    y = load_wav(wav); y = y / max(1e-9, np.abs(y).max()) * .7; mel, f0, en, br, tilt = analyse(y); e0 = embed(y); out = os.path.expanduser("~/Downloads") if dl else f"{OWN}/renders"; os.makedirs(out, exist_ok=True)
    floor = lambda x: float(np.percentile(melspec(x)[0].mean(1), 5)); w0 = heard(y); print(f"1 original: heard '{w0}'")
    sf.write(f"{out}/own model - invented people check 1 (original).wav", np.stack([y, y], 1), SR, subtype="PCM_24")
    for i, (P, lab) in enumerate([(person("X~1"), "altered recording"), (person("X~2"), "altered recording"), (dict(form=-3., tilt=-.4, vib=.85), "altered recording, further")]):
        x, f2 = alter(y, f0, P); x = x / max(1e-9, np.abs(x).max()) * .7; e = embed(x); g = pitch(x, len(f0)); v = (g > 0) & (f2 > 0); _, _, _, br2, _ = analyse(x)
        print(f"{i + 2} formants {P['form']:+.1f} semitones, tilt {P['tilt']:+.1f} dB/octave, vibrato x{P['vib']:.2f}: voice similarity to the original {float(e @ e0):.2f}; words {match(w0, heard(x)):.0%} the same; "
              f"pitch {np.median(np.abs(1200 * np.log2(g[v] / f2[v]))):.0f} cents from what was sung; breath {np.nanmedian(br2) - np.nanmedian(br):+.1f} dB; noise floor {(floor(x) - floor(y)) * 8.7:+.1f} dB")
        sf.write(f"{out}/own model - invented people check {i + 2} ({lab}).wav", np.stack([x, x], 1), SR, subtype="PCM_24")


def setup():
    import subprocess
    os.makedirs(f"{OWN}/voc", exist_ok=True)
    if not os.path.exists(PY):
        subprocess.check_call(["uv", "venv", f"{OWN}/.venv", "--python", "3.12"]); subprocess.check_call(["uv", "pip", "install", "-p", f"{OWN}/.venv", "torch", "numpy", "scipy", "soundfile", "librosa", "praat-parselmouth", "cmudict", "faster-whisper"])
    if not glob.glob(f"{OWN}/voc/**/config.json", recursive=True):
        u = "https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.zip"
        subprocess.check_call(["curl", "-L", "-o", f"{OWN}/voc/pc.zip", u]); subprocess.check_call(["unzip", "-o", "-q", f"{OWN}/voc/pc.zip", "-d", f"{OWN}/voc"])
    print("ready. Next: put singing in TEMPORARY/own/data (see the top of tools/own.py), then own.py prep, own.py train all")


if __name__ == "__main__":
    try:
        a = sys.argv[1:]; c = a[0] if a else ""
        opt = lambda k, d=None: (a[a.index(k) + 1] if k in a else d)
        if c == "write":
            sets = dict(x.split("=", 1) for x in opt("--set", "").split(",") if x)
            if set(sets) - set(VKEYS): raise ValueError(f"--set takes: {', '.join(VKEYS)}")
            write(a[1], opt("--voice"), opt("--stage", "net"), opt("--out"), sets)
        elif c == "try":
            x, syl, lead = attempt(a[1], a[2] if len(a) > 2 and not a[2].startswith("--") else "ana", a[3] if len(a) > 3 and not a[3].startswith("--") else "A3", f"{ROOT}/sounds/lab/own-v1-1.wav", opt("--stage", "net"))
            h = heard(x); pc = pitch_check(x, syl, lead); print(f"heard: {h} ({match(a[1], h):.0%}); pitch {pc[0]:.0f} cents off the note; sounds/lab/own-v1-1.wav")
        elif c == "voices":
            M = _models(); ck = M.get("acoustic")
            for k, v in voices().items(): print(f"{k}: {v}")
            print("singers learned:", ", ".join(ck["spk"]) if ck else "none yet", "| acoustic step", ck["step"] if ck else 0, "| pitch step", M["pitch"]["step"] if "pitch" in M else 0)
        elif c == "check": check(a[1])
        elif c == "verify": verify(a[1] if len(a) > 1 else "ana", a[2] if len(a) > 2 else "A4")
        elif c == "data": D = Data(); D.nspk = 1024; D.scan((load_ck("acoustic") or {}).get("spk")); print(D.table())
        elif c == "prep": prep(int(opt("--workers", 8)))
        elif c == "train":
            w = a[1] if len(a) > 1 and not a[1].startswith("--") else "all"; n = int(opt("--steps", 20000))
            if not os.environ.get("OWN_NOPREP"): prep()
            for which in (["pitch", "acoustic"] if w == "all" else [w]): train(which, n if which == "acoustic" else max(2000, n // 4) if w == "all" else n, int(opt("--batch", 16)), int(opt("--frames", 256)), float(opt("--lr", 4e-4)), opt("--only"), opt("--as"))
        elif c == "snap": snap(f"step{a[1]}", opt("--stage", "net"), opt("--downloads", False))
        elif c == "people": people_check(a[1], "--downloads" in a)
        elif c == "setup": setup()
        else: raise ValueError(__doc__.split("\n\n")[0])
    except (ValueError, KeyError, OSError) as e: print(e, file=sys.stderr); sys.exit(1)
