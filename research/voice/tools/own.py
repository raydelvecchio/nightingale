"""The studio's own singer: a singing model trained on this computer from recordings of real singers. It reads the same scores as vocal.py.
own.py write scores/NAME.txt [--voice V] [--set key=value,...] [--stage bank|net] [--out SET] | perform scores/NAME.txt [--voice V] [--set ...] [--out SET] [--guide] | try "words" [VOICE] [NOTE] | voices | train [acoustic|pitch|all] [--steps N] [--only house] [--as NAME] [--from NAME] [--grow] [--batch B] [--lr R] | check SET | verify [VOICE] [NOTE] | data | prep [--workers N] [--budget SECONDS] [--invent] | sweep SCORE [SETTINGS...] | demo KEY LOW HIGH [VOICE] | people WAV | round3 | cast [--seeds N] | use [acoustic=NAME pitch=NAME | newest | device=cpu|gpu] | record | forget | setup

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
    ref      PATH                a voice taken from a recording instead (any dry recording, sung or spoken; or a name in cast/): `--voice cast/NAME/ref.wav` works too
    size     -4..4               semitones the body is made larger (-) or smaller (+) while the notes stay: the same singer with a longer or shorter throat
    pitch    SINGER              whose way of moving between notes (default: the heaviest singer in mix that the pitch model knows)
    breath   -3..3   air in the tone, in standard deviations from that singer's usual (0)      tension  -3..3  pressed, bright tone against soft, dark
    energy   -3..3   effort / loudness of the tone itself                                       vibrato  0..2   scale on the vibrato the pitch model sings (1 = as learned)
    tech     any of mix falsetto breathy pharyngeal vibrato glissando belt fry straight (joined with +)
    oct      whole octaves added to every note (a man reading a woman's line)                   steps    solver steps (quality against time, default 24)
    life     0..2    how much loudness, breath and tension move inside notes and phrases (1 = as the singers did, 0 = held still)
    tune     0..1    how exactly each note sits on its written pitch (0 = wherever the singer landed, 1 = dead centre; slides and vibrato stay)
    clarity  -2..2   how firmly consonants are made (0 = as that singer usually does)            sharp    1..3   pushes the sound away from the average (crisper, more contrast; 1 = off)
    ending   -1..1   word endings (a model that learned releases apart): 0 = every final stop before a rest is released, -1 = left as people often leave them, 1 = also the ones people swallow
    style    studio | house | teacher, with an optional amount (house:1.5, house:.5): which world the take is sung in, both how it is voiced and how it moves
    depth    0..1    how much of the sound the flow decoder re-imagines from the smooth first guess (0 = smooth and plain, 1 = everything; default .3)
    temp     0..1    how large the chance is that the flow decoder starts from (1 = as trained; lower = steadier loudness inside held notes, the decoder's detail and the word endings kept; default .6, where the flutter equals a real alto's)
    apart    0..1    how much further than learned the voice is moved from the average of all voices (0 = as learned): more of what makes this singer different
    room     0..1.5  the room the voice is in (a model with the room input): 0 = a dry studio (default), 1 = the reverb of a typical house record
    closure  0..1    share of the guidance taken off the closure of every word-final stop (the silence before its release): 0 = guided like everything else, which draws it deeper than singers make it; 1 = unguided there
    endlift  0..9    decibels the release of every word-final stop is raised between about 2 and 5 kHz, where a t or a k has its body (a producer's consonant lift; 0 = as sung; about 6 brings the model's endings level with real singers')
    ends     0..1    depth by sound: the depth at which the last consonant of every word is drawn while the rest is drawn at `depth` (0 = off; .3 = endings from the smooth picture, as at depth .3)
    cdepth   0..1    the same for every consonant (0 = off)
    likeness 1..2    how far the voice is pushed toward the named singer and away from "no singer named" (1 = off; 1.5 raises likeness; three passes a step instead of two)
    even     0..1    how much of the slow loudness wander inside held vowels is taken out (0 = as sung; a note's own rise, fall and swell stay)
    sharpto  0..1    `sharp` is applied only up to this point of the way from noise to sound (1 = all the way): the push stays on the voice and the words, the finish is left unsharpened
    lang     en | it | es | de | fr | zh | ja | ko | ru   the language the model is told the line is in (default: English)
    accent   american | southern | england | caribbean | westafrican | spanish | native, with an optional amount (england:0.7): how the words are pronounced (version 3, once that accent has been heard).
             england = standard southern English speech (the slot the clips label `london`; they are not London voices); westafrican = Nigerian English
  Any singer the model learned is a voice by its own id (--voice ES-Soprano-1); `own.py cast` sings the same lines in a list of clearly different real singers.
  A render sings with the checkpoints named in models/own/ckpt/use.json when it holds any (`own.py use`), else with the newest; OWN_ACOUSTIC / OWN_PITCH name one outright.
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

ROOT = os.environ.get("OWN_ROOT") or os.path.abspath(os.path.join(__file__, "../../../.."))  # this file is in research/voice/tools: four steps up is the repository
OWN = f"{ROOT}/models/own"; PY = f"{OWN}/.venv/bin/python"
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{OWN}/.venv") and not (len(sys.argv) > 1 and sys.argv[1] == "setup"):
    os.execv(PY, [PY, os.path.abspath(__file__), *sys.argv[1:]])
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), f"{ROOT}/tools"]  # the research tools beside this file, then the studio's tools (phones)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
NTH = os.environ.get("OWN_THREADS", "2")  # the machine is shared with the data work: every process this file starts keeps to two processor threads
for _k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_k, NTH)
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
# The release of a stop or affricate (the burst and what follows it) is a sound of its own, ids 120 to 127. A stop is a silence and then a burst whose place
# inside the phoneme differs every time: under one label a model learns the average, a blur; and where singers often leave the release out (two of three
# word-final stops before a rest in the studio set) it learns to leave it out, which is what "doesn't finish the consonants" was.
RELS = "P B T D K G CH JH".split(); REL0 = NPH - len(RELS); RELOF = np.arange(NPH); PARENT = np.arange(NPH); RW = 6.  # RW: how much a release frame weighs in the loss
for _j, _p in enumerate(RELS): RELOF[PID[_p]] = REL0 + _j; PARENT[REL0 + _j] = PID[_p]; ISC[REL0 + _j] = True
IPA = {'p': 'P', 'b': 'B', 't': 'T', 'd': 'D', 'k': 'K', 'g': 'G', 'ɡ': 'G', 'c': 'K', 'ɟ': 'G', 'm': 'M', 'n': 'N', 'ŋ': 'NG', 'ɴ': 'NG', 'ɲ': 'N', 'f': 'F', 'v': 'V', 's': 'S', 'z': 'Z', 'ʃ': 'SH', 'ʒ': 'ZH', 'ɕ': 'SH', 'ʑ': 'ZH',
       'ʂ': 'SH', 'ʐ': 'ZH', 'h': 'HH', 'ɦ': 'HH', 'x': 'HH', 'ç': 'HH', 'ɸ': 'F', 'β': 'V', 'θ': 'TH', 'ð': 'DH', 'ɣ': 'G', 'l': 'L', 'ɫ': 'L', 'ɭ': 'L', 'ʎ': 'L', 'j': 'Y', 'ʝ': 'Y', 'w': 'W', 'ɰ': 'W', 'tʃ': 'CH', 'dʒ': 'JH',
       'tɕ': 'CH', 'dʑ': 'JH', 'ɟʝ': 'JH', 'a': 'AA', 'ɑ': 'AA', 'ɐ': 'AH', 'ə': 'AH', 'ʌ': 'AH', 'ɛ': 'EH', 'æ': 'AE', 'i': 'IY', 'ɪ': 'IH', 'ɔ': 'AO', 'u': 'UW', 'ʊ': 'UH', 'aj': 'AY', 'aw': 'AW', 'ɔʏ': 'OY'}
ZHP = dict(b='B', p='P', m='M', f='F', d='D', t='T', n='N', l='L', g='G', k='K', h='HH', j='JH', q='CH', x='SH', zh='JH', ch='CH', sh='SH', s='S', z='ts', c='ts', a='AA', i='IY', u='UW', ai='AY', ei='EY', ao='AW', ou='OW', er='ER', o='o', v='y')
TECH = ["mix", "falsetto", "breathy", "pharyngeal", "vibrato", "glissando", "belt", "fry", "straight", "trill", "spare1", "spare2"]
NSPK = 96
# How the words are pronounced, apart from which language they are and who sings: a table of its own (16 slots, the rest spare). "any" = not known
# or not asked for; "native" = a language sung by its own speakers. An accent is learned from people who sing or talk that way, never made by bending sound.
ACCENTS = ["any", "native", "american", "southern", "london", "caribbean", "westafrican", "spanish"]; NACC = 16
ACCENT_AKA = dict(england="london", nigerian="westafrican")  # `london` is the label the Southern English speech set came with: standard southern voices of England, not London voices, so it is asked for as `england`
LANGS = ["en", "it", "es", "de", "fr", "zh", "ja", "ko", "ru", "xx"]; SRCS = ["real", "teacher", "house", "song", "spoken"]  # also the styles a voice can be asked to sing in ("studio" = "real")
GLANG = dict(English="en", Italian="it", Spanish="es", German="de", French="fr", Chinese="zh", Japanese="ja", Korean="ko", Russian="ru")
DATA = f"{ROOT}/TEMPORARY/own/data"  # every recording, altered copy and analysed feature: temporary by the studio's rule, emptied when training ends (own.py forget)
FEATW = f"{DATA}/featw"  # test fixtures: studio singers given a room on purpose (singer ids WET-...); only a model with the room input reads them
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
SPAN = dict(woman=(52., 84.), man=(40., 72.))  # where real singers of each sex sing (midi): E3 to C6, E2 to C5. An invented voice must stay inside
# NUS-48E does not say who is a woman and who a man; pitch and the speaker model agree on these (two of the men sing high enough to fool pitch alone)
SEXES = {**{f"NUS-{k}": "woman" for k in ("ADIZ", "MCUR", "MPOL", "MPUR", "NJAT", "PMAR")}, **{f"NUS-{k}": "man" for k in ("JLEE", "JTAN", "KENN", "SAMF", "VKOW", "ZHIY")}}
def sexof(singer, med=0.):
    """'woman' or 'man' for a singer id: from the voice type in the name where it has one, else from where they sing (median pitch in Hz)."""
    q = singer.lower()
    if singer.split("~")[0] in SEXES: return SEXES[singer.split("~")[0]]
    if any(t in q for t in ("alto", "soprano", "mezzo", "vs-f", "female")): return "woman"
    if any(t in q for t in ("tenor", "bass", "bariton", "vs-m", "male")): return "man"
    return "man" if 0 < med < 185 else "woman"


def person(name, sex="woman", rng=None):
    """What makes an invented person (SINGER~1, SINGER~2 ...) differ from the singer they are made from; always the same for the same name, or None when
    no such person can be made. The rule comes from the listener's two rounds. Round 1: one formant scale alone is heard as the same singer (down) or as a
    child (up). Round 2: several things moved together are heard as other voices; 3 semitones lower with the throat following was rated 5, 3.5 higher 4,
    4 lower with formants more than 2 down 3 ("too deep for a woman"). So: the register moves 2 to 3 semitones (odd numbers down, even up); the formants
    always move the same way as the register and never more than 2 semitones; toward the other sex (a woman down, a man up) they follow further (low 0.8
    to 1.8, high 1 to 2) than away from it (0.3 to 1, 0.2 to 0.8: that is where 'child' and 'giant' start); and the singer's whole range (rng: 5th and
    95th percentile, midi), moved, must stay where real singers of that sex sing (SPAN): else the other direction is tried, then smaller moves, and if
    nothing fits the person is not made. Brightness (tilt), ring (pres), air (breath) and vibrato depth (vib) differ a little too. See alter()."""
    import zlib
    k = int(name.rpartition("~")[2]); r = np.random.default_rng(zlib.crc32(name.encode())); u = r.uniform; reg = float(u(2., 3.)) * (-1 if k % 2 else 1)
    if rng is not None:
        lo_, hi_ = SPAN[sex]; fits = lambda g: rng[0] + g >= lo_ and rng[1] + g <= hi_; d = 1. if reg > 0 else -1.
        if not fits(reg): reg = next((g for g in (-reg, d * 2., -d * 2., d * 1.5, -d * 1.5) if fits(g)), None)
        if reg is None: return None
    d = 1. if reg > 0 else -1.; wide = (d < 0) == (sex == "woman")
    P = dict(reg=float(reg), lo=float(d * (u(.8, 1.8) if wide else u(.3, 1.))), hi=float(d * (u(1., 2.) if wide else u(.2, .8))), tilt=float(u(-.5, .5)), pres=float(u(-2., 3.) if d < 0 else u(-2.5, 1.)))
    return dict(P, breath=float(r.choice([0., 0., u(.1, .3)])), vib=float(u(.85, 1.2)))


_VJ = {}
def voicecard(singer, make=True):
    """{sex, range, median_hz} of an analysed singer, kept as feat/SINGER/voice.json: what an invented person made from them has to respect, and what
    casting reads (the steering layer asks for it by this name). Sex: the table above, the voice type in the name, what the clip's source or the data
    agent's voiceprint said (house singers), else where they sing. Range: 5th to 95th percentile of the sung pitch (midi)."""
    d = next((x for x in (f"{FEAT}/{singer}", f"{FEATX}/{singer}", f"{FEATW}/{singer}") if os.path.isdir(x)), None)
    if singer in _VJ or d is None: return _VJ.get(singer)
    if not os.path.exists(f"{d}/voice.json"):
        if not make: return None
        v = []; sx = []
        for f in sorted(glob.glob(f"{d}/*.npz"))[:80]:
            z = np.load(f); f0 = z["f0"]; v.append(f0[f0 > 0]); q = str(z["sex"]) if "sex" in z.files else ""
            if q in ("woman", "man"): sx.append(q)
        v = np.concatenate(v) if v else np.zeros(0)
        if len(v) < 300: return None
        m = 69 + 12 * np.log2(v / 440); sex = sexof(singer, float(np.median(v))) if singer.split("~")[0] in SEXES or not sx else max(set(sx), key=sx.count)
        json.dump(dict(sex=sex, range=[round(float(np.percentile(m, 5)), 1), round(float(np.percentile(m, 95)), 1)], median_hz=round(float(np.median(v)), 1)), open(f"{d}/voice.json", "w"))
    _VJ[singer] = json.load(open(f"{d}/voice.json")); return _VJ[singer]


def alter(y, f0, P):
    """The same performance from a different body. Several small changes at once, each inside what real adult voices span:
    reg    semitones the sung pitch moves (the whole line is transposed: a higher or lower voice)
    lo, hi semitones the low formants (under 800 Hz) and the high ones (over 2.5 kHz) move: a longer or shorter throat, shaped differently
    form   both at once (lo = hi)            tilt   dB per octave darker (-) or brighter (+)      pres   dB of ring around 3 kHz
    nasal  dB of dip near 1 kHz with half as much added near 280 Hz (a voice that sits in the nose)
    breath 0..1 of air added to the tone     vib    vibrato depth scale
    The line is first analysed at the new register (every harmonic lands where the moved pitch puts it), then only the smooth outline of the spectrum
    (the throat) is slid to where lo and hi ask, so harmonics and pitch always agree; the vocoder sings the result on the moved pitch. Words, timing and
    the performance stay. Returns the audio and its pitch."""
    import librosa
    from scipy.signal import stft, istft
    lo = P.get("lo", P.get("form", 0.)); hi = P.get("hi", P.get("form", 0.)); y = np.asarray(y, "f4")
    if P.get("breath"):  # air: the voice's own spectrum above 2 kHz with its phases scrambled, only where there is voice
        _, _, Z = stft(y, SR, nperseg=1024, noverlap=768); fz = np.arange(Z.shape[0]) * SR / 1024; rng = np.random.default_rng(len(y))
        _, nz = istft(np.abs(Z) * np.exp(2j * np.pi * rng.random(Z.shape)) * np.clip((fz - 1500) / 1500, 0, 1)[:, None], SR, nperseg=1024, noverlap=768)
        y = y + P["breath"] * np.pad(nz, (0, max(0, len(y) - len(nz))))[:len(y)].astype("f4")
    reg = P.get("reg", 0.); mel, S = melspec(y, reg); S = S.T; fb = np.arange(S.shape[0]) * SR / NFFT; dl = lo - reg; dh = hi - reg
    if dl or dh:
        vv = np.asarray(f0, "f4"); vv = np.pad(vv, (0, max(0, S.shape[1] - len(vv))))[:S.shape[1]]  # the outline: what in the spectrum is slower than the harmonics, frame by frame
        q = np.where(vv > 0, np.clip(.45 * SR / (np.maximum(vv, 50) * 2 ** (reg / 12)), 14, 110), 40.)[None]; c = np.fft.irfft(np.log(np.maximum(S, 1e-7)), axis=0); m = np.arange(len(c)); m = np.minimum(m, len(c) - m)[:, None]
        E = np.fft.rfft(c * np.clip((1.6 * q - m) / (.6 * q), 0, 1), axis=0).real
        g = np.linspace(0, SR / 2, 4096); st = dl + (dh - dl) * np.clip(np.log2(np.maximum(g, 1) / 800) / np.log2(2500 / 800), 0, 1); src = np.clip(np.interp(fb, g * 2 ** (st / 12), g) / (SR / NFFT), 0, S.shape[0] - 1)
        i0 = np.clip(src.astype(int), 0, S.shape[0] - 2); t = (src - i0)[:, None]; S = S * np.exp(np.clip(E[i0] * (1 - t) + E[i0 + 1] * t - E, -3, 3))
    fr = librosa.mel_frequencies(n_mels=NMEL, fmin=FMIN, fmax=FMAX); mel = np.log(np.clip(_mb @ S, 1e-5, None)).T
    mel = mel + (P.get("tilt", 0.) * np.log2(np.clip(fr, 150, 9000) / 1000) + P.get("pres", 0.) * np.exp(-.5 * (np.log2(fr / 3000) / .5) ** 2)
                 - P.get("nasal", 0.) * (np.exp(-.5 * (np.log2(fr / 1000) / .35) ** 2) - .5 * np.exp(-.5 * (np.log2(fr / 280) / .4) ** 2)))[None] * math.log(10) / 20; n = len(mel); f0 = np.asarray(f0[:n], "f4")
    v = f0 > 0; st = 12 * np.log2(interp_f0(f0)); sm = box(st, 21); f2 = np.where(v, 2 ** ((sm + P.get("vib", 1.) * (st - sm) + P.get("reg", 0.)) / 12), 0).astype("f4")
    x = vocode(np.maximum(mel, math.log(1e-5)).astype("f4"), f2)[:len(y)]; return x * (np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(x ** 2)) + 1e-9)), f2


def pitch(y, n):
    import parselmouth
    lo = 65; lp = int(np.ceil(1.5 / lo * SR)); rp = HOP * ((len(y) - 1) // HOP + 1) - len(y) + lp + 1
    f = parselmouth.Sound(np.pad(y, (lp, rp)), SR).to_pitch_ac(time_step=HOP / SR, voicing_threshold=.6, pitch_floor=lo, pitch_ceiling=1100).selected_array["frequency"]
    f = np.pad(f, (0, max(0, n - len(f))))[:n]; return f.astype("f4")


def analyse(y, f0=None):
    """mel, f0 (0 where unvoiced), and three raw expression tracks: loudness dB, noise-to-harmonic dB (breath), spectral tilt dB (tension)."""
    mel, S = melspec(y); n = len(mel); f0 = pitch(y, n) if f0 is None else np.pad(np.asarray(f0, "f4"), (0, max(0, n - len(f0))))[:n]; P = S ** 2 + 1e-12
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


def altp(f):
    """The key (semitones) and speed of a clip's second analysis: random, but always the same for the same clip. Two in five are moved in key only,
    one in five in speed only, two in five in both."""
    import zlib
    r = np.random.default_rng(zlib.crc32("/".join(f.split("/")[-2:]).encode())); m = r.integers(5)
    return (float(r.uniform(1.5, 5) * r.choice([-1., 1.])) if m != 2 else 0.), (float(2 ** r.uniform(-.35, .35)) if m >= 2 else 1.)


def invpath(out, singer):
    """Where the invented-person copy of a clip lives, and who that person is."""
    import zlib
    nm = f"{singer}~{1 + zlib.crc32(os.path.basename(out).encode()) % PEOPLE}"; return f"{os.path.dirname(os.path.dirname(out))}/{nm}/{os.path.basename(out)}", nm


def _save(path, a): np.save(path + ".tmp.npy", a); os.replace(path + ".tmp.npy", path)


_HFB = []
def relflags(f, ph, idx):
    """Per frame, True where a stop or affricate is being released: from the burst to the end of the phoneme. Found in the picture: the quietest moment of
    the highs (above 2.5 kHz) inside the stop, then a rise of 10 dB or more; the release starts halfway up that rise. Kept beside the clip as NAME.rel.npy."""
    r = f[:-4] + ".rel.npy"
    if os.path.exists(r):
        try:
            out = np.load(r)
            if len(out) == len(ph): return out.astype(bool)
        except Exception: pass
    if not _HFB:
        import librosa
        _HFB.append(np.flatnonzero(librosa.mel_frequencies(n_mels=NMEL, fmin=FMIN, fmax=FMAX) > 2500))
    out = np.zeros(len(ph), bool); mel = zmel(f); n = min(len(ph), len(mel)); b = np.flatnonzero(np.diff(idx[:n], prepend=-1, append=-1))
    for a, z in zip(b[:-1], b[1:]):
        if z - a < 3 or RELOF[ph[a]] == ph[a]: continue
        h = np.log(np.exp(np.asarray(mel[a:z][:, _HFB[0]], "f4")).mean(1)) * 8.686; k0 = int(np.argmin(h[:-1])); p = h[k0:].max() - h[k0]
        if p >= 10: out[a + k0 + 1 + int(np.argmax(h[k0 + 1:] >= h[k0] + p / 2)):z] = True
    try: _save(r, out.astype("u1"))
    except Exception: pass
    return out
def _audio(wav): y = load_wav(wav); pk = np.abs(y).max(); return y * .98 / pk if pk > .98 else y
def zmel(f, z=None):
    """The mel picture of an analysed clip: beside it on disk (read in place, a window at a time), or inside older analysis files."""
    m = f[:-4] + ".mel.npy"
    return np.load(m, mmap_mode="r") if os.path.exists(m) else (np.load(f) if z is None else z)["mel"]


def _prep_one(job):
    """One recording -> what the models learn from: the analysis (.npz: pitch, phonemes, notes, loudness, breath, tilt per frame), its mel picture
    (.mel.npy), whose voice it is (.emb.npy) and a second mel picture taken at another key and speed (.alt.npy, see altp)."""
    wav, out, singer, ph, durs, notes, tech, words, src, lang = job[:10]; more = job[10] if len(job) > 10 else {}; b = out[:-4]; y = None; made = 0
    try:
        if not os.path.exists(out):
            y = _audio(wav); mel, f0, en, br, tilt = analyse(y); n = len(mel)
            if ph[0].startswith("@"): ph, durs, notes, words = vowel_notes(f0, en, ph[0][1:]); tech = [tech[0]] * len(ph)
            ed = np.cumsum([0] + list(durs)); tot = ed[-1]
            if abs(tot - len(y) / SR) > .5: ed = ed * (len(y) / SR) / tot
            bd = np.clip(np.round(ed * FPS).astype(int), 0, n); pf = np.zeros(n, "u1"); nf = np.zeros(n, "f4"); tf = np.zeros(n, "u2"); idx = np.zeros(n, "i2")
            for i, p in enumerate(ph):
                pf[bd[i]:bd[i + 1]] = PID[p]; nf[bd[i]:bd[i + 1]] = notes[i]; tf[bd[i]:bd[i + 1]] = tech[i]; idx[bd[i]:bd[i + 1]] = i
            os.makedirs(os.path.dirname(out), exist_ok=True); _save(b + ".mel.npy", mel.astype("f2")); rm_ = more.get("room") or {}
            np.savez(out + ".tmp.npz", f0=f0, en=en, br=br, tilt=tilt, ph=pf, note=nf, tech=tf, idx=idx, seq=np.array([PID[p] for p in ph], "u1"), dur=np.diff(ed).astype("f4"), word=np.array(words, "i2"), singer=singer, source=src, lang=lang,
                     wet=more.get("tier", "dry") != "dry", bpm=float(more.get("bpm") or 0), beat0=float(more.get("beat0") or 0), origin=str(more.get("origin", "")), accent=str(more.get("accent", "")), sex=str(more.get("sex", "")),
                     rtail=float(rm_["tail_db"]) if rm_.get("tail_db") is not None else np.nan, recho=bool(rm_.get("echo")), rband=float(rm_["band_db"]) if rm_.get("band_db") is not None else np.nan)
            os.replace(out + ".tmp.npz", out); made = 1
        elif not os.path.exists(b + ".mel.npy"):
            z = np.load(out)
            if "mel" in z.files: _save(b + ".mel.npy", z["mel"])
        if os.path.exists(SPKM) and not os.path.exists(b + ".emb.npy"):
            y = _audio(wav) if y is None else y; e = embed(y); _save(b + ".emb.npy", e if e is not None else np.zeros(192, "f4"))
        if not os.path.exists(b + ".alt.npy"):
            y = _audio(wav) if y is None else y; _save(b + ".alt.npy", melspec(y, *altp(out))[0].astype("f2"))
        return made
    except Exception as e:
        print("skip", wav, repr(e)[:200], flush=True); return 0


def _invent_one(job):
    """The same recording as another person would have sung it (see person, alter): a full analysis under the invented singer's name."""
    wav, out, singer = job[:3]
    try:
        o2, nm = invpath(out, singer); b = o2[:-4]
        if os.path.exists(o2) or not os.path.exists(out): return 0
        z = dict(np.load(out)); z.pop("mel", None); n = len(z["ph"]); vf = z["f0"][z["f0"] > 0]; c = voicecard(singer); P = person(nm, c["sex"], c["range"]) if c else None
        if P is None: return 0
        x, f2 = alter(_audio(wav), z["f0"], P); mel, _, en, br, tilt = analyse(x, f2)
        if abs(len(mel) - n) > 3: return 0
        fit = lambda a: np.pad(a, [(0, max(0, n - len(a)))] + [(0, 0)] * (a.ndim - 1), mode="edge")[:n]
        os.makedirs(os.path.dirname(o2), exist_ok=True); _save(b + ".mel.npy", fit(mel).astype("f2")); e = embed(x); _save(b + ".emb.npy", e if e is not None else np.zeros(192, "f4"))
        e0 = np.load(out[:-4] + ".emb.npy") if os.path.exists(out[:-4] + ".emb.npy") else None; same = round(float(e @ e0), 3) if e is not None and e0 is not None and np.any(e0) else None  # 1 = the same voice to the speaker model; the same singer's other clips read 0.65, another singer of the same kind 0.5
        _save(b + ".alt.npy", melspec(x, *altp(o2))[0].astype("f2"))
        z.update(f0=fit(f2), en=fit(en), br=fit(br), tilt=fit(tilt), note=np.where(z["note"] > 0, z["note"] + P["reg"], 0).astype("f4"), singer=nm, made=json.dumps(dict(of=singer, sex=c["sex"], same=same, **P)))
        np.savez(o2 + ".tmp.npz", **z); os.replace(o2 + ".tmp.npz", o2); return 1
    except Exception as e:
        print("skip", wav, repr(e)[:200], flush=True); return 0


def _winit():
    global DEV
    DEV = "cpu"; torch.set_num_threads(1)  # workers sing the altered copies on one processor thread each, away from the GPU the training is using


def jobs():
    """Every aligned recording on disk, from each kind of source."""
    J = []
    for mf in glob.glob(f"{DATA}/dl/gts_*_meta.json") + glob.glob(f"{DATA}/gts/processed/*/metadata.json"):
        for it in json.load(open(mf)):
            wav = next((w for w in (f"{DATA}/gts/{it['wav_fn']}", f"{ROOT}/TEMPORARY/web/gtsinger/{it['wav_fn']}") if os.path.exists(w)), None)  # the model's own download, or the clips beyond it that the web collector fetches
            if not wav: continue
            ph = [norm_ph(p) for p in it["ph"]]
            if any(p not in PID for p in ph): continue
            fd = FEAT if all(PID[p] < NPH0 for p in ph) and it.get("language", "English") == "English" else FEATX
            tb = [sum(int(it.get(f"{t}_tech", [0] * len(ph))[i] or 0) << k for k, t in enumerate(TECH[:6])) for i in range(len(ph))]
            J.append((wav, f"{fd}/{it['singer']}/{it['item_name'].replace('#', '_').replace(' ', '-').replace('/', '_')}.npz", it["singer"], ph, it["ph_durs"], it["ep_pitches"], tb, it["ph2words"], "real", GLANG.get(it.get("language"), "xx")))
    VT = dict(belt="belt", breathy="breathy", vocal_fry="fry", straight="straight", vibrato="vibrato", trill="trill", trillo="trill"); VV = dict(a="AA", e="EH", i="IY", o="OW", u="UW")
    for wav in glob.glob(f"{DATA}/vocalset/**/*.wav", recursive=True):  # VocalSet: 20 trained singers, each vowel on scales, arpeggios and long tones in many techniques
        q = wav.split("/"); nm = os.path.basename(wav)[:-4]; v = nm.split("_")[-1]
        if "excerpts" in q or v not in VV or any(t in q for t in ("lip_trill", "inhaled", "spoken")): continue
        d = next((x for x in q if re.fullmatch(r"(fe)?male\d+", x)), None); sg = "VS-" + (d.replace("female", "f").replace("male", "m") if d else nm.split("_")[0]); t = next((VT[x] for x in q if x in VT), None)
        J.append((wav, f"{FEAT}/{sg}/{nm}.npz", sg, ["@" + VV[v]], [], [], [1 << TECH.index(t) if t else 0], [], "real", "en"))
    for js in glob.glob(f"{DATA}/extra/*/*.json") + glob.glob(f"{DATA}/house/*/*.json"):
        it = json.load(open(js)); wav = js[:-5] + ".wav"; s = os.path.basename(os.path.dirname(js)); ph = [norm_ph(p) for p in it["ph"]]
        if not os.path.exists(wav) or any(p not in PID for p in ph): continue
        tb = [sum(1 << TECH.index(t) for t in it.get("tech", []))] * len(ph)
        J.append((wav, f"{FEATW if s.startswith('WET-') else FEAT}/{s}/{os.path.basename(js)[:-5]}.npz", s, ph, it["ph_durs"], it.get("notes", [0] * len(ph)), tb, it.get("words", list(range(len(ph)))), {"studio": "real"}.get(it.get("source", "real"), it.get("source", "real")), it.get("lang", "en"), it))
    return J


def prep(workers=2, budget=0, invent=False):
    """Analyse whatever is new; with invent, also make invented-people copies (house vocals first, then English, then the rest) until `budget` seconds have
    passed. The listener confirmed by ear (two rounds) that people invented by the rule in person() are heard as other adults; `--invent` makes them."""
    import multiprocessing as mp
    t0 = time.time(); J = jobs(); ex = os.path.exists
    A = [j for j in J if not all(ex(j[1][:-4] + e) for e in (".npz", ".mel.npy", ".alt.npy")) or (ex(SPKM) and not ex(j[1][:-4] + ".emb.npy"))]
    A.sort(key=lambda j: (ex(j[1]), j[9] != "en"))  # recordings never analysed come first; then the ones only missing an analysis, English first
    I = sorted((j for j in J if invent and j[8] not in ("teacher", "house") and not j[2].startswith("WET-") and ex(j[1]) and not ex(invpath(j[1], j[2])[0])), key=lambda j: (j[8] != "house", j[9] != "en"))
    can = {}  # an invented person is made only where the rule allows one (see person): the singer's range, moved, has to stay where that sex sings
    for j in I:
        nm = invpath(j[1], j[2])[1]
        if nm not in can: c = voicecard(j[2], True); can[nm] = bool(c and person(nm, c["sex"], c["range"]))
    I = [j for j in I if can[invpath(j[1], j[2])[1]]]
    print(f"{time.strftime('%F %T')} prep: {len(A)} recordings to analyse, {len(I)} waiting for an invented-person copy", flush=True)
    if not A and not I: return
    with mp.get_context("spawn").Pool(workers, initializer=_winit) as p:
        for what, fn, L in (("analysed", _prep_one, A), ("invented copies", _invent_one, I)):
            k = 0; n = 0
            for r in p.imap_unordered(fn, L, chunksize=2):
                k += r; n += 1
                if n % 200 == 0: print(f"  {what}: {n}/{len(L)}", flush=True)
                if budget and time.time() - t0 > budget: break
            print(f"prep: {what} {k}", flush=True)
            if budget and time.time() - t0 > budget: p.terminate(); break
    try: record()
    except Exception as e: print("record failed:", repr(e)[:200], flush=True)


RECORD = f"{ROOT}/data-record"
def record():
    """The record that outlives the data: one line per source recording (data-record/gtsinger.jsonl, vocalset.jsonl) with where it came from, how long it is,
    when it was fetched and which clips were made from it, and one line per altered copy (data-record/altered.jsonl) with what it was made from and how.
    Lines are only ever added or updated, so the record stays whole after the data is gone."""
    os.makedirs(RECORD, exist_ok=True); R = {"gtsinger": {}, "vocalset": {}, "altered": {}}
    for k in R:
        if os.path.exists(f"{RECORD}/{k}.jsonl"):
            for l in open(f"{RECORD}/{k}.jsonl"):
                try: d = json.loads(l); R[k][d["id"]] = d
                except Exception: pass
    rel = lambda f: os.path.relpath(f, DATA)
    for j in jobs():
        wav, out, singer = j[:3]; src = j[8]; b = out[:-4]
        if not os.path.exists(out): continue
        k = "gtsinger" if "/gts/" in wav else "vocalset" if "/vocalset/" in wav else None; cid = "/".join(out.split("/")[-2:])[:-4]; o2, nm = invpath(out, singer)
        if k and rel(wav) not in R[k]:
            try: sec = round(sf.info(wav).duration, 2)
            except Exception: sec = 0
            wid = rel(wav).split("/", 1)[1]
            R[k][rel(wav)] = dict(id=rel(wav), dataset="GTSinger" if k == "gtsinger" else "VocalSet", singer=singer, file=wid, url=("https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main/" + wid) if k == "gtsinger" else "https://zenodo.org/records/10200775 (VocalSet.zip)",
                               seconds=sec, fetched=time.strftime("%F", time.localtime(os.path.getmtime(wav))), clips=[cid])
        if os.path.exists(b + ".alt.npy") and cid + "@alt" not in R["altered"]:
            key, sp = altp(out); R["altered"][cid + "@alt"] = dict(id=cid + "@alt", kind="second analysis at another key and speed (same singer)", made_from=cid, settings=dict(key_semitones=round(key, 2), speed=round(sp, 3)))
        c2 = "/".join(o2.split("/")[-2:])[:-4]
        if os.path.exists(o2) and c2 not in R["altered"]:
            R["altered"][c2] = dict(id=c2, kind="invented person: the line moved to another register, the throat (low and high formants) moved the same way by less, brightness, ring, air and vibrato changed a little; re-sung by the sound generator on the moved pitch", made_from=cid, singer=nm, settings=json.loads(str(np.load(o2)["made"])),
                                    made=time.strftime("%F", time.localtime(os.path.getmtime(o2))))
    for k, root, ds, url in (("gtsinger", "gts", "GTSinger", "https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main/"), ("vocalset", "vocalset", "VocalSet", "")):
        for wav in glob.glob(f"{DATA}/{root}/**/*.wav", recursive=True):  # recordings fetched but not (or not yet) analysed are recorded too
            if rel(wav) in R[k]: continue
            try: sec = round(sf.info(wav).duration, 2)
            except Exception: sec = 0
            wid = rel(wav).split("/", 1)[1]; q = wid.split("/")
            R[k][rel(wav)] = dict(id=rel(wav), dataset=ds, singer=q[1] if k == "gtsinger" and len(q) > 1 else q[0], file=wid, url=(url + wid) if url else "https://zenodo.org/records/10200775 (VocalSet.zip)", seconds=sec,
                               fetched=time.strftime("%F", time.localtime(os.path.getmtime(wav))), clips=[])
    for k, d in R.items():
        if d:
            with open(f"{RECORD}/{k}.jsonl.tmp", "w") as f:
                for v in d.values(): f.write(json.dumps(v, ensure_ascii=False) + "\n")
            os.replace(f"{RECORD}/{k}.jsonl.tmp", f"{RECORD}/{k}.jsonl")
    return {k: len(d) for k, d in R.items()}


def logline(area, text):
    """One line in the research log (research/voice/LOG.md): every start, stop and change of training, every change of the training set, every checkpoint's numbers."""
    if os.environ.get("OWN_NOLOG"): return  # test runs do not belong in the research log
    try:
        with open(f"{ROOT}/research/voice/LOG.md", "a") as f: f.write(f"- {time.strftime('%m-%d %H:%M')} [{area}] {text}\n")
    except Exception: pass


def forget(yes=False):
    """Empty the training data (TEMPORARY/own/data) once training is over. Refuses unless the record of where it came from exists and the trained models load
    and sing without it. Nothing else is touched: checkpoints, logs, the vocoder and the record stay."""
    n = {k: sum(1 for _ in open(f"{RECORD}/{k}.jsonl")) if os.path.exists(f"{RECORD}/{k}.jsonl") else 0 for k in ("gtsinger", "vocalset", "altered")}
    src = len(glob.glob(f"{DATA}/gts/**/*.wav", recursive=True)); have = len(glob.glob(f"{FEAT}/*/*.npz")) + len(glob.glob(f"{FEATX}/*/*.npz"))
    if src and n["gtsinger"] < src: raise ValueError(f"the record is not complete: {n['gtsinger']} lines in data-record/gtsinger.jsonl for {src} GTSinger recordings on disk. Run: own.py record")
    if glob.glob(f"{FEAT}/*~*/*.npz") and not n["altered"]: raise ValueError("altered copies exist but data-record/altered.jsonl does not. Run: own.py record")
    M = _models()
    for k in ("acoustic", "pitch"):
        if k not in M: raise ValueError(f"the {k} model does not load from models/own/ckpt: nothing is deleted")
    if not _durs(): raise ValueError("the checkpoint does not carry the consonant lengths it needs to sing without the data: train once more (it saves them), then forget")
    realstats(); x, _ = perform(phrase("hold:A4:1 me:G4:1", 120), voice("ana")); 
    if not np.isfinite(x).all() or np.abs(x).max() < 1e-4: raise ValueError("the model did not sing a test line: nothing is deleted")
    import shutil, subprocess
    size = subprocess.run(["du", "-sh", DATA], capture_output=True, text=True).stdout.split()[0] if os.path.exists(DATA) else "0"
    print(f"record: {n['gtsinger']} GTSinger recordings, {n['vocalset']} VocalSet recordings, {n['altered']} altered copies listed in data-record/. Models load and sing.")
    print(f"to delete: TEMPORARY/own/data ({size}; {src} recordings, {have} analysed clips)")
    if not yes: print("nothing deleted. To delete: own.py forget --yes"); return
    shutil.rmtree(DATA, ignore_errors=True); logline("data", f"Training data of the own model deleted ({size}, {have} analysed clips). The record stays in data-record/ and research/voice/DATA.md; the models stay in models/own/ckpt.")
    print("deleted.")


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


def _cat(src, origin, lang=0, vow=False):
    """Which shelf a clip is on: studio singers singing English words, studio singers in other languages (world), vowel takes without words (vow), the
    listener's own house records (lib), other house vocals, other sung music (song), teacher clips."""
    return "teach" if src == 1 else "spoken" if src == 4 else "song" if src == 3 else ("house" if origin == "web" else "lib") if src == 2 else "vow" if vow else "world" if lang else "studio"


# ---------------------------------------------------------------- the room a voice was recorded in
# A voice cut out of a record brings its reverb, its delay and a little of the band. The acoustic model is told, per clip, how much (the room input):
# [known, tail, echo, band]. A studio recording is [1, 0, 0, 0] and every render asks for that. So that the room is learned apart from the singer,
# studio singers are heard in an artificial room in some lessons (ROOMS), measured the same way as a real one.
NROOM = 4; DRY = np.array([1., 0., 0., 0.], "f4"); ROOMS = float(os.environ.get("OWN_ROOMS", .2))  # share of the dry plain lines put in an artificial room (OWN_ROOMS sets it for one run)
def roomvec(tail=None, echo=False, band=None):
    """tail: dB the ring sits under the voice 0.15-0.45 s after a phrase ends (the data agent's room.tail_db), -40 or lower = none, -15 = 1.
    band: dB of leftover band under the voice (room.band_db), -45 = none, -25 = 1. Unmeasured tail: known = 0."""
    return np.array([float(tail is not None), 0. if tail is None else float(np.clip((tail + 40) / 25, .05, 1.6)), float(bool(echo)), 0. if band is None or not np.isfinite(band) else float(np.clip((band + 45) / 20, 0., 1.5))], "f4")


def tailnum(mel, gap, sil=None):
    """How far under the voice its ring is: the level 0.15 to 0.45 s after a phrase ends against the loud level of that phrase (the 90th percentile of
    its last 1.5 s: the last tenth of a second is no measure, a singer has often let the note fall 20 to 40 dB by then), in dB, read from the mel picture
    and the labels (gap: frames without singing; sil: the ones that are not a breath). None when no phrase is followed by 0.45 s without singing.
    Dry studio singers read -40 (between -55 and -30: their own noise floor); the data agent's room.tail_db is the same window against the last 0.1 s."""
    E = 10 * np.log10(np.exp(2. * np.asarray(mel, "f4")).sum(1) + 1e-12); n = len(E); sil = gap if sil is None else sil; out = []
    for i in np.flatnonzero(gap[1:] & ~gap[:-1]) + 1:
        if i < 9 or i + 39 > n or not gap[i:i + 39].all() or gap[i - 9:i].any(): continue
        q = sil[i + 13:i + 39]
        if q.sum() >= 8: lo = max(0, i - 130); out.append(float(E[i + 13:i + 39][q].mean() - np.percentile(E[lo:i][~gap[lo:i]], 90)))
    return float(np.clip(np.median(out), -60., 0.)) if out else None


def roomp(rng):
    """A room drawn at random: seconds to fall 60 dB, level of the reverb under a steady voice (dB), how much sooner the highs die, the gap before it
    starts (frames), where its low cut sits, and sometimes a repeating echo (frames between repeats, dB each repeat falls)."""
    return dict(rt=float(np.exp(rng.uniform(np.log(.6), np.log(3.5)))), wet=float(rng.uniform(-12, -1)), damp=float(rng.uniform(0, 1.2)), pre=int(rng.integers(1, 5)), low=float(rng.uniform(.02, .12)),
                echo=(int(round(FPS * 60 / rng.uniform(118, 132) * rng.choice([.5, .75, 1.]))), float(rng.uniform(-12, -5))) if rng.random() < .4 else None)


def roomify(mel, p):
    """The same singing in a room, made on the mel picture: the power in every band rings on after the sound (reverb), and is repeated (echo)."""
    from scipy.signal import lfilter
    P = np.exp(2. * np.asarray(mel, "f8")); F = P.shape[1]; k = np.arange(F) / (F - 1); a = 10 ** (-6. / (p["rt"] * FPS) * (1 + p["damp"] * k)); R = np.empty_like(P)
    for f in range(F): R[:, f] = lfilter([1 - a[f]], [1., -a[f]], P[:, f])
    out = P + np.vstack([np.zeros((p["pre"], F)), R[:len(R) - p["pre"]]]) * (10 ** (p["wet"] / 10) * np.clip(k / p["low"], .05, 1.) ** 2)[None]
    if p["echo"]: d, g = p["echo"]; out += (lfilter([1.], np.r_[1., np.zeros(d - 1), -10 ** (g / 10)], P, axis=0) - P) * np.clip(1.3 - k, .2, 1.)[None]
    return (np.log(out) / 2).astype("f4")


def roomtail(mel, m2, gap, sil, p):
    """The tail number of an artificial room: measured on the clip as on a real one; where the clip has no phrase end, on a steady second of this voice."""
    t = tailnum(m2, gap, sil)
    if t is None:
        sp = np.asarray(mel, "f4")[~gap].mean(0) if (~gap).any() else np.asarray(mel, "f4").mean(0)
        t = tailnum(roomify(np.vstack([np.tile(sp, (86, 1)), np.full((45, len(sp)), math.log(1e-5), "f4")]), p), np.r_[np.zeros(86, bool), np.ones(45, bool)]) - 5.  # a real phrase has fallen about 5 dB from its loud level when it ends; a steady probe has not
    return t


def wetfloor(mel, gap):
    """Per band, the level of what is not the voice in a wet clip (its ring and the leftover band): what sounds between its phrases."""
    m = np.asarray(mel, "f4"); far = gap & ~(np.convolve(~gap, np.ones(27), "same") > 0)  # further than 0.15 s from any singing
    return np.median(m[far], 0) if far.sum() >= 8 else np.median(m[gap], 0) if gap.sum() >= 8 else np.percentile(m, 3, 0)


def _side(f):
    """The sidecar a house clip (or a room fixture) came with, for an analysed clip: its room numbers and whether its sound labels can be trusted."""
    nm = os.path.basename(os.path.dirname(f)).split("~")[0]; b = os.path.basename(f)[:-4]  # an invented person's copy answers to the clip it was made from
    for d in ("house", "extra"):
        js = f"{DATA}/{d}/{nm}/{b}.json"
        if os.path.exists(js):
            try: return json.load(open(js))
            except Exception: return {}
    return {}


class Data:
    """The training set. Only small things are held in memory (about 25 bytes a frame, 8 MB an hour of singing); mel pictures stay on disk and are read
    a window at a time, so hundreds of hours fit. New clips join whenever scan() is called (training calls it at every save)."""
    def __init__(s):
        s.items = []; s.seen = set(); s.spk = {}; s.sid = {}; s.acc = {}; s.dacc = {}; s.durs = {}; s.nspk = NSPK; s.only = None; s.nph = NPH0; s.emb = False; s.nsrc = 3; s.shift = False; s.room = False; s.force = {}; s.fperf = False
        s.relacc = {}; s.rel = {}; s.eacc = {}; s.racc = {}; s.fr = {}; s.kind = {}; s.pool = {}; s.hrs = {}; s.share = {False: {}, True: {}}; s.draw = {}; s.invp = {}; s.semb = {}; s.rng = {}

    def scan(s, spk=None):
        """Load every analysed recording not yet known. Returns how many were added."""
        if spk: s.spk = dict(spk)
        hide = [h for h in os.environ.get("OWN_HIDE", "WET-").split(",") if h]  # singers (by the start of their id) this run is not shown: test fixtures, or singers held out for a proof
        new = [f for f in sorted(glob.glob(f"{FEAT}/*/*.npz") + (glob.glob(f"{FEATX}/*/*.npz") if s.nph > NPH0 else []) + (glob.glob(f"{FEATW}/*/*.npz") if s.room else [])) if f not in s.seen and not f.endswith(".tmp.npz")
               and not any(os.path.basename(os.path.dirname(f)).startswith(h) for h in hide)]; fresh = []
        for f in new:
            s.seen.add(f)
            try: it = s.load(f)
            except Exception: it = None
            if it: fresh.append(it)
        if fresh: s.learn(fresh); s.items += fresh
        for it in s.items:
            if not it["alt"] and os.path.exists(it["f"][:-4] + ".alt.npy"): it["alt"] = True
        s.pools(); return len(fresh)

    def load(s, f):
        z = np.load(f); ph = z["ph"]; n = len(ph)
        if n < 40 or int(ph.max()) >= s.nph: return None
        nm = str(z["singer"]); f0 = z["f0"][:n]; fi = interp_f0(f0); st = 69 + 12 * np.log2(fi / 440); note = z["note"].astype("f4").copy(); ok = (note > 0) & (f0 > 0); noteok = False
        if ok.sum() > 20:  # scores are often written an octave or a key away from what was sung: move them onto the singing
            off = np.median(st[ok] - note[ok]); note[note > 0] += round(off); noteok = bool(np.median(np.abs(st[ok] - note[ok])) < 1.2)
        if s.nph > REL0: ph = np.where(relflags(f, ph, z["idx"][:n]), RELOF[ph], ph)  # the release of each stop gets its own label
        src = SRCS.index(str(z["source"])) if "source" in z.files and str(z["source"]) in SRCS else 0; lang = LANGS.index(str(z["lang"])) if "lang" in z.files and str(z["lang"]) in LANGS else 0
        if src in (1, 4): noteok = False  # a teacher's pitch is a machine's, and speech is not sung: the performance model learns from people singing
        ef = f[:-4] + ".emb.npy"; emb = np.load(ef).astype("f4") if os.path.exists(ef) else np.zeros(192, "f4")
        a = str(z["accent"]) if "accent" in z.files else ""; acc = ACCENTS.index(a) if a in ACCENTS else ACCENTS.index("native") if lang and src == 0 else 0
        wet = bool(z["wet"]) if "wet" in z.files else False; rv = fl = None; side = _side(f) if src in (1, 2) else {}
        tk = side.get("teacher") if src == 1 else None; ahead = isinstance(tk, dict) and tk.get("kind") in AHEAD  # a teacher line of a kind that is drawn ahead of the ordinary ones
        if isinstance(tk, dict) and tk.get("kind") == "house" and float(tk.get("keep") or 0) >= .5: return None  # the first, half-rule house lines release 22% of their final stops (other kinds 46 to 66%): not a lesson
        nofin = None
        if src == 1 and os.environ.get("OWN_TEACHENDS", "0") != "1":  # the teacher's word endings are not a lesson (its released endings stand 10 dB under the vowel, people's level with it): those frames weigh nothing
            sq = z["seq"]; wd = z["word"]; fin_ = [i for i, p_ in enumerate(sq) if PH[int(p_)] in RELS and (i + 1 >= len(sq) or wd[i + 1] != wd[i] or int(sq[i + 1]) in (PID["SP"], PID["AP"]))]; nofin = np.isin(z["idx"][:n], fin_)
        if src == 2 and not side: return None  # a house clip whose recording and sidecar are gone: the data work withdrew or re-cut it, so its analysis is not a lesson
        # A house clip may teach a singer's tone and never the sounds of words when its labels were made under the aligner's bar, or when it is wet: the
        # room proof (12-28) found singers learned from wet lessons sang 44% of the words against 87% learned dry.
        tone = src == 2 and (wet or not bool(side.get("labels_ok", True)))
        if wet and s.room:  # what room this clip is in (measured on its own picture; else what the data agent measured), and where in it the voice can be trusted
            m = np.asarray(zmel(f, z)[:n], "f4"); g0 = ~(np.convolve(f0 > 0, np.ones(11), "same") > 0) if tone else np.isin(z["ph"][:n], (PID["SP"], PID["AP"])); t = tailnum(m, g0, g0 if tone else z["ph"][:n] == PID["SP"]); rm_ = side.get("room") or {}
            if t is None:  # the data agent's numbers: its tail is against the phrase's last 0.1 s, about 10 dB under the loud level; else from how fast the sound falls
                t = rm_["tail_db"] - 10. if rm_.get("tail_db") is not None else max(-45., -18. / rm_["decay_s"] - 10.) if (rm_.get("decay_s") or 0) > .05 else float(z["rtail"]) - 10. if "rtail" in z.files and np.isfinite(z["rtail"]) else None
            rv = roomvec(t, bool(rm_.get("echo")) if rm_ else bool(z["recho"]) if "recho" in z.files else False, rm_.get("band_db") if rm_ else float(z["rband"]) if "rband" in z.files else None); fl = wetfloor(m, g0)
        return dict(f=f, nm=nm, inv="~" in nm, emb=emb, src=src, lang=lang, acc=acc, wet=wet, room=rv, floor=fl, tone=tone, ahead=ahead, nofin=nofin, cat=_cat(src, str(z["origin"]) if "origin" in z.files else "", lang, nm.startswith("VS-")), bpm=float(z["bpm"]) if "bpm" in z.files else 0.,
                    f0=fi, uv=(f0 <= 0), ph=ph.astype("u1"), note=note.astype("f2"), noteok=noteok, tech=z["tech"], n=n, alt=os.path.exists(f[:-4] + ".alt.npy"), fast=False,
                    raw=(z["en"][:n], z["br"][:n], z["tilt"][:n], z["idx"][:n], z["seq"], z["dur"], z["word"], st))

    def stat(s, k, sid):
        """Mean and spread of one expression track for one singer, per phoneme; where the singer gave too little of a phoneme, their own average moved by
        how that phoneme differs for everyone. So 0 always means 'as this singer usually does'."""
        A = s.acc[(k, sid)]; G = s.acc[(k, -1)]; gn = np.maximum(G[0], 1); gm = G[1] / gn; gs = np.sqrt(np.maximum(G[2] / gn - gm ** 2, 1.)); g = G[1].sum() / max(1, G[0].sum())
        N = A[0].sum(); ms = A[1].sum() / N if N > 0 else g; an = np.maximum(A[0], 1); mu = A[1] / an; sd = np.sqrt(np.maximum(A[2] / an - mu ** 2, 1.)); few = A[0] <= 30
        return np.where(few, ms + gm - g, mu), np.where(few, gs, sd)

    def learn(s, fresh):
        """Everything derived from the recordings: per-singer statistics, expression tracks in 'standard deviations from what this singer usually does on this
        phoneme', voice slots, who each singer is, and how long consonants are at each tempo."""
        for it in fresh:
            sid = s.sid.setdefault(it["nm"], len(s.sid)); it["sid"] = sid; s.fr[it["nm"]] = s.fr.get(it["nm"], 0) + it["n"]; s.kind[it["nm"]] = (it["cat"], it["inv"]); ph = it["ph"]
            for k in range(3):
                x = it["raw"][k]; m = np.isfinite(x); c = np.stack([np.bincount(ph[m], minlength=NPH), np.bincount(ph[m], weights=x[m], minlength=NPH), np.bincount(ph[m], weights=x[m].astype("f8") ** 2, minlength=NPH)])
                for key in ((k, sid), (k, -1))[:1 if it["tone"] else 2]: s.acc[key] = s.acc.get(key, 0) + c  # unsure labels stay out of what everyone's phonemes are like
        cache = {}
        for it in fresh:
            en, br, tilt, idx, seq, dur, w, st = it.pop("raw"); ph = it["ph"]; n = it["n"]; C = np.zeros((n, 4), "f4"); sid = it["sid"]
            for j, x in enumerate((en, br, tilt)):
                if (j, sid) not in cache: cache[(j, sid)] = s.stat(j, sid)
                mu, sd = cache[(j, sid)]; zc = (x - mu[ph]) / sd[ph]; zc[~np.isfinite(zc)] = 0; zc = np.clip(zc, -3, 3); C[:, j] = box(zc, 27)
                if j == 0: raw = zc
            # where in its phoneme each frame is, and how long that phoneme lasts; and, for consonants, how firmly each one was made (articulation)
            b = np.flatnonzero(np.diff(idx.astype("i4") * 2 + (ph >= REL0), prepend=-1, append=-1)); pos = np.zeros((n, 2), "f4")  # a closure and its release are placed and timed apart
            for a, z_ in zip(b[:-1], b[1:]):
                pos[a:z_, 0] = (np.arange(z_ - a) + .5) / (z_ - a); pos[a:z_, 1] = math.log(z_ - a) / 4
                if ISC[ph[a]] and not (s.nph > REL0 and RELOF[ph[a]] != ph[a]): C[a:z_, 3] = raw[a:z_].mean()  # with releases labelled apart, firmness is the loudness of the release; a closure carries none
            it["fast"] = it["cat"] in ("studio", "world", "teach") and not it["wet"] and not it["tone"]  # sung words, dry, with labels that can be trusted: these can be drawn as fast lines
            it["ctrl"] = C.astype("f2"); it["pos"] = pos.astype("f2"); it["vib"] = vib_depth(st).astype("f2"); nm = it["nm"]
            if np.any(it["emb"]) and (not it["wet"] or s.room): e = s.eacc.setdefault(nm, [0, np.zeros(192)]); e[0] += 1; e[1] += it["emb"]  # a model with the room input can be asked for a voice it only heard wet
            v = st[~it["uv"]]; r = s.racc.setdefault(nm, [])
            if len(v) > 20 and (not it["wet"] or s.room) and len(r) < 300: r.append(np.percentile(v, [5, 50, 95]))
            if it["lang"] or it["src"] == 1 or it["inv"] or it["tone"]: continue  # consonant lengths are learned from people singing English, with labels that can be trusted
            nw = {}; wd = {}
            for i, p in enumerate(seq):
                wd[w[i]] = wd.get(w[i], 0) + float(dur[i]); nw[w[i]] = nw.get(w[i], 0) + (bool(ISV[p]) and (i == 0 or seq[i - 1] != p or w[i - 1] != w[i]))
            for i, p in enumerate(seq):
                if PH[p] not in CONS or not nw.get(w[i]): continue
                vs = [j for j in range(max(0, i - 8), min(len(seq), i + 9)) if w[j] == w[i] and ISV[seq[j]]]
                if not vs: continue
                L = s.dacc.setdefault((PH[p], "on" if i < vs[0] else "co"), [])
                if len(L) < 30000: L.append((wd[w[i]] / nw[w[i]], float(dur[i])))
                if s.nph > REL0 and PH[p] in RELS:  # how often each stop is released, and for how long: before a vowel (on), before a rest (fin), before another sound (co)
                    a = int(np.searchsorted(idx, i)); z_ = int(np.searchsorted(idx, i, side="right")); r = int((ph[a:z_] >= REL0).sum())
                    R = s.relacc.setdefault((PH[p], "on" if i < vs[0] else "fin" if i + 1 >= len(seq) or seq[i + 1] < 2 else "co"), [0, 0, []]); R[0] += 1; R[1] += r > 0
                    if r and len(R[2]) < 4000: R[2].append(r / max(1, z_ - a))
        # a voice slot for every studio singer and teacher, and for anyone else with three minutes or more; the rest are known by their speaker embedding alone
        for nm in sorted(s.fr, key=lambda nm: (s.kind[nm][0] not in ("studio", "world", "vow", "teach"), s.kind[nm][1], nm)):
            if nm in s.spk: continue
            c, inv = s.kind[nm]
            if (c in ("studio", "world", "vow", "teach") and not inv and len(s.spk) < s.nspk) or ((s.fr[nm] >= 180 * FPS or (s.room and c in ("lib", "house") and not inv)) and len(s.spk) < s.nspk - 32): s.spk[nm] = len(s.spk)  # with the room input every house singer has a slot: it is how their tone is learned
        s.semb = {nm: (e[1] / (np.linalg.norm(e[1]) + 1e-9)).astype("f4") for nm, e in s.eacc.items() if nm in s.spk}; s.rng = {nm: np.median(r, 0).round(1).tolist() for nm, r in s.racc.items() if r and nm in s.spk}
        # how long real singers hold each consonant before and after a vowel, and how that shrinks when the syllable is short (fast songs):
        # log(seconds) = a + b * log(seconds of the syllable), fitted per consonant, so quick lines get quick consonants instead of squeezed vowels
        # A consonant with few examples, or none at fast tempos (CH kept 134 ms at 128 BPM and made its vowel late), leans on the slope all consonants
        # in that position share.
        s.rel = {f"{k[0]}:{k[1]}": [round(R[1] / max(1, R[0]), 3), round(float(np.median(R[2])), 3) if R[2] else .5, R[0]] for k, R in s.relacc.items()}  # per stop and place: how often it is released, the share of its length the release takes, how many were seen
        s.durs = {}; F = {}
        for k, v in s.dacc.items():
            if len(v) < 8: continue
            x = np.log(np.clip([q[0] for q in v], .08, 3)); y = np.log(np.clip([q[1] for q in v], .02, .4)); F[k] = (x, y, float(np.clip(np.polyfit(x, y, 1)[0], 0, .7)) if len(v) >= 40 else None)
        for k, (x, y, b) in F.items():
            pool = [(len(q[0]), q[2]) for kk, q in F.items() if kk[1] == k[1] and q[2] is not None]; b0 = float(np.average([q[1] for q in pool], weights=[q[0] for q in pool])) if pool else 0.
            b = b0 if b is None else (len(x) * b + 1500 * b0) / (len(x) + 1500); s.durs[f"{k[0]}:{k[1]}"] = [float(np.median(y - b * x)), float(b)]

    def pools(s):
        """Shelves to draw lessons from: (performance model or acoustic, category, invented person or not) -> clips. Clips with effects or separation
        residue (wet) never teach the sound of a voice; invented people do not teach performance (they perform exactly as their originals)."""
        s.pool = {}; s.hrs = {}; by = {}
        for i, it in enumerate(s.items):
            if (s.only is not None and SRCS[it["src"]] != s.only) or it["src"] >= s.nsrc: continue
            if (it["nm"] not in s.spk and not (s.emb and np.any(it["emb"]))) or (it["inv"] and not s.emb): continue  # a model without the speaker-embedding input (version 2) is not shown invented people
            c = it["cat"]; h = it["n"] / FPS / 3600; ca = "tone" if it["tone"] else c  # for the acoustic model, a clip with unsure labels is on the tone shelf
            if (not it["wet"] and not it["tone"]) or (s.room and it.get("room") is not None and (not it["tone"] or it["nm"] in s.spk)): s.pool.setdefault((False, ca, it["inv"]), []).append(i); s.hrs[(False, ca)] = s.hrs.get((False, ca), 0.) + h * (not it["inv"]); by.setdefault((False, ca, it["inv"]), {}).setdefault(it["nm"] + ("+" if it.get("ahead") else ""), []).append(i)
            if it["noteok"] and not it["inv"]: s.pool.setdefault((True, c, False), []).append(i); s.hrs[(True, c)] = s.hrs.get((True, c), 0.) + h; by.setdefault((True, c, False), {}).setdefault(it["nm"], []).append(i)
        # Inside a shelf a line is drawn singer first, then clip: a singer's chance is the square root of their hours, so three singers with 13 hours do not
        # drown twenty with half an hour each, and a singer with one minute is not repeated until memorised. That is what fills the space of voices.
        fr = lambda k: sum(s.items[i]["n"] for i in s.pool.get(k, []))  # invented people are drawn as often as their share of the shelf's frames, at most INVENT: a few early copies are not repeated until memorised
        s.invp = {(p_, c): min(INVENT, fr((p_, c, True)) / max(1, fr((p_, c, True)) + fr((p_, c, False)))) for (p_, c, v) in s.pool if v}
        # Teacher lines written from the records' own lines, and lines with runs of sixteenths, are a group of their own per teacher voice ("+") and are drawn
        # AHEADX times as often as the square root of their hours gives: they are how the records' phrasing and fast syllables reach the voice.
        # While there are few of them the factor is smaller (it reaches AHEADX at 400 clips), so the first hundred are not repeated until memorised.
        s.ahead = sum(1 for it in s.items if it.get("ahead")); ax = 1. + (AHEADX - 1.) * min(1., s.ahead / 400)
        s.draw = {k: (np.cumsum([math.sqrt(sum(s.items[i]["n"] for i in L)) * (ax if nm_.endswith("+") else 1.) for nm_, L in d.items()]), [np.array(L) for L in d.values()]) for k, d in by.items()}
        w_ = [(math.sqrt(sum(s.items[i]["n"] for i in L)) * (ax if nm_.endswith("+") else 1.), nm_.endswith("+")) for nm_, L in by.get((False, "teach", False), {}).items()]
        s.aheadshare = sum(w for w, a in w_ if a) / (sum(w for w, a in w_) or 1.)
        for perf in (False, True):
            sh = {}
            for c, (x, need) in SHARE["pi" if perf else "ac"].items():
                if s.hrs.get((perf, c)): sh[c] = x * min(1., s.hrs[(perf, c)] / need)
            first = sum(v for c, v in sh.items() if c in ("lib", "house")); rest = {c: v for c, v in sh.items() if c not in ("lib", "house")}  # house vocals keep their full share; the others divide what is left
            if s.hrs.get((perf, "studio")): rest["studio"] = max(.25 if not perf else .15, 1. - first - sum(rest.values()))
            k = (1. - first) / (sum(rest.values()) or 1.); sh.update({c: v * k for c, v in rest.items()}); tot = sum(sh.values()) or 1.; sh = {c: v / tot for c, v in sh.items()}; fl = FLOOR[perf]
            if 0 < sh.get("studio", 0) < fl: sh = {c: fl if c == "studio" else v * (1 - fl) / (1 - sh["studio"]) for c, v in sh.items()}
            for c, v in (s.force if perf == s.fperf else {}).items():  # a share set by hand (train --share lib=.25): the others keep their proportions
                if c in sh and sh[c] < 1: sh = {k: v if k == c else x * (1 - v) / (1 - sh[c]) for k, x in sh.items()}
            s.share[perf] = sh

    def hours(s, inv=False): return sum(it["n"] for it in s.items if it["inv"] == inv) / FPS / 3600

    def table(s):
        t = {}; n = {}
        for it in s.items:
            who = it["nm"].split("~")[0] if it["cat"] in ("studio", "world", "vow") else f"({it['cat']}: all singers)"; k = (who, it["cat"] + (" wet" if it["wet"] else ""), LANGS[it["lang"]]); a = t.setdefault(k, [0, 0., 0, 0, 0.]); h = it["n"] / FPS / 3600
            if it["inv"]: a[3] += 1; a[4] += h
            else: a[0] += 1; a[1] += h; a[2] += it["noteok"]
            n.setdefault(k, set()).add(it["nm"])
        rows = [f"{k[0]:22s} {k[1]:11s} {k[2]}  {v[0]:6d} clips {v[1]:7.2f} h  {v[2]:6d} with usable notes  + {v[3]:6d} invented-person copies {v[4]:6.2f} h  ({len(n[k])} voices)" for k, v in sorted(t.items())]
        sh = lambda perf: ", ".join(f"{c} {v:.0%}" for c, v in s.share[perf].items())
        return "\n".join(rows) + f"\ntotal {s.hours():.2f} h of recordings + {s.hours(True):.2f} h of invented-person copies, {len(s.sid)} voices ({len(s.spk)} with a slot in the table)\nshare of each batch: acoustic {sh(False)} | performance {sh(True)}"


def techvec(t):
    return ((t[:, None].astype("i4") >> np.arange(len(TECH))) & 1).astype("f4")


# ---------------------------------------------------------------- the networks
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(NTH))
def _pinned():
    try: return json.load(open(f"{OWN}/ckpt/use.json"))
    except Exception: return {}


# Where the networks run: the graphics chip, unless OWN_DEVICE says otherwise or ckpt/use.json holds "device" (set with `own.py use device=cpu` while the chip
# is given to other work: every render by anyone then stays on the processor). A training run ignores the pin: it is started only when the chip is its to use.
DEV = os.environ.get("OWN_DEVICE") or (not (os.path.basename(sys.argv[0]) == "own.py" and "train" in sys.argv[1:2]) and _pinned().get("device")) or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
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


FLOWT = .7
class Flow(nn.Module):
    """Rectified flow over a frame sequence: learns the straight path from noise to data, given conditioning."""
    def __init__(s, dim, cd, w, layers, k=31, vd=0):
        super().__init__(); s.w = w; s.i = nn.Linear(dim, w); s.c = nn.Linear(cd, w); s.t = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))
        s.b = nn.ModuleList([Block(w, k, 1, 2, w) for _ in range(layers)]); s.n = nn.LayerNorm(w); s.o = nn.Linear(w, dim)
        s.v = nn.ModuleList([nn.Linear(vd, 2 * w) for _ in range(layers)]) if vd else None  # who is singing, told to every block: a scale and a shift that start at "no change"
        for l in s.v or []: nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)

    def forward(s, x, t, c, v=None):
        c = s.c(c) + s.t(temb(t, s.w))[:, None]; h = s.i(x)
        for i, b in enumerate(s.b):
            h = b(h, c)
            if s.v is not None and v is not None: q = s.v[i](v)[:, None]; h = h * (1 + q[..., :s.w]) + q[..., s.w:]
        return s.o(s.n(h))

    def loss(s, x1, c, w, shallow=False, drop=0., v=None):
        t = torch.rand(len(x1), device=x1.device)
        if drop:  # sometimes sing with no instructions at all: this is what lets `sharp` push the sound away from the average later
            m = torch.rand(len(x1), 1, 1, device=x1.device) > drop; c = c * m; v = v if v is None else v * m[:, 0]
        if shallow: t = torch.where(torch.rand_like(t) < (shallow if shallow is not True else .7), .5 + .5 * t, t)  # most of the practice goes to the half that is used when singing: refining a rough mel
        x0 = torch.randn_like(x1); xt = t[:, None, None] * x1 + (1 - t[:, None, None]) * x0
        e = (s(xt, t, c, v) - (x1 - x0)) ** 2; return ((e * w).sum() if w.dim() == 3 else (e.mean(-1) * w).sum()) / w.sum().clamp_min(1.)  # w per frame, or per frame and band

    @torch.no_grad()
    def sample(s, c, dim, steps=24, x1=None, start=0., gen=None, g=1., v=None, c0=None, gv=1., gto=1., fs=None, gs=None):
        if isinstance(gen, np.ndarray): x = torch.as_tensor(gen[:c.shape[1]], device=c.device)[None].expand(c.shape[0], -1, -1).clone()  # noise made by `anchored`
        elif isinstance(gen, int): x = torch.as_tensor(np.random.default_rng(gen).standard_normal((c.shape[1], dim), dtype="f4"), device=c.device)[None].expand(c.shape[0], -1, -1).clone()  # frame by frame, in order
        else: x = torch.randn(c.shape[0], c.shape[1], dim, device=c.device, generator=gen)
        x0 = x
        if x1 is not None and start > 0: x = start * x1 + (1 - start) * x0
        ts = torch.linspace(start, 1, steps + 1, device=c.device)
        # fs: per frame, the time at which the flow takes over from the smooth picture (depth by sound). Until then a frame is the smooth picture noised to the current time
        hold = (lambda y, t: y) if fs is None or x1 is None else (lambda y, t: torch.where((fs > t)[..., None], t * x1 + (1 - t) * x0, y))
        x = hold(x, ts[0])
        def vel(x, t):  # g: away from "no instructions at all" (sharp); gv: away from the same line with no voice named (likeness; c0 is that line's conditioning)
            tt = t.expand(len(x)); o = s(x, tt, c, v)
            if (g != 1 or gs is not None) and float(t) < gto: u = s(x, tt, torch.zeros_like(c), None if v is None else torch.zeros_like(v)); o = u + (g if gs is None else gs[..., None]) * (o - u)  # gs: the guidance of each frame (guidance by sound)  # gto: guidance only in the first part of the way (the last steps finish the sound unpushed)
            if gv != 1 and c0 is not None: u = s(x, tt, c0, None if v is None else torch.zeros_like(v)); o = u + gv * (o - u)
            return o
        for a, b in zip(ts[:-1], ts[1:]):  # midpoint rule: half as many errors as plain Euler for the same cost x2
            xm = hold(x + (b - a) / 2 * vel(x, a), (a + b) / 2); x = hold(x + (b - a) * vel(xm, (a + b) / 2), b)
        return x


class Acoustic(nn.Module):
    def __init__(s, d=256, w=384, layers=6, nctrl=3, dom=False, drop=0., nspk=NSPK, nph=NPH0, emb=0, shift=False, speed=False, nsrc=3, nacc=0, room=0, film=False, vdrop=0.):
        super().__init__(); s.cfg = dict(d=d, w=w, layers=layers, nctrl=nctrl, dom=dom, drop=drop, nspk=nspk, nph=nph, emb=emb, shift=shift, speed=speed, nsrc=nsrc, nacc=nacc, room=room, film=film, vdrop=vdrop); s._voice = None; s.ph = nn.Embedding(nph, d); s.spk = nn.Embedding(nspk, d); s.f0 = nn.Linear(1, d)
        # new inputs start silent (zero), so a model grown from an older one sings exactly as before on its first step
        if emb: s.se = nn.Sequential(nn.Linear(emb, d), nn.GELU(), nn.Linear(d, d)); nn.init.zeros_(s.se[2].weight); nn.init.zeros_(s.se[2].bias)  # a voice from its speaker embedding: any recording can be a singer
        if shift: s.sh = nn.Linear(1, d, bias=False); nn.init.zeros_(s.sh.weight)  # how far the whole spectrum was moved (octaves): a bigger or smaller body
        if speed: s.sp = nn.Linear(1, d, bias=False); nn.init.zeros_(s.sp.weight)  # how much faster than sung the clip passes (log2)
        if nacc: s.acc = nn.Embedding(nacc, d); nn.init.zeros_(s.acc.weight)  # the accent the words are said in
        if room: s.rm = nn.Linear(room, d, bias=False); nn.init.zeros_(s.rm.weight)  # the room the clip was recorded in: [known, tail, echo, band]; a studio is [1, 0, 0, 0]
        s.tech = nn.Linear(len(TECH), d, bias=False); s.ctrl = nn.Linear(nctrl, d, bias=False); s.pos = nn.Linear(2, d)
        if dom: s.lang = nn.Embedding(len(LANGS), d); s.src = nn.Embedding(nsrc, d); nn.init.zeros_(s.lang.weight); nn.init.zeros_(s.src.weight)
        s.enc = nn.ModuleList([Block(d, 9, dl, 2) for dl in (1, 2, 4, 1, 2, 4)]); s.aux = nn.Linear(d, NMEL); s.flow = Flow(NMEL, d + NMEL, w, layers, vd=d if film else 0)

    def who(s, ids, emb=None, keep=None):
        """The voice vector: the learned table entry of a known singer (unless dropped) plus what the speaker embedding says."""
        e = s.spk(ids) if keep is None else s.spk(ids) * keep[:, None]
        return e + s.se(emb) if s.cfg.get("emb") and emb is not None else e

    def cond(s, ph, f0, spk, tech, ctrl, pos, lang=None, src=None, shift=None, speed=None, acc=None, room=None):
        """spk: ids [B] or ready vectors [B,D] (a mix of singers, or `who`). lang, src: ids [B] (None = English, a real singer). shift [B]: octaves the
        spectrum is moved. speed [B]: log2 of how much faster than sung."""
        e = s.spk(spk) if spk.dtype == torch.long else spk; s._voice = e  # the voice alone, as the flow's blocks are told it
        if s.cfg.get("shift") and shift is not None: e = e + s.sh(shift[:, None])
        if s.cfg.get("speed") and speed is not None: e = e + s.sp(speed[:, None])
        if s.cfg.get("nacc") and acc is not None: e = e + (s.acc(acc) if acc.dtype == torch.long else acc)
        if s.cfg.get("room"): e = e + s.rm(torch.as_tensor(DRY, device=ph.device)[None] if room is None else room)  # no room given = a dry studio
        if s.cfg["dom"]: z = torch.zeros(len(ph), dtype=torch.long, device=ph.device); e = e + s.lang(z if lang is None else lang) + (s.src(z if src is None else src) if src is None or src.dtype == torch.long else src)
        h = s.ph(ph) + s.f0((1127 * torch.log1p(f0 / 700) / 500)[..., None]) + e[:, None] + s.tech(tech) + s.ctrl(ctrl[..., :s.cfg["nctrl"]]) + s.pos(pos)
        for b in s.enc: h = b(h)
        a = s.aux(h); return torch.cat([h, a.detach()], -1), a

    def loss(s, mel, w, *a):
        c, aux = s.cond(*a); x = (mel - MMU) / MSD
        return (((aux - x).abs() * w).sum() if w.dim() == 3 else ((aux - x).abs().mean(-1) * w).sum()) / w.sum().clamp_min(1.), s.flow.loss(x, c, w, FLOWT, s.cfg["drop"], s._voice if s.cfg.get("film") else None)

    @torch.no_grad()
    def sing(s, *a, steps=24, start=.5, gen=None, aux_only=False, g=1., gv=1., gto=1., fs=None, gs=None):
        c, aux = s.cond(*a); v = s._voice if s.cfg.get("film") else None; c0 = None
        if gv != 1 and s.cfg.get("vdrop"):  # likeness: the same line with no voice named is the answer to push away from, in the smooth picture and in the flow
            a0 = list(a); a0[2] = torch.zeros_like(s._voice); c0, aux0 = s.cond(*a0); aux = aux0 + gv * (aux - aux0)
        if aux_only: return aux * MSD + MMU
        return s.flow.sample(c, NMEL, steps, aux, start, gen, g if s.cfg["drop"] else 1., v, c0, gv, gto, fs, gs if s.cfg["drop"] else None) * MSD + MMU


PSC = 2.  # pitch is trained as semitones away from the written note, / PSC
class Pitcher(nn.Module):
    """The performance: how the pitch moves around the written notes, and how loudness, breath and tension move with it, drawn together so a held note lives as one gesture."""
    def __init__(s, d=192, w=256, layers=6, dom=False, nspk=NSPK, nph=NPH0, emb=0, nsrc=3):
        super().__init__(); s.cfg = dict(d=d, w=w, layers=layers, dom=dom, nspk=nspk, nph=nph, emb=emb, nsrc=nsrc); s.ph = nn.Embedding(nph, d)
        if emb: s.se = nn.Sequential(nn.Linear(emb, d), nn.GELU(), nn.Linear(d, d)); nn.init.zeros_(s.se[2].weight); nn.init.zeros_(s.se[2].bias)
        s.who = lambda ids, e=None, keep=None: (s.spk(ids) if keep is None else s.spk(ids) * keep[:, None]) + (s.se(e) if emb and e is not None else 0); s.spk = nn.Embedding(nspk, d); s.src = nn.Embedding(nsrc, d) if dom else None; s.num = nn.Linear(8, d); s.tech = nn.Linear(len(TECH), d, bias=False)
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


# What a batch is made of. category: (share of every batch once there is enough of it, hours that count as enough). Below "enough" the share shrinks in
# proportion, so a few minutes of house are not repeated until they are memorised. Studio singers get what is left: they keep words and notes right.
# lib = vocals from the listener's own house records, house = other house vocals, song = other sung music, teach = teacher clips (acoustic only).
TONE = float(os.environ.get("OWN_TONE", 0))  # share of a batch for tone-only lines (house clips teaching only their singer's slot). Off unless asked: a second pass with a changing number of lines made the chip's memory grow from 3.9 to 6.4 GB and steps slower, and its worth is unproven
SHARE = dict(ac=dict(tone=(TONE, .3), lib=(.35, 1.), house=(.2, 2.), song=(.1, 3.), teach=(.15, 1.5), world=(.4, 4.), vow=(.12, 1.), spoken=(.1, 2.)), pi=dict(lib=(.5, .5), house=(.3, 1.), song=(.05, 3.), world=(.35, 4.)))
FLOOR = (.15, .1)  # the English studio singers keep words and notes right: never less than this share of a batch (acoustic, performance), however much else arrives
STRONG = sum(1 << TECH.index(t) for t in ("vibrato", "glissando", "fry", "trill"))  # techniques that move the voice: a clip sung with one always says so
INVENT = .35  # of the lines drawn from a category, this share comes from its invented people
ALT = .3      # and this share of all lines is the clip's second analysis (another key and speed, told to the model)
FAST = float(os.environ.get("OWN_FAST", .15))  # and this share of the lines is drawn as a fast line (quick): where runs of short syllables are learned
CW = 2.5      # a consonant frame counts this much against a vowel frame: vowels are long and easy, the words are in the consonants
def pick(D, rng, perf=False):
    """Which recording the next line of a lesson comes from."""
    r = rng.random(); c = None
    for k, v in D.share[perf].items():
        c = k
        if r < v: break
        r -= v
    if (perf, c, False) not in D.pool and (perf, c, True) not in D.pool: c = next(k[1] for k in D.pool if k[0] == perf)
    inv = (perf, c, True) in D.pool and ((perf, c, False) not in D.pool or rng.random() < D.invp.get((perf, c), INVENT))
    cum, lists = D.draw[(perf, c, inv)]; L = lists[min(len(lists) - 1, int(np.searchsorted(cum, rng.random() * cum[-1])))]; return D.items[L[rng.integers(len(L))]]


AHEAD = ("house", "runs"); AHEADX = float(os.environ.get("OWN_AHEAD", 2.))  # teacher.kind in the sidecar; how many times as often such a group is drawn
GAPS = np.zeros(256, bool); GAPS[[PID["SP"], PID["AP"]]] = True  # the two labels that are not singing: silence and breath
QB = .1  # how much a consonant shrinks when its vowel does: real consonants beside vowels over 400 ms are 116 ms, beside vowels under 90 ms 58 to 104 (fast_check.py)
def quick(it, rng, f=None, mode=None):
    """A clip as a fast line, the way people sing fast: frame numbers to take from its analysis, the place-in-phoneme numbers that go with them, and
    the speed to tell the model (0). The vowels give way: each keeps its first and last frames, where the mouth moves, and loses its held middle (2 to 5
    times shorter for the whole line, never under 46 ms); consonants keep nearly all of their length (they shrink with the power QB, as the real ones do
    beside short vowels, and keep both ends); the release of a stop is never touched; rests shrink with the vowels, breaths stay. The last vowel of a
    phrase stays long half the time, as the held last word of a house line does. Every frame is a real frame of the recording at the pitch it was sung.
    mode 'uniform' is the earlier way, kept for comparison: every frame 1.4 to 2.2 times further apart, consonants and all, told to the model as speed."""
    ph = it["ph"]; n = it["n"]; P = np.asarray(it["pos"][:n], "f4")
    if (mode or os.environ.get("OWN_FASTMODE", "cut")) == "uniform":
        sp = float(2 ** rng.uniform(.45, 1.15)); ix = np.clip(np.round(np.arange(int(n / sp)) * sp).astype(int), 0, n - 1); P = P[ix].copy(); P[:, 1] -= math.log(sp) / 4; return ix, P, math.log2(sp)
    b = np.flatnonzero(np.r_[True, (ph[1:n] != ph[:n - 1]) | (P[1:, 0] <= P[:-1, 0]), True]); f = float(2 ** rng.uniform(1., 2.4)) if f is None else f; K = len(b) - 1; h0 = ph[b[:-1]]
    last = np.zeros(K, bool); open_ = True
    for k in range(K - 1, -1, -1):
        if GAPS[h0[k]]: open_ = True
        elif ISV[h0[k]] and open_: last[k] = rng.random() < .5; open_ = False
    ix = []; pos = []
    for k in range(K):
        a, z = int(b[k]), int(b[k + 1]); L = z - a; p = h0[k]
        if p == PID["AP"] or p >= REL0 or last[k]: t = L
        elif p == PID["SP"]: t = max(min(L, 8), int(round(L / f)))
        elif ISV[p]: t = max(min(L, 4), int(round(L / f)))
        else: t = max(min(L, 2 if RELOF[p] != p else 3), int(round(L * f ** -QB)))
        h = (t + 1) // 2; ix.append(np.r_[a:a + h, z - (t - h):z]); q = np.zeros((t, 2), "f4"); q[:, 0] = (np.arange(t) + .5) / t; q[:, 1] = math.log(t) / 4; pos.append(q)
    return np.concatenate(ix), np.concatenate(pos), 0.
def batch_ac(D, B, T, rng):
    X = dict(mel=np.zeros((B, T, NMEL), "f4"), w=np.zeros((B, T, NMEL) if D.room else (B, T), "f4"), ph=np.zeros((B, T), "i8"), f0=np.full((B, T), 220., "f4"), spk=np.zeros(B, "i8"), tech=np.zeros((B, T, len(TECH)), "f4"), ctrl=np.zeros((B, T, 4), "f4"),
             room=np.tile(DRY, (B, 1)), tone=np.zeros(B, bool), pos=np.zeros((B, T, 2), "f4"), lang=np.zeros(B, "i8"), src=np.zeros(B, "i8"), acc=np.zeros(B, "i8"), emb=np.zeros((B, 192), "f4"), keep=np.ones(B, "f4"), shift=np.zeros(B, "f4"), speed=np.zeros(B, "f4"))
    for b in range(B):
        it = pick(D, rng); n = it["n"]; key = 0.; sp = 1.; m = None; rv = it.get("room")
        r = rng.random() if D.shift and rv is None else 9.; q = quick(it, rng) if r < FAST and it["fast"] else None
        if q is None and FAST <= r < FAST + ALT and it["alt"]:
            try: m = np.load(it["f"][:-4] + ".alt.npy", mmap_mode="r"); key, sp = altp(it["f"])
            except Exception: m = None
        if m is None:
            m = zmel(it["f"])
            if D.room and rv is None and q is None and rng.random() < ROOMS:  # a studio singer in an artificial room, measured as a real one is
                p = roomp(rng); g0 = GAPS[it["ph"]]; m0 = np.asarray(m[:n], "f4"); m = roomify(m0, p); rv = roomvec(roomtail(m0, m, g0, it["ph"] == PID["SP"], p), bool(p["echo"]))
        if q is not None:  # a fast line: frames picked from the ordinary analysis
            n2 = len(q[0]); a = rng.integers(0, max(1, n2 - T + 1)); L = min(n2, a + T) - a; ix = np.minimum(q[0][a:a + L], len(m) - 1); ph = it["ph"][ix]; X["mel"][b, :L] = m[ix]
        else: n2 = min(len(m), int(n / sp)); a = rng.integers(0, max(1, n2 - T + 1)); L = min(n2, a + T) - a; ix = np.clip(np.round(np.arange(a, a + L) * sp).astype(int), 0, n - 1); ph = it["ph"][ix]; X["mel"][b, :L] = m[a:a + L]
        w = np.where(ph >= REL0, RW, np.where(ISC[ph], CW, 1.)); X["ph"][b, :L] = ph
        if it.get("nofin") is not None: w = np.where(it["nofin"][ix], 0., w)  # a teacher's word-final stops: no lesson
        if not D.room: X["w"][b, :L] = w
        elif it.get("room") is None: X["w"][b, :L] = w[:, None]; X["room"][b] = DRY if rv is None else rv if rng.random() > .1 else 0.
        else:  # a wet clip is trusted where the voice is: not between its phrases (ring and leftover band), and less in the bands where those sit
            if it["tone"]: w = np.where(it["uv"][ix], 0., 1.); X["tone"][b] = True  # labels unsure: only frames with a sung pitch count, whatever they are labelled, and the line teaches this singer's slot alone (see train)
            else: g0 = GAPS[ph]; w = np.where(g0, np.where(np.convolve(~g0, np.ones(9), "same") > 0, .3, 0.), w)
            X["w"][b, :L] = w[:, None] * np.clip((X["mel"][b, :L] - it["floor"][None] - .7) / 1.4, 0., 1.); X["room"][b] = rv if it["tone"] or rng.random() > .1 else 0.
        X["f0"][b, :L] = it["f0"][ix] * 2 ** (key / 12); X["pos"][b, :L] = it["pos"][ix] if q is None else q[1][a:a + L]; X["pos"][b, :L, 1] -= math.log(sp) / 4
        X["lang"][b] = it["lang"]; X["src"][b] = it["src"]; X["acc"][b] = it["acc"] if rng.random() > .15 else 0; X["shift"][b] = key / 12; X["speed"][b] = math.log2(sp) if q is None else q[2]
        X["ctrl"][b, :L] = it["ctrl"][ix] * (rng.random(4) > .15) * (rng.random() > .4)  # often no expression is given at all, so "all zeros" sings naturally
        if rng.random() > .15 or (it["tech"][ix] & STRONG).any(): X["tech"][b, :L] = techvec(it["tech"][ix])  # the flag is dropped now and then so that no flag sings plainly: never from a clip with vibrato, trill, fry or a slide in it
        # who is singing: the singer's slot in the table (half the time, when they have one) plus what the speaker embedding says (this clip's own
        # reading of the voice, or the singer's average), so a voice can later be given by name, by a mix, or by any recording
        slot = D.spk.get(it["nm"]); has = bool(np.any(it["emb"])); X["spk"][b] = slot or 0
        if has: X["emb"][b] = it["emb"] if rng.random() < .5 or it["nm"] not in D.semb else D.semb[it["nm"]]
        X["keep"][b] = 0. if slot is None else 1. if not has or not D.emb or it["tone"] else float(rng.random() < .5)
    return {k: torch.as_tensor(v, device=DEV) for k, v in X.items()}


def batch_pi(D, B, T, rng):
    X = dict(y=np.zeros((B, T, 4), "f4"), w=np.zeros((B, T), "f4"), ph=np.zeros((B, T), "i8"), num=np.zeros((B, T, 8), "f4"), spk=np.zeros(B, "i8"), tech=np.zeros((B, T, len(TECH)), "f4"), src=np.zeros(B, "i8"),
             emb=np.zeros((B, 192), "f4"), keep=np.ones(B, "f4"))
    for b in range(B):
        it = pick(D, rng, True); n = it["n"]; a = rng.integers(0, max(1, n - T + 1)); z = min(n, a + T); L = z - a; lo = max(0, a - 350); hi = min(n, z + 350)  # four seconds either side: all a note needs to know about its neighbours
        num, nf = notefeat(it["note"][lo:hi].astype("f4")); num = num[a - lo:z - lo]; nf = nf[a - lo:z - lo]; num[:, 7] = it["vib"][a:z] + 1 if rng.random() > .3 else 0  # 0 = no vibrato wish given; otherwise depth in semitones + 1
        if rng.random() < .5: num[:, 0] += rng.integers(-2, 3) / 12  # the same performance a little higher or lower: a singer's habits reach past the keys they recorded in
        st = 69 + 12 * np.log2(it["f0"][a:z] / 440); X["num"][b, :L] = num; X["y"][b, :L, 0] = np.clip(st - nf, -12, 12) / PSC; X["y"][b, :L, 1:] = it["ctrl"][a:z, :3]; X["w"][b, :L] = np.where((it["note"][a:z] > 0) & ~it["uv"][a:z], 1., .05)
        X["ph"][b, :L] = it["ph"][a:z]; X["src"][b] = it["src"]
        if rng.random() > .15 or (it["tech"][a:z] & STRONG).any(): X["tech"][b, :L] = techvec(it["tech"][a:z])
        slot = D.spk.get(it["nm"]); has = bool(np.any(it["emb"])); X["spk"][b] = slot or 0
        if has: X["emb"][b] = it["emb"] if rng.random() < .5 or it["nm"] not in D.semb else D.semb[it["nm"]]
        X["keep"][b] = 0. if slot is None else 1. if not has or not D.emb else float(rng.random() < .5)
    return {k: torch.as_tensor(v, device=DEV) for k, v in X.items()}


def grow(old, M):
    """Start a larger model from a smaller one: everything both have is copied (tables keep their rows), every new part starts silent, so it sings exactly
    as the old one did on its first step and only then begins to use what is new."""
    out = []
    for sd0 in (old["model"], old["ema"]):
        sd = {k: v.detach().clone() for k, v in M.state_dict().items()}
        for k, v in sd0.items():
            if k not in sd: continue
            if sd[k].shape == v.shape: sd[k] = v.clone().to(sd[k].device)
            elif sd[k].dim() == v.dim() and all(x >= y for x, y in zip(sd[k].shape, v.shape)): sd[k][tuple(slice(0, y) for y in v.shape)] = v.to(sd[k].device)
        if "ph.weight" in sd0 and sd0["ph.weight"].shape[0] <= REL0 < sd["ph.weight"].shape[0]:  # a release starts as the stop it belongs to, so nothing changes until it has been learned
            for j, q in enumerate(RELS): sd["ph.weight"][REL0 + j] = sd["ph.weight"][PID[q]]
        out.append(sd)
    return out


# what a new model is built as (a checkpoint keeps its own shape unless it is trained on with --grow)
NEW = dict(d=256, w=512, layers=9, nctrl=4, dom=True, drop=.1, nspk=1024, nph=NPH, emb=192, shift=True, speed=True, nsrc=len(SRCS), nacc=NACC, room=NROOM, film=True, vdrop=.12)
FLOWT = float(os.environ.get("OWN_FLOWT", .7))  # the share of the flow's practice that goes to the last half of its path (the half a render at depth .5 or less uses); the rest is spread over the whole path
PNEW = dict(dom=True, nspk=1024, nph=NPH, emb=192, nsrc=len(SRCS))
def train(which="acoustic", steps=20000, B=16, T=256, lr=4e-4, only=None, name=None, frm=None, grow_=False, force=None):
    os.makedirs(CK, exist_ok=True); os.makedirs(f"{OWN}/logs", exist_ok=True); os.makedirs(f"{OWN}/renders", exist_ok=True)
    name = name or which; new = NEW if which == "acoustic" else PNEW; ck = load_ck(name); old = None
    if ck and grow_ and any(ck["cfg"].get(k) != v for k, v in new.items()):
        import shutil
        shutil.copy(f"{CK}/{name}.pt", f"{CK}/{name}-before-grow-{ck['step']}.pt"); old, ck = ck, None
    elif not ck and (frm or name != which): old = load_ck(frm or which)
    base = ck or old; cfg = ck["cfg"] if ck else new if (grow_ or not old) else old["cfg"]
    D = Data(); D.nspk = cfg.get("nspk", NSPK); D.nph = cfg.get("nph", NPH0); D.emb = bool(cfg.get("emb")); D.nsrc = cfg.get("nsrc", 3); D.shift = bool(cfg.get("shift")); D.only = only; D.room = bool(cfg.get("room")) and which == "acoustic"; D.force = force or {}; D.fperf = which != "acoustic"; D.scan(dict(base["spk"]) if base else None)
    if not D.items: raise ValueError("no analysed recordings yet: own.py prep")
    M = (Acoustic if which == "acoustic" else Pitcher)(**cfg).to(DEV); opt = torch.optim.AdamW(M.parameters(), lr=lr, betas=(.9, .98), weight_decay=.01); step = 0
    if ck: M.load_state_dict(ck["model"]); step = ck["step"]; ema = {k: v.to(DEV) for k, v in ck["ema"].items()}; opt.load_state_dict(ck["opt"])
    elif old: sd, ema = grow(old, M); M.load_state_dict(sd); ema = {k: v.to(DEV) for k, v in ema.items()}; step = old["step"]
    else: ema = {k: v.detach().clone() for k, v in M.state_dict().items()}
    def hush(names):  # a house singer's slot starts at zero: the voice is then what the speaker embedding says, and the slot learns what that misses
        ix = [D.spk[nm] for nm in names if nm in D.spk and D.kind.get(nm, ("",))[0] in ("lib", "house")]
        if ix and which == "acoustic":
            with torch.no_grad(): M.spk.weight[ix] = 0.; ema["spk.weight"][ix] = 0.
    hush(set(D.spk) - set(base["spk"] if base else ()))
    perf = which != "acoustic"; rng = np.random.default_rng(step + 1); log = open(f"{OWN}/logs/train-{name}.log", "a"); t0 = time.time(); step0 = step; end = step + steps; run = []; last = np.zeros(2); told = D.hours() + D.hours(True)
    def say(m): print(m, flush=True); log.write(m + "\n"); log.flush()
    def sh():
        ni = len({it["nm"] for it in D.items if it["inv"]}); has = sum(v * D.invp.get((perf, c), 0) for c, v in D.share[perf].items()); t = ", ".join(f"{c} {v:.0%}" for c, v in D.share[perf].items())
        t += f"; invented people: {ni} voices, {D.hours(True):.1f} h, {has:.0%} of the lines" if ni and D.emb and not perf else "; invented people: none in this model's lessons"
        t += f"; {len({it['nm'] for it in D.items})} voices, drawn singer first (a singer's chance is the square root of their hours)"
        t += f"; a second analysis (other key or speed, same singer) in {ALT:.0%} of the lines, a fast line ({'every frame 1.4 to 2.2 times further apart' if os.environ.get('OWN_FASTMODE') == 'uniform' else 'vowels cut 2 to 5 times shorter, consonants kept'}) in {FAST * np.mean([it['fast'] for it in D.items]):.0%}" if D.shift and not perf else ""
        try: open(f"{OWN}/logs/batch-{name}.txt", "w").write(t)
        except OSError: pass
        return t
    how = "continued" if ck else f"grown from {'the model at' if grow_ else (frm or which) + ' at'} step {step}" if old else "new"
    say(f"# {time.strftime('%F %T')} {which} ({name}, {how}): from step {step} to {end}, {len(D.items)} clips, {D.hours():.2f} h + {D.hours(True):.2f} h invented, {len(D.sid)} voices, {sum(p.numel() for p in M.parameters()) / 1e6:.1f}M weights, {DEV}; batch: {sh()}")
    logline("training", f"{'Acoustic' if not perf else 'Performance'} model `{name}` {how}: steps {step:,} to {end:,}, {sum(p.numel() for p in M.parameters()) / 1e6:.2f} million weights, batch {B} windows of {T} frames, rate {lr:g}{', only ' + only + ' clips' if only else ''}. "
            f"Training set: {D.hours():.1f} hours of recordings + {D.hours(True):.1f} hours of invented-person copies, {len(D.items):,} clips, {len(D.sid)} voices. Share of each batch: {sh()}.")
    def save():
        torch.save(dict(cfg=M.cfg, model=M.state_dict(), ema=ema, opt=opt.state_dict(), step=step, spk=D.spk, durs=D.durs, durfit=DURFIT, rel=D.rel, hours=D.hours(), tech=TECH, ph=PH, semb=D.semb, rng=D.rng), f"{CK}/{name}.tmp"); os.replace(f"{CK}/{name}.tmp", f"{CK}/{name}.pt")
    while step < end:
        for g in opt.param_groups: g["lr"] = lr * min(1, (step - step0 + 1) / 300) * (.5 ** (step / 60000))
        if not perf:
            X = batch_ac(D, B, T, rng); tm = X.pop("tone"); tone = bool(tm.any()) and not bool(tm.all())
            def L(ix=None):
                Z = X if ix is None else {k: v[ix] for k, v in X.items()}; e = M.who(Z["spk"], Z["emb"], Z["keep"]) if cfg.get("emb") else Z["spk"]
                if cfg.get("vdrop") and cfg.get("emb") and ix is not tm: e = e * (torch.rand(len(e), 1, device=e.device) > cfg["vdrop"])  # the voice alone left out now and then: what `likeness` pushes away from
                return M.loss(Z["mel"], Z["w"], Z["ph"], Z["f0"], e, Z["tech"], Z["ctrl"], Z["pos"], Z["lang"], Z["src"], Z["shift"], Z["speed"], Z["acc"], Z["room"] if D.room else None)
            la, lf = L(~tm if tone else None); loss = la + lf; run.append((la.item(), lf.item()))
        else:
            X = batch_pi(D, B, T, rng); e = M.who(X["spk"], X["emb"], X["keep"]) if cfg.get("emb") else X["spk"]; c = M.cond(X["ph"], X["num"], e, X["tech"], X["src"]); loss = M.flow.loss(X["y"], c, X["w"]); run.append((loss.item(), 0.))
        opt.zero_grad(set_to_none=True); loss.backward()
        if not perf and tone:  # lines with unsure labels: their gradient goes to their singers' slots in the table and nowhere else, so they can teach a tone and cannot teach a wrong sound
            ta, tf = L(tm); g, = torch.autograd.grad((ta + tf) * float(tm.float().mean()), [M.spk.weight]); M.spk.weight.grad = g if M.spk.weight.grad is None else M.spk.weight.grad + g
        nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); step += 1
        with torch.no_grad():
            dk = .999 if old else min(.999, (1 + step) / (10 + step))  # a grown model keeps the long average it inherited
            for k, v in M.state_dict().items():
                if v.dtype.is_floating_point: ema[k].mul_(dk).add_(v.detach(), alpha=1 - dk)
                else: ema[k].copy_(v)
        if step % 100 == 0:
            r = np.mean(run, 0); run = []; say(f"{step} loss {r[0]:.4f} {r[1]:.4f}  {(time.time() - t0) / 100:.3f} s/step  {D.hours() + D.hours(True):.2f} h"); t0 = time.time(); last = r
        if step % 1000 == 0 or step == end:
            save(); had = set(D.spk)
            if D.scan():  # recordings analysed since we started join the training set at once
                hush(set(D.spk) - had)
                say(f"# now {len(D.items)} clips, {D.hours():.2f} h + {D.hours(True):.2f} h invented, {len(D.sid)} voices; batch: {sh()}; teacher lines drawn ahead: {getattr(D, 'ahead', 0)} clips, {getattr(D, 'aheadshare', 0.):.0%} of the teacher shelf"); now = D.hours() + D.hours(True)
                if now > told * 1.05 + .2: told = now; logline("data", f"Training set of `{name}` grew to {D.hours():.1f} hours of recordings + {D.hours(True):.1f} hours of invented-person copies ({len(D.items):,} clips, {len(D.sid)} voices) at step {step:,}. Share of each batch: {sh()}.")
            if step % 5000 == 0 or step == end:
                logline("training", f"`{name}` at step {step:,}: loss {last[0]:.3f}" + (f" (smooth picture), {last[1]:.3f} (flow)" if not perf else "") + f"; checkpoint kept as models/own/ckpt/{name}-{step}.pt.")
                try:
                    import shutil, subprocess
                    if os.environ.get("OWN_NOLOG"): raise OSError("a test run keeps no numbered copy and sings no snapshot")
                    shutil.copy(f"{CK}/{name}.pt", f"{CK}/{name}-{step}.pt")
                    subprocess.Popen(["nice", "-n", "10", PY, os.path.abspath(__file__), "snap", "auto"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, **{f"OWN_{which.upper()}": name}))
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
        pv = syl[i - 1] if i and abs(syl[i - 1]["t"] + syl[i - 1]["d"] - y["t"]) < .02 else None  # consonants before a vowel are sung in the time of the syllable before: a long note after a short one must not take the short one's vowel
        on = [cd(c, "on", min(y["d"], pv["d"]) if pv else y["d"]) for c in y["on"]]; co = [max(.05, cd(c, "co", y["d"] if nx else max(y["d"], 1.))) for c in y["co"]]
        nxo = sum(cd(c, "on", min(nx["d"], y["d"])) for c in nx["on"]) if nx else 0
        if not nx and co and y["co"][-1] in STOPS:  # a stop that ends a phrase is longer than elsewhere: 105 ms in the studio singers (40 to 190), 128 ms in the teacher voices (T 110, K 134, P 151, against 70 to 104 elsewhere); fed 81 ms it was released 1 time in 16, fed 130 ms 5 times in 6
            co[-1] = min(.22, co[-1] * float(os.environ.get("OWN_FINLEN", FINLEN if y["co"][-1] in "PTK" else 1 + (FINLEN - 1) / 2)))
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
    ph = np.zeros(n, "i8"); idx = np.zeros(n, "i2"); note = np.zeros(n, "f4"); vel = np.zeros(n, "f4"); k = 0; wc = np.zeros((n, 4), "f4"); vibm = np.ones(n, "f4"); wtech = np.zeros((n, len(TECH)), "f4"); fin = np.zeros(n, "f4")
    relk = np.zeros(n, "i1"); rel = _rel(); seenv = set()
    wend = set(); c = 0  # syllables that end a word
    for i, y in enumerate(syl):
        c += 1
        if c >= y.get("word", "").count("/") + 1 or i + 1 == len(syl) or syl[i + 1].get("word") != y.get("word"): wend.add(i); c = 0
    for q, (a, z, p, i, m) in enumerate(seq):
        A, Z = fr(a), fr(z); ph[A:Z] = PID[p]; idx[A:Z] = k; k += 1
        if i in wend and p in CONS and q + 1 < len(seq) and seq[q + 1][3] != i: fin[A:Z] = 1. if seq[q + 1][2] in ("SP", "AP") else .5  # the last consonant of a word: before a rest, or before the next word
        if p in VOWS: seenv.add(i)
        if p in RELS and Z - A >= 3:  # the last frames of a stop are its release: 1 before a vowel, 2 before a rest, 3 before another sound where people usually release it, 4 where they usually do not
            kind = "on" if i not in seenv else "fin" if q + 1 >= len(seq) or seq[q + 1][2] in ("SP", "AP") else "co"; sh_, rl, _ = rel.get(f"{p}:{kind}", (1., .5, 0))
            relk[Z - int(np.clip(round(rl * (Z - A)), 2, Z - A - 1)):Z] = 1 if kind == "on" else 2 if kind == "fin" else 3 if sh_ >= .4 else 4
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
    return dict(ph=ph, pos=pos, note=note, vel=vel, lead=lead, n=n, seq=seq, wc=wc, vibm=box(vibm, 9), wtech=wtech, fin=fin, relk=relk, idx=idx)


# ---------------------------------------------------------------- voices
VKEYS = dict(mix="", pitch="", breath=0., tension=0., energy=0., vibrato=1., tech="", oct=0., steps=24., depth=.3, life=1., clarity=0., sharp=1., tune=.7, style="", like="", ref="", size=0., ending=0., accent="", temp=.6, room=0., apart=0., likeness=1., lang="", even=0., sharpto=1., ends=0., cdepth=0., endlift=0., closure=0.)
# Settings are the ones measured to keep the words (models/own/src/range_test.py, 12-28): belt was tension 1.5, energy 1.5, tech mix, which an accented word
# pushed past where words survive (0 to 10% heard); wisp was breath 1.5, tension -1 (78%; now 96% at the same darkness of tone).
BUILTIN = dict(  # the names vocal.py scores already use, sung by learned singers; replaced by better ones as more singers are trained
    ana="mix=EN-Alto-1:1", leo="mix=EN-Tenor-1|IT-Bass-2|DE-Tenor-1|ES-Bass-1|EN-Alto-1:1", wisp="mix=EN-Alto-2:1 breath=1 tension=-.5 tech=breathy", nox="mix=IT-Bass-1|ES-Bass-1|EN-Tenor-1|EN-Alto-1:1 tension=-1 energy=-.5", belt="mix=EN-Alto-2:1 tension=1 energy=1 tech=belt",
    alto1="mix=EN-Alto-1:1", alto2="mix=EN-Alto-2:1", tenor="mix=EN-Tenor-1|DE-Tenor-1|EN-Alto-1:1", duo="mix=EN-Alto-1:.5,EN-Alto-2:.5",
    husky="mix=EN-Alto-1:.7,EN-Tenor-1|DE-Tenor-1|EN-Alto-2:.3 breath=1.2 tension=-.5", bright="mix=EN-Tenor-1|DE-Tenor-1|EN-Alto-2:1 tension=1.5 energy=.8", soft="mix=EN-Alto-2:1 breath=2 energy=-1 tension=-1 tech=breathy+falsetto",
)


def parse_voice(text, own=None):
    d = dict(a.split("=", 1) for a in text.split()); bad = set(d) - set(VKEYS)
    if bad: raise ValueError(f"a voice has: {', '.join(VKEYS)} (not {', '.join(bad)})")
    base = dict(VKEYS)
    if not os.environ.get("OWN_ACOUSTIC") or os.environ.get("OWN_PINSET"): base.update({k: v for k, v in _use().get("set", {}).items() if k in VKEYS})  # render settings measured best for the pinned pair (own.py use ... depth=.7); a checkpoint named outright sings with the plain defaults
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
    if name.endswith((".wav", ".flac", ".aiff", ".mp3")) or os.path.exists(f"{ROOT}/cast/{name}/ref.wav"): return parse_voice(f"ref={name}")  # any recording is a voice
    ck = _models().get("acoustic")
    if ck and name in ck["spk"]: return parse_voice(f"mix={name}:1")
    raise ValueError(f"no voice '{name}'. Voices: {', '.join([*V, *(own or {})])}; or any singer: {', '.join(ck['spk']) if ck else 'none trained yet'}")


def _use():
    """Which checkpoints a render sings with when none is named: the pair pinned in ckpt/use.json (the last ones measured, while a new version is still
    learning its new singers), else the newest. `own.py use` shows and sets it; OWN_ACOUSTIC / OWN_PITCH still name one outright."""
    try: return json.load(open(f"{CK}/use.json"))
    except Exception: return {}


_M = {}
def _models():
    if not _M:
        for nm, cls in (("acoustic", Acoustic), ("pitch", Pitcher)):
            ck = load_ck(os.environ.get(f"OWN_{nm.upper()}") or _use().get(nm) or nm) or load_ck(nm)
            if ck: m = cls(**ck.get("cfg", {})); m.load_state_dict(ck["ema"]); ck["net"] = m.eval().to(DEV); _M[nm] = ck
        _M["_"] = 1
    return _M


VOWID = {PID[p] for p in VOWS}; VOWL = sorted(VOWID)
STOPS = set("P B T D K G".split()); FINLEN = 1.6
def _rel(): return (_models().get("acoustic") or {}).get("rel") or {}
# An accent by rule, until that accent has been learned from people who sing or talk that way: the English words are said through the sound inventory of
# another language, in the tokens the model learned from that language's own singers (every sound is one such a singer really sang; only the choice of
# sounds is by rule, and no sound is bent). The amount is how far it goes: each rule has the amount from which it applies, strongest markers first.
ACCENT_RULES = dict(spanish=dict(
    lang="es", tap="ɾ", trill="r", gate=dict(vowels=.15, tap=.3, trill=.9),
    # the five vowels; a pair is two Spanish vowels (the second one a short glide at the end of the syllable)
    vow=dict(IY="IY", IH="IY", EH="e", AE="AA", AA="AA", AO="o", OW="o", UH="UW", UW="UW", EY=("e", "IY"), AY=("AA", "IY"), AW=("AA", "UW"), OY=("o", "IY")),
    # AH has no Spanish vowel: it is said as the word is spelled ("the" -> de, "from" -> from, "tonight" -> tonait, "but" -> bat)
    letters=dict(a="AA", e="e", i="IY", o="o", u="AA", y="IY"),
    # (from which amount, English sound, Spanish token). DH and V stay between vowels: they are the tokens the Spanish singers' soft d and b were written with.
    con=[(.3, "R", "ɾ"), (.4, "TH", "T"), (.4, "DH", "D"), (.5, "Z", "S"), (.6, "V", "B"), (.7, "NG", "N"), (.8, "SH", "CH"), (.8, "ZH", "Y")]))


def accent_rule(V, net=None):
    """(rules, amount) when the voice asks for an accent that is made by rule: one the model has a table for and has not learned from labelled people."""
    nm, _, k = V.get("accent", "").partition(":"); nm = ACCENT_AKA.get(nm, nm)
    if nm not in ACCENT_RULES: return None, 0.
    acc = getattr(net, "acc", None) if net is not None else None
    if acc is not None and nm in ACCENTS and float(acc.weight[ACCENTS.index(nm)].abs().max()) > 0: return None, 0.  # learned from people: the learned input is used instead
    return ACCENT_RULES[nm], float(k or 1)


def accented(tl, syl, R, amount):
    """The sound under each frame after the accent's rules: the timeline is laid out for the English sounds (lengths, notes, releases stay as they are), and
    the tokens the acoustic model is told are swapped frame for frame. A vowel said as two (AY -> a i, ER -> e and the tap) gives the end of its last note to the second."""
    import re
    ph = tl["ph"].copy(); n = tl["n"]; fr = lambda t: int(np.clip(round((t + tl["lead"]) * FPS), 0, n)); seq = tl["seq"]; G = R["gate"]
    spell = {}; k = 0  # the vowel letters of the word each syllable belongs to, for AH
    for i, y in enumerate(syl):
        w = re.sub(r"[^a-z/]", "", y.get("word", "").lower()); ns = w.count("/") + 1; k = k + 1 if i and syl[i - 1].get("word") == y.get("word") and k + 1 < ns else 0
        g = re.findall(r"[aeiouy]+", w.replace("/", "")); g = g[:-1] if len(g) == ns + 1 and w.endswith("e") else g
        spell[i] = R["letters"].get(g[k][0], "AA") if len(g) == ns else "AA"
    isv = lambda q: 0 <= q < len(seq) and seq[q][2] in VOWS
    first = set(); seen = set()  # the first sound of each word
    for q, e in enumerate(seq):
        i = e[3]
        if i >= 0 and i not in seen:
            seen.add(i)
            if i == 0 or syl[i - 1].get("word") != syl[i].get("word") or syl[i].get("word", "").count("/") == 0: first.add(q)
    for q, (a, z, p, i, m) in enumerate(seq):
        A, Z = fr(a), fr(z)
        if i < 0 or Z <= A: continue
        if p in VOWS:
            t = spell.get(i, "AA") if p == "AH" else (("e", R["tap"]) if amount >= G["tap"] else None) if p == "ER" else R["vow"].get(p)
            if t is None or amount < G["vowels"]: continue
            if isinstance(t, str): ph[A:Z] = PID[t]; continue
            ph[A:Z] = PID[t[0]]
            if q + 1 < len(seq) and seq[q + 1][3] == i and seq[q + 1][2] == p: continue  # more notes on this syllable follow: the second sound comes at the end of the last
            g = min(7, int(.4 * (Z - A))) if t[1] == R["tap"] else min(int(round(.35 * (Z - A))), int(.13 * FPS))
            if g >= 2: ph[Z - g:Z] = PID[t[1]]
        else:
            for th, src, dst in R["con"]:
                if p != src or amount < th: continue
                if src in ("DH", "V") and isv(q - 1) and isv(q + 1): continue
                if src == "R" and q in first and amount >= G["trill"]: dst = R["trill"]
                ph[A:Z] = PID[dst]
    return ph


def sounds(tl, V, ck):
    """The phoneme under each frame and its place in it, as this model was taught: one that learned releases apart (version 3) is given the release of every
    stop before a vowel and at every word ending (`ending=-1` leaves endings unreleased, `ending=1` also releases the ones people usually swallow)."""
    base = tl.get("say", tl["ph"])
    if not ck.get("rel") or ck["net"].cfg.get("nph", NPH0) <= REL0: return tl["ph"], tl["pos"]
    k = tl["relk"]; m = (k == 1) | (((k == 2) | (k == 3)) & (V["ending"] > -1)) | ((k == 4) & (V["ending"] >= 1)); ph = np.where(m, RELOF[base], base); pos = np.zeros_like(tl["pos"])
    b = np.flatnonzero(np.diff(tl["idx"].astype("i8") * 512 + ph, prepend=-1, append=-1))
    for a, z in zip(b[:-1], b[1:]): pos[a:z, 0] = (np.arange(z - a) + .5) / (z - a); pos[a:z, 1] = math.log(z - a) / 4
    return ph, pos


DURFIT = 2  # 2: consonants with few fast examples share the slope of the others (CH was kept at 134 ms at 128 BPM)
def _durs():
    ck = _models().get("acoustic") or {}; d = ck.get("durs", {})
    if (not d or not isinstance(next(iter(d.values())), list) or ck.get("durfit", 1) < DURFIT) and os.path.exists(f"{OWN}/durs.json"): d = json.load(open(f"{OWN}/durs.json"))
    return d


_REF = {}
def refemb(path):
    """Whose voice is on a recording (any dry recording, sung or spoken; a name in cast/ means cast/NAME/ref.wav)."""
    p = path if os.path.isabs(path) else f"{ROOT}/{path}"
    if not os.path.exists(p) and os.path.exists(f"{ROOT}/cast/{path}/ref.wav"): p = f"{ROOT}/cast/{path}/ref.wav"
    if p not in _REF:
        if not os.path.exists(p): raise ValueError(f"no recording at '{path}' to take a voice from")
        e = embed(load_wav(p))
        if e is None: raise ValueError(f"cannot read a voice from '{path}': too short, or the speaker model (models/cast/spk/campplus.onnx) is missing")
        _REF[p] = e
    return _REF[p]


def avgvoice(net, ck):
    """The average of every real singer's voice vector (no invented people, teachers or test fixtures): the middle of the voices the model knows."""
    if "avg" not in ck:
        semb = ck.get("semb") or {}; t = lambda e: torch.as_tensor(np.asarray(e, "f4"), device=DEV); E = net.cfg.get("emb")
        ck["avg"] = torch.stack([net.spk.weight[i] + (net.se(t(semb.get(nm, np.zeros(192)))) if E else 0) for nm, i in ck["spk"].items() if "~" not in nm and not nm.startswith(("T-", "WET-"))]).mean(0)[None].detach()
    return ck["avg"]


def spkvec(net, ck, mix, ref=""):
    """The voice the model is told to sing in: a mix of singers it learned (each one's slot in the table plus their average speaker embedding), or, with ref,
    the voice on a recording. A model without the embedding input takes the three singers it knows that sound most like the recording."""
    E = net.cfg.get("emb"); semb = ck.get("semb") or (_models().get("acoustic") or {}).get("semb") or {}; t = lambda e: torch.as_tensor(np.asarray(e, "f4"), device=DEV)
    if ref:
        e = refemb(ref)
        if E: return net.se(t(e))[None], "ref"
        near = sorted(((float(np.dot(e, semb[nm])), nm) for nm in ck["spk"] if nm in semb), reverse=True)[:3]
        mix = ",".join(f"{nm}:{max(.05, sc):.3f}" for sc, nm in near) if near else f"{next(iter(ck['spk']))}:1"
    w = {}
    for part in mix.split(","):
        nm, _, x = part.partition(":"); nm = next((q for q in nm.split("|") if q in ck["spk"]), nm)
        if nm not in ck["spk"]: raise ValueError(f"the model has not learned a singer '{nm}'. Singers: {', '.join(k for k in ck['spk'] if '~' not in k)}")
        w[nm] = float(x or 1)
    tot = sum(w.values())
    return sum((net.spk.weight[ck["spk"][nm]] + (net.se(t(semb.get(nm, np.zeros(192)))) if E else 0)) * (x / tot) for nm, x in w.items())[None], max(w, key=w.get)


# ---------------------------------------------------------------- singing
def rule_pitch(note, rng):
    """Only used until the pitch model exists: the written notes, smoothed, with a plain vibrato."""
    nf = note_fill(note); n = len(nf); p = box(box(nf, 7), 5); t = np.arange(n) / FPS
    return p + .25 * np.sin(2 * np.pi * 5.6 * t + rng.uniform(0, 6)) * np.clip(box((np.abs(np.diff(nf, prepend=nf[0])) < .1).astype(float), 41), 0, 1) ** 4


# How far under the written note the first note of a phrase may still be, in semitones, at seconds after its vowel opens: on 214 first notes of the three
# English studio singers 1 in 10 is deeper than this (and 1 in 10 is more than 0.6 above). The performance model at 20,000 steps drew scoops twice as deep
# that lasted twice as long in its worst tenth (models/own/src/attack_test.py), which is what "the first note is off" was after the centring was repaired.
ATTACK = ([0., .05, .1, .15, .2, .3, .4], [-1.9, -1.9, -1.35, -.9, -.62, -.62, -.5])
def sing_pitch(tl, V, seed, own=None):
    """The written notes -> a pitch curve in semitones (midi), as this singer would move through them."""
    M = _models(); rng = np.random.default_rng(seed); note = tl["note"] + 12 * V["oct"] * (tl["note"] > 0)
    if "pitch" not in M: return rule_pitch(note, rng), np.zeros((tl["n"], 3), "f4")
    ck = M["pitch"]; net = ck["net"]; who = V["pitch"] or None
    if not who:
        cand = sorted(((float(x.partition(":")[2] or 1), x.partition(":")[0]) for x in V["mix"].split(",")), reverse=True); who = next((nm for _, x in cand for nm in x.split("|") if nm in ck["spk"]), None) or next(iter(ck["spk"]))  # a voice may name several singers in order of preference (A|B|C): the first one this save knows performs (they were not told apart here until 12-28 07:40, so every such voice was performed by the first singer of the table, the first alto)
    num, nf = notefeat(note); num[:, 7] = 0
    tech = np.zeros((tl["n"], len(TECH)), "f4")
    for t in filter(None, V["tech"].split("+")): tech[tl["note"] > 0, TECH.index(t)] = 1
    tech = np.maximum(tech, tl["wtech"])
    g = int(seed); e, _ = spkvec(net, ck, f"{who}:1") if V["pitch"] or not V["ref"] else spkvec(net, ck, "", V["ref"])
    c = net.cond(torch.as_tensor(sounds(tl, V, ck)[0], device=DEV)[None], torch.as_tensor(num, device=DEV)[None], e, torch.as_tensor(tech, device=DEV)[None], _style(V, net))
    Y = net.flow.sample(c, 4, 24, gen=anchored(tl, g, 4))[0].cpu().numpy(); y = Y[:, 0] * PSC; C = Y[:, 1:] * (tl["note"] > 0)[:, None]
    slow = box(y, 21); y = slow + (y - slow) * V["vibrato"] * tl["vibm"]  # the vibrato control scales what moves faster than a quarter second
    # a sung note may wander, but must be the written note: `tune` pulls the settled part of each note toward it (0 = as sampled, 1 = centred exactly;
    # the slide into the note, the vibrato and the drift inside it stay), and nothing is allowed to sit more than a fifth of a semitone off
    b = np.flatnonzero(np.diff(note, prepend=-1e3, append=-1e3) != 0)  # the notes as written: a rest before a note is not part of it (it was, and first notes of phrases went uncorrected)
    for a, z in zip(b[:-1], b[1:]):  # the first note of a phrase: the way up to it may be as deep and as long as 9 of 10 real ones are, not more (ATTACK)
        if note[a] > 0 and (a == 0 or note[a - 1] <= 0) and V["tune"] > 0:
            o = next((i for i in range(a, z) if tl["ph"][i] in VOWID), a); t = np.maximum(np.arange(a, z) - o, 0) / FPS; lo = np.interp(t, ATTACK[0], ATTACK[1]) - np.maximum(t - ATTACK[0][-1], 0) * 5
            y[a:z] = np.clip(y[a:z], lo, .6 + np.maximum(t - ATTACK[0][-1], 0) * 5)
    for a, z in zip(b[:-1], b[1:]):
        if z - a >= 6 and note[a] > 0:
            vw = np.flatnonzero(np.isin(tl["ph"][a:z], VOWL)); short = z - a < 18 and len(vw) >= 2  # a note under a fifth of a second: its pitch is what its vowel says, and it has no time to settle
            m = np.median(y[a:z][vw]) if short else np.median(y[a + (z - a) // 3:z]); ex = (max(V["tune"], .9) if short and V["tune"] > 0 else V["tune"]) * m; r = m - ex; ex += r - np.clip(r, -.2, .2)
            if ex: y[a:z] -= ex * (1. if short else np.minimum((np.arange(z - a) + 1) / min(5, max(1, (z - a) // 4)), 1))
    return nf + y, C


def _accent(V, net):
    """accent=england, accent=spanish:0.7: the accent as a direction with an amount, for a model that has the input (version 3) and has heard that accent."""
    nm, _, k = V.get("accent", "").partition(":"); nm = ACCENT_AKA.get(nm, nm)
    if not nm or not getattr(net, "acc", None): return None
    if nm not in ACCENTS: raise ValueError(f"an accent is one of: {', '.join('england' if a == 'london' else a for a in ACCENTS[1:])}, with an optional amount as in england:0.7 (not '{V['accent']}')")
    if float(net.acc.weight[ACCENTS.index(nm)].abs().max()) == 0 and nm in ACCENT_RULES: return None  # not learned from people yet: made by rule (accented)
    if float(net.acc.weight[ACCENTS.index(nm)].abs().max()) == 0: raise ValueError(f"this model has not heard the accent '{nm}' yet: no clip labelled with it has been trained on (accents are learned from people who sing or talk that way)")
    return (float(k or 1) * net.acc.weight[ACCENTS.index(nm)])[None]


def _room(V, net):
    """room=0 is a dry studio (the default); room=1 the reverb of a typical house record; below 0 pushes further away from any room."""
    return torch.tensor([[1., float(V.get("room", 0.)), 0., 0.]], device=DEV) if net.cfg.get("room") else None


def _style(V, net):
    """A style is a direction, so it has an amount: house:1.5 goes further into house than any house record, house:.5 half way from studio."""
    nm, _, k = V["style"].partition(":"); nm = {"studio": "real", "": "real"}.get(nm, nm)
    if nm not in SRCS: raise ValueError(f"a style is one of: studio, house, teacher, with an optional amount as in house:1.5 (not '{V['style']}')")
    w = getattr(net, "src", None)
    if w is None: return None
    if SRCS.index(nm) >= len(w.weight): raise ValueError(f"this model has not learned the style '{V['style']}' yet")
    return (w.weight[0] + float(k or 1) * (w.weight[SRCS.index(nm)] - w.weight[0]))[None]


LIMS = dict(energy=2., breath=2., tension=1.5, clarity=1.)  # the usable range of each expression control, in the singer's standard deviations (models/own/src/range_test.py)
def controls(tl, V, live, ph=None):
    """What the acoustic model is told besides words and pitch: energy, breath, tension (the movement the performance model drew, scaled by `life`,
    plus the voice's own settings, the score's accents and each word's own wishes) and, on consonants, how firmly they are made (`clarity`)."""
    n = tl["n"]; C = np.zeros((n, 4), "f4"); C[:, :3] = np.asarray(live, "f4") * V["life"]; sung = tl["ph"] > 1; cons = tl["ph"] >= 2 + len(VOWS)
    # what is asked for on top of the singer's own movement is held where the words survive (LIMS, measured: beyond them the words fall off: tension 2 gave
    # 79% and 2.5 58% against 100% at 1.5; an accented word on a voice already at the limit used to go far past it, which is what broke `belt`)
    C[:, 0] += np.clip(V["energy"] + 1.2 * tl["vel"] + tl["wc"][:, 0], -LIMS["energy"], LIMS["energy"]); C[:, 1] += np.clip(V["breath"] + tl["wc"][:, 1], -LIMS["breath"], LIMS["breath"])
    C[:, 2] += np.clip(V["tension"] + .6 * tl["vel"] + tl["wc"][:, 2], -LIMS["tension"], LIMS["tension"])
    C[:, 3] = np.clip(V["clarity"] + tl["wc"][:, 3], -LIMS["clarity"], LIMS["clarity"]) * cons
    if ph is not None: C[:, 3] *= RELOF[ph] == ph  # a model that learned releases apart: firmness is asked of the release, never of the closure (asked of a whole stop it filled the silence in, and words were lost)
    return np.clip(C, -3.5, 3.5) * sung[:, None]


def anchored(tl, seed, dim):
    """The noise a take is made from, tied to the phonemes and not to the clock: each phoneme of each syllable has its own stream, read from the phoneme's
    first frame. Moving a word a few frames then moves its noise with it, so the word is sung the same way at its new place and only its edges change
    (the steering agent's `lock` moves starts and sings again: before this, every move re-rolled the consonant it was trying to place)."""
    x = np.zeros((tl["n"], dim), "f4"); seen = {}; rest = 0; fr = lambda t: int(np.clip(round((t + tl["lead"]) * FPS), 0, tl["n"])); nxt = [i for _, _, _, i, _ in tl["seq"]]
    for k, (a, z, p, i, m) in enumerate(tl["seq"]):
        if i < 0: i = next((j for j in nxt[k:] if j >= 0), 9999); rest += 1; key = (i, 1000 + rest)
        else: rest = 0; seen[i] = seen.get(i, 0) + 1; key = (i, seen[i])
        A, Z = fr(a), fr(z)
        if Z > A: x[A:Z] = np.random.default_rng([int(seed), key[0] + 1, key[1]]).standard_normal((Z - A, dim), dtype="f4")
    return x


def perform(syl, V, seed=1, lead=.45, stage="net", f0=None, keep=None, dry=False):
    """One singer, one phrase -> (audio, seconds of audio before the first beat). `keep` (a dict) receives the performance the take is sung from: the
    timeline, the pitch curve in Hz, the written note and the expression curves per frame; `dry` stops there and returns no audio."""
    M = _models(); rng = np.random.default_rng(seed)
    if stage == "bank" or "acoustic" not in M: return bank_perform(syl, V, seed, lead)
    ck = M["acoustic"]; net = ck["net"]; tl = timeline([dict(s) for s in syl], _durs(), lead)
    st, live = sing_pitch(tl, V, seed) if f0 is None else (f0, np.zeros((tl["n"], 3), "f4")); hz = (440 * 2 ** ((st - 69) / 12)).astype("f4")
    tech = np.zeros((tl["n"], len(TECH)), "f4")
    for t in filter(None, V["tech"].split("+")): tech[tl["ph"] > 1, TECH.index(t)] = 1
    tech = np.maximum(tech, tl["wtech"])
    e, _ = spkvec(net, ck, V["mix"], V["ref"]); g = anchored(tl, int(seed) + 7919, NMEL) * V["temp"]; T = lambda a: torch.as_tensor(a, device=DEV)[None]
    if V.get("apart"): e = e + float(V["apart"]) * (e - avgvoice(net, ck))  # further from the average voice: what makes this singer this singer, more of it
    R_, amt = accent_rule(V, net)
    if R_ and ck.get("rel") and net.cfg.get("nph", NPH0) > NPH0: tl["say"] = accented(tl, syl, R_, amt)
    if V.get("lang") and V["lang"] not in LANGS: raise ValueError(f"a language is one of: {', '.join(LANGS[:-1])} (not '{V['lang']}')")
    lang_ = torch.tensor([LANGS.index(V["lang"])], device=DEV) if V.get("lang") and net.cfg.get("dom") else None
    ph_, pos_ = sounds(tl, V, ck); C_ = controls(tl, V, live, ph_ if ck.get("rel") else None)
    if keep is not None: keep.update(tl=tl, hz=hz, C=C_, note=(tl["note"] + 12 * V["oct"] * (tl["note"] > 0)).astype("f4"))
    if dry: return None, tl["lead"]
    mel = net.sing(T(ph_), T(hz), e, T(tech), T(C_), T(pos_), lang_, _style(V, net), torch.tensor([V["size"] / 12], device=DEV) if net.cfg.get("shift") else None, None, _accent(V, net), _room(V, net), steps=int(V["steps"]), start=1 - float(os.environ.get("OWN_DEPTH", V["depth"])), gen=g, aux_only=float(os.environ.get("OWN_DEPTH", V["depth"])) <= 0, g=float(os.environ.get("OWN_SHARP", V["sharp"])), gv=float(V["likeness"]), gto=float(V["sharpto"]), fs=None if (fs_ := depthmap(tl, V)) is None else T(fs_), gs=None if (gs_ := guidemap(tl, V, ph_)) is None else T(gs_))[0].cpu().numpy()
    if V.get("endlift"): mel = endlifted(mel, tl, ph_, float(V["endlift"]))
    if V.get("even"): mel = evened(mel, tl, float(V["even"]))
    return vocode(mel, hz), tl["lead"]


_lift = []
def endlifted(mel, tl, ph, db):
    """A consonant lift on word endings: the release frames of word-final stops (P B T D K G, where the model was asked for a release) are raised by `db`
    decibels (0 to 9) in the band from about 2 to 5 kHz (nothing under 1.5 kHz, all of it from 2.5 to 4.5 kHz, nothing over 7 kHz), eased over one frame either side. Nothing else is touched:
    not the closure, not s sounds, not vowels. Real singers' released endings stand level with the highs of their vowel; the model's 2 to 3 dB under, and 7 dB under in this band."""
    if not _lift:  # the band: nothing under 1.5 kHz, all of it from 2.5 to 4.5 kHz, nothing over 7 kHz. Measured on the release against the vowel's highs, by band (2.5 to 5, 5 to 8, over 8 kHz):
        # studio singers -1.6, +0.2, -5.0 dB; the model -8.9, +0.4, -0.8: its releases are thin where a t or a k has its body and already bright above, so only the body is lifted
        import librosa; f = np.maximum(librosa.mel_frequencies(n_mels=NMEL, fmin=FMIN, fmax=FMAX), 1); top = float(os.environ.get("OWN_LIFTTOP", 4500))
        _lift.append((np.clip(np.log2(f / 1500) / np.log2(2500 / 1500), 0, 1) * (1 - np.clip(np.log2(f / top) / np.log2(7000 / 4500), 0, 1))).astype("f4"))
    n = min(len(mel), tl["n"]); ph = np.asarray(ph[:n]); m = (ph >= REL0) & (tl["fin"][:n] > 0) & np.isin(PARENT[ph], [PID[p] for p in STOPS])
    if not m.any(): return mel
    g = np.zeros(len(mel), "f4"); g[:n] = np.clip(box(m.astype("f4"), 3) * 1.5, 0, 1); return (mel + (min(max(db, 0.), 9.) / 8.686) * g[:, None] * _lift[0][None]).astype(mel.dtype)


def guidemap(tl, V, ph):
    """Guidance by sound: the guidance of each frame, or None when it is the same everywhere. `closure` takes that share of the guidance off the closure
    of every word-final stop (not off its release), so the silence before a final t is drawn as the singers make it and not pushed deeper."""
    k = float(V.get("closure", 0)); g = float(os.environ.get("OWN_SHARP", V["sharp"]))
    if k <= 0 or g == 1: return None
    n = tl["n"]; ph = np.asarray(ph[:n]); m = (tl["fin"][:n] > 0) & (ph < REL0) & np.isin(ph, [PID[p] for p in STOPS])
    return (g - min(k, 1.) * (g - 1) * np.clip(box(m.astype("f4"), 3) * 1.5, 0, 1)).astype("f4") if m.any() else None


def depthmap(tl, V):
    """Depth by sound: per frame, the point of the way from noise to sound at which the flow takes over from the smooth picture. 1 - depth everywhere;
    later on the last consonant of every word and 35 ms either side (`ends` = the depth those are drawn at), and on every consonant (`cdepth`); eased over
    about 50 ms so there is no seam. None when nothing differs from `depth`. The voice lives in the vowels; endings come out firmer from the smooth picture."""
    d = float(os.environ.get("OWN_DEPTH", V["depth"])); n = tl["n"]; s_ = np.full(n, 1 - d, "f4"); on = False
    for key, w in (("ends", np.convolve((tl["fin"][:n] > 0).astype("f4"), np.ones(7), "same") > 0), ("cdepth", ISC[tl["ph"][:n]])):
        k = float(V.get(key, 0))
        if 0 < k < d: s_ = np.maximum(s_, (1 - d) + (d - k) * np.clip(box(w.astype("f4"), 5), 0, 1)); on = True
    return s_.astype("f4") if on and d > 0 else None


def evened(mel, tl, k):
    """Held vowels with their slow wander reduced: inside every vowel of 0.3 s and more, the loudness movement under 3 Hz that is left after a line and an
    arch (a note may still grow, fade, or swell in its middle, as singers' notes do) is turned down by k (0 = as sung, 1 = none left). A gain per frame,
    the same for every band: no sound is reshaped."""
    mel = mel.copy(); e = .5 * np.log(np.mean(np.exp(2 * mel.astype("f8")), 1) + 1e-12); g = np.zeros(len(mel)); b = np.flatnonzero(np.diff(tl["idx"][:len(mel)], prepend=-1, append=-1)); isv = ISV[tl["ph"][:len(mel)]]
    for a, z in zip(b[:-1], b[1:]):
        if not isv[a] or z - a < 26: continue
        s_ = box(e[a:z], min(29, (z - a) // 2 * 2 - 1)); t = np.arange(z - a); r = s_ - np.polyval(np.polyfit(t, s_, 2), t); w = np.minimum(1., np.minimum(t + 1, z - a - t) / 6.)  # eased in and out over the vowel's first and last frames
        g[a:z] = -k * r * w
    return (mel + np.clip(g, -.5, .5)[:, None]).astype(mel.dtype)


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
    if f not in _Z: z = np.load(f); _Z[f] = dict(mel=np.asarray(zmel(f, z), "f4"), f0=z["f0"])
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


# ---------------------------------------------------------------- writing a score to sounds/, as the hand-built singer (built.py) does
def polish(x):
    from scipy.signal import butter, sosfilt
    x = sosfilt(butter(2, 70, "high", fs=SR, output="sos"), x); return x / (np.percentile(np.abs(x), 99.9) + 1e-9) * .5


TAKE = dict(body="ana", seed=1, gain=0, pan=0, late=0, harm=0, oct=0, loose=12)
def perfdata(base, parts, L, meta, words, notes):
    """The performance of one sound as data, on the score's clock (frame i is i / FPS seconds after beat 0, where the rendered file starts too):
    BASE.perf.npz and BASE.perf.json. `parts`: (start second of the line's audio, the line's beat second, what perform kept, the take's audio or None)."""
    n = int(L * FPS) + 1; keys = ("f0", "note", "energy", "breath", "tension", "loud_db", "breath_db", "tilt_db"); Z = {k: np.zeros(n, "f4") for k in keys}; sung = np.zeros(n, bool); P = []
    for t0, at, K, x in parts:
        tl = K["tl"]; o = int(round(t0 * FPS)); a = max(0, -o); b = min(tl["n"], n - o)
        if b <= a: continue
        sl = slice(o + a, o + b); on = tl["ph"][a:b] > 1; sung[sl] = on; Z["f0"][sl] = np.where(on, K["hz"][a:b], 0); Z["note"][sl] = K["note"][a:b]
        for q, k in enumerate(keys[2:5]): Z[k][sl] = K["C"][a:b, q]
        if x is not None:  # what the rendered take measures: loudness, noise against harmonics (breath), highs against lows (brightness), in dB
            _, _, en, br, ti = analyse(x.astype("f4"), K["hz"]); fit = lambda v: np.pad(np.nan_to_num(v), (0, max(0, tl["n"] - len(v))))[a:b]
            Z["loud_db"][sl] = fit(en); Z["breath_db"][sl] = np.where(on, fit(br), 0); Z["tilt_db"][sl] = fit(ti)
        P += [[at + a_, at + z_, p_, int(w_)] for a_, z_, p_, w_, _ in tl["seq"]]
    for q in P:  # each phoneme's own averages: pitch (median Hz, 0 for a rest), energy, breath, tension
        i, j = max(0, int(round(q[0] * FPS))), min(n, int(round(q[1] * FPS))); j = max(j, i + 1) if q[1] > 0 and i < n else i; v = Z["f0"][i:j]; v = v[v > 0]  # a sound that ends before beat 0 is before the file: zeros
        q += [float(np.median(v)) if len(v) else 0.] + [float(Z[k][i:j].mean()) if j > i else 0. for k in keys[2:5]]
    meta = dict(meta, fps=FPS, frames=n, clock="frame i is i / fps seconds after beat 0 of the score; the rendered take's file starts at the same moment",
                per_frame=dict(f0="the pitch curve the voice is driven with, Hz (0 outside sung sounds)", note="the written note, midi (0 = none)", sung="1 inside a sung sound, 0 in rests and breaths",
                               energy="asked loudness, in that singer's standard deviations (0 = as they usually sing that sound)", breath="asked breathiness, same unit", tension="asked tension, same unit",
                               loud_db="measured on the rendered take: loudness, dB (zeros without --guide)", breath_db="measured: noise against harmonics, dB", tilt_db="measured: highs (2 to 6 kHz) against lows (0.1 to 1.5 kHz), dB"),
                per_phoneme="start s, end s, phoneme, syllable number in its line, median pitch Hz, mean energy, mean breath, mean tension", notes_are="start s, length s, midi")
    np.savez(base + ".perf.npz", **Z, sung=sung, phone=np.array([q[2] for q in P]), phone_start=np.array([q[0] for q in P], "f4"), phone_end=np.array([q[1] for q in P], "f4"), phone_syllable=np.array([q[3] for q in P], "i4"),
             phone_stats=np.array([q[4:] for q in P], "f4").reshape(len(P), 4), notes=np.array(notes, "f4").reshape(-1, 3), words=words, meta=json.dumps(meta))
    json.dump(dict(meta, words=words, notes=[[round(float(v), 4) for v in r] for r in notes], phones=[[round(q[0], 4), round(q[1], 4), q[2], q[3]] + [round(v, 3) for v in q[4:]] for q in P],
                   sung=sung.astype(int).tolist(), **{k: [round(float(v), 3) for v in Z[k]] for k in keys}), open(base + ".perf.json", "w"))


def write(path, force=None, stage="net", out=None, sets=None, quiet=False, data=False, guide=True):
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
        if f.endswith(".wav") and guide: os.remove(f"{ROOT}/sounds/{st}/{f}")
    for nm, d in S.items():
        parts = []
        if not d["lines"]: raise ValueError(f"sound {nm} has no lines")
        L = max(at + s[-1]["t"] + s[-1]["d"] for at, s, _ in d["lines"]) + 1.2; y = np.zeros((int(L * SR), 2))
        for k, t in enumerate(d["takes"] or [dict(TAKE, v=dict(voice(force or "ana", own), **{k: v if isinstance(VKEYS[k], str) else float(v) for k, v in (sets or {}).items()}))]):
            rng = np.random.default_rng(int(t["seed"]) * 77 + k)
            if k and not guide: break  # the data is the first take's; the others are only needed for the sound
            for j, (at, syl, _) in enumerate(d["lines"]):
                sy = [dict(s, notes=[((degree(m, int(t["harm"]), key) if t["harm"] else m) + 12 * int(t["oct"]), dd) for m, dd in s["notes"]], t=s["t"] + (rng.normal() * t["loose"] / 1000 if k else 0)) for s in syl]
                if k == 0: wrote.setdefault(nm, []).extend([at + s_["t"] + sum(d_ for _, d_ in s_["notes"][:q]), dd, m + 12 * t["v"]["oct"]] for s_ in sy for q, (m, dd) in enumerate(s_["notes"]))
                if k == 0:
                    tl_ = timeline([dict(s_) for s_ in sy], _durs()); phones.setdefault(nm, dict(singer=_main(t["v"]), seq=[]))["seq"] += [[at + a_, at + z_, p_] for a_, z_, p_, _, _ in tl_["seq"]]
                K = {} if data and k == 0 else None; x, lead = perform(sy, t["v"], int(t["seed"]) * 131 + j * 7 + k, stage=stage, keep=K, dry=not guide)
                if K: parts.append((at - lead + t["late"] / 1000, at, K, x)); meta = dict(score=os.path.relpath(path, ROOT) if os.path.isabs(path) else path, sound=nm, bpm=bpm, key=key, singer=_main(t["v"]), seed=int(t["seed"]), settings={k_: t["v"][k_] for k_ in ("life", "vibrato", "tune", "oct", "energy", "breath", "tension", "style", "tech")})
                if x is None: continue
                x = polish(x) * 10 ** (t["gain"] / 20); i = int((at - lead + t["late"] / 1000) * SR)
                if i < 0: x = x[-i:]; i = 0
                x = x[:len(y) - i]; a = (t["pan"] + 1) * np.pi / 4; y[i:i + len(x), 0] += x * np.cos(a) * 1.414; y[i:i + len(x), 1] += x * np.sin(a) * 1.414
        words[nm] = " ".join(t for _, _, t in d["lines"])
        if guide: y *= .8 / max(.8, np.abs(y).max()); sf.write(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav", y, SR, subtype="PCM_24")
        if parts: perfdata(f"{ROOT}/sounds/{st}/{nm}", parts, L, meta, words[nm], wrote.get(nm, []))
        if not quiet: print(f"{st}/{nm}: {len(d['lines'])} lines, {len(d['takes']) or 1} takes, {L * bpm / 60:.1f} beats" + (f"; the performance as data: sounds/{st}/{nm}.perf.npz and .perf.json" if parts else "") + ("" if guide else "; no sound rendered"))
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
    """What the same measures read on the real recordings, per singer (tone) and per consonant (loudness against its vowel). Cached. The tone part is
    rebuilt when the data grows. The consonant part is measured once, on people singing only (studio singers and NUS-48E sung: no teacher, no speech, no
    house clips), written to realcons.json and kept, so a count of weak consonants made today can be held against one made after the data has changed."""
    fs = [f for f in sorted(glob.glob(f"{FEAT}/*/*.npz")) if "~" not in f]; p = f"{OWN}/realstats.json"; pc = f"{OWN}/realcons.json"; keep = json.load(open(pc)) if os.path.exists(pc) else None
    if os.path.exists(p):
        R = json.load(open(p))
        if R["n"] > .8 * len(fs) and keep: R["cons"] = keep["cons"]; return R
    T = {}; C = {}; k = 0
    for i, f in enumerate(fs):
        ppl = keep is None and not os.path.basename(os.path.dirname(f)).startswith(("T-", "SP-", "H-", "WET-", "VS-")); k += ppl
        if i % 8 and not (ppl and k % 2 == 0): continue
        try: z = np.load(f)
        except Exception: continue
        if "wet" in z.files and bool(z["wet"]): continue
        if i % 8 == 0:
            t = tone(np.asarray(zmel(f, z), "f4"), z["ph"])
            if t: T.setdefault(str(z["singer"]), []).append(t)
        if ppl and k % 2 == 0 and ("source" not in z.files or str(z["source"]) == SRCS[0]):
            for nm, a, e, d in conlev(z["en"], z["ph"]): C.setdefault(nm, []).append(d)
    if keep is None: keep = dict(of="people singing: studio singers and NUS-48E sung", n=int(sum(len(v) for v in C.values())), cons={k_: [float(np.mean(v)), float(np.std(v) + 1e-6)] for k_, v in C.items() if len(v) > 10}); json.dump(keep, open(pc, "w"))
    C = {}
    R = dict(n=len(fs), tone={k: [np.mean(v, 0).tolist(), (np.std(v, 0) + 1e-6).tolist()] for k, v in T.items() if len(v) > 5}, cons=keep["cons"])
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


_hfq = []
def endings(x, seq):
    """Word endings that are stops before a rest: (how many, how many have a release: the highs above 2.5 kHz rise 12 dB or more from the quietest moment of
    the stop, the median of the release's highs against the highs of the vowel before in dB). `measure` calls an ending weak by the loudness of the whole
    stop, which falls when the closure is quieter; this reads the release itself. Real studio singers' released endings: about -1 dB against the vowel."""
    if not _hfq: import librosa; _hfq.append(librosa.mel_frequencies(n_mels=NMEL, fmin=FMIN, fmax=FMAX) > 2500)
    mel = melspec(x.astype("f4"))[0]; h = np.log(np.exp(mel[:, _hfq[0]].astype("f4")).mean(1)) * 8.686; n = 0; ok = 0; rv = []; seq = [tuple(q) for q in seq]
    for pv, (a, z, p), nx in zip([(0, 0, "SP")] + seq, seq, seq[1:] + [(0, 0, "SP")]):
        if p not in STOPS or nx[2] not in ("SP", "AP") or pv[2] not in VOWS: continue
        a_ = int(round(a * FPS)); z_ = int(round(z * FPS)); seg = h[a_:min(z_ + 3, len(h))]; v0 = int(round(pv[0] * FPS)); v1 = int(round(pv[1] * FPS))
        if len(seg) < 4 or v1 - v0 < 3: continue
        k0 = int(np.argmin(seg[:max(1, z_ - a_ - 1)])); pk = float(seg[k0:].max()); n += 1; ok += int(pk - seg[k0] >= 12); rv.append(pk - float(np.median(h[v0:v1])))
    return n, ok, float(np.median(rv)) if rv else 0.


NUM = {}  # the numbers of the last check, per sound
def check(st, quiet=False):
    """For every sound of a set written by this file: the share of words speech-to-text gets back, how far the sung pitch is from the written notes,
    how the tone measures against the real recordings of that singer, and which consonants came out weak."""
    W = json.load(open(f"{ROOT}/sounds/{st}/words.json")); N = json.load(open(f"{ROOT}/sounds/{st}/notes.json")); P = json.load(open(f"{ROOT}/sounds/{st}/phones.json")) if os.path.exists(f"{ROOT}/sounds/{st}/phones.json") else {}; tot = []; out = []; NUM.clear()
    for nm, t in W.items():
        x, _ = sf.read(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav"); x = x.mean(1); h = heard(x); r = match(t, h); f0 = pitch(x.astype("f4"), len(x) // HOP); stt = 69 + 12 * np.log2(np.maximum(f0, 1) / 440); e = []
        vm = np.zeros(len(f0), bool)  # pitch is read inside vowels only: a voiced consonant bends away from the note and is not the note
        for a_, z_, p_ in (P.get(nm) or {}).get("seq", []):
            if p_ in VOWS: vm[int(a_ * FPS) + 1:int(z_ * FPS)] = True
        if not vm.any(): vm[:] = True
        for at, d, m in N[nm]:
            a = int((at + .2 * d) * FPS); z = int((at + .95 * d) * FPS); v = stt[a:z][(f0[a:z] > 0) & vm[a:z]]
            if len(v) > 2: e.append(abs(100 * (np.median(v) - m)))
        tot.append(r); l = f"{nm}: words {r:.0%} (heard: {h}); pitch {np.median(e):.0f} cents off, {np.mean(np.array(e) < 50):.0%} of {len(e)} notes within 50"
        NUM[nm] = dict(words=r, cents=float(np.median(e)), within=float(np.mean(np.array(e) < 50)))
        if nm in P:
            zt, weak, zc = measure(x, P[nm]["seq"], P[nm]["singer"]); NUM[nm].update(contrast=zt[0], air=zt[1], definition=zt[2], cons=zc, weak=len(weak), weakend=sum("word end" in w_ for w_ in weak)); en_ = endings(x, P[nm]["seq"]); NUM[nm].update(endn=en_[0], endrel=en_[1], endv=en_[2]); l += f"\n   word-final stops before a rest: {en_[1]} of {en_[0]} have a release, its highs {en_[2]:+.1f} dB against the vowel's" + f"\n   tone against real {P[nm]['singer']} (sd): contrast {zt[0]:+.1f}, air {zt[1]:+.1f}, definition {zt[2]:+.1f}, movement {zt[3]:+.1f}; consonants {zc:+.1f}" + (f"; weak: {', '.join(weak)}" if weak else "")
        if not quiet: print(l, flush=True)
        out.append(l)
    if not quiet: print(f"words understood: {np.mean(tot):.0%}")
    return out, float(np.mean(tot))


def verify(vname="ana", note="A4"):
    """Does each control do what it says? One line is sung with each control low, neutral and high (same seed), and the thing it should change is measured."""
    V0 = voice(vname); m0 = midi(note); nn_ = lambda k: f"{'CCDDEFFGGAAB'[(m0 + k) % 12]}{'#' if (m0 + k) % 12 in (1, 3, 6, 8, 10) else ''}{(m0 + k) // 12 - 1}"
    syl = phrase(f"hold:{nn_(0)}:1 me:{nn_(-2)}:1 close:{nn_(-5)}:1 to/night:{nn_(-2)}/{nn_(0)}:1/4", 100); isv = lambda ph: (ph >= 2) & (ph < 2 + len(VOWS))
    import librosa
    fr = librosa.mel_frequencies(n_mels=NMEL, fmin=FMIN, fmax=FMAX); cb = (fr > 300) & (fr < 5000)
    def run(**kw):
        V = dict(V0, **kw); x, lead = perform([dict(s_) for s_ in syl], V, 5); tl = timeline([dict(s_) for s_ in syl], _durs()); mel, f0, en, br, tilt = analyse(x.astype("f4")); n = min(len(mel), tl["n"]); ph = tl["ph"][:n]; v = isv(ph)
        held = np.zeros(n, bool); a = int((syl[-1]["t"] + tl["lead"] + .5) * FPS); z = int((syl[-1]["t"] + syl[-1]["d"] + tl["lead"] - .2) * FPS); held[a:z] = True; st = 69 + 12 * np.log2(np.maximum(f0[:n], 1) / 440); hv = held & (f0[:n] > 0)
        cl = [d for _, _, _, d in conlev(en[:n], ph)]
        return dict(loud=float(en[:n][v].mean()), noise=float(np.nanmean(br[:n][v])), tilt=float(tilt[:n][v].mean()), cons=float(np.mean(cl)), vib=float(100 * np.sqrt(2) * np.std(st[hv] - box(st[hv], 15))) if hv.sum() > 30 else 0.,
                    move=float(np.std(box(en[:n], 9)[held])), contrast=tone(mel[:n], ph)[0], pitch=float(np.median(st[hv])) if hv.sum() else 0.,
                    centre=float(12 * np.log2((np.exp(mel[:n][v][:, cb]) * fr[cb]).sum() / np.exp(mel[:n][v][:, cb]).sum() / 1000)), who=embed(x.astype("f4")))
    tests = [("energy", (-2, 0, 2), "loud", "dB loudness of the vowels as sung (before levelling)"), ("breath", (-2, 0, 2), "noise", "dB of noise between the harmonics"), ("tension", (-2, 0, 2), "tilt", "dB brighter (2-6 kHz against 0.1-1.5 kHz)"),
             ("clarity", (-2, 0, 2), "cons", "dB consonants against their vowels"), ("vibrato", (0, 1, 2), "vib", "cents of vibrato on the held note"), ("life", (0, 1, 2), "move", "dB of loudness movement inside the held note"),
             ("sharp", (1, 1.5, 2.5), "contrast", "contrast of the vowels (ln units)"), ("oct", (-1, 0, 0), "pitch", "midi note of the held note")]
    if _models()["acoustic"]["net"].cfg.get("shift"): tests.append(("size", (-3, 0, 3), "centre", "semitones: where the weight of the vowels' spectrum sits (0.3 to 5 kHz, against 1 kHz)"))
    rows = []
    for key, vals, what, unit in tests:
        r = [run(**{key: float(v)})[what] for v in vals]; d = r[-1] - r[0]; mono = (r[1] - r[0]) * (r[2] - r[1]) >= 0
        verdict = "works" if d > (.5 if what != "vib" else 8) and mono else "works, not evenly" if d > .5 else "backwards" if d < -.5 else "no clear effect"
        l = f"{key:8s} {' / '.join(f'{v:g}' for v in vals):12s} -> {' / '.join(f'{v:.1f}' for v in r):22s} {unit}: {verdict}"; print(l, flush=True); rows.append(l)
    if _models()["acoustic"]["net"].cfg.get("emb"):  # a voice taken from a recording: is the result nearer to that recording's voice than to the voice it replaced?
        for ref in sorted(glob.glob(f"{ROOT}/cast/*/ref.wav"))[:3]:
            e = refemb(ref); a = run(ref=os.path.relpath(ref, ROOT))["who"]; b = run()["who"]
            if a is not None and b is not None:
                l = f"ref      {os.path.basename(os.path.dirname(ref)):12s} -> similarity of the take to that recording's voice {float(a @ e):.2f} (the same line in {vname}'s voice: {float(b @ e):.2f}): {'works' if a @ e > b @ e + .1 else 'no clear effect'}"; print(l, flush=True); rows.append(l)
    open(f"{OWN}/logs/verify.log", "a").write(f"# {time.strftime('%F %T')} {vname} acoustic step {_models()['acoustic']['step']}\n" + "\n".join(rows) + "\n"); return rows


def heard(x, sr=SR):
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    global _w; _w = globals().get("_w") or WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=int(NTH))
    s, _ = _w.transcribe(resample_poly(x, 160, 441).astype("f4"), language="en", beam_size=5, condition_on_previous_text=False); return " ".join(t.text.strip() for t in s)


def match(a, b):
    import difflib
    p = lambda t: re.sub(r"[^a-z ]", "", t.lower()).split(); return difflib.SequenceMatcher(None, p(a), p(b)).ratio()


def pitch_check(x, syl, lead, octv=0):
    """Median cents off the written note over the vowel of every note, and the share of notes within 50 cents."""
    f0 = pitch(x.astype("f4"), len(x) // HOP); st = 69 + 12 * np.log2(np.maximum(f0, 1) / 440); errs = []
    try: tl = timeline([dict(s) for s in syl], _durs(), lead); vm = np.isin(tl["ph"], list(VOWID)); vm = np.pad(vm, (0, max(0, len(f0) - len(vm))))[:len(f0)]
    except Exception: vm = np.ones(len(f0), bool)
    for y in syl:
        t = y["t"]
        for m, d in y["notes"]:
            a = int((t + lead + .2 * d) * FPS); z = int((t + lead + .95 * d) * FPS); v = st[a:z][(f0[a:z] > 0) & vm[a:z]]; t += d
            if len(v) > 2: errs.append(100 * (np.median(v) - m - 12 * octv))
    e = np.abs(errs); return (float(np.median(e)), float((e < 50).mean()), [round(float(v)) for v in errs]) if len(e) else (None, 0., [])


def attempt(text, vname="ana", note="A3", out=None, stage="net"):
    from phones import say, syllables
    V = voice(vname); syl = phrase(" ".join(f"{w}:{'/'.join([note] * len(syllables(say(w))))}:{'/'.join(['1'] * len(syllables(say(w))))}" for w in text.split()), 110)
    x, lead = perform(syl, V, stage=stage); x = polish(x)
    if out: os.makedirs(os.path.dirname(out), exist_ok=True); sf.write(out, np.stack([x, x], 1), SR, subtype="PCM_24")
    return x, syl, lead


# Lines of sixteenths at 128 BPM (0.12 s a syllable), what house hooks are full of. Dense: closed syllables on every sixteenth, three to five sounds
# in 117 ms, more than people articulate. Light: open syllables, what singers put on sixteenths.
SIXTEENTHS = dict(dense=[("I:A4:0.25 want:G4:0.25 to:E4:0.25 be:G4:0.25 with:A4:0.25 you:G4:0.75 to:E4:0.25 night:D4:1.5", "I want to be with you tonight"),
                         ("put:E4:0.25 your:G4:0.25 hands:A4:0.5 up:G4:0.25 in:E4:0.25 the:D4:0.25 air:E4:1.5", "put your hands up in the air"),
                         ("give:A4:0.25 it:G4:0.25 to:E4:0.25 me:G4:0.5 one:A4:0.25 more:B4:0.25 time:A4:1.5", "give it to me one more time")],
                  light=[("show:A4:0.25 me:G4:0.25 how:E4:0.25 to:G4:0.25 love:A4:0.25 you:G4:0.25 ba/by:E4/D4:0.5/1.5", "show me how to love you baby"),
                         ("I:E4:0.25 will:G4:0.25 ne/ver:A4/G4:0.25/0.25 let:E4:0.25 you:G4:0.25 go:A4:0.5 no:G4:0.25 more:E4:1.5", "I will never let you go no more"),
                         ("we:A4:0.25 are:G4:0.25 dan/cing:E4/G4:0.25/0.25 in:A4:0.25 the:G4:0.25 moon/light:E4/D4:0.5/1.5", "we are dancing in the moonlight")])
def sixteenths(vn="ana", seeds=2, sets=None):
    """Words understood on the lines of sixteenths, {dense, light}: the score that goes beside the standard words score in every snapshot."""
    V = voice(vn); V.update(sets or {}); out = {}
    for k, lines in SIXTEENTHS.items(): out[k] = float(np.mean([match(words, heard(perform(phrase(ln, 128), V, sd + 1)[0])) for sd in range(seeds) for ln, words in lines]))
    return out


SNAPCAST = ["EN-Alto-1", "ES-Soprano-1", "KO-Soprano-1", "NUS-ADIZ", "NUS-MPOL", "EN-Tenor-1", "ES-Bass-1", "DE-Tenor-1", "NUS-KENN", "NUS-SAMF"]  # the ten voices of the depth test: the cast figure in every snapshot
FIRST = [("ana", "hold:E4:1 me:G4:1 close:A4:2 to/night:G4/E4:1/3", "hold me close tonight"), ("leo", "life:E3:1 is:D3:1 but:C3:1 a:B2:1 dream:A2:4", "life is but a dream")]
def snap(tag, stage="net", dl=False):
    """Sing the test lines with the current checkpoints and log words, pitch, tone and weak consonants: the two lines of scores/first.txt, then scores/grid.txt
    (to sounds/grid-own). With dl=LABEL the grid hook and the first-line takes are also copied to ~/Downloads as 'own model - LABEL ... (N steps).wav'."""
    if tag.startswith("step"): os.environ["OWN_PINSET"] = "1"  # a snapshot of a new save sings at the render settings of the pinned pair, so its numbers can be held against the pin's
    os.makedirs(f"{OWN}/renders", exist_ok=True); out = []; steps = (_models().get("acoustic") or {}).get("step", 0); D = os.path.expanduser("~/Downloads")
    if tag == "stepauto": tag = f"step{steps}-perf{(_models().get('pitch') or {}).get('step', 0)}"  # named after both models: a snapshot made when the performance model reached 20,000 was read as the acoustic model's step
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
    if NUM and tag.startswith("step"):
        try: sx = sixteenths(); six = f" Lines of sixteenths at 128 BPM (first alto, two seeds): words {sx['dense']:.0%} on the dense lines, {sx['light']:.0%} on the light ones."; open(f"{OWN}/logs/renders.log", "a").write(f"{tag} sixteenths dense {sx['dense']:.0%} light {sx['light']:.0%}\n")
        except Exception as e: six = f" Lines of sixteenths: not measured ({e})."
        try:
            pin = ", ".join(f"{k}={v:g}" for k, v in _use().get("set", {}).items()) or "the plain defaults"; R = cast(seeds=1, only=SNAPCAST)
            six += f" All of it sung at the pin's settings ({pin}). The cast ({len(R)} voices, one seed, both hook lines): words {np.mean([r['words'] for r in R.values()]):.0%}, {np.nanmean([r['own'] for r in R.values()]):.2f} like their own singer, {sum(r['best'] == k for k, r in R.items())} of {len(R)} taken for their own singer."
            open(f"{OWN}/logs/renders.log", "a").write(f"{tag} cast words {np.mean([r['words'] for r in R.values()]):.0%} own {np.mean([r['own'] for r in R.values()]):.2f}\n")
        except Exception as e: six += f" The cast: not measured ({e})."
        m = lambda k: float(np.mean([v[k] for v in NUM.values() if k in v])); ps = (_models().get("pitch") or {}).get("step", 0)
        logline("measure", f"Snapshot at acoustic step {steps:,} (performance model at {ps:,}), `scores/grid.txt` at 128 BPM in 5 voices: words understood {m('words'):.0%} (" + ", ".join(f"{k} {v['words']:.0%}" for k, v in NUM.items()) +
                f"); pitch {m('cents'):.0f} cents from the written notes, {m('within'):.0%} of notes within 50; tone against the real singers in their standard deviations: contrast {m('contrast'):+.1f}, definition {m('definition'):+.1f}; consonants {m('cons'):+.1f}, weak word endings {sum(v.get('weakend', 0) for v in NUM.values())} (by the loudness of the whole stop; read at the release itself: {sum(v.get('endrel', 0) for v in NUM.values())} of {sum(v.get('endn', 0) for v in NUM.values())} word-final stops have a release, its highs {m('endv'):+.1f} dB against the vowel's, where real singers' released endings are about -1)." + six + (f" What its lessons were made of then: {open(bf).read()}." if os.path.exists(bf := f"{OWN}/logs/batch-{os.environ.get('OWN_ACOUSTIC', 'acoustic')}.txt") else ""))


SWEEP = ["", "depth=0", "depth=.3", "depth=.7", "depth=1", "sharp=1.5", "sharp=2", "sharp=2.5", "depth=.7,sharp=1.5", "depth=.7,sharp=2", "depth=1,sharp=2", "clarity=1", "clarity=2", "clarity=1,sharp=2", "steps=48", "tune=1", "life=.5", "life=1.5"]
def sweep(path, which=None):
    """Sing a score with each render setting in turn and measure it, so listening files are picked by numbers: words, word endings, mud (contrast and
    definition against real singers), pitch. Sets land in sounds/NAME-sweep-K."""
    base = os.path.basename(path)[:-4]; rows = []
    for k, st in enumerate(which or SWEEP):
        sets = dict(x.split("=", 1) for x in st.split(",") if x); out = f"{base}-sweep-{k}"; write(path, out=out, sets=sets, quiet=True); check(out, quiet=True); m = lambda q: float(np.mean([v[q] for v in NUM.values() if q in v]))
        r = dict(set=st or "(defaults)", out=out, words=m("words"), hook=NUM.get("hook", {}).get("words", m("words")), cents=m("cents"), within=m("within"), contrast=m("contrast"), definition=m("definition"), cons=m("cons"), weakend=sum(v.get("weakend", 0) for v in NUM.values()))
        rows.append(r); print(f"{r['set']:22s} words {r['words']:4.0%} (hook {r['hook']:4.0%})  pitch {r['cents']:3.0f} cents, {r['within']:4.0%} within 50  contrast {r['contrast']:+.1f}  definition {r['definition']:+.1f}  consonants {r['cons']:+.1f}  weak word endings {r['weakend']}  sounds/{out}", flush=True)
    steps = (_models().get("acoustic") or {}).get("step", 0); open(f"{OWN}/logs/sweep.log", "a").write(f"# {time.strftime('%F %T')} {path} acoustic step {steps}\n" + "\n".join(json.dumps(r) for r in rows) + "\n"); return rows


def demo(key, lo, hi, vname="ana", out=None, line="@0 hold:A4:1 me:G4:0.5 close:E4:1.5 to/night:G4/A4:0.5/2.5", bpm=128):
    """One file that proves a control: the same line twice on the same seed, first with the control at `lo`, then at `hi`. Prints what was measured."""
    syl = phrase(line.split(" ", 1)[1], bpm); res = []; parts = []
    for v in (lo, hi):
        V = dict(voice(vname)); V[key] = v if isinstance(VKEYS[key], str) else float(v); x, lead = perform([dict(s_) for s_ in syl], V, 3); mel, f0, en, br, tilt = analyse(x.astype("f4")); vv = f0 > 0
        res.append(dict(loud=float(en[vv].mean()), breath=float(np.nanmean(br[vv])), tilt=float(tilt[vv].mean()), heard=heard(x))); parts += [polish(x), np.zeros(int(.5 * SR), "f4")]
    x = np.concatenate(parts[:-1]); out = out or f"{OWN}/renders/demo-{key}.wav"; sf.write(out, np.stack([x, x], 1), SR, subtype="PCM_24")
    print(f"{key} {lo} then {hi} ({vname}): loudness {res[0]['loud']:.1f} -> {res[1]['loud']:.1f} dB; noise between harmonics {res[0]['breath']:.1f} -> {res[1]['breath']:.1f} dB; brightness {res[0]['tilt']:.1f} -> {res[1]['tilt']:.1f} dB; heard '{res[0]['heard']}' / '{res[1]['heard']}'; {out}"); return res


ROUND2 = [("a lower voice with a longer throat", dict(reg=-4., lo=-2.4, hi=-2., tilt=-.5, pres=-1., vib=.85)), ("a higher, fuller voice with some air", dict(reg=3.5, lo=.8, hi=-2.2, tilt=-.6, pres=-2.5, breath=.3, vib=1.15)),
          ("a lower voice with a darker top and more ring", dict(reg=-3., lo=-1., hi=-2.6, tilt=.4, pres=3.))]
def people_check(wav, dl=False, singer=None):
    """Hear and measure the alteration that invents people: one real line, and the same line as three other adults. Prints how far each voice is from
    the original singer (speaker-embedding similarity to that singer's OTHER recordings, against the yardstick: two real singers of the same kind)
    and whether anything else moved (words, pitch, breath, noise floor)."""
    y = load_wav(wav); y = y / max(1e-9, np.abs(y).max()) * .7; mel, f0, en, br, tilt = analyse(y); e0 = embed(y); out = os.path.expanduser("~/Downloads") if dl else f"{OWN}/renders"; os.makedirs(out, exist_ok=True)
    singer = singer or next((q for q in wav.split("/") if os.path.isdir(f"{FEAT}/{q}")), None); E = {os.path.basename(d): np.stack([np.load(f) for f in sorted(glob.glob(f"{d}/*.emb.npy"))[::6]]) for d in glob.glob(f"{FEAT}/*") if "~" not in d and len(glob.glob(f"{d}/*.emb.npy")) > 60}
    med = lambda s, e: float(np.median(E[s] @ e)); mean = {s: v.mean(0) / np.linalg.norm(v.mean(0)) for s, v in E.items()}
    near = max((s for s in E if s != singer), key=lambda s: float(mean[s] @ mean[singer])) if singer in E and len(E) > 1 else None  # the real singer most like this one: the yardstick
    floor = lambda x: float(np.percentile(melspec(x)[0].mean(1), 5)); w0 = heard(y); print(f"1 original ({singer}): heard '{w0}'")
    if near: print(f"   yardstick: this clip against {singer}'s other recordings {med(singer, e0):.2f}; against {near}, the most similar other real singer, {med(near, e0):.2f}. An invented person should read at or below the second number.")
    sf.write(f"{out}/own model - invented people round 2 - 1 (original).wav", np.stack([y, y], 1), SR, subtype="PCM_24")
    for i, (lab, P) in enumerate(ROUND2):
        x, f2 = alter(y, f0, P); x = x / max(1e-9, np.abs(x).max()) * .7; e = embed(x); g = pitch(x, len(f0)); v = (g > 0) & (f2 > 0); _, _, _, br2, _ = analyse(x, f2)
        print(f"{i + 2} {lab} ({', '.join(f'{k} {v_:+g}' for k, v_ in P.items())}): similarity to {singer}'s other recordings {med(singer, e) if near else float('nan'):.2f}; words {match(w0, heard(x)):.0%} the same; "
              f"pitch {np.median(np.abs(1200 * np.log2(g[v] / f2[v]))):.0f} cents from where it was moved to; breath {np.nanmedian(br2) - np.nanmedian(br):+.1f} dB; noise floor {(floor(x) - floor(y)) * 8.7:+.1f} dB")
        sf.write(f"{out}/own model - invented people round 2 - {i + 2} (altered recording).wav", np.stack([x, x], 1), SR, subtype="PCM_24")


def note_name(m): return "C C# D D# E F F# G G# A A# B".split()[int(round(m)) % 12] + str(int(round(m)) // 12 - 1)


def cross(sex, card, r):
    """A whole change of sex, as its own recipe (round 2 showed that a woman moved part of the way down is heard as artificial): the notes go where the
    other sex sings (the singer's median lands on D3 to A3 for a man, D#4 to A4 for a woman), the formants move 2.5 to 3.5 semitones the same way (high
    ones a little further, as male and female throats differ), a man gets a darker tilt, more ring, no added air and a narrower vibrato; a woman the reverse."""
    u = r.uniform; med = 69 + 12 * math.log2(card["median_hz"] / 440); to = "man" if sex == "woman" else "woman"; d = -1. if to == "man" else 1.
    reg = float(u(49., 56.) if to == "man" else u(63., 69.)) - med; reg = float(np.clip(reg, SPAN[to][0] - card["range"][0], SPAN[to][1] - card["range"][1]))
    return dict(reg=reg, lo=float(d * u(2.5, 3.2)), hi=float(d * u(2.8, 3.5)), tilt=float(d * u(.3, 1.)), pres=float(-d * u(0., 2.)), breath=float(u(.1, .3)) if d > 0 else 0., vib=float(u(.7, .9) if d < 0 else u(1.05, 1.25)))


def far(sex, down, r):
    """A person of the same sex as different from the source as the quality rule allows: the register 2.5 to 3 semitones away, the formants following as
    far as the rule lets them, and what else tells real voices apart drawn widely: brightness, ring, nasality, air, vibrato depth."""
    u = r.uniform; d = -1. if down else 1.; wide = (d < 0) == (sex == "woman")
    return dict(reg=float(d * u(2.5, 3.)), lo=float(d * (u(1.3, 1.8) if wide else u(.6, 1.))), hi=float(d * (u(1.5, 2.) if wide else u(.5, .8))), tilt=float(r.choice([-1, 1]) * u(.4, .8)), pres=float(r.choice([-1, 1]) * u(1.5, 3.5)),
                nasal=float(r.choice([0., u(3., 6.)])), breath=float(r.choice([0., u(.15, .35)])), vib=float(r.choice([u(.7, .85), u(1.15, 1.3)])))


def round3(dl=False, tries=5):
    """Six files for the listener: the real tenor line; two invented men from him (lower, higher); a man made from a woman; a woman made from the tenor; a
    woman made from a woman, as different as the rule allows. Each altered one is the best of `tries` draws by measurement, and every number is printed:
    words kept, pitch, similarity to the source singer's other recordings, and to the average voices of the real men and the real women."""
    out = os.path.expanduser("~/Downloads") if dl else f"{OWN}/renders"; os.makedirs(out, exist_ok=True); E = {}
    for d in glob.glob(f"{FEAT}/*") + glob.glob(f"{FEATX}/*"):
        fs = sorted(glob.glob(f"{d}/*.emb.npy"))[::5]
        if "~" not in d and not os.path.basename(d).startswith("T-") and len(fs) > 30: E[os.path.basename(d)] = np.stack([np.load(f) for f in fs])
    mean = {k: v.mean(0) / np.linalg.norm(v.mean(0)) for k, v in E.items()}; men = [k for k in E if sexof(k) == "man"]; women = [k for k in E if sexof(k) == "woman"]
    to = lambda e, who: float(np.mean([mean[k] @ e for k in who])); J = {}
    for j in jobs():
        if j[2] in ("EN-Tenor-1", "EN-Alto-2") and os.path.exists(j[1]) and "Control" in j[0] and 7 < sf.info(j[0]).duration < 11: J.setdefault(j[2], []).append(j)
    line = {k: v[len(v) // 3] for k, v in J.items()}; r = np.random.default_rng(3); k = 0
    plan = [("EN-Tenor-1", "an invented man, lower than him", lambda c: far("man", True, r), "self"), ("EN-Tenor-1", "an invented man, higher than him", lambda c: far("man", False, r), "self"),
            ("EN-Alto-2", "a man made from a woman", lambda c: cross("woman", c, r), "men"), ("EN-Tenor-1", "a woman made from the tenor", lambda c: cross("man", c, r), "women"),
            ("EN-Alto-2", "a woman made from a woman, as different as the rule allows", lambda c: far("woman", True, r), "self")]
    print(f"real men: {', '.join(men)}; real women: {', '.join(women)}")
    def say(n, lab, x, e, src, w0, extra=""):
        print(f"{n} {lab}: against {src}'s other recordings {float(np.median(E[src] @ e)):.2f}; against the real men's average voices {to(e, [m for m in men if m != src]):.2f}, the real women's {to(e, [m for m in women if m != src]):.2f}{extra}", flush=True)
        sf.write(f"{out}/own model - invented people round 3 - {n} ({lab}).wav", np.stack([x, x], 1), SR, subtype="PCM_24")
    y0 = {}
    for src in ("EN-Tenor-1", "EN-Alto-2"):
        y = load_wav(line[src][0]); y = y / max(1e-9, np.abs(y).max()) * .7; mel, f0, en, br, tilt = analyse(y); y0[src] = (y, f0, heard(y), embed(y))
    y, f0, w0, e0 = y0["EN-Tenor-1"]; say(1, "the real tenor, original", y, e0, "EN-Tenor-1", w0, f"; heard '{w0}'"); y, f0, w0, e0 = y0["EN-Alto-2"]
    print(f"  (the woman's line, untouched, not sent: against EN-Alto-2's other recordings {float(np.median(E['EN-Alto-2'] @ e0)):.2f}; real men {to(e0, men):.2f}, real women {to(e0, [m for m in women if m != 'EN-Alto-2']):.2f}; heard '{w0}')")
    for n, (src, lab, make, aim) in enumerate(plan, 2):
        y, f0, w0, e0 = y0[src]; c = voicecard(src, True); best = None
        for _ in range(tries):
            P = make(c); x, f2 = alter(y, f0, P); x = x / max(1e-9, np.abs(x).max()) * .7; e = embed(x); w = match(w0, heard(x))
            sc = (-float(np.median(E[src] @ e)) if aim == "self" else to(e, men) - to(e, women) if aim == "men" else to(e, women) - to(e, men)) + 2 * min(0, w - .9)  # the most different (or the most like the other sex) that keeps the words
            if best is None or sc > best[0]: best = (sc, P, x, f2, e, w)
        sc, P, x, f2, e, w = best; g = pitch(x, len(f0)); v = (g > 0) & (f2 > 0)
        say(n, lab, x, e, src, w0, f"; words {w:.0%} the same; pitch {np.median(np.abs(1200 * np.log2(g[v] / f2[v]))):.0f} cents from where it was moved to; sung around {note_name(69 + 12 * math.log2(np.median(f2[f2 > 0]) / 440))}; settings: {', '.join(f'{k_} {v_:+.1f}' for k_, v_ in P.items())}")


# The cast: clearly different real singers, each named by who stands behind the voice, to sing the same lines so that the difference between voices is
# what is heard. Any learned singer is a voice by its own name (--voice ES-Soprano-1); this is the list a retest sings, in this order.
CAST = [("ES-Soprano-1", "a woman: the Spanish soprano"), ("DE-Soprano-1", "a woman: the German soprano"), ("IT-Soprano-1", "a woman: the Italian soprano"), ("FR-Soprano-1", "a woman: the French soprano"),
        ("KO-Soprano-1", "a woman: a Korean soprano"), ("EN-Tenor-1", "a man: the English tenor"), ("ES-Bass-1", "a man: the Spanish bass"), ("DE-Tenor-1", "a man: the German tenor"), ("IT-Bass-1", "a man: an Italian bass"),
        ("FR-Tenor-1", "a man: the French tenor"), ("KO-Tenor-1", "a man: the Korean tenor"), ("EN-Alto-1", "a woman: the first English alto (heard so far as ana)"), ("EN-Alto-2", "a woman: the second English alto (heard so far as soft, belt, wisp)"),
        # NUS-48E: twelve people recorded singing English songs (sex by pitch and by the speaker model, which agree for all twelve)
        ("NUS-MCUR", "a woman: NUS-48E singer MCUR"), ("NUS-PMAR", "a woman: NUS-48E singer PMAR"), ("NUS-NJAT", "a woman: NUS-48E singer NJAT"), ("NUS-MPUR", "a woman: NUS-48E singer MPUR"), ("NUS-ADIZ", "a woman: NUS-48E singer ADIZ"), ("NUS-MPOL", "a woman: NUS-48E singer MPOL"),
        ("NUS-JTAN", "a man: NUS-48E singer JTAN"), ("NUS-ZHIY", "a man: NUS-48E singer ZHIY"), ("NUS-VKOW", "a man: NUS-48E singer VKOW"), ("NUS-JLEE", "a man: NUS-48E singer JLEE"), ("NUS-KENN", "a man: NUS-48E singer KENN"), ("NUS-SAMF", "a man: NUS-48E singer SAMF")]
CASTLINES = [("hold:A4:1 me:G4:0.5 close:E4:1.5 to/night:G4/A4:0.5/2.5", "hold me close tonight"), ("don't:A4:0.5 let:G4:0.5 go:E4:1 till:D4:0.5 the:E4:0.5 light:G4:2", "don't let go till the light")]


def cast(seeds=2, dl=False, bpm=128, only=None, sets=""):
    """The same two lines in every cast voice the model has learned, each in its singer's own octave, measured: words heard, whether the speaker model
    takes the take for its own singer (against all real singers analysed), and how far apart the cast's voices are from each other, beside how far
    apart the real singers are. One line in the research log. Files: models/own/renders/cast-STEP/ (or ~/Downloads with --downloads, for a retest)."""
    M = _models(); ck = M["acoustic"]; step = ck["step"]; out = os.path.expanduser("~/Downloads") if dl else f"{OWN}/renders/cast-{step}"; os.makedirs(out, exist_ok=True); E = {}
    for d in glob.glob(f"{FEAT}/*") + glob.glob(f"{FEATX}/*"):
        fs = sorted(glob.glob(f"{d}/*.emb.npy"))[::3]  # every analysed real singer with eight clips or more of these (it was 20 of every fifth: the NUS singers, 80 clips each, were left out and could not be "taken for their own singer")
        if "~" not in d and not os.path.basename(d).startswith(("T-", "H-", "WET-", "SP-")) and len(fs) >= 8: v = np.stack([np.load(f) for f in fs]).mean(0); E[os.path.basename(d)] = v / np.linalg.norm(v)
    who = [(s_, what) for s_, what in CAST if s_ in ck["spk"] and (not only or any(s_.startswith(o) for o in only))]; skip = [s_ for s_, _ in CAST if s_ not in ck["spk"]]; R = {}; tot = []
    print(f"cast at acoustic step {step}: {len(who)} of {len(CAST)} voices learned" + (f" (not yet: {', '.join(skip)})" if skip else ""), flush=True)
    for s_, what in who:
        V = voice(s_); c = voicecard(s_, True); med = 69 + 12 * math.log2(c["median_hz"] / 440) if c else 64.; ws = []; es = []
        for q in filter(None, sets.split(",")): k_, _, v_ = q.partition("="); V[k_] = float(v_) if isinstance(V.get(k_), float) else v_
        nt = np.concatenate([timeline([dict(y) for y in phrase(ln, bpm)], _durs())["note"] for ln, _ in CASTLINES]); V["oct"] = float(round((med - np.median(nt[nt > 0])) / 12))
        for k in range(seeds):
            xs = []
            for ln, words in CASTLINES: x, lead = perform(phrase(ln, bpm), V, k + 1); ws.append(match(words, heard(x))); xs.append(x)
            x = np.concatenate(xs); es.append(embed(x))
            if k == 0: sf.write(f"{out}/{'own model - cast - ' if dl else ''}{s_} ({what}).wav", np.stack([x, x], 1), SR, subtype="PCM_24")
        e = np.mean(es, 0); e /= np.linalg.norm(e); sim = {k: float(v @ e) for k, v in E.items()}; best = max(sim, key=sim.get) if sim else "?"
        R[s_] = dict(e=e, words=float(np.mean(ws)), own=sim.get(s_, float("nan")), best=best, oct=V["oct"]); tot.append(R[s_]["words"])
        print(f"  {s_:14s} {what:58s} words {R[s_]['words']:4.0%}; sounds like its singer {R[s_]['own']:.2f}; the speaker model's first guess: {best} ({sim.get(best, 0):.2f}){'' if best == s_ else '  <- not its own singer'}; octave {V['oct']:+.0f}", flush=True)
    ks = list(R); off = lambda S: float(np.mean([S[a] @ S[b] for i, a in enumerate(ks) for b in ks[i + 1:]])) if len(ks) > 1 else float("nan"); real = {k: E[k] for k in ks if k in E}
    apart = off({k: R[k]["e"] for k in ks}); rapart = float(np.mean([real[a] @ real[b] for i, a in enumerate(real) for b in list(real)[i + 1:]])) if len(real) > 1 else float("nan"); right = sum(R[k]["best"] == k for k in ks)
    line = (f"Cast at acoustic step {step} ({seeds} seeds, both hook lines, each voice in its own octave{', settings ' + sets if sets else ''}{', only ' + '/'.join(only) if only else ''}): {len(ks)} voices; words heard {np.mean(tot):.0%} on average (lowest {min(tot):.0%}: {min(R, key=lambda k: R[k]['words'])}); "
            f"{right} of {len(ks)} takes are taken for their own singer by the speaker model; the cast's voices are {apart:.2f} alike on average, the real singers behind them {rapart:.2f} (1 = the same voice: the nearer the first number is to the second, the more the voices differ as real people do).")
    print(line); logline("measure", line); return R


def setup():
    import subprocess
    os.makedirs(f"{OWN}/voc", exist_ok=True)
    if not os.path.exists(PY):
        subprocess.check_call(["uv", "venv", f"{OWN}/.venv", "--python", "3.12"]); subprocess.check_call(["uv", "pip", "install", "-p", f"{OWN}/.venv", "torch", "numpy", "scipy", "soundfile", "librosa", "praat-parselmouth", "cmudict", "faster-whisper"])
    if not glob.glob(f"{OWN}/voc/**/config.json", recursive=True):
        u = "https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.zip"
        subprocess.check_call(["curl", "-L", "-o", f"{OWN}/voc/pc.zip", u]); subprocess.check_call(["unzip", "-o", "-q", f"{OWN}/voc/pc.zip", "-d", f"{OWN}/voc"])
    print("ready. Next: put singing in TEMPORARY/own/data (see the top of research/voice/tools/own.py), then own.py prep, own.py train all")


if __name__ == "__main__":
    try:
        a = sys.argv[1:]; c = a[0] if a else ""
        opt = lambda k, d=None: (a[a.index(k) + 1] if k in a else d)
        if c == "write":
            sets = dict(x.split("=", 1) for x in opt("--set", "").split(",") if x)
            if set(sets) - set(VKEYS): raise ValueError(f"--set takes: {', '.join(VKEYS)}")
            write(a[1], opt("--voice"), opt("--stage", "net"), opt("--out"), sets)
        elif c == "perform":  # the performance of a score as data (and, with --guide, the plain rendered take sung from exactly it)
            sets = dict(x.split("=", 1) for x in opt("--set", "").split(",") if x)
            if set(sets) - set(VKEYS): raise ValueError(f"--set takes: {', '.join(VKEYS)}")
            write(a[1], opt("--voice"), "net", opt("--out"), sets, data=True, guide="--guide" in a)
        elif c == "try":
            x, syl, lead = attempt(a[1], a[2] if len(a) > 2 and not a[2].startswith("--") else "ana", a[3] if len(a) > 3 and not a[3].startswith("--") else "A3", f"{ROOT}/sounds/lab/own-v1-1.wav", opt("--stage", "net"))
            h = heard(x); pc = pitch_check(x, syl, lead); print(f"heard: {h} ({match(a[1], h):.0%}); pitch {pc[0]:.0f} cents off the note; sounds/lab/own-v1-1.wav")
        elif c == "voices":
            M = _models(); ck = M.get("acoustic")
            for k, v in voices().items(): print(f"{k}: {v}")
            print("singers learned:", ", ".join(ck["spk"]) if ck else "none yet", "| acoustic step", ck["step"] if ck else 0, "| pitch step", M["pitch"]["step"] if "pitch" in M else 0, "| sung with:", _use() or "the newest checkpoints")
            what = dict(CAST)  # every real singer the model in use has learned: sex, range, usual pitch, and who stands behind the voice (what casting reads)
            for nm in (ck["spk"] if ck else []):
                c = voicecard(nm) if "~" not in nm and not nm.startswith(("T-", "WET-")) else None
                if c: print(f"  {nm}: {c['sex']}, sings {note_name(c['range'][0])} to {note_name(c['range'][1])}, usually around {c['median_hz']:.0f} Hz ({note_name(69 + 12 * math.log2(c['median_hz'] / 440))})" + (f"; {what[nm]}" if nm in what else ""))
        elif c == "use":  # own.py use | use acoustic=NAME pitch=NAME | use newest | use device=cpu | use device=gpu
            if len(a) > 1:
                u = _use()
                if "newest" in a[1:]: u.pop("acoustic", None); u.pop("pitch", None); u.pop("set", None)
                for k, v in (x.split("=", 1) for x in a[1:] if "=" in x):
                    if k == "device": u.pop("device", None) if v in ("gpu", "mps", "auto") else u.update(device=v)
                    elif k in ("acoustic", "pitch") and os.path.exists(f"{CK}/{v}.pt"): u[k] = v
                    elif k in VKEYS and not isinstance(VKEYS[k], str): u.setdefault("set", {})[k] = float(v)  # a render default that goes with this pair, e.g. depth=.7
                    else: sys.exit(f"use: acoustic=NAME pitch=NAME (checkpoints in models/own/ckpt), device=cpu or device=gpu, or newest (not {k}={v})")
                json.dump(u, open(f"{CK}/use.json", "w"))
                logline("training", f"Renders that name no checkpoint now sing with {dict((k, v) for k, v in u.items() if k not in ('device', 'set')) or 'the newest checkpoints'}{' at ' + ', '.join(f'{k}={v:g}' for k, v in u['set'].items()) if u.get('set') else ''}, on {'the processor only' if u.get('device') == 'cpu' else 'the graphics chip'} (models/own/ckpt/use.json; `own.py use`).")
            u = _use(); print("renders sing with:", {k: v for k, v in u.items() if k != "device"} or "the newest checkpoints (acoustic.pt, pitch.pt)", "| on:", "the processor only" if u.get("device") == "cpu" else "the graphics chip")
        elif c == "cast": cast(int(opt("--seeds", 2)), "--downloads" in a, only=opt("--only", "").split(",") if opt("--only") else None, sets=opt("--set", ""))
        elif c == "check": check(a[1])
        elif c == "verify": verify(a[1] if len(a) > 1 else "ana", a[2] if len(a) > 2 else "A4")
        elif c == "data": D = Data(); D.nspk = 1024; D.nph = NPH; D.emb = True; D.shift = True; D.nsrc = len(SRCS); D.room = "--room" in a; D.scan((load_ck("acoustic") or {}).get("spk")); print(D.table())
        elif c == "prep": prep(int(opt("--workers", 2)), float(opt("--budget", 0)), "--invent" in a)
        elif c == "record": print("lines in data-record/:", record())
        elif c == "forget": forget("--yes" in a)
        elif c == "train":
            w = a[1] if len(a) > 1 and not a[1].startswith("--") else "all"; n = int(opt("--steps", 20000))
            if not os.environ.get("OWN_NOPREP"): prep(invent=False)
            for which in (["pitch", "acoustic"] if w == "all" else [w]): train(which, n if which == "acoustic" else max(2000, n // 4) if w == "all" else n, int(opt("--batch", 16)), int(opt("--frames", 256)), float(opt("--lr", 4e-4)), opt("--only"), opt("--as"), opt("--from"), "--grow" in a, {k: float(v) for k, v in (q.split("=") for q in opt("--share", "").split(",") if q)})
        elif c == "snap": snap(f"step{a[1]}", opt("--stage", "net"), opt("--downloads", False))
        elif c == "sweep": sweep(a[1], [x for x in a[2:] if not x.startswith("--")] or None)
        elif c == "demo": demo(a[1], a[2], a[3], a[4] if len(a) > 4 and not a[4].startswith("--") else "ana", opt("--out"))
        elif c == "round3": round3("--downloads" in a, int(opt("--tries", 5)))
        elif c == "people": people_check(a[1], "--downloads" in a)
        elif c == "setup": setup()
        else: raise ValueError(__doc__.split("\n\n")[0])
    except (ValueError, KeyError, OSError) as e: print(e, file=sys.stderr); sys.exit(1)
