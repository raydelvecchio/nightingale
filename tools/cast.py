"""The cast: who sings. Makes and keeps voice identities, each one a few clean seconds of a voice (cast/NAME/ref.wav) that the singing engines take as "sound like this person".
cast.py design NAME "a husky alto in her late twenties, warm, a little rasp, London accent" [n=6] [lang=english] [line="..."] [seed=0] [heat=0.9]
cast.py audition "description" [n=4]           four different options for one description; then: cast.py keep SLUG NUMBER NAME
cast.py fetch [SOURCE ...] [per=N]             real voices from open recordings (sources: vocalset ears gtsinger vctk ...; `cast.py sources` lists them)
cast.py add NAME FILE ["description"] [sex=..] [kind=speech|singing] [text="what is said"]   any clean recording becomes a voice (the best 5 to 15 s are cut out)
cast.py blend NEW A:0.6 B:0.4 [C:w ...] [n=4]  a new singer between existing ones (mixed as speaker embeddings, then spoken again by a cloning model)
cast.py invent NAME [female|male] [seed=N]     a new voice nobody described: a random mix of two or three cast voices of that sex
cast.py list [WORDS]   show NAME   pick "breathy soprano for a sad melodic drop" [n=5]   compare [NAME ...]   measure FILE   ref NAME   remove NAME   setup

A voice is a folder: ref.wav (44.1 kHz mono, 5 to 15 s, dry), ref.native.wav (the rate it was made or recorded at), embed.npy (speaker embedding), voice.json (description, how it was made, what was measured).
Every voice is measured, so the words about it are honest: pitch (median, range), brightness, breathiness (harmonics against noise), a nasality proxy, loudness,
and whether it is clean enough to clone (noise floor, clipping, room). A reference that is noisy or reverberant is refused: a cloning model copies the room too.
Other tools: `from cast import ref; ref("NAME")` gives dict(wav=path, text=what is said, sr=44100, ...), or run `cast.py ref NAME`.
"""
import glob, io, json, math, os, re, shutil, struct, subprocess, sys, time, zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CAST = f"{ROOT}/cast"; HOME = f"{ROOT}/models/cast"; PY = f"{HOME}/.venv/bin/python"
NEED = "mlx-audio==0.6.13 numpy==2.5.5 soundfile==0.14.0 librosa==1.0.1 scipy==1.18.1 kokoro-onnx==0.7.0 onnxruntime==1.32.0 pyworld==0.3.5 faster-whisper==1.2.1".split()
SPK_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"  # CAM++, the embedding Seed-VC and CosyVoice use for timbre
SPK = f"{HOME}/spk/campplus.onnx"
if __name__ == "__main__" and sys.argv[1:2] != ["setup"] and os.path.exists(PY) and os.path.realpath(sys.executable) != os.path.realpath(PY) and not os.environ.get("CAST_REEXEC"):
    os.environ["CAST_REEXEC"] = "1"; os.execv(PY, [PY, *sys.argv])  # the cast has its own environment (MLX, onnx), kept beside its models
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt, lfilter, resample_poly

SR = 44100; MSR = 24000  # the studio's rate; the rate everything is measured at (so made and recorded voices compare)
DESIGN, CLONE = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
# Reference lines: every vowel held somewhere, glides up and down, nasals, hisses and stops, said with energy. Long open vowels are what a singing model needs to hear.
LINES = dict(
    english=["Oh, I know we are flying so high tonight! Hey, hold on, feel the warm summer rain, and sing it loud with me: yeah, we are never coming down.",
             "Whoa, oh, my love, the blue moon is rising over the ocean. Shine on me, stay with me a while. Can you hear the music playing, far, far away?",
             "Hey, you! Come on, lift me up, higher and higher. I feel the fire burning in my soul, oh yeah, and I am not going home alone tonight."],
    spanish=["Ay, mi amor, esta noche volamos muy alto. Oye, ven aquí, siente la lluvia caer, y canta conmigo: ¡no vamos a parar jamás!"],
    portuguese=["Ai, meu amor, hoje a gente voa bem alto. Ei, vem cá, sente a chuva cair, e canta comigo: a gente não vai parar jamais!"],
    french=["Oh, mon amour, ce soir on vole si haut. Hé, viens là, écoute la pluie tomber, et chante avec moi : on ne s'arrêtera jamais !"],
    italian=["Oh, amore mio, stanotte voliamo in alto. Ehi, vieni qui, senti la pioggia cadere, e canta con me: non ci fermeremo mai!"],
    german=["Oh, meine Liebe, heute Nacht fliegen wir so hoch. Hey, komm her, fühl den warmen Regen, und sing laut mit mir: wir hören niemals auf!"],
    japanese=["ああ、今夜は空高く飛んでいこう。ねえ、こっちへ来て、あたたかい雨を感じて、一緒に歌おうよ、もう止まらない。"],
    korean=["오, 오늘 밤 우리는 높이 날아올라. 이리 와, 따뜻한 비를 느껴 봐, 나와 함께 크게 노래해, 우린 멈추지 않아."],
    chinese=["哦，今夜我们飞得好高。嘿，过来吧，感受温暖的夏雨，和我一起大声歌唱，我们永远不停下。"],
    russian=["О, любовь моя, сегодня ночью мы летим высоко. Эй, иди сюда, почувствуй тёплый дождь и пой со мной: мы никогда не остановимся!"])
NOTES = "C C# D D# E F F# G G# A A# B".split()
def note(hz): m = 69 + 12 * math.log2(hz / 440); return NOTES[round(m) % 12] + str(round(m) // 12 - 1)
def st(a, b): return 12 * math.log2(a / b)
def db(x): return 10 * np.log10(np.maximum(x, 1e-12))
def say(*a): print(*a, flush=True)


# ---------------------------------------------------------------- audio in and out
def load(path, sr=None):
    x, r = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1)
    return (x, r) if sr is None else (to(x, r, sr), sr)

def to(x, a, b):
    if a == b: return x.astype(np.float32)
    g = math.gcd(a, b); return resample_poly(x, b // g, a // g).astype(np.float32)

def kweight(x, sr):
    """ITU BS.1770 K weighting at any rate (a high shelf and a high pass)."""
    A, w, Q = 10 ** (4 / 40), 2 * math.pi * 1500 / sr, 1 / math.sqrt(2); al = math.sin(w) / (2 * Q); c = math.cos(w); s = 2 * math.sqrt(A) * al
    x = lfilter([A * ((A + 1) + (A - 1) * c + s), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - s)], [(A + 1) - (A - 1) * c + s, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - s], x)
    w = 2 * math.pi * 38 / sr; al = math.sin(w) / (2 * .5); c = math.cos(w)
    return lfilter([(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + al, -2 * c, 1 - al], x)

def lufs(x, sr):
    y = kweight(x, sr); n, h = int(.4 * sr), int(.1 * sr)
    if len(y) < n: return float(-.691 + db(np.mean(y ** 2) + 1e-12))
    p = np.array([np.mean(y[i:i + n] ** 2) for i in range(0, len(y) - n + 1, h)]); l = -.691 + db(p); p = p[l > -70]
    if not len(p): return -70.
    p = p[-.691 + db(p) > -.691 + db(p.mean()) - 10]; return float(-.691 + db(p.mean()))

def frames(x, n, h): k = 1 + max(0, (len(x) - n) // h); i = np.arange(n)[None] + h * np.arange(k)[:, None]; return x[i]


# ---------------------------------------------------------------- measuring a voice
def measure(x, sr, kind=None):
    """Everything the cast says about a voice comes from here. x is mono; it is measured at 24 kHz so a made voice and a recorded one are judged over the same band."""
    import librosa
    x = to(x, sr, MSR); x = x - x.mean(); peak = float(np.abs(x).max() + 1e-9); out = dict(seconds=round(len(x) / MSR, 2))
    # level over time: 10 ms steps
    h = MSR // 100; e = db(np.mean(frames(np.pad(x, h), 2 * h, h) ** 2, 1)); top = float(np.percentile(e, 95)); live = e > top - 30
    # pitch
    y = to(x, MSR, 16000); hop = 160
    f0, vf, vp = librosa.pyin(y, fmin=55, fmax=1100, sr=16000, frame_length=1024, hop_length=hop, fill_na=np.nan)
    v = np.isfinite(f0); n = min(len(v), len(e)); v = v[:n] & live[:n]; f0 = f0[:n]; e = e[:n]; live = live[:n]
    if v.sum() < 30: return dict(out, clean=dict(ok=False, why=["hardly any voiced sound"]))
    f = f0[v]; lo, med, hi = (float(np.percentile(f, q)) for q in (5, 50, 95)); m = 12 * np.log2(f / 440)
    jumps = float(np.mean(np.abs(np.diff(12 * np.log2(f0[1:][v[1:] & v[:-1]] / f0[:-1][v[1:] & v[:-1]]))) > 5)) if (v[1:] & v[:-1]).sum() else 0.
    out["pitch"] = dict(median_hz=round(med, 1), median=note(med), low=note(lo), high=note(hi), low_hz=round(lo, 1), high_hz=round(hi, 1), range_st=round(st(hi, lo), 1), move_st=round(float(np.std(m)), 2), voiced=round(float(v.sum() / max(1, live.sum())), 2), jumps=round(jumps, 3))
    # spectrum of the voiced frames (long-term average), 1024-point windows at 24 kHz
    N = 1024; F = frames(np.pad(x, N // 2), N, h)[:n] * np.hanning(N); P = np.abs(np.fft.rfft(F, axis=1)) ** 2; fr = np.fft.rfftfreq(N, 1 / MSR); L = P[v].mean(0)
    band = lambda a, b: float(db(L[(fr >= a) & (fr < b)].sum()))
    out["brightness"] = dict(centroid_hz=round(float((fr * L).sum() / L.sum())), tilt_db=round(band(2000, 8000) - band(80, 2000), 1), air_db=round(band(6000, 12000) - band(80, 6000), 1))
    # harmonics against noise: normalised autocorrelation at the pitch period (as Praat does), 40 ms windows at 16 kHz
    n2 = 640; G = frames(np.pad(y, n2 // 2), n2, hop)[:n]; G = (G - G.mean(1, keepdims=True)) * np.hanning(n2); nf = 2048
    ac = np.fft.irfft(np.abs(np.fft.rfft(G, nf, axis=1)) ** 2, axis=1)[:, :n2]; wa = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(n2), nf)) ** 2)[:n2]; ac = ac / (ac[:, :1] + 1e-12) / (wa / wa[0])
    hn = []; h12 = []; nas = []
    Z = np.abs(np.fft.rfft(G, nf, axis=1)); zf = np.fft.rfftfreq(nf, 1 / 16000)
    def amp(z, hz, w): a, b = np.searchsorted(zf, [hz - w, hz + w]); return 20 * math.log10(z[a:max(a + 1, b)].max() + 1e-9)
    for i in np.flatnonzero(v):
        T = 16000 / f0[i]; a, b = int(T * .85), min(n2 // 2, int(T * 1.15) + 1)
        if b <= a: continue
        r = min(.9999, max(1e-4, float(ac[i, a:b + 1].max()))); hn.append(10 * math.log10(r / (1 - r)))
        w = f0[i] * .2; h1 = amp(Z[i], f0[i], w); h12.append(h1 - amp(Z[i], 2 * f0[i], w))
        # nasality proxy: the strongest harmonic near the nasal resonance (200 to 350 Hz) against the strongest in the first formant region above it
        k = np.arange(1, int(1100 / f0[i]) + 1) * f0[i]; p0 = [amp(Z[i], q, w) for q in k if 200 <= q < 350]; a1 = [amp(Z[i], q, w) for q in k if 350 <= q < 1100]
        if p0 and a1: nas.append(max(p0) - max(a1))
    out["breathiness"] = dict(hnr_db=round(float(np.median(hn)), 1), h1h2_db=round(float(np.median(h12)), 1))
    out["nasality_db"] = round(float(np.median(nas)), 1) if len(nas) > 20 else None
    out["loudness"] = dict(lufs=round(lufs(x, MSR), 1), peak_db=round(20 * math.log10(peak), 1))
    out["clean"] = clean(x, e, v, top, peak, out)
    out["kind"] = kind or ("singing" if sung(f0, v) else "speech")
    return out

def sung(f0, v):
    """Singing holds notes: long voiced stretches whose pitch stays put once vibrato is averaged out. Speech glides and breaks all the time."""
    m = 12 * np.log2(np.where(v, f0, np.nan) / 440); still = 0
    for a in range(0, len(m) - 30, 5):
        s = m[a:a + 30]
        if np.isfinite(s).all(): still += np.ptp(np.convolve(s, np.ones(13) / 13, "valid")) < .8
    return still * 5 / max(1, len(m)) > .25  # share of the clip spent inside held notes

def clean(x, e, v, top, peak, out):
    """Is this safe to clone? Noise floor against the voice, clipping, and how long the sound hangs after the voice stops (the room)."""
    why = []; floor = float(np.percentile(e, 3)); voice = float(db(np.mean(10 ** (e[v] / 10)))); snr = voice - floor
    flat = np.abs(x) >= peak * .999; clip = float(np.mean(flat[1:] & flat[:-1])) if peak > .97 else 0.
    # the room: after the voice stops, how long until the level has dropped 25 dB. A dry voice does it in well under 100 ms.
    hi = top - 8; lo = top - 33; d = []; i = 6 if floor < lo - 3 else len(e)  # with a floor that high the fall cannot be seen
    while i < len(e) - 2:
        if e[i] < hi and (e[i - 6:i] >= hi).all():  # an ending after at least 60 ms of sound
            j = i; ok = True
            while j < len(e) and e[j] > lo:
                if e[j] >= hi + 2 or j - i > 60: ok = e[j] < hi + 2; break
                j += 1
            if j >= len(e): ok = False
            if ok: d.append((j - i) * 10 if e[min(j, len(e) - 1)] <= lo else 600)
            i = j
        i += 1
    d.sort(); decay = float(d[1] if len(d) >= 4 else d[0]) if d else None  # a room sets the fastest any ending can fall, so the quickest endings show it (second quickest, against a fluke)
    if snr < 30: why.append(f"noisy: the voice is only {snr:.0f} dB above the background")
    if clip > 1e-4: why.append(f"clipped: {clip * 100:.2f}% of samples are flat at the top")
    if decay is not None and decay > 180: why.append(f"reverberant: sound hangs {decay:.0f} ms after the voice stops")
    if out["pitch"]["jumps"] > .08: why.append("unsteady: the pitch breaks or jumps in more than 8% of voiced steps")
    if out["pitch"]["voiced"] < .3: why.append("mostly unvoiced: too little sung or spoken tone to clone")
    return dict(ok=not why, snr_db=round(snr, 1), clipped=round(clip, 5), decay_ms=None if decay is None else round(decay), why=why)



# ---------------------------------------------------------------- who is it: a speaker embedding
_s = {}
def fbank(y):
    """Kaldi filterbank features (80 mel bands, 25 ms windows every 10 ms at 16 kHz), mean removed: what the CAM++ speaker model was trained on."""
    F = frames(y, 400, 160).astype(np.float64); F = F - F.mean(1, keepdims=True); F = np.concatenate([F[:, :1] * .03, F[:, 1:] - .97 * F[:, :-1]], 1) * (.5 - .5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** .85
    P = np.abs(np.fft.rfft(F, 512, axis=1)[:, :256]) ** 2
    if "mel" not in _s:
        mel = lambda f: 1127 * np.log(1 + f / 700); e = np.linspace(mel(20), mel(8000), 82); f = mel(np.arange(256) * 16000 / 512); W = np.zeros((80, 256))
        for i in range(80): l, c, r = e[i:i + 3]; W[i] = np.clip(np.minimum((f - l) / (c - l), (r - f) / (r - c)), 0, None)
        _s["mel"] = W
    M = np.log(np.maximum(P @ _s["mel"].T, 1.19e-7)); return (M - M.mean(0)).astype(np.float32)

def embed(x, sr):
    """192 numbers that say who is speaking (CAM++), length 1. None if the model is not there."""
    if not os.path.exists(SPK): return None
    if "spk" not in _s:
        import onnxruntime as ort; o = ort.SessionOptions(); o.log_severity_level = 3; _s["spk"] = ort.InferenceSession(SPK, o, providers=["CPUExecutionProvider"])
    y = to(x, sr, 16000); y = y / (np.abs(y).max() + 1e-9) * .5
    if len(y) < 8000: return None
    v = _s["spk"].run(None, {"x": fbank(y)[None]})[0][0]; return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


# ---------------------------------------------------------------- words about a voice
REG = ["bass", "baritone", "tenor", "alto", "mezzo", "soprano"]
CENTRE = dict(speech=[88, 112, 145, 182, 215, 250], singing=[125, 170, 235, 320, 415, 520])  # median pitch (Hz) of each register, talking and singing
CENTRE["lively"] = [round(math.sqrt(a * b)) for a, b in zip(CENTRE["speech"], CENTRE["singing"])]  # the half-sung delivery a designed voice is asked for sits between the two
FEMALE = "woman female girl lady she her hers soprano mezzo alto contralto diva actress queen mother grandmother sister songstress".split()
MALE = "man male boy guy he his him tenor baritone bass countertenor father grandfather brother king crooner".split()
# word -> what it asks for, on the measured scales. bright: spectral tilt. breathy: weak harmonics, steep first harmonic. rough: weak harmonics without the steep first harmonic. power: flat tilt, pressed.
LEX = dict(
    bright=dict(bright=1, brilliant=1, crisp=.7, shiny=.7, sparkling=.8, piercing=1, sharp=.7, ringing=.7, hyperpop=.8, pop=.3, thin=.5, light=.4, glassy=.7, cute=.6, happy=.3, edgy=.5,
                dark=-1, warm=-.5, mellow=-.7, deep=-.6, rich=-.3, velvety=-.6, velvet=-.6, round=-.5, smoky=-.6, husky=-.4, sultry=-.5, sad=-.2, moody=-.4),
    breathy=dict(breathy=1, airy=1, whispery=1, whisper=1, whispering=1, soft=.5, intimate=.6, gentle=.5, delicate=.5, hushed=.8, dreamy=.6, ethereal=.7, sad=.3, sultry=.4, tender=.5, fragile=.6,
                 powerful=-.7, belter=-.8, belting=-.8, belt=-.8, strong=-.5, pressed=-.6, operatic=-.5, clear=-.4, punchy=-.5),
    rough=dict(husky=.7, raspy=1, rasp=1, gritty=1, grit=1, rough=1, gravelly=1, gravel=1, hoarse=1, smoky=.6, growl=1, growly=1, worn=.6, weathered=.7, angry=.5, aggressive=.5, rock=.4,
               smooth=-.7, pure=-.7, clean=-.5, clear=-.5, silky=-.7, sweet=-.4, angelic=-.7),
    power=dict(powerful=1, belter=1, belting=1, belt=1, big=.7, loud=.8, strong=.8, energetic=.6, gospel=.7, anthem=.7, epic=.7, aggressive=.7, angry=.6, rock=.4, soaring=.7,
               soft=-.8, gentle=-.7, quiet=-.8, intimate=-.7, whisper=-1, whispery=-1, breathy=-.5, hushed=-.9, delicate=-.6, tender=-.5, fragile=-.6))
AGES = dict(child=8, kid=9, childlike=9, teen=16, teenage=16, teenager=16, adolescent=15, young=23, youthful=20, girl=20, boy=20, adult=32, middle=45, mature=50, older=60, old=70, elderly=74, aged=70, grandmother=72, grandfather=72, veteran=58)
DEC = dict(teens=13, twenties=20, thirties=30, forties=40, fifties=50, sixties=60, seventies=70, eighties=80)
STOP = set("a an the and or of in on at to for with from by is are was her his their she he it its this that very quite little bit some slightly voice vocal vocals singer singing sings sing who as but not no so like sounding sounds sound style styled tone toned timbre accent accented year years old aged age late early mid".split())
words = lambda t: re.findall(r"[a-z0-9]+", t.lower().replace("hyper-pop", "hyperpop").replace("r&b", "rnb").replace("mezzo-soprano", "mezzo").replace("high-pitched", "high").replace("low-pitched", "low"))

def want(text):
    """Read a description: sex, age, register and how bright, breathy, rough and powerful it asks the voice to be (each -1 to 1, 0 when it does not say)."""
    w = words(text); o = dict(sex=None, age=None, reg=None, kind=None)
    f, m = sum(k in FEMALE for k in w), sum(k in MALE for k in w); o["sex"] = "female" if f > m else "male" if m > f else None
    for k in LEX: o[k] = float(np.clip(sum(LEX[k].get(q, 0) for q in w), -1, 1))
    a = re.search(r"(\d{1,2})[- ]?(?:year|yo\b|y\.?o\.?)", text.lower()); d = re.search(r"(early|mid|late)?[- ]?(" + "|".join(DEC) + ")", text.lower())
    if a: o["age"] = int(a[1])
    elif d: o["age"] = DEC[d[2]] + dict(early=2, mid=5, late=8).get(d[1], 5)
    else:
        g = [AGES[k] for k in w if k in AGES]; o["age"] = g[0] if g else None
    r = [REG.index(dict(contralto="alto", countertenor="alto").get(k, k)) for k in w if dict(contralto="alto", countertenor="alto").get(k, k) in REG and not (k == "bass" and ("drop" in w or "music" in w))]
    if r: o["reg"] = float(r[0]); o["sex"] = o["sex"] or ("female" if r[0] >= 3 else "male")
    elif o["sex"] or "high" in w or "low" in w or "deep" in w:
        up = ("high" in w) - ("low" in w or "deep" in w)
        if up or o["sex"]: o["reg"] = (dict(female=4, male=1).get(o["sex"], 2.5) + up * 1.) if up else None
    if o["age"] and o["age"] < 13: o["reg"] = 5.3
    s = sum(k in ("singer", "singing", "sung", "sings", "vocalist") for k in w) - sum(k in ("speaker", "spoken", "speech", "talking", "narrator") for k in w); o["kind"] = "singing" if s > 0 else "speech" if s < 0 else None
    return o

def place(med, kind):
    """Where a median pitch sits on the bass (0) to soprano (5) scale; fractions are in between."""
    c = np.log2(CENTRE[kind]); q = math.log2(med); return float(np.clip(np.interp(q, c, np.arange(6), left=(q - c[0]) / (c[1] - c[0]), right=5 + (q - c[5]) / (c[5] - c[4])), -1, 6))

def regname(pos, sex):
    i = int(np.clip(round(pos), 0, 5))
    if sex == "female" and i < 3: return "contralto"
    if sex == "male" and i > 2: return "countertenor"
    return REG[i]

# what real voices measure (median, spread), by kind and sex: filled by `cast.py norms` from the recorded voices in the cast. tilt_db, hnr_db, h1h2_db, nasality_db
NORM = dict(speech=dict(female=dict(tilt=(-13.0, 3.5), hnr=(13.5, 2.5), h1h2=(5.0, 3.5), nas=(2.0, 4.0)), male=dict(tilt=(-13.0, 3.5), hnr=(11.0, 2.5), h1h2=(1.5, 3.5), nas=(-3.0, 4.0))),
            singing=dict(female=dict(tilt=(-9.0, 4.0), hnr=(19.0, 4.0), h1h2=(5.0, 4.0), nas=(1.0, 4.0)), male=dict(tilt=(-7.0, 4.0), hnr=(17.0, 4.0), h1h2=(1.0, 4.0), nas=(-4.0, 4.0))))

def traits(m, sex, norm=None):
    """A measured voice on the same scales the words use: each is how far it sits from the middle of real voices of that kind and sex, in spreads."""
    n = (norm or NORM)[m.get("kind", "speech")][sex if sex in ("female", "male") else ("female" if m["pitch"]["median_hz"] > (165 if m.get("kind") != "singing" else 262) else "male")]
    z = lambda v, k: float(np.clip((v - n[k][0]) / n[k][1], -3, 3)); t, h, s = z(m["brightness"]["tilt_db"], "tilt"), z(m["breathiness"]["hnr_db"], "hnr"), z(m["breathiness"]["h1h2_db"], "h1h2")
    return dict(bright=t, breathy=(s - .5 * h - .5 * t) / 1.22, rough=(-h - s) / 1.41, power=(t - s) / 1.41, clear=h, nasal=z(m["nasality_db"], "nas") if m.get("nasality_db") is not None else 0.)

def tone(m, sex):
    t = traits(m, sex); o = []
    o.append("very bright" if t["bright"] > 1.4 else "bright" if t["bright"] > .6 else "dark" if t["bright"] < -1.3 else "warm" if t["bright"] < -.6 else "even")
    if t["breathy"] > 1.3: o.append("very breathy")
    elif t["breathy"] > .6: o.append("breathy")
    if t["rough"] > 1.3: o.append("rough")
    elif t["rough"] > .6: o.append("raspy")
    if t["clear"] > .7 and "breathy" not in " ".join(o): o.append("clear")
    if t["power"] > .9: o.append("pressed")
    elif t["power"] < -.9: o.append("soft")
    if t["nasal"] > 1.2: o.append("nasal")
    return o


# ---------------------------------------------------------------- the cast on disk
def names(): return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{CAST}/*/voice.json") if not os.path.basename(os.path.dirname(p)).startswith("_"))

def get(name):
    p = f"{CAST}/{name}/voice.json"
    if not os.path.exists(p): raise SystemExit(f"no voice '{name}' in the cast: `cast.py list` shows who is there")
    return json.load(open(p))

def ref(name):
    """For the engines: the reference of a cast voice. dict(wav=44.1k mono path, native=path at its own rate, text=what is said or sung, lang, kind, sex, pitch=median Hz)."""
    v = get(name); d = f"{CAST}/{name}"; n = f"{d}/ref.native.wav"
    return dict(name=name, wav=f"{d}/ref.wav", native=n if os.path.exists(n) else f"{d}/ref.wav", text=v.get("text"), lang=v.get("lang"), kind=v["measured"]["kind"], sex=v.get("sex"), pitch=v["measured"]["pitch"]["median_hz"], sr=SR)

def tidy(x, sr):
    """Cut the silence off both ends (a breath of room is left), fade the edges, set the level to -20 LUFS."""
    h = sr // 100; e = db(np.mean(frames(np.pad(x, h), 2 * h, h) ** 2, 1)); on = np.flatnonzero(e > np.percentile(e, 95) - 40)
    a = max(0, on[0] * h - int(.12 * sr)); b = min(len(x), (on[-1] + 1) * h + int(.2 * sr)); x = x[a:b].astype(np.float32).copy(); f = int(.01 * sr)
    x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f); g = 10 ** ((-20 - lufs(x, sr)) / 20); return x * min(g, .89 / (np.abs(x).max() + 1e-9))

def window(x, sr, lo=6., hi=13.):
    """The best 6 to 13 s of a longer recording: starts and ends in a pause, and holds the most voice."""
    if len(x) <= hi * sr: return [(0, len(x))]
    h = sr // 100; e = db(np.mean(frames(np.pad(x, h), 2 * h, h) ** 2, 1)); q = e < np.percentile(e, 95) - 32; cut = [0]; i = 0
    while i < len(q):
        if q[i]:
            j = i
            while j < len(q) and q[j]: j += 1
            if j - i >= 15: cut.append((i + j) // 2)
            i = j
        else: i += 1
    cut.append(len(q)); best = []
    for a in cut:
        b = [c for c in cut if lo * 100 <= c - a <= hi * 100]
        if b: c = b[-1]; best.append((float(np.mean(~q[a:c])) * (c - a), a * h, min(len(x), c * h)))
    best.sort(reverse=True); return [(a, b) for _, a, b in best[:4]] or [(0, int(hi * sr))]

def keep(name, x, sr, info, m=None):
    """Write a voice into the cast. x is the tidied reference at its own rate; info is everything known about where it came from."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name): raise SystemExit(f"a voice name is lower-case letters, digits, - and _: not '{name}'")
    m = m or measure(x, sr, info.get("kind")); d = f"{CAST}/{name}"; os.makedirs(d, exist_ok=True)
    for f in glob.glob(f"{d}/ref*.wav") + glob.glob(f"{d}/embed.npy"): os.remove(f)
    if sr != SR: sf.write(f"{d}/ref.native.wav", x, sr, subtype="PCM_24")
    sf.write(f"{d}/ref.wav", np.clip(to(x, sr, SR), -1, 1), SR, subtype="PCM_24"); e = embed(x, sr)
    if e is not None: np.save(f"{d}/embed.npy", e)
    sex = info.get("sex") or ("female" if m["pitch"]["median_hz"] > (165 if m["kind"] == "speech" else 262) else "male"); m["delivery"] = "sung" if m["kind"] == "singing" else "lively" if info.get("lively") else "plain"
    pos = place(m["pitch"]["median_hz"], "lively" if m["delivery"] == "lively" else m["kind"])
    v = dict(name=name, description=info.get("description", ""), sex=sex, sex_from="given" if info.get("sex") else "pitch", age=info.get("age"), lang=info.get("lang"), text=info.get("text"),
             register=regname(pos, sex), place=round(pos, 2), tone=tone(m, sex), made=info.get("made", {}), measured=m)
    if info.get("asked"): v["asked"] = info["asked"]
    json.dump(v, open(f"{d}/voice.json", "w"), indent=1, ensure_ascii=False); return v

def line(v):
    p = v["measured"]["pitch"]; b = v["measured"]["brightness"]; h = v["measured"]["breathiness"]
    return f"{v['name']:16s} {v['sex'][0]}{str(v['age'] or ''):>3s}  {v['measured']['kind'][:5]:6s} {v['register']:12s} {p['median']:>3s} ({p['low']}-{p['high']})  tilt {b['tilt_db']:6.1f}  hnr {h['hnr_db']:5.1f}  {', '.join(v['tone']):28s} {v['description'][:70]}"


# ---------------------------------------------------------------- making a voice from words
def room(least=12):
    """Other models share this computer's memory: do not load a big one when little is free."""
    try: p = int(re.search(r"(\d+)%", subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[-1])[1])
    except Exception: return
    if p < least: raise SystemExit(f"only {p}% of memory is free (other models are running): try again shortly")

def model(name):
    if name not in _s:
        room(); import contextlib
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from mlx_audio.tts.utils import load_model; _s[name] = load_model(name)
    return _s[name]

def speak(m, text, lang, seed, heat=.9, **k):
    import mlx.core as mx
    mx.random.seed(seed); cap = int(12.5 * min(24, 5 + len(text) * .13))  # stops a take that runs away
    return np.concatenate([np.array(r.audio) for r in m.generate(text=text, lang_code=lang, temperature=heat, max_tokens=cap, **k)]).astype(np.float32), m.sample_rate

ISO = dict(english="en", spanish="es", portuguese="pt", french="fr", italian="it", german="de", japanese="ja", korean="ko", chinese="zh", russian="ru")
def heard(x, sr, lang):
    """What a listener (Whisper) hears in the take, or None when Whisper is not installed."""
    try:
        if "ear" not in _s:
            from faster_whisper import WhisperModel; _s["ear"] = WhisperModel("small", device="cpu", compute_type="int8")
        return " ".join(s.text for s in _s["ear"].transcribe(to(x, sr, 16000), language=ISO.get(lang), beam_size=1)[0]).strip()
    except Exception: return None

def missed(said, got, lang):
    """Share of the words (characters, where words are not spaced) that did not come out."""
    cj = lang in ("japanese", "chinese", "korean"); f = (lambda t: re.findall(r"\w", t.lower())) if cj else (lambda t: re.findall(r"[^\W_]+", t.lower().replace("'", "")))
    a, b = f(said), f(got); d = list(range(len(b) + 1))
    for i, p in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, q in enumerate(b, 1): prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (p != q))
    return d[-1] / max(1, len(a))

HINT = {0: "a very deep, very low-pitched male voice", 1: "a low-pitched male voice", 2: "a light, fairly high male voice", 3: "a low-pitched female voice", 4: "a mid-range female voice", 5: "a high-pitched female voice"}
def instruct(desc, w):
    """What the voice-design model is told: the person's own words, the pitch their register word means, and a delivery a singing model can learn from (held open vowels, movement)."""
    soft = w["breathy"] > .3 or w["power"] < -.3; h = HINT.get(round(w["reg"])) if w["reg"] is not None and w["reg"] <= 5 else None
    how = "Gentle and close, but melodic: the vowels are drawn out and the pitch rises and falls, half sung." if soft else "Expressive and full of energy, half sung: long open vowels and wide pitch movement."
    return f"{desc.strip().rstrip('.')}. " + (f"It is {h}. " if h else "") + how + " Recorded close in a dry, silent studio."

def fit(m, w, sex):
    """How well a measured take answers the description (higher is better), with the misses spelled out. Used to choose between takes and written into voice.json."""
    t = traits(m, sex); s = 0.; miss = []
    if w["reg"] is not None:
        pos = place(m["pitch"]["median_hz"], "lively"); d = pos - w["reg"]; s -= 1.5 * max(0, abs(d) - .5)
        if abs(d) > 1: miss.append(f"asked for {regname(w['reg'], sex)}, the pitch sits {'higher' if d > 0 else 'lower'}: median {m['pitch']['median']} is {regname(pos, sex)} territory")
    for k in ("bright", "breathy", "rough", "power"):
        if abs(w[k]) > .25:
            s += w[k] * float(np.clip(t[k], -2, 2))
            if w[k] * t[k] < -.5: miss.append(f"asked for {'more' if w[k] > 0 else 'less'} {k}, measures {'less' if w[k] > 0 else 'more'} than most real voices")
    return s, miss

def takes(desc, n, lang, text, seed, heat, say_=say):
    """Design n takes of one description; each comes back tidied and measured: dict(x, sr, m, score, miss, ok, heard, seed)."""
    w = want(desc); sex = w["sex"]; ins = instruct(desc, w); md = model(DESIGN); out = []
    for i in range(n):
        x, sr = speak(md, text, lang, seed * 100 + i, heat, instruct=ins)
        if len(x) < sr * 2: continue
        x = tidy(x, sr); m = measure(x, sr, "speech"); c = dict(x=x, sr=sr, m=m, seed=seed * 100 + i, score=-99., miss=[], ok=False, heard=None, why=list(m["clean"]["why"]))
        if "pitch" in m:
            if not 4.5 <= m["seconds"] <= 16: c["why"].append(f"{m['seconds']:.0f} s long: a reference is 5 to 15 s")
            c["heard"] = heard(x, sr, lang); lost = missed(text, c["heard"], lang) if c["heard"] is not None else 0.
            if lost > .25: c["why"].append(f"garbled: {lost * 100:.0f}% of the words did not come out")
            e = [embed(x[:len(x) // 2], sr), embed(x[len(x) // 2:], sr)]; same = float(e[0] @ e[1]) if e[0] is not None and e[1] is not None else 1.
            if same < .45: c["why"].append("the voice changes partway through")
            c["score"], c["miss"] = fit(m, w, sex or ("female" if m["pitch"]["median_hz"] > 165 else "male")); c["score"] += min(0, (m["clean"]["snr_db"] - 45) / 15) - 4 * lost + (same - .7); c["ok"] = not c["why"]; c["lost"] = round(lost, 2); c["same"] = round(same, 2)
            p = m["pitch"]; say_(f"  take {i + 1}: {p['median']} ({p['low']}-{p['high']}) tilt {m['brightness']['tilt_db']} hnr {m['breathiness']['hnr_db']} h1h2 {m['breathiness']['h1h2_db']} snr {m['clean']['snr_db']:.0f} decay {m['clean']['decay_ms']} lost {lost:.2f} same {same:.2f} fit {c['score']:+.2f}" + ("" if c["ok"] else "  REFUSED: " + "; ".join(c["why"])))
        out.append(c)
    return out, w, ins

def design(name, desc, n=6, lang="english", text=None, seed=0, heat=.9):
    text = text or LINES.get(lang, [None])[0]
    if not text: raise SystemExit(f"no reference line for {lang}: give one with line=\"...\" ({', '.join(LINES)} have one)")
    say(f"designing '{name}': {desc}"); c, w, ins = takes(desc, n, lang, text, seed, heat); good = sorted((k for k in c if k["ok"]), key=lambda k: -k["score"])
    if not good: raise SystemExit("no take was clean enough to clone (see the lines above): try again with another seed=, or more takes with n=")
    b = good[0]; v = keep(name, b["x"], b["sr"], dict(description=desc, sex=w["sex"], age=w["age"], lang=lang, text=text, kind="speech", lively=True, asked={k: w[k] for k in w if w[k]} | dict(misses=b["miss"]),
                                                    made=dict(how="designed from the description", model=DESIGN, told=ins, seed=b["seed"], heat=heat, takes=len(c), clean_takes=len(good), heard=b["heard"], on=time.strftime("%Y-%m-%d"))), b["m"])
    say(line(v)); [say("  ! " + q) for q in b["miss"]]; return v

def audition(desc, n=4, lang="english", text=None, seed=None, heat=.95):
    """Several different voices for one description: more takes than asked for are made, the clean ones kept, and the n furthest apart as speakers chosen."""
    text = text or LINES.get(lang, [None])[0]; seed = int(time.time()) % 9000 if seed is None else seed; slug = "-".join(words(desc)[:5]) or "voice"; d = f"{CAST}/_auditions/{slug}"
    say(f"auditioning: {desc}"); c, w, ins = takes(desc, n * 2, lang, text, seed, heat); good = sorted((k for k in c if k["ok"]), key=lambda k: -k["score"])
    if not good: raise SystemExit("no take was clean enough to clone: try again")
    E = [embed(k["x"], k["sr"]) for k in good]; pick_ = [0]
    while len(pick_) < min(n, len(good)):  # furthest-point: each next option is the one least like those already chosen
        r = [j for j in range(len(good)) if j not in pick_]; pick_.append(max(r, key=lambda j: min(1 - float(E[j] @ E[i]) if E[j] is not None else 0 for i in pick_) + .05 * good[j]["score"]))
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d); say(f"\n{len(pick_)} options in {d}:")
    for i, j in enumerate(pick_, 1):
        k = good[j]; sf.write(f"{d}/{i}.wav", np.clip(to(k["x"], k["sr"], SR), -1, 1), SR, subtype="PCM_24"); sf.write(f"{d}/{i}.native.wav", k["x"], k["sr"], subtype="PCM_24")
        json.dump(dict(description=desc, lang=lang, text=text, told=ins, seed=k["seed"], heat=heat, heard=k["heard"], miss=k["miss"], want=w), open(f"{d}/{i}.json", "w"), ensure_ascii=False)
        p = k["m"]["pitch"]; sx = w["sex"] or ("female" if p["median_hz"] > 165 else "male"); say(f"  {i}: {regname(place(p['median_hz'], 'lively'), sx):10s} {p['median']} ({p['low']}-{p['high']})  {', '.join(tone(k['m'], sx)):24s} fit {k['score']:+.2f}  {d}/{i}.wav")
    say(f"keep one with: cast.py keep {slug} NUMBER NAME"); return slug

def keep_option(slug, i, name):
    d = f"{CAST}/_auditions/{slug}"
    if not os.path.exists(f"{d}/{i}.json"): raise SystemExit(f"no option {i} in {d}")
    j = json.load(open(f"{d}/{i}.json")); x, sr = load(f"{d}/{i}.native.wav"); w = j["want"]
    v = keep(name, x, sr, dict(description=j["description"], sex=w["sex"], age=w["age"], lang=j["lang"], text=j["text"], kind="speech", lively=True, asked={k: w[k] for k in w if w[k]} | dict(misses=j["miss"]),
                               made=dict(how="designed from the description, chosen at an audition", model=DESIGN, told=j["told"], seed=j["seed"], heat=j["heat"], heard=j["heard"], on=time.strftime("%Y-%m-%d")))); say(line(v)); return v


def opts(a):
    """Split command words into plain ones and key=value ones."""
    k = dict(q.split("=", 1) for q in a if re.match(r"^[a-z_]+=", q)); return [q for q in a if not re.match(r"^[a-z_]+=", q)], k

def main(a):
    cmd, (p, k) = (a[0] if a else "list"), opts(a[1:]); num = lambda key, d, f=int: f(k[key]) if key in k else d
    if cmd == "measure":
        for q in p: x, sr = load(q); say(q, json.dumps(measure(x, sr), indent=1))
    elif cmd == "design":
        if len(p) < 2: raise SystemExit('cast.py design NAME "description"')
        design(p[0], " ".join(p[1:]), num("n", 6), k.get("lang", "english"), k.get("line"), num("seed", 0), num("heat", .9, float))
    elif cmd == "audition": audition(" ".join(p), num("n", 4), k.get("lang", "english"), k.get("line"), num("seed", None), num("heat", .95, float))
    elif cmd == "keep": keep_option(p[0], int(p[1]), p[2])
    elif cmd == "ref": r = ref(p[0]); say(r["wav"] if "json" not in k else json.dumps(r))
    elif cmd == "list":
        for n in names():
            v = get(n)
            if all(q.lower() in json.dumps(v).lower() for q in p): say(line(v))
    else: raise SystemExit(__doc__)

if __name__ == "__main__": main(sys.argv[1:])
