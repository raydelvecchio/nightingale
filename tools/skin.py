"""The skin: a built guide vocal goes in, the same performance in a human voice comes out. Words, notes and timing stay; only who is singing changes.
skin.py render GUIDE.wav OUT.wav --voice REF.wav|NAME [--method seed-big|seed|match|nsf|bigvgan] [--steps 30] [--cfg 0.7] [--shift SEMITONES] [--seed N]
skin.py voices | check GUIDE.wav OUT.wav [--voice V] [--words "..."] | picture IN.wav OUT.png | paint IMAGE.png OUT.wav [--pitch GUIDE.wav|HZ]
  --method seed-big   the default, and the one to use: the person rated it 5. Seed-VC changes who is singing and makes the sound itself (its own sound stage, BigVGAN)
  --method seed       the person rated it 3. The same change of singer, then sung again by a second sound stage that follows the guide's exact note curve: the pitch is locked, the highs buzz. Also spelled seed-nsf
  The two names swapped on 27 December 2026: in notes written before then, "seed" is today's seed-big. `as=` on a sung line asks for seed-big by name (tools/steer.py)
Other methods: match = every guide frame replaced by the reference singer's nearest frames (no big model; loses words).
nsf / bigvgan = the guide straight through a sound stage alone (a control: it does not humanise); nsf with --voice also takes the singer's overall tone.
Everything lives in models/skin/ (its own Python and the downloaded weights); the output is stereo 44.1k 24-bit, the length of the guide and in time with it."""
import json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = f"{ROOT}/models/skin"; CK = f"{HOME}/ckpt"; PY = f"{HOME}/.venv/bin/python"
if os.path.exists(PY) and os.path.realpath(sys.prefix) != os.path.realpath(f"{HOME}/.venv"): os.execv(PY, [PY, os.path.abspath(__file__)] + sys.argv[1:])

os.environ.setdefault("TQDM_DISABLE", "1"); import warnings; warnings.filterwarnings("ignore")
import numpy as np, soundfile as sf, torch, librosa
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d as blur, median_filter

SR = 44100; HOP = 512; NFFT = 2048; NM = 128
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LO, HI = -11.52, 3.0  # the natural-log mel range a picture covers (black to white)
_m = {}


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True); m = x.mean(1)
    return (m if sr == SR else librosa.resample(m, orig_sr=sr, target_sr=SR)).astype("f4")


def save(path, y, n=None):
    """Stereo 44.1k 24-bit, cut or padded to n samples."""
    y = np.asarray(y, "f8")
    if n: y = np.pad(y, (0, max(0, n - len(y))))[:n]
    pk = np.abs(y).max(); y = y * min(1, .89 / pk) if pk > 0 else y
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); sf.write(path, np.stack([y, y], 1), SR, subtype="PCM_24")


def voice_path(v):
    for p in (v, f"{ROOT}/singers/{v}.wav", f"{ROOT}/singers/{v}", f"{HOME}/voices/{v}.wav"):
        if os.path.isfile(p): return p
    raise ValueError(f"no voice {v}: give a wav or one of `skin.py voices`")


def mel(x, fmin=0, fmax=None):
    """Log-mel the way HiFi-GAN vocoders are trained: 128 bands, a frame every 512 samples, frame i centred on sample i*512+256."""
    k = (fmin, fmax)
    if k not in _m: _m[k] = torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=NM, fmin=fmin, fmax=fmax)).float()
    y = torch.from_numpy(np.asarray(x, "f4"))[None]; p = (NFFT - HOP) // 2; y = torch.nn.functional.pad(y[None], (p, p), mode="reflect")[0]
    s = torch.stft(y, NFFT, HOP, NFFT, torch.hann_window(NFFT), center=False, return_complex=True).abs()
    return torch.log(torch.clamp(_m[k] @ s[0], min=1e-5))  # (128, T)


def pitch(x, n=None):
    """The sung note in Hz for every mel frame, 0 where there is no note."""
    f, v, _ = librosa.pyin(x.astype("f8"), fmin=62, fmax=1100, sr=SR, frame_length=2048, hop_length=HOP, center=True)
    f = np.where(v & np.isfinite(f), f, 0.)[:-1] if len(f) > 1 else f  # pyin frame i is centred on i*512; average neighbours to sit on i*512+256
    f = np.nan_to_num(f)
    if n: f = np.pad(f, (0, max(0, n - len(f))))[:n]
    return f.astype("f4")


def rmvpe():
    if "rm" not in _m:
        _m["rm"] = None
        if os.path.exists(f"{CK}/rmvpe.pt"): seedvc_path(); from modules.rmvpe import RMVPE; _m["rm"] = RMVPE(f"{CK}/rmvpe.pt", is_half=False, device=DEV)
    return _m["rm"]


def note(x, n=None):
    """The note curve handed to the models, per mel frame: RMVPE (steadier at note starts than pyin) when it is installed. `pitch` stays the independent measure."""
    if rmvpe() is None: return pitch(x, n)
    f = rmvpe().infer_from_audio(torch.from_numpy(librosa.resample(x, orig_sr=SR, target_sr=16000)), thred=0.03); n = n or len(x) // HOP
    t = (np.arange(n) * HOP + HOP / 2) / SR * 100; i = np.clip(np.round(t).astype(int), 0, len(f) - 1); v = f > 0
    if not v.any(): return np.zeros(n, "f4")
    f = np.where(f[i] > 0, np.exp(np.interp(t, np.flatnonzero(v), np.log(f[v]))), 0.); g = fill(f); md = median_filter(g, 7)
    return np.where((f > 0) & (np.abs(np.log2(g / md)) > .25), md, f).astype("f4")  # a lone frame a third of an octave off its neighbours is a tracking slip, not a note


def fill(f):
    """Carry the note through the gaps, so a vocoder never sees a jump to zero inside a word."""
    v = f > 0
    if not v.any(): return np.full_like(f, 220.)
    i = np.arange(len(f)); return np.exp(np.interp(i, i[v], np.log(f[v]))).astype("f4")


# ---- the vocoders: mel (+ pitch) -> sound

def nsf(m, f0):
    """openvpi pc-nsf-hifigan: sings a mel at the pitch it is told, even if the mel was drawn at another."""
    if "nsf" not in _m:
        sys.path.insert(0, f"{HOME}/nsf_code"); import models as M
        import glob; g, h = M.load_model(__import__("pathlib").Path(glob.glob(f"{CK}/nsf/*/model.ckpt")[0])); _m["nsf"] = g
    with torch.no_grad(): return _m["nsf"](m[None].float(), torch.from_numpy(fill(np.asarray(f0)))[None].float())[0, 0].numpy()


def bigvgan(m):
    """NVIDIA BigVGAN-v2 44 kHz: turns any mel picture into sound, pitch read from the picture itself."""
    if "big" not in _m:
        seedvc_path(); from modules.bigvgan import bigvgan as B
        g = B.BigVGAN.from_pretrained(f"{CK}/bigvgan", use_cuda_kernel=False); g.remove_weight_norm(); _m["big"] = g.eval().to(DEV)
    with torch.no_grad(): return _m["big"](m[None].float().to(DEV))[0, 0].cpu().numpy()


# ---- Seed-VC

def seedvc_path():
    if f"{HOME}/seed-vc" not in sys.path: sys.path.insert(0, f"{HOME}/seed-vc")


def whisper_encoder():
    """Only the listening half of whisper-small is needed, so only that half is kept on disk (encoder.safetensors)."""
    from transformers import WhisperConfig, WhisperFeatureExtractor
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    from safetensors.torch import load_file
    d = f"{CK}/whisper-small"; enc = WhisperEncoder(WhisperConfig.from_pretrained(d))
    if os.path.exists(f"{d}/encoder.safetensors"): sd = load_file(f"{d}/encoder.safetensors")
    else: sd = {k[14:]: v for k, v in load_file(f"{d}/model.safetensors").items() if k.startswith("model.encoder.")}
    enc.load_state_dict(sd); return enc.eval().to(DEV), WhisperFeatureExtractor.from_pretrained(d)


def seed_models():
    if "seed" in _m: return _m["seed"]
    import yaml; seedvc_path(); cwd = os.getcwd(); os.chdir(f"{HOME}/seed-vc")
    from modules.commons import build_model, load_checkpoint, recursive_munch
    from modules.campplus.DTDNN import CAMPPlus
    cfg = yaml.safe_load(open("configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")); mp = recursive_munch(cfg["model_params"]); mp.dit_type = "DiT"
    model = build_model(mp, stage="DiT"); model, _, _, _ = load_checkpoint(model, None, f"{CK}/seedvc_f0_44k.pth", load_only_params=True, ignore_modules=[], is_distributed=False)
    for k in model: model[k].eval().to(DEV)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
    camp = CAMPPlus(feat_dim=80, embedding_size=192); camp.load_state_dict(torch.load("campplus_cn_common.bin", map_location="cpu")); camp.eval().to(DEV)
    enc, fe = whisper_encoder(); os.chdir(cwd)

    def semantic(w16):  # (1, n) at 16 kHz, at most 30 s
        i = fe([w16[0].cpu().numpy()], return_tensors="pt", return_attention_mask=True, sampling_rate=16000)
        with torch.no_grad(): s = enc(i.input_features.to(DEV)).last_hidden_state.float()
        return s[:, :w16.size(-1) // 320 + 1]
    _m["seed"] = (model, semantic, camp, rmvpe()); return _m["seed"]


def f0_100(w16, rm):
    """Pitch 100 times a second from 16 kHz sound: RMVPE when it is installed, else pyin."""
    if rm is not None: return rm.infer_from_audio(w16, thred=0.03).astype("f4")
    f, v, _ = librosa.pyin(w16.cpu().numpy().astype("f8"), fmin=62, fmax=1100, sr=16000, frame_length=1024, hop_length=160, center=True)
    return np.where(v & np.isfinite(f), np.nan_to_num(f), 0.).astype("f4")


def embed(x, camp=None):
    """Who is singing, as 192 numbers (CAM++ speaker embedding)."""
    import torchaudio
    camp = camp or seed_models()[2]; w = torch.from_numpy(librosa.resample(x, orig_sr=SR, target_sr=16000))[None]
    f = torchaudio.compliance.kaldi.fbank(w, num_mel_bins=80, dither=0, sample_frequency=16000); f = f - f.mean(0, keepdim=True)
    with torch.no_grad(): return camp(f[None].to(DEV))[0].cpu().numpy()


def to_nsf(m):
    """A 0-22 kHz mel (BigVGAN's, Seed-VC's, a picture's) moved onto the 40 Hz-16 kHz bands the pitch-driven vocoder hears."""
    A = _m.setdefault("conv", librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=NM, fmin=40, fmax=16000) @ np.linalg.pinv(librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=NM)))
    return torch.from_numpy(np.log(np.maximum(A @ np.exp(np.asarray(m, "f8")), 1e-5))).float()


def seed(x, ref, steps=30, cfg=.7, shift=0., rnd=0, ref_s=12., voc="bigvgan", temp=1.):
    """Seed-VC singing conversion: whisper hears the words, the pitch curve is passed through, the reference gives the voice."""
    import torchaudio
    model, semantic, camp, rm = seed_models(); torch.manual_seed(rnd)
    from modules.audio import mel_spectrogram
    ma = dict(n_fft=NFFT, win_size=NFFT, hop_size=HOP, num_mels=NM, sampling_rate=SR, fmin=0, fmax=None, center=False)
    src = torch.from_numpy(x)[None].to(DEV); rf = torch.from_numpy(ref[:int(SR * ref_s)])[None].to(DEV)
    s16 = torchaudio.functional.resample(src, SR, 16000); r16 = torchaudio.functional.resample(rf, SR, 16000)
    S = []; t = 0
    while t < s16.size(-1): S.append(semantic(s16[:, max(0, t - 80000):t + 400000])[:, 250 if t else 0:]); t += 400000  # 25 s steps, 5 s of run-up
    S_alt = torch.cat(S, 1); S_ori = semantic(r16)
    m1 = mel_spectrogram(src, **ma); m2 = mel_spectrogram(rf, **ma)
    f = r16[0] - r16[0].mean(); fb = torchaudio.compliance.kaldi.fbank(r16.cpu(), num_mel_bins=80, dither=0, sample_frequency=16000); style = camp((fb - fb.mean(0, keepdim=True))[None].to(DEV))
    F_ori = torch.from_numpy(f0_100(r16[0], rm)).to(DEV)[None]; F_alt = torch.from_numpy(f0_100(s16[0], rm)).to(DEV)[None]
    if shift: F_alt = torch.where(F_alt > 1, F_alt * 2 ** (shift / 12), F_alt)
    fg = note(x, m1.size(2)) * 2 ** (shift / 12) if voc == "nsf" else None
    with torch.no_grad():
        cond = model.length_regulator(S_alt, ylens=torch.LongTensor([m1.size(2)]).to(DEV), n_quantizers=3, f0=F_alt)[0]
        prompt = model.length_regulator(S_ori, ylens=torch.LongTensor([m2.size(2)]).to(DEV), n_quantizers=3, f0=F_ori)[0]
        win = SR // HOP * 30 - m2.size(2); ov = 16; out = []; done = 0; prev = None
        while done < cond.size(1):
            c = torch.cat([prompt, cond[:, done:done + win]], 1); last = done + win >= cond.size(1)
            v = model.cfm.inference(c, torch.LongTensor([c.size(1)]).to(DEV), m2, style, None, steps, temperature=temp, inference_cfg_rate=cfg)[:, :, m2.size(-1):]
            w = nsf(to_nsf(v[0].float().cpu().numpy()), np.pad(fg[done:done + v.size(2)], (0, max(0, v.size(2) - len(fg[done:])))))  if voc == "nsf" else bigvgan(v[0].float())
            if prev is not None: k = ov * HOP; fo = np.cos(np.linspace(0, np.pi / 2, k)) ** 2; w[:k] = w[:k] * (1 - fo) + prev * fo
            if last: out.append(w); break
            out.append(w[:-ov * HOP]); prev = w[-ov * HOP:]; done += v.size(2) - ov
    return np.concatenate(out)


# ---- match: the reference singer's own frames, chosen by the guide

def cep(m, n=24):
    """What vowel or consonant a frame is, with pitch and loudness taken out (low mel cepstrum)."""
    from scipy.fft import dct
    c = dct(m.numpy().T, type=2, norm="ortho", axis=1)[:, 1:n]; return c * np.linspace(1, .5, n - 1)


def match(x, ref, shift=0., k=4, smooth=1.2):
    """kNN voice conversion on mel frames: each guide frame is swapped for the average of the k reference frames that sound most like it at a nearby pitch,
    loudness follows the guide, and a pitch-driven vocoder sings the result on the guide's note curve."""
    P = dict(fmin=40, fmax=16000); mg = mel(x, **P); mr = mel(ref, **P); fg = pitch(x, mg.shape[1]) * 2 ** (shift / 12); fr = pitch(ref, mr.shape[1])
    cg, cr = cep(mg), cep(mr); mu_g, sd_g = cg[fg > 0].mean(0), cg[fg > 0].std(0) + 1e-6; mu_r, sd_r = cr[fr > 0].mean(0), cr[fr > 0].std(0) + 1e-6
    a = (cg - mu_g) / sd_g; b = (cr - mu_r) / sd_r  # each voice against its own average, so the built voice's colour is not what is matched
    eg = mg.numpy().max(0); er = mr.numpy().max(0); live = er > er.max() - 6.5  # reference frames with someone singing
    out = np.zeros_like(mg.numpy()); R = mr.numpy()
    for voiced in (True, False):
        gi = np.flatnonzero((fg > 0) == voiced); ri = np.flatnonzero(((fr > 0) == voiced) & live)
        if not len(gi) or len(ri) < k: out[:, gi] = mg.numpy()[:, gi]; continue
        d = ((a[gi][:, None, :] - b[ri][None]) ** 2).mean(2)
        if voiced: d = d + .5 * np.abs(np.log2(fg[gi][:, None] / fr[ri][None]))  # prefer frames sung near the same note
        nn = np.argsort(d, 1)[:, :k]; out[:, gi] = R[:, ri[nn]].mean(2)
    out = blur(out, smooth, axis=1); out += (blur(eg, 1) - out.max(0))[None]  # the guide's loudness, frame by frame
    return nsf(torch.from_numpy(np.maximum(out, -11.52)), fg)


def tint(x, ref, shift=0.):
    """The control: the guide straight through the pitch-driven vocoder, each band moved to the reference singer's average level and spread. Words and delivery untouched."""
    P = dict(fmin=40, fmax=16000); mg = mel(x, **P).numpy(); fg = note(x, mg.shape[1])
    if ref is not None:
        mr = mel(ref, **P).numpy(); fr = pitch(ref, mr.shape[1]); g, r = mg[:, fg > 0], mr[:, fr > 0]; live = mg.max(0) > mg.max() - 9
        mg[:, live] = (mg[:, live] - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-6) * blur(r.std(1), 2)[:, None] + blur(r.mean(1), 1)[:, None]
    return nsf(torch.from_numpy(np.maximum(mg, -11.52)), fg * 2 ** (shift / 12))


# ---- commands

def lag_ms(a, b, span=.12):
    """How late b is against a, in ms, from their loudness outlines."""
    h = 44; n = min(len(a), len(b)) // h; e = lambda z: np.log(1e-4 + np.sqrt((z[:n * h].reshape(n, h) ** 2).mean(1)))
    ea, eb = e(a), e(b); ea, eb = np.diff(blur(ea, 3)), np.diff(blur(eb, 3)); L = int(span * SR / h); c = [np.dot(ea[max(0, -l):n - 1 - max(0, l)], eb[max(0, l):n - 1 + min(0, l)]) for l in range(-L, L + 1)]
    i = int(np.argmax(c)); d = 0.
    if 0 < i < 2 * L: d = .5 * (c[i - 1] - c[i + 1]) / (c[i - 1] - 2 * c[i] + c[i + 1] - 1e-12)
    return (i - L + d) * h / SR * 1000


def timing(a, b):
    """Does it sit where the guide sits? The overall offset, then every note start of the guide looked at on its own (ms, + is late):
    the worst one and the typical one. Starts are found in the guide; around each, the two sounds' rise (spectral flux, 1.5 ms steps) are slid over each other."""
    g = lag_ms(a, b); h = 64; n = min(len(a), len(b)); oa = librosa.onset.onset_strength(y=a[:n], sr=SR, hop_length=h, n_fft=1024); ob = librosa.onset.onset_strength(y=b[:n], sr=SR, hop_length=h, n_fft=1024)
    on = librosa.onset.onset_detect(onset_envelope=oa, sr=SR, hop_length=h, backtrack=False, delta=.15, wait=int(.12 * SR / h)); W = int(.1 * SR / h); L = int(.04 * SR / h); loc = []
    for o in on:
        if o < W + L or o > len(oa) - W - L: continue
        x = oa[o - W:o + W]; c = [float(x @ ob[o - W + l:o + W + l]) for l in range(-L, L + 1)]; i = int(np.argmax(c)); d = 0.
        if 0 < i < 2 * L: d = .5 * (c[i - 1] - c[i + 1]) / (c[i - 1] - 2 * c[i] + c[i + 1] - 1e-12)
        if c[i] > .3 * float(x @ x): loc.append((i - L + d) * h / SR * 1000)
    loc = np.array(loc if loc else [g])
    return dict(lag_ms=round(g, 1), starts_ms=round(float(np.median(loc)), 1), typical_ms=round(float(np.median(np.abs(loc))), 1), worst_ms=round(float(loc[np.argmax(np.abs(loc))]), 1), within10=f"{int((np.abs(loc) <= 10).sum())} of {len(loc)}")


def render(guide, out, voice, method="seed-big", steps=30, cfg=.7, shift=0., rnd=0, quiet=False):
    x = load(guide); t0 = time.time()
    if method in ("seed", "seed-nsf", "seed-big"): y = seed(x, load(voice_path(voice)), steps, cfg, shift, rnd, voc="bigvgan" if method == "seed-big" else "nsf")
    elif method == "match": y = match(x, load(voice_path(voice)), shift)
    elif method == "nsf": y = tint(x, load(voice_path(voice)) if voice else None, shift)
    elif method == "bigvgan": y = bigvgan(mel(x))
    else: raise ValueError("method is seed-big (the default, rated 5), seed (rated 3), match, nsf or bigvgan")
    y = np.pad(y.astype("f8"), (0, max(0, len(x) - len(y))))[:len(x)]; d = lag_ms(x, y)
    if abs(d) > 1 and abs(d) < 100: s = int(round(d * SR / 1000)); y = np.r_[y[s:], np.zeros(s)] if s > 0 else np.r_[np.zeros(-s), y[:s]]  # pull it back onto the guide
    slide = lambda z, ms: (lambda k: np.r_[z[k:], np.zeros(k)] if k > 0 else np.r_[np.zeros(-k), z[:len(z) + k]] if k < 0 else z)(int(round(ms * SR / 1000)))
    t = timing(x, y.astype("f4"))
    if 2 < abs(t["starts_ms"]) < 40 and int(t["within10"].split()[-1]) >= 4:  # the outlines agree but the note starts lean one way: put the starts on the guide's
        y2 = slide(y, t["starts_ms"]); t2 = timing(x, y2.astype("f4"))
        if t2["typical_ms"] < t["typical_ms"]: y, t = y2, t2
    y *= np.sqrt((x ** 2).mean() / max((y ** 2).mean(), 1e-12)); save(out, y, len(x))
    if not quiet: print(f"{out}: {method} {os.path.basename(voice_path(voice)) if voice else ''} {len(x) / SR:.1f}s in {time.time() - t0:.1f}s; timing against the guide: {t['lag_ms']:+.1f} ms overall (was {d:+.1f} before correction), note starts {t['typical_ms']:.1f} ms off on average, {t['within10']} within 10 ms{'' if t['typical_ms'] <= 10 else '  ! off the grid'}")
    return y


def cents(x, y, shift=0.):
    """Pitch kept? Median error in cents over frames both sing, the share within 50 cents, and the share of guide notes still sung."""
    n = min(len(x), len(y)); a = pitch(x[:n]); b = pitch(y[:n]); both = (a > 0) & (b > 0)
    if both.sum() < 5: return dict(cents=float("nan"), within50=0., sung=0.)
    c = 1200 * np.log2(b[both] / a[both]) - 100 * shift; o = 1200 * np.round(np.median(c) / 1200); c = c - o
    return dict(cents=float(np.mean(np.abs(c))), cents_median=float(np.median(np.abs(c))), within50=float((np.abs(c) < 50).mean()), sung=float(both.sum() / max((a > 0).sum(), 1)), octave=int(o // 1200))


def repo_py(code, *a):
    r = subprocess.run([f"{ROOT}/.venv/bin/python", "-c", code, *a], capture_output=True, text=True, env=dict(os.environ, HF_HUB_OFFLINE="1"), cwd=ROOT)
    return r.stdout.strip() or r.stderr.strip()[-300:]


def check(guide, out, voice=None, words=None):
    """Everything measured about one result: timing, pitch, words, whose voice, and what the ear says."""
    x, y = load(guide), load(out); info = sf.info(out); r = dict(file=out, form=f"{info.channels}ch {info.samplerate} {info.subtype}", same_length=abs(info.frames - sf.info(guide).frames) <= 1 if sf.info(guide).samplerate == SR else None)
    r.update(timing(x, y)); r.update({k: round(v, 3) for k, v in cents(x, y).items()})
    h = repo_py("import sys; sys.path.insert(0,'tools'); import soundfile as sf; from vocal import heard, match; x,_=sf.read(sys.argv[1]); h=heard(x.mean(1) if x.ndim>1 else x); print(h, '|', round(match(sys.argv[2], h),2) if sys.argv[2] else '')", out, words or "")
    r["heard"] = h
    if voice:
        cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)); rv = load(voice_path(voice)); e = embed(rv[:SR * 12])
        r["like_voice"] = round(cos(embed(y), e), 2); r["guide_like_voice"] = round(cos(embed(x), e), 2); r["voice_like_itself"] = round(cos(embed(rv[len(rv) // 2:]), embed(rv[:len(rv) // 2])), 2)
    e = repo_py("import sys; sys.path.insert(0,'tools'); import ear; ear.show(sys.argv[1:])", out); r["ear"] = [l.strip() for l in e.split("\n") if "human score" in l or l.lstrip().startswith("!")]
    print(json.dumps(r, indent=1)); return r


def voices():
    """The singers that can be put on, with the notes each recording covers."""
    import glob
    cache = f"{HOME}/voices.json"; C = json.load(open(cache)) if os.path.exists(cache) else {}
    for p in sorted(glob.glob(f"{ROOT}/singers/*.wav") + glob.glob(f"{HOME}/voices/*.wav")):
        n = os.path.basename(p)[:-4]
        if n not in C:
            x = load(p); f = pitch(x); f = f[f > 0]; C[n] = dict(seconds=round(len(x) / SR, 1), low=librosa.hz_to_note(np.percentile(f, 5)), mid=librosa.hz_to_note(np.median(f)), high=librosa.hz_to_note(np.percentile(f, 95))) if len(f) else dict(seconds=round(len(x) / SR, 1))
        v = C[n]; print(f"{n:5s} {v['seconds']:5.1f}s  sings {v.get('low', '?')} to {v.get('high', '?')}, mostly around {v.get('mid', '?')}")
    json.dump(C, open(cache, "w"))


def picture(wav, png, zoom=4):
    """Sound as an editable picture: time runs right (one column per 11.6 ms), pitch runs up (128 mel bands, low at the bottom), brightness is loudness.
    Saved 16-bit grey, each band `zoom` pixels tall, so it can be painted on in any image editor and turned back with `paint`."""
    from PIL import Image
    m = mel(load(wav)).numpy(); g = np.clip((m - LO) / (HI - LO), 0, 1)[::-1]; g = np.repeat(g, zoom, 0)
    Image.fromarray((g * 65535).astype(np.uint16)).save(png); print(f"{png}: {g.shape[1]} x {g.shape[0]} px, {g.shape[1] * HOP / SR:.2f}s")


def paint(png, wav, pitch_from=None, seconds=None):
    """A picture compiled to sound: any image is read as a mel spectrogram (see `picture`) and a neural vocoder sings it.
    With --pitch GUIDE.wav (or a number in Hz) the pitch-driven vocoder is used, so the note is exact whatever was drawn."""
    from PIL import Image
    im = Image.open(png); a = np.asarray(im.convert("I;16") if im.mode.startswith("I") else im.convert("L"), "f8"); a = a / (65535 if im.mode.startswith("I") else 255)
    T = int(round(seconds * SR / HOP)) if seconds else a.shape[1]
    if a.shape != (NM, T): a = np.asarray(Image.fromarray(a.astype("f4")).resize((T, NM), Image.BILINEAR if a.shape[0] % NM else Image.BOX), "f8")
    m = torch.from_numpy((a[::-1] * (HI - LO) + LO).copy()).float()
    if pitch_from:
        try: f = np.full(T, float(pitch_from), "f4")
        except ValueError: f = pitch(load(pitch_from), T)
        y = nsf(to_nsf(m.numpy()), f)
    else: y = bigvgan(m)
    save(wav, y); print(f"{wav}: {len(y) / SR:.2f}s from {png}")


def opts(a, **d):
    """--name value pairs after the plain arguments."""
    pos = []; i = 0
    while i < len(a):
        if a[i].startswith("--"): d[a[i][2:]] = a[i + 1]; i += 2
        else: pos.append(a[i]); i += 1
    return pos, d


if __name__ == "__main__":
    USE = "\n".join(__doc__.split("\n")[1:6])  # the two command lines and which method is which
    try:
        c = sys.argv[1] if len(sys.argv) > 1 else ""; p, o = opts(sys.argv[2:])
        if c == "render" and len(p) == 2 and (o.get("voice") or o.get("method") in ("nsf", "bigvgan")):
            render(p[0], p[1], o.get("voice"), o.get("method", "seed-big"), int(o.get("steps", 30)), float(o.get("cfg", .7)), float(o.get("shift", 0)), int(o.get("seed", 0)))
        elif c == "voices": voices()
        elif c == "check" and len(p) == 2: check(p[0], p[1], o.get("voice"), o.get("words"))
        elif c == "picture" and len(p) == 2: picture(p[0], p[1], int(o.get("zoom", 4)))
        elif c == "paint" and len(p) == 2: paint(p[0], p[1], o.get("pitch"), float(o["seconds"]) if "seconds" in o else None)
        else: raise ValueError(USE)
    except (ValueError, KeyError, OSError) as e: print(e, file=sys.stderr); sys.exit(1)
