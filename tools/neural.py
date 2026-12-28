"""The neural singer: sings scores in vocal.py's format, and the sound comes from models trained on real singers (DiffSinger voicebanks, run with ONNX Runtime).
neural.py write scores/NAME.txt [--voice V] [--align] [--again] [key=value ...] | serve [MINUTES] | fetch VOICE ... | voices | flat | try "words" [VOICE] [NOTE] [key=value ...] | timing FILE.wav SCORE [SOUND] | range [VOICE ...] | judge SET
The score decides every word, note and start time. The model decides what a singer would: how long each consonant is, how the pitch moves between notes, vibrato, breath, loudness and tone.
Voices live in models/svs/voices/NAME/ (an unpacked OpenUtau DiffSinger voicebank). A voice is NAME, NAME/COLOUR, or a blend NAME/soft:0.6+power:0.4. A voice this file knows a public source for
(KNOWN) is downloaded the first time it is asked for: `write` and `fetch` print one line saying which voice, how big and from where.
`write` is sung by bin/sing when that is built: engine/sing.c, this same singer in C, with the ONNX Runtime C library that setup.sh puts in models/ort. It writes the same files to the last byte,
starts in a fraction of the time and prints the same lines. This file stays the reference, and sings what bin/sing hands back: tight=1, --align, a voice taken from a recording, a voice whose files
changed since `flat` last wrote them down. NEURAL_C=0 keeps bin/sing out of it.
Fast by design: `write` sings each phrase once, keeps every sung phrase under a hash of all that decides its sound (.cache/sung) and never sings the same phrase twice, so changing one line of a
score sings that line only. `serve` keeps a singer loaded on this computer (127.0.0.1; bin/sing when it is built); `write` hands its job to it when one is up and sings in its own process when not. One line is printed per
sound with the seconds it took and what was reused. NEURAL_THREADS=n holds every model to n processor threads; NEURAL_GPU=0 keeps the sound stage off the graphics chip; --again (or NEURAL_KEEP=0) sings everything again.

Controls (after a take's own words in a score comment `# neural BODY = VOICE key=value ...`, or on the command line for every take):
  gender   -1..1   moves the size of the throat without moving the notes (negative: smaller, younger, brighter; positive: larger, darker)
  breath   dB      more or less air in the tone      tension  -1..1  pressed and belted, or relaxed      energy  dB  how hard it is sung      voicing  dB  how much of the sound is the folds
  speed    0.5..2  how quickly the mouth moves into each sound (consonants snap or drawl)
  keep     0.3..0.5  the share of a short note its vowel keeps (0.5, as the listener rated it: consonants are clipped). Lower, for the teacher's run clips only: consonants take up to real singers' lengths
  expr     0..1    how much the model's own pitch style (slides, vibrato) is used; 0 is plain
  tune     0..1    1 pulls every note's centre exactly onto the score; 0 leaves the model's own intonation. What it centres is the middle of the whole note, and a note runs on to the
                   next vowel: on a note that is half consonants ('left', 'shake') the consonants are centred and the vowel is thrown up to three semitones off
           vowel   the model's own intonation, with every note checked where it arrives (short for tune=0 near=35, or the `near` that is given)
  near     cents   0: off. Above 0, each note is read where it ARRIVES (see `arrives`: where the vowel and an l, m, n, r, w, y after it settle, not the slide in) after `tune`; a note that arrives further
                   than this from its written pitch is moved whole by the difference and joined smoothly to its neighbours. A shift, never a flattening: the slide in, the drift,
                   the vibrato and the release keep their shape and size, and a note that arrives within the limit is left exactly as it was sung. Meant for tune=vowel: after a
                   whole-note `tune` that threw a vowel off, the nearest settled stretch can be the slide's own shelf
  vib      0..2    scales the vibrato and wobble the model sang around each note
  air      0/1     take a breath before each phrase     steps  diffusion steps (20 as rated; more: cleaner, slower)     depth  0..1  how much the diffusion repaints
  draft    0/1     1: a quick first listen, about half the wait: 6 diffusion steps instead of 20. The words, notes and timing are the same; the tone has a little less fine detail (measured in research/voice/notes/fast.md)
  life     0..2    how much a held note lives (0: as the model left it). On notes over half a second: vibrato that starts small and deepens, loudness that swells, eases and falls away,
                   brightness that follows the loudness and the vibrato and never sits still, and (voices with breath and tension) air at the edges and a firmer tone at the peak
  rate     Hz      how fast the vibrato on held notes beats (0: the model's own, usually near 6; singers measured here: 4.8 to 5.9)
  push     ms every vowel is sung after the written beat (negative: ahead of it)
  tight    0..1    0 (default): sung once, as the model timed it, which measures as close to the beat as three passes do. 1: after singing, each vowel's real start is measured and the phrase is sung
                   again with the differences taken out (twice at most: three times the wait)
  pitch    model: the voicebank's own pitch model sings the notes (default) | notes: the plain notes, only smoothed | VOICE: another installed voice's pitch model sings them (a voice that
                   ships no pitch model borrows one this way by itself: LEND)
  key      semitones the model hears the song transposed by (the notes that come out stay the score's): reaches a voice's better register

The language of the words is not a control of a voice: it belongs to a line. `# lang=es` after a line of a score, or lang=es on the command line for every line that names none, has the
words read by that language's rules (tools/phones.py: one entry of LANG for each language; today es, Spanish) and sung with the voice's own sounds of it: the dictionary the voicebank ships
(dsdict-es.yaml) names them, and the bank's language number goes with them where it has one. English when absent, and nothing of English changes. A voice without those sounds does
not sing the line: one line says so and names the voices that have them (`voices` lists, for each voice, the languages it is sung in here). Where one of a voice's models lacks a sound the
others have (the pitch models of tiger, triton and canary have no tapped r), that model gets the nearest sound it has (LANG's `alt`: the flap of 'butter'), never the English sound of the same letter.
bin/sing hands a line in another language back to this file. Measured in research/voice/notes/spanish.md.

An accent belongs to a line too: `# accent=london` after a line of a score, or accent=london on the command line for every English line that names none. An accent is other sounds for the
same English words: its table in tools/phones.py (one entry of ACCENT for each: british, london, latin; NAME-light and NAME-full for less and more of it) rewrites each word's sounds after
the dictionary, and this file names them for the voice: an English sound, the stop in the throat where the voice has one (`q`), or a sound of another language the voice has (its Spanish e
for London's long a; every sound of the word for latin, which only a voice with Spanish sounds sings). The number of syllables never changes, so a line keeps its notes.
`neural.py accent NAME "words" [VOICE]` prints the sounds and which sound changed in which word. A line without an accent is sung exactly as before. bin/sing hands a line with an accent
back to this file. Measured in research/voice/notes/accents.md.
"""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SVS = f"{ROOT}/models/svs"
UP = f"{ROOT}/.cache/singer"  # a singer that stays loaded writes here: its port, then each file it was started from with that file's time, so one started from older code is never used
SUNG = f"{ROOT}/.cache/sung"  # every phrase as it was sung, under the hash of all that decides its sound (see stamp)
VERSION = 1  # raise it when the same phrase would come out sounding different: everything kept in SUNG is then sung again


def loaded(argv):
    """Hand a job to the singer that is already up, if one is: no start-up and no loading. Returns its exit status, or None when none is up, when it was started from files that have
    changed since (it is told to stop), or when it went away before it finished."""
    import socket
    try:
        port, *made = open(UP).read().split("\n"); fresh = all(os.path.exists(f"{ROOT}/{f}") and str(os.stat(f"{ROOT}/{f}").st_mtime_ns) == t for f, t in (m.split("\t") for m in made if m))
        c = socket.create_connection(("127.0.0.1", int(port)), timeout=2)
    except (OSError, ValueError): return None
    try:
        c.settimeout(None); c.sendall((("\t".join([os.getcwd(), *argv]) if fresh else "quit") + "\n").encode())
        for l in c.makefile("r", encoding="utf-8", errors="replace") if fresh else ():
            if l.startswith("\x1e"): st, _, err = l[1:].rstrip("\n").partition("\t"); err and print(err, file=sys.stderr); return int(st)
            sys.stdout.write(l); sys.stdout.flush()
    except (OSError, ValueError): pass
    return None


CC = "cc -O3 -ffast-math -mcpu=native -pthread -ffp-contract=off engine/sing.c -o bin/sing.new -lm -Imodels/ort/include models/ort/lib/libonnxruntime.1.32.0.dylib -Wl,-rpath,@executable_path/../models/ort/lib"


def csing():
    """bin/sing, this singer in C (engine/sing.c), built when it is missing or older than its source: the renderer's compiler line, the ONNX Runtime C library, and -ffp-contract=off so that its
    arithmetic rounds exactly as numpy's does. None when it is not to be used: NEURAL_C=0, no source, no library in models/ort (setup.sh fetches it), or a build that failed for this source."""
    import subprocess
    b, src, bad = f"{ROOT}/bin/sing", f"{ROOT}/engine/sing.c", f"{ROOT}/bin/sing.failed"
    if os.environ.get("NEURAL_C", "1") == "0" or not os.path.exists(src) or not os.path.exists(f"{ROOT}/models/ort/lib/libonnxruntime.1.32.0.dylib"): return None
    if not os.path.exists(b) or os.path.getmtime(b) < os.path.getmtime(src):
        if os.path.exists(bad) and os.path.getmtime(bad) >= os.path.getmtime(src): return None
        os.makedirs(f"{ROOT}/bin", exist_ok=True); r = subprocess.run(CC.split(), cwd=ROOT, capture_output=True, text=True)
        if r.returncode: open(bad, "w").write(r.stderr); print(f"  (bin/sing did not build, tools/neural.py sings: {(r.stderr.strip().splitlines() or ['no message'])[0]})", file=sys.stderr); return None
        os.replace(f"{ROOT}/bin/sing.new", b)
    return b


if __name__ == "__main__" and sys.argv[1:2] == ["write"]:  # the quick ways first, before anything heavy is loaded: a singer that is up (NEURAL_LOADED=0: never), then bin/sing (NEURAL_C=0: never)
    import subprocess
    _py = any(x.startswith("lang=") and x != "lang=en" or x.startswith("accent=") for x in sys.argv[2:])  # a language or an accent given for the whole call: this file sings it. (bin/sing hands such a job back, status 3; a singer loaded before it knew the word would call it a mistake)
    _b = None if _py else csing(); _st = loaded(sys.argv[1:]) if os.environ.get("NEURAL_LOADED", "1") != "0" and not _py else None
    if _st is None and _b: _st = subprocess.run([_b, *sys.argv[1:]]).returncode
    if _st in (0, 1): sys.exit(_st)  # sung, or the score is wrong. Anything else (3: bin/sing asks for this file; a crash): this file sings
THREADS = int(os.environ.get("NEURAL_THREADS", 0))  # processor threads for every model; 0: each model's own number (EACH)
EACH = dict(pitch=4, variance=4, acoustic=4, model=4)  # threads per model when NEURAL_THREADS does not say: with 4 a phrase takes half the time it takes with 2 and the samples are the same to the last bit; 6 gains 15% more and 8 nothing (research/voice/notes/fast.md)
GPU = os.environ.get("NEURAL_GPU", "")  # the sound stage (vocoder) on the graphics chip through CoreML: "1" always, "0" never, unset: only in a singer that stays loaded (setting it up costs 2 s once, then it is 4 to 8 times faster; the samples differ 64 dB under the voice)
WHO = "tools/neural.py"; NOGPU = set(); NOISY = {}
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(k, str(THREADS or 2))
try:
    import onnxruntime as ort, yaml, numba  # noqa: F401
except ImportError:  # the studio's own environment lacks something: use the one kept beside the models
    py = f"{SVS}/.venv/bin/python"
    if os.path.exists(py) and os.path.realpath(sys.executable) != os.path.realpath(py) and not os.environ.get("NEURAL_REEXEC"): os.environ["NEURAL_REEXEC"] = "1"; os.execv(py, [py, *sys.argv])
    raise
import numpy as np, soundfile as sf
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, sosfilt, resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phones import VOW, LANG, say, syllables, spell, about, tongue, home, accented, changed, accent as accent_rules
from vocal import phrase, degree, midi, match, TAKE, BODY, BODIES

SR = 44100
KEPT = dict(stop=.081, voiced=.058, fric=.104, glide=.093)  # the same, by kind of consonant, for a language other than English (phones.LANG's `kind`)
REAL = {**dict.fromkeys("P T K CH".split(), .081), **dict.fromkeys("B D G JH".split(), .058), **dict.fromkeys("S SH F TH HH Z ZH V DH".split(), .104), **dict.fromkeys("M N NG L R W Y".split(), .093)}  # seconds a real singer keeps each consonant beside a vowel under 90 ms (measured on the own model's singers, research/voice/LOG.md 12-28 02:41)
CTL = dict(gender=0., breath=0., tension=0., energy=0., voicing=0., speed=1., keep=.5, expr=1., tune=1., vib=1., air=1., steps=0, depth=0., key=0., cfg=0., push=0., tight=0., draft=0., life=1., rate=5.4, near=0., pitch="model", body="")
# which voice sings each of vocal.py's bodies, and what of the body's character is passed on. Filled from what is installed: see cast().
# Only banks recorded by native English singers are chosen automatically; the others (chiaki: Japanese and Chinese first, its English has an accent) sing when a score names them.
PREFER = dict(female=["azure", "leona"], male=["tiger", "canary"])
ACCENT = dict(tiger="English singer", canary="English singer", triton="English singer", leona="English singer", azure="English and Japanese", chiaki="Japanese and Chinese first: English with an accent",
              apollo="Brazilian singer, Portuguese first: English with an accent; no pitch model of its own", nishiren="English and Japanese", liee="Filipino singer: English, Tagalog and seven more recorded")
LEND = dict(apollo="tiger")  # a bank that ships no pitch model sings with this voice's pitch movement (plain notes measured as machine pitch); any other such bank borrows the first preferred voice installed
# Where each known voice is published, free and without an account (checked 12-28): who sings, the address, its size in bytes and SHA-256, the folder inside the archive that is the voice ("" for
# all of it), and the maker's page. A voice's own folder carries its maker's terms of use.
KNOWN = dict(
    azure=("a woman", "https://github.com/agentasteriski/azurecobaltsynth/releases/download/DS_v0.4.28/AC_beta_0.4.28.zip", 501887540, "72e9b63aa9cffb36764eb79d28fdd90bde6dc787a2d72a803d8858b0d25db29a", "", "github.com/agentasteriski/azurecobaltsynth"),
    tiger=("a man", "https://github.com/spicytigermeat/tiger_diffsinger/releases/download/v106/TIGER_DS_v106_PACK.zip", 555302285, "b19d498f46f05f58f049ec2ec0ee2b569a01a4fbda41667922d7c773f1196c19", "", "github.com/spicytigermeat/tiger_diffsinger"),
    leona=("a woman", "https://github.com/lottev1991/LotteV-Voicebank-Update-Repo/releases/download/v0.0.1b-leona/LEONA.-Ubasti-.AI.for.DiffSinger.BETA.zip", 535539404, "29cf0dd46164c7e71785af1cccad5bef2dea3d4a8003fe751f342aa652ff6446", "", "github.com/lottev1991/LotteV-Voicebank-Update-Repo"),
    canary=("a man", "https://github.com/spicytigermeat/canary_diffsinger/releases/download/v106/Canary_DS_v106_PACK.zip", 545141676, "92390f434691c00d10f5df9cbef2651477edfc33b43f7c21117d6a282104717d", "", "github.com/spicytigermeat/canary_diffsinger"),
    triton=("a man", "https://github.com/spicytigermeat/triton_diffsinger/releases/download/v106/TRITON_DS_v106_PACK.zip", 543327944, "b8cdccd261938647f947563ab44be59008d0491914b03199f55fd48d54fd690c", "", "github.com/spicytigermeat/triton_diffsinger"),
    chiaki=("a singer of several languages", "https://github.com/chiakich/OpenUtau-chiaki/releases/download/v1.4.0/OpenUtau-Chiaki-cli-linux-arm64.tar.gz", 565366993, "c28d08fef0993da3f0e790a7b3f73eb152d310f57e8d4ad24ac8ca391acab1de", "Singers/Chiaki", "github.com/chiakich/OpenUtau-chiaki"),
    apollo=("a man, a Brazilian baritone", "https://drive.usercontent.google.com/download?id=1KO7ysNMRjZ56Puso0iLUlbGiMQKiTE-a&export=download&confirm=t", 287496124, "42490ac887f9d0a85bc43f152431ca3c921c4b763559aca2ec29acbe1fe3fadd", "", "sites.google.com/view/cabaretike/downloads/apollo-diffsinger (the file 'Apollo DS 1.0 (TENSION).zip')"),
    nishiren=("a woman, a contralto", "https://github.com/Gardanana/Nishiren-AI-Diffsinger/releases/download/v2.1/Nishiren.Diffsinger.v2.1.Legacy.zip", 625060833, "4a78a1b8b07a656adade5341e81f771b2faa7249f238bc98eee6a97c65e7052d", "", "github.com/Gardanana/Nishiren-AI-Diffsinger"),
    liee=("a woman, a husky alto", "https://github.com/julieraptor/DIFFSINGER-LIEE-Immortal-Idol/releases/download/MM2.8/Diffsinger.LIEE.Immortal.Idol.MM.2.8.JubiLIEE.2025.1.1.zip", 609269753, "d9fd90e61186f6397c148e3817832bd547d1f13b2ba7ba3d812efe020328fa12", "", "github.com/julieraptor/DIFFSINGER-LIEE-Immortal-Idol"))
SHARED = dict(azure=("vocoders/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02", "https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep",
                     52760610, "ba7d43142d41f6900c8264b5662ca7125a50feb8760bb8b9615c61a8f5e6902e", "github.com/openvpi/vocoders"))  # a sound stage a voice needs and does not ship
MEASURED = dict(azure=(50, 83), tiger=(46, 65), leona=(54, 71), triton=(46, 67), apollo=(46, 63), nishiren=(44, 67))  # each one's comfortable range as `range` measured it (25 lines sung and listened to): `fetch` puts it beside the voice
GENDER = dict(azure=1.)  # how far `gender` may go: azure takes all of it, the others turn to noise beyond a little (tiger at 0.35), so they are held to 0.15
CHARACTER = dict(ana={}, leo={}, nox=dict(gender=.35), wisp=dict(breath=5., tension=-.4, energy=-2.), belt=dict(tension=.5, energy=3.))
ort.set_default_logger_severity(3)


# ---------------------------------------------------------------- voicebanks
def banks():
    """{name: folder holding the acoustic dsconfig.yaml} for everything unpacked under models/svs/voices."""
    out = {}; base = f"{SVS}/voices"
    for nm in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        for d, sub, fs in os.walk(f"{base}/{nm}"):
            if "dsconfig.yaml" in fs and os.path.basename(d) not in ("dsdur", "dspitch", "dsvariance", "dsvocoder"): out[nm] = d; break
    return out


class Bank:
    def __init__(self, name, path):
        self.name = name; self.path = path; self.cfg = self.conf(path); self.sess = {}; self.seed = None
        self.sub = {k: self.find(k) for k in ("dsdur", "dspitch", "dsvariance")}
        self.hop = self.cfg.get("hop_size", 512) / self.cfg.get("sample_rate", 44100); self.maps = {}
        info = {}
        for f in ("character.yaml",):
            if os.path.exists(f"{path}/{f}"): info = yaml.safe_load(open(f"{path}/{f}", encoding="utf-8", errors="replace")) or {}
        self.subbanks = {str(s.get("suffix") or s.get("color")): s for s in info.get("subbanks", []) if isinstance(s, dict)}
        self.colours = [self.short(s) for s in self.cfg.get("speakers", [])]

    @staticmethod
    def short(s): return os.path.splitext(os.path.basename(str(s)))[0]

    def conf(self, d):
        c = yaml.safe_load(open(f"{d}/dsconfig.yaml", encoding="utf-8", errors="replace")) or {}; c["_dir"] = d; return c

    def find(self, k):
        for d in (f"{self.path}/{k}", f"{os.path.dirname(self.path)}/{k}"):
            if os.path.exists(f"{d}/dsconfig.yaml"): return self.conf(d)
        return None

    def run(self, cfg, key, feed, seeded=False):
        """Run one model of the bank. feed holds every input any version might want; only the ones this model declares are sent, cast to the type and rank it asks for."""
        s = self.session(cfg, key, seeded); p = cfg[key]; d = {}
        for i in s.get_inputs():
            if i.name not in feed: raise ValueError(f"{self.name}: {os.path.basename(p)} wants '{i.name}', which neural.py does not know")
            t = dict(int64=np.int64, float=np.float32, bool=np.bool_, double=np.float64, int32=np.int32)[re.search(r"\((\w+)\)", i.type)[1]]; v = np.asarray(feed[i.name]).astype(t)
            d[i.name] = v.reshape([1] * len(i.shape)) if v.ndim == 0 or (v.size == 1 and len(i.shape) < v.ndim) else v
        try: got = s.run(None, d)
        except Exception:  # the graphics chip refused this length or this model: the processor sings it, now and from here on
            full = os.path.join(cfg["_dir"], p)
            if key != "model" or full in NOGPU: raise
            NOGPU.add(full); self.sess.pop((full, None), None); s = self.session(cfg, key, seeded); got = s.run(None, d)
        return dict(zip([o.name for o in s.get_outputs()], got))

    def session(self, cfg, key, seeded=False):
        p = os.path.join(cfg["_dir"], cfg[key]); seeded = seeded or noisy(p); k = (p, self.seed if seeded else None)  # any model that draws random numbers is loaded with the phrase's seed, so the same phrase comes out the same every time
        if k not in self.sess:
            if seeded:
                ort.set_seed(int(self.seed or 0) + 1)
                for old in [x for x in self.sess if x[0] == p]: del self.sess[old]  # one copy of each model in memory
            o = ort.SessionOptions(); o.log_severity_level = 3; o.intra_op_num_threads = THREADS or EACH.get(key, 2); o.inter_op_num_threads = 1
            gpu = key == "model" and GPU == "1" and p not in NOGPU and not noisy(p) and "CoreMLExecutionProvider" in ort.get_available_providers()
            try: self.sess[k] = ort.InferenceSession(p, o, providers=[*([("CoreMLExecutionProvider", dict(ModelFormat="MLProgram", MLComputeUnits="ALL"))] if gpu else []), "CPUExecutionProvider"])
            except Exception:
                if not gpu: raise
                NOGPU.add(p); return self.session(cfg, key, seeded)
        return self.sess[k]

    def tokens(self, cfg):
        """name -> number for one model, and the language numbers if it has them."""
        d = cfg["_dir"]
        if d not in self.maps:
            f = os.path.join(d, cfg["phonemes"]); ph = json.load(open(f, encoding="utf-8")) if f.endswith(".json") else {l.strip(): i for i, l in enumerate(open(f, encoding="utf-8")) if l.strip()}
            lg = json.load(open(os.path.join(d, cfg["languages"]), encoding="utf-8")) if cfg.get("languages") else {}
            self.maps[d] = (ph, lg)
        return self.maps[d]

    def english(self, cfg):
        """ARPAbet sound -> this bank's name for it."""
        ph, _ = self.tokens(cfg); out = {}; swap = {}
        for go in (0, 1):  # second round, only for a bank the plain names fail on: its own English dictionary renames sounds (`replacements`, as in liee: v is written w, w is L, t is t0)
            for a in [*VOW, *"P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y".split()]:
                for c in (f"en/{a.lower()}", a.lower(), a, f"en/{a}", *ALT.get(a, ())):
                    if swap.get(c, c) in ph: out[a] = swap.get(c, c); break
                else:
                    f = next((f for f in (f"{self.path}/dsdur/dsdict-en.yaml", f"{self.path}/dsdict-en.yaml") if os.path.exists(f)), None) if not go else None
                    swap = {str(r["from"]): str(r["to"]) for r in (yaml.safe_load(open(f, encoding="utf-8")) or {}).get("replacements") or []} if f else {}
                    if not swap: raise ValueError(f"{self.name} has no English sound for {a} (it knows: {' '.join(list(ph)[:80])} ...)")
                    out = {}; break
            else: return out
        return out

    def speaks(self, lang):
        """The bank's own dictionary for a language other than English (dsdict-LANG.yaml), or None. That file is what says the voice was made to sing the language."""
        return next((f for f in (*([f"{self.sub['dsdur']['_dir']}/dsdict-{lang}.yaml"] if self.sub.get("dsdur") else []), f"{self.path}/dsdict-{lang}.yaml") if os.path.exists(f)), None)

    def sounds(self, cfg, lang):
        """A language's sound -> this bank's name for it, for one model. English: `english`. Any other language of phones.LANG: through the bank's own dictionary for it, whose `replacements`
        rename the usual names of that language's sounds to the sounds this voice recorded for it (tiger sings the Spanish e as `ee`, the tapped r as `rs`); a sound the dictionary leaves alone
        is looked for as LANG/name and under its own name, then under the other names phones.LANG lists for it."""
        k = (cfg["_dir"], lang)
        if lang == "en":  # and Q, the stop in the throat, where this model has one: an accent may ask for it (phones.ACCENT)
            if k not in self.maps: ph, _ = self.tokens(cfg); self.maps[k] = dict(self.english(cfg), **{"Q": q for q in [next((c for c in ("en/q", "q") if c in ph), None)] if q})
            return self.maps[k]
        if k not in self.maps:
            ph, _ = self.tokens(cfg); L = tongue(lang); f = self.speaks(lang); out = {}
            if not f: raise ValueError(f"{self.name} has no {L['name']} sounds: it would sing {L['name']} words with an English mouth, so it does not sing them. Voices that have them: {', '.join(speakers(lang)) or 'none installed'}")
            swap = {str(r.get("from")): str(r.get("to")) for r in (yaml.safe_load(open(f, encoding="utf-8", errors="replace")) or {}).get("replacements") or [] if isinstance(r, dict)}
            for a in [*L["vowels"], *L["kind"]]:
                # the dictionary's own name; LANG/name; the plain name unless the dictionary renames it (then this voice's plain name is another sound: tiger's `r` is the English r,
                # and its pitch model, which has not the tapped `rs` its dictionary names, reads the tap as `dx`, the flap of 'butter'); the language's other names for it; the plain name last
                out[a] = next((x for x in (swap.get(a), f"{lang}/{a}", None if a in swap else a, *(y for c in L["alt"].get(a, ()) for y in (swap.get(c), f"{lang}/{c}", c)), a) if x and x in ph), None)
                if out[a] is None: raise ValueError(f"{self.name} has no {L['name']} sound for '{a}' in {os.path.basename(cfg['_dir'])}. Voices that have every one: {', '.join(v for v in speakers(lang) if v != self.name) or 'none installed'}")
            self.maps[k] = out
        return self.maps[k]

    def embed(self, cfg, mix, n):
        """The singer's colour for n frames: one of the bank's voices or a blend."""
        sp = cfg.get("speakers")
        if not sp: return None
        names = {self.short(s): s for s in sp}; e = 0; tot = 0
        for nm, w in (mix or [(next(iter(names)), 1.)]):
            k = nm if nm in names else next((x for x in names if x.lower().endswith(nm.lower()) or nm.lower() in x.lower()), None)
            if k is None:  # a sub-model without this colour sings in its first one
                k = next(iter(names))
            f = os.path.join(cfg["_dir"], names[k]); f = f if f.endswith(".emb") else f + ".emb"; e = e + w * np.fromfile(f, "<f4"); tot += w
        return np.tile((e / tot)[None, None], (1, n, 1)).astype("f4")


ALT = dict(AX=("ax",), HH=("h", "en/h"), ER=("er", "en/er", "ax r"), DX=("dx",))
_banks = {}


def bank(name):
    if name not in _banks:
        b = banks()
        if name not in b and name in KNOWN: fetch(name); b = banks()
        if name not in b: raise ValueError(f"no voice '{name}'. Voices: {', '.join(b) or 'none installed in models/svs/voices'}" + (f". These are fetched when asked for: {', '.join(k for k in KNOWN if k not in b)}" if set(KNOWN) - set(b) else ""))
        _banks[name] = Bank(name, b[name])
    return _banks[name]


def speakers(lang):
    """The installed voices that have their own sounds for a language: a dictionary for it, and every sound of the language in every one of their models."""
    out = []
    for nm in banks():
        try:
            b = bank(nm)
            if lang != "en" and not b.speaks(lang): continue
            for cfg in (b.cfg, *(c for c in b.sub.values() if c)): b.sounds(cfg, lang)
            out.append(nm)
        except (ValueError, OSError, KeyError): pass
    return out


def spoken(syl, spec, told=None):
    """A phrase in the sounds of the accent its line names, as this voice has them (phones.accented; a sound counts as had when every one of the voice's models has it). The phrase
    itself when the line names no accent. told: a list that receives what was changed in which word."""
    if not any(y.get("accent") for y in syl): return syl
    if reference(spec): raise ValueError("an accent is sung with a voicebank's own sounds: a voice made from a recording has none to choose from")
    b = voice(spec)[0]; A = accent_rules(next(y["accent"] for y in syl if y.get("accent")))[0]
    def has(s, l):
        try: return s == "AX" or all(s in b.sounds(cfg, l) for cfg in (b.cfg, *(q for q in b.sub.values() if q)))
        except ValueError: return False
    try: return accented(syl, has, told)
    except ValueError as e: raise ValueError(f"{b.name}: {e}." + (f" Voices that have them: {', '.join(speakers(A['into'])) or 'none installed'}" if A.get("into") else ""))


def accents():
    """The accents a line may name (phones.ACCENT)."""
    import phones
    return list(phones.ACCENT)


def tongue_of(syl):
    """The language a phrase is in: phrase() writes it on every syllable of a line that is not English."""
    return next((y["lang"] for y in syl if y.get("lang")), "en")


def voice(spec):
    """'tiger', 'tiger/soft', 'tiger/soft:0.6+power:0.4' -> (bank, [(colour, weight)] or None)."""
    nm, _, col = spec.partition("/"); b = bank(nm)
    if not col: return b, None
    mix = [(c.partition(":")[0], float(c.partition(":")[2] or 1)) for c in col.split("+")]
    for c, _ in mix:
        if not any(c.lower() in x.lower() for x in b.colours): raise ValueError(f"{nm} has no colour '{c}'. Colours: {', '.join(b.colours)}")
    return b, mix


def cast(body, own=None):
    """The voice and controls for one of vocal.py's bodies: women's bodies get a woman's voice, men's a man's, and the body's character (airy, belted, deep) is passed on."""
    have = banks(); V = {**BODY, **BODIES.get(body, {}), **(own or {})}; sex = "female" if V["mouth"] > 1.08 else "male"
    nm = next((v for v in PREFER[sex] if v in have), None) or next((v for v in PREFER["male" if sex == "female" else "female"] if v in have), None) or next(iter(have), None)
    if nm is None: nm = PREFER[sex][0]  # nothing is installed yet: the usual voice for this body, fetched when it is first sung
    c = dict(CHARACTER.get(body, {}))
    if body not in CHARACTER: c = dict(breath=round((V["breath"] - .3) * 8, 1), tension=round((.58 - V["open"]) * 3, 2), gender=round((1.0 if sex == "male" else 1.17) - V["mouth"], 2) * 3)
    return nm, c


# ---------------------------------------------------------------- one phrase
def frames(t, hop): return int(round(t / hop))


def val(k, v):
    """A control's value as it is written in a score or a command: a number, but for the names of `pitch` and `body`, the one named setting of `tune`, and a line's language."""
    return v if k in ("pitch", "body", "lang", "accent") or (k, v) == ("tune", "vowel") else float(v)


# tools/steer.py and tools/ear.py take `arrives` from this file's TEXT (loading the singer to borrow it costs seconds on every render): keep it free-standing, using nothing but numpy as np
# and its own arguments, and keep `def arrives(` at the start of a line with no decorator.
def arrives(p, m, hop):
    """Where a note arrives, in semitones from its written pitch m: the one reading of 'is this note on pitch' (research/voice/notes/fast.md has it in words, for a recorded sound too).
    p: the pitch, in note numbers, frame by frame (hop seconds apart) over the note's sung part: the syllable's vowel and the l, m, n, ng, r, w, y straight after it.
    A long sung part (0.55 s or more): the middle value of its 25 to 90%, which a slide in, a fall away and vibrato do not move. A shorter one: among the stretches of 58 ms whose pitch stays
    inside 30 cents (the singer has settled), the one nearest the written note, because a slow slide in can rest on a shelf of its own on the way; when no stretch is that calm, the calmest."""
    n = len(p)
    if n >= int(.55 / hop + .5): c0 = int(n * .25); return float(np.median(p[c0:max(int(n * .9), c0 + 1)])) - m
    w = min(max(3, int(.058 / hop + .5)), n); best = None
    for q in range(n - w + 1):
        r = float(p[q:q + w].max() - p[q:q + w].min()); o = float(np.median(p[q:q + w])) - m; k = (0, abs(o)) if r < .30 else (1, r)
        if best is None or k < best[0]: best = (k, o)
    return best[1]


def settle(C):
    """Named settings become the numbers they stand for: tune=vowel is tune=0 with near=35 (or the `near` that was given)."""
    if C["tune"] == "vowel": C["tune"] = 0.; C["near"] = C["near"] or 35.
    return C


def noisy(p):
    """Does this model draw random numbers itself (the hiss inside some sound stages)? Then it must be loaded anew for every phrase, or the same phrase would not come out the same twice."""
    import mmap
    if p not in NOISY:
        with open(p, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m: NOISY[p] = m.find(b"RandomNormal") >= 0 or m.find(b"RandomUniform") >= 0
    return NOISY[p]


def fresh(spec):
    """Forget the random-number generators the loaded models carry from earlier phrases (this voice's and any voice that lent its pitch), so this phrase is sung exactly as a newly started
    singer would sing it. That is what lets a phrase be kept under its stamp: the same words, notes, controls and seed give the same samples whatever was sung before, in this process or a loaded one."""
    if reference(spec): return
    voice(spec)
    for b in _banks.values():
        for k in [k for k in b.sess if k[1] is not None]: del b.sess[k]


def perform(syl, spec, seed=1, lead=.6, tail=.5, sketch=False, **ctl):
    """One singer, one phrase (the syllables phrase() returns). Returns audio that starts `lead` seconds before the first beat, so the breath and first consonant fit, and the lead."""
    if reference(spec): return croon(syl, reference(spec), seed, lead, tail, **ctl)
    C = settle(dict(CTL, **ctl)); b, mix = voice(spec); b.seed = int(seed); hop = b.hop; A = b.cfg; shift = float(C["key"]); lang = tongue_of(syl); K = about(lang); Ks = {lang: K}
    of = lambda p: (lambda s_, l_: (s_, l_, Ks.get(l_) or Ks.setdefault(l_, about(l_))))(*home(p, lang))  # (a sound's own name, its language, what is known of that language's sounds): an accent may borrow one (`es:o` in an English line)
    if C["draft"] and not C["steps"]: C["steps"] = 6  # a first listen: the three diffusion models take 6 steps instead of 20
    # ---- the sounds, in groups that each start on a vowel: the consonants that follow belong to it, up to the next vowel. The first group is silence (and a breath) and the first consonants.
    G = []; t0 = -lead; pre = ["SP"]
    for i, y in enumerate(syl):
        if i == 0 or y["t"] - (syl[i - 1]["t"] + syl[i - 1]["d"]) > .06:
            if i: G.append(dict(ph=[syl[i - 1]["v"], *syl[i - 1]["co"]], a=syl[i - 1]["t"], m=syl[i - 1]["notes"][0][0], own=[i - 1] * (1 + len(syl[i - 1]["co"])))); t0 = syl[i - 1]["t"] + syl[i - 1]["d"]
            G.append(dict(ph=["SP", *(["AP"] if C["air"] and y["t"] - t0 > .45 else []), *y["on"]], a=t0, m=y["notes"][0][0], rest=1)); G[-1]["own"] = [None] * (len(G[-1]["ph"]) - len(y["on"])) + [i] * len(y["on"])
        else: G.append(dict(ph=[syl[i - 1]["v"], *syl[i - 1]["co"], *y["on"]], a=syl[i - 1]["t"], m=syl[i - 1]["notes"][0][0], own=[i - 1] * (1 + len(syl[i - 1]["co"])) + [i] * len(y["on"])))
    y = syl[-1]; end = y["t"] + y["d"]; G.append(dict(ph=[y["v"], *y["co"]], a=y["t"], m=y["notes"][0][0], own=[len(syl) - 1] * (1 + len(y["co"])))); G.append(dict(ph=["SP"], a=end, m=y["notes"][-1][0], rest=1, own=[None]))
    for g, v in zip([g for g in G if not g.get("rest")], weak(syl) if lang == "en" else []):  # the small 'uh' is an English sound
        if v: g["ph"][0] = "AX"
    edge = [frames(g["a"] + lead, hop) for g in G] + [frames(end + tail + lead, hop)]
    for k in range(1, len(edge)): edge[k] = max(edge[k], edge[k - 1] + len(G[k - 1]["ph"]))  # every sound gets at least a frame
    wdur = np.diff(edge); N = int(edge[-1]); names = [p for g in G for p in g["ph"]]; wdiv = [len(g["ph"]) for g in G]

    def tok(cfg):
        ph, lg = b.tokens(cfg); nm = []; ln = []; en = {}
        for p in names:  # each sound under this model's own name for it, and the number of the language it is a sound of: a voice trained on several languages is told which one each sound belongs to
            if p in ("SP", "AP"): nm.append(p if p in ph else "SP"); ln.append(0); continue
            s_, l_ = home(p, lang); e_ = en.get(l_) or en.setdefault(l_, b.sounds(cfg, l_))
            nm.append(("en/ax" if "en/ax" in ph else "ax" if "ax" in ph else e_["AH"]) if s_ == "AX" else e_[s_]); ln.append(lg.get(l_, 0))
        return dict(tokens=[[ph[p] for p in nm]], languages=[ln])

    # ---- how long each sound lasts: the model's own sense of it, fitted so every vowel starts exactly on its note
    D = b.sub["dsdur"]
    if D:
        f = tok(D); f.update(word_div=[wdiv], word_dur=[wdur]); e = b.run(D, "linguistic", f)
        pm = [[0 if p in ("SP", "AP") else g["m"] + shift for g in G for p in g["ph"]]]
        f.update(e, ph_midi=pm, spk_embed=b.embed(D, mix, len(names))); pred = np.maximum(b.run(D, "dur", f)["ph_dur_pred"][0], .5)
    else: pred = np.concatenate([[max(1., w - 6. * (n - 1))] + [6.] * (n - 1) for w, n in zip(wdur, wdiv)])
    if C["speed"] != 1:  # consonants take less or more of the time; vowels and silences absorb the difference
        pred = np.array([d if p in ("SP", "AP") or of(p)[0] in of(p)[2]["vowels"] else d / C["speed"] for p, d in zip(names, pred)])
    dur = []; i = 0
    for g, w, n in zip(G, wdur, wdiv):
        p = pred[i:i + n].copy(); i += n
        if n > 1:  # the first sound of a group (its vowel or its silence) stretches; the consonants keep the length the model gave them unless there is no room
            if C["keep"] < .5 and g["ph"][0] not in ("SP", "AP") and w * hop < .26:  # the teacher's run clips (research/voice/tools/teach.py): on a short note each consonant takes up to the length real singers keep beside a short vowel, and the vowel gives way, down to `keep` of the note and never under 40 ms; two consonants share what is left in proportion
                p[1:] = np.maximum(p[1:], np.array([REAL.get(s_, 0.) if l_ == "en" else KEPT.get(k_["kind"].get(s_), 0.) for s_, l_, k_ in map(of, g["ph"][1:])]) / hop); room = w - max(1., C["keep"] * w, .04 / hop)
            else: room = w - max(1., min(.5 * w, .13 / hop) if g["ph"][0] not in ("SP", "AP") else 1.)  # on a short note the vowel keeps half of it
            rest = p[1:].sum()
            if rest > room: p[1:] *= room / rest
            p[0] = w - p[1:].sum()
        else: p[0] = w
        c = np.round(np.cumsum(p)).astype(int); c[-1] = w; c = np.maximum.accumulate(np.maximum(c, np.arange(1, n + 1))); c = np.minimum(c, w - np.arange(n - 1, -1, -1)); dur += list(np.diff(np.r_[0, c]))
    dur = np.array(dur, dtype=np.int64)
    # ---- the notes as the pitch model reads them
    nt = [(edge[0], None)]
    for i, y in enumerate(syl):
        if i and y["t"] - (syl[i - 1]["t"] + syl[i - 1]["d"]) > .06: nt.append((frames(syl[i - 1]["t"] + syl[i - 1]["d"] + lead, hop), None))
        tt = y["t"]
        for m, d in y["notes"]: nt.append((frames(tt + lead, hop), m)); tt += d
    nt.append((frames(end + lead, hop), None)); st = np.array([a for a, _ in nt] + [N]); st = np.maximum.accumulate(st); nd = np.diff(st); keep = nd > 0
    nm_ = [m for _, m in nt]; real = [m for m in nm_ if m is not None]; fill = []; last = real[0]
    for m in nm_:
        if m is not None: last = m
        fill.append(last)
    for k in range(len(nm_)):  # a silence before a note is heard at the pitch of the note to come
        if nm_[k] is None and k + 1 < len(nm_) and nm_[k + 1] is not None: fill[k] = nm_[k + 1]
    nmidi = np.array(fill, float)[keep]; nrest = np.array([m is None for m in nm_])[keep]; nd = nd[keep]; step = np.repeat(nmidi, nd); sung = np.repeat(~nrest, nd)
    P = b.sub["dspitch"]; got = None
    if not P and C["pitch"] == "model": C = dict(C, pitch=next((v for v in (LEND.get(b.name), *PREFER["male"], *PREFER["female"]) if v and v != b.name and v in banks() and bank(v).sub["dspitch"]), "model"))
    if C["pitch"] not in ("model", "notes") and C["pitch"] not in banks(): raise ValueError(f"pitch is model, notes or an installed voice, not '{C['pitch']}'")
    if C["pitch"] in banks() and C["pitch"] != b.name: got = np.interp(np.arange(N), *(lambda p_, h_, _: (np.arange(len(p_)) * h_ / hop, p_))(*perform(syl, C["pitch"], seed, lead, tail, sketch=True, **{k: C[k] if k == "tune" else v for k, v in ctl.items() if k in ("expr", "tune", "vib", "air", "steps", "draft", "key")})))  # another voice's pitch model draws it
    if got is not None: pit = got
    elif P and C["pitch"] != "notes":
        f = tok(P); f.update(ph_dur=[dur]); e = b.run(P, "linguistic", f)
        f.update(e, note_midi=[nmidi + shift], note_dur=[nd], note_rest=[nrest], pitch=[step + shift], retake=np.ones((1, N), bool), expr=np.full((1, N), float(np.clip(C["expr"], 0, 1))),
                 spk_embed=b.embed(P, mix, N), speedup=max(1, 1000 // int(C["steps"] or 20)), steps=int(C["steps"] or 20))
        pit = b.run(P, "pitch", f, seeded=True)["pitch_pred"][0].astype(float) - shift
    else: pit = gaussian_filter1d(step, .035 / hop)
    # ---- intonation: keep the model's movement, but sit each note's centre on the score, and scale the movement
    if got is None and (C["tune"] > 0 or C["vib"] != 1):
        a = 0; base = np.zeros(N);
        for m, d, r in zip(nmidi, nd, nrest):
            s = slice(a, a + d); a += d
            if r or d < 4: continue
            core = pit[s][int(d * .25):max(int(d * .25) + 1, int(d * .9))]; off = np.median(core) - m  # the settled part of the note
            base[s] = off
        base = gaussian_filter1d(base, .03 / hop); pit = pit - C["tune"] * base
        if C["vib"] != 1:
            slow = gaussian_filter1d(pit, .09 / hop); pit = slow + (pit - slow) * C["vib"]
    L = alive(pit, list(zip(nmidi, nd, nrest)), hop, float(C["life"]), float(C["rate"]), int(seed)) if C["life"] > 0 else None
    if L: pit = L["pitch"]
    # ---- near (tune=vowel): a scoop is delivery, the arrival is the pitch. Each note is read where it arrives (`arrives`), and one that arrives further than `near` cents from its written
    # pitch is moved whole by the difference and joined smoothly to its neighbours; every other note stays as it was drawn. Looked at three times at most, because a large move reaches
    # a little into the notes beside it
    isv = np.zeros(N, bool); son = np.zeros(N, bool); i = 0; a = 0; moved = {}
    for g, k, e_ in zip(G, wdiv, edge):
        if not g.get("rest"): isv[e_:e_ + dur[i]] = True  # a group that is sung starts with its vowel
        i += k
    for p_, d_ in zip(names, dur):
        if of(p_)[0] in of(p_)[2]["carry"]: son[a:a + int(d_)] = True  # these carry the pitch as a vowel does: 'hold' arrives on its l
        a += int(d_)
    for _ in range(3 if C["near"] > 0 else 0):
        a = 0; base = np.zeros(N)
        for j, (m, d, r) in enumerate(zip(nmidi, nd, nrest)):
            s = a; a += d; w = isv[s:s + d]; v0 = int(np.argmax(w)) if d else 0; nv = (int(np.argmin(w[v0:])) or d - v0) if d and w[v0] else 0; ns = nv  # the vowel's frames inside this note
            while nv and v0 + ns < d and son[s + v0 + ns]: ns += 1
            if r or ns < 3: continue
            off = arrives(pit[s + v0:s + v0 + ns], m, hop)
            if abs(off) * 100 > C["near"]: base[s:s + d] = off; moved[j] = moved.get(j, 0.) + off * 100
        if not base.any(): break
        pit = pit - gaussian_filter1d(base, .03 / hop)
    perform.moved = [(float(nmidi[j]), c, j) for j, c in sorted(moved.items())]  # (note, cents it arrived off, which note of the phrase) for every note that was moved
    f0 = 440 * 2 ** ((pit - 69) / 12)
    if sketch: perform.last = dict(names=names, dur=dur, hop=hop, pitch=pit, notes=list(zip(nmidi, nd, nrest)), vowel=isv, son=son); return pit, hop, sung  # only the pitch was wanted
    # ---- breath, effort and tone, frame by frame
    var = {}; Vc = b.sub["dsvariance"]; want = [k for k in ("energy", "breathiness", "voicing", "tension") if A.get(f"use_{k}_embed")]
    if Vc and want:
        f = tok(Vc); f.update(ph_dur=[dur]); e = b.run(Vc, "linguistic", f); pv = [k for k in ("energy", "breathiness", "voicing", "tension") if Vc.get(f"predict_{k}")]
        f.update(e, pitch=[pit + shift], retake=np.ones((1, N, max(1, len(pv))), bool), spk_embed=b.embed(Vc, mix, N), speedup=max(1, 1000 // int(C["steps"] or 20)), steps=int(C["steps"] or 20),
                 **{k: np.zeros((1, N)) for k in ("energy", "breathiness", "voicing", "tension")})
        o = b.run(Vc, "variance", f, seeded=True); var = {k: o[f"{k}_pred"][0].astype(float) for k in pv if f"{k}_pred" in o}
    # each syllable's loudness mark (! or ?) and the take's own controls move what the model chose
    vel = np.zeros(N)
    for y in syl:
        if y["vel"] != 1: vel[frames(y["t"] + lead - .05, hop):frames(y["t"] + y["d"] + lead, hop)] = 20 * np.log10(y["vel"])
    vel = gaussian_filter1d(vel, .03 / hop)
    if "energy" in var: var["energy"] = np.minimum(var["energy"] + C["energy"] + 1.5 * vel, -1.)
    if "breathiness" in var: var["breathiness"] = np.minimum(var["breathiness"] + C["breath"] - .5 * vel, -1.)
    if "voicing" in var: var["voicing"] = np.minimum(var["voicing"] + C["voicing"] + vel, -1.)
    if "tension" in var: var["tension"] = np.clip(var["tension"] + 5 * C["tension"] + .25 * vel + (.5 * L["loud"] if L else 0), -10, 10)
    if L and "breathiness" in var: var["breathiness"] = np.minimum(var["breathiness"] + L["air"], -1.)
    for k in want:
        if k not in var: raise ValueError(f"{b.name} needs {k} but has no model that predicts it")
    # ---- the voice itself
    rng_ = (A.get("augmentation_args") or {}).get("random_pitch_shifting", {}).get("range", [-5., 5.]); lim = GENDER.get(b.name, .15); g = float(np.clip(C["gender"], -lim, lim)); ks = -g + 0  # the model itself multiplies by the range it was trained over (rng_)
    md = float(A.get("max_depth", 0) or 0); steps = int(C["steps"] or 20); dp = float(C["depth"]) or (md if 0 < md <= 1 else md / 1000 if md > 1 else 1.)
    f = tok(A); f.update(durations=[dur], f0=[f0 * 2 ** (shift / 12)] if 0 else [f0], gender=np.full((1, N), ks if not shift else ks), velocity=np.full((1, N), 1.), spk_embed=b.embed(A, mix, N),
                         steps=steps, speedup=max(1, 1000 // steps), **{k: [v] for k, v in var.items()})
    f["depth"] = dp
    if any(i.name == "depth" and "int" in i.type for i in b.session(A, "acoustic", True).get_inputs()): f["depth"] = int(round(dp * 1000 / f["speedup"]) * f["speedup"])  # older voices count it in steps
    mel = b.run(A, "acoustic", f, seeded=True)["mel"]
    if L:  # loudness and brightness move inside held notes: done on the spectrum the vocoder reads, so the harmonics stay whole
        hz = np.linspace(0, 1, mel.shape[-1] + 2)[1:-1]; lo, hi = (lambda f_: f_ * 3 / 200 if f_ < 1000 else 15 + 27 * np.log(f_ / 1000) / np.log(6.4))(float(A.get("mel_fmin", 40))), (lambda f_: 15 + 27 * np.log(f_ / 1000) / np.log(6.4))(float(A.get("mel_fmax", 16000)))
        ml = lo + hz * (hi - lo); fq = np.where(ml < 15, ml * 200 / 3, 1000 * np.exp((ml - 15) * np.log(6.4) / 27)); octs = np.clip(np.log2(fq / 700), -1., 3.5)
        unit = np.log(10) / 20 if str(A.get("mel_base", "10")) == "e" else 1 / 20; lv = np.log(np.exp(2 * mel[0] * (1 if unit > .1 else np.log(10))).mean(1) + 1e-9) * 10 / np.log(10)  # dB, frame by frame, as the model sang it
        lv = gaussian_filter1d(lv, .03 / hop)
        for i, j, w in L["spans"]:  # singers move about 5 dB inside a held note. Whatever shape the model gave it is made larger when it is flatter than that, and the whole is held back when it is already more
            j = min(j, len(lv)); q = slice(i + int(.15 / hop), j - int(.05 / hop))
            if q.stop - q.start < 8: continue
            own_ = np.percentile(lv[q], 95) - np.percentile(lv[q], 5); tq = np.arange(j - i) * hop; gate = np.clip((tq - .08) / .12, 0, 1) * np.clip((j - i - np.arange(j - i)) * hop / .06, 0, 1)
            add = L["loud"][i:j] + w * float(np.clip((3.2 - own_) / max(own_, .5), 0, 1)) * gate * np.clip(lv[i:j] - np.median(lv[q]), -6, 6); tot = (lv[i:j] + add)[q.start - i:q.stop - i]; got = np.percentile(tot, 95) - np.percentile(tot, 5)
            L["loud"][i:j] = add * (float(np.clip((6. - own_) / max(got - own_, .1), .25, 1)) if got > 6. else 1.)
        mel = mel + ((L["loud"][:, None] + L["tilt"][:, None] * octs[None]) * unit)[None].astype(mel.dtype)
    vd = next((d for d in (os.path.join(A["_dir"], str(A.get("vocoder", "dsvocoder"))), A["_dir"] + "/dsvocoder", f"{SVS}/vocoders/{A.get('vocoder')}") if os.path.exists(d + "/vocoder.yaml")), None)
    if not vd: raise ValueError(f"{b.name} needs the vocoder '{A.get('vocoder')}': unpack it into models/svs/vocoders/{A.get('vocoder')}/")
    vc = yaml.safe_load(open(vd + "/vocoder.yaml")); vc["_dir"] = vd; ba, bv = str(A.get("mel_base", "10")), str(vc.get("mel_base", "10"))
    if ba != bv: mel = mel * (np.log(10) if bv == "e" else 1 / np.log(10))  # the voice and its vocoder may count loudness in different logarithms
    x = b.run(vc, "model", dict(mel=mel, f0=[f0]))
    x = np.asarray(next(iter(x.values()))).reshape(-1).astype(float); sr = vc.get("sample_rate", 44100)
    if sr != SR: x = resample_poly(x, SR, sr)
    perform.last = dict(names=names, dur=dur, hop=hop, pitch=pit, notes=list(zip(nmidi, nd, nrest)), vowel=isv, son=son, var=var, own=[o for g in G for o in g["own"]], tokens=tok(A)["tokens"][0], syl=syl, lead=lead, voice=spec)
    return x, lead


def stress(syl):
    """cmudict's stress for each syllable's vowel: '1' sung, '0' weak ('a', 'the', the first of 'tonight')."""
    import cmudict
    global _cmu; _cmu = globals().get("_cmu") or cmudict.dict(); out = []
    while len(out) < len(syl):
        w = syl[len(out)]["word"]; e = None if w.startswith("{") else _cmu.get(re.sub(r"[^a-z']", "", w.lower()))
        out += [x[-1] for x in e[0] if x[-1].isdigit()] if e else ["1"] * max(1, sum(x in VOW for x in w.strip("{}").upper().split()))
    return out[:len(syl)]


def weak(syl):
    """For each syllable: is its vowel the unstressed 'uh' of 'a', 'the', 'tonight'? Singers keep that one small, and the voicebanks have a sound for it."""
    return [y["v"] == "AH" and d == "0" for y, d in zip(syl, stress(syl))]


# ---------------------------------------------------------------- the second singer: SoulX-Singer, which sings in the voice of any short recording
SOULX = f"{SVS}/soulx"
_worker = None


def reference(spec):
    """The recording a voice name points to, if it is one: a .wav path, a singer in singers/ (f1, m3), or a cast voice (cast/NAME/ref.wav)."""
    if not spec: return None
    nm = spec[6:] if spec.startswith("soulx:") else spec
    for f in (nm, f"{ROOT}/{nm}", f"{ROOT}/singers/{nm}.wav", f"{ROOT}/cast/{nm}/ref.wav", f"{ROOT}/cast/{nm}.wav"):
        if f.endswith(".wav") and os.path.isfile(f): return os.path.abspath(f)
    if spec.startswith("soulx:"): raise ValueError(f"no recording for '{nm}': give a .wav path, a singer from singers/ or a cast name")
    return None


def worker(job):
    """One request to the SoulX-Singer process, which is started on first use and keeps the model loaded."""
    import subprocess, atexit
    global _worker
    if _worker is None or _worker.poll() is not None:
        py = f"{SOULX}/.venv/bin/python"
        if not os.path.exists(py) or not os.path.exists(f"{SOULX}/render.py"): raise ValueError("SoulX-Singer is not installed in models/svs/soulx")
        _worker = subprocess.Popen([py, f"{SOULX}/render.py", "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{SOULX}/serve.log", "a"), text=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
        atexit.register(lambda: _worker and _worker.poll() is None and _worker.terminate())
        while True:
            l = _worker.stdout.readline()
            if not l: raise ValueError(f"SoulX-Singer did not start: see {SOULX}/serve.log")
            if l.startswith("{") and json.loads(l).get("ready"): break
    _worker.stdin.write(json.dumps(job) + "\n"); _worker.stdin.flush()
    while True:
        l = _worker.stdout.readline()
        if not l: raise ValueError(f"SoulX-Singer stopped: see {SOULX}/serve.log")
        if l.startswith("{"):
            r = json.loads(l)
            if not r.get("ok"): raise ValueError(f"SoulX-Singer: {r.get('error')}")
            return r


def croon(syl, wav, seed=1, lead=.6, tail=.5, **ctl):
    """One phrase in the voice of the recording `wav`. The model is given the notes and words (pitch=model), or a pitch curve to follow: the plain notes (pitch=notes),
    or the curve a DiffSinger voice's pitch model would sing (pitch=tiger, pitch=azure ...)."""
    import tempfile
    C = dict(CTL, **ctl); st = stress(syl); score = []
    for y, d in zip(syl, st):
        tt = y["t"] + lead
        for k, (m, dd) in enumerate(y["notes"]):
            e = dict(word=y["word"], midi=int(round(m)), start=round(tt, 4), dur=round(dd, 4)); tt += dd
            if k: e["slur"] = True
            else: e["phones"] = [*y["on"], y["v"] + d, *y["co"]]
            score.append(e)
    out = tempfile.mktemp(suffix=".wav", dir=os.environ.get("TMPDIR")); job = dict(score=score, prompt=wav, out=out, seed=int(seed), tail=tail)
    vj = os.path.join(os.path.dirname(wav), "voice.json")  # a cast voice knows the words of its own recording
    if os.path.exists(vj) and json.load(open(vj)).get("text"): job["prompt_text"] = json.load(open(vj))["text"]
    if C["steps"]: job["steps"] = int(C["steps"])
    if C.get("cfg"): job["cfg"] = float(C["cfg"])
    if C["pitch"] != "model":
        fps = 100; N = int((syl[-1]["t"] + syl[-1]["d"] + lead + tail) * fps); end = syl[-1]["t"] + syl[-1]["d"] + lead
        if C["pitch"] == "notes": pit = None
        else: p_, hop, _ = perform(syl, C["pitch"], seed, lead, tail, sketch=True, **{k: v for k, v in ctl.items() if k in ("expr", "tune", "vib", "air", "steps", "draft", "key")}); pit = np.interp(np.arange(N) / fps, np.arange(len(p_)) * hop, p_)
        if pit is not None:
            f = 440 * 2 ** ((pit - 69) / 12); t = np.arange(N) / fps; on = np.zeros(N, bool)
            for y in syl: on |= (t > y["t"] + lead - .12) & (t < y["t"] + y["d"] + lead + .05)  # silent between phrases; the model decides which consonants are voiced
            job.update(control="melody", f0=[round(float(v), 2) for v in f * on], f0_fps=fps)
        else: job.update(control="melody")
    r = worker(job); x, sr = sf.read(out); os.remove(out); x = x.mean(1) if x.ndim > 1 else x
    if sr != SR: x = resample_poly(x, SR, sr)
    perform.last = dict(engine="soulx", answer=r)
    return x, lead + float(r.get("offset") or 0)


def starts(x, when, thr=6., soft=3.):
    """Where each vowel really begins in the audio x, against where the score put it: seconds late (+) or early (-) for each (time, length) in `when`, nan where it cannot be told.
    The sound between 500 and 4000 Hz is where vowels are loud and m, n, l, closures and most hiss are not; a vowel has begun when that level comes within `thr` dB of the level it holds."""
    from scipy.signal import stft
    h = 110; f, t, Z = stft(x, SR, nperseg=660, noverlap=660 - h, window="hann", padded=False, boundary=None); t = t  # a frame every 2.5 ms, 15 ms wide
    e = 10 * np.log10((np.abs(Z[(f >= 500) & (f <= 4000)]) ** 2).sum(0) + 1e-12); out = []
    for T, d, *on in when:  # (time, length[, the consonants before the vowel[, their language]])
        th = soft if on and on[0] and (lambda s_, l_: s_ in about(l_)["soft"])(*home(on[0][-1], on[1] if len(on) > 1 else "en")) else thr  # these are nearly vowels themselves: only the last few dB tell them apart
        hold = e[(t > T + min(.05, .3 * d)) & (t < T + min(max(d * .9, .06), .25))]; k = np.flatnonzero((t > T - .16) & (t < T + .13))
        if len(hold) < 3 or len(k) < 8: out.append(np.nan); continue
        lvl = np.median(hold); w = e[k]; lo = int(np.argmin(w[:int(len(w) * .75)]))  # the quietest moment before the vowel
        if w[lo] > lvl - th - 4: out.append(np.nan); continue  # the voice never stopped: two vowels run together, nothing to time
        up = np.flatnonzero(w[lo:] >= lvl - th)
        if not len(up): out.append(np.nan); continue
        j = lo + up[0]; fr = (lvl - th - w[j - 1]) / (w[j] - w[j - 1] + 1e-9) if j > 0 else 0; out.append(t[k[j - 1]] + fr * (t[k[j]] - t[k[j - 1]]) - T + STARTS_BIAS if j > 0 else np.nan)
    return np.array(out)


STARTS_BIAS = 0.


def moved(syl, off):
    """The phrase with each syllable's start moved by off seconds; a syllable that ran into the next one still does."""
    t = [y["t"] + o for y, o in zip(syl, off)]; out = []
    for i in range(1, len(t)): t[i] = max(t[i], t[i - 1] + .05)
    for i, y in enumerate(syl):
        d = t[i + 1] - t[i] if i + 1 < len(syl) and syl[i + 1]["t"] - (y["t"] + y["d"]) <= .06 else max(.05, y["d"] + y["t"] - t[i]) if i + 1 == len(syl) else max(.05, min(y["d"], t[i + 1] - t[i] - .06))
        n = list(y["notes"]); n[-1] = (n[-1][0], max(.02, n[-1][1] + d - y["d"])); out.append(dict(y, t=t[i], d=d, notes=n))
    return out


def timed(syl, spec, seed, **c):
    """perform(), then listen: where did each vowel really start? With tight above 0 the phrase is sung again with what was heard taken out (twice at most), and the closest take is kept.
    Returns audio, lead and the ms each vowel is from where the score (plus push) put it."""
    n = len(syl); push = float(c.get("push", 0)) / 1000; tight = float(c.get("tight", CTL["tight"])); off = np.full(n, push); goal = [(y["t"] + push, y["d"], y["on"], y.get("lang", "en")) for y in syl]
    fresh(spec)
    def take(o):
        x, lead = perform(moved(syl, o) if np.any(o) else syl, spec, seed, **c); e = starts(x, [(t + lead, d, on, lg) for t, d, on, lg in goal]); e[np.abs(e) > .07] = np.nan; return x, lead, e, getattr(perform, "last", None)
    def size(e): return np.sqrt(np.nanmean(e ** 2)) if np.isfinite(e).any() else 0.
    best = take(off)
    for _ in range(2 if tight > 0 else 0):
        e = np.nan_to_num(best[2])
        if np.abs(e).max() < .012: break
        off = off - tight * e * (np.abs(e) > .006); got = take(off)
        if size(got[2]) >= size(best[2]): break
        best = got
    perform.last = best[3]; return best[0], best[1], best[2] * 1000


def alive(pit, notes, hop, life=1., rate=5.4, seed=1):
    """What a singer does inside a held note and a model leaves still. Measured on the dry singers in singers/ (30 held notes) against these voices: the pitch models already give vibrato
    (31 cents, but at 5.9 Hz and full from the start) and drift, but loudness moves 2.5 dB where singers move 5, it beats 0.4 dB with the vibrato where theirs beats 0.7 to 1, and brightness moves 1.3 dB where theirs moves 4.7.
    Returns the pitch (vibrato slowed to `rate`, small at first and deepening), dB of loudness, dB an octave of brightness, and dB of breath, for every frame."""
    n = len(pit); rng = np.random.default_rng(seed * 9176 + 5); fr = 1 / hop; loud = np.zeros(n); tilt = np.zeros(n); air = np.zeros(n); pit = pit.copy(); a = 0
    slow_ = lambda sec: (lambda u: u / (u.std() + 1e-9))(gaussian_filter1d(rng.normal(size=n + 200), sec * fr)[100:100 + n])
    wav1, wav2 = slow_(.35), slow_(.12); smooth = gaussian_filter1d(pit, .085 * fr); fast = pit - smooth; beat = np.zeros(n); spans = []
    for k, (m, d, r) in enumerate(notes):
        i, j = a, a + int(d); a = j; T = d * hop
        if r or T < .5: continue
        w = life * float(np.clip((T - .35) / .65, 0, 1)); x = np.arange(j - i) / max(1, j - i - 1); t = np.arange(j - i) * hop; last = k + 1 >= len(notes) or notes[k + 1][2]
        # loudness: opens, peaks about a third of the way in, eases, and falls away before a silence
        gate = np.clip((t - .06) / .12, 0, 1)  # the first tenth of a second is left as the model sang it: that is where the ear hears the beat
        loud[i:j] += w * gate * (-1.5 * (1 - np.sin(np.pi / 2 * np.minimum(1, x / .33))) - 1. * np.clip((x - .33) / .55, 0, 1) - (3. if last else 1.) * np.clip((x - .82) / .18, 0, 1) ** 2 + .7); spans.append((i, j, w))
        air[i:j] += w * 2.5 * (np.clip(1 - t / .18, 0, 1) + np.clip(1 - (T - t) / .25, 0, 1) * (1 if last else .4))
        c0 = i + int(.1 * fr); c1 = j - int(.04 * fr)
        if c1 - c0 < int(.3 * fr): continue
        v = fast[c0:c1]
        zc = np.sum(np.diff(np.sign(v)) != 0) / 2 / ((c1 - c0) * hop)  # how fast the model's vibrato beats
        if rate and 4 < zc < 8 and abs(zc - rate) > .15: v = np.interp(np.arange(c1 - c0) * (rate / zc), np.arange(c1 - c0), v)  # played slower: the same wobble, at a singer's speed
        vs = gaussian_filter1d(v, .12 * fr); vb = v - vs  # the slide into the note and its drift, and the vibrato on top: only the vibrato is reshaped
        tt = np.arange(c1 - c0) * hop; dep = np.std(vb[tt > min(.25, .4 * tt[-1])]) * 141  # cents each way once the note has settled. The models are uneven: one held note gets 100 cents of wobble, the next 8 and sounds dead
        if dep < 8: vb = vb + (26 - dep) / 100 * np.sin(np.cumsum(2 * np.pi * (rate or 5.4) * (1 + .05 * wav1[c0:c1]) * hop) + rng.uniform(0, 6.28)) * (1 + .2 * wav2[c0:c1])  # a note with no vibrato at all is given one, never quite regular
        elif dep < 24: vb = vb * min(2.5, 25 / dep)  # a faint one is brought up to a singer's
        elif dep > 52: vb = vb * 52 / dep  # and a wobble is calmed
        grow = (.3 + .7 * np.clip((tt - .12) / .5, 0, 1) ** 1.5) * (1 + .3 * tt / max(T, .5)); grow = 1 + w * (grow - 1) if w < 1 else grow
        edge = np.minimum(1, np.minimum(np.arange(c1 - c0), np.arange(c1 - c0)[::-1]) / (.04 * fr)); pit[c0:c1] = smooth[c0:c1] + fast[c0:c1] * (1 - edge) + (vs + vb * grow) * edge
        nv = (pit[c0:c1] - gaussian_filter1d(pit[c0:c1], .085 * fr)); beat[c0:c1] = np.clip(nv / (np.percentile(np.abs(nv), 90) + 1e-6), -1.3, 1.3) * w
    loud = gaussian_filter1d(loud, .03 * fr); held = gaussian_filter1d((loud != 0) * 1., .05 * fr) * life
    loud = loud + held * (.9 * wav1 + .45 * wav2) + .8 * beat  # it wavers, and each swing of vibrato is a little louder at the top
    tilt = .3 * loud + .55 * beat + held * (.75 * slow_(.25) + .4 * slow_(.07))  # dB an octave above 700 Hz: louder is brighter, and the tone never sits still
    return dict(pitch=pit, loud=loud, tilt=tilt, air=gaussian_filter1d(air, .03 * fr), spans=spans)


def aligned(last, t0):
    """Exactly what was sung, for whoever learns from it: every sound with its start and end (seconds in the written file; t0 is where the phrase's audio begins in it), the note under it,
    the notes, and the pitch that was fed to the voice (semitones, one value every `hop` seconds from `start`)."""
    if not last or "names" not in last: return None
    hop = last["hop"]; e = np.cumsum(np.r_[0, last["dur"]]) * hop + t0; syl = last["syl"]; ph = []; ne = np.cumsum(np.r_[0, [d for _, d, _ in last["notes"]]]); notes = []
    for k, (m, d, r) in enumerate(last["notes"]): notes.append(dict(start=round(float(ne[k] * hop + t0), 4), end=round(float(ne[k + 1] * hop + t0), 4), midi=None if r else float(m)))
    for k, (nm, o) in enumerate(zip(last["names"], last["own"])):
        mid = (e[k] + e[k + 1]) / 2; nt = next((n["midi"] for n in notes if n["start"] <= mid < n["end"]), None); y = syl[o] if o is not None else None
        ph.append(dict(ph=nm, token=int(last["tokens"][k]), start=round(float(e[k]), 4), end=round(float(e[k + 1]), 4), note=nt if nm not in ("SP", "AP") else None, syllable=o, word=y["word"] if y else None, vowel=bool(y and (nm == y["v"] or nm == "AX"))))
    return dict(voice=last["voice"], phonemes=ph, notes=notes, pitch=dict(start=round(float(t0), 4), hop=hop, midi=[round(float(v), 3) for v in last["pitch"]]),
                variance={k: [round(float(x), 2) for x in v] for k, v in last["var"].items()})


def timing(wav, score, sound=None, shift=0.):
    """Where the vowels of ANY rendering of a score start, against the written beat. wav: a file (or a mono array at 44.1 kHz) that begins at the score's beat 0 (plus `shift` seconds if it begins later);
    sound: which `sound` of the score it is (default: the one the file is named after, else the first). Returns dict(rows=[(word, written s, ms late or None)], mean, spread, measured, of)."""
    bpm, key, S, own, who = read(score)
    if isinstance(wav, str):
        x, sr = sf.read(wav); x = x.mean(1) if x.ndim > 1 else x; x = resample_poly(x, SR, sr) if sr != SR else x
        if sound is None: sound = next((k for k in sorted(S, key=len, reverse=True) if os.path.basename(wav).startswith(k)), None)
    else: x = np.asarray(wav, float)
    d = S[sound or next(iter(S))]; when = [(at + y["t"] + shift, y["d"], y["on"], y["word"], y.get("lang", "en")) for at, syl, _ in d["lines"] for y in accented(syl)]
    e = starts(x, [(*w[:3], w[4]) for w in when]) * 1000; e[np.abs(e) > 150] = np.nan; ok = np.isfinite(e)
    return dict(rows=[(w[3], round(w[0], 4), None if not o else round(float(v), 1)) for w, v, o in zip(when, e, ok)], mean=float(np.nanmean(e)) if ok.any() else None, spread=float(np.nanstd(e)) if ok.any() else None, measured=int(ok.sum()), of=len(e))


def heard(x, sr=SR, lang="en"):
    """The words a listener that never saw them makes out (speech-to-text, as vocal.py's, on few threads), listening for the language the line is in."""
    from faster_whisper import WhisperModel
    global _w; _w = globals().get("_w") or WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=THREADS)
    s, _ = _w.transcribe(resample_poly(x, 160, 441).astype("f4") if sr == SR else x.astype("f4"), language=lang, beam_size=5, condition_on_previous_text=False); return " ".join(t.text.strip() for t in s)


def polish(x):
    """Rumble out and a steady level, nothing else: the dynamics are the singer's."""
    x = sosfilt(butter(2, 70, "high", fs=SR, output="sos"), x); return x / (np.percentile(np.abs(x), 99.9) + 1e-9) * .5


# ---------------------------------------------------------------- scores
def read(path, lang="en", accent=None):
    """A vocal.py score, plus what only this singer reads from its comments: `# neural BODY = VOICE key=value ...` (BODY * is every body), a line's language (`# lang=es` after the line;
    `lang`: the language of every line that names none) and a line's accent (`# accent=london`; `accent`: the accent of every English line that names none)."""
    bpm = 120.; key = "A minor"; cur = None; S = {}; own = {}; who = {}
    for no, l in enumerate(open(path), 1):
        m = re.match(r"\s*#\s*neural\s+(\S+)\s*=\s*(\S+)(.*)", l)
        if m:
            who[m[1]] = (m[2], {k: val(k, v) for k, v in (a.split("=") for a in m[3].split())})
            if "lang" in who[m[1]][1]: raise ValueError(f"{path} line {no}: a language belongs to the words, not to the voice: write lang={who[m[1]][1]['lang']} after the line it is for")
            if "accent" in who[m[1]][1]: raise ValueError(f"{path} line {no}: an accent is written after the line it is for (# accent={who[m[1]][1]['accent']}), as a language is: a voice sings each line the way that line says")
            continue
        raw = l; l = re.sub(r"(^|\s)#.*", "", l).strip()
        if not l: continue
        w = l.split()
        try:
            if w[0] == "bpm": bpm = float(w[1])
            elif w[0] == "key": key = " ".join(w[1:])
            elif w[0] == "body": d = dict(a.split("=") for a in w[2:]); lk = d.pop("like", ""); own[w[1]] = {**BODY, **BODIES.get(lk, {}), **own.get(lk, {}), **{k: float(v) for k, v in d.items()}, "like": lk}  # later ones win: a body like another, with some of its numbers changed
            elif w[0] == "sound": cur = w[1]; S[cur] = dict(lines=[], takes=[], own=[])
            elif cur is None: raise ValueError("start with: sound NAME")
            elif w[0] == "take":
                d = dict(a.split("=") for a in w[1:])
                if set(d) - set(TAKE): raise ValueError(f"a take has: {', '.join(TAKE)}")
                S[cur]["takes"].append(dict(TAKE, **{k: v if k == "body" else float(v) for k, v in d.items()}))
            elif w[0].startswith("@"):
                o_ = {k: val(k, v) for k, v in re.findall(r"(\w+)=([-\w.]+)", raw.partition("#")[2])}; S[cur]["own"].append(o_); lg_ = o_.pop("lang", lang); ac_ = o_.pop("accent", accent if lg_ == "en" else None)
                S[cur]["lines"].append((float(w[0][1:]) * 60 / bpm, phrase(" ".join(w[1:]), bpm, lg_, ac_), " ".join(x.split(":")[0].strip("!?") for x in w[1:] if not x.startswith("_"))))
            else: raise ValueError("a line starts with @BEAT, take, sound, body, bpm or key")
        except (ValueError, IndexError) as e: raise ValueError(f"{path} line {no}: {e}")
    return bpm, key, S, own, who


def stamp(spec, seed, syl, c, lead=.6, tail=.5):
    """The name a sung phrase is kept under: a hash of everything that decides its sound. The voice's model files (by size and time), the words as sounds, every start, length and note,
    the controls and the seed. None for a phrase that is not kept (a voice from a recording, or a pitch lent by another voice)."""
    import hashlib
    C = settle(dict(CTL, **c))
    if reference(spec) or C["pitch"] not in ("model", "notes"): return None
    b, _ = voice(spec)
    if C["pitch"] == "model" and not b.sub["dspitch"]: return None
    if not hasattr(b, "mark"):
        tops = [f"{SVS}/voices/{b.name}", *(d for d in (f"{SVS}/vocoders/{b.cfg.get('vocoder')}",) if os.path.isdir(d))]
        b.mark = sorted((os.path.relpath(f"{d}/{f}", SVS), os.path.getsize(f"{d}/{f}"), os.stat(f"{d}/{f}").st_mtime_ns) for top in tops for d, _, fs in os.walk(top) for f in fs if f.endswith((".onnx", ".emb", ".yaml", ".json", ".txt")) and f not in ("range.json", "sing.txt"))
    what = [VERSION, spec, int(seed), lead, tail, sorted(C.items()), [[y["on"], y["v"], y["co"], float(y["t"]), float(y["d"]), [[float(m), float(d)] for m, d in y["notes"]], float(y["vel"]), y["word"]] for y in syl], b.mark, *([tongue_of(syl)] if tongue_of(syl) != "en" else [])]
    return hashlib.sha1(json.dumps(what).encode()).hexdigest()


def recall(h):
    """A phrase that was sung before under this stamp: (the audio as the models gave it, its lead, the ms each vowel was from the beat), or None."""
    try:
        with open(f"{SUNG}/{h}", "rb") as f:
            w = f.readline().split(); e = np.frombuffer(f.read(4 * int(w[5])), "<f4").astype(float); x = np.frombuffer(f.read(), "<" + w[2].decode()).astype(float)
        if w[:2] != [b"sung", b"1"] or len(x) != int(w[4]): return None
        os.utime(f"{SUNG}/{h}"); return x, float(w[3]), e
    except (OSError, ValueError, IndexError): return None


def remember(h, x, lead, e, most=200):
    """Keep a sung phrase under its stamp: one line of text (sung 1 TYPE LEAD SAMPLES VOWELS), the vowel timings and the samples, exactly as the models gave them. The newest `most` stay (about 1.4 MB each)."""
    os.makedirs(SUNG, exist_ok=True); y = x.astype("<f4"); t = "f4" if np.array_equal(y.astype(float), x) else "f8"; tmp = f"{SUNG}/{h}.{os.getpid()}"
    with open(tmp, "wb") as f: f.write(f"sung 1 {t} {lead!r} {len(x)} {len(e)}\n".encode() + np.asarray(e, "<f4").tobytes() + (y if t == "f4" else x.astype("<f8")).tobytes())
    os.replace(tmp, f"{SUNG}/{h}")
    for _, f in sorted((os.path.getmtime(f"{SUNG}/{f}"), f) for f in os.listdir(SUNG))[:-most]: os.remove(f"{SUNG}/{f}")


def write(path, only=None, align=False, again=False, lang="en", accent=None, **ctl):
    """Every sound of a score to sounds/NAME/SOUND-v1-1.wav (44.1 kHz, stereo, 24 bits; the file starts at beat 0 of the score). Nothing is sung twice: a phrase with the same words, notes, starts, voice, controls
    and seed as one sung before is taken from where it was kept (see stamp), and a sound whose every phrase and mix setting is as last time is left as it is. again (--again, or NEURAL_KEEP=0)
    sings everything again."""
    import time, hashlib
    bpm, key, S, own, who = read(path, lang, accent); st = os.path.splitext(os.path.basename(path))[0]; os.makedirs(f"{ROOT}/sounds/{st}", exist_ok=True); words = {}; use = not again and not align and os.environ.get("NEURAL_KEEP", "1") != "0"
    for f in os.listdir(f"{ROOT}/sounds/{st}"):
        if f.endswith(".wav") and f[:-9] not in S or f.endswith(".sung") and f[:-10] not in S: os.remove(f"{ROOT}/sounds/{st}/{f}")
    for nm, d in S.items():
        if not d["lines"]: raise ValueError(f"sound {nm} has no lines")
        L = max(at + s[-1]["t"] + s[-1]["d"] for at, s, _ in d["lines"]) + 1.2; t0 = time.time(); used = []; err = []; al = []; jobs = []; wav = f"{ROOT}/sounds/{st}/{nm}-v1-1.wav"; new = 0
        for k, t in enumerate(d["takes"] or [dict(TAKE)]):
            bd = t["body"]; o = own.get(bd); base = o["like"] if o and o.get("like") in BODIES else bd; spec, c = cast(base, o)
            for w_ in ("*", base, bd):
                if w_ in who: spec = who[w_][0]; c = dict(c, **who[w_][1])
            if only: spec = only
            c.update(ctl); c.setdefault("body", base); r = span(spec)
            for lg in sorted({tongue_of(sy_) for _, sy_, _ in d["lines"]} - {"en"}):  # a voice that has no sounds for a line's language says so before anything is sung
                if not reference(spec):
                    b_ = voice(spec)[0]
                    for cfg in (b_.cfg, *(q for q in b_.sub.values() if q)): b_.sounds(cfg, lg)
            ns = [(degree(m, int(t["harm"]), key) if t["harm"] else m) + 12 * int(t["oct"]) for _, sy_, _ in d["lines"] for s_ in sy_ for m, _ in s_["notes"]]
            if r and (min(ns) < r[0] - .5 or max(ns) > r[1] + .5): print(f"! {st}/{nm} take {k + 1}: the notes run {NOTE(min(ns))} to {NOTE(max(ns))} but {spec} is comfortable from {NOTE(r[0])} to {NOTE(r[1])}: it will sound thin or unsteady there. Give this body another voice (# neural {bd} = VOICE) or move the take with oct=")
            rng = np.random.default_rng(int(t["seed"]) * 77 + k); used.append(spec)
            for j, (at, syl, _) in enumerate(d["lines"]):
                sy = [dict(s, notes=[((degree(m, int(t["harm"]), key) if t["harm"] else m) + 12 * int(t["oct"]), dd) for m, dd in s["notes"]], t=s["t"] + (rng.normal() * t["loose"] / 1000 if k else 0)) for s in syl]
                sy = spoken(sy, spec)  # a line with an accent: its words in that accent's sounds, as this voice has them
                sd = int(t["seed"]) * 131 + j * 7 + k; cj = dict(c, **d["own"][j]); jobs.append((k, j, t, at, sy, spec, sd, cj, stamp(spec, sd, sy, cj) if use else None))
        whole = hashlib.sha1(json.dumps([L, [[q[8], q[2]["gain"], q[2]["pan"], q[2]["late"], q[3]] for q in jobs]]).encode()).hexdigest() if all(q[8] for q in jobs) else None
        words[nm] = " ".join(t for _, _, t in d["lines"]); head = f"{st}/{nm}: {len(d['lines'])} lines, {len(d['takes']) or 1} takes ({', '.join(used)}), {L * bpm / 60:.1f} beats, "
        if whole and os.path.exists(wav) and os.path.exists(wav[:-4] + ".sung") and open(wav[:-4] + ".sung").read() == whole:
            print(head + f"{time.time() - t0:.1f} s to sing {L:.1f} s; nothing changed since it was last sung: the file is left as it is", flush=True); continue
        y = np.zeros((int(L * SR), 2))
        for k, j, t, at, sy, spec, sd, cj, h in jobs:
            got = recall(h) if h else None
            if got is None:
                got = timed(sy, spec, sd, **cj); new += 1
                if h: remember(h, *got)
            x, lead, e = got; err += list(e) if k == 0 else []; x = polish(x) * 10 ** (t["gain"] / 20); i = int((at - lead + t["late"] / 1000) * SR)
            if align: al.append(dict(aligned(perform.last, i / SR) or dict(voice=spec), take=k, line=j, at=round(at, 4), text=d["lines"][j][2], seed=sd, gain=t["gain"], pan=t["pan"], controls={q: v for q, v in cj.items()}, onset_ms=[None if not np.isfinite(v) else round(float(v), 1) for v in e]))
            if i < 0: x = x[-i:]; i = 0
            x = x[:len(y) - i]; a = (t["pan"] + 1) * np.pi / 4; y[i:i + len(x), 0] += x * np.cos(a) * 1.414; y[i:i + len(x), 1] += x * np.sin(a) * 1.414
        y *= .8 / max(.8, np.abs(y).max()); sf.write(wav, y, SR, subtype="PCM_24")
        if whole: open(wav[:-4] + ".sung", "w").write(whole)
        if align: json.dump(dict(score=os.path.relpath(os.path.abspath(path), ROOT), sound=nm, wav=f"{nm}-v1-1.wav", sr=SR, bpm=bpm, key=key, seconds=round(L, 4), takes=al), open(f"{ROOT}/sounds/{st}/{nm}-v1-1.align.json", "w"))
        print(head + f"{time.time() - t0:.1f} s to sing {L:.1f} s; {new} of {len(jobs)} phrases sung by {WHO}, {len(jobs) - new} taken as sung before; " + (f"vowels start {np.nanmean(err):+.0f} ms from the beat, spread {np.nanstd(err):.0f} ms ({np.isfinite(err).sum()} of {len(err)} measured)" if np.isfinite(err).any() else "starts not measurable"), flush=True)
    json.dump(words, open(f"{ROOT}/sounds/{st}/words.json", "w"))


def serve(idle=20.):
    """Stay up with the voices loaded and take `write` jobs, one at a time and only from this computer (127.0.0.1): a render then pays no start-up and no loading. `write` finds this singer
    through .cache/singer and hands its job over. Ends by itself after `idle` minutes without a job; a `write` that finds it was started from older files tells it to stop."""
    import socket, contextlib
    b = csing()
    if b: sys.stdout.flush(); os.execv(b, [b, "serve", f"{idle:g}"])  # the C singer stays loaded instead: the same jobs, the same answers; what it cannot sing comes back to this file, one job at a time
    global GPU, WHO; GPU = GPU or "1"; WHO = "the loaded singer (tools/neural.py)"; made = "".join(f"\n{f}\t{os.stat(f'{ROOT}/{f}').st_mtime_ns}" for f in ("tools/neural.py", "tools/vocal.py", "tools/phones.py"))
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", 0)); s.listen(8); s.settimeout(idle * 60); port = s.getsockname()[1]
    os.makedirs(os.path.dirname(UP), exist_ok=True); open(UP, "w").write(f"{port}{made}"); print(f"the singer is up on 127.0.0.1:{port}: `neural.py write` sings here from now on. It ends after {idle:g} minutes without a job", flush=True)
    try:
        while True:
            try: c, _ = s.accept()
            except socket.timeout: break
            try:
                with c, c.makefile("rw", encoding="utf-8", newline="\n") as f:
                    a = f.readline().rstrip("\n").split("\t")
                    if a[0] == "quit": break
                    class Out:
                        def write(self, t): f.write(t); f.flush()
                        def flush(self): pass
                    try:
                        os.chdir(a[0])
                        with contextlib.redirect_stdout(Out()): main(a[1:])
                        f.write("\x1e0\n")
                    except (ValueError, IndexError, FileNotFoundError) as e: f.write(f"\x1e1\t! {e}\n")
                    except Exception as e: f.write(f"\x1e1\t! the loaded singer failed ({type(e).__name__}: {e})\n")
                    while len(_banks) > 2: _banks.pop(next(iter(_banks)))  # two voices stay in memory
            except OSError: pass  # whoever asked went away
    finally:
        if os.path.exists(UP) and open(UP).read().split("\n")[0] == str(port): os.remove(UP)


def fetch(name):
    """Bring a known voice to this computer from where its maker publishes it (KNOWN): one line says what is downloaded and how big it is, the download is checked against the size and SHA-256
    it was published with, and it is unpacked into models/svs/voices/NAME. `write` calls this for a known voice that is not here yet."""
    import glob, hashlib, shutil, subprocess, tarfile, time, zipfile
    if name not in KNOWN: raise ValueError(f"no known source for a voice called '{name}'. Known: {', '.join(KNOWN)}. Any other OpenUtau DiffSinger voice sings once it is unpacked into models/svs/voices/NAME/")
    who, url, size, sha, inner, page = KNOWN[name]; t0 = time.time(); todo = []
    if name not in banks(): todo.append((f"voices/{name}", url, size, sha, inner, page, f"the voice {name} ({who})"))
    if name in SHARED and not os.path.exists(f"{SVS}/{SHARED[name][0]}/vocoder.yaml"): todo.append((*SHARED[name][:4], "", SHARED[name][4], f"the sound stage {name} sings through"))
    for to, url, size, sha, inner, page, what in todo:
        to = f"{SVS}/{to}"; arc = f"{SVS}/dl/{os.path.basename(to)}.download"; tmp = f"{to}.{os.getpid()}"; os.makedirs(f"{SVS}/dl", exist_ok=True)
        if os.path.isdir(to) and os.listdir(to): raise ValueError(f"{os.path.relpath(to, ROOT)} is there but holds no voice: move it away and ask again")
        hand = f"No account is needed: get it by hand from {page}, unpack it into {os.path.relpath(to, ROOT)}/ and ask again"
        print(f"fetching {what}: {size / 1e6:.0f} MB from {page.split(' ')[0]}, once. It is kept in {os.path.relpath(to, ROOT)}", flush=True)
        if not (os.path.exists(arc) and os.path.getsize(arc) == size):
            r = subprocess.run(["curl", "-L", "--fail", "--silent", "--show-error", "--retry", "3", "-C", "-", "-o", arc, url], capture_output=True, text=True)
            if r.returncode or not os.path.exists(arc) or os.path.getsize(arc) != size:
                why = (r.stderr.strip().splitlines() or [f"{os.path.getsize(arc) if os.path.exists(arc) else 0} bytes came, not {size}"])[-1]
                if os.path.exists(arc) and os.path.getsize(arc) > size or not r.returncode: os.remove(arc)  # not the published file; a part of it stays, and the next try goes on from there
                raise ValueError(f"{what} could not be downloaded ({why}). {hand}")
        h = hashlib.sha256()
        with open(arc, "rb") as f:
            for part in iter(lambda: f.read(1 << 22), b""): h.update(part)
        if h.hexdigest() != sha: os.remove(arc); raise ValueError(f"{what}: the download is not the file that was published (its checksum differs), so it was thrown away. {hand}")
        safe = lambda n: not n.startswith(("/", "\\")) and ".." not in n.replace("\\", "/").split("/")
        def unpack(a, d):
            shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
            if zipfile.is_zipfile(a):
                with zipfile.ZipFile(a) as z: z.extractall(d, [m for m in z.namelist() if safe(m) and (not inner or m.startswith(inner + "/"))])
            else:
                with tarfile.open(a) as t: t.extractall(d, [m for m in t.getmembers() if safe(m.name) and (m.isfile() or m.isdir()) and (not inner or m.name.lstrip("./").startswith(inner + "/"))], filter="data")
            return d
        unpack(arc, tmp); got = os.path.join(tmp, inner) if inner else tmp; holds = lambda d: any(f in ("dsconfig.yaml", "vocoder.yaml") for _, _, fs in os.walk(d) for f in fs)
        if not holds(got):  # a pack: the voice is one more archive inside it, beside plugins for other programs
            inner = ""; got = next((d for d in (unpack(z, f"{tmp}.in") for z in sorted(glob.glob(f"{tmp}/**/*.zip", recursive=True))) if holds(d)), got)
            for f in glob.glob(f"{tmp}/**/*", recursive=True) if got != tmp else []:  # the pack's own terms and credits stay with the voice
                if os.path.isfile(f) and re.search(r"(?i)(terms|licen[sc]e|readme|credit).*\.(pdf|txt|md)$", os.path.basename(f)) and not os.path.exists(f"{got}/{os.path.basename(f)}"): shutil.copy(f, got)
        if os.path.isdir(to): os.rmdir(to)
        os.replace(got, to); shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(f"{tmp}.in", ignore_errors=True); os.remove(arc)
        if to.endswith(f"voices/{name}") and name in MEASURED and not os.path.exists(f"{to}/range.json"): json.dump(dict(low=MEASURED[name][0], high=MEASURED[name][1]), open(f"{to}/range.json", "w"))
    if name not in banks(): raise ValueError(f"{name} was unpacked into models/svs/voices/{name} but no voice was found in it")
    if todo: flat([name]); print(f"{name} is here ({time.time() - t0:.0f} s)", flush=True)


def stale():
    """The installed voices whose flat file for bin/sing (sing.txt) is missing or was written from files that have changed since."""
    out = []
    for nm in banks():
        try: ok = all(os.path.getsize(f"{SVS}/{f}") == int(z) and os.stat(f"{SVS}/{f}").st_mtime_ns == int(t) if int(z) >= 0 else not os.path.exists(f"{SVS}/{f}") for f, z, t in (l.rstrip("\n").split("\t")[1:4] for l in open(f"{SVS}/voices/{nm}/sing.txt") if l.startswith("file\t")))
        except (OSError, ValueError): ok = False
        if not ok: out.append(nm)
    return out


def flat(names=None):
    """For bin/sing (engine/sing.c), which reads no YAML and no JSON: every installed voice's settings as plain lines of tab-separated fields in models/svs/voices/NAME/sing.txt, and the word
    dictionary (the first way of saying each word, with its stress marks) as models/svs/words.txt. Run at install time; bin/sing checks the `file` lines against the disk and hands a job back
    to this singer when a voice has no such file or its files have changed, and this singer then writes it anew. Returns the voices written."""
    out = []; wf = f"{SVS}/words.txt"
    if not os.path.exists(wf):
        import cmudict
        d = cmudict.dict(); open(wf, "w").write("".join(f"{w} {' '.join(d[w][0])}\n" for w in sorted(d) if re.fullmatch(r"[a-z']+", w)))
    for nm in banks() if names is None else names:
        b = bank(nm); A = b.cfg; top = f"{SVS}/voices/{nm}"; rel = lambda f: os.path.relpath(f, SVS); L = [["sing", 1], ["voice", nm], ["hop", repr(b.hop)], ["lim", repr(GENDER.get(nm, .15))], ["lend", LEND.get(nm, "-")]]
        vd = next((d for d in (os.path.join(A["_dir"], str(A.get("vocoder", "dsvocoder"))), A["_dir"] + "/dsvocoder", f"{SVS}/vocoders/{A.get('vocoder')}") if os.path.exists(d + "/vocoder.yaml")), None)
        try:
            if not vd: raise ValueError("no vocoder")
            r = span(nm); L += [["span", repr(float(r[0])), repr(float(r[1]))]] if r else []; L.append(["colours", *b.colours])
            for k, cfg, model in (("dur", b.sub["dsdur"], "dur"), ("pitch", b.sub["dspitch"], "pitch"), ("variance", b.sub["dsvariance"], "variance"), ("acoustic", A, "acoustic")):
                if not cfg: continue
                ph, lg = b.tokens(cfg); en = b.english(cfg); t = dict(SP=ph["SP"], AP=ph.get("AP", ph["SP"]), AX=ph["en/ax"] if "en/ax" in ph else ph["ax"] if "ax" in ph else ph[en["AH"]], **{a: ph[c] for a, c in en.items()})
                L.append(["stage", k, rel(cfg["_dir"]), cfg.get("linguistic", "-") if k != "acoustic" else "-", cfg[model], lg.get("en", 0)]); L.append(["tok", k, *(f"{a}={v}" for a, v in t.items())])
                L.append(["spk", k, *(f"{b.short(x)}={rel(os.path.join(cfg['_dir'], x) + ('' if str(x).endswith('.emb') else '.emb'))}" for x in cfg.get("speakers") or [])])
            L.append(["predict", *(k for k in ("energy", "breathiness", "voicing", "tension") if (b.sub["dsvariance"] or {}).get(f"predict_{k}"))])
            L.append(["use", *(k for k in ("energy", "breathiness", "voicing", "tension") if A.get(f"use_{k}_embed"))])
            md = float(A.get("max_depth", 0) or 0); L.append(["mel", A.get("mel_base", "10"), repr(float(A.get("mel_fmin", 40))), repr(float(A.get("mel_fmax", 16000))), repr(md if 0 < md <= 1 else md / 1000 if md > 1 else 1.)])
            vc = yaml.safe_load(open(vd + "/vocoder.yaml")); L.append(["vocoder", rel(vd), vc["model"], vc.get("mel_base", "10"), vc.get("sample_rate", 44100)])
            fs = sorted(f"{d}/{f}" for t_ in [top, *([vd] if not vd.startswith(top + "/") else [])] for d, _, ff in os.walk(t_) for f in ff if f.endswith((".onnx", ".emb", ".yaml", ".json", ".txt")) and f != "sing.txt")
            L += [["file", rel(f), os.path.getsize(f), os.stat(f).st_mtime_ns] for f in fs] + ([] if os.path.exists(f"{top}/range.json") else [["file", f"{rel(top)}/range.json", -1, 0]])
            if any("\t" in str(x) or "\n" in str(x) for l in L for x in l): raise ValueError("a file name with a tab in it")
        except (ValueError, KeyError, OSError) as e:
            if os.path.exists(f"{top}/sing.txt"): os.remove(f"{top}/sing.txt")
            print(f"  {nm}: bin/sing cannot sing it ({e}); tools/neural.py does", file=sys.stderr); continue
        tmp = f"{top}/sing.txt.{os.getpid()}"; open(tmp, "w").write("".join("\t".join(str(x) for x in l) + "\n" for l in L)); os.replace(tmp, f"{top}/sing.txt"); out.append(nm)
    return out


def judge(st):
    W = json.load(open(f"{ROOT}/sounds/{st}/words.json")); tot = []
    for nm, t in W.items():
        x, _ = sf.read(f"{ROOT}/sounds/{st}/{nm}-v1-1.wav"); h = heard(x.mean(1)); r = match(t, h); tot.append(r); print(f"{nm}: {r:.0%}  wrote: {t} | heard: {h}")
    print(f"words understood: {np.mean(tot):.0%}")


def attempt(text, spec=None, note="A3", out=None, lang="en", accent=None, **ctl):
    """Sing a plain sentence on one note, to test a voice or a word."""
    spec = spec or cast("ana")[0]; n = lambda w: len(spell(w, lang)[0])
    syl = phrase(" ".join(f"{w}:{'/'.join([note] * n(w))}:{'/'.join(['0.8'] * n(w))}" for w in text.split()), 120, lang, accent); x, _ = perform(spoken(syl, spec), spec, **ctl); x = polish(x)
    if out: os.makedirs(os.path.dirname(out), exist_ok=True); sf.write(out, np.stack([x, x], 1), SR, subtype="PCM_24")
    return x


NOTE = lambda m: "C C# D D# E F F# G G# A A# B".split()[int(round(m)) % 12] + str(int(round(m)) // 12 - 1)


def span(spec, measure=False):
    """(lowest, highest) note a voice sings comfortably, or None if not known yet. A voicebank's is measured once by `range` (sung at every height, then listened to) and kept beside it;
    a recording's is where that singer sang in it, with a few notes either side."""
    wav = reference(spec); nm = spec.partition("/")[0]; f = f"{SVS}/ranges.json" if wav else f"{SVS}/voices/{nm}/range.json"; d = json.load(open(f)) if os.path.exists(f) else {}
    if wav:
        k = f"{os.path.relpath(wav, ROOT)}:{os.path.getsize(wav)}"
        if k not in d:
            import librosa
            x, sr = sf.read(wav); x = x.mean(1) if x.ndim > 1 else x; x = x[:sr * 30]; f0, _, _ = librosa.pyin(x, fmin=60, fmax=1100, sr=sr, frame_length=2048 * (2 if sr > 30000 else 1)); m = 69 + 12 * np.log2(f0[np.isfinite(f0)] / 440)
            if len(m) < 20: return None
            d[k] = [float(np.percentile(m, 8)) - 4, float(np.percentile(m, 92)) + 4]; json.dump(d, open(f, "w"))
        return tuple(d[k])
    if "low" not in d and measure:
        import subprocess, tempfile
        rows = []; tmp = tempfile.mktemp(suffix=".wav", dir=os.environ.get("TMPDIR")); words = "hold me close tonight"
        for root in range(38, 87, 2):  # the same five-note line from D2 to D6
            n = [NOTE(root + k) for k in (0, 3, 5, 3, 0)]; syl = phrase(f"hold:{n[0]}:1 me:{n[1]}:1 close:{n[2]}:2 to/night:{n[3]}/{n[4]}:1/3", 100); x, lead = perform(syl, nm, 1); x = polish(x); sf.write(tmp, x, SR)
            e = subprocess.run([sys.executable, f"{ROOT}/tools/ear.py", "check", tmp], capture_output=True, text=True).stdout; sc = re.search(r"human score (\d+)", e)
            rows.append(dict(low=root, high=root + 5, words=round(match(words, heard(x)), 2), ear=int(sc[1]) if sc else 0)); print(f"  {NOTE(root)}-{NOTE(root + 5)}: words {rows[-1]['words']:.0%}, ear {rows[-1]['ear']}", flush=True)
        os.remove(tmp); top = np.median(sorted(r["ear"] for r in rows)[-6:]); ok = [r["words"] >= .99 and r["ear"] >= top - 9 for r in rows]; best = (0, 0, 0)
        i = 0
        while i < len(rows):  # the longest unbroken stretch that is understood and sounds as good as this voice gets
            j = i
            while j < len(rows) and ok[j]: j += 1
            if j - i > best[0]: best = (j - i, i, j)
            i = j + 1
        if not best[0]: raise ValueError(f"{nm} was not understood at any height")
        d = dict(low=rows[best[1]]["low"], high=rows[best[2] - 1]["high"], rows=rows); json.dump(d, open(f, "w"))
    return (d["low"], d["high"]) if "low" in d else ABOUT.get(nm)


ABOUT = dict(canary=(45, 65), leona=(53, 79))  # not measured yet (`range NAME` does it): where a voice of that kind sits


def voices():
    for nm, p in banks().items():
        b = bank(nm); has = [k for k in ("dsdur", "dspitch", "dsvariance") if b.sub[k]]; ctl = [k for k in ("energy", "breathiness", "voicing", "tension") if b.cfg.get(f"use_{k}_embed")]
        try: b.english(b.cfg); en = "sings English"
        except ValueError as e: en = "NO ENGLISH"
        lg = sorted(b.tokens(b.cfg)[1]) or sorted({m[1] for d in (b.path, f"{b.path}/dsdur") if os.path.isdir(d) for f in os.listdir(d) for m in [re.fullmatch(r"dsdict-(\w+?)(-.*)?\.yaml", f)] if m}) or ["en"]
        en += f" ({ACCENT[nm]})" if nm in ACCENT else ""; en += f"; languages: {' '.join(lg)}; sung here in: {' '.join(['en'] + [l for l in LANG if b.speaks(l)])}; accents: {' '.join(a for a in accents() if not accent_rules(a)[0].get('into') or b.speaks(accent_rules(a)[0]['into']))}"
        r = span(nm); print(f"{nm}: {en}; " + (f"comfortable {NOTE(r[0])} to {NOTE(r[1])}; " if r else "range not measured (neural.py range " + nm + "); ") + f"colours: {', '.join(b.colours) or 'one'}; models: {', '.join(has)}; controls: gender{', ' if ctl else ''}{', '.join(ctl)}")
    print("bodies: " + ", ".join(f"{k} -> {cast(k)[0]}" for k in BODIES))
    if set(KNOWN) - set(banks()): print("not here yet, fetched the first time they are asked for (or: neural.py fetch NAME): " + ", ".join(f"{k} ({KNOWN[k][0]}, {KNOWN[k][2] / 1e6:.0f} MB)" for k in KNOWN if k not in banks()))


def main(a):
    kv = r"[a-z]+=[-\w.]+"; ctl = {k: val(k, v) for k, v in (x.split("=") for x in a if re.fullmatch(kv, x))}; a = [x for x in a if not re.fullmatch(kv, x)]
    if "--pitch" in a: ctl["pitch"] = a.pop(a.index("--pitch") + 1); a.remove("--pitch")
    lang = ctl.pop("lang", "en"); tongue(lang) if lang != "en" else None; acc = ctl.pop("accent", None); accent_rules(acc) if acc else None
    if set(ctl) - set(CTL) - {"shift"}: raise ValueError(f"controls are: {', '.join(CTL)}, lang (the language of the words: en, {', '.join(LANG)}) and accent (another way of saying English words: {', '.join(accents())})")
    only = a.pop(a.index("--voice") + 1) if "--voice" in a else None; a = [x for x in a if x != "--voice"]; c = a[0] if a else ""
    al = "--align" in a; js = "--json" in a; ag = "--again" in a; a = [x for x in a if x not in ("--align", "--json", "--again")]; c = a[0] if a else ""
    if c == "write":
        write(a[1], only, al, ag, lang, acc, **ctl)
        if os.environ.get("NEURAL_C", "1") != "0" and os.path.exists(f"{ROOT}/engine/sing.c"): flat(stale())  # bin/sing handed this job back, perhaps for a voice it had no flat file of: it has one now
    elif c == "fetch":
        if not a[1:]: raise ValueError(f"fetch which voice? Known: {', '.join(KNOWN)}")
        for v in a[1:]: fetch(v); print(f"{v}: in models/svs/voices/{v}")
    elif c == "serve": serve(float(a[1]) if len(a) > 1 else 20.)
    elif c == "flat": print("written for bin/sing: " + (", ".join(flat(a[1:] or None)) or "nothing"))
    elif c == "timing":
        r = timing(a[1], a[2], a[3] if len(a) > 3 else None, float(ctl.get("shift", 0)))
        if js: print(json.dumps(r))
        else: print(" ".join(f"{w}{'?' if v is None else f'{v:+.0f}'}" for w, _, v in r["rows"])); print(f"vowels start {r['mean']:+.0f} ms from the beat, spread {r['spread']:.0f} ms ({r['measured']} of {r['of']} measured)" if r["measured"] else "starts not measurable")
    elif c == "judge": judge(a[1])
    elif c == "voices": voices()
    elif c == "range":
        for v in a[1:] or list(banks()): r = span(v, True); print(f"{v}: comfortable {NOTE(r[0])} to {NOTE(r[1])}" if r else f"{v}: not known")
    elif c == "accent":  # what an accent does to a line on a voice: the words in its sounds, and which sound changed in which word
        if len(a) < 3: raise ValueError(f"neural.py accent NAME \"words\" [VOICE]. Accents: {', '.join(accents())}")
        spec = a[3] if len(a) > 3 else cast("ana")[0]; told = []; n_ = lambda w: len(spell(w.replace("_", " ") if w.startswith("{") else w)[0]); syl = spoken(phrase(" ".join(f"{w}:{'/'.join(['A3'] * n_(w))}:{'/'.join(['1'] * n_(w))}" for w in a[2].split()), 120, "en", a[1]), spec, told)
        print(f"{a[1]} ({accent_rules(a[1])[0]['name']}) on {spec}: " + " | ".join(" ".join([*y["on"], y["v"], *y["co"]]) for y in syl)); print(f"changed: {changed(told) or 'nothing in these words'}")
    elif c == "try": x = attempt(*a[1:4], out=f"{ROOT}/sounds/lab/neural-v1-1.wav", lang=lang, accent=acc, **ctl); h = heard(x, lang=lang); print(f"heard: {h} ({match(a[1], h):.0%})  sounds/lab/neural-v1-1.wav")
    else: raise ValueError("neural.py write SCORE [--voice V] [--again] [key=value ...] | serve [MINUTES] | fetch VOICE ... | flat | try \"words\" [VOICE] [NOTE] | accent NAME \"words\" [VOICE] | timing FILE.wav SCORE [SOUND] [shift=S] [--json] | voices | range [VOICE ...] | judge SET")


if __name__ == "__main__":
    try: main(sys.argv[1:])
    except (ValueError, IndexError, FileNotFoundError) as e: sys.exit(f"! {e}")
