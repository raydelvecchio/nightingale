"""Real recordings for kit tracks.
sounds.py fetch [SET]                download the free starter library (public domain, CC0)
sounds.py add FILE SET SOUND         add one recording as a playable sound
sounds.py chop FILE SET [PIECES]     cut a recording at its hits into sounds s1, s2, ... (or PIECES equal parts)
sounds.py list
A sound is sounds/SET/SOUND-vLOUDNESS-TAKE.wav. Several takes and loudness levels keep repeats from sounding copied."""
import concurrent.futures as cf, glob, io, os, re, subprocess, sys, urllib.parse, urllib.request
import numpy as np, soundfile as sf

SR = 44100
VCSL = "https://raw.githubusercontent.com/sgossner/VCSL/7f9e4b50cf48d03092cbcb8091c77bc67cd81409/"
SPI = "https://raw.githubusercontent.com/sonic-pi-net/sonic-pi/f4f8103265c6b670347ba3ea30ac511793911edb/etc/samples/"
M, I = "Membranophones/Struck Membranophones/", "Idiophones/Struck Idiophones/"


def vcsl():
    """(url, set, sound, loudness, take)"""
    out = []
    def add(folder, pattern, st, art, vels, rrs):
        for i, v in enumerate(vels):
            for r in rrs:
                out.append((VCSL + urllib.parse.quote(folder + pattern.format(v=v, r=r)), st, art, i + 1, r))
    for drum, art, soft in (("Tumba", "low", (2, 3, 4)), ("Conga", "mid", (1, 2)), ("Quinto", "high", (1, 2))):
        add(M + "Conga/", drum + "_HitN_v{v}_rr{r}_Sum.wav", "conga", art, (1, 2, 3, 4) if drum == "Tumba" else (1, 2, 3), (1, 2))
        add(M + "Conga/", drum + ("_HitFM1" if drum == "Quinto" else "_HitFM") + "_v{v}_rr{r}_Sum.wav", "conga", art + "m", soft, (1, 2))
    add(M + "Bongos/", "BongoH_Hit1_v{v}_rr{r}_Mid.wav", "bongo", "high", (1, 2, 3), (1, 2)); add(M + "Bongos/", "BongoL_Hit1_v{v}_rr{r}_Mid.wav", "bongo", "low", (1, 2, 3), (1, 2))
    add(M + "Bongos/", "BongoH_HitMuted1_v{v}_rr{r}_Mid.wav", "bongo", "highm", (1, 2, 3), (1, 2)); add(M + "Bongos/", "BongoL_HitMuted2_v{v}_rr{r}_Mid.wav", "bongo", "lowm", (1, 2, 3), (1, 2))
    for n in range(1, 6): add(M + "Darbuka/", f"Darbuka_{n}" + "_hit_vl{v}_rr{r}.wav", "darbuka", f"d{n}", (1, 2), (1, 2))
    add(I + "Claps/", "Clap_rr{r}.wav", "claps", "hit", (1,), range(1, 7)); add(I + "Claps/", "SoloClap_vl{v}.wav", "claps", "solo", (1, 2, 3, 4), (1,))
    add(I + "Hi-Hat Cymbal/", "HiHat_HitC_v{v}_rr{r}_Mid.wav", "hats", "hit", (1, 2, 3, 4), (1, 2)); add(I + "Hi-Hat Cymbal/", "HiHat_HitO_rr{r}_Mid.wav", "hats", "open", (1,), (1, 2))
    add(I + "Hi-Hat Cymbal/", "HiHat_HitLoose_rr{r}_Mid.wav", "hats", "loose", (1,), (1, 2)); add(I + "Hi-Hat Cymbal/", "HiHat_Close_rr{r}_Mid.wav", "hats", "foot", (1,), (1, 2))
    for a, f in (("down", "ShakerHighFaster_Down"), ("up", "ShakerHighFaster_Up"), ("down2", "ShakerDouble_Down"), ("up2", "ShakerDouble_Up"), ("low", "ShakerLowFaster_Down"), ("lowup", "ShakerLowFaster_Up")): add(I + "Shaker, Small/", "Mid_" + f + "_rr{r}.wav", "shaker", a, (1,), (1, 2))
    add(I + "Cabasa/", "Cabasa1_Hit_rr{r}_Mid.wav", "cabasa", "hit", (1,), (1, 2)); add(I + "Cabasa/", "Cabasa1_Rub_v{v}_rr{r}_Mid.wav", "cabasa", "rub", (1, 2), (1, 2))
    add(I + "Tambourine 1/", "Tamb1_Hit_v{v}_rr{r}_Mid.wav", "tamb", "hit", (1, 2), (1,)); add(I + "Tambourine 1/", "Tamb1_Shake_rr{r}_Mid.wav", "tamb", "shake", (1,), (1, 2))
    add(I + "Cowbells/", "Cowbell1_Hit_v{v}_rr{r}_Mid.wav", "cowbell", "hit", (2, 3, 4), (1,)); add(I + "Cowbells/", "Cowbell1_Muted_v{v}_rr{r}_Mid.wav", "cowbell", "muted", (2, 3), (1,)); add(I + "Cowbells/", "Cowbell2_Normal_v{v}_rr{r}_Mid.wav", "cowbell", "low", (2, 3), (1,))
    for n, a in ((1, "hit"), (2, "high")): add(I + "Claves/", f"Claves{n}" + "_Hit_v{v}_rr{r}_Mid.wav", "claves", a, (1, 2, 3), (1,))
    add(I + "Guiro/", "Guiro_Hit_rr{r}_Mid.wav", "guiro", "hit", (1,), (1, 2))
    for a, f in (("fast", "Fast_rr1"), ("med", "Med_rr1"), ("slow", "Slow_rr2")): add(I + "Guiro/", f"Guiro_{f}_Mid.wav", "guiro", a, (1,), (1,))
    add(I + "Agogo Bells/", "Agogo_High_v{v}_rr1_Mid.wav", "agogo", "high", (1, 2, 3), (1,)); add(I + "Agogo Bells/", "Agogo_Low_v{v}_rr1_Mid.wav", "agogo", "low", (1, 2), (1,))
    return out


NOTE = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}


def instruments():
    """Playable recorded instruments, one sound per note, named n57 after the MIDI note. The library writes A4 (440 Hz) as A3."""
    out = []
    def add(st, folder, pattern, octaves, notes, vels):
        for o in octaves:
            for n in notes:
                for i, v in enumerate(vels): out.append((VCSL + urllib.parse.quote(folder + pattern.format(n=n, o=o, v=v)), st, f"n{NOTE[n] + 12 * (o + 2)}", i + 1, 1))
    add("piano", "Chordophones/Zithers/Upright Piano, Knight/Sustains/", "Player_vl{v}_rr1_{n}{o}.wav", (1, 2, 3, 4), ("C#", "D#", "F", "G", "A", "B"), (1, 2))
    for n, os_ in (("A#", (1, 2, 3, 4)), ("C", (2, 3, 4, 5)), ("D", (2, 3, 4, 5)), ("E", (2, 3, 4, 5)), ("F#", (2, 3, 4)), ("G#", (1, 2, 3, 4))): add("sax", "Aerophones/Reed Aerophones/Tenor Saxophone/Non-Vibrato/", "BrettTenor_NV_Main_{n}{o}_vl{v}_rr1.wav", os_, (n,), (2, 3))
    for n, o in (("A", 2), ("E", 3), ("G", 3), ("D", 4), ("A", 4), ("E", 5)): add("vibes", "Idiophones/Struck Idiophones/Vibraphone/Bowed/", "Vibes_bowed_{n}{o}_rr1_Main.wav", (o,), (n,), (1,))
    return out


SPI_SETS = {
    "kicks": "bd_haus bd_klub bd_fat bd_tek bd_sone bd_ada bd_zome bd_boom bd_808 bd_gas bd_pure drum_heavy_kick",
    "snares": "sn_dolf sn_dub sn_generic sn_zome elec_filt_snare elec_hi_snare elec_lo_snare perc_snap perc_snap2 drum_snare_hard",
    "ehats": "hat_bdu hat_cab hat_cats hat_gem hat_gnu hat_metal hat_noiz hat_raw hat_snap hat_tap hat_zan hat_zap hat_zild ride_tri ride_via drum_cymbal_open drum_splash_soft",
    "odd": "perc_bell perc_bell2 perc_door perc_impact1 perc_impact2 perc_swash perc_swoosh perc_till glitch_perc1 glitch_perc2 glitch_perc3 glitch_perc4 glitch_perc5 mehackit_phone1 mehackit_phone2 mehackit_robot1 misc_crow misc_cineboom elec_ping elec_twang elec_wood elec_blip elec_tick",
    "texture": "vinyl_hiss vinyl_backspin vinyl_rewind vinyl_scratch ambi_choir ambi_dark_woosh ambi_drone ambi_glass_hum ambi_glass_rub ambi_haunted_hum ambi_lunar_land ambi_sauna ambi_soft_buzz ambi_swoosh loop_3d_printer loop_drone_g_97",
    "loops": "loop_tabla loop_safari loop_garzul loop_perc1 loop_perc2 loop_industrial loop_mika loop_weirdo loop_breakbeat arovane_beat_a arovane_beat_b",
    "tabla": "tabla_dhec tabla_ghe1 tabla_ghe2 tabla_ghe3 tabla_ke1 tabla_ke2 tabla_na tabla_na_o tabla_re tabla_tas1 tabla_te1 tabla_te2 tabla_tun1 tabla_tun2",
    "tonal": "guit_e_fifths guit_e_slide guit_em9 guit_harmonics bass_voxy_c bass_woodsy_c ambi_piano tbd_voctone tbd_pad_1 tbd_pad_2",
}


def clean(x, sr, top=True):
    if x.ndim == 1: x = x[:, None]
    x = x[:, :2] - x[:, :2].mean(0)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        x = resample_poly(x, SR // gcd(SR, sr), sr // gcd(SR, sr), axis=0)
    a = np.abs(x).max(1); pk = a.max()
    if pk < 1e-4: raise ValueError("that recording is silent")
    if top: x = x[max(0, int(np.argmax(a > pk * .06)) - 40):]  # start right on the hit
    a = np.abs(x).max(1); end = np.flatnonzero(a > pk * .0015)[-1] + 1
    x = x[:end].copy(); f = min(len(x) // 4, 600); x[-f:] *= np.linspace(1, 0, f)[:, None]
    return x


def save(st, art, vel, take, x):
    if not re.fullmatch(r"[A-Za-z0-9_]{1,24}", st) or not re.fullmatch(r"[A-Za-z0-9_]{1,24}", art): raise ValueError("names: letters, numbers and _ only")
    os.makedirs(f"sounds/{st}", exist_ok=True)
    if x.shape[1] == 2 and np.abs(x[:, 0] - x[:, 1]).max() < 1e-4: x = x[:, :1]
    sf.write(f"sounds/{st}/{art}-v{vel}-{take}.wav", x, SR, subtype="PCM_16")


def read(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "wav", "-c:a", "pcm_f32le", "-ar", str(SR), "-"], capture_output=True)
    if r.returncode: raise ValueError(r.stderr.decode().strip() or "cannot read that file")
    x = np.frombuffer(r.stdout[r.stdout.index(b"data") + 8:][: (len(r.stdout) - r.stdout.index(b"data") - 8) // 4 * 4], "f4").astype(float)
    ch = int.from_bytes(r.stdout[22:24], "little"); return x[: len(x) // ch * ch].reshape(-1, ch)


def fetch(only=None):
    jobs = vcsl() + instruments()
    for st, names in SPI_SETS.items():
        for n in names.split(): jobs.append((SPI + n + ".flac", st, re.sub(r"^(bd|sn|hat|loop|ambi|tabla|perc|misc|elec|vinyl)_", "", n), 1, 1))
    if only: jobs = [j for j in jobs if j[1] == only]
    if not jobs: raise ValueError(f"the free library has no set '{only}'")
    play = {j[1] for j in instruments()}
    def get(j):
        for i in range(3):
            try:
                with urllib.request.urlopen(j[0], timeout=60) as r: x, sr = sf.read(io.BytesIO(r.read()), always_2d=True)
                x = clean(x, sr, j[1] not in ("texture", "loops"))
                if j[1] in play and len(x) > SR * 8: x = x[: SR * 8] * np.minimum(1, np.arange(SR * 8)[::-1] / SR / 2)[:, None]
                return j, x, None
            except Exception as e: err = e
        return j, None, err
    with cf.ThreadPoolExecutor(16) as ex: got = list(ex.map(get, jobs))
    bad = [f"{j[1]}/{j[2]}: {e}" for j, x, e in got if e]
    peak = {}
    for (u, st, art, v, r), x, e in got:
        if x is not None:
            k = (st, v if st in play else art); peak[k] = max(peak.get(k, 0), np.abs(x).max())
    for (u, st, art, v, r), x, e in got:
        if x is not None: save(st, art, v, r, x / peak[(st, v if st in play else art)] * .8)
    open("sounds/README.txt", "w").write("Public domain (CC0) recordings.\nVersilian Community Sample Library: https://github.com/sgossner/VCSL\nSonic Pi samples, from freesound.org and Arovane: https://github.com/sonic-pi-net/sonic-pi/tree/dev/etc/samples\n")
    print(f"{len(got) - len(bad)} recordings ready"); [print("failed", b) for b in bad]
    if bad: sys.exit(1)


def chop(path, st, pieces=None):
    x = read(path); m = np.abs(x).max(1)
    if m.max() < 1e-3: raise ValueError("nothing plays there: that audio is silent")
    x, m = x / m.max(), m / m.max()
    if pieces: cuts = [int(len(x) * i / int(pieces)) for i in range(int(pieces))]
    else:
        import librosa
        cuts = [int(c) for c in librosa.onset.onset_detect(y=x.mean(1).astype("f4"), sr=SR, units="samples", backtrack=True, delta=.12)] or [0]
    cuts = cuts[:64] + [len(x)]; n = 0
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 800 or m[a:b].max() < .02: continue
        n += 1; p = clean(x[a:b], SR); save(st, f"s{n}", 1, 1, p / max(np.abs(p).max(), .05) * .8)
    for f in glob.glob(f"sounds/{st}/s*-v1-1.wav"):
        if int(re.search(r"/s(\d+)-", f)[1]) > n: os.remove(f)
    print(f"{n} sounds in '{st}': s1 to s{n}")


def add(path, st, art):
    x = clean(read(path), SR); take = len(glob.glob(f"sounds/{st}/{art}-v1-*.wav")) + 1
    save(st, art, 1, take, x / np.abs(x).max() * .8); print(f"{st}/{art}, take {take}, {len(x) / SR:.2f}s")


def ls():
    for d in sorted(glob.glob("sounds/*/")):
        c = {}
        for f in glob.glob(d + "*.wav"):
            a = re.sub(r"-v\d+-\d+\.wav$", "", os.path.basename(f)); c[a] = c.get(a, 0) + 1
        print(f"{os.path.basename(d[:-1])}: " + ", ".join(f"{a}({n})" if n > 1 else a for a, n in sorted(c.items())))


if __name__ == "__main__":
    try: {"fetch": fetch, "add": add, "chop": chop, "list": ls}[sys.argv[1]](*sys.argv[2:])
    except (ValueError, TypeError, KeyError) as e: print(e, file=sys.stderr); sys.exit(1)
