# Neural singing: state of the work (tools/neural.py)

Read this first if you are picking the work up. Everything here is repo-relative. Models live in `models/svs/` (gitignored).

## What works now

`tools/neural.py` sings the same scores as `tools/vocal.py` (same file names, 44.1 kHz stereo 24-bit, same start convention), with two engines:

1. **DiffSinger voicebanks** (OpenUtau format, run directly with onnxruntime from the repo `.venv`; no OpenUtau). Each bank has a duration model, a pitch model, sometimes a variance model (breath, tension, voicing), an acoustic model and a vocoder. About 3 to 6 s to sing a 6 s phrase on CPU.
2. **SoulX-Singer** (zero-shot: sings in the voice of any short dry recording). Its own environment is `models/svs/soulx/.venv`; `models/svs/soulx/render.py --serve` is a worker neural.py starts on first use (12 to 25 s to load, then about 4 s at 8 steps, 9 s at 16, 16 s at 32 for a 5 s phrase on MPS). Output is 24 kHz, resampled.

    .venv/bin/python tools/neural.py voices
    .venv/bin/python tools/neural.py write scores/first.txt                 # bodies mapped to voices automatically
    .venv/bin/python tools/neural.py write scores/first.txt --voice tiger   # one voice for every take
    .venv/bin/python tools/neural.py write scores/grid.txt --voice f1 --pitch curve steps=16   # SoulX-Singer, voice of singers/f1.wav, vocal.py's pitch curve
    .venv/bin/python tools/neural.py try "hold me close" azure/GLOW A4 breath=3
    .venv/bin/python tools/neural.py judge first                             # speech-to-text on what was written (set HF_HUB_OFFLINE=1)

A voice is: a bank name (`tiger`), a bank colour (`tiger/disco`, `azure/GLOW`), a blend (`azure/AURA:0.6+BELT:0.4`), or a recording for SoulX-Singer: a singer in `singers/` (`f1`, `m3`), a cast voice (`cast/NAME/ref.wav` or `cast/NAME.wav`, by NAME), or any `.wav` path.

In a score, a comment line chooses the voice and controls per body (vocal.py ignores it): `# neural ana = azure/GLOW breath=2`, `# neural * = tiger` for every body.

Controls (command line `key=value`, or on the `# neural` line): gender, breath, tension, energy, voicing, speed, expr, tune, vib, air, steps, depth, key, cfg (SoulX), pitch=model|curve|notes|BANK. `pitch=curve` takes the f0 that vocal.py's performer draws (its `sing` is swapped out, so no formant audio is made); `pitch=tiger` lets another bank's pitch model draw the curve (works for SoulX voices too, in its melody mode).

## Installed (models/svs/voices/NAME, archives kept in models/svs/dl)

| voice | from | notes | measured on scores/first.txt (words heard / ear.py score / pitch error) |
| --- | --- | --- | --- |
| tiger | github spicytigermeat/tiger_diffsinger v106 | English man, 7 colours (fresh disco electric vinyl glam mystic royal), no variance model | low line 100% / 92 / 0-10 cents; "hold me close" at E4-A4 100% / 98, an octave down 100% / 100 |
| canary | github spicytigermeat/canary_diffsinger v106 | English man, 3 colours (arc spark voltage) | low 100% / 87; high 100% / 85 |
| azure | github agentasteriski/azurecobaltsynth DS_v0.4.28 | woman, alto, 7 colours (CORE BELT GLOW DUSK OPEN AURA MASK), breath/voicing/tension; needs models/svs/vocoders/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02 (installed) | 100% / 91; gender=0.6 97; BELT 74 (scratchy); breath=6 86 |
| leona | github lottev1991/LotteV-Voicebank-Update-Repo v0.0.1b-leona | English woman, 3 colours (Core CatNip CatNap) | 100% / 93 |
| chiaki | github chiakich/OpenUtau-chiaki v1.4.0 (cli tarball, Singers/Chiaki) | multilingual girl voice, range C3-G5 | 100% / 91 high; fails on the low male line (person rated it 1/5 there, 3/5 on the high line) |
| SoulX-Singer | modelscope Soul-AILab/SoulX-Singer model.pt (2.8 GB) in models/svs/soulx/weights | any reference recording | f1, 16 steps: 100% / 84, pitch 20 cents sharp median |

huggingface.co is blocked on this network; github.com and modelscope.cn work. Downloads were done with many range connections (single connections get almost nothing).

## What the person said

DiffSinger chiaki 3/5 on the high line, 1/5 on the low man's line (out of its range). "Better, but can we get steerable results, aligned with BPM?" So timing and steering are the point now.

## Next steps (in order)

1. Timing as a measured control: vowel onsets on the written beat, `write` prints the measured mean and spread per sound; `push=` ms and `tight=0..1`; per-line controls after `#` on an `@` line.
2. `voices` lists each voice's comfortable range; `write` prints a `!` line when a take leaves it.
3. SoulX-Singer on scores/grid.txt with reference voices (singers/f*.wav, m*.wav, cast) and `pitch=curve`; listening files to ~/Downloads as "neural test - ...wav".
4. Not done: steps/cfg quality sweep for SoulX-Singer, melody mode vs score mode by ear, whisper path for a reference with no words file.
