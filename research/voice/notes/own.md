# The studio's own singing model (`tools/own.py`, `models/own/`)

Status file for the "own model" approach. A fresh agent can continue from this file alone. Last update: 2026-12-27 22:10.

## What it is and why

A score-driven singing model trained on this machine from real singing. One file, `tools/own.py` (it re-runs itself inside `models/own/.venv`); everything it learns or downloads is in `models/own/` (gitignored).

Three learned parts:

1. **Acoustic model** (`models/own/ckpt/acoustic.pt`, 6.7M weights). Per 11.6 ms frame it takes: phoneme (ARPABET, from `tools/phones.py`), position inside the phoneme, pitch (Hz), singer embedding, technique flags (mix, falsetto, breathy, pharyngeal, vibrato, glissando, + spare slots for belt/fry/straight), and three expression curves (energy, breathiness, tension). A small conv encoder predicts a smooth mel (L1 "aux" head); a rectified-flow decoder (6 ConvNeXt-style blocks, width 384) turns that into a detailed mel. Same recipe as DiffSinger's acoustic model (aux decoder + shallow rectified flow), written small so it trains on Apple MPS.
2. **Pitch model** (`models/own/ckpt/pitch.pt`, not trained yet): rectified flow over "semitones away from the written note", conditioned on the notes, phonemes, singer and technique. It is sampled, so vibrato and slides are not averaged away. Until it exists `rule_pitch()` (smoothed notes + plain vibrato) is used: that part is still robotic.
3. **Vocoder**: the published openvpi `pc-nsf-hifigan` 44.1 kHz (in `models/own/voc/`), used unchanged; the generator code is ported into `tools/own.py`. It is driven by our pitch curve, so pitch is exact by construction.

Why this and not fine-tuning a published acoustic checkpoint: the published English singing checkpoints we can reach are either ONNX voicebanks (not trainable) or big research stacks without our controls; the hard-to-train part is the vocoder, and that one we do take pretrained. With pitch and vocoder given, an acoustic model only has to learn spectral envelopes, which converges in hours on a laptop. We own every input, so every control (voice mix, breath, tension, energy, technique, vibrato scale, timing to the grid) is ours.

Expression controls are stored as "standard deviations from what this singer usually does on this phoneme" (computed in `Data.finish`), so 0 always means natural and no predictor is needed at render time.

Stage 1 (`--stage bank`): a voicebank without a network: real phoneme units of one singer (their analysed mel, never audio), picked by context/pitch/length, re-timed, joined, vocoded on our pitch. Works, pitch exact, but joins are rough: speech-to-text got 2 of 4 words on "hold me close tonight". Kept as a fallback.

## Data (in `models/own/data/`)

- `dl/gts_en_meta.json` (+ Italian, Spanish, German): GTSinger processed metadata from ModelScope (`AI-ModelScope/GTSinger`, `processed/LANG/metadata.json`): phoneme alignment, note per phoneme, technique flags for every clip.
- `gts/English/...`: GTSinger wavs. As of now 883 clips of EN-Alto-1 and 1119 of EN-Alto-2 (about 5.6 h of the 8.3 h those two have). **ModelScope has no EN-Tenor-1 wavs** (404). huggingface.co (`datasets/GTSinger/GTSinger`) has them when it is reachable.
- `dl/VocalSet.zip.parts/`: VocalSet from zenodo record 10200775, 1.8 of 2.49 GB, in 32 resumable segments (`models/own/src/pdl.sh`).
- `feat/SINGER/*.npz`: analysed clips (mel, f0, loudness, noise-to-harmonic, tilt, phoneme and note per frame). 1859 so far.

Planned data, in order: finish the two altos; EN-Tenor-1 from huggingface.co; male singers of other GTSinger languages (IT-Bass-1/2, ES-Bass-1, DE-Tenor-1) with their phonemes mapped to ARPABET plus a language embedding; VocalSet (20 singers, vowels by technique); the 38 local `singers/*.wav` takes once an aligner exists.

## Commands

    python tools/own.py setup                      # venv + vocoder (already done here)
    python models/own/src/dl_gts.py models/own/data/dl/gts_en_meta.json models/own/data/gts 48   # resumable; SINGERS=a,b CAP=n BASE=url optional
    python tools/own.py prep                       # analyse new recordings into data/feat
    python tools/own.py train acoustic --steps 60000   # resumes from ckpt/acoustic.pt; saves every 1000 steps; snapshot + test render every 5000
    python tools/own.py train pitch --steps 15000
    python tools/own.py write scores/grid.txt --out grid-own [--voice V] [--stage bank|net]   # -> sounds/grid-own/*.wav (use --out so other approaches' sounds/grid is not overwritten)
    python tools/own.py check grid-own             # words by speech-to-text, pitch against the written notes
    python tools/own.py try "words" VOICE NOTE | voices | snap TAG [--downloads LABEL]

Background training as run here (keeps the laptop awake, survives the shell):

    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train acoustic --steps 60000 > models/own/logs/run-acoustic.out 2>&1 &
    nohup models/own/src/loop.sh > /dev/null 2>&1 &      # runs `own.py prep` every 4 minutes while downloads arrive; training picks new clips up at every 1000 steps

Logs: `models/own/logs/train-acoustic.log` (loss: aux L1, flow), `models/own/logs/renders.log` (words and pitch of the test lines at each snapshot).

## Checkpoints and what they measure

| checkpoint | data | "hold me close tonight" (ana) | "life is but a dream" (leo) | judge.py |
| --- | --- | --- | --- | --- |
| `ckpt/acoustic-5000.pt` | 3.4 h, 2 altos | render in `models/own/renders/step5000-ana.wav`, not measured | - | - |
| ~9k (overwritten) | 3.9 h | aux head: words 100%; full flow: "Hold me close to the Earth"; pitch 8 cents off | - | aux 1.8 stars (score 4); full flow 2.3 stars (score 52) on the first line, 2.1 (28) on the grid hook |
| `ckpt/acoustic-10000.pt` | 5.1 h | full flow: words 0% ("Only for us, my love"), pitch 4 cents off, 5/5 notes within 50 | words 80%, pitch 6 cents, but it is an alto singing an octave too low: no man in the data yet | not run |

Reading: pitch is right by construction. Teacher-forced on real conditioning the model is already intelligible; from a score the smooth aux head is intelligible and the flow decoder is not yet (it needs far more steps). Real singers score 84-99 on the judge; nothing here is close yet, and the judge is known to be too kind to vocoded audio. No claim of humanness is made.

Listening files so far (`~/Downloads`): `own model - early alto hook (12k steps).wav`, `own model - early alto soft (12k steps).wav` (scores/grid.txt, depth .5, rule pitch: no learned pitch movement yet).

At 12k steps on scores/grid.txt (128 BPM), `depth` (how much the flow decoder re-imagines) trades words for texture: depth 0: words 61%, judge 1.6 stars; .5: 47%, 1.9; .7: 37%, 2.0. The fast second half ("don't let go till the light") is where words are lost.

The bar (person's ratings): community DiffSinger voices driven by our score get 4/5; complaints: held end notes "too monotone, slightly robotic", fast tempo "sounds sped up". So what must be learned, not ruled: movement inside held notes (pitch model + loudness/breath movement) and consonant timing that follows tempo.

## Known problems / next steps (in order)

1. DONE in code from step 10k on: shallow flow (70% of flow training on t in 0.5..1; render starts from the aux mel, voice key `depth`, default .5) and expression curves smoothed to 0.3 s and dropped 40% of the time.
2. Running now (started 22:18): acoustic to 70k (`logs/run-acoustic.out`), pitch model to 15k (`logs/run-pitch.out`), EN-Tenor-1 download from huggingface.co (`logs/dl_tenor.log`), altos from ModelScope, VocalSet from zenodo, prep loop.
3. Resume acoustic training to 60k+; render `scores/grid.txt` at each 5k milestone to `~/Downloads/own model - ... (N steps).wav`.
4. Train the pitch model (15k steps, light) so pitch movement is learned from the singers instead of `rule_pitch`.
5. Men: EN-Tenor-1 from huggingface.co; then IT/ES/DE male singers (phoneme map + language embedding); VocalSet adapter (vowel-only clips, technique flags belt/fry/straight/breathy/vibrato).
6. Voices: once more singers are in, define mixes in `BUILTIN` (husky alto, bright tenor, soft soprano) and `models/own/voices/*.voice`.
7. An aligner of our own (frame phoneme classifier on the aligned data + Viterbi) so any recording with lyrics can be added: this is what makes the tool improve each time.
