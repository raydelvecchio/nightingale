# The studio's own singing model (`tools/own.py`, `models/own/`)

Status file for the "own model" approach. A fresh agent can continue from this file alone. Last update: 2026-12-27 22:55.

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

## Data contract (for the data agent: how a new clip becomes training data)

Put each clip in `models/own/data/extra/SINGER/NAME.wav` (or `models/own/data/house/SINGER/NAME.wav`) with a sidecar `NAME.json` beside it. Then `python tools/own.py prep` analyses every clip that has no `models/own/data/feat/SINGER/NAME.npz` yet (safe to run any time, also while training; a running training picks new clips up at its next 1000-step save). To redo a clip, delete its `.npz`.

- **Where**: studio and teacher clips in `models/own/data/extra/SINGER/`, house clips in `models/own/data/house/SINGER/` (same layout, same sidecar; both folders are scanned).
- **SINGER** (the folder name) is the singer id and becomes a voice of the model (`--voice SINGER`, or in a mix). One real person = one id, the same id across all their clips (for house vocals: one id per vocalist if known, else per track, prefix `H-`). Up to 1000 ids; a singer needs at least about 2 minutes to become a usable voice, less is still useful for style. Teacher voices get the prefix `T-` (`T-azure`, `T-tiger`, ...) so they are never mistaken for people. No spaces in ids or file names.
- **wav**: one voice, dry (no reverb, no backing track, no doubles), mono or stereo (averaged), any sample rate at or above 32 kHz (resampled to 44.1 kHz; 44.1 or 48 kHz preferred), no clipping. **3 to 15 seconds per clip** (cut long takes at silences; training crops 3 s windows). Leave 0.1-0.5 s of the real silence/breath at both ends.
- **json** (all lists have one entry per phoneme, in order, covering the whole clip from 0 to its end):
  - `"ph"`: phonemes. The 39 ARPABET sounds of `tools/phones.py` without stress digits (`IY IH EH AE AA AO UH UW AH ER EY AY OW AW OY P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y`), plus `SP` (silence) and `AP` (an audible breath). Stress digits and a `_en` suffix are stripped for you; anything else makes the clip be skipped. When one syllable is sung over several notes, repeat its vowel once per note (`L AY AY T` for "light" on two notes).
  - `"ph_durs"`: seconds of each phoneme. They must add up to the clip length (within 0.5 s, else they are rescaled, which hurts). Boundary accuracy matters most at consonants: aim for 20 ms.
  - `"notes"`: the written (score) pitch under each phoneme as a MIDI number (60 = C4), 0 for `SP`/`AP`. Consonants carry the note of their syllable. Semitones, not the measured pitch: the model learns how the singer moves around it. A whole-clip transposition (octave, key) is corrected automatically. If you have no notes, leave the field out: the clip then trains the acoustic model only, not the pitch/performance model.
  - `"words"`: for each phoneme the index of the word it belongs to (0,0,0,1,1,2,...; `SP`/`AP` get an index of their own). Used to learn consonant lengths. Optional but wanted.
  - `"source"`: where the clip comes from, which is also a style the model can be asked for: `"studio"` (a person recorded dry in a studio; `"real"` means the same), `"house"` (a vocal from a house / melodic techno record: acapella or separated stem), `"teacher"` (rendered by another model). Teacher clips carry a flag so they cannot leak into how real singers sound and are kept out of the pitch/performance model.
  - `"tier"`: `"dry"` (verified voice-only AND free of audible reverb, delay, doubling and separation residue: safe to learn the sound of a voice from) or `"wet"` (voice-only but effected or with residue). Default `"dry"`; when in doubt say `"wet"`. How each is used: **dry** clips train everything (acoustic model, performance model, consonant timing); **wet** clips never reach the acoustic model, they train only the performance model (pitch movement, loudness/breath movement inside notes) and the timing statistics, which survive effects. So a wet clip still needs correct `ph`, `ph_durs` and `notes`, but its audio quality does not matter beyond a trackable pitch.
  - `"bpm"` and `"beat0"`: the track's tempo and the time in seconds, inside this clip, of any one beat (may be negative or beyond the clip; the grid is `beat0 + k * 60 / bpm`). Wanted for every house clip: it is what lets the model learn where real house singers place consonants and vowels against the grid and how notes are held at that tempo. `"key"` (e.g. `"A minor"`) optional.
  - `"lang"`: `"en"` unless stated; other languages are welcome if their sounds are mapped to the ARPABET list above (nearest sound) and `lang` says which language (`it`, `es`, `de`, `fr`, `zh`, `ja`, `ko`, `ru`).
  - `"tech"`: optional list of techniques that hold for the whole clip, from: `mix falsetto breathy pharyngeal vibrato glissando belt fry straight trill`.
- f0 is measured by `prep` (Praat autocorrelation, 65-1100 Hz); do not supply it.
- What is already covered (do not redo): GTSinger English (EN-Alto-1, EN-Alto-2, EN-Tenor-1) through its own metadata. Not covered and wanted, most useful first:
  1. real English men, and more real women, with words (aligned by your aligner): the 38 local `singers/*.wav` takes (word timings in `scores/singers.json`), VocalSet's sung excerpts and its scale/arpeggio/long-tone vowels with technique tags (belt, breathy, vocal fry, straight, vibrato: these become the `tech` controls; the zip is being downloaded to `models/own/data/dl/VocalSet.zip`, 2.49 GB, take it from there once `VocalSet.zip.parts` is gone), NUS-48E, anything else real;
  2. fast material: lines with syllables shorter than 0.25 s, since consonant timing at 128-140 BPM is what the person hears as "sped up";
  3. teacher clips (DiffSinger azure, leona, tiger, canary): varied English lines, tempos 80-150 BPM, each voice's whole range, a few thousand clips of 4-10 s, with the exact phonemes, durations and notes that were fed to it.
- Check a batch before handing it over: `python tools/own.py prep` must not print `skip` for it, and `python tools/own.py data` lists hours per singer and source.

How "only house acapellas for now" is applied: the labelled studio singers (GTSinger English) stay as the foundation that teaches words and notes; everything new is house vocals, plus teacher clips and men only as far as needed for intelligibility and male voices. The model has a style input (`studio | house | teacher`): it can be rendered as `style=house` and fine-tuned on house clips alone (`own.py train acoustic --only house`, planned) once enough dry house clips exist.

## Interface for the steering agent

- `python tools/own.py write SCORE [--voice V] [--out SET]` writes `sounds/SET/SOUND-v1-1.wav` (stereo, 44.1 kHz, 24 bit; the file starts at beat 0 of the score, so a word written at `@4` sounds on beat 4; consonants before a vowel are sung ahead of the beat, the vowel lands on it), `words.json` and `notes.json` (start second, length, midi of every written note of take 1: what to measure timing and pitch against).
- Score lines are those of `tools/vocal.py` (`bpm`, `key`, `sound`, `take`, `@BEAT word:NOTE:BEATS ...`, `_:BEATS` rests, `/` between syllables, `~` between notes on one syllable, `!` louder, `?` softer). Extra: `voice NAME like=V mix=... breath=.. tension=.. energy=.. vibrato=.. life=.. tech=.. depth=..` defines a voice in the score; a `take` accepts the same keys for that take, plus `seed pan gain late harm oct loose` as in vocal.py (harmonies and doubles are takes).
- From Python: `import own; syl = own.phrase(text, bpm); audio, lead = own.perform(syl, own.voice("ana"), seed)`; `lead` is the seconds of audio before beat 0 of the phrase. `own.timeline(syl, own._durs())` gives every phoneme's start and end.
- Per-word controls inside a line (planned next, tell me if you need another form): a fourth field `word:NOTE:BEATS:breath=1,energy=2,vibrato=0`.

## What I need from the other agents

- Data agent: clips in the contract above (real men first), and a note in your own file of what was added so I can name voices after them.
- Steering agent: use `--out` so sets do not collide; report timing errors you measure (which phonemes come early or late against the beat) so the duration model can be corrected at the source.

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

## Version 2 (training now, started 22:34)

After the person's first ratings (soft 3/5, hook 2/5: "too soft", "muddier", "doesn't finish the consonants at the end of words") the model was rebuilt and restarted from zero; v1 stays usable for comparison (`OWN_ACOUSTIC=acoustic-v1 OWN_PITCH=pitch-v1 python tools/own.py write ...`).

What changed (all in `tools/own.py`; `NEW` holds the shape of a new model, an old checkpoint keeps its own):
- decoder width 384 -> 512 (10.7M weights), batch 24 x 256 frames;
- consonant frames count 2.5x in both losses (the words are in the consonants; vowels dominated the loss);
- a fourth expression input, **articulation**: how firmly each consonant was made (per consonant, not smoothed), rendered through the voice key `clarity`;
- guidance: 10% of training samples get no conditioning, so `sharp` (1..3) can push a render away from the average, against "muddy";
- **style** input (`studio | house | teacher`) and language input in the acoustic model, style in the performance model; singer table 1024;
- wet-tier clips are kept away from the acoustic model;
- the pitch model became a **performance model**: it draws pitch movement together with loudness, breath and tension movement inside notes (4 curves from one sample), so a held note moves as one gesture; `life` scales it, `vibrato` scales the fast pitch part;
- consonant lengths follow tempo: per consonant, log(length) = a + b log(syllable length) fitted on the singers (`Data.finish`); a crowded syllable gives up vowel before consonants (never below half length), word-final consonants before a rest keep their slow-tempo length;
- per-word controls in the score: `word:NOTE:BEATS:energy=2,vibrato=0,breath=1,clarity=1,tech=falsetto`.

Resume commands (exactly as running):

    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train acoustic --steps 150000 --batch 24 > models/own/logs/run-acoustic.out 2>&1 &
    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train pitch --steps 20000 > models/own/logs/run-pitch.out 2>&1 &
    nohup models/own/src/loop.sh > /dev/null 2>&1 &     # prep every 4 minutes, 4 workers
    BASE="https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main/" nohup python3 models/own/src/dl_gts.py models/own/data/dl/gts_en_meta.json models/own/data/gts 4 > models/own/logs/dl_gts.log 2>&1 &

`--steps` is "this many more"; both resume from `models/own/ckpt/{acoustic,pitch}.pt`, which are rewritten every 1000 steps; numbered copies every 5000. Speed: 0.14 s/step alone (30k frames/s), slower while both run. Data at start: 10.1 h (EN-Alto-1 3.2 h, EN-Alto-2 4.4 h, EN-Tenor-1 2.5 h and growing: 1261 of 1845 clips; the two altos are nearly complete). VocalSet download resumed with 4 connections (`PAR=4 bash models/own/src/pdl.sh URL OUT SIZE 32`; 2.17 of 2.49 GB): once `models/own/data/dl/VocalSet.zip` exists, unzip it to `models/own/data/vocalset/` and `own.py prep` picks up its vowel takes by itself (`vowel_notes`: no aligner needed; singers become `VS-f1` ... `VS-m11`, techniques belt, breathy, fry, straight, vibrato, trill become `tech` flags). Its lyric excerpts are not used.

Machine rules (from the coordinator): prep workers and download connections at 4 or fewer, test renders one at a time with `nice -n 10`, check `memory_pressure | tail -1` before anything large.

## Versions: what each changes and what it should fix

| version | state | what changed | expected to fix |
| --- | --- | --- | --- |
| v1 | stopped at 14k steps; `ckpt/acoustic-v1.pt`, `ckpt/pitch-v1.pt` | first model: 6.7M weights, 2 altos, rule pitch, later an early pitch model | proved the route: rated soft 3/5, hook 2/5 |
| v2 | **training now** (`ckpt/acoustic.pt`, `ckpt/pitch.pt`), first listening milestone at 20-30k steps | wider decoder (10.7M), consonant frames weigh 2.5x, articulation input (`clarity`), guidance (`sharp`), style and language inputs, performance model (pitch + loudness/breath/tension movement together), tempo-aware consonant lengths and protected word endings, a real tenor, per-word controls | "doesn't finish the consonants", "too soft", "muddier", monotone held notes, "sounds sped up" |
| v3 | **being built** while v2 trains; the long overnight run | (1) singer given as a speaker embedding computed from audio (CAM++, `models/cast/spk/campplus.onnx`) beside the singer table, so any dry recording becomes a voice without retraining and voices can be mixed; (2) many more singers: every GTSinger language (about 20 singers, non-English sounds as their own phoneme tokens, shared consonants and cardinal vowels mapped to ours), VocalSet's 20 singers, teacher clips (`T-*`), house clips; (3) pitch-shift augmentation with the shift as an input, which widens every voice's range and gives a formant ("size/gender") dial; (4) house drawn 3x | men and women in many voices, voices from a reference, range, house flavour; with more data and steps, less mud |

## Render settings for sweeps (for the evaluation agent)

Every key below can be set for a whole render without touching the score: `python tools/own.py write scores/grid.txt --out SET --set depth=.7,sharp=1.5,steps=32` (use a distinct `--out` per setting; one render at a time, `nice -n 10`). `python tools/own.py check SET` then prints words, pitch, tone against real singers and weak consonants per sound; `sounds/SET/{words,notes,phones}.json` hold the truth to measure against.

| key | range (default) | what it does |
| --- | --- | --- |
| `depth` | 0..1 (.5) | how much the flow decoder re-imagines of the smooth first guess: 0 = smooth and plain (most intelligible early in training, most muddy), 1 = everything from noise (most detail, least stable early) |
| `sharp` | 1..3 (1) | guidance: pushes the sound away from the average; costs 2x time; only v2+ |
| `steps` | 8..64 (24) | solver steps |
| `life` | 0..2 (1) | loudness, breath and tension movement inside notes and phrases |
| `vibrato` | 0..2 (1) | scale on the fast pitch movement |
| `tune` | 0..1 (.7) | how exactly notes are centred on the written pitch |
| `clarity` | -2..3 (0) | consonant firmness; only v2+ |
| `energy`, `breath`, `tension` | -3..3 (0) | expression, in that singer's standard deviations |
| `style` | studio, house, house:1.5 ... (studio) | which world it is sung in (needs house data to mean anything) |
| `tech` | names joined by + | mix falsetto breathy pharyngeal vibrato glissando (belt fry straight trill once VocalSet is in) |
| `mix` | SINGER:W,... | singer blend; `--voice NAME` picks a named voice instead |

The same keys work per take in a score and (energy, breath, tension, clarity, vibrato, tech) per word. Seeds: `take seed=N` gives a different performance of the same line.

## How a render is measured (`own.py check SET`, `own.py snap TAG`, `own.py verify VOICE`)

- **words**: share of the written words speech-to-text (faster-whisper small) gets back.
- **pitch**: median cents between the sung pitch (30-90% of each note) and the written note, and the share of notes within 50 cents.
- **tone against the real recordings of the same singer**, in that singer's standard deviations (`tone()`, `realstats()`, cached in `models/own/realstats.json`): contrast (spectral peaks against valleys, 300-3000 Hz), air (6-12 kHz against 300-3000 Hz), definition (how sharply neighbouring bands differ under 2.5 kHz: clear harmonics against a smear), movement (frame-to-frame change). "Muddy" reads as contrast and definition far below 0.
- **consonants**: each consonant's loudness against the vowel beside it, compared with how people make that consonant (`conlev()`); the mean over the line in sd, and a list of weak ones (below -1.5 sd), marked when they end a word before a silence. This is the check for "doesn't finish the consonants at the end of words".
- **verify**: one line sung with each control low / neutral / high on the same seed, and the thing the control should change is measured (energy: loudness; breath: noise between harmonics; tension: spectral tilt; clarity: consonant level; vibrato: cents on the held note; life: loudness movement in the held note; sharp: vowel contrast; oct: the note). Appends to `models/own/logs/verify.log`.

First numbers of v2 at 1000 steps (so the trend can be read later): first line words 100%, grid hook 53%, man (now a real tenor) 70%; tone contrast -4.3 sd, definition -5.2 sd (very muddy, as expected this early); consonants +0.1 sd. On v1 (12k) `verify` showed breath, tension, vibrato, life and oct working, energy uneven, clarity and sharp without effect (v1 has no such inputs).

## House flavour (plan; the person: "studio singers is totally fine, house is for extra flavour, double up or introduce more house into the training set")

Studio singers are the base that teaches words and notes. House is weighted up and made a dial:

1. **Style input.** Both models take `studio | house | teacher`. At render time the style is a direction with an amount: `style=house` (as house records), `style=house:1.5` (further), `style=house:.5` (half way); it is the embedding moved from studio toward house by that factor (`_style`). Per take from the score (`take body=ana style=house:1.5`). Done in code; meaningless until house clips are trained in.
2. **Oversampling.** House clips are drawn 3x more often than their share (`HOUSE`, capped at half of a batch): dry-tier clips in the acoustic batches, dry and wet tiers in the performance model's batches (where the flavour mostly lives: phrasing against the beat, slides, vibrato habits, held notes). Done in code; applies from the next (re)start of training after house clips exist. Restart = stop and rerun the resume commands above.
3. **House finish.** Near the end a short low-rate fine-tune on house only, kept beside the neutral model: `python tools/own.py train acoustic --only house --as acoustic-house --steps 5000 --lr 1e-4` (same for `pitch`), rendered with `OWN_ACOUSTIC=acoustic-house OWN_PITCH=pitch-house`.
4. **Proof.** Once house data is in: the same hook as listening files, neutral and house (`style=house`, `house:1.5`, and the house finish), side by side in `~/Downloads/own model - ...`, plus measured differences (pitch slides, vibrato depth/rate, breathiness, timing against the beat) between them and against the real house clips.
5. Teacher clips in the house idiom (short hooks, repeats, holds over four beats) are the data agent's; they carry `source: teacher` whatever the idiom.

## Known problems / next steps (in order)

1. DONE in code from step 10k on: shallow flow (70% of flow training on t in 0.5..1; render starts from the aux mel, voice key `depth`, default .5) and expression curves smoothed to 0.3 s and dropped 40% of the time.
2. Running now (started 22:18): acoustic to 70k (`logs/run-acoustic.out`), pitch model to 15k (`logs/run-pitch.out`), EN-Tenor-1 download from huggingface.co (`logs/dl_tenor.log`), altos from ModelScope, VocalSet from zenodo, prep loop.
3. Resume acoustic training to 60k+; render `scores/grid.txt` at each 5k milestone to `~/Downloads/own model - ... (N steps).wav`.
4. Train the pitch model (15k steps, light) so pitch movement is learned from the singers instead of `rule_pitch`.
5. Men: EN-Tenor-1 from huggingface.co; then IT/ES/DE male singers (phoneme map + language embedding); VocalSet adapter (vowel-only clips, technique flags belt/fry/straight/breathy/vibrato).
6. Voices: once more singers are in, define mixes in `BUILTIN` (husky alto, bright tenor, soft soprano) and `models/own/voices/*.voice`.
7. An aligner of our own (frame phoneme classifier on the aligned data + Viterbi) so any recording with lyrics can be added: this is what makes the tool improve each time.
