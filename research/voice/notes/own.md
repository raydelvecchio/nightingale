# The studio's own singing model (`tools/own.py`, `models/own/`)

Status file for the "own model" approach. A fresh agent can continue from this file alone. Last update: 2026-12-27 23:30. Every data and training action is also one line in `research/voice/LOG.md` (training itself appends there); where the data came from is in `research/voice/DATA.md` and `data-record/`.

## What it is and why

A score-driven singing model trained on this machine from real singing. One file, `tools/own.py` (it re-runs itself inside `models/own/.venv`). Models, logs, the vocoder and the environment are in `models/own/` (gitignored). **All training data is in `TEMPORARY/own/data/`** (recordings, altered copies, analysed features) and is deleted when training ends; `models/own/data` is only a link to it.

Three learned parts:

1. **Acoustic model** (`models/own/ckpt/acoustic.pt`). Per 11.6 ms frame it takes: phoneme, position inside the phoneme and its length, pitch (Hz), who is singing, technique flags (mix, falsetto, breathy, pharyngeal, vibrato, glissando, belt, fry, straight, trill), four expression curves (energy, breathiness, tension, consonant articulation), style (studio, house, teacher, song) and language. A conv encoder (6 dilated ConvNeXt-style blocks, width 256) predicts a smooth mel (L1 "aux" head); a rectified-flow decoder (ConvNeXt-style blocks with kernel 31, width 512) turns that into a detailed mel, starting from the smooth one ("shallow" flow, `depth`), with classifier-free guidance (`sharp`). 128-bin mel, 44.1 kHz, hop 512. The same recipe as DiffSinger's acoustic model, written small so it trains on Apple MPS.
2. **Performance model** (`models/own/ckpt/pitch.pt`, 3.0M weights): rectified flow over four curves at once: pitch as semitones away from the written note, and the movement of loudness, breath and tension. Conditioned on the notes (this note, the ones before and after, where in the note we are), phonemes, singer, technique, style. It is sampled, so vibrato, slides and the life inside a held note are not averaged away, and every take (seed) is different. Keys `life`, `vibrato`, `tune` scale what it draws.
3. **Vocoder**: the published openvpi `pc-nsf-hifigan` 44.1 kHz (in `models/own/voc/`), used unchanged; the generator code is ported into `tools/own.py`. It is driven by our pitch curve, so pitch is exact by construction. The listener rated vocoder-only copies of real singing 5 of 5.

Why this and not fine-tuning a published acoustic checkpoint: the published English singing checkpoints we can reach are either ONNX voicebanks (not trainable) or big research stacks without our controls; the hard-to-train part is the vocoder, and that one we do take pretrained. With pitch and vocoder given, an acoustic model only has to learn spectral envelopes, which converges in hours on a laptop. We own every input, so every control is ours.

Expression controls are stored as "standard deviations from what this singer usually does on this phoneme" (`Data.learn`, `Data.stat`), so 0 always means natural and no predictor is needed at render time; they are dropped 40% of the time in training.

Consonant lengths follow tempo: per consonant and position, log(length) = a + b log(syllable length), fitted on the singers and saved in the checkpoint (`durs`). A crowded syllable gives up vowel before consonants (never below half length); word-final consonants before a rest keep their slow-tempo length. The vowel lands on the beat, onsets before it.

Stage 1 (`--stage bank`): a voicebank without a network (real phoneme units of one singer, re-timed, joined, vocoded on our pitch). Rough joins; kept as a fallback. It needs the training data, so it stops working after `own.py forget`.

## Versions

| version | state | what changed | expected to fix |
| --- | --- | --- | --- |
| v1 | stopped at 14k steps; `ckpt/acoustic-v1.pt`, `ckpt/pitch-v1.pt` | first model: 6.7M weights, 2 altos, rule pitch, later an early pitch model | proved the route: rated soft 3/5, hook 2/5 ("too soft", "muddier", "doesn't finish the consonants at the end of words") |
| v2 | **training now**: `ckpt/acoustic.pt` (10.75M weights, 6 decoder blocks) to its first listening milestone at 20k steps; `ckpt/pitch.pt` to 20k | wider decoder, consonant frames weigh 2.5x, articulation input (`clarity`), guidance (`sharp`), style and language inputs, performance model, tempo-aware consonant lengths and protected word endings, a real tenor, per-word controls | "doesn't finish the consonants", "too soft", "muddier", monotone held notes, "sounds sped up" |
| v3 | **code ready and tested** (`NEW`, `PNEW` in `tools/own.py`); starts from v2's weights after the v2 milestone and runs overnight | 14.9M weights (9 decoder blocks; the 3 new ones start as identity). New inputs, all starting silent so the grown model sings exactly as v2 on its first step (checked: difference 0): **speaker embedding** (CAM++, 192 numbers from `models/cast/spk/campplus.onnx`) beside the singer table, so any recording can be a voice; **key shift** and **speed** of the clip's second analysis; a fourth style (`song`); 128 phoneme slots (non-English sounds as their own tokens). Data: every GTSinger language, VocalSet, teacher clips, house clips, second analyses, and invented people once the listener passes them. Training set read from disk a window at a time (8 MB of memory per hour of singing), so hundreds of hours fit | men and women in many voices, voices from a reference, range, house flavour; with more data and steps, less mud |

How v3 is started (after v2's milestone files are out; keeps v2 as `acoustic-before-grow-STEP.pt`):

    pkill -f "own.py train"     # right after a save line in the log
    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train acoustic --grow --steps 150000 --batch 24 >> models/own/logs/run-acoustic.out 2>&1 &
    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train pitch --grow --steps 30000 >> models/own/logs/run-pitch.out 2>&1 &

`--grow` rebuilds the checkpoint at the newest shape (`NEW`/`PNEW`), copying everything both have (`grow()`); without it a checkpoint keeps its shape forever. A model without the new inputs is never shown second analyses or invented people, so v2 stays v2.

Ideas weighed and not taken, with the reason: attention blocks in the decoder (the published conv-only backbones reach the 4/5 bar; it would slow every step); a much larger decoder (this machine sees about 1e9 frames a night, an eighth of a standard DiffSinger run, so steps are scarcer than capacity); mel-domain interpolation for pitch or time changes (it blurs resolved harmonics, which is the "mud" complaint; the second analysis is exact instead).

## Data

Where it is: `TEMPORARY/own/data/` (`gts/` GTSinger recordings, `dl/` metadata and download parts, `extra/` and `house/` clips from the other agents, `feat/` analysed English clips, `featx/` clips with non-English sounds). Rule: nothing outside `TEMPORARY/` holds training data.

In training now (23:20): **13.3 hours, 4,914 clips**: EN-Alto-1 3.44 h, EN-Alto-2 4.86 h, EN-Tenor-1 4.76 h (GTSinger English, complete), teacher clips 0.2 h and arriving at about 360 an hour in `extra/T-azure|T-canary|T-leona|T-tiger` (at most 10% of an acoustic batch, never in the performance model). Arriving: GTSinger Italian, German, Spanish, French, Korean, Japanese, Chinese, Russian (500 clips per singer, 4 connections, `models/own/src/dl_all.sh`; Italian at 1,050 of 1,345); they are analysed into `featx/` and join v3 only. VocalSet: 2.36 of 2.49 GB (`PAR=4 bash models/own/src/pdl.sh URL TEMPORARY/own/data/dl/VocalSet.zip 2488206010 32`); once the zip exists unzip it to `TEMPORARY/own/data/vocalset/` and prep picks up its vowel takes by itself (`vowel_notes`: one vowel per take, notes found from the pitch; singers `VS-f1` ... `VS-m11`; techniques belt, breathy, fry, straight, vibrato, trill become `tech` flags).

What prep makes of each recording (`own.py prep`, run every two minutes by `models/own/src/loop.sh` with 2 workers at low priority):

| file beside `feat/SINGER/NAME` | what |
| --- | --- |
| `.npz` | pitch, loudness, breath (noise between harmonics), tilt, phoneme, note, technique per frame; phoneme list, lengths, words; singer, source, tier, tempo |
| `.mel.npy` | the mel picture (float16), read from disk a window at a time during training |
| `.emb.npy` | whose voice it is: the CAM++ speaker embedding |
| `.alt.npy` | a second mel picture of the same clip at another key (1.5 to 5 semitones up or down: analysed through a longer or shorter window, so harmonics and formants move together, exactly) and/or speed (0.78 to 1.27: frames taken further apart). Which key and speed is fixed per clip (`altp`). 30% of v3's lines use it, with key and speed given to the model as inputs, same singer. This is DiffSinger's random pitch shifting and time stretching; it widens every singer's range and gives the `size` dial |

**The record that outlives the data** (`own.py record`, also run at the end of every prep pass): `data-record/gtsinger.jsonl` and `vocalset.jsonl`, one line per source recording (dataset, singer, file, URL, seconds, date fetched, clips made from it), and `data-record/altered.jsonl`, one line per altered copy (what it was made from, with which settings). Lines are only added or updated. Now: 5,831 GTSinger recordings, 5,918 second analyses.

**Emptying the data when training is over**: `python tools/own.py forget` shows what would be deleted and deletes nothing; `python tools/own.py forget --yes` deletes `TEMPORARY/own/data`. It refuses unless the record covers every recording on disk, both models load, the checkpoint carries the consonant lengths, and a test line sings. Not to be run by an agent: the coordinator runs it when the person says training is done.

## Invented people (altered recordings as new singers): not in training yet

The person asked for recordings altered "a little bit to make them sound like different people", for studio and house clips. Round 1 (one formant scale: +2.1, -2.1, -3.0 semitones at the sung pitch): all four files rated 5 of 5, so altering keeps a recording human; but only +2.1 was heard as someone else, and as a child; -2.1 and -3.0 were heard as the original singer.

What was measured after that (8 clips of EN-Alto-1; speaker-embedding similarity of each altered clip to the OTHER recordings of the original singer; an untouched clip reads 0.64 against its own singer and 0.47 against the other real alto, which is the yardstick):

| alteration | similarity | heard as |
| --- | --- | --- |
| formants -2.1 only | 0.39 | the same singer (round 1) |
| formants +2.1 only | 0.44 | a child (round 1) |
| register +3, formants following a third | 0.61 | not sent |
| register -4, low formants -2.4, high -2.0, darker | 0.36 to 0.47 | round 2, waiting |
| register +3.5, low +0.8, high -2.2, less ring, air | 0.44 | round 2, waiting |
| register -3, low -1.0, high -2.6, brighter, more ring | 0.29 to 0.39 | round 2, waiting |

So the embedding passes things the listener hears as the same person: it is a necessary check, not a sufficient one. Formant tracking as a "child check" was tried and dropped (on high sung notes it reads a throat shortened by 13% as longer); instead a woman's formants are never moved up by more than one semitone, by construction.

The method now (`person`, `alter`): the line is re-analysed at a new register (2.5 to 4.5 semitones lower or higher; every harmonic lands exactly where the moved pitch puts it), then only the smooth outline of the spectrum is slid, separately for low and high formants, so the throat follows the register only partly, as between real voices; plus tilt, ring around 3 kHz, optional air and vibrato depth; then the vocoder sings it on the moved pitch. Words 100% the same, pitch within 2 cents, breath within 1.7 dB, noise floor within 2.3 dB.

Round 2 is with the listener (`own model - invented people round 2 - 1 (original) ... 4`). Until it passes, invented copies are **not** made (`own.py prep --invent` turns them on: house first, then English, then the rest; about 3x real time per worker) and never used as new singers; the only alteration in training is the second analysis above. `own.py people WAV [--downloads]` repeats the check on any line.

## Data contract (for the data agents: how a new clip becomes training data)

Put each clip in `TEMPORARY/own/data/extra/SINGER/NAME.wav` (studio, teacher) or `TEMPORARY/own/data/house/SINGER/NAME.wav` (anything taken from records) with a sidecar `NAME.json` beside it. The old paths under `models/own/data/` still work (it is a link). The prep loop analyses every clip that has no `feat/SINGER/NAME.npz` yet; a running training picks new clips up at its next 1000-step save and writes the new size of the set to `research/voice/LOG.md`. To redo a clip, delete its `.npz`, `.mel.npy`, `.alt.npy` and `.emb.npy`.

- **SINGER** (the folder name) is the singer id. One real person = one id across all their clips (for vocals from records: one id per vocalist if known, else per track, prefix `H-`; teacher voices `T-`). No spaces, no `~` (reserved for invented people). Any number of singers: those with three minutes or more get a slot in the model's table (1,024 slots), the rest are known by their speaker embedding alone, which v3 can sing from.
- **wav**: one voice, mono or stereo (averaged), 32 kHz or more, no clipping. **3 to 15 seconds per clip** (cut at silences; training crops 3 s windows). Leave 0.1 to 0.5 s of the real silence or breath at both ends.
- **json** (all lists have one entry per phoneme, in order, covering the whole clip from 0 to its end):
  - `"ph"`: phonemes. The 39 ARPABET sounds of `tools/phones.py` without stress digits, plus `SP` (silence) and `AP` (an audible breath). Stress digits and a `_en` suffix are stripped. GTSinger's labels for other languages (`a_it`, `sh_zh` ...) are understood too. Anything else makes the clip be skipped. When one syllable is sung over several notes, repeat its vowel once per note.
  - `"ph_durs"`: seconds of each phoneme, adding up to the clip length (within 0.5 s, else rescaled, which hurts). Aim for 20 ms at consonants.
  - `"notes"`: the written pitch under each phoneme as a MIDI number, 0 for `SP`/`AP`. A whole-clip transposition is corrected automatically. Without notes the clip trains the acoustic model only.
  - `"words"`: for each phoneme the index of its word. Used to learn consonant lengths. Wanted.
  - `"source"`: `"studio"` (a person recorded dry; `"real"` means the same), `"house"` (a vocal from a house or melodic techno record: acapella or separated stem), `"song"` (a sung vocal of any other kind of music), `"teacher"` (rendered by another model). It is also the style the model can be asked for.
  - `"origin"`: for `house` clips, `"library"` (from the listener's own records: the highest share of training) or `"web"`. Left out means library.
  - `"tier"`: `"dry"` (voice only AND free of audible reverb, delay, doubling and separation residue) or `"wet"`. Default `"dry"`; when in doubt say `"wet"`. Dry clips train everything; wet clips never reach the acoustic model, they train the performance model and the timing statistics only, so they still need correct `ph`, `ph_durs` and `notes`.
  - `"bpm"`, `"beat0"` (seconds inside the clip of any one beat), `"key"`: wanted for every clip from a record.
  - `"lang"`: `"en"` unless stated (`it es de fr zh ja ko ru`).
  - `"tech"`: optional list from `mix falsetto breathy pharyngeal vibrato glissando belt fry straight trill`.
- Pitch is measured by prep; do not supply it.
- Check a batch: `python tools/own.py prep` must not print `skip` for it; `python tools/own.py data` lists hours per category and the share of each batch.
- Records of sources: each agent writes its own `data-record/*.jsonl`; the second analyses and invented copies of every clip are recorded by `own.py record` in `data-record/altered.jsonl`.

## House flavour: what each batch is made of

The person: "studio singers is totally fine, house is for extra flavour"; then "i want a very high representation of acapellas from our own house tracks". Categories (`_cat`): `lib` = vocals from the listener's own house records, `house` = other house vocals, `song` = other sung music, `teach` = teacher clips, `studio` = the rest. Shares (`SHARE` in `tools/own.py`), each reached once the category holds "enough" hours and smaller in proportion below that, so a few minutes of house are not repeated until memorised:

| category | acoustic batch (dry tier only) | enough | performance batch (dry and wet) | enough |
| --- | --- | --- | --- | --- |
| lib | 35% | 1 h | 50% | 0.5 h |
| house | 20% | 2 h | 30% | 1 h |
| song | 10% | 3 h | 5% | 3 h |
| teach | 10% | 1 h | never | |
| studio | what is left (at least 25%) | | what is left (at least 15%) | |

Inside a category 35% of the lines would come from its invented people (`INVENT`, once they exist), and 30% of all lines are a second analysis (`ALT`). The evidence rule for raising or lowering shares: every 5,000 steps the snapshot writes the words understood on the hook to `models/own/logs/renders.log` and the log; if words fall by more than 10 points after house joins, lower `lib` and `house` in `SHARE` and restart.

The dial: both models take the style. At render time it is a direction with an amount: `style=house`, `style=house:1.5`, `style=house:.5` (`_style` moves the style vector from studio toward house by that factor), per take or for a whole render (`--set style=house`). Meaningless until house clips are trained in.

House finish, near the end: `python tools/own.py train acoustic --only house --as acoustic-house --steps 5000 --lr 1e-4` (same for `pitch`), rendered with `OWN_ACOUSTIC=acoustic-house OWN_PITCH=pitch-house`, kept beside the neutral model.

Proof once house data is in: the same hook neutral and house (`style=house`, `house:1.5`, the house finish) as listening files, with measured differences (slides, vibrato, breath, timing against the beat).

## Commands

    python tools/own.py setup                      # venv + vocoder (done here)
    CAP=500 models/own/src/dl_all.sh               # GTSinger, every language, 4 connections, resumable
    nohup models/own/src/loop.sh 2 > /dev/null 2>&1 &      # prep every 2 minutes with 2 workers (analysis, speaker embedding, second analysis, record)
    python tools/own.py prep [--workers N] [--budget SECONDS] [--invent]
    python tools/own.py data                       # hours per category, share of each batch
    python tools/own.py record | forget [--yes]    # write data-record/; empty the training data (never run by an agent)
    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train acoustic --steps 144000 --batch 24 >> models/own/logs/run-acoustic.out 2>&1 &
    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train pitch --steps 6000 >> models/own/logs/run-pitch.out 2>&1 &
    python tools/own.py write scores/grid.txt --out grid-own [--voice V] [--set key=value,...]   # -> sounds/grid-own/*.wav (use --out so sets do not collide)
    python tools/own.py check grid-own             # words, pitch, tone against real singers, weak consonants
    python tools/own.py verify [VOICE] [NOTE]      # does each control do what it says
    python tools/own.py snap TAG [--downloads LABEL] | try "words" VOICE NOTE | voices | people WAV [--downloads]

`--steps` is "this many more". Both runs resume from `models/own/ckpt/{acoustic,pitch}.pt`, rewritten every 1000 steps; numbered copies and a snapshot (first lines + `scores/grid.txt` into `sounds/grid-own`, measured into `models/own/logs/renders.log`) every 5000. `--as NAME` trains into another checkpoint, `--from NAME` starts from one, `--only house` restricts the data, `--grow` moves a checkpoint to the newest shape. Logs: `models/own/logs/train-*.log` (loss: smooth picture, flow), `run-*.out`, `prep.log`, `renders.log`, `verify.log`. Speed: v2 0.14 s/step alone at batch 16 (30k frames/s), 0.25 to 0.4 at batch 24 with the performance model and prep running.

Machine rules (from the coordinator): prep at 2 workers, downloads at 4 connections or fewer, test renders one at a time with `nice -n 10`, check `memory_pressure | tail -1` before anything large. Scripts live in `models/own/src/` (`patch/` holds the patches that turned v2's code into v3's; `test_next.py` re-checks prep, the training set, batches and growing).

## Render settings (for sweeps and for the evaluation agent)

Every key can be set for a whole render without touching the score: `python tools/own.py write scores/grid.txt --out SET --set depth=.7,sharp=1.5,steps=32` (a distinct `--out` per setting; one render at a time, `nice -n 10`). `python tools/own.py check SET` then prints the measures; `sounds/SET/{words,notes,phones}.json` hold the truth to measure against.

| key | range (default) | what it does |
| --- | --- | --- |
| `depth` | 0..1 (.5) | how much the flow decoder re-imagines of the smooth first guess: 0 = smooth and plain, 1 = everything from noise |
| `sharp` | 1..3 (1) | guidance: pushes the sound away from the average; costs 2x time |
| `steps` | 8..64 (24) | solver steps |
| `life` | 0..2 (1) | loudness, breath and tension movement inside notes and phrases |
| `vibrato` | 0..2 (1) | scale on the fast pitch movement |
| `tune` | 0..1 (.7) | how exactly notes are centred on the written pitch |
| `clarity` | -2..3 (0) | consonant firmness |
| `energy`, `breath`, `tension` | -3..3 (0) | expression, in that singer's standard deviations |
| `style` | studio, house, house:1.5 ... (studio) | which world it is sung in |
| `tech` | names joined by + | mix falsetto breathy pharyngeal vibrato glissando (belt fry straight trill once VocalSet is in) |
| `mix` | SINGER:W,... | singer blend; `--voice NAME` picks a named voice instead |
| `ref` | a path, or a name in `cast/` | v3: the voice on a recording (sung or spoken); `--voice cast/NAME/ref.wav` works too. On v2 it takes the three most similar singers it knows |
| `size` | -4..4 (0) | v3: semitones the body is made larger (-) or smaller (+) while the notes stay |
| `oct` | whole octaves | added to every note |

The same keys work per take in a score and (energy, breath, tension, clarity, vibrato, tech) per word: `hold:A4:2:energy=2,vibrato=0`. `take seed=N` gives another performance of the same line.

## How a render is measured

- **words**: share of the written words speech-to-text (faster-whisper small) gets back.
- **pitch**: median cents between the sung pitch (30 to 90% of each note) and the written note, and the share of notes within 50 cents.
- **tone against the real recordings of the same singer**, in that singer's standard deviations (`tone`, `realstats`, cached in `models/own/realstats.json`): contrast (spectral peaks against valleys, 300 to 3000 Hz), air (6 to 12 kHz against 300 to 3000 Hz), definition (how sharply neighbouring bands differ under 2.5 kHz), movement (frame-to-frame change). "Muddy" reads as contrast and definition far below 0.
- **consonants**: each consonant's loudness against the vowel beside it, compared with how people make that consonant (`conlev`); the mean over the line in sd, and a list of weak ones (below -1.5 sd), marked when they end a word before a silence.
- **verify**: one line sung with each control low, neutral and high on the same seed, and the thing the control should change is measured. Appends to `models/own/logs/verify.log`.
- Timing yardstick from the neural agent: `python tools/neural.py timing FILE.wav SCORE [SOUND]` measures vowel onsets against the written beat (it read -2 to -4 ms on the neural hooks).

## Measurements so far

| model | first line (alto) | first line (man) | hook at 128 BPM, 5 voices | tone on the first line (sd from real) |
| --- | --- | --- | --- | --- |
| v1, 12k steps | - | no man yet | words 47% at depth .5 (61% at 0, 37% at .7); pitch 8 cents (rule pitch) | not measured |
| v2, 1,000 steps | words 100% | 80% | 51%; pitch 25 to 35 cents | contrast -4.3, definition -4.7 |
| v2, 5,000 steps (performance model at 12k) | words 100%, pitch 10 cents, 100% of notes within 50 | 100%, 17 cents | 51% (hook 30%, alt 32%, soft 60%, belt 45%, man 90%); pitch 9 to 40 cents, 64 to 73% of notes within 50 | alto: contrast -0.2, definition -1.0, consonants -0.4; man: contrast -4.7, definition -3.8 |

Reading: the alto's tone is already near the real recordings on a slow line at 5,000 steps (v1 never was); the fast second half of the hook and the man's tone are what is missing. `tools/judge.py` on v1: smooth picture 1.6 to 1.8 stars, flow 1.9 to 2.3; real singer 4.8. Nothing here is claimed to sound human: the listener's ratings decide (v1: 3 and 2 of 5; the bar is 4).

`verify` on v1 (12k): breath, tension, vibrato, life and oct work; energy uneven; clarity and sharp had no effect (v1 has no such inputs). To be repeated on v2 at the milestone.

Listening files sent (`~/Downloads`): `own model - early alto hook (12k steps).wav`, `own model - early alto soft (12k steps).wav` (v1); `own model - invented people check 1 (original) ... 4`; `own model - invented people round 2 - 1 (original) ... 4`.

## Interface for the steering agent

- `python tools/own.py write SCORE [--voice V] [--out SET] [--set key=value,...]` writes `sounds/SET/SOUND-v1-1.wav` (stereo, 44.1 kHz, 24 bit; the file starts at beat 0 of the score, so a word written at `@4` sounds on beat 4; consonants before a vowel are sung ahead of the beat, the vowel lands on it), `words.json`, `notes.json` (start second, length, midi of every written note of take 1) and `phones.json` (every phoneme with its start and end).
- Score lines are those of `tools/vocal.py`. Extra: `voice NAME like=V mix=... breath=.. ...` defines a voice in the score; a `take` accepts the same keys, plus `seed pan gain late harm oct loose` as in vocal.py.
- From Python: `import own; syl = own.phrase(text, bpm); audio, lead = own.perform(syl, own.voice("ana"), seed)`; `lead` is the seconds of audio before beat 0 of the phrase. `own.timeline(syl, own._durs())` gives every phoneme's start and end.

## What I need from the other agents

- Data agents: clips in the contract above; `origin` on every house clip; `tier` honest (wet when in doubt); `bpm` and `beat0` on everything from a record. Men and fast lines (syllables under 0.25 s) are the most useful studio additions.
- Steering agent: use `--out` so sets do not collide; report timing errors you measure (which phonemes come early or late against the beat) so the duration model can be corrected at the source.
- Evaluation agent: sweep `depth`, `sharp`, `steps`, `clarity`, `life` on `scores/grid.txt` at each numbered checkpoint (`OWN_ACOUSTIC=acoustic-20000 python tools/own.py write ... --set ...`) and say which setting wins on words, word endings, mud and pitch.

## Known problems and next steps (in order)

1. v2 milestone at 20k acoustic steps (about 00:30): sweep render settings on the hook, pick by measurement, send the best one or two as `own model - ... (20k steps).wav` plus one line that proves a control; run `verify`; write the numbers here and in the log.
2. Start v3 (commands above) for the overnight run; check after 1,000 steps that the log shows the growing set and the batch shares, and that the first snapshot's words did not fall.
3. Invented people: wait for the round 2 ratings. If they pass: `prep --invent` in the loop (house first), record them, and they join v3 as new singers. If not: keep them out, or use them only as same-singer augmentation.
4. When house clips arrive: confirm with `own.py data` that they land in `lib`/`house`, watch words at the next snapshots, then the neutral-against-house listening files.
5. `verify` needs a measure for `size` and `ref` (formant position; similarity of a render's speaker embedding to the reference recording).
6. The hook's fast second half ("don't let go till the light") is where words are lost: compare phoneme timing with `neural.py timing`, and check weak consonants in `own.py check`.
7. Voices: once more singers are in, define mixes in `BUILTIN` and `models/own/voices/*.voice` (husky alto, bright tenor, soft soprano, a bass from the Italian and Spanish singers).
8. An aligner of our own is the data agent's (`tools/align.py`); the 38 local `singers/*.wav` takes and VocalSet's lyric excerpts wait for it.
