# The studio's own singing model (`tools/own.py`, `models/own/`)

Status file for the "own model" approach. A fresh agent can continue from this file alone. Last update: 2026-12-28 00:50. Every data and training action is also one line in `research/voice/LOG.md` (training itself appends there); where the data came from is in `research/voice/DATA.md` and `data-record/`.

## What it is and why

A score-driven singing model trained on this machine from real singing. One file, `tools/own.py` (it re-runs itself inside `models/own/.venv`). Models, logs, the vocoder and the environment are in `models/own/` (gitignored). **All training data is in `TEMPORARY/own/data/`** (recordings, altered copies, analysed features) and is deleted when training ends; `models/own/data` is only a link to it.

Three learned parts:

1. **Acoustic model** (`models/own/ckpt/acoustic.pt`). Per 11.6 ms frame it takes: phoneme, position inside the phoneme and its length, pitch (Hz), who is singing, technique flags (mix, falsetto, breathy, pharyngeal, vibrato, glissando, belt, fry, straight, trill), four expression curves (energy, breathiness, tension, consonant articulation), style (studio, house, teacher, song, spoken), language and, in version 3, accent, the speaker embedding of the voice, and how far the clip's key and speed were moved. A conv encoder (6 dilated ConvNeXt-style blocks, width 256) predicts a smooth mel (L1 "aux" head); a rectified-flow decoder (ConvNeXt-style blocks with kernel 31, width 512) turns that into a detailed mel, starting from the smooth one ("shallow" flow, `depth`), with classifier-free guidance (`sharp`). 128-bin mel, 44.1 kHz, hop 512. The same recipe as DiffSinger's acoustic model, written small so it trains on Apple MPS.
2. **Performance model** (`models/own/ckpt/pitch.pt`, 3.0M weights): rectified flow over four curves at once: pitch as semitones away from the written note, and the movement of loudness, breath and tension. Conditioned on the notes (this note, the ones before and after, where in the note we are), phonemes, singer, technique, style. It is sampled, so vibrato, slides and the life inside a held note are not averaged away, and every take (seed) is different. Keys `life`, `vibrato`, `tune` scale what it draws.
3. **Vocoder**: the published openvpi `pc-nsf-hifigan` 44.1 kHz (in `models/own/voc/`), used unchanged; the generator code is ported into `tools/own.py`. It is driven by our pitch curve, so pitch is exact by construction. The listener rated vocoder-only copies of real singing 5 of 5.

Why this and not fine-tuning a published acoustic checkpoint: the published English singing checkpoints we can reach are either ONNX voicebanks (not trainable) or big research stacks without our controls; the hard-to-train part is the vocoder, and that one we do take pretrained. With pitch and vocoder given, an acoustic model only has to learn spectral envelopes, which converges in hours on a laptop. We own every input, so every control is ours.

Expression controls are stored as "standard deviations from what this singer usually does on this phoneme" (`Data.learn`, `Data.stat`), so 0 always means natural and no predictor is needed at render time; they are dropped 40% of the time in training.

Consonant lengths follow tempo: per consonant and position, log(length) = a + b log(syllable length), fitted on the singers and saved in the checkpoint (`durs`; the newest fit is also in `models/own/durs.json`). A consonant with few examples shares the slope of the others (CH had almost none at fast tempo and stayed 134 ms long at 128 BPM; now 100). Consonants before a vowel are sung in the time of the syllable before them, so their length follows the shorter of the two syllables. A crowded syllable gives up vowel before consonants (never below half length). The vowel lands on the beat, onsets before it. **A stop that ends a phrase is fed 1.6 times its usual length** (voiced ones 1.3): the teacher voices take 128 ms there against 70 to 104 elsewhere, the studio singers 105 ms; see "Word endings".

Each take's noise is tied to its phonemes, not to the clock (`anchored`): when a word is moved a few frames, it is sung the same way at its new place (the moved word differs from itself by 0.15 to 0.21 in the mel picture, against 0.27 to 0.48 with clock noise and 1.0 for another seed). First notes of phrases: the settled part of every note is pulled toward the written pitch (`tune`), and the scoop into a phrase's first note is held to what 9 of 10 real ones do (`ATTACK`: at most 1.9 semitones under at the vowel's start, 0.9 at 150 ms, 0.6 at 200 ms).

Stage 1 (`--stage bank`): a voicebank without a network (real phoneme units of one singer, re-timed, joined, vocoded on our pitch). Rough joins; kept as a fallback. It needs the training data, so it stops working after `own.py forget`.

## Versions

| version | state | what changed | expected to fix |
| --- | --- | --- | --- |
| v1 | stopped at 14k steps; `ckpt/acoustic-v1.pt`, `ckpt/pitch-v1.pt` | first model: 6.7M weights, 2 altos, rule pitch, later an early pitch model | proved the route: rated soft 3/5, hook 2/5 ("too soft", "muddier", "doesn't finish the consonants at the end of words") |
| v2 | **stopped at 17,000 acoustic steps** (kept: `ckpt/acoustic-before-grow-17000.pt`, 10.75M weights) with the performance model at 20,000 (`ckpt/pitch-20000.pt`). **This pair is what a render sings with today** (`ckpt/use.json`, see "Which checkpoint a render sings with") | wider decoder, consonant frames weigh 2.5x, articulation input (`clarity`), guidance (`sharp`), style and language inputs, performance model, tempo-aware consonant lengths and protected word endings, a real tenor, per-word controls | three-seed numbers at step 15,000, depth 0.3: words 84%, word endings 4 of 6, mud 39 dB: every number above version 1's row; the listener then said "voices are getting a bit shakier" (see "Shake") |
| v3 | **training since 00:13** from v2's weights: `ckpt/acoustic.pt` (toward 167,000 steps, the long run) and `ckpt/pitch.pt` (to 35,000) | 14.9M weights (9 decoder blocks; the 3 new ones start as identity). New inputs, all starting silent so the grown model sang exactly as v2 on its first step (checked: difference 0): **speaker embedding** (CAM++, 192 numbers from `models/cast/spk/campplus.onnx`) beside the singer table, so any recording can be a voice; **key shift** and **speed** of the clip's second analysis; styles `song` and `spoken`; **an accent table** (16 slots); 128 phoneme slots (non-English sounds as their own tokens); **the release of each stop and affricate as a sound of its own**, weighing 6 in the loss (see "Word endings"). Data: every GTSinger language as it arrives, VocalSet's 20 singers, teacher clips, NUS-48E and house clips when they arrive, second analyses, invented people inside the same-sex rule. Lines are drawn singer first. Training set read from disk a window at a time (8 MB of memory per hour of singing), so hundreds of hours fit | men and women in many voices ("converging on the same set of female voices" is what the listener heard: every voice so far was one of two altos), voices from a reference, range, accents once real accent data is in, house flavour; with more data and steps, less mud |

How the runs are stopped and continued (both resume from their last save, written every 1,000 steps; stop right after a save line in `models/own/logs/run-*.out`):

    pkill -f "own.py train acoustic"; pkill -f "own.py train pitch"
    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train acoustic --steps 140000 --batch 24 >> models/own/logs/run-acoustic.out 2>&1 &
    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train pitch --steps 5000 >> models/own/logs/run-pitch.out 2>&1 &

`--steps` is "this many more". `--grow` (used once, at 17,000) rebuilds a checkpoint at the newest shape (`NEW`/`PNEW`), copying everything both have (`grow()`); without it a checkpoint keeps its shape forever. If the graphics chip is needed for the data work, stop both after a save; nothing is lost. Speed tonight: 0.3 s a step alone, 0.5 with the performance model beside it, over 1 s when the aligner's training and test renders share the chip.

**Which checkpoint a render sings with.** `own.py write`, `try` and everything built on them sing with the pair named in `models/own/ckpt/use.json` (now `acoustic-before-grow-17000` + `pitch-20000`: the last pair measured over three seeds), not with the newest save, because version 3 has only begun learning its new singers. `python tools/own.py use` shows it; `use acoustic=NAME pitch=NAME` sets it; `use newest` removes the pin. `OWN_ACOUSTIC=acoustic OWN_PITCH=pitch` in front of a command sings with the newest save (the evaluation agent's sweep and the snapshots always do). Move the pin when a version 3 save beats the pinned pair on the three-seed numbers; the cast (other singers than the two altos and the tenor) exists only in version 3.

Ideas weighed and not taken, with the reason: attention blocks in the decoder (the published conv-only backbones reach the 4/5 bar; it would slow every step); a much larger decoder (this machine sees about 1e9 frames a night, an eighth of a standard DiffSinger run, so steps are scarcer than capacity); mel-domain interpolation for pitch or time changes (it blurs resolved harmonics, which is the "mud" complaint; the second analysis is exact instead).

## Data

Where it is: `TEMPORARY/own/data/` (`gts/` GTSinger recordings, `dl/` metadata and download parts, `extra/` and `house/` clips from the other agents, `feat/` analysed English clips, `featx/` clips with non-English sounds). Rule: nothing outside `TEMPORARY/` holds training data.

Analysed at 00:45 on 12-28: **39.4 hours of recordings in 39 voices**: 35 real singers (18 men, 17 women) and the 4 teacher voices (2 and 2); plus 2.6 hours of invented-person copies (2 voices). At midnight the model had heard 3 real singers.

| shelf (`_cat`) | what | hours | voices |
| --- | --- | --- | --- |
| `studio` | GTSinger English: EN-Alto-1 3.44 h, EN-Alto-2 4.86 h, EN-Tenor-1 4.76 h (complete). NUS-48E's 12 English singers join this shelf when their phone timings arrive | 13.1 | 3 |
| `world` | GTSinger in the singers' own languages: Italian (two basses, a soprano) 4.95 h, Korean (two sopranos, a tenor) 4.51 h, French (soprano, tenor) 3.36 h, Spanish (bass, soprano) 2.80 h, German (soprano, tenor) 2.64 h; Japanese and Chinese are fetched and being analysed, Russian arriving (500 clips per singer, `models/own/src/dl_all.sh`). The web collector fetches the clips beyond those 500 into `TEMPORARY/web/gtsinger/` (Spanish first); prep reads them from there | 18.3 | 12 |
| `vow` | VocalSet: 20 trained singers (9 women `VS-f1..9`, 11 men `VS-m1..11`), one vowel per take on scales, arpeggios and long tones; techniques belt, breathy, fry, straight, vibrato, trill as `tech` flags (`vowel_notes` finds the notes from the pitch). They teach 20 more throats, not words | 7.2 | 20 |
| `teach` | lines sung by the four DiffSinger voices rated 4, exact timings (`tools/teach.py`, `extra/T-*`): at most 15% of an acoustic batch, never in the performance model | 0.9 | 4 |
| `lib`, `house`, `song`, `spoken` | vocals from the listener's own house records, other house vocals, other sung music, accented speech: none analysed yet (the data agents are fetching and separating) | 0 | 0 |

Known flaw: 20 VocalSet takes whose file names lack the singer were filed under two false singers (`feat/VS-arpeggios`, `feat/VS-scales`, 0.03 h). Prep now names the singer by folder; delete those two folders at the next restart of training (not while it runs: a running training reads its clips from disk).

**NUS-48E** (12 singers, sung and read English, phone timings by hand): `models/own/src/nus.py` cuts each recording at its silences into clips of 3 to 15 seconds in the data contract (`extra/NUS-SINGER/sNN_KKK.wav` as `studio`; with `--read` the spoken takes as `spoken` under the same singer id; syllables stand in for words; no notes, so acoustic model only; one line per source recording in `data-record/nus48e-cuts.jsonl`). The prep loop runs it every pass. Tested on a made-up annotation only: at 00:45 the recordings of four singers had arrived under `TEMPORARY/web/sets/nus48e/corpus/` without their `.txt` timings, so no clip exists yet. When they do: check `own.py data` shows `NUS-*` voices on the `studio` shelf and listen to one clip against its labels.

What prep makes of each recording (`own.py prep`, run by `models/own/src/loop.sh` with 2 workers at low priority: every pass cuts NUS-48E, analyses every new recording, then spends five minutes on invented-person copies, then waits three minutes):

| file beside `feat/SINGER/NAME` | what |
| --- | --- |
| `.npz` | pitch, loudness, breath (noise between harmonics), tilt, phoneme, note, technique per frame; phoneme list, lengths, words; singer, source, tier, tempo |
| `.mel.npy` | the mel picture (float16), read from disk a window at a time during training |
| `.emb.npy` | whose voice it is: the CAM++ speaker embedding |
| `.rel.npy` | per frame, whether a stop is being released (made when a version 3 training first reads the clip) |
| `voice.json` (one per singer) | sex (from the voice type in the name, else from the median pitch) and the range sung (5th to 95th percentile): what an invented person made from this singer must respect |
| `.alt.npy` | a second mel picture of the same clip at another key (1.5 to 5 semitones up or down: analysed through a longer or shorter window, so harmonics and formants move together, exactly) and/or speed (0.78 to 1.27: frames taken further apart). Which key and speed is fixed per clip (`altp`). 30% of v3's lines use it, with key and speed given to the model as inputs, same singer. This is DiffSinger's random pitch shifting and time stretching; it widens every singer's range and gives the `size` dial |

**The record that outlives the data** (`own.py record`, also run at the end of every prep pass): `data-record/gtsinger.jsonl` and `vocalset.jsonl`, one line per source recording (dataset, singer, file, URL, seconds, date fetched, clips made from it), and `data-record/altered.jsonl`, one line per altered copy (what it was made from, with which settings). Lines are only added or updated. At 00:45: 10,232 GTSinger recordings, 3,612 VocalSet recordings (both complete for what is on disk), and the altered copies made so far (grows with every prep pass).

**Emptying the data when training is over**: `python tools/own.py forget` shows what would be deleted and deletes nothing; `python tools/own.py forget --yes` deletes `TEMPORARY/own/data`. It refuses unless the record covers every recording on disk, both models load, the checkpoint carries the consonant lengths, and a test line sings. Not to be run by an agent: the coordinator runs it when the person says training is done.

## Invented people (altered recordings as new singers): on, by the rule from the listener's two rounds

The person asked for recordings altered "a little bit to make them sound like different people", for studio and house clips alike.

**Round 1** (one formant scale: +2.1, -2.1, -3.0 semitones at the sung pitch): all four files rated 5 of 5, so altering keeps a recording human; but only +2.1 was heard as someone else, and as a child; -2.1 and -3.0 were heard as the original singer.

**Round 2** (register and throat moved together): original 5; 4 semitones lower with formants 2.4 and 2.0 down: 3, "sounds like AI, too deep for a woman"; 3.5 higher with low formants 0.8 up and high 2.2 down, less ring, some air: 4; 3 lower with formants 1.0 and 2.6 down, more ring: 5. None was called "the same".

**The rule adopted** (`person`, `alter`, `SPAN`, `voicecard`):

- the register moves 2 to 3 semitones (person 1 of a singer down, person 2 up); every harmonic lands exactly where the moved pitch puts it, because the line is analysed again at the new register;
- the formants always move the same way as the register and never more than 2 semitones. Toward the other sex (a woman down, a man up) the low formants follow by 0.8 to 1.8 and the high ones by 1 to 2; away from it (a woman up, a man down) by 0.3 to 1 and 0.2 to 0.8, because that is where "child" began in round 1;
- the singer's whole range (5th to 95th percentile), moved, must stay where real singers of that sex sing (women E3 to C6, men E2 to C5); else the other direction is tried, then smaller moves; if nothing fits, no person is made. No woman is turned into a man;
- brightness (tilt, up to 0.5 dB an octave), ring around 3 kHz (-2.5 to +3 dB), air and vibrato depth differ a little;
- two invented people per singer; each clip is sung by one of them; each has its own speaker embedding and a line in `data-record/altered.jsonl` (source clip, every setting, and `same`: how close the speaker model finds the copy to its source clip).

What the speaker model says about the first two made (from one studio alto; untouched clips read 0.82 to 0.87 against the singer's average voice, another real alto about 0.5):

| invented person | against its source clip | against the singer's average voice | reading |
| --- | --- | --- | --- |
| lower (register -2.85, formants -1.3 and -1.6) | 0.67 | 0.58 | a different voice |
| higher (register +2.63, formants +0.95 and +0.2) | 0.91 | 0.81 | the same voice, singing higher |

So inside this rule there is no room for a clearly different higher woman (or lower man): those copies teach range with a natural throat, not a new person. The earlier yardstick numbers (similarity of an altered clip to the singer's other clips; untouched 0.64, other alto 0.47): formants -2.1 only 0.39 and yet heard as the same singer, so the embedding is a necessary check, never a sufficient one; formant tracking as a "child check" was tried and dropped (it reads a shortened throat as longer on high sung notes).

Measured on the method (round 2 files): words 100% the same, pitch within 2 cents, breath within 1.7 dB, noise floor within 2.3 dB.

**The listener after hearing more** (12-28): "the invented people need to be more divergent, right now they're all women that sound kinda like each other, let's add in some men and such"; the goal is "men, women, different races, voices". Two answers:

1. Real different people first (see "Data" and "The cast"): from 9 voices at midnight to 41, drawn singer first.
2. **Round 3** (`own.py round3 [--downloads]`; new in `alter`: `nasal`, a dip near 1 kHz with half as much added near 280 Hz; `far()`: a same-sex person as different as the rule allows, with brightness, ring, nasality, air and vibrato depth drawn widely; `cross()`: a whole change of sex as its own recipe: the notes go where the other sex sings, formants 2.5 to 3.5 semitones the same way with the high ones a little further, a man darker with more ring, no added air and a narrower vibrato, a woman the reverse). Six files in `~/Downloads` since 00:16, each altered one the best of five draws by measurement, **waiting for the listener's rating**:

| file | settings | words as the original's | speaker model |
| --- | --- | --- | --- |
| 1 the real tenor, original | - | - | against his other recordings 0.56 |
| 2 an invented man, lower | register -2.7, formants -0.8 and -0.7, more ring | 75% | against file 1: 0.87 |
| 3 an invented man, higher | register +2.8, formants +1.6 and +2.0 | 80% | against file 1: 0.76; against file 2: 0.63 |
| 4 a man made from a woman | register -11.6, formants -2.9 and -3.4, darker, vibrato 0.9 | 93% | against his source singer's other recordings 0.31 (untouched 0.73); the real men's average voices 0.41, the real women's 0.22 |
| 5 a woman made from the tenor | register +4.4, formants +2.5 and +3.2, air | 88% | the real women 0.50, the real men 0.44; still 0.60 against file 1 |
| 6 a woman made from a woman, as different as the rule allows | register -2.9, formants -1.6 and -1.8, nasal dip 5 dB, more ring | 100% | against her source singer's other recordings 0.53 (untouched 0.73); against file 4, made from the same line, 0.50 |

Yardstick on the same speaker model: two recordings of one real singer 0.65; the two real altos 0.49; an alto against the tenor 0.21 to 0.28. Honest reading: **the target (invented people as far apart as two real singers) is not met by same-sex copies inside the quality rule**: the two invented men still read as the tenor (0.87, 0.76) and as each other (0.63). A change of sex moves a voice a long way (0.31 against the source singer), and the more different woman reaches the two-altos distance. Pitch stays within 2 cents of where it was moved. Until the listener rates round 3, copies that change sex stay out of training; same-sex copies inside the band stay in (they teach range with a natural throat). If files 2 and 3 are heard as "the same man", the conclusion stands that only real singers make new people, and the making of same-sex copies can be cut back further.

Making them: the prep loop runs `own.py prep --invent` for five minutes a pass, after every real recording is analysed (house vocals first, then English, then the rest; 5 to 8 seconds a clip per worker). In training (version 3 only): invented people are drawn in proportion to what exists of them, at most 35% of the lines of a shelf (`INVENT`, `invp`; 6% of all lines at 00:45), never in the performance model (they perform exactly as their originals). The training header, the log line at every growth of the set, and the log line of every snapshot say how many invented voices and hours there are and what share of the lines they are, so words can be read against that share over time. `own.py people WAV [--downloads]` repeats the round 2 check on any line.

## Word endings ("doesn't finish the consonants at the end of words")

The evaluation agent located it: on the hook the t that ends "tonight" before the rest was missing in all 17 renders, the t of "light" in 12, the t of "don't" in 7; DiffSinger sings all three. What was measured (`models/own/src/resynth_test.py`, `ending_test.py`, acoustic step 11,000 to 12,000):

| | a clear release (the highs rise 12 dB or more after the closure) |
| --- | --- |
| the studio singers themselves, 60 word-final stops before a rest | 37% |
| the same clips sung again by the model from their own labels, pitch and expression | 27% (first guess), 28% (flow from it), 38% (flow from noise) |
| from a score, final stop fed 81 ms (the fit over all positions) | 6 to 8% |
| from a score, final stop fed 105 ms (what the studio singers take there) | 61% |
| from a score, final stop fed 130 ms (what the teacher voices take: 128 ms, against 70 to 104 elsewhere) | 83% |
| asking for firmness (`clarity` on the final stop +1, +2, +3) | 39%, 6%, 0% |

Reading: (1) with real input the model releases as often as its singers do, so it can make the burst; (2) the feed was the main fault: the final stop was too short; fixed for every model (`FINLEN`), words on the test lines 71% to 80%; (3) the singers themselves swallow two of three endings, so "as the singers do" is not good enough; (4) the firmness input was learned as the loudness of the whole stop, and a loud stop is one whose silence is filled in: `clarity` above 0 costs words (the evaluation agent measured the same).

For version 3 the release is a sound of its own (`RELS`, `relflags`, `sounds`): in every clip the release of each stop and affricate is found (the quietest moment of the highs inside the stop, then a rise of 10 dB or more) and those frames get their own phoneme id (120 to 127), their own place-and-length input, and weight 6 in the loss; firmness is then the loudness of the release, never of the closure. In the 23 hours analysed: 2.6% of all frames are releases; before a vowel a stop is released 68 to 79% of the time; before a rest T 47%, K 50%, D 29%, P 18%; before another sound T 33%, D 36%, K 62%. At render a release is asked for at every stop before a vowel and at every word ending; `ending=-1` leaves endings as people often leave them, `ending=1` also releases the ones people usually swallow. A release token starts as a copy of its stop, so the grown model still equals version 2 on its first step (difference 0 with the same positions).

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

## What each batch is made of (house flavour, and many singers)

The person: "studio singers is totally fine, house is for extra flavour"; then "i want a very high representation of acapellas from our own house tracks"; then (12-28) "way more data from the house music set ... introduce a lot more diversity at a much higher rate because it seems to be converging on the same set of female voices". So: the three English studio singers are the floor that keeps words right, not the bulk; everything else gets its share as soon as it exists.

Shelves (`_cat`): `lib` = vocals from the listener's own house records, `house` = other house vocals, `song` = other sung music, `spoken` = accented speech, `teach` = teacher clips, `world` = studio singers in other languages, `vow` = vowel takes without words, `studio` = English studio singing. Shares (`SHARE` in `tools/own.py`), each reached once the shelf holds "enough" hours and smaller in proportion below that, so a few minutes of house are not repeated until memorised:

| shelf | acoustic batch (dry tier only) | enough | performance batch (dry and wet) | enough |
| --- | --- | --- | --- | --- |
| lib | 35% | 1 h | 50% | 0.5 h |
| house | 20% | 2 h | 30% | 1 h |
| world | 40% (20% until 00:33) | 4 h | 35% (was 15%) | 4 h |
| vow | 12% (was 6%) | 1 h | never (no written notes) | |
| teach | 15% | 1.5 h | never | |
| spoken | 10% | 2 h | never | |
| song | 10% | 3 h | 5% | 3 h |
| studio | what is left, never under 15% of the batch (`FLOOR`) | | what is left, never under 10% | |

`lib` and `house` keep their full share (55% of an acoustic batch once both exist: "half or more"); the others divide what is left in these proportions. **Today** (no house clips yet): acoustic teach 9%, world 40%, vow 12%, studio 39%; performance world 35%, studio 65%. With house in and every shelf full it becomes lib 33%, house 19%, world 15%, studio 15%, teach 6%, vow 5%, spoken 4%, song 4% (acoustic): house vocals 52% of every batch.

**Lines are drawn singer first** inside a shelf (`D.draw`): a singer's chance is the square root of their hours, so twelve world singers with one to two hours each are all heard in every few batches and the three English singers with 13 hours do not drown them (11 different singers in a batch of 24). Invented people are drawn in proportion to what exists of them, at most 35% of a shelf's lines (`INVENT`, `invp`); 30% of all lines are a second analysis (`ALT`). A clip sung with vibrato, trill, fry or a slide never loses its technique flag (`STRONG`): the flag is otherwise dropped 15% of the time so that "no technique" sings plainly, and those clips must not leak into that plain voice.

The evidence rule for moving shares: every 5,000 steps the snapshot writes the words understood on the hook to `models/own/logs/renders.log` and the log, with what the batches were made of; three-seed numbers come from `judge.py progress`. If words on the three-seed numbers fall by more than 10 points and stay there for two checkpoints after a share moved, move it half way back and restart. Next step up, if words hold at 25,000 and 30,000: `world` to 50%.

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
    python tools/own.py sweep scores/grid.txt [SETTINGS...]   # sing the score with each setting, one line of measures each (models/own/logs/sweep.log)
    python tools/own.py demo KEY LOW HIGH [VOICE] [--out FILE]   # one file that proves a control: the same line and seed at LOW, then at HIGH, with what changed
    python tools/own.py snap TAG [--downloads LABEL] | try "words" VOICE NOTE | voices | people WAV [--downloads] | round3 [--downloads]
    python tools/own.py use [acoustic=NAME pitch=NAME | newest]   # which checkpoints a render sings with when none is named
    OWN_ACOUSTIC=acoustic OWN_PITCH=pitch python tools/own.py cast [--seeds N] [--downloads]   # the same two lines in every cast voice the newest save has learned, measured
    python models/own/src/nus.py [--read]          # NUS-48E -> clips in the data contract (the prep loop runs it)
    python tools/judge.py progress | sweep          # the evaluation agent's scoreboard (a minute) and three-seed sweep (six minutes): the numbers a take is judged by before it is sent

`--steps` is "this many more". Both runs resume from `models/own/ckpt/{acoustic,pitch}.pt`, rewritten every 1000 steps; numbered copies and a snapshot (first lines + `scores/grid.txt` into `sounds/grid-own`, measured into `models/own/logs/renders.log` and one line of `research/voice/LOG.md`) every 5000; snapshots are named after both models (`stepN-perfM`: acoustic step N, performance model step M). `--as NAME` trains into another checkpoint, `--from NAME` starts from one, `--only house` restricts the data, `--grow` moves a checkpoint to the newest shape. Logs: `models/own/logs/train-*.log` (loss: smooth picture, flow), `run-*.out`, `prep.log`, `renders.log`, `verify.log`. Speed: v2 0.14 s/step alone at batch 16 (30k frames/s), 0.25 to 0.4 at batch 24 with the performance model and prep running.

Machine rules (from the coordinator): the machine serves the data work first. Every process `tools/own.py` starts keeps to two processor threads (`OWN_THREADS`, set at the top of the file); prep at 2 workers, downloads at 4 connections or fewer, test renders one at a time with `nice -n 10`, check `memory_pressure | tail -1` before anything large. The graphics chip is shared with the aligner's training, the separation and every test render: the acoustic run goes from 0.3 s a step alone to over 2 s when four jobs share it. Both runs can be stopped after any save and continued (see "Versions"). Scripts live in `models/own/src/` (`patch/` holds the patches that turned v2's code into v3's; `test_next.py` re-checks prep, the training set, batches and growing).

## Render settings (for sweeps and for the evaluation agent)

Every key can be set for a whole render without touching the score: `python tools/own.py write scores/grid.txt --out SET --set depth=.7,sharp=1.5,steps=32` (a distinct `--out` per setting; one render at a time, `nice -n 10`). `python tools/own.py check SET` then prints the measures; `sounds/SET/{words,notes,phones}.json` hold the truth to measure against.

| key | range (default) | what it does |
| --- | --- | --- |
| `depth` | 0..1 (.3) | how much the flow decoder re-imagines of the smooth first guess: 0 = smooth and plain, 1 = everything from noise. Depth costs words early in training (step 7,000, three seeds: 0 gives 90 to 93%, .5 gives 74 to 80%, .7 gives 36 to 43%); at step 15,000: 0 gives 84% and 3.3 of 6 word endings, .3 gives 84% and 4 of 6, .5 gives 79% and 4. Default lowered from .5 to .3 on that; pick it per checkpoint by the sweep |
| `temp` | 0..1 (.6) | how large the chance is that the flow decoder starts from. 1 = as trained; lower = steadier loudness inside held notes with the decoder's detail and the word endings kept. At .6 the flutter equals a real alto's (see "Shake") |
| `sharp` | 1..3 (1) | guidance: pushes the sound away from the average; costs 2x time |
| `steps` | 8..64 (24) | solver steps |
| `life` | 0..2 (1) | loudness, breath and tension movement inside notes and phrases |
| `vibrato` | 0..2 (1) | scale on the fast pitch movement |
| `tune` | 0..1 (.7) | how exactly notes are centred on the written pitch |
| `clarity` | -2..2 (0) | consonant firmness. On version 2 anything above 0 costs words (it fills in the silence of stops); leave it at 0 until version 3, where it acts on the release only |
| `ending` | -1..1 (0) | version 3: 0 releases every final stop before a rest, -1 leaves endings as people often leave them, 1 also releases the ones people swallow |
| `energy`, `breath`, `tension` | -3..3 (0) | expression, in that singer's standard deviations |
| `style` | studio, house, house:1.5 ... (studio) | which world it is sung in (nothing but studio is learned yet) |
| `accent` | american, southern, london, caribbean, westafrican, spanish, native, with an amount as in `london:0.7` | version 3: how the words are pronounced. An accent no clip was labelled with is refused with a clear message; today none is learned |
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
- **timing**: `python tools/steer.py prove own --takes 2` (the steering agent's ruler: 48 test lines at 128 and 140 BPM, where each vowel opens against the boundary it was fed, by the sound before it; five minutes), or the simpler `python tools/neural.py timing FILE.wav SCORE [SOUND]`.
- **word endings**: `models/own/src/ending_test.py [settings]` (share of final stops with a clear release, words, on 18 endings), `models/own/src/resynth_test.py` (the same on real clips sung again from their own labels), and the evaluation agent's "word endings found" in `judge.py`.
- A single render is noisy (the same checkpoint gave 30% and 60% of the words on one sound minutes apart): judge by three-seed averages (`judge.py sweep`).

## Measurements so far

| model | first line (alto) | first line (man) | hook at 128 BPM, 5 voices | tone on the first line (sd from real) |
| --- | --- | --- | --- | --- |
| v1, 12k steps | - | no man yet | words 47% at depth .5 (61% at 0, 37% at .7); pitch 8 cents (rule pitch) | not measured |
| v2, 1,000 steps | words 100% | 80% | 51%; pitch 25 to 35 cents | contrast -4.3, definition -4.7 |
| v2, 5,000 steps (performance model at 12k) | words 100%, pitch 10 cents, 100% of notes within 50 | 100%, 17 cents | 51% (hook 30%, alt 32%, soft 60%, belt 45%, man 90%); pitch 9 to 40 cents, 64 to 73% of notes within 50 | alto: contrast -0.2, definition -1.0, consonants -0.4; man: contrast -4.7, definition -3.8 |
| v2, 8,000 steps (performance model at 20k, finished) | - | - | 58% (hook 73%, alt 50%, soft 30%, belt 45%, man 90%); pitch 14 cents, 75% of notes within 50 | grid: contrast -0.6, definition -1.8, consonants -0.3 |
| v2, 14,000 steps, with the repaired feed, depth .3, one take | - | - | 79% (hook 73%, alt 70%, soft 80%, belt 73%, man 100%); pitch 6 to 17 cents, 73 to 91% of notes within 50 | - |

The evaluation agent's three-seed numbers on the hook (its measures: words, word endings found of 6, harmonics over the gaps as "mud"): version 2 at step 6,000: 80%, 2.3, 37 dB; at 7,000: 74%, 2, 38 dB; version 1 at 12k (rated 2): 73%, 3, 37 dB; DiffSinger (the 4-star bar): 100%, 4, 45 dB. Its bar for sending a take: all three above version 1's row. Those were measured before the word-ending repair.

Reading: the alto's tone is already near the real recordings on a slow line at 5,000 steps (v1 never was); the fast second half of the hook and the man's tone are what is missing. `tools/judge.py` on v1: smooth picture 1.6 to 1.8 stars, flow 1.9 to 2.3; real singer 4.8. Nothing here is claimed to sound human: the listener's ratings decide (v1: 3 and 2 of 5; the bar is 4).

`verify` on v1 (12k): breath, tension, vibrato, life and oct work; energy uneven; clarity and sharp had no effect (v1 has no such inputs). To be repeated on v2 at the milestone.

Listening files sent (`~/Downloads`): `own model - early alto hook (12k steps).wav`, `own model - early alto soft (12k steps).wav` (v1); `own model - invented people check 1 (original) ... 4`; `own model - invented people round 2 - 1 (original) ... 4`.

## What the steering agent measured, and what was done (acoustic step 6,000 to 10,000)

Its ruler (576 vowel starts): no overall lean (+3 ms at 128 BPM, 0 at 140; mean miss 13 and 11 ms). After the changes below, measured again at step 10,000: +1 ms and 0 ms, mean miss 11 and 11 ms, 19 of 288 starts too unclear to time at each tempo (was 23 and 29).

| finding | cause | done | after |
| --- | --- | --- | --- |
| the vowel after CH opens late (+17 ms at 128, +28 at 140); CH was fed 126 to 130 ms | CH has 206 examples and almost none at fast tempo, so its length did not shrink with tempo (slope 0.06) | rare consonants share the common slope: CH is fed 100 ms at 128 BPM, 95 at 140 | +18 and +14 ms: halved at 140, unchanged at 128. What is left is either the model or the ruler's own reading of affricates: the steering agent is asked to measure CH on the hand-marked singers before the feed is leaned any further |
| DH is fed only 47 ms | that is what the singers do: 4,366 examples, 48 to 58 ms | nothing | +2 and -1 ms, spread 14 |
| the lead's first note about 107 cents sharp, one harmony note 194 cents flat | the step that centres each note on its written pitch skipped every note that follows a rest (a bug); and in its worst tenth the performance model's scoop into a first note was twice as deep and twice as long as real ones (346 cents under at the vowel's start against 190; 265 against 62 after 200 ms) | bug fixed: every note of 70 ms or more settles within 20 cents; scoops held to what 9 of 10 real first notes do (`ATTACK`, from 214 real first notes) | hook: every note within 12 cents of the written pitch before the vocoder |
| after `lock` moves a start, the model answers 10 to 15 ms differently each time | the noise of a take was tied to the clock, so a moved word was sung from other noise | noise tied to the phonemes (`anchored`) | a word moved by 1 to 4 frames differs from itself by 0.15 to 0.21 (mel), against 0.27 to 0.48 before. Starts can only move in steps of one frame (11.6 ms), so a floor of about 3 ms remains by construction |
| loose starts after R, L, Y | gradual sounds; partly the ruler | nothing yet; watched at each checkpoint | L -18 ms at 128 BPM, 0 at 140; R +9 and +1 |

## Interface for the steering agent

- `python tools/own.py write SCORE [--voice V] [--out SET] [--set key=value,...]` writes `sounds/SET/SOUND-v1-1.wav` (stereo, 44.1 kHz, 24 bit; the file starts at beat 0 of the score, so a word written at `@4` sounds on beat 4; consonants before a vowel are sung ahead of the beat, the vowel lands on it), `words.json`, `notes.json` (start second, length, midi of every written note of take 1) and `phones.json` (every phoneme with its start and end).
- Score lines are those of `tools/vocal.py`. Extra: `voice NAME like=V mix=... breath=.. ...` defines a voice in the score; a `take` accepts the same keys, plus `seed pan gain late harm oct loose` as in vocal.py.
- From Python: `import own; syl = own.phrase(text, bpm); audio, lead = own.perform(syl, own.voice("ana"), seed)`; `lead` is the seconds of audio before beat 0 of the phrase. `own.timeline(syl, own._durs())` gives every phoneme's start and end.

## What I need from the other agents

- Data agents: clips in the contract above; `origin` on every house clip; `tier` honest (wet when in doubt); `bpm` and `beat0` on everything from a record. Men and fast lines (syllables under 0.25 s) are the most useful studio additions.
- Steering agent: use `--out` so sets do not collide; report timing errors you measure (which phonemes come early or late against the beat) so the duration model can be corrected at the source.
- Evaluation agent: sweep `depth`, `sharp`, `steps`, `clarity`, `life` on `scores/grid.txt` at each numbered checkpoint (`OWN_ACOUSTIC=acoustic-20000 python tools/own.py write ... --set ...`) and say which setting wins on words, word endings, mud and pitch.

## Known problems and next steps (in order)

1. Version 2 milestone at 20k acoustic steps (about 00:25): `judge.py sweep` and `own.py sweep` on the hook, pick depth and the rest by three-seed numbers, send the best one or two as `own model - ... (20k steps).wav` plus one `own.py demo` line that proves a control, only if words, word endings and mud beat version 1's row; run `verify`; numbers here and in the log.
2. Start version 3 (commands under "Versions") for the overnight run: release tokens, speaker embedding, every language, teacher clips, invented people as they are made. Check after 1,000 steps that the log shows the growing set and the shares, and at the first snapshot that words did not fall and that final stops are released (`ending_test.py` should read near 100% once the release tokens are learned).
3. Depth: the flow decoder still costs words. If that has not turned by 30k to 40k steps of version 3, look at the flow itself (more steps do not help now; the first guess may be too blurred a start, or the flow needs its loss weighted toward consonant and release frames as the first guess is).
4. Mud ("harmonics over the gaps" 37 to 38 dB against DiffSinger's 45): no render setting moves it; it should come with training steps and the larger decoder. Watch it at every snapshot.
5. CH: ask the steering agent for the ruler's reading of CH on real singers; lean the feed only if the lateness is the model's.
6. When house clips arrive: confirm with `own.py data` that they land in `lib`/`house`, watch words at the next snapshots, then the neutral-against-house listening files.
7. Invented people: about six hours of making at 2 workers; check `own.py data` in the morning, and that every one has a line in `data-record/altered.jsonl`.
8. `verify` has measures for `size` and `ref` now (formant position; similarity of a take's speaker embedding to the reference), to be run on version 3.
9. Voices: once more singers are trained, define mixes in `BUILTIN` and `models/own/voices/*.voice` (husky alto, bright tenor, soft soprano, a bass from the Italian and Spanish singers).
10. VocalSet: the download stalled at 2.36 of 2.49 GB; resume with `pdl.sh`, unzip to `TEMPORARY/own/data/vocalset/`, prep picks it up.
