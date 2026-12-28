# The studio's own singing model (`tools/own.py`, `models/own/`)

Status file for the "own model" approach. **The acoustic model's training ended on 12-28 at 07:30 by the listener's decision; read "Closing entry" first.** A fresh agent can continue from this file alone. Last update: 2026-12-28 07:47. Every data and training action is also one line in `research/voice/LOG.md` (training itself appends there); where the data came from is in `research/voice/DATA.md` and `data-record/`.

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

## Closing entry for the acoustic model (12-28, written 07:47)

The listener woke, heard the pinned model and decided: the acoustic model "converges on the same style" and is not getting better with more training; other routes are to be explored. His ear outranks every number in this file. The main run was stopped at 07:30 at its last save. **Nothing was deleted**: every checkpoint, the training data in `TEMPORARY/own/data` (41 GB) and the record in `data-record/` are as they were, and `own.py forget` was not run. Nothing of this model is running: no training, no prep loop, no test queue, no snapshot.

| | |
| --- | --- |
| acoustic model | stopped at step **46,000** (`acoustic.pt`, copy `acoustic-46000.pt`), 17.25 million weights. Loss at 46,000: 0.248 (smooth picture), 0.241 (flow); at 40,000: 0.250, 0.238 |
| performance model | ended at step **43,000** as asked (`pitch.pt`, copy `pitch-43000.pt`), 3.0 million weights; measured under "The performance model at 43,000" |
| what a render sings with (the pin) | unchanged: `acoustic-30000` + `pitch-30000`, depth 1, guidance 2, `endlift=6` (`models/own/ckpt/use.json`) |
| checkpoints, `models/own/ckpt/` (5.2 GB) | acoustic: 5000, 10000, 15000, 20000, 25000, 28000, **30000**, 35000, 37000, 40000, 44000, 45000, 46000; `before-grow-17000` (version 2's last: the pair in use until 04:22, with `pitch-20000`), `before-grow-26000`, `before-grow-27000`, `main-23000`, `v1`. Performance: 5000 to 40000 in steps of 5,000, 43000, `before-grow-20000`, `v1`. `room.pt`, `room-23000.pt`: the room proof |
| the last training set | 60.2 hours of recordings and 10.3 hours of invented-person copies, 26,102 clips, 596 voices. A batch: English studio singers 24%, studio singers of other languages 39%, sung vowels 12%, the teacher voice 15%, speech 10%, house 1% |

**Commands** (from the repository root; the model re-runs itself inside `models/own/.venv`):

    python3 tools/own.py write scores/NAME.txt --out SET                      # render with the pin -> sounds/SET/*.wav
    python3 tools/own.py use                                                  # show the pin
    python3 tools/own.py use acoustic=acoustic-30000 pitch=pitch-30000 depth=1 sharp=2 endlift=6      # set the pin (this line is the pin as it stands)
    OWN_ACOUSTIC=acoustic-40000 OWN_PITCH=pitch-30000 OWN_PINSET=1 python3 tools/own.py write scores/NAME.txt --out SET --set endlift=0
                                                                              # render from any save at the pin's settings (without OWN_PINSET=1 a named save sings at depth 0.3, no guidance);
                                                                              # the saves from 40,000 on want endlift=0, their releases need no lift
    python3 tools/own.py perform scores/NAME.txt --out SET [--guide]          # the performance as data, and a guide take: see "The performance as data"
    MallocLargeCache=0 OWN_NOPREP=1 OWN_ROOMS=.12 OWN_FLOWT=.2 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train acoustic --steps N --batch 24 >> models/own/logs/run-acoustic.out 2>&1 &
                                                                              # resume the acoustic model from acoustic.pt (46,000) for N more steps; add --from acoustic-30000 --as NAME to train a copy from another save
    MallocLargeCache=0 OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train pitch --steps N --share lib=.2 >> models/own/logs/run-pitch.out 2>&1 &
                                                                              # resume the performance model from pitch.pt (43,000)
    nohup models/own/src/loop.sh 2 300 > /dev/null 2>&1 &                     # the prep loop (analyses new clips every five minutes); only needed while training

Training needs the data in `TEMPORARY/own/data`; rendering needs only `models/own/` (checkpoints, vocoder, environment).

**The last measurements** (depth 1, guidance 2, performance save 30,000; three seeds on the grid's five sounds unless said; the frozen reference of people singing):

| acoustic save | words | likeness; taken for its singer | the release of final stops against the vowel's highs, no lift | the closure's | the whole stop (sd) | the run's snapshot: cast words; taken for own singer of 10; sixteenths dense, light |
| --- | --- | --- | --- | --- | --- | --- |
| **30,000 (the pin)** | 87% | 0.759; 15 of 15 | -2.2 dB (-0.5 with the pin's lift) | -32.4 dB | -1.32 | 93%; 6; 67%, 59% |
| 35,000 | 89% | 0.741; 14 of 15 | -1.8 | -36.8 | -1.64 | 94%; 6; 67%, 65% |
| 40,000 | 87% | 0.743; 15 of 15 | -0.4 | -36.4 | -1.60 | 91%; 9; 68%, 75% |
| 44,000 | 88% | 0.740; 14 of 15 | +1.0 | -35.9 | -1.45 | not taken |
| 45,000 (the last one measured, 07:28) | 88% | 0.736; 15 of 15 | -0.5 | -36.8 | -1.60 | cancelled |

What moved with training after 30,000: who is singing (6 to 9 of 10 cast takes taken for their own singer), fast lines (light sixteenths 59% to 75%), the release of word endings. What did not: words (86 to 89% at every save), the loss (0.250 to 0.248 over the last 6,000 steps), the tone (vowel contrast +1.6 to +2.1 standard deviations over the real singers), likeness (0.74 to 0.76), and the people known from speech only (none passes at 35,000 or 37,000). The 45,000 save was in the middle of its pin test when the run was stopped; that test and the pairs for the page were cancelled, so 45,000 has not been held against the three singers, the cast or the steadiness numbers.

**What "the same style" most likely is: the delivery, and most of it is in the design, not the weights.** The speaker model answers "who", and by it the voices are distinct (15 of 16 retest files are taken for their own singer). What a listener hears first is "how", and that is one thing here for every voice:

1. **Timing is the grid's, for everyone.** Every vowel starts exactly where the score puts it; every consonant's length comes from one fitted table for all singers; every phrase-final stop is 1.6 times its length. No singer and no style has a timing of its own: nothing is pushed, laid back or stretched. The timeline is identical whatever the voice, the style or the performance save (checked: the phoneme times of the grid are equal across saves and styles).
2. **One performance model, and what it knows of a singer is small against chance.** On the same seed two singers' pitch curves differ by 18 to 31 cents on average; two takes of one singer differ by 68. Across six cast singers the movement inside held notes spans 11 to 22 cents in the vibrato band, a slide between notes takes 46 to 58 ms for all of them, and every settled note sits 6 to 7 cents from the written pitch, 97 to 100% within 50 cents. On top of what it draws, two rules written for an earlier complaint trim every take the same way: each note is pulled to its written pitch (`tune`), and the scoop into a phrase is held to what 9 of 10 real first notes do (`ATTACK`). The tenth, the one with character, is cut by construction.
3. **Until 07:40 on 12-28 four built-in voices did not even have their own performer.** `leo` (the man of every grid and snapshot), `nox`, `tenor` and `bright` name several singers in order of preference; the performance model did not read such a list and fell back to the first singer of its table, the first alto. So those voices were the tenor's or the bass's timbre with the first alto's pitch movement. Fixed in `tools/own.py`; the retest set's cast was named singer by singer and was not affected.
4. **Expression sits at each singer's average.** The loudness, breath and tension inputs are "standard deviations from what this singer usually does on this sound", 0 is natural, and the performance model moves them little (the loudness curve moves 0.13 sd inside a held note). Unless a score writes accents, every word is sung at that singer's usual level: no phrase is shaped toward a word.
5. **The spectrum moves less than a singer's, and is sharpened the same way for all.** Against the real recordings of the same singer the renders' frame-to-frame movement reads -0.3 to -1.7 standard deviations, and at depth 1 with guidance 2 the vowel contrast reads +1.6 to +2.1 above them over the grid (about +3 on the first alto): steadier and more etched than a person. The start noise is turned down to 0.6 (`temp`) because full chance was heard as shake. One sound stage (one vocoder, one polish) finishes every take.
6. **The lessons are one way of singing.** Three quarters of every batch is trained singers in a booth singing exercises and set pieces, dry and centred; 15% is one synthetic teacher; house singing is 1% (wet clips cannot teach words, and the dry ones are few), so the `style` input has learned nothing but studio in the acoustic model. More steps of the same lessons teach the same delivery more exactly, which is what he heard.

More training changed "who" and did not touch 1 to 5, so his reading of the curve is right. What the measurements say would change the delivery: timing that is learned from records and not written by rule; a performance learned from the singing he likes (the first sign is in the 43,000 performance save, where `style=house` now scoops deeper, slides slower and moves more than the studio style); and a different last stage, which is his own idea: this model as the guide, another model on top for the voice. `own.py perform` is the handover for that.

## The performance model at 43,000 (measured 12-28 07:35 to 07:45)

The run went on to 43,000 with the house and library clips in its lessons (the library shelf held to 20%) and stopped. Measured as the 30,000 save was, with the pinned acoustic save.

The curves alone, no sound (`models/own/src/perf_test.py`: the hook, the second line and four held notes at 128 BPM, five seeds; logs `perf-pitch-30000.log`, `perf-pitch-43000.log`, `perf-cast-43000.log`), first alto:

| | 30,000, studio | 43,000, studio | 30,000, house | 43,000, house |
| --- | --- | --- | --- | --- |
| settled notes from the written pitch | 7.2 cents, 99% within 50 | 7.0, 99% | 7.9, 99% | 6.0, 100% |
| inside held notes: slow, vibrato band (3 to 10 Hz), flutter (cents) | 10.0, 14.6, 5.9 | 11.2, 14.4, 5.5 | 9.0, 14.1, 4.7 | 11.7, 18.6, 6.0 |
| first note of a phrase: at the vowel's start, after 150 ms (cents) | -78, -11 | -62, -14 | +14, -3 | -127, -9 |
| a slide between two notes | 46 ms | 58 ms | 23 ms | 64 ms |
| the loudness curve inside held notes: slow, vibrato band (sd) | 0.13, 0.04 | 0.13, 0.05 | 0.12, 0.05 | 0.16, 0.06 |

The tenor at 43,000: studio 14.8, 15.5, 7.2 cents inside held notes and a scoop of -65; house 29.9, 29.1, 11.9 and -171.

Rendered with the pinned acoustic save (depth 1, guidance 2, `endlift=6`; `shake-p43.log`, `swell-p43.log`, `pin-30k-p43.log`):

| | real altos | performance save 30,000 | 43,000 |
| --- | --- | --- | --- |
| held vowels, loudness: slow, tremor, flutter (dB) | 0.25, 0.41, 0.24 | 0.48, 0.49, 0.26 | 0.50, 0.49, 0.25 |
| held vowels, pitch: slow, tremor, flutter (cents) | 6.5, 13.3, 5.8 | 7.2, 11.2, 4.8 | 5.8, 8.9, 4.5 |
| slow swell by vowel length, 0.5 to 0.9 s and 0.9 to 1.4 s (arch) | 0.17 (+0.19), 0.42 (+0.67) | 0.30 (+0.53), 0.63 (+0.74) | 0.26 (+0.53), 0.64 (+0.84) |
| three singers, three seeds: words (alto 1, alto 2, tenor); likeness | | 92% (100, 94, 83); 0.75 | 90% (100, 100, 69); 0.75 |
| the grid, one take: words in the studio style, in the house style | | | 79%, 87% |

1. **In the studio style nothing measured is better at 43,000**: pitch, swell, likeness and words are the same within the tenor's noise, and the vibrato band in rendered held vowels is lower (8.9 cents against 11.2; real altos 13.3). **It should not replace `pitch-30000` in the pin.**
2. **The house style is where it differs, and only at 43,000**: deeper scoops into a phrase (-127 cents against -62 for the alto, -171 for the tenor), slower slides (64 ms), more movement inside held notes (the vibrato band 18.6 cents against 14.4; twice as much on the tenor), more loudness movement. At 30,000 `style=house` was the studio performance with the scoop taken out. That is the library's way of moving between and inside notes, and it is what the listener's new route wants from this model: for that route use `OWN_PITCH=pitch-43000` with `--set style=house`. Two cautions: the library's vocals are separated from mixes and reverberant, so part of the extra movement may be pitch-tracking noise that was learned as movement; and no one has heard it. A guide take in each style is in `sounds/perf-p43-studio/` and `sounds/perf-p43-house/` (the grid; data files beside the takes) for whoever judges it by ear.
3. **Timing does not change and cannot show the library's phrasing.** The performance model draws pitch and expression inside the notes it is given. Where a syllable starts is the score's, and how long a consonant lasts is one table; the phoneme times are equal at both saves and in both styles (checked). The steering agent's counts (where in the beat and bar the records start their syllables, the spacing, how long a syllable sounds) are properties of the written line and belong to its line writer (`tools/steer.py`); there is no learned timing output here to hold against them. If placement off the grid is wanted, it has to be added as an output of the performance model or done by the route on top.

## The performance as data, and a guide take (for anything built on this singer)

    python3 tools/own.py perform scores/NAME.txt --out SET [--voice V] [--set key=value,...]            # the performance alone, as data; no sound; seconds
    python3 tools/own.py perform scores/NAME.txt --out SET --guide [--voice V] [--set key=value,...]    # the same, plus the plain rendered take sung from exactly those curves

For each `sound` of the score (its first take) this writes `sounds/SET/SOUND.perf.npz` and `sounds/SET/SOUND.perf.json` with the same content, and with `--guide` also `sounds/SET/SOUND-v1-1.wav` and the truth files `words.json`, `notes.json`, `phones.json` exactly as `own.py write` does. Without `--guide` no sound is made and existing files of the set are left alone. The take alone, without data, is `own.py write`.

Everything is on the score's clock: frame `i` is `i / fps` seconds after beat 0 of the score (`fps` = 86.13, 11.6 ms a frame), and the rendered file starts at the same moment. Start a score's first line at beat 1 or later: consonants before the first vowel are sung ahead of the beat and would fall before the file.

| per frame | what |
| --- | --- |
| `f0` | the pitch curve the voice is driven with, in Hz (0 outside sung sounds): slides, scoops, vibrato and drift as the performance model drew them for this take |
| `note` | the written note, midi number (0 = none) |
| `sung` | 1 inside a sung sound, 0 in rests and breaths |
| `energy`, `breath`, `tension` | what the voice is asked for, in that singer's standard deviations (0 = as they usually sing that sound): the performance model's movement plus the voice's settings and the score's accents |
| `loud_db`, `breath_db`, `tilt_db` | with `--guide` only (zeros otherwise): measured on the rendered take: loudness, noise against harmonics, highs against lows, in dB |

| per phoneme | what |
| --- | --- |
| `phones` in the JSON; `phone`, `phone_start`, `phone_end`, `phone_syllable`, `phone_stats` in the npz | start and end in seconds, the phoneme (ARPABET; `SP` a rest, `AP` a breath), the number of its syllable in its line, then its median pitch in Hz and its mean energy, breath and tension |
| `notes` | start, length, midi of every written note; `words` the text; `meta` (npz) or the top-level keys (JSON): score, sound, bpm, key, singer, seed, the settings that shape the performance, `fps`, and what every field is |

Which models: the pin by default. `OWN_ACOUSTIC=acoustic-30000 OWN_PITCH=pitch-43000 OWN_PINSET=1` in front picks saves and keeps the pin's settings; `--set style=house` asks for the house performance (see above); `--set life=1.3,vibrato=.7,tune=.5` scale the movement, the vibrato and how exactly notes are centred; another `seed` on the score's `take` line gives another performance of the same line. From Python: `K = {}; own.perform(syl, own.voice("ana"), seed, keep=K, dry=True)` fills `K` with the timeline, `hz`, `note` and the expression curves `C` without making sound. An example of both forms is in `sounds/perf-demo/` (one line with a guide take).

## The retest set (`sounds/retest/`, sent 04:44, six files corrected 04:53; 30 files since 06:42)

Sung by `models/own/src/retest.py` (`pick`, then `sing`) with the pinned pair at depth 1, guidance 2, 128 BPM; `retest_check.py` measures pitch. `sounds/retest/LIST.txt` has one line per file: what it is, the octave it was sung in, words heard, likeness to its singer, who the speaker model takes it for, and pitch. Every file has 90% of the words or more (24 of 26 have all of them).

| group | files | what it lets him hear | measured |
| --- | --- | --- | --- |
| the cast | `1 ES-Soprano-1 hook` to `8 KO-Tenor-1 alt` (16) | the hook and the second line by eight real singers chosen far apart on the speaker model out of 30 measured (their real recordings are 0.38 alike, all candidates 0.43). Women: the Spanish soprano, NUS-MPUR, the Italian soprano, NUS-NJAT. Men: NUS-SAMF (the lowest, 168 Hz), the second Italian bass, NUS-VKOW, the Korean tenor | 0.55 to 0.81 like their own singer; 15 of 16 taken for their own singer (the second Italian bass's second line is taken for the German tenor, and has 90% of the words) |
| depth | `depth ES-Soprano-1 hook at depth 0.3 (old)`, `depth NUS-SAMF hook at depth 0.3 (old)` | the old default beside the new one (the same singers' cast files) | 0.53 against 0.69 and 0.52 against 0.70 like the singer |
| by reference | `reference H-03eb0a64240d hook`, `reference H-07b937fbb4a4 hook` | two house singers given only by the speaker embedding of their clips | words 100%; 0.34 and 0.43 like their clips; not taken for themselves: a new voice pointed at them, not them |
| steadier notes | `steady EN-Alto-1 hook as tuned`, `steady EN-Alto-1 hook life and vibrato lowered` | the shake he heard | 0.80 and 0.76 like the singer; 85% and 91% of the vowels within 50 cents of the note |
| the trade | `trade EN-Alto-1 hook old pair` | the pair in use until 04:22 as it was tuned, beside `steady EN-Alto-1 hook as tuned` (the new pin) | 0.73 against 0.80 |
| likeness | `likeness ES-Soprano-1 hook at likeness 1.5` | the dial, beside `1 ES-Soprano-1 hook` | 0.72 against 0.69 |
| accent | `accent ES-Soprano-1 sentence plain`, `accent ES-Soprano-1 sentence spanish accent by rule .6` | Spanish pronunciation by rule on English words | words 100% both |
| word endings (added 06:39, not on the page until the coordinator copies them) | `endings EN-Alto-1 hook at the pin as it is`, `endings EN-Alto-1 hook at the pin with word endings lifted 6 dB` | whether a release that measures like a real singer's is what "finishing the consonant" means to his ear. The first is the take already on the page as `steady EN-Alto-1 hook as tuned`; the second differs from it only at the t that ends each "tonight" (3.24 to 3.32 s and 7.22 to 7.30 s, checked by subtracting one file from the other) | the release's highs -1.6 dB against the vowel's as it is, +0.2 dB lifted (studio singers +0.3); words 100% and 0.80 like the singer, both |
| guidance (added 06:42, likewise) | `sharp IT-Soprano-1 hook at guidance 2`, `sharp IT-Soprano-1 hook at guidance 1.5` | whether the pin's guidance sounds hard, glassy or fizzy beside a lower one, same seed | vowel contrast +1.9 against +1.6 standard deviations over the real singer; words 100% and 0.81 like the singer, both |

How a take is chosen: every line is tried in the octaves that fit the singer (one lower as well when its top note is above A#4) and on three seeds; a take is as good as its words, less what its notes miss (the share of vowel frames within 50 cents of the written note, when under 80%), with likeness to break ties. Pitch is in the choice because of what `retest_check.py` found after the set was first sent: the Spanish soprano's takes missed their notes (46% of vowel frames within 50 cents on the hook, 65% and 66% on the others, where every other singer had 76 to 91%). Note by note it was her wide vibrato, and one last low note below her range. Her six files were sung again with vibrato 0.4 and life 0.7 and now read 78 to 83%; she measures a little less like herself for it (0.69 to 0.75, from 0.77 to 0.82). The whole set: median 18 cents from the written notes, 83% of vowel frames within 50 cents, lowest file 76%.

Later additions are named in the log with a `[listening]` line: `speech ...` (a person heard speaking only, if one passes; none has). A pair like the last two rows is made by `models/own/src/retest.py sharp` (one setting changed, same seed and octave as a file in the list), one file again by `retest.py one`.

## Versions

| version | state | what changed | expected to fix |
| --- | --- | --- | --- |
| v1 | stopped at 14k steps; `ckpt/acoustic-v1.pt`, `ckpt/pitch-v1.pt` | first model: 6.7M weights, 2 altos, rule pitch, later an early pitch model | proved the route: rated soft 3/5, hook 2/5 ("too soft", "muddier", "doesn't finish the consonants at the end of words") |
| v2 | **stopped at 17,000 acoustic steps** (kept: `ckpt/acoustic-before-grow-17000.pt`, 10.75M weights) with the performance model at 20,000 (`ckpt/pitch-20000.pt`). This pair was what a render sang with until 12-28 04:22 and stays callable by name (`OWN_ACOUSTIC=acoustic-before-grow-17000 OWN_PITCH=pitch-20000`) | wider decoder, consonant frames weigh 2.5x, articulation input (`clarity`), guidance (`sharp`), style and language inputs, performance model, tempo-aware consonant lengths and protected word endings, a real tenor, per-word controls | three-seed numbers at step 15,000, depth 0.3: words 84%, word endings 4 of 6, mud 39 dB: every number above version 1's row; the listener then said "voices are getting a bit shakier" (see "Shake") |
| v3 | **training** (started 00:13 from v2's weights; both runs stopped 00:53 on the coordinator's order to free the graphics chip for the library's voice separation; the acoustic run resumed 01:08 from its save at 20,000 on the corrected order, the performance run waits at 31,000 for the first house batch): `ckpt/acoustic.pt` (toward 167,000 steps, the long run) and `ckpt/pitch.pt` (to 35,000) | 14.9M weights (9 decoder blocks; the 3 new ones start as identity). New inputs, all starting silent so the grown model sang exactly as v2 on its first step (checked: difference 0): **speaker embedding** (CAM++, 192 numbers from `models/cast/spk/campplus.onnx`) beside the singer table, so any recording can be a voice; **key shift** and **speed** of the clip's second analysis; styles `song` and `spoken`; **an accent table** (16 slots); 128 phoneme slots (non-English sounds as their own tokens); **the release of each stop and affricate as a sound of its own**, weighing 6 in the loss (see "Word endings"). Data: every GTSinger language as it arrives, VocalSet's 20 singers, teacher clips, NUS-48E and house clips when they arrive, second analyses, invented people inside the same-sex rule. Lines are drawn singer first. Training set read from disk a window at a time (8 MB of memory per hour of singing), so hundreds of hours fit | men and women in many voices ("converging on the same set of female voices" is what the listener heard: every voice so far was one of two altos), voices from a reference, range, accents once real accent data is in, house flavour; with more data and steps, less mud |

How the runs are stopped and continued (both resume from their last save, written every 1,000 steps; stop right after a save line in `models/own/logs/run-*.out`):

    pkill -f "own.py train acoustic"; pkill -f "own.py train pitch"
    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train acoustic --steps 140000 --batch 24 >> models/own/logs/run-acoustic.out 2>&1 &
    OWN_NOPREP=1 nohup caffeinate -i -s models/own/.venv/bin/python tools/own.py train pitch --steps 5000 >> models/own/logs/run-pitch.out 2>&1 &

`--steps` is "this many more". `--grow` (used once, at 17,000) rebuilds a checkpoint at the newest shape (`NEW`/`PNEW`), copying everything both have (`grow()`); without it a checkpoint keeps its shape forever. If the graphics chip is needed for the data work, stop both after a save; nothing is lost. Speed tonight: 0.3 s a step alone, 0.5 with the performance model beside it, over 1 s when the aligner's training and test renders share the chip.

**Which checkpoint a render sings with.** `own.py write`, `try` and everything built on them sing with the pair named in `models/own/ckpt/use.json`, not with the newest save. **Since 12-28 04:22 that is the main run's save at 30,000 with the performance save at 30,000 (`acoustic-30000` + `pitch-30000`), at depth 1 with guidance 2 and, since 06:37, word endings lifted 6 dB (`endlift=6`)** (the pair carries its own render defaults in `use.json`; any render key can be one of them; `depth=`, `sharp=` and `endlift=` in a voice still override; a checkpoint named outright with `OWN_ACOUSTIC` sings with the plain defaults, depth 0.3, no guidance and no lift, unless `OWN_PINSET=1` is set too, which is how the snapshots sing every save at the pin's settings). `python tools/own.py use` shows it; `use acoustic=NAME pitch=NAME [depth=1 sharp=2 endlift=6]` sets it; `use newest` removes the pin. `OWN_ACOUSTIC=acoustic OWN_PITCH=pitch` in front of a command sings with the newest save (the evaluation agent's sweep and the snapshots always do). Going back: `own.py use acoustic=acoustic-before-grow-17000 pitch=pitch-20000 depth=.3 sharp=1`.

Why this pair (the coordinator's rule: the best version 3 save whose words on the three singers both pairs know are within 6 points of the pair in use, because the old pair cannot sing the cast). All at depth 1, guidance 2 (`models/own/logs/pin-*.log`, `depth-*.log`, `pin-sixteenths.log`):

| acoustic save + performance save | three singers, three seeds: words (alto 1, alto 2, tenor); likeness | ten cast voices, one seed: words; likeness; taken for own | sixteenths: dense, light |
| --- | --- | --- | --- |
| old pair (17,000 + 20,000, depth 0.3) | 93% (100, 92, 86); 0.73 | cannot sing them | 26%, 54% |
| 25,000 + 20,000 | 93% (90, 97, 92); 0.77 | 76%; 0.66; 8 of 10 | 18%, 47% |
| 25,000 + 30,000 | 88% (90, 95, 80); 0.77 | 87%; 0.68; 9 of 10 | |
| 25,000 + 35,000 | 87% (90, 88, 83); 0.78 | | |
| 27,000 + 20,000 | 92% (96, 97, 83); 0.76 | | |
| 27,000 + 30,000 | 85% (92, 97, 65); 0.76 | | |
| 30,000 + 20,000 | 90% (100, 97, 73); 0.75 | 92%; 0.69; 7 of 10 | 63%, 63% |
| **30,000 + 30,000** | **92% (100, 94, 83); 0.75** | **94%; 0.70; 6 of 10** | |

The tenor swings between 65 and 92% from row to row (he is the noise in this test); the altos are steady and best at 30,000. The save at 30,000 is clearly ahead on the cast's words and on sixteenths (the cut fast lines had 3,500 steps by then). A default render now takes about four times as long as before (a four-word line: 33 s on the processor including loading).

Ideas weighed and not taken, with the reason: attention blocks in the decoder (the published conv-only backbones reach the 4/5 bar; it would slow every step); a much larger decoder (this machine sees about 1e9 frames a night, an eighth of a standard DiffSinger run, so steps are scarcer than capacity); mel-domain interpolation for pitch or time changes (it blurs resolved harmonics, which is the "mud" complaint; the second analysis is exact instead).

## Data

Where it is: `TEMPORARY/own/data/` (`gts/` GTSinger recordings, `dl/` metadata and download parts, `extra/` and `house/` clips from the other agents, `feat/` analysed English clips, `featx/` clips with non-English sounds). Rule: nothing outside `TEMPORARY/` holds training data.

Analysed at 00:45 on 12-28: **39.4 hours of recordings in 39 voices**: 35 real singers (18 men, 17 women) and the 4 teacher voices (2 and 2); plus 2.6 hours of invented-person copies (2 voices). At midnight the model had heard 3 real singers.

| shelf (`_cat`) | what | hours | voices |
| --- | --- | --- | --- |
| `studio` | GTSinger English: EN-Alto-1 3.44 h, EN-Alto-2 4.86 h, EN-Tenor-1 4.76 h (complete). NUS-48E's 12 English singers (1.75 h) joined this shelf at 00:58 and are being analysed | 13.1 (+1.75) | 3 (+12) |
| `world` | GTSinger in the singers' own languages: Italian (two basses, a soprano) 4.95 h, Korean (two sopranos, a tenor) 4.51 h, French (soprano, tenor) 3.36 h, Spanish (bass, soprano) 2.80 h, German (soprano, tenor) 2.64 h; Japanese and Chinese are fetched and being analysed, Russian arriving (500 clips per singer, `models/own/src/dl_all.sh`). The web collector fetches the clips beyond those 500 into `TEMPORARY/web/gtsinger/` (Spanish first); prep reads them from there | 18.3 | 12 |
| `vow` | VocalSet: 20 trained singers (9 women `VS-f1..9`, 11 men `VS-m1..11`), one vowel per take on scales, arpeggios and long tones; techniques belt, breathy, fry, straight, vibrato, trill as `tech` flags (`vowel_notes` finds the notes from the pitch). They teach 20 more throats, not words | 7.2 | 20 |
| `teach` | lines sung by the four DiffSinger voices rated 4, exact timings (`tools/teach.py`, `extra/T-*`): at most 15% of an acoustic batch, never in the performance model | 0.9 | 4 |
| `lib`, `house`, `song`, `spoken` | vocals from the listener's own house records, other house vocals, other sung music, accented speech: none analysed yet (the data agents are fetching and separating) | 0 | 0 |

Known flaw: 20 VocalSet takes whose file names lack the singer were filed under two false singers (`feat/VS-arpeggios`, `feat/VS-scales`, 0.03 h). Prep now names the singer by folder; delete those two folders at the next restart of training (not while it runs: a running training reads its clips from disk).

**NUS-48E** (12 singers, 48 sung English recordings, phone timings by hand; research use only): in since 00:58. `models/own/src/nus.py` (run by the prep loop every pass) cut each recording at its silences into **673 clips of 3 to 15 seconds, 1.75 hours, 7 to 10 minutes a singer**, in the data contract: `extra/NUS-SINGER/sNN_KKK.wav` + `.json` as `studio` clips (syllables stand in for words; no notes in this set, so they teach the acoustic model only); one line per source recording with every cut in `data-record/nus48e-cuts.jsonl`. They join the `studio` shelf as 12 more English singers, which is the most direct remedy for new words. This copy of the set has no read-aloud takes (`--read` would make them `spoken` clips under the same singer id). The timings leave small holes between neighbouring sounds (in 21 clips the labels were 0.05 to 0.45 s shorter than the sound); the converter closes them and re-labels clips already cut, keeping cuts and names, and prep then analyses the changed ones again. To check after the next prep pass: `python tools/own.py data` lists twelve `NUS-*` voices on the `studio` shelf; the prep log line "NUS-48E sing: ... given corrected labels" appears once.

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

## The room: how wet house clips can teach the voice itself (built 12-28 01:10 to 01:30; proof measured 02:45: the input works, wet lessons fail on words)

**Why.** Every clip cut from the listener's house records so far is tier `wet` (the voice with its record's reverb, delay and a little of the band), and the rule was that wet clips never reach the acoustic model. With almost no dry house clips, that rule kept the library out of the voice itself. The listener asked for the opposite, so the rule is replaced by a design that lets a wet clip teach tone and words without teaching its echo, and by a proof that has to hold before it enters the main run.

**The design** (`tools/own.py`, version 3 with `room` in the model's shape; a checkpoint gets it with `--grow`):

1. **A room input** on the acoustic model: four numbers per clip through a layer that starts at zero, `[known, tail, echo, band]`. `tail` is how far under the voice its ring sits 0.15 to 0.45 s after a phrase ends (`tailnum()`, read from the clip's own mel picture and labels; -40 dB or lower = 0, -15 dB = 1); `echo` says a repeating delay is on; `band` is the data agent's estimate of leftover band under the voice (`room.band_db`; -45 = 0, -25 = 1). A studio recording is `[1, 0, 0, 0]`, and **every render asks for exactly that** unless `room=` says otherwise. For one line in ten of a wet or roomed clip the input is withheld (`[0, 0, 0, 0]`: "not known"), never for a dry clip, so "known and zero" always means a studio.
2. **Studio singers in artificial rooms** (my addition to the coordinator's proposal, and the part that makes it provable). If only house singers were ever heard in a room, singer and room could not be told apart: the model could file the reverb under the singer and a render at room 0 would still ring. So in one line in five (`ROOMS`) a studio singer's clip is put in a room drawn at random (reverb falling 60 dB in 0.6 to 3.5 s at -12 to -1 dB under a steady voice, highs dying sooner, a low cut, and in 40% a tempo echo), made on the mel picture itself (`roomify()`: the power in each band rings on and repeats; 13 ms a clip, nothing stored), **measured by the same function as a real wet clip**, and told to the model. The same singer is therefore heard both dry with `[1,0,0,0]` and in many rooms with their numbers: the room is learned as something apart from who sings.
3. **A wet clip is trusted only where the voice is** (`batch_ac`): frames between its phrases weigh nothing (0.3 within 50 ms of singing, for the releases), and inside the phrases each band of each frame weighs by how far it stands above what sounds between that clip's phrases (`wetfloor()`: nothing within 6 dB of that floor, full weight from 18 dB above). The loss takes a weight per frame and band for this. Dry clips are weighed as before.
4. **Field names**: the data agent writes `room: {tail_db, decay_s, decay_from, band_db, band_gap_db, band_level_db, echo: {delay_s, drop_db, into_words, always, cut_s}, double}` and `sung: [[start, end], ...]` into each sidecar (`room_of()` in `tools/corpus.py`); prep keeps `tail_db`, `echo` and `band_db` in the analysis file. The tail is measured again on the clip's own picture, so real and artificial rooms are in the same unit (the agent's `tail_db` is the same window against the phrase's last 0.1 s, which reads about 10 dB higher; it is the fallback for clips with no phrase end of their own). `double` is not measured by anyone yet and is not an input.
5. **Asking for it**: `room=0` (default, a dry studio) to `room=1` (a typical house record's reverb) on any voice; values below 0 are allowed and push further from any room.

**The proof** (no ears; `models/own/src/room_test.py`; everything logged):

- **Singers heard only wet, with the truth on disk.** Four of NUS-48E's singers (two women, two men: `ADIZ`, `MPOL`, `SAMF`, `KENN`) were given a room in the sound itself by `models/own/src/wetcopy.py` (a fixed room each, as a record has one: reverb of 0.9 to 2.4 s at -10 to -5 dB, two with a tempo echo; put on the whole recording before cutting, so a phrase rings into the next clip) and written as wet house-style clips `extra/WET-*` (214 clips; record: `data-record/room-copies.jsonl`). The proof copy never sees these four dry (`OWN_HIDE=NUS-ADIZ,NUS-MPOL,NUS-SAMF,NUS-KENN`); the main run sees them dry and never sees the fixtures (hidden by default, and analysed into their own folder `featw/`). After training, each is sung at room 0 from the proof copy and compared with the singer's real dry recordings and with the main run's voice of the same singer.
- **The copy**: `ckpt/room.pt`, grown from the main run's save at 20,000 (before NUS-48E joined), 3,000 steps, wet clips at a quarter of each batch (`--share lib=.25`: the fixtures and every real house clip that arrives), artificial rooms on a fifth of the studio lines. The main run's save at 23,000 (`ckpt/acoustic-main-23000.pt`) is the other arm: same start, same number of steps.
- **What must hold** at room 0, against the main run: the ring after a phrase and the level between phrases stay at the studio level; words do not fall; `room=1` measurably adds the ring (the input carries the room); a singer heard only wet is taken by the speaker model for that singer and is as close to the singer's dry recordings as the main run's voice is.
- **If it holds**: the main run is grown with the room input (nothing it has learned changes: the input starts at zero) and the wet shelf enters at 12%, then 25%, toward half as hours arrive and words hold; one or two house singers join the cast. **If it does not**: the main run trains on untouched and the report says which number failed.

**The result** (12-28 02:45; two lines with a two-beat rest, two seeds, room 0 unless said; `models/own/logs/room-proof-*.log`). The copy was grown from the save at 20,000 and trained to 23,000; from 22,000 on its wet shelf held only the fixtures (every real house clip came with `labels_ok: false` and was kept out).

| what had to hold | the copy with the room input | the main run at 23,000 | verdict |
| --- | --- | --- | --- |
| echo stays out of the dry voice (four studio voices: ring after a phrase, level between phrases) | -45.1 dB, -46.6 dB | -45.1 dB, -46.5 dB | held |
| the input carries the room (ring at room 1 against room 0, eight voices) | higher on all eight, by 3 to 13 dB | (no input) | held |
| words on studio voices | 72% (first alto 96, tenor 92, Spanish soprano 42, Korean tenor 59) | 76% (90, 82, 59, 74) | not clean: the English voices held, the two other-language voices fell 15 to 17 points on eight takes each |
| four singers known only from wet clips: like their dry recordings (speaker model) | 0.47 | 0.47 learned dry | held |
| the same four: words | 44% (32, 36, 43, 67) | 87% (92, 100, 72, 84) | **failed** |
| the same four: taken for their own singer | 0 of 4 | 2 of 4 | failed |

**Decision.** Wet clips do not enter the main run as full lessons, whatever their labels. The room input itself is kept (it costs nothing at room 0 and is what the tone shelf below needs); artificial rooms are on 12% of dry plain lines (`OWN_ROOMS`).

**What does hold: the speaker embedding alone.** The same copy asked for three of those singers with no slot in the voice table, only the average speaker embedding of their clips (`emb:SINGER` in `room_test.py`; a render does this with `ref=`): from their wet clips words 84%, 0.50 like the true singer, ring -39.6 dB; from their dry clips words 97%, 0.50; learned dry in the main run the same three were 92% and 0.53. So a singer the model never trained on, given by the embedding of a few wet clips, sings dry and keeps the words. On eight real house singers (main run at 23,000, which has never seen them; `room-house-emb*.log`): **words 90%** (80 to 100), ring -46.7 dB, between phrases -49.1 dB; but likeness to the singer's own clips is weak where measured (0.31 and 0.40 for two women, both first taken for the Russian alto): the embedding gives a clean voice of the right kind, not yet that singer. (A wet clip's embedding against a dry render also loses some likeness by itself.)

**The tone shelf** (in the main run from 02:48 to 03:06, then switched off: `OWN_TONE`, default 0. Its second pass changed the batch's shapes every step, which made the main run hold 6.4 GB instead of 3.9 and run at 1.0 to 1.65 s a step. It can come back with fixed shapes; until then house singers are reached by reference, see below). House clips are tone-only lessons when they are wet or their labels are unsure (`labels_ok: false`, every clip so far): they sit on the acoustic shelf `tone` (12% of a batch); a line from it sends its gradient to that singer's row of the voice table and to nothing else (a second pass in `train()`; checked: after four steps only those rows had moved), counts only where a pitch is sung and the voice stands clear of the leftover band, and is always told its room. Every house singer gets a row, starting at zero, so the slot voice starts as the embedding-only voice and can only move toward the singer's tone. Such clips stay out of the consonant-length and release statistics. A house clip whose sidecar is gone (withdrawn or re-cut by the data work) is not a lesson at all. To be judged at 28,000 and after: `room_test.py NAME H-...=H-...,emb:H-...=H-...` (slot voice against embedding-only: words, and likeness to the singer's clips). It is dropped if the slot voice is worse.

Mistake to know about: the first restart with this code (02:43) ran 100 steps with 267 analysed house clips whose sidecars were gone counted as wet clips with good labels (17% of each batch as full lessons). It was stopped, nothing of it was kept (the run restarted from the same 26,000 save), and the rule above was added.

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

### Word endings at depth 1: what is weak, the lift, and the teacher's endings (measured 12-28 05:35 to 06:45)

The snapshots' count of weak word endings on the grid rose from 2 or 3 (the old setting) to 5 (the 30,000 save at the pin's settings) and 9 (35,000 and 40,000). Measured over three seeds on the grid's five sounds, ten phrase-final stops a seed (`models/own/src/endings3_test.py "name:ACOUSTIC,PITCH:settings" ...`; logs `endings3*.log`), and on the real clips (`realend_test.py`, `relstat_test.py`).

**The measure had a fault, now mended.** The count is a stop's loudness against its vowel, held against a reference. That reference pooled every consonant of every analysed clip (teacher, speech and house clips too) and rebuilt itself whenever the data grew by a quarter; it rebuilt at 06:13 and the pinned save's count moved from 2.7 to 2.0 on the same renders. Since 06:36 the consonant reference is people singing only (studio singers and NUS-48E sung, 65,880 consonants), measured once and kept in `models/own/realcons.json`; delete that file only to rebuild it on purpose. Rows in the first table below were each measured inside one reference (before 06:13), so they compare with each other; the second table is against the frozen reference.

| render (before 06:13) | weak endings of 10 | endings, all consonants (sd) | the release's highs, the closure's, against the vowel's highs (dB) | words | contrast |
| --- | --- | --- | --- | --- | --- |
| 30,000 at the pin (depth 1, guidance 2) | 2 3 3 (2.7) | -1.26, -0.46 | -2.2, -32.4 | 87% | +1.6 |
| 35,000 at the pin | 4 7 8 (6.3) | -1.57, -0.61 | | 89% | +2.0 |
| 30,000 and 35,000 at depth 0.3 without guidance | 0 and 0.7 | -0.85 and -0.93, -0.11 and -0.15 | | 92%, 91% | -0.4 |
| 30,000 and 35,000 at depth 1 without guidance | 3.0 and 6.0 | -1.27 and -1.49, -0.28 and -0.39 | -5.4 and -4.6, -27.7 and -32.0 | 71%, 74% | +0.8, +1.0 |
| 35,000 at guidance 1.5; guidance 2 stopped at 0.6 of the path (`sharpto=.6`) | 6.3; 6.3 | -1.57; -1.55 | -2.7, -35.4; -1.8, -36.3 | 86%; 87% | +1.7; +1.9 |
| 30,000 with the endings held to the smooth picture until depth 0.3 (`ends=.3`); with all consonants held until 0.5 as well (`cdepth=.5`) | 5.3; 5.3 | -1.39, -0.63; -1.38, -0.72 | -5.4, -27.9 | 87%; 91% | +1.5 |
| 30,000 with firmness asked for (`clarity=1`) | 3.3 | -1.21, -0.22 | -4.0 (and a release at 90% of the stops, not 97%) | 81% | +1.6 |

1. **It is not a missing release, and not chance.** A release is there at 97 to 100% of the final stops in every row. What reads weak is the level of the stop against its vowel: the closure is deeper than a real singer's and the release is thin.
2. **Depth drives it, guidance does not, and it grew with training** between 30,000 and 35,000 at depth 1.
3. **Drawing the endings from the smooth picture inside a depth 1 render fails** (the coordinator's remedy, built as `ends` and `cdepth`): the vowel drawn at depth 1 is stronger than the smooth picture's, so an ending kept from the smooth picture sits lower beside it. No seam (jump at the joins 2.76 dB a frame against 2.94 plain), but the count goes to 5.3. The keys are kept only so this can be repeated.
4. **The firmness control does not help**: it lowers the release and costs words.
5. **The feed is intact**: the phrase-final stop is fed 139 ms (30,000) and 142 ms (35,000) against 76 to 80 ms for the same stop inside the line.

**Where the lessons differ** (word-final stops before a rest in the analysed clips: how many are released; the release's highs and the closure's against the vowel's highs; the release by band, 2.5 to 5, 5 to 8, over 8 kHz):

| lessons | released | release, closure (dB) | release by band (dB) |
| --- | --- | --- | --- |
| studio singers, English | 41% | +0.3, -25.0 | -1.6, +0.2, -5.0 |
| NUS-48E sung | 76% | -0.5, -29.8 | +4.6, -3.8, -11.0 |
| the speech sets | 68% | +4.4, -31.4 | +6.4, +5.0, -3.8 |
| the teacher, ordinary lines | 57% | -10.4, -38.0 | -6.9, -12.4, -17.0 |
| the teacher, house lines (first, half-rule ones; the later ones) | 22%; 40% | -11.8, -42.6; -9.4, -34.3 | |
| the teacher, lines with runs | 53% | -10.4, -39.6 | |

Speech is not the cause (its releases are the strongest). **The teacher is**: its released endings stand 10 dB under the vowel with closures at -38 dB, the same fault the listener named on the first model, which that voice largely taught.

**Done to the lessons (the coordinator's decision, in the run since its restart at 41,000, 06:18):** in every teacher clip the frames of word-final stops and affricates, closure and release, weigh 0 in the loss of both the smooth picture and the flow (about 3.5% of the teacher's frames; `nofin` in `Data.load`; `OWN_TEACHENDS=1` puts the old behaviour back), so endings are learned from real singers and from speech only. The 46 half-rule house lines are not loaded at all. The teacher's share stays 15%.

**Done to the render: `endlift`.** By band the pin's releases read -8.9, +0.4, -0.8 dB against the studio singers' -1.6, +0.2, -5.0: 7 dB thin where a t or a k has its body, and already brighter than a real one above 8 kHz. `endlift=N` (0 to 9 dB) raises the release frames of word-final stops between about 2 and 5 kHz (full from 2.5 to 4.5 kHz, nothing under 1.5 or over 7 kHz), eased over one frame either side, on the model's output before the sound stage. Nothing else is touched: not the closure, not s sounds, not vowels, not a stop the model did not release. Two wider shapes were measured and dropped (everything above 2 kHz pushed the release to +1.7 dB above 8 kHz, which is hiss; 2.5 to 7 kHz left the 5 to 8 kHz band 3 dB over a real one).

| against the frozen reference, three seeds | weak endings of 10 | endings, all consonants (sd) | release, closure (dB) | release by band (dB) | words | likeness, taken for its singer |
| --- | --- | --- | --- | --- | --- | --- |
| 30,000 at depth 1, guidance 2 (the pin before 06:37) | 2 6 4 (4.0) | -1.32, -0.50 | -2.2, -32.4 | -8.9, +0.4, -0.8 | 87% | 0.759, 15 of 15 |
| with `endlift=4` | 2 5 3 (3.3) | -1.28, -0.50 | -1.1, -32.5 | -5.0, +1.6, -0.7 | 86% | 0.760, 15 of 15 |
| **with `endlift=6` (the pin since 06:37)** | **2 3 3 (2.7)** | -1.26, -0.50 | **-0.5**, -32.5 | -3.0, +2.2, -0.6 | 86% | 0.761, 15 of 15 |
| 35,000 at depth 1, guidance 2 | 5 8 8 (7.0) | -1.64, -0.66 | -1.8, -36.8 | -11.5, +0.6, -0.6 | 89% | 0.741, 14 of 15 |
| 40,000 at depth 1, guidance 2 | 5 6 7 (6.0) | -1.60, -0.67 | -0.4, -36.4 | -10.2, +0.6, +1.0 | 87% | 0.743, 15 of 15 |
| 44,000 at depth 1, guidance 2 (3,000 steps after the teacher's endings left the lessons) | 5 6 5 (5.3) | -1.45, -0.67 | +1.0, -35.9 | -9.9, +1.1, +1.8 | 88% | 0.740, 14 of 15 |
| 35,000, 40,000, 44,000 with `endlift=6` | 6.3, 5.7, 5.0 | -1.58, -1.55, -1.41 | -0.6, +0.8, +2.3 | | 89%, 87%, 88% | 0.741, 0.746, 0.744 |
| 30,000 with `endlift=6` and `closure=1`; `closure=.5` | 2 5 5 (4.0); 2 4 4 (3.3) | -1.27, -0.50; -1.27, -0.50 | -0.3, -29.9; -0.5, -32.1 | -2.6, +2.2, -0.6 | 84%; 85% | 0.760; 0.761, 15 of 15 |
| 44,000 with `endlift=6` and `closure=1` | 5 6 3 (4.7) | -1.38, -0.65 | +2.0, -33.0 | | 89% | 0.742, 15 of 15 |

At 6 dB the pinned save's release reads as a real one (-0.5 dB against the vowel's highs; studio singers +0.3, NUS-48E sung -0.5), s sounds are unchanged (-14.4 dB against the vowels' middle in both) and nothing is added above 8 kHz. Whether the lifted ending sounds finished is for the listener: the pair `endings ...` is in `sounds/retest/`. On the Italian soprano the release is weaker than on the altos (-7.9 dB against the vowel's highs on her hook), so 6 dB does not bring every voice level.

What the later saves show:

1. **The release has grown with training and no longer needs the lift**: -2.2 dB at 30,000, -1.8 at 35,000, -0.4 at 40,000, +1.0 at 44,000, without any lift, and every final stop has one. With the pin's 6 dB the 44,000 save overshoots a real ending (+2.3). So `endlift` is fitted per save: 6 at 30,000, about 0 from 44,000 on.
2. **The closure (the silence before the release) deepened**: -32.4 dB at 30,000, about -36 at the three later saves; studio singers -25, NUS-48E sung -30, the speech sets -31. Part of it is the render: guidance pushes every frame away from "no instructions at all", which on a closure means deeper silence (30,000 at depth 1: -27.7 dB without guidance, -32.4 with guidance 2; 35,000: -32.0 and -36.8). **`closure=0..1`** takes that share of the guidance off the closure frames of word-final stops only, the release keeping all of it (guidance by sound: `guidemap`). Measured: 2.6 to 3.0 dB off the closure's depth (30,000: -29.9; 44,000: -33.0), words and likeness unchanged within one word. Kept as a key, off by default, not in the pin.
3. **Read the mean, not the count.** The count of weak endings is a threshold statistic (stops under -1.5 sd) on a mean that sits near that threshold, so one or two stops crossing the line move it by a third: with the closure 2.6 dB shallower the pinned save's count reads 4.0 against 2.7 while the mean is unchanged (-1.27 against -1.26 sd). The whole stop's loudness is broadband, and neither the lift nor the closure key moves it much. The mean fell with training after 30,000 (-1.26, then -1.58 and -1.55) and has come back about half of the way since the teacher's endings left the lessons (-1.41 at 44,000).

**The word-endings bar for any pin move** (reset by the coordinator at 07:15, replacing the count-based bar of 05:56, because the complaint was the release and the count is not): at the candidate's settings over three seeds (`endings3_test.py`), (a) a release at 95% or more of word-final stops; (b) the release's highs between -1.5 and +1.5 dB against the vowel's, with `endlift` set per save to land nearest the studio singers' +0.3; (c) "all consonants" no more than 0.2 sd under the pinned save's (-0.50); (d) words within 2 points of the pinned save on the same lines (86 to 87%). The whole-stop count, its mean in sd and the closure's depth stay in every line as watched numbers, not bars. One guard: **if a save's closure is more than 6 dB deeper than the pinned save's (-32.4 dB, so under -38.4), say so in capitals and do not pin without the `closure` key or the coordinator's word.**

## Shake ("voices are getting a bit shakier")

The listener said it of the 15k and 16k milestone files and of default renders of that snapshot, and asked whether the variance had entered the training set. Measured on the sound, real altos against renders at 128 BPM (`models/own/src/shake3_test.py` held vowels by band, `shake4_test.py` any finished file, `shake5_test.py` remedies, `shake6_test.py` note starts and short notes; all on version 2 at 17,000 with the performance model at 20,000):

| inside held vowels (0.4 s and more) | loudness, 3 to 10 Hz (dB) | loudness, over 10 Hz (dB) | pitch, 3 to 10 Hz (cents) | pitch, over 10 Hz (cents) |
| --- | --- | --- | --- | --- |
| real altos (353 vowels) | 0.41 | 0.24 | 13.3 | 5.8 |
| version 1 at 12k | 0.85 | 0.54 | 10.1 | 4.9 |
| version 2 at 10k | 0.70 | 0.47 | 9.2 | 4.6 |
| version 2 at 17k | 0.65 | 0.42 | 9.0 | 4.7 |
| the same without the flow decoder (`depth=0`) | 0.41 | 0.14 | 9.3 | 4.7 |
| the same with the performance model's curves off (`life=0`) | 0.66 | 0.37 | 10.1 | 4.9 |
| the same with `vibrato=0` | 0.65 | 0.38 | 4.8 | 1.4 |
| the same with `temp` 0.8, 0.6, 0.5, 0.4 | 0.59, 0.52, 0.49, 0.49 | 0.32, 0.24, 0.20, 0.17 | unchanged | unchanged |

| note starts and short notes | first 150 ms: pitch wobble around its own glide | first 150 ms: loudness wobble | notes under 0.3 s: pitch wobble | notes under 0.3 s: loudness wobble |
| --- | --- | --- | --- | --- |
| real altos (746 and 928 notes) | 10.3 cents | 0.64 dB | 8.7 cents | 0.49 dB |
| version 2 at 17k | 10.0 | 0.95 | 8.6 | 0.80 |
| `life=0` | 10.3 | 0.81 | 9.0 | 0.83 |
| `depth=0` | 9.4 | 0.71 | 8.9 | 0.54 |

Which it is:

1. **Not the performance model's pitch.** Everywhere measured (held notes, note starts, short notes) the pitch it draws moves as much as a real alto's or less; a first note arrives 30 cents from where it settles against 52 for the real altos.
2. **The flow decoder's loudness.** Inside every kind of note the loudness moves about 1.6 times as much as a real alto's; without the decoder it is at the real figure, and switching the performance model's curves off leaves it. The decoder builds its detail from chance drawn afresh for every frame, and some of that chance ends up as level.
3. **Not the new variety in the training set.** The same shake was larger in version 1 and fell from 10k to 17k while teacher clips (6% of batches) and two invented copies of one alto came in. VocalSet's trills and vibrato takes and the other-language singers were in no file heard so far (they joined at 17,000, after those files). VocalSet cannot teach pitch wobble at all: the acoustic model is given the pitch, and the performance model never sees VocalSet. One real leak was closed anyway: a clip sung with vibrato, trill, fry or a slide could lose its technique flag 15% of the time and so count as plain singing (about 3% of the plain examples); it no longer can (`STRONG`).
4. What is new in version 2 and may be what the ear calls shaky: version 1's held notes carried the rule's regular vibrato (10 cents in the files heard), version 2's at 15k carried 3 to 6 cents of irregular drift, so the loudness shake stands alone on a nearly straight note.

**Remedy adopted: `temp`** (the chance the decoder starts from, made smaller). At 0.6 the flutter equals a real alto's and the tremor band is half way there; the hook's words are unchanged over three seeds (94%, 94%, 94%, 97% at 1, 0.8, 0.6, 0.4) and final stops are released as often (67% at 1, 72% at 0.6, 78% at 0.4, 18 endings). Default 0.6. Rejected: chance that changes slowly inside a vowel (the flutter moves into the tremor band: 1.05 dB). Not done, because the numbers do not support it: scaling `life` by note length, smoothing the drawn curves.

**Not proven**: that this is what the listener hears. It needs their ears: the same line and seed with `--set temp=1` against `temp=0.6` isolates the decoder; `life=0.3,vibrato=0.4` (the coordinator's B take) isolates the performance model. To be measured again on version 3 at each checkpoint (`shake3_test.py "name:ACOUSTIC,PITCH:settings"`).

### At the pin, and the slow swell (measured 12-28 04:47 to 05:25)

Held vowels of the first alto at 128 BPM, `shake3_test.py` (loudness in dB / pitch in cents):

| | tremor, 3 to 10 Hz | flutter, over 10 Hz | slow, under 3 Hz (loudness) |
| --- | --- | --- | --- |
| real altos | 0.41 / 13.3 | 0.24 | 0.25 |
| the old pair (17,000 + 20,000, depth 0.3) | 0.52 / 9.1 | 0.24 | 0.34 |
| the pin (30,000 + 30,000, depth 1, guidance 2) | 0.49 / 11.2 | 0.26 | 0.48 |
| the pin with life 0.5 and vibrato 0.5 | 0.44 / 7.0 | 0.22 | 0.51 |

The tremor and flutter are at or near the real figures. The slow loudness movement looked twice the real one, so it was taken apart (one render each way, `models/own/logs/swell-1.log`):

| render | slow loudness movement in held vowels (dB) |
| --- | --- |
| the pin: depth 1, guidance 2 | 0.48 |
| depth 1 without guidance | 0.80 |
| depth 0.3 without guidance, with guidance 2 | 0.38, 0.40 |
| the pin with the performance model's movement off (`life=0`) | 0.42 (and the tremor band rises from 0.49 to 0.57) |
| the smooth picture alone (depth 0) | 0.42 |

1. About 0.4 dB is in the smooth picture already. It is not the performance model's life: switching that off changes little.
2. The flow at depth 1 adds wander of its own (0.80 unguided) and guidance takes most of it back (0.48 at guidance 2). **Lowering guidance makes this number worse.**
3. **Half of the gap was the test.** Its lines hold longer notes than the real set's typical vowel, and a longer note has room for more slow movement. By length of vowel (`models/own/src/swell_test.py`: 1,676 real held vowels; 30 renders, three seeds):

| held vowels of | real altos | the pin | `even=.3` (first form) | `even=.5` (first form) |
| --- | --- | --- | --- | --- |
| 0.5 to 0.9 s: movement (arch) | 0.17 dB (+0.19) | 0.30 (+0.53) | 0.22 (+0.15) | 0.22 (-0.03) |
| 0.9 to 1.4 s: movement (arch) | 0.42 dB (+0.67) | 0.63 (+0.74) | 0.53 (+0.37) | 0.36 (+0.28) |

   The arch is how much louder the middle of a note is than its ends: real singers swell their notes, and so does the model. Taking the arch out of both, what is over is wander of 0.1 to 0.2 dB (about 1.6 times real). That is smaller than an ear can pick out in a held note, so this is probably not the unsteadiness the listener named; the steadier-notes pair in the retest set (pitch) is the better test of that.
4. **`even`** (render key, 0 to 1, default 0): takes that share of the slow loudness wander out of each held vowel of 0.3 s and more, as one gain per frame for all bands (no sound is reshaped, at most 4 dB). Its first form removed everything but a straight line and so flattened the arch too (the table's last columns: at 0.5 the movement is at the real figure but the notes no longer swell). The form now live (since 06:36) keeps a line and an arch and turns down only what is left; its amount is being measured (`swell-4.log`, queued), and it goes into the pin's defaults only if the cast's words hold.

## Guidance and tone: does guidance 2 over-sharpen? (measured 12-28 05:20 to 06:45)

The 05:03 snapshot read the grid's vowels at contrast +1.7 standard deviations over the real singers at the pin's settings, where the old setting read -0.4. `models/own/src/sharp_tone_test.py SETTINGS...` sings the grid's five lines and four cast voices (the Italian soprano, the first alto, the tenor, the Spanish bass; the hook and the second line) with each setting on the same seed, and measures the tone, the words, the likeness and the energy above 8 kHz in vowels and in s sounds beside the same singer's real recordings (`sharp-tone-1.log`, `sharp-tone-2.log`; the 30,000 pair, depth 1).

| guidance | grid: words; contrast, air, definition (sd) | grid: above 8 kHz against real, vowels and s sounds | cast: words; likeness; taken for own | cast: contrast, air, definition (sd) | cast: above 8 kHz, vowels and s sounds |
| --- | --- | --- | --- | --- | --- |
| 2 (the pin) | 79%; +1.7, +0.7, +0.1 | -3.6 dB (-1.0 sd), -1.0 dB (-0.2 sd) | 91%; 0.750; 8 of 8 | +1.0, -0.7, +1.0 | -7.2 dB (-1.3 sd), -0.5 dB |
| 1.5 | 78%; +1.5, +0.6, 0.0 | -3.6 dB (-1.0 sd), -1.6 dB (-0.2 sd) | 82%; 0.743; 7 of 8 | +0.6, -0.6, +0.6 | -6.2 dB (-1.1 sd), -0.5 dB |
| 1.25 | 80%; +1.4, +0.6, -0.2 | -3.4 dB (-1.0 sd), -2.0 dB (-0.3 sd) | 83%; 0.734; 7 of 8 | +0.4, -0.4, +0.4 | -5.3 dB (-0.9 sd), -0.8 dB |
| 1 (no guidance) | 78%; +1.0, +0.5, -0.5 | -3.1 dB (-0.9 sd), -2.6 dB (-0.3 sd) | 70%; 0.716; 7 of 8 | -0.1, -0.3, 0.0 | -4.1 dB (-0.6 sd), -1.4 dB |

1. **Nothing is hot at the top.** Above 8 kHz the vowels have 4 to 7 dB less than the real recordings and the s sounds are within 0.2 standard deviations of real: by measure there is no fizz or hiss from guidance.
2. **The contrast comes mostly from depth 1, not from guidance.** On the grid over three seeds (`endings3*.log`): depth 0.3 without guidance -0.4; depth 1 without guidance +0.8 to +1.0; depth 1 with guidance 2 +1.6. Stopping guidance before the end of the path (`sharpto=.6`) does not lower it (+1.9 against +2.0 at 35,000).
3. **No lower guidance meets the rule** (contrast inside one standard deviation with likeness within 0.02 and the words holding). On the grid the contrast only reaches +1.0 with no guidance at all, and the cast pays for every step down: words 91%, 82%, 83%, 70% and likeness 0.750, 0.743, 0.734, 0.716 at guidance 2, 1.5, 1.25, 1 (the Italian soprano keeps 44% of her words without guidance). On the cast the contrast at guidance 2 is +1.0 already; it is the grid's two altos that read high. The pin's guidance stays 2.
4. For his ear, since only that settles it: `sharp IT-Soprano-1 hook at guidance 2` and `... at guidance 1.5` in `sounds/retest/` (contrast +1.9 against +1.6; words 100% and 0.81 like the singer, both).

## Fast lines: sixteenths (measured and acted on 12-28 02:20 to 02:50)

**Finding** (`models/own/src/short_test.py`; three house lines with every short syllable a sixteenth at 128 BPM, 0.12 s; pinned pair, first alto, two seeds): the pitch of sixteenths is mostly there (14 cents from the note in the middle, 87% within 50, as asked by the performance model and as sung), **the words are not: 23%** (46% with the flow decoder off, 10% with clarity 1.5). Only the long last word of each line is understood.

**Cause, measured** (`models/own/src/fast_check.py`, English singing with trusted labels): in 24,385 stretches of 0.6 s of unbroken singing the middle is 1.7 syllables and 5.0 sounds a second; 99 of 100 are under 5.0 syllables and 11.7 sounds; **0.02% reach 8 syllables a second** (sixteenths at 120 BPM). The model has never heard a run of sixteenths. Short vowels themselves are common (12% under 90 ms), and beside them real consonants keep their length: unvoiced stop closure 81 ms, voiced 58, fricative 104, nasal 93, liquid 93 (beside vowels over 400 ms: 116, 81, 116, 116, 116).

**What the test lines ask**: 17 to 21 sounds a second (a closed syllable on every sixteenth). The render timeline can only fit that by squeezing consonants to 12 to 46 ms, shorter than any real example; people sing such lines by dropping sounds. So `SIXTEENTHS` in `tools/own.py` now has two sets: `dense` (those three lines, the 23% baseline) and `light` (open syllables, what singers put on sixteenths). **Advice to whoever writes lines**: keep runs of sixteenths to light syllables, two sounds a sixteenth at most (12 to 14 sounds a second, the fastest the studio singers reach).

**Remedy in training: cut fast lines** (`quick()`, 15% of the lines drawn from dry clips with words and trusted labels; `OWN_FAST` sets the share). A fast line is cut from the clip's ordinary analysis when it is drawn: each vowel keeps its first and last frames (where the mouth moves) and loses its held middle, 2 to 5 times shorter for the whole line and never under 46 ms; consonants shrink only as real ones do (power 0.1 of the vowel's change, both ends kept); the release of a stop is untouched; rests shrink, breaths stay; the last vowel of a phrase stays long half the time. Every frame is a real frame at its sung pitch; nothing is stored. Measured the same way as the real data: consonants beside vowels under 90 ms come out 81, 58, 93, 81, 81 ms (real 81, 58, 104, 93, 93) and 60% of vowels are under 90 ms.

**Rejected: the uniform fast analysis** (every frame 1.4 to 2.2 times further apart, my first remedy at 02:23). The coordinator's caution was right: it gave consonants of 50, 39, 53, 49, 48 ms beside short vowels, half of real. Its stored files were deleted before any run used them. `OWN_FASTMODE=uniform` still draws lines that way for a comparison arm; none was trained (the lengths settle it, and the chip is the main run's tonight).

**Truer source, asked for**: teacher lines written in the records' rhythm with runs of sixteenths (the coordinator offered; yes). They enter under the teacher cap.

**Short notes land on their pitch** (03:05, in `sing_pitch`): a note under 18 frames is centred on its vowel's median, the whole note moved together. On the sixteenth lines the written pitch was 14 cents off on average before and 5 after; notes within 50 cents went from 87% to 100%. First baselines with the pair in use: dense lines 26% of the words, light lines 54%.

**How it is judged**: every snapshot line in the log now carries "lines of sixteenths: words X% dense, Y% light" (first alto, two seeds) beside the standard words; `short_test.py` gives pitch per note length.

## New words

The listener asked for a new line ("my booty shake from the left to the right"); "booty" was heard as "birdie". Ten club phrases the studio singers never sang, every syllable on one note, three seeds (`models/own/src/word_test.py`; version 2 at 17k; the hook's own words read 94% the same way):

| | words heard |
| --- | --- |
| alto, eighth notes on A4 | 39% |
| alto, eighth notes on A4, without the flow decoder | 50% |
| alto, eighth notes on A3 | 52% |
| alto, quarter notes on A4 | 67% |
| tenor, eighth notes on A3 | 53% |

Reading: the model sings the words of its 13 hours of English studio lyrics far better than new ones; speed and height both cost (the vowel has 100 ms at eighth notes; at A4 an alto's vowels crowd together). "oo" is the worst vowel in new words: "blue moon" 0% in every condition, "mood" and "groove" rarely, "booty" right at quarter notes and rarely at eighths; "boom", "move", "too", "true" are fine when slow. It is not a shortage of that vowel (28.7 minutes of it in the English clips, 4,428 t or d between two vowels): it is new words. Remedies, all data: NUS-48E's twelve English singers; house vocals; teacher lines with club vocabulary: `models/own/words/house_hooks.txt` holds 79 phrases (150 words, all in the studio's dictionary, the last lines heavy in "oo") in the format of `HOOKS` in `tools/teach.py`, for its owner to add (the generator has no option to read a list; a clip's number decides its words, so new phrases change only clips not yet made if they are appended and the choice is made to depend on the old count for old numbers; simplest is a second list used for clip numbers above the last one made).

## Voices: what can and cannot be asked for today

With the pinned pair (`acoustic-30000` + `pitch-30000`, depth 1, guidance 2: what every render and the steering layer use since 04:22):

- **The named voices**: `ana`, `alto1` (first English alto); `wisp`, `belt`, `soft`, `alto2` (second alto, with different breath, tension, energy and technique); `duo` (both altos); `husky` (first alto 70%, tenor 30%); `leo`, `tenor`, `bright` and `nox` (the English tenor).
- **Any learned singer by its id** (`--voice ES-Soprano-1`). **`own.py voices`** lists every real singer the model in use has learned with sex, range and usual pitch, and who they are (`  NUS-KENN: man, sings C3 to B3, usually around 181 Hz (F#3); a man: NUS-48E singer KENN`): this is what casting reads (`voicecard()`). In the pinned save: GTSinger's studio singers in nine languages, NUS-48E's twelve, VocalSet's twenty (`VS-f1..9`, `VS-m1..11`, known from vowels only), and house singers with a slot (`H-...`, learned from wet clips; not measured as voices). They sing English words with their own timbre. On the ten-voice test at the pin: words 94%, 0.70 like their own singer, 6 of 10 taken for themselves; the cast's voices are 0.52 alike where the real singers are 0.44.
- Per voice, take or word: breath, tension, energy, vibrato, life, technique (mix, falsetto, breathy, pharyngeal, vibrato, glissando), octave, tuning; and for the render `depth`, `sharp`, `temp`, `likeness`, `even` (see "Render settings").
- `likeness=1.5`: more of the named singer (ten voices: 0.72 like their singer, 9 of 10 taken for themselves, the cast 0.47 alike, words 91%). Three passes per step instead of two, so not the default.
- `accent=spanish[:amount]`: Spanish pronunciation of English words by rule (see "An accent by rule"). Learned accents: the rows for Southern English (`accent=england`) and Nigerian English (`accent=westafrican`) began training at 32,000 with the spoken shelf; they are not in the pinned save and change nothing measurable at 35,000.
- A voice **by reference** (`ref=FILE`, or a house singer's clips): a new voice pointed at the recording. Words hold (96 to 100%); it is 0.3 to 0.45 like the person and not taken for them.
- **Cannot be asked for**: a description ("a Latina woman": the steering layer casts by voice card instead); a person known from speech only as themselves (none passes yet, see "People known from speech only"); an accent no clip is labelled with (refused with a clear message); `style=house` as something measured against the plain style; `size` and `ending` are unverified.

### Why the voices were alike: the smooth picture is the middle voice (measured 12-28 03:13)

The listener's complaint ("converging on the same set of female voices") and the numbers behind it (cast voices 0.67 alike where the real singers are 0.47; 4 of 13 taken for their own singer; house singers from their embedding first taken for the Russian alto) had one cause, proposed by the coordinator and confirmed without training (`models/own/src/depth_test.py`, the main run's save at 25,000, ten cast voices, two lines; `models/own/logs/depth-25k.log`):

| `depth` | words | like its own singer | like the cast's other singers | taken for its own singer |
| --- | --- | --- | --- | --- |
| 0 (the smooth picture alone) | 84% | 0.50 | 0.31 | 2 of 10 |
| 0.3 (the default until now) | 81% | 0.53 | 0.32 | 3 of 10 |
| 0.5 | 78% | 0.56 | 0.34 | 6 of 10 |
| 0.7 | 86% | 0.60 | 0.36 | 6 of 10 |
| 1 (all from the flow) | 81% | 0.62 | 0.38 | 7 of 10 |

(The same singer on two real recordings is 0.65.) The first, smooth picture answers every uncertainty with the average, and the average over singers is one middle voice; every render started from it and took only 30% from the flow decoder. Likeness climbs with every step of depth, and **at this stage of version 3 depth no longer costs words** (at 7,000 to 15,000 steps it did: 0.5 gave 74 to 80%, 0.7 gave 36 to 43%). `sharp` (guidance against "no instructions at all") does little for it (1.5 at depth 0.3: 0.54, 4 of 10).

The voice input itself is not the problem: a learned singer's vector is as long as a phoneme's (14.6 against 14.4), singers' vectors are unalike (cosine 0.00), and the smooth picture of the same line at the same pitch differs 5.8 dB between singers on vowels. One weakness: the part that comes from the speaker embedding is 3.5 long against 14.6 for a learned slot, so a voice given by embedding alone (a house singer, `ref=`) is told four times more quietly.

"How alike the cast's takes are" does not move with depth (0.61 to 0.62 against 0.44 for the real singers' averages), but that figure includes ten voices singing the same words and melody, which the real singers' figure does not; own against others is the cleaner reading (0.24 apart at depth 1; real singers 0.21).

**What is done about it:**

1. **Deeper renders** for version 3 saves. The pinned pair carries its own render defaults (`own.py use acoustic=NAME pitch=NAME depth=.7`; a checkpoint named outright with `OWN_ACOUSTIC` sings with the plain defaults). The value is chosen from the queued three-seed measurements (words, shake).
2. **The voice in every block of the flow decoder** (`film` in the model's shape; a scale and a shift per block from the voice vector, starting at "no change"): in the main run since 27,000.
3. **The `likeness` dial** (1 = off). On 12% of training lines the voice alone is left out (`vdrop`); a render can then be pushed from the no-voice answer toward the voiced one, in the flow and in the smooth picture it starts from. In voice models that copy a speaker from an embedding this is the strongest dial for likeness, and it is one the listener could turn. In training since 27,000; it means nothing before a few thousand steps and is not measured yet.
4. **The flow's practice** spread almost evenly over its path (`OWN_FLOWT=.2`: 20% of lines practise only the last half, was 70%), from the 28,000 save, because renders at depth 0.7 to 1 start where it had practised least.
Measured after the first table (same ten voices, save at 25,000 unless said): guidance does little while a render leans on the smooth picture (depth 0.3 with guidance 2: 0.54, 5 of 10) and a great deal once the flow does the work: **depth 1 with guidance 2: words 87%, 0.68 like its own singer (the same real singer on two recordings is 0.65), 9 of 10 taken for their own singer, the cast's takes 0.54 alike** (0.62 at every setting before). Around it the result is flat (guidance 1.5 to 3, depth 0.85: words 86 to 89%, likeness 0.66 to 0.69). **The likeness dial**, on the save at 30,000 after 3,000 steps of training with the voice-only drop: at 1.5 (with depth 1, guidance 2) words 91% against 92%, likeness 0.72 against 0.69, 9 of 10 against 7 of 10 taken for their own singer, and **the cast's takes 0.47 alike against 0.53: the real singers' own figure is 0.44**; on the three known singers 0.78 against 0.75 for 2 points of words. At 2 without guidance the words are lost (64%). It is not in the default yet (one pair in the retest; half again the render time).

5. Not done: a term that punishes the average in the smooth picture (adversarial or feature matching). If depth 1 holds up, the smooth picture matters less.

### The cast (for the retest: the same lines in clearly different real singers)

`CAST` in `tools/own.py`; `own.py cast [--seeds N] [--downloads]` sings the two hook lines in each voice the model has learned, each in its singer's own octave, and measures: words heard; whether the speaker model takes the take for its own singer (first guess among all real singers analysed); how alike the cast's voices are to each other beside how alike the real singers behind them are. One line goes to the log. Files: `models/own/renders/cast-STEP/SINGER (who).wav`; `--downloads` writes `own model - cast - ...` and is for the coordinator's retest only.

| cast voice (its id is its name) | the real singer behind it |
| --- | --- |
| `ES-Soprano-1`, `DE-Soprano-1`, `IT-Soprano-1`, `FR-Soprano-1`, `KO-Soprano-1` | five women: GTSinger's Spanish, German, Italian and French sopranos and a Korean soprano, each recorded singing her own language |
| `EN-Tenor-1`, `ES-Bass-1`, `DE-Tenor-1`, `IT-Bass-1`, `FR-Tenor-1`, `KO-Tenor-1` | six men: GTSinger's English tenor, Spanish bass, German tenor, an Italian bass, French tenor, Korean tenor |
| `EN-Alto-1`, `EN-Alto-2` | the two English altos every voice heard so far was made from, for comparison |
| `NUS-ADIZ`, `NUS-MCUR`, `NUS-MPOL`, `NUS-MPUR`, `NUS-NJAT`, `NUS-PMAR`; `NUS-JLEE`, `NUS-JTAN`, `NUS-KENN`, `NUS-SAMF`, `NUS-VKOW`, `NUS-ZHIY` | NUS-48E's six women and six men, singing English (in the main run since 20,000; at 23,000 four of them sang 87% of the words and two were taken for themselves) |
| to come | house singers from the separated clips (`H-*`) if they measure well, speakers of the accent sets |

First measurement, at acoustic step 20,000 (3,000 steps after the new singers joined; two seeds; `models/own/logs/cast-20000.log`): **13 of 13 voices learned; words heard 82% on average** (lowest: French tenor 64%, Italian bass 71%, French soprano 73%; highest: Korean soprano, Spanish bass, second English alto 96%). **4 of 13 takes are taken for their own singer by the speaker model** (Italian soprano, English tenor, Italian bass, second alto); the others are taken for a neighbour of the same sex (the sopranos for the Japanese soprano or the second alto, the men for the tenor or the Italian bass). **The cast's voices are 0.67 alike on average; the real singers behind them 0.47.** So at this step the model has the words of the new voices and their sex and range, but not yet their identity: the voices differ less than real people do. That gap (0.67 against 0.47) and the count of takes recognised are the two numbers to watch through the night; they are measured again at every 5,000 steps.

### Accents (design, decided 12-28; no accent data is trained in yet)

The person: "different accents too for each of them, representing different genre. like latina women and roadman english black men". An accent is pronunciation, so it is learned from people who sing or talk that way and never made by bending sound.

- **A table of its own** beside singer, language and style (`ACCENTS`, 16 slots: any, native, american, southern, london, caribbean, westafrican, spanish; the rest spare). Separate from the language table so that "English words, Spanish accent" (`lang=en`, `accent=spanish`) and "Spanish words, native" (`lang=es`, `accent=native`) can both be asked for. Set per clip from the sidecar's `"accent"`; other-language studio singers without a label count as `native`; dropped 15% of the time in training like the other conditions; starts silent. At render: `accent=london`, `accent=spanish:0.7` (a direction with an amount, like `style`).
- **Speech** is a style of its own (`source: "spoken"`, the fifth style): accented speech sets give the accent's sounds and many more voices at speaking pitch. Shelf `spoken`: at most 10% of an acoustic batch, never in the performance model. NUS-48E's read takes are the first such clips and come from people who also sing in the set, which is what lets the model learn what stays the same between a person speaking and singing.
- **What the clips need** (data agents): phoneme timings in the data contract from `tools/align.py`, with `accent`, `sex`, `lang` and `source` in the sidecar. An aligner that recognises the phones actually said is preferred over one that forces the dictionary's American pronunciation: otherwise the accent is labelled away and the model is taught that a London vowel is an American one sung strangely.
- **The held-out test** to run once spoken clips are trained in: sing the hook with a voice known from speech only (`--voice SPEAKER`), three seeds: words heard, the take's speaker similarity to the speaker's speech beside the same figure for sung-trained voices, and the evaluation agent's numbers; and by ear at the accents round. Not run yet: nothing to test.
- **Named voices tied to genres** (planned, none exists): singer + accent + style, for example `latina` = a Spanish-accented woman (the Spanish soprano's throat, `accent=spanish`, `style=house`) for Latin house; a man from the south of England or a man who speaks Nigerian English from the speech sets (`accent=england`, `accent=westafrican`), if one passes the held-out test. **The slot the clips label `london` is the Southern English speech set: standard southern voices of England, not London street voices. Nothing made from it may be named or described as a London or roadman voice** (say "a man from the south of England, heard speaking only"); `tools/own.py` asks for it as `accent=england` and still reads the old key. No data for the London voices the person described exists yet. They go into `BUILTIN` and into this file when the accents round has passed the listener's ears.

### An accent by rule, until one is learned (`accent=spanish`, built and measured 12-28 03:30 to 03:52)

The coordinator's idea, judged worth a test and kept: a Spanish accent in English is, to a first order, English words said through the Spanish sound inventory, and the model has sung 4.4 hours of the Spanish soprano and bass through Spanish sound tokens. `accent=spanish[:amount]` rewrites the sounds of an English line into the tokens those singers taught (`ACCENT_RULES`, `accented()`): every sound is one a Spanish singer really sang; only the choice of sounds is by rule, and no sound is bent. The timeline (lengths, notes, releases) is laid out for the English sounds and the tokens are swapped frame for frame; a vowel said as two gives the end of its last note to the second.

| from amount | rule |
| --- | --- |
| 0.15 | the five vowels: IY, IH to i; EH to e; EY to e with a short i; AE, AA to a; AO, OW to o; UH, UW to u; AY, AW, OY as two Spanish vowels; AH as the word is spelled ("the" de, "from" from, "tonight" tonait, "but" bat) |
| 0.3 | R to the tapped r; ER to e and the tap |
| 0.4 | TH to t; DH to d (kept between vowels, where it is the token the Spanish singers' soft d was written with) |
| 0.5 | Z to s |
| 0.6 | V to b (kept between vowels: the soft b) |
| 0.7 | NG to n |
| 0.8 | SH to ch; ZH to y |
| 0.9 | the trilled r at a word's start |

Not done: the short e before s plus a consonant, softened word-final stops. P, T, K keep their tokens (the Spanish singers' were written with the same ones).

Measured before anyone heard it (`models/own/src/accent_test.py`; save at 25,000, depth 1, guidance 2; Spanish soprano and bass; the listener's sentence and the hook; three seeds; the recogniser told the words are English):

| setting | words | the sentence | the hook | like its own singer |
| --- | --- | --- | --- | --- |
| plain | 89% | 88% | 90% | 0.73 |
| `accent=spanish:.6` | 85% | 92% | 78% | 0.74 |
| `accent=spanish:1` | 82% | 85% | 78% | 0.74 |
| `lang=es` alone | 82% | 88% | 76% | 0.76 |
| `accent=spanish:.6 lang=es` | 73% | 85% | 62% | 0.77 |
| `accent=spanish:1 lang=es` | 67% | 73% | 62% | 0.77 |

It passes (over 70%, likeness kept) with the English language input, which is what the key uses. Telling the model the line is Spanish as well (`lang=es`, a separate key) makes the singer a little more themselves and costs words. At amount 1 "shake" is heard as "take". **What it is and is not:** a Spanish singer, English words, Spanish pronunciation by rule; not learned from accented singing. When clips labelled `accent: "spanish"` have been trained on, the learned input takes over (`accent_rule()` steps aside). Best on ES-Soprano-1 and ES-Bass-1, whose sounds these are; on other singers the Spanish tokens were never heard in that throat. The same route is open for the Italian, French, German, Korean, Japanese, Mandarin and Russian singers (a table each); London, Caribbean and West African accents have no such shortcut.

### People known from speech only (the spoken shelf; first test 12-28 05:09 to 05:16: none passes yet)

Since 32,000 the main run has a `spoken` shelf (at most 10% of a batch): read speech of 107 people from two labelled sets (Nigerian English women and men; Southern English and Northern English women and men; `SP-...` in the data), about a minute each, plus the read takes of NUS-48E's twelve singers. A voice slot needs three minutes of a person, so these speakers have none: **the model knows each of them only by the speaker embedding of their speech**, and they are sung by reference. NUS-48E's people are the bridge: the same person reading and singing.

The held-out test (`models/own/src/retest.py speech --set depth=1,sharp=2 --seeds 3 [--keep] [--likeness 1.5] [--one-octave] [--people ID,...]`): four speakers picked far apart on the speaker model (a woman and a man who speak Nigerian English, a man and a woman from the south of England) sing the hook on three seeds, with the accent input as labelled and with it off. Measured: words heard, how like their own speech the singing is, and whether the speaker model takes it for that speaker among everyone it knows (about 150 people: every analysed singer and every speaker). A voice passes with 80% of the words and two of three takes taken for its own speaker; with `--keep` a voice that passes gets the hook and the second line into `sounds/retest/` as `speech ...`.

| at the 35,000 save | words | like their own speech | taken for their own speaker | comes out as |
| --- | --- | --- | --- | --- |
| a woman who speaks Nigerian English | 97% | 0.45 | 0 of 3 | the Italian soprano |
| a man who speaks Nigerian English | 100% | 0.29 | 0 of 3 | the Spanish bass |
| a man from the south of England | 100% | 0.46 | 0 of 3 | the Spanish bass |
| a woman from the south of England | 100% | 0.45 | 0 of 3 | the first English alto |
| for scale: NUS-48E's twelve, real singing against their own real speech | | 0.57 (0.46 to 0.68) | 41% of their sung clips | |

The words are there and the sex and range are right; the person is not: each comes out as the nearest studio singer. With the accent input off the numbers are the same within 0.01. The last row matters for the bar: real people singing are taken for their own speaking voice less than half the time, so "taken for its own speaker" is stricter than what real singers manage, and the test now also prints the place of the right speaker among everyone known. Nothing was rendered for the listener.

**At the 37,000 save** (07:10; one octave each; `speech-37000.log`): still none. The woman who speaks Nigerian English: words 100%, 0.47 like her speech, 0 of 3, her own place among the 159 people known 25th, 20th, 22nd; with `likeness=1.5` 0.50 and 19th, 12th, 16th. The man who speaks Nigerian English: 100%, 0.31, 0 of 3, 88th, 63rd, 37th (0.35 and 61st, 39th, 25th). The man from the south of England: 94%, 0.46, 0 of 3, 8th, 10th, 13th (0.47 and 4th, 7th, 6th). The woman from the south of England: 100%, 0.46, 0 of 3, 18th, 17th, 15th (0.48 and 15th, 13th, 12th). Likeness is up 0.00 to 0.02 on 35,000. Three of the four are at the low edge of what a real person's singing reads against their own speech (0.46), but the speaker model still hears a studio singer first. Steps alone are unlikely to change that: a minute of speech and no voice slot is little to know a person by. Next try at 50,000 with `likeness=1.5`, the two from the south of England first.

Run again every 5,000 steps; in every name and description these people are "a woman who speaks Nigerian English" or "a man from the south of England, heard speaking only".

## Data contract (for the data agents: how a new clip becomes training data)

Put each clip in `TEMPORARY/own/data/extra/SINGER/NAME.wav` (studio, teacher) or `TEMPORARY/own/data/house/SINGER/NAME.wav` (anything taken from records) with a sidecar `NAME.json` beside it. The old paths under `models/own/data/` still work (it is a link). The prep loop analyses every clip that has no `feat/SINGER/NAME.npz` yet; a running training picks new clips up at its next 1000-step save and writes the new size of the set to `research/voice/LOG.md`. To redo a clip, delete its `.npz`, `.mel.npy`, `.alt.npy` and `.emb.npy`.

- **SINGER** (the folder name) is the singer id. One real person = one id across all their clips (for vocals from records: one id per vocalist if known, else per track, prefix `H-`; teacher voices `T-`). No spaces, no `~` (reserved for invented people). Any number of singers: those with three minutes or more get a slot in the model's table (1,024 slots), the rest are known by their speaker embedding alone, which v3 can sing from.
- **wav**: one voice, mono or stereo (averaged), 32 kHz or more, no clipping. **3 to 15 seconds per clip** (cut at silences; training crops 3 s windows). Leave 0.1 to 0.5 s of the real silence or breath at both ends.
- **json** (all lists have one entry per phoneme, in order, covering the whole clip from 0 to its end):
  - `"ph"`: phonemes. The 39 ARPABET sounds of `tools/phones.py` without stress digits, plus `SP` (silence) and `AP` (an audible breath). Stress digits and a `_en` suffix are stripped. GTSinger's labels for other languages (`a_it`, `sh_zh` ...) are understood too. Anything else makes the clip be skipped. When one syllable is sung over several notes, repeat its vowel once per note.
  - `"ph_durs"`: seconds of each phoneme, adding up to the clip length (within 0.5 s, else rescaled, which hurts). Aim for 20 ms at consonants.
  - `"notes"`: the written pitch under each phoneme as a MIDI number, 0 for `SP`/`AP`. A whole-clip transposition is corrected automatically. Without notes the clip trains the acoustic model only.
  - `"words"`: for each phoneme the index of its word. Used to learn consonant lengths. Wanted.
  - `"source"`: `"studio"` (a person recorded dry; `"real"` means the same), `"house"` (a vocal from a house or melodic techno record: acapella or separated stem), `"song"` (a sung vocal of any other kind of music), `"teacher"` (rendered by another model), `"spoken"` (speech: acoustic model only, at most 10% of a batch). It is also the style the model can be asked for.
  - `"accent"`: how the words are pronounced, one of `american southern london caribbean westafrican spanish native` (`native` = a language sung or spoken by its own speakers). Left out means not known. Only label what a person or a labelled set says; a guess teaches the wrong thing.
  - `"sex"`: `"woman"` or `"man"` when the source says so (kept with the clip; an invented person made from the singer must stay inside that sex's range).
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
| teach | 15%; inside it, teacher lines written from the records' own lines and lines with runs of sixteenths (`teacher.kind` house, runs in the sidecar; `AHEAD`) are a group of their own per teacher voice and drawn ahead of the ordinary ones (twice their square-root chance once there are 400, less while there are few; `OWN_AHEAD`): since 32,000 | 1.5 h | never | |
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
    python tools/own.py perform scores/NAME.txt --out SET [--guide]   # the performance as data (pitch, expression, timing per frame and per phoneme), with --guide also the take sung from it
    python tools/own.py snap TAG [--downloads LABEL] | try "words" VOICE NOTE | voices | people WAV [--downloads] | round3 [--downloads]
    python tools/own.py use [acoustic=NAME pitch=NAME KEY=VALUE ... | newest]   # which checkpoints a render sings with when none is named, and with which settings (depth=1 sharp=2 endlift=6 now)
    OWN_ACOUSTIC=acoustic OWN_PITCH=pitch python tools/own.py cast [--seeds N] [--downloads]   # the same two lines in every cast voice the newest save has learned, measured
    OWN_ACOUSTIC=acoustic OWN_PITCH=pitch python tools/own.py cast --only NUS-KENN,ES-Bass-1 --set depth=.3   # some voices only; settings for all
    python tools/own.py data --room                # the shelves as a model with the room input sees them (the tone shelf)
    python tools/own.py train acoustic --steps N --share lib=.25 [--grow] [--as NAME --from CHECKPOINT]   # a share set by hand; --grow adds what the checkpoint's shape lacks; --as/--from trains a copy
    OWN_HIDE=WET-,NUS-ADIZ  OWN_ROOMS=.12  OWN_FAST=.15  OWN_FASTMODE=uniform   # per run: singers hidden from it (default WET-), share of artificial rooms, share of fast lines, the old uniform fast lines
    python models/own/src/room_test.py NAME VOICE[=TRUTH],emb:SINGER,... [--rooms 0,1] [--seeds 2]   # ring, level between phrases, words, likeness to the true singer; emb: = from the speaker embedding alone
    python models/own/src/short_test.py [VOICE] [--seeds 3] [--data]   # sixteenths: words, and pitch per note length
    python models/own/src/fast_check.py [N] [--hear N]   # how real singers shorten syllables against the fast lines; --hear: can the fast lines be understood
    python models/own/src/range_test.py VOICE "k=v,..." ...   # words and brightness per setting
    python models/own/src/nus.py [--read]          # NUS-48E -> clips in the data contract (the prep loop runs it)
    OWN_PITCH=pitch-43000 python models/own/src/perf_test.py [VOICE,...] [STYLE,...]   # the performance model alone: pitch and loudness movement inside notes, scoops, slides
    python models/own/src/endings3_test.py "name:ACOUSTIC,PITCH:settings" ...   # word endings over three seeds (the bar for a pin move); realend_test.py, relstat_test.py: the same on the real clips
    python models/own/src/sharp_tone_test.py depth=1,sharp=2 depth=1,sharp=1.5   # tone, words, likeness and the top band per setting
    python models/own/src/retest.py pick | sing | old | one | sharp | speech ...   # the retest set: choose the cast, sing it, one file again, a pair with one setting changed, people known from speech only
    models/own/src/restart_at.sh STEP MORE ENV...  # restart the main run right after its save at STEP; keep_at.sh STEP keeps a numbered copy of that save; runq.sh runs queue.txt one line at a time
    python tools/judge.py progress | sweep          # the evaluation agent's scoreboard (a minute) and three-seed sweep (six minutes): the numbers a take is judged by before it is sent

`--steps` is "this many more". Both runs resume from `models/own/ckpt/{acoustic,pitch}.pt`, rewritten every 1000 steps; numbered copies and a snapshot (first lines + `scores/grid.txt` into `sounds/grid-own`, measured into `models/own/logs/renders.log` and one line of `research/voice/LOG.md`) every 5000; snapshots are named after both models (`stepN-perfM`: acoustic step N, performance model step M). `--as NAME` trains into another checkpoint, `--from NAME` starts from one, `--only house` restricts the data, `--grow` moves a checkpoint to the newest shape. Logs: `models/own/logs/train-*.log` (loss: smooth picture, flow), `run-*.out`, `prep.log`, `renders.log`, `verify.log`. Speed: v2 0.14 s/step alone at batch 16 (30k frames/s), 0.25 to 0.4 at batch 24 with the performance model and prep running.

Machine rules (from the coordinator, tightened 12-28 03:06 after my tests slowed the main run from 0.6 to 1.65 s a step): everything of mine stays within 13 GB, the two training runs first; **tests run one at a time**, on the processor where they can (`OWN_DEVICE=cpu`), none started while free memory is under 30% (`memory_pressure | tail -1`); queue them with a script that waits for the one before (`models/own/src/queue_*.sh`). The performance run waits while the acoustic run needs the chip. A training step must keep the same tensor shapes every step (the tone shelf's second pass did not: 6.4 GB instead of 3.9). The machine serves the data work first. Every process `tools/own.py` starts keeps to two processor threads (`OWN_THREADS`, set at the top of the file); prep at 2 workers, downloads at 4 connections or fewer, test renders one at a time with `nice -n 10`, check `memory_pressure | tail -1` before anything large. The graphics chip is shared with the aligner's training, the separation and every test render: the acoustic run goes from 0.3 s a step alone to over 2 s when four jobs share it. Both runs can be stopped after any save and continued (see "Versions"). Scripts live in `models/own/src/` (`patch/` holds the patches that turned v2's code into v3's; `test_next.py` re-checks prep, the training set, batches and growing).

## Render settings (for sweeps and for the evaluation agent)

Every key can be set for a whole render without touching the score: `python tools/own.py write scores/grid.txt --out SET --set depth=.7,sharp=1.5,steps=32` (a distinct `--out` per setting; one render at a time, `nice -n 10`). `python tools/own.py check SET` then prints the measures; `sounds/SET/{words,notes,phones}.json` hold the truth to measure against.

| key | range (default) | what it does |
| --- | --- | --- |
| `likeness` | 1..2 (1; measured at 1.5) | version 3 from 27,000: pushes the voice away from "no voice named" toward the singer asked for. At 1.5 with depth 1 and guidance 2: likeness +0.03, the cast as unlike each other as real singers are, words -1 to -2 points, 1.5x the time. Use it with guidance: at 2 without guidance the words are lost (64%) |
| `depth` | 0..1 (1 with the pinned pair; .3 for a checkpoint named outright) | how much the flow decoder re-imagines of the smooth first guess: 0 = smooth and plain, 1 = everything from noise. Depth costs words early in training (step 7,000, three seeds: 0 gives 90 to 93%, .5 gives 74 to 80%, .7 gives 36 to 43%); at step 15,000: 0 gives 84% and 3.3 of 6 word endings, .3 gives 84% and 4 of 6, .5 gives 79% and 4. Default lowered from .5 to .3 on that; pick it per checkpoint by the sweep |
| `temp` | 0..1 (.6) | how large the chance is that the flow decoder starts from. 1 = as trained; lower = steadier loudness inside held notes with the decoder's detail and the word endings kept. At .6 the flutter equals a real alto's (see "Shake") |
| `sharp` | 1..3 (2 with the pinned pair; 1 for a checkpoint named outright) | guidance: pushes the sound away from the average; costs 2x time. With depth 1 it is what makes a voice itself (see "Why the voices were alike"); 1.5 to 3 measure alike |
| `steps` | 8..64 (24) | solver steps |
| `life` | 0..2 (1) | loudness, breath and tension movement inside notes and phrases |
| `vibrato` | 0..2 (1) | scale on the fast pitch movement |
| `tune` | 0..1 (.7) | how exactly notes are centred on the written pitch |
| `clarity` | -2..2 (0) | consonant firmness. On version 2 anything above 0 costs words (it fills in the silence of stops). On version 3 it acts on the release only, and at the pin it still does not help: `clarity=1` lowers the release (-4.0 against -2.2 dB against the vowel's highs) and costs words (81% against 87%). Leave it at 0; for word endings use `endlift` |
| `ending` | -1..1 (0) | version 3: 0 releases every final stop before a rest, -1 leaves endings as people often leave them, 1 also releases the ones people swallow |
| `pitch` | a singer's name ('' = the voice's own) | who performs the line (pitch movement, vibrato, scoops), when that should be someone other than the singer whose timbre is used. A voice that names several singers in order of preference (written with a bar between the names) is performed by the first one the performance save knows (it was the first alto for every such voice until 12-28 07:40) |
| `closure` | 0..1 (0) | guidance by sound: that share of the guidance (`sharp`) is taken off the closure of every word-final stop (the silence before its release), which guidance otherwise draws 4 to 5 dB deeper than the same save draws it unguided. At 1 the closure comes 2.6 to 3 dB up, toward what sung recordings have; words and likeness unchanged. Off by default |
| `endlift` | 0..9 dB (6 with the pinned pair; 0 for a checkpoint named outright; fitted per save: the saves from 44,000 on need about 0) | a producer's consonant lift: the release of every word-final t, d, k, g, p, b the model released is raised that much between about 2 and 5 kHz, where the model's releases are 7 dB thinner than studio singers'. 6 brings the release level with a real one (see "Word endings at depth 1"); 0 = as sung. Does nothing to s sounds, closures or stops the model swallowed |
| `even` | 0..1 (0) | takes that share of the slow wander of loudness out of each held vowel of 0.3 s and more, keeping the note's own line and arch (see "At the pin, and the slow swell"); amount not settled |
| `energy`, `breath`, `tension` | -2..2, tension -1.5..1.5 (0) | expression, in that singer's standard deviations; held inside the usable range below |
| `room` | 0..1 (0) | version 3 with the room input: 0 a dry studio, 1 a typical house record's reverb (measured: adds 3 to 13 dB of ring); leave at 0 |
| `style` | studio, house, house:1.5 ... (studio) | which world it is sung in (nothing but studio is learned yet) |
| `accent` | american, southern, england, caribbean, westafrican (= nigerian), spanish, native, with an amount as in `england:0.7` | version 3: how the words are pronounced. `england` is standard southern English speech (the slot the clips label `london`; not London voices). `england` and `westafrican` have been in training since 32,000 (speech only; no measurable effect at 35,000); the others are not learned from people yet. `spanish` is made by rule meanwhile (see "An accent by rule"; usable 0.3 to 1, measured at 0.6 and 1); any other accent no clip was labelled with is refused with a clear message |
| `lang` | en, es, it, de, fr, zh, ja, ko, ru (en) | version 3: the language the model is told the line is in. English words told as Spanish cost words (82% against 89%) |
| `tech` | names joined by + | mix falsetto breathy pharyngeal vibrato glissando (belt fry straight trill once VocalSet is in) |
| `mix` | SINGER:W,... | singer blend; `--voice NAME` picks a named voice instead |
| `ref` | a path, or a name in `cast/` | v3: the voice on a recording (sung or spoken); `--voice cast/NAME/ref.wav` works too. On v2 it takes the three most similar singers it knows |
| `size` | -4..4 (0) | v3: semitones the body is made larger (-) or smaller (+) while the notes stay |
| `oct` | whole octaves | added to every note |

**Usable range of each expression control** (`models/own/src/range_test.py`: second alto, both hook lines, two seeds, pinned pair; plain = 96% of words; `models/own/logs/range-17000.log`). Outside it the words fall, so `tools/own.py` now holds what a voice, an accent and a word ask for together inside it (`LIMS`), before the singer's own movement is added:

| control | words at each value | held at |
| --- | --- | --- |
| `tension` | -2.5: 44%, -1.5: 96%, 1: 100%, 1.5: 100%, 2: 79%, 2.5: 58% | -1.5 to 1.5 |
| `energy` | -2.5: 100%, -1.5: 75%, 1.5: 88%, 2: 88%, 2.5: 65% | -2 to 2 |
| `breath` | -2.5: 58%, -1.5: 88%, 1.5: 100%, 2: 100%, 2.5: 83% | -2 to 2 |
| `clarity` | -1.5: 92%, 1: 88%, 2: 62% | -1 to 1 |
| together | tension 1 + energy 1: 100% (with `tech=belt` 100%, with `tech=mix` 92%); tension 1.5 + energy 1.5: 88% | |
| soft settings | breath 1, tension -0.5, breathy: 96%; breath 1.5, tension -1, breathy: 78%; breath 2, energy -1, tension -1, breathy+falsetto: 53% | |

`tech=mix` alone 96%, `tech=belt` alone 92%. The built-in **`belt`** was tension 1.5, energy 1.5, `tech=mix`, and an accented word pushed that to tension 2.1 and energy 2.7: heard 0 to 10%. It is now tension 1, energy 1, `tech=belt` (the grid's belt take: 74% on the proof copy at 23,000 with the new definition; 48% on the main run at 25,000 with the old one; different saves, so only a hint until the next snapshot). **`wisp`** is now breath 1, tension -0.5, breathy. **`soft`** (breath 2, energy -1, tension -1, breathy+falsetto) still costs words (53% here) and is left as defined until a softer setting is measured against it: for a soft take that keeps its words use `wisp`.

Not helping, do not use: `sharpto` (0..1: guidance only up to that point of the path; does not lower the contrast), `ends` and `cdepth` (0..1: word-final consonants, or all consonants, held to the smooth picture until that depth; make word endings weaker, see "Word endings at depth 1"). Also `apart` (moves a voice further from the average of all voices than it was learned): at 0.5 words fell from 72% to 62% on eight cast voices and no more takes were taken for their own singer (2 of 8 both ways).

The same keys work per take in a score and (energy, breath, tension, clarity, vibrato, tech) per word: `hold:A4:2:energy=2,vibrato=0`. `take seed=N` gives another performance of the same line.

## How a render is measured

- **words**: share of the written words speech-to-text (faster-whisper small) gets back.
- **pitch**: median cents between the sung pitch (30 to 90% of each note) and the written note, and the share of notes within 50 cents.
- **tone against the real recordings of the same singer**, in that singer's standard deviations (`tone`, `realstats`, cached in `models/own/realstats.json`): contrast (spectral peaks against valleys, 300 to 3000 Hz), air (6 to 12 kHz against 300 to 3000 Hz), definition (how sharply neighbouring bands differ under 2.5 kHz), movement (frame-to-frame change). "Muddy" reads as contrast and definition far below 0.
- **consonants**: each consonant's loudness against the vowel beside it, compared with how people singing make that consonant (`conlev`; the reference is studio singers and NUS-48E sung, frozen in `models/own/realcons.json` since 12-28 06:36, so counts made on different days compare); the mean over the line in sd, and a list of weak ones (below -1.5 sd), marked when they end a word before a silence. `own.py check` and every snapshot line also read word endings at the release itself (`endings`): how many word-final stops before a rest have a release (the highs rise 12 dB or more from the closure) and the release's highs against the vowel's, where real singers' released endings are about -0.5 to +0.3 dB.
- **verify**: one line sung with each control low, neutral and high on the same seed, and the thing the control should change is measured. Appends to `models/own/logs/verify.log`.
- **shake**: `models/own/src/shake3_test.py "name:ACOUSTIC,PITCH:settings" ...` (loudness and pitch movement inside held vowels by band, beside the real altos), `shake4_test.py FILE...` (the same on any finished file, any engine), `shake6_test.py [settings]` (note starts and short notes).
- **tone and guidance**: `models/own/src/sharp_tone_test.py SETTINGS...` (see "Guidance and tone"); **slow swell**: `models/own/src/swell_test.py` (see "Shake").
- **new words**: `NOTE=A4 BEATS=0.5 models/own/src/word_test.py VOICE [settings]` (ten club phrases the singers never sang, three seeds).
- **the cast**: `own.py cast` (see "Voices").
- **timing**: `python tools/steer.py prove own --takes 2` (the steering agent's ruler: 48 test lines at 128 and 140 BPM, where each vowel opens against the boundary it was fed, by the sound before it; five minutes), or the simpler `python tools/neural.py timing FILE.wav SCORE [SOUND]`.
- **word endings**: `models/own/src/endings3_test.py "name:ACOUSTIC,PITCH:settings" ...` (three seeds on the grid's five sounds: weak endings of 10, endings and all consonants in sd, the release and the closure against the vowel, the release by band, s sounds, words, likeness, the jump at the joins; this is the measure of the word-endings bar), `realend_test.py` and `relstat_test.py` (the same readings on the analysed clips, per kind of lesson), `models/own/src/ending_test.py [settings]` (share of final stops with a clear release, words, on 18 endings), `models/own/src/resynth_test.py` (the same on real clips sung again from their own labels), and the evaluation agent's "word endings found" in `judge.py`.
- A single render is noisy (the same checkpoint gave 30% and 60% of the words on one sound minutes apart): judge by three-seed averages (`judge.py sweep`).

## Measurements so far

| model | first line (alto) | first line (man) | hook at 128 BPM, 5 voices | tone on the first line (sd from real) |
| --- | --- | --- | --- | --- |
| v1, 12k steps | - | no man yet | words 47% at depth .5 (61% at 0, 37% at .7); pitch 8 cents (rule pitch) | not measured |
| v2, 1,000 steps | words 100% | 80% | 51%; pitch 25 to 35 cents | contrast -4.3, definition -4.7 |
| v2, 5,000 steps (performance model at 12k) | words 100%, pitch 10 cents, 100% of notes within 50 | 100%, 17 cents | 51% (hook 30%, alt 32%, soft 60%, belt 45%, man 90%); pitch 9 to 40 cents, 64 to 73% of notes within 50 | alto: contrast -0.2, definition -1.0, consonants -0.4; man: contrast -4.7, definition -3.8 |
| v2, 8,000 steps (performance model at 20k, finished) | - | - | 58% (hook 73%, alt 50%, soft 30%, belt 45%, man 90%); pitch 14 cents, 75% of notes within 50 | grid: contrast -0.6, definition -1.8, consonants -0.3 |
| v2, 14,000 steps, with the repaired feed, depth .3, one take | - | - | 79% (hook 73%, alt 70%, soft 80%, belt 73%, man 100%); pitch 6 to 17 cents, 73 to 91% of notes within 50 | - |
| v2, 15,000 to 16,000 steps, one take | 100% | 100% | 62% at depth .5, 74% at depth .3 (hook 73%, alt 70%, soft 80%, belt 45%, man 100%) | - |
| v3, 20,000 steps (3,000 after growing, 1,000 after the shares moved), one take, performance model of v2 | 60% | 33% | 63% (hook 67%, alt 70%, soft 80%, belt 10%, man 90%); pitch 10 cents | grid: contrast -0.7, definition -2.0, consonants -0.1 |

The evaluation agent's three-seed numbers on the hook (its measures: words, word endings found of 6, harmonics over the gaps as "mud"): version 2 at step 6,000: 80%, 2.3, 37 dB; at 7,000: 74%, 2, 38 dB; version 1 at 12k (rated 2): 73%, 3, 37 dB; DiffSinger (the 4-star bar): 100%, 4, 45 dB. Its bar for sending a take: all three above version 1's row. Those were measured before the word-ending repair. **After it, version 2 at step 15,000 (`judge.py sweep depth=0,0.2,0.3,0.5`, three seeds): depth 0.3: words 84% (73 to 100), word endings 4 of 6, mud 39 dB, pitch 11 cents; depth 0.5: 79%, 4, 39; depth 0.2: 84%, 3.7, 39; depth 0: 84%, 3.3, 39.** Every number is above version 1's row; word endings equal DiffSinger's; mud (39 against 45) and words (84 against 100) do not yet. On that the milestone files were sent.

Version 3's first snapshot (one take) reads lower on the two first lines than version 2 did: it is 3,000 steps into learning 30 new singers, new sounds and the release tokens, which is why renders stay pinned to version 2's last pair. Its three-seed numbers have not been taken (the chip was handed to the separation at 00:52).

Reading: the alto's tone is already near the real recordings on a slow line at 5,000 steps (v1 never was); the fast second half of the hook and the man's tone are what is missing. `tools/judge.py` on v1: smooth picture 1.6 to 1.8 stars, flow 1.9 to 2.3; real singer 4.8. Nothing here is claimed to sound human: the listener's ratings decide (v1: 3 and 2 of 5; the bar is 4).

`verify` on v1 (12k): breath, tension, vibrato, life and oct work; energy uneven; clarity and sharp had no effect (v1 has no such inputs). To be repeated on v2 at the milestone.

Listening files sent (`~/Downloads`): `own model - early alto hook (12k steps).wav`, `own model - early alto soft (12k steps).wav` (v1, rated 2 and 3); `own model - invented people check 1 (original) ... 4`; `own model - invented people round 2 - 1 (original) ... 4`; **version 2 milestone (00:09)**: `own model - hook, alto (15k steps).wav` (the sweep's best-understood take at depth 0.3: all words heard), `own model - hook, man (16k steps).wav` (the tenor, all words heard), `own model - one line, breath low then high (16k steps).wav` (the same line and seed at breath -1.5 then +2: noise between the harmonics -25.2 to -16.3 dB, loudness unchanged); the listener's answer: "voices are getting a bit shakier", no stars yet; **`own model - invented people round 3 - 1 ... 6`** (00:16, not rated yet). By the coordinator's order nothing else goes to `~/Downloads` until the retest it will call, after the house material is trained in.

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

- Data agents: clips in the contract above; `origin` on every house clip; `tier` honest (wet when in doubt); `bpm` and `beat0` on everything from a record; `accent`, `sex`, `lang` on speech and on anything whose source states them. One singer id per real person across all their clips (the cast and the singer-first drawing depend on it). Men and fast lines (syllables under 0.25 s) are the most useful additions; so are new words (see "New words").
- Aligner (`tools/align.py`): timings for speech and unlabelled singing in the contract; phones as said, not as the American dictionary has them, wherever the accent is the point.
- Teacher (`tools/teach.py`): add the club phrases of `models/own/words/house_hooks.txt` to its lines (and the words from the house acapellas' transcripts when they exist).
- Steering agent: use `--out` so sets do not collide; report timing errors you measure (which phonemes come early or late against the beat) so the duration model can be corrected at the source. The ruler's reading of CH on the hand-marked singers is still wanted.
- Evaluation agent: `judge.py progress` reads the newest save, renders by default read the pinned pair: when a version 3 save beats the pinned pair on your three-seed numbers, say so and the pin moves. Sweep `temp` (1, 0.6, 0.4) beside `depth` at the next checkpoint: I measured loudness shake, words and endings, not your mud figure.
- Coordinator: for the listener's A/B on shakiness, `--set temp=1` against `--set temp=0.6` on the same line and seed isolates the decoder (the measured cause); your B take (`life=0.3,vibrato=0.4`) isolates the performance model.

## Known problems as they stood when training ended (in order)

1. **Nothing is running and nothing is planned for the acoustic model** (see "Closing entry" for the state and the commands). The items below are the open problems as they stood when training ended, for whoever takes it up again; the first thing to read is what "the same style" most likely is, because more steps do not answer it.
2. **Word endings** are the open fault the listener named first. The release now measures like a real one (by `endlift=6` at the pinned save, by itself from 44,000 on). Watched, not barred: the closures are deeper than a singer's (-32 dB at 30,000, -36 dB after; studio singers -25, sung NUS-48E -30) and the whole stop's mean loudness fell after 30,000 (-1.26 sd to -1.58) and is coming back since the teacher's endings left the lessons at 41,000 (-1.41 at 44,000). Hold every 5,000 save against the release bar (`endings3_test.py`, three seeds). If the closures have not come back toward -32 dB by 55,000, the next suspects are the release weight of 6 in the loss (it rewards a sharp rise from a deep closure) and the house and run teacher lines still drawn ahead. If his ear says the lifted ending still is not finished, the next render-side step is `closure=1` beside it, then the length of the final stop.
3. **At every 5,000 steps** (the snapshot logs itself): `python tools/judge.py progress` (three seeds), `OWN_ACOUSTIC=acoustic OWN_PITCH=pitch python tools/own.py cast`, `ending_test.py`, `shake3_test.py`. Move the pin (`own.py use newest`, or a numbered pair) when version 3 beats the pinned pair on words, word endings and mud. Watch words as the shares move (rule under "What each batch is made of"); next step up for `world` is 50%.
4. **The retest** (called by the coordinator after the house material is trained in): the cast on the same lines (`own.py cast --downloads`), the hook neutral against `style=house`, the temp A/B, round 3 of the invented people. Nothing goes to `~/Downloads` before that.
5. **Round 3's verdict**: if the two invented men are heard as the tenor, cut same-sex copies back to range-teaching only; if the changes of sex are rated 4 or more, let `cross()` copies into training as voices of their own (they are out now).
6. **Accents**: nothing to train on yet. When the aligner's speech clips and the labelled sung clips arrive: check `own.py data` shows the `spoken` shelf and accents other than `native`, run the held-out test (a voice known from speech only sings the hook), then define the named voices. NUS-48E's clips appear by themselves when its `.txt` timings arrive (`nus.py` in the prep loop); look at the first ones.
7. **New words** read about half as well as trained words at eighth notes: data (NUS-48E, house, teacher lines with club vocabulary); measure with `word_test.py` at each checkpoint.
8. Mud ("harmonics over the gaps" 39 dB against DiffSinger's 45): no render setting moves it; it should come with steps and the larger decoder. Depth: the flow still costs a few words (79% at 0.5 against 84% at 0.3); if that has not turned by 40k steps of version 3, look at the flow's loss weights on consonant and release frames.
9. Done 12-28: `own.py check` and `try` read pitch inside vowels only (the snapshot's "notes within 50" went from 78% to 98% by that alone). Sixteenths: see "Fast lines"; the dense lines stay a known limit until lines are written light or the timeline learns to drop sounds as singers do.
10. `verify` for `size`, `ref`, `ending`, `accent` on version 3; CH lateness (waiting for the ruler's reading on real singers); voices in `BUILTIN` for the cast once the listener has chosen among them; a bass for `nox`.
11. MLX: the coordinator is timing one training step of a network shaped like the acoustic model in MLX against PyTorch on the same chip; nothing is to be ported on speculation. If it wins clearly, the natural moment is the long version 3 run (the model is two classes and a loss; the data pipeline is numpy already).
