# House vocals for the own model (`tools/corpus.py`, `tools/align.py`)

Status file of the data agent. A fresh agent can continue from this file alone. Last update: 2026-12-28 01:45.

## Forecast (read this first)

`python3 tools/corpus.py status` prints this fresh at any time, by the clock, from the tracks finished in the last 25 minutes.

Measured 01:11 to 01:28, with the own model's training sharing the graphics chip and two listeners: **1.6 tracks a minute** (it was 0.8 before the split into jobs). Pulling the voice out takes about 30 s per track on the shared chip (1.1 times real time; 2.4 to 3.4 times when the chip is free) and is the limit; listening takes about 30 s per track in each listener, of which speech-to-text is 25 s.

| What | When | How much | What it rests on |
| --- | --- | --- | --- |
| **First pass of their library** (the clearest 30 s or so of singing from each of the 580 tracks, so every singer is in; low voices first) | **about Mon 28 Dec 06:30** if training keeps sharing the chip; about 03:45 if the chip were free | about 4 hours of clips | 52 tracks: 60% of the singing taken is kept, 0.44 minutes a track |
| **Their whole library** (about 15 hours of singing in 43 hours of music) | **about Mon 28 Dec 19:30** | about 9 hours of clips | same shares |
| **Web, voice-only files** (279 ccMixter acapellas 12 h, 150 MUSDB18-HQ voices 9.8 h, sample-pack vocals of 3 s or more 0.5 h) | their clearest minute each: taken by the listeners between library tracks from now on, **done by about 06:30** with the library's first pass; the rest of each file about 12 hours of listener time after that | first visit about 5 hours of singing | no separation needed; untested at scale until the first files come through |
| **Web, full tracks** (428 Jamendo tracks, 28 h) | clearest stretch of each right after the library's first pass: **about 4.5 hours, to about 11:00**; the rest after the library's second pass | about 3 hours of clips from the first visit | library pace |
| Tier `dry` (voice only and dry) | | **0% so far, expected under 2%** | see "What dry means on real records" |

- The line "first pass of the library finished" is written to `research/voice/LOG.md` when it is.
- These dates are good to within a third. What moves them: the chip (training paused: separation 2 to 3 times faster, then listening is the limit at about 3 tracks a minute with three listeners), and the processor (load average was 18 to 30 on 12 cores; every job of every agent slows the listeners).
- Speech-to-text can move to the chip (`CORPUS_STT=mlx`, Whisper large-v3-turbo through MLX, model on disk in `models/corpus/whisper-turbo-mlx/`, helper written in `align.py`, not yet tried): it would cut listening from 30 s to about 10 s a track and hear words better, but takes chip time from training and separation. Off until the coordinator says the chip can carry it.

## Where it stands

- **Gate lifted** (00:19, recorded with `corpus.py confirm`): the listener heard a plain separator stem from their library ("pretty good not bad") and asked for all the house material to be brought in before more listening. The checks decide each clip's tier; nothing waits on their ears.
- **Running**: `python3 tools/corpus.py start 3` starts everything, `python3 tools/corpus.py stop` ends everything after the files in hand (nothing is lost or done twice), `python3 tools/corpus.py status` reports. The jobs:
  - the **main job** (`run`, log `data-record/corpus.out`): finds music, pulls voices out on the graphics chip through MLX up to 24 tracks ahead, hands clips to the own model after every dozen tracks and writes the batch line in `LOG.md`;
  - the **first-look job** (`run --rank`, log `corpus-rank.out`): where does someone sing in each track (a pitch tracker on the mix, no separation);
  - **listeners** (`run --listen N`, logs `corpus-listen-N.out`): pitch, words, checks, clips, labels for every voice the main job pulled out; when none waits, the web's voice-only files.
  - Each file is held by one job at a time (`busy` in its record line, taken and given back under a lock). Records: `data-record/library.jsonl`, `data-record/corpus-web.jsonl`. Clips are staged in `TEMPORARY/corpus/library/KEY/` and `TEMPORARY/corpus/web/KEY/`.
- **Order of work** (diversity first): the clearest stretch of every library track (low voices first), with web voice-only files filling the listeners' spare time (men, Spanish and accent-tagged first); then the clearest stretch of every web track; then the rest of each library track; then the rest of the web.
- **Chain in use**: `kimbl` (Mel-Band RoFormer, Kim ft2 bleedless) through MLX on the graphics chip (`CORPUS_ENGINE=mlx`, the default of `start`; `torch` is the other value). Each clip records chain and engine.
- **Labels**: the aligner is in training on the processor (`TEMPORARY/corpus/align-train.log`, 4,000 steps, ends about 02:40). `align.py test` copies the newest checkpoint, tests the copy and says whether it passes its bar; `align.py adopt` puts the tested copy to use. From then on every staged clip is labelled at the next hand-over and exported with `labels_by` (which aligner) and `labels_ok` (did it pass its bar). See "The aligner".
- **Repeat finder: failed its truth test and is switched off** (01:31). Nothing is cut out of a clip and no clip is graded on repeats. See "Production on the voice".
- **Next, in order**: (1) adopt an aligner, hand over the first clips (wanted by 02:15); (2) watch the first web voice-only files come through the listeners; (3) six "acapella check" files in `~/Downloads` (`corpus.py samples` picks only `dry` clips: change it to best, middle and worst of what is kept); (4) repeat finder: rebuild so that a held note is not its own copy, pass `truth rules`, switch on; (5) `truth echo dereverb deecho` -> yes or no on echo models; (6) counts by sex, language and accent in `research/voice/DATA.md`; (7) a way to place Spanish sounds; (8) the aligner again with the newer feature files (it uses 4,160 of 9,200 clips: only the older file format) and a held-out singer.

## What dry means on real records (the 0%)

A clip is tier `dry` when all of this holds (`GATE` in `corpus.py`; every bar was set on the truth test):

| What | Bar | Why this bar |
| --- | --- | --- |
| Band left under the voice while it sings (`leak`) | -42 dB or lower by the checker | the checker reads about 14 dB lower than the truth, so this is a true -28 dB; no stem with more band than -27 dB passed |
| Band between the phrases (`leak_gap`) | -45 dB or lower | same |
| How loud the rest of the track was against the voice (`rest_level`) | at most 9 dB over the voice | under a louder band the checker cannot prove anything |
| Ring after a phrase ends (`tail`: level 0.15 to 0.45 s after the end against the last 0.1 s) | -40 dB or lower, and there must be a phrase end to measure it on | 1 of 27 separated wet voices passed, 11 of 27 separated dry ones were refused |
| Sound below the sung note, between the harmonics | -24 dB, -9 dB | synths and band parts |
| No fade over the phrase (12 dB or more), top of the voice not cut (under 3 kHz) or moving (1.6 octaves) | | see the rules below |
| Words: speech-to-text 55% sure, aligner 50% sure | | |

What the library's clips measure against that (135 clips, 18.6 minutes, 33 tracks, 01:25; measured on the voice before anything was cut):

| | middle clip | share of minutes that would pass |
| --- | --- | --- |
| Ring after a phrase (`tail_db`; measurable in 42% of minutes: the other clips have no phrase end followed by 0.45 s without singing) | -11 dB | at -40: **0%**; at -30: 2%; **at -25: 4%** (9% of the measurable); **at -20: 8%** (19% of the measurable); at -15: 14% |
| Seconds the ring would take to fall 60 dB (`decay_s`; measurable in 97%) | 3.8 s | under 0.6 s: 5%; under 1 s: 9%; under 1.5 s: 19%; under 2 s: 25% |
| Quietest twentieth of the clip against the singing (`floor_db`) | -23 dB | -40 or lower: 22%; -60 or lower: 17% |
| Band under the voice (`band_db`, the checker's `leak`) | -29 dB | at -42: 8%; at -34: 16%; at -30: 43%; at -27: 75% |
| Ring at -25 or better AND band at -30 or better | | **about 2%**; with ring at -20: about 4% |

For scale, the same measurements on the truth test's separated voices: dry voices read ring -50 dB (worst -24) and 0.1 s (0.0 to 0.6); voices given a plate reverb (1.3 s, 12 dB under) and a delay read -26 dB (-43 to -16) and 1.8 s (0.7 to 2.4). The middle library clip is wetter than the truth test's wet voices.

Reading: **the library's vocals are produced wet, and the band is rarely far enough under them; there is no large nearly-dry shelf behind the bar.** Loosening the ring to -25 or -20 dB frees 4 to 8% of minutes, and half of those still carry band at -30 or worse. So the wet clips are worth what the own model can learn from them with a "room" input, and the numbers for that are in every clip (next section). Two cautions: the band number reads too high on a wet voice (the separator splits the voice's own reverb between stem and rest, and the checker then finds "rest" in the stem), and a breath right after a phrase reads like a short ring (studio voices that are truly dry read -33 dB in the middle before separation; the separator takes most breaths' noise away, which is why separated dry voices read -50).

## Room numbers in every clip (for the own model's "room" input)

In each staged clip's json and in the exported sidecar, beside the data contract's fields:

    "room": {
      "tail_db":  -11.2,     level 0.15-0.45 s after a phrase ends against the last 0.1 s of the phrase, dB (median over the clip's phrase ends that are
                             followed by 0.45 s without singing); null when the clip has no such phrase end
      "tail_n":   2,         how many phrase ends that was measured on
      "decay_s":  3.8,       seconds the sound after a phrase end would take to fall 60 dB at the rate it falls over its first 30 dB (every gap of 0.12 s or
                             more); 9.9 = it does not fall (band or a delay fills the gap); null when the clip has no gap that long
      "decay_n":  5,
      "floor_db": -23.3,     the quietest twentieth of the clip against the middle level of the singing, dB
      "on":       "voice before cuts",   what the three were measured on ("clip" when the voice before cuts was not at hand)
      "cut_s":    0.0,       seconds of repeats cut out of the clip's gaps (always 0 while the repeat finder is off)
      "band_db":       -29.3,   band left under the voice while it sings, dB under the voice, by the checker (reads about 14 dB lower than the truth;
                                too high on a wet voice); null for a file that came as voice only
      "band_gap_db":   -37.5,   the same between the phrases; null without gaps
      "band_level_db":  4.4,    how loud the rest of the track was against the voice there (dB; plus = band louder)
      "echo":          null,    when measured: {"delay_s", "drop_db" per repeat, "into_words", "always"}
      "echo_measured": false,   false = the repeat finder is off, so echo is unknown, not absent
      "double":        null     a doubled take or a chorus effect: not measured yet
    },
    "sung": [[0.12, 1.87], [2.31, 4.02]]    seconds of the clip with a sung pitch and sound; everything else is gap, consonant or breath

Also in the sidecar: `labels_by` ("aligner after N steps"), `labels_ok` (false = that aligner was under its bar: the best labels available, fit for timing statistics and the performance model, weak for tone), `sex_from` ("source" or "voiceprint"), `why` (the reasons the clip is not dry), `sure`, `lang_sure`, `clip`, `chain`, `first_bar`, `accent_hint`. `source` is "house" for the library, sample packs and web files tagged as house or at house tempo, "song" for other web vocals (MUSDB18-HQ and untagged ccMixter); `origin` is "library" or "web".

`python3 tools/corpus.py room [library|web] [--again]` writes or rewrites the room numbers of staged clips and of their exported copies.

## Separator comparison (truth test)

How it is measured: known clean voices (12 GTSinger stretches with hand-aligned sounds, 6 local singers; rests between phrases are true silence) over 12 instrumental sections rendered by this studio from `starters/*.song` (drop, middle and quiet part of each), at voice levels 6 dB over the band, equal, 6 under and 12 under; half the voices with a plate reverb and a tempo delay added (then the wet voice is the truth). Voice and band are both known, so each stem is split by least squares on the spectra into "true voice", "band" and "neither"; the same split against the band moved 7.3 s gives what chance alone reads, and only what stands above that counts. All numbers are dB under the voice; more negative is cleaner. Demucs: all 36 mixes; RoFormers: the first 18 (each voice once, all four levels). `python3 tools/corpus.py truth` prints the table.

| chain | band left while singing (median) | worst tenth | between phrases | everything left where the voice is silent | bass | middle | hats | voice lost | consonants kept | breaths kept | distortion (SDR) | speed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Demucs htdemucs (rated 1 of 5 four times) | -21.9 | -17.7 | -52 | -35 | -36 | -22.6 | -37 | -16.4 | -1.6 | -12.3 | 11.9 | 7x real time, chip |
| Demucs htdemucs_ft | -22.2 | -17.6 | -65 | -36 | -38 | -22.8 | -37 | -16.7 | -1.6 | -11.6 | 12.1 | 9x, chip |
| BS-RoFormer `bs1296` (the one the listener heard) | -28.8 | -26.5 | -96 | -76 | -52 | -30.0 | -39 | -20.2 | -1.9 | -5.0 | 17.2 | 0.3x processor, 0.36x chip |
| Mel-Band RoFormer `kimbl`, PyTorch | -29.3 | -25.6 | -99 | silence | -47 | -29.9 | -40 | -19.8 | -1.6 | -6.3 | 17.0 | 0.7x processor, 1.0x chip shared, 2.3x chip free |
| **`kimbl` through MLX, overlap 2 (in use)** | **-29.9** | -26.2 | -95 | -97 | -48 | -31.1 | -41 | -19.6 | -1.6 | -6.0 | 16.8 | 2.4x in the test, 1.1x shared with training, 3.4x free |
| `kimbl` MLX, overlap 4 / overlap 8 | -29.9 / -29.9 | -26.2 / -26.1 | -95 | -98 | -48 | -31 | -40 | -19.6 / -19.5 | -1.6 | -6.1 / -5.2 | 16.8 / 16.6 | no gain: the run stays at 2 |
| both RoFormers, keeping what they agree on | -29.6 | -26.9 | -100 | silence | -51 | -30.8 | -41 | -19.6 | -2.0 | -9.3 | 17.1 | 0.2x |

Reading: the RoFormers leave 7 dB less band under the voice than Demucs and, between phrases, nothing (Demucs: -35 dB, the "background song" the listener heard). The two RoFormers are within half a dB of each other; `kimbl` is three times as fast on the chip. MLX gives the same stems as PyTorch within the test's noise (the two differ from each other 26 to 34 dB under the voice) at 2.4 times the speed. Tone against the true voice: level while singing within 0.25 dB, above 6 kHz about 1.5 dB low, for all three families.

Tried and not used: one pass of the separator instead of two overlapping (same numbers, but the joins every 8 s are unblended: loudest difference 22 dB under the voice at a join); my own cross-faded chunks (0.4 to 3 dB worse, cause not found).

Limits of this measurement: (1) it cannot read below about -30 dB: chance alone reads -28, so "-29" means "at or under the floor". (2) The bands are this studio's renders, not dense commercial masters, and the mix is a plain sum. 14 real truth pairs (MUSDB18-HQ voice and mix) are on disk from the collector and not yet used. (3) In the first 18 mixes the dry voices sit at +6 and -6 dB and the wet ones at 0 and -12; the other 18 swap that and were only run through Demucs.

Other models on disk, not compared: `kim`, `revive2`, `mdx23c`, `deecho`, `dereverb`.

## The checker (needs no truth)

`python3 tools/corpus.py check STEM [--mix FILE]`, class `Looker`. Built once per sung stretch from the stem and the rest (track minus stem):

- `leak`: where the voice is absent (between phrases, under its pitch, between its harmonics) the stem is compared wave for wave with the rest; what moves in step with it is band. The gain found there is applied to the whole 3 s block per frequency band. `leak_floor`: the same against the rest shifted in time (what chance gives). `leak_gap`: the same between phrases only. `rest_level`: the band's level against the voice.
- `sub`: sound below the sung note. `low_gap`: under 300 Hz between phrases. `between`: between the voice's harmonics. `tail`: ring after a phrase. `flat`, `jumps`: pitch held machine-still, notes changed without a slide (vocoder, hard tuning, synth lead): bars 0.45 and 0.8, not checked against a truth.
- **Calibration on the truth test** (54 stems of three separators and 18 true voices; "dirty" = more band than -27 dB by the truth): `leak` follows the truth with correlation 0.68 and reads 14 dB lower (middle half 11 to 18); true voices read -90 (worst -49). With the band bars above, **0 of 23 dirty stems passed** (the worst stem that passed was truly at -28.5 dB) and 17 of 31 clean stems were refused (they go to `wet`, nothing is lost). Passing by separator: Demucs 0 of 18, `bs1296` 7, `kimbl` 7. The ring bar: 1 of 27 separated wet voices passed as dry; 11 of 27 separated dry ones were refused. The whole dry gate: 14 of 54 stems pass, none wrongly. `python3 tools/corpus.py truth calibrate`.
- The `wet` bar (`leak` -24, `sub` -15) is set by the listener's ear: the stem they called "pretty good" reads -28; on real records `leak` reads higher than on the truth test because the voice's own reverb is split between stem and rest.
- No words heard by speech-to-text (a wordless voice, a chopped sample, a synth lead), more than 5.5 words a second (speech-to-text made words up), hardly any sung pitch once the band is gone: dropped, reason recorded.

## Production on the voice: echo, repeats, fades (the listener: "just straight up the voice, and we can add repeats and effects on it anyway")

- **Echo removal by a model**: `bs1296+dereverb` was heard and rejected by the listener ("took away voice ... thinner, and it's choppy"). The rule for any echo pass: on the truth test's dry voices it must return the voice within 1 dB with the same share of sung pitch (`python3 tools/corpus.py truth echo dereverb deecho dereverb~50`), or it is not used. **Not yet run** for the other models. Until then echo is handled by measuring it (room numbers), not by removing it.
- **Delay repeats by rule (`echoes`): FAILED, off.** `python3 tools/corpus.py truth rules` on 36 voices: on dry voices it called 3.5 s a minute a copy (7% of true singing) and flagged 23 of 23 plain dry phrases as "repeats run into the next words"; on voices with a known delay it found 11 s a minute, put 59% of that at the true delay time (28% after separation), and took the sound between phrases down by 16 dB (11 dB after separation). Cause: a held, fading note is its own copy at any delay, and the search may shift each delay by 4.5 ms either way, which always finds a multiple of the note's period. `ECHO_ON` (env `CORPUS_ECHO=1`) switches it back on for work on it. A rebuilt finder must tell a copy from a held note (a copy starts after a dip and matches at one delay only) and pass: under 0.5 s a minute on dry voices, 80% at the true delay.
- **Looped phrases** (`same_line`): the same sample has the same pitch curve; the two cleanest copies stay, the rest are marked `repeat` and not exported. Not yet counted on the run (the first pass takes one stretch per track, so few loops show).
- **Fades and filters** (`produced`), checked on made-up fades and filters on dry voices: a fade of 24 dB over a phrase: 6 of 9 caught, 0 of 23 plain phrases wrongly; top cut at 1.2 kHz: 23 of 23, 0 wrongly; a filter opening over a phrase: 9 of 9, but 4 of 23 plain phrases wrongly called "a filter is moving"; low end cut at 900 Hz: 1 of 23 (that rule does not work). All of these only move a clip from `dry` to `wet`, so at 0% dry they have moved nothing so far.

## The aligner (`tools/align.py`)

What it is: a small network (convolutions, a two-way GRU) that names the sound in every 11.6 ms of singing (39 English sounds, silence, breath) from the same mel picture the own model uses, and a best-path search that lays the words' sounds (CMU dictionary, `tools/phones.py`) onto that, with optional gaps between words, each word held within 0.7 s of where speech-to-text heard it. It may pick another vowel than the dictionary's when the singer clearly sang one (at a price), and drop a final stop; what it heard differently is kept in `heard` (so an accent is not labelled away). Words come from speech-to-text (faster-whisper small on the processor; Whisper large-v3-turbo through MLX is ready as `CORPUS_STT=mlx`).

Trained on GTSinger's three English singers (4,160 clips, 11.2 hours; every 25th clip and the truth test's clips held out) with what a record adds mixed in: another tone, a noise floor, a second voice underneath, a room.

Its bar (`BAR` in `align.py`): on twelve singers it never heard (NUS-48E, sounds timed by hand) the middle error at most 20 ms and 90% of boundaries within 100 ms; on voices pulled out of a band by `kimbl` (truth test) the middle error at most 40 ms.

| checkpoint | held-out clips of its own three singers | twelve new singers (NUS-48E) | truth voices with reverb and delay | pulled out of a band by `kimbl` | passes |
| --- | --- | --- | --- | --- | --- |
| step 1,000 (01:09) | 20.8 ms middle, 90% within 296 ms | 15.9 ms, 185 ms | 23.4 ms, 320 ms | 63.4 ms, 742 ms | no |

(The test gives the true order of sounds and no word times; on real clips each word is held near where speech-to-text heard it, which bounds the large errors.) Later checkpoints: see `research/voice/LOG.md` and `models/corpus/align-state.json` (the one in use).

What it cannot do: chopped or re-pitched vocals, vocoders, stacked harmonies, words speech-to-text gets wrong, any language but English (Spanish and others are staged with their words and wait: `labels: "waiting: ..."`). Not yet done: the comparison with charsiu and with even spacing of the sounds; a run that leaves one singer out entirely (`--hold EN-Alto-2`).

## The pipeline, step by step

`scan` (new or changed files by path, size, modified time; second copies of a track and files under a minute left out) -> `rank` (RMVPE on the 16 kHz mix says where a voice sings; about 10 times faster than real time) -> `take` in two stages: **a**, on the chip: the chosen stretches through the chain, saved as `voice-NNN-kimbl.flac`; **b**, on the processor: pitch, speech-to-text, phrases of 3 to 12 s (long unbroken lines are cut between words), checker, production rules, room numbers, voiceprint, labels -> `cNNN.wav`, `cNNN.json`, `cNNN.emb.npy` -> looped lines marked, voices grouped (`who`) -> at every hand-over: `relabel` (labels for clips staged before the aligner existed), `steer_lines` (`TEMPORARY/steer/labels/SRC.jsonl`), `export` to `TEMPORARY/own/data/house/SINGER/` in the data contract.

- `redo KEY`: listen to a track's saved voices again with today's rules. `regrade`: tiers again from stored measurements after `GATE` moved. To have every visited track listened to again (done once, at 01:31, after the repeat finder was switched off): put each record's `regions_done` into `stems` and start the listeners.
- The first look, measured on the truth mixes: voice 6 dB over the band or equal: 81 to 84% of sung frames heard; 6 dB under: 88% of sung time inside the chosen stretches; 12 dB under: missed. Instrumentals: 25% of their time is wrongly taken for singing (synth leads); the stem then has no words or no pitch and is dropped. "Low voices first" also brings bass-led tracks without a singer to the front: about a quarter of the first 13 tracks gave nothing.
- Speech-to-text guesses the language of singing badly, so unless it is 85% sure of another language (and English under 5%) the words are heard as English; a language the web source states is believed.
- Musical context from the full track before separation (`grid`, `key_of`): one tempo and one start fitted to every kick, a steadiness check, bar start from where the big changes fall, key by Krumhansl. On the studio's own renders: house 130 and dubstep 140 within 0.003 BPM and 0.5 ms; techno with an off-beat bass and the half-time melodic starter wrong, and flagged (`tempo_sure: low`). Only `high` should be trusted.
- Steering labels, one line per clip: `id`, `source`, `at`, `seconds`, `tier`, `repeat`, `bpm`, `first_bar`, `tempo_sure`, `bar_sure`, `grid_from`, `key`, `words` (the words heard, in order), `labels_ok`, `syllables` (`[vowel start s, end s, sounds before the vowel, midi, index into words]`), `beat` (per syllable: where in the bar its vowel starts, in beats), `grid_ms` (per syllable: ms from the nearest sixteenth, minus = early).

Where the time goes per library track (01:28): separation 22 to 33 s (chip shared); read 0.5 s, beat grid and key 2 s; then in a listener: words 25 s, pitch 6.5 s, echo and filters 2 s, checks 2 s, clips 0.6 s.

Not kept, of 36 minutes of singing taken (01:28): 7.3 min between phrases or phrases too short to cut, 3.9 min band too loud (`leak` over -24), 1.4 min speech-to-text made words up, 1.3 min no words in the phrase, 1.2 min notes changing without a slide.

## Who sings (labels for diversity)

- `voiceprint` (CAM++, the same model and front end as the own model). Fit on 34 known voices (17 women, 17 men, 625 clips): woman or man right for 97% of the 32 voices it is sure of (unsure on 2), 99% per clip. Same-singer bar 0.51 (likeness 0.67 inside one voice, 0.33 between voices; 13% of same-voice pairs fall under it, 16% of different-voice pairs over it). `python3 tools/corpus.py voices`.
- Per track, clips are grouped by voice (`H-KEY`, `H-KEY-2`); across tracks, a voice with three or more clips is merged into an earlier singer when their centres are closer than the bar plus 0.1 (`data-record/singers.json`). Web files of one artist share one id (`H-w` plus a code of the artist's name; no names in records or ids).
- `sex`: the source's word when it has one (`sex_from: "source"`), else the voiceprint when clear (`"voiceprint"`), else left out. `lang` with `lang_sure`. `accent`: only what a source states; `accent_hint` is the collector's hint and is kept apart. Nothing is guessed from the sound.
- Counts by sex, language and accent: to go into `research/voice/DATA.md` at the first hand-over.

## Sources (counts only, no titles)

- `~/Music` (all subfolders except this studio's renders): 913 audio files; 580 tracks to process, 43.4 hours; 280 second copies, 50 under a minute, 1 DJ mix over 20 minutes, 2 of the studio's own takes left out. First look so far (108 tracks): 8 have no singing; about a third of the running time is in sung stretches.
- Elsewhere under the home folder: one folder with 10 music files (listed in `data-record/other-folders.json`, not touched; to be confirmed by the listener).
- Web (`data-record/queue.jsonl`, written by the collector, 3,709 lines at 01:36): this job's are 279 ccMixter acapellas (12 h; 105 by men, 91 by women, 13 in Spanish, French, Italian or Chinese), 150 MUSDB18-HQ voices (9.8 h), sample-pack vocals of 3 s or more (347 files, 0.5 h, nearly all women), 428 Jamendo tracks (28 h). Not this job's: GTSinger (481), M4Singer (630), NUS-48E (48), L2-ARCTIC speech (301): they come with their own sound timings and belong to the own model's readers; the 14 MUSDB mixes are truth pairs.
- Drop folder `acapellas/`: empty.

## Limits on this machine

One process uses the chip for separation (the MLX helper, about 1 GB); listeners and the first look are processor jobs of 3 threads each at low priority; `wait_for_memory` holds a separation while free memory is under 30%. The first-look job can be paused (`kill -STOP`, `kill -CONT`) when the processor is short; it was, from 01:35, to let the aligner train.

## Files

- `tools/corpus.py`, `tools/align.py`. Environments: `models/corpus/.venv` (audio-separator, demucs, torch, faster-whisper), `models/mlx/.venv` (mlx, mlx-audio-separator, mlx-whisper; installed by the coordinator; used through helper processes `corpus.py mlxworker` and `align.py mlxhear`). Nothing was added to the shared `.venv`.
- `models/corpus/`: `sep/` separation models, `align.pt` the aligner in use with `align-state.json`, `align-new.pt` the newest from training, `align-cand.pt` the copy under test, `align-test.json`, `voices.json` (sex line and same-singer bar), `whisper-turbo-mlx/`, `charsiu/`.
- `TEMPORARY/corpus/`: `truth/` (the truth test: voices, mixes, stems per chain, `rules.json`, `checks.json`), `library/KEY/`, `web/KEY/`, `tmp/`.
- `data-record/`: `library.jsonl`, `corpus-web.jsonl`, `singers.json`, `corpus-state.json`, `corpus-confirmed.json`, logs `corpus*.out`, locks `corpus*.lock`, `STOP-corpus`.

## For the other agents

- **Own-model agent**: the room numbers and label marks above are in every exported sidecar; `tier` is `wet` for every clip so far. `sex` is filled from the voiceprint when the source is silent (`sex_from` says which): treat `"voiceprint"` as 97% right, not as stated. Clips labelled by an aligner under its bar carry `labels_ok: false`; when a better aligner is adopted they can be labelled again, but their feature files are yours, so I will not delete them: say when (or delete `feat/H-*` yourself and I re-export). Sets with their own timings in the web queue (M4Singer, L2-ARCTIC, the extra GTSinger) are left to your readers.
- **Steering agent** (your request of 01:27): `key` and `words` are on every line from the first hand-over; each syllable carries the index of its word as a fifth item; `grid_ms` is one number per syllable (ms from the nearest sixteenth, minus = early) and `beat` is new (per syllable, position in the bar in beats).
- **Collector**: `who`, `sex`, `language` and `accent_hint` are used as stated. Nothing in `TEMPORARY/web/` is changed or deleted by this job.
