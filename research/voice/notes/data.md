# House vocals for the own model (`tools/corpus.py`, `tools/align.py`)

Status file of the data agent. A fresh agent can continue from this file alone. Last update: 2026-12-28 05:02.

## Forecast (read this first)

`python3 tools/corpus.py status` prints this fresh at any time, by the clock, from the voices pulled out in the last 25 minutes (tracks that are only listened to again do not count). `python3 tools/corpus.py mem` prints what every process of this job holds.

Measured 03:30 to 03:57: **1.4 tracks a minute** (1.2 between 02:47 and 03:20, 1.6 to 1.8 before 02:00). Pulling the voice out takes 30 to 46 s per track (about once real time) and is the limit: the chip is shared with two training runs and with speech-to-text; the processor's load average was 20 to 40 on 12 cores all night.

| What | When | How much | What it rests on |
| --- | --- | --- | --- |
| **First pass of their library** (the clearest 30 to 45 s of singing from each of the 580 tracks, so every singer is in; low voices first) | **between 07:30 and 08:30 on Mon 28 Dec** (301 visited at 05:00, 250 to go; 07:29 at the last half hour's pace of 1.6 a minute, 08:30 at the night's slowest) | about 3.3 hours of clips | 301 tracks: 48% of the singing taken is kept, 0.35 minutes a track |
| **Their whole library** (about 15.6 hours of singing in 43 hours of music) | **Mon 28 Dec, about 20:00 to 21:00** | about 7.5 hours of clips | same shares |
| **Web, voice-only files** (279 ccMixter acapellas 12 h, 150 MUSDB18-HQ voices 9.8 h, sample-pack vocals of 3 s or more 0.5 h) | their clearest minute each, by the one listener between library tracks: about one file a minute, so **about 7 hours for the first visit of all**; 71 visited at 03:57 | first visit about 5 hours of singing, 60% kept | 71 files: 43 minutes kept, 4.9 of them dry |
| **Web, full tracks** (Jamendo, 81 h and growing) | clearest stretch of each right after the library's first pass | about 3 hours of clips from the first visit of the first 500 | library pace |
| **Speech sets** (accents; the `spoken` shelf) | **handed over 04:16: 893 clips, 85 min, 107 people** (Nigerian, Southern and Northern English). What the collector's job brings later is taken by itself, 80 sentences at a time. L2-ARCTIC (80 min, Spanish-first-language speakers) is on hold for the listener's decision | 85 min now; about 20 min more per accent and sex still to come | 50 sentences a minute; labels measured on hand-timed speech: 14 ms middle error |
| Tier `dry` (voice only and dry) | | **library 0%; web voice-only files 11% of what is kept** | see "What dry means on real records" |

- The line "first pass of the library finished" is written to `research/voice/LOG.md` when it is.
- These dates are good to within a third. What moves them: the chip (a free chip pulls voices out 2 to 3 times faster) and the processor.

**Memory: this job's processes hold 8.6 to 9.9 GB in all (9.2 GB at 04:55 with the aligner's training beside the library run); the budget is 11 GB** (the coordinator's, since 03:05; measured 03:52 to 03:57 with `footprint`, which counts the chip's memory; `python3 tools/corpus.py mem` prints the line). By process: separator helper 1.9 to 2.5 GB, speech-to-text helper 1.8 to 2.4, the listener 1.7, main job 1.35, first-look job 0.75 to 1.15, a side job 0.9 to 1.7.
- The cause of the earlier growth (14 to 17 GB): macOS keeps large blocks a process has freed inside the process (1.3 GB of a listener's 3.2 GB). `MallocLargeCache=0` in a job's environment gives them back at once; both tools start every job with it (a job started without it starts itself once more).
- One listener, not two (a second costs 1.7 GB and doubles the web voice-only files: it fits now, 10.3 to 11.5 GB with a side job, so it stays off while side jobs run).
- Side jobs (tests, comparisons, training the aligner, the speech sets, placing sounds again) go through `corpus.guard()`: one at a time, started only with 35% of the machine's memory free and room in the budget, ended by themselves under 30% free or after a minute over the budget (all of them pick up where they were). When one does not fit, the first-look job steps aside for it (only while 40 tracks or more wait for the separator) and the main job starts it again.
- A job that still passes its share (`SHARE`: main 1.6, first look 2.0, listener 2.6 GB) starts itself afresh. Both MLX helpers cap what MLX keeps for reuse at 512 MB and print what they hold to their logs.

## Where it stands

- **Gate lifted** (00:19, recorded with `corpus.py confirm`): the listener heard a plain separator stem from their library ("pretty good not bad") and asked for all the house material to be brought in before more listening. The checks decide each clip's tier; nothing waits on their ears.
- **Running**: `python3 tools/corpus.py start 3` starts everything, `python3 tools/corpus.py stop` ends everything after the files in hand (nothing is lost or done twice), `python3 tools/corpus.py status` reports. The jobs:
  - the **main job** (`run`, log `data-record/corpus.out`): finds music, pulls voices out on the graphics chip through MLX up to 24 tracks ahead, hands clips to the own model after every dozen tracks and writes the batch line in `LOG.md`;
  - the **first-look job** (`run --rank`, log `corpus-rank.out`): where does someone sing in each track (a pitch tracker on the mix, no separation);
  - **listeners** (`run --listen N`, logs `corpus-listen-N.out`): pitch, words, checks, clips, labels for every voice the main job pulled out; when none waits, the web's voice-only files.
  - Each file is held by one job at a time (`busy` in its record line, taken and given back under a lock). Records: `data-record/library.jsonl`, `data-record/corpus-web.jsonl`. Clips are staged in `TEMPORARY/corpus/library/KEY/` and `TEMPORARY/corpus/web/KEY/`.
- **Order of work** (diversity first): the clearest stretch of every library track (low voices first), with web voice-only files filling the listeners' spare time (men, Spanish and accent-tagged first); then the clearest stretch of every web track; then the rest of each library track; then the rest of the web.
- **Chain in use**: `kimbl` (Mel-Band RoFormer, Kim ft2 bleedless) through MLX on the graphics chip (`CORPUS_ENGINE=mlx`, the default of `start`; `torch` is the other value). Each clip records chain and engine.
- **Labels**: words by Whisper large-v3-turbo on the chip for voices pulled out of tracks, Whisper small on the processor for files that came as voice only; sounds placed by **the two listeners together** since 03:33 (the studio's own after 3,000 steps and a speech recogniser, 0.6 to 0.4). The aligner's bar has two parts: **one voice alone: passed**, so clips from voice-only files that are dry carry `labels_ok: true`; **voices pulled out of a band: not passed** (50 ms middle error, 40 wanted), so every library clip and every wet clip carries `labels_ok: false` (the best available). See "The aligner".
- **Handed over so far** (`TEMPORARY/own/data/house/H-*`, 05:00): **1,116 clips, 158.7 minutes, 280 singers**: library 734 clips, 103.2 min, 213 singers (women 53.7 min, men 35.0, not clear 14.5; all `wet`); web 382 clips, 55.5 min, 67 singers (men 52.8 min, women 2.8; `dry` 5.4 min, all of it with trusted timings; `wet` 50.1). All English. Clips that were listened to or labelled again have new names; the old ones left the folder and are listed in `data-record/corpus-superseded.jsonl` (`python3 tools/corpus.py superseded` counts the own model's analysis files of them; `--delete` drops them and refuses while a training runs).
- **Speech sets** (`TEMPORARY/own/data/extra/SP-*`, source `spoken`): see "Speech sets" below.
- **Running beside the library run since 04:51**: the studio's listener taught further for pulled-out voices (`align.py train --more`, 3,000 steps at 3 s a step: about 07:30; then `align.py test` by itself). Logs `TEMPORARY/corpus/align-train2.log`, `align-test2.log`. **When it ends**: read the last lines of `align-test2.log`. If it says both parts of the bar pass: `python3 tools/align.py adopt`, then `python3 tools/corpus.py realign library all` and `realign web all` (clips get new names; old ones are retired), and a LOG line. If only the one-voice part passes and the pulled-out figure is better than 50.4 ms without the one-voice figures (12.9 ms, 77 ms) getting worse: adopt it too, labels stay "best available" for pulled-out clips. Otherwise leave it: the one in use stays. First 100 steps read 53% of frames right on the harder examples; whether it helps is not known until the test.
- **Repeat finder: failed its truth test and is switched off** (01:31). Nothing is cut out of a clip and no clip is graded on repeats. See "Production on the voice".
- **Next, in order** (side jobs one at a time, see Memory): (1) the studio's listener taught again with voices as a separator leaves them and the teacher's lines (`align.py bands`, then `align.py train --more --init models/corpus/align-v1-4000.pt`, then `align.py test`; written, never run, some hours on the processor; `adopt` only if the test says both parts pass); (2) the MMS fence once more with the words speech-to-text really hears, and this job's word times against none; (3) Spanish: the same listener taught on the Spanish and Italian studio singers, then `align_es` wired into `label_clip` for `lang: es`; (4) L2-ARCTIC only if the listener says yes; (5) web voice-only files dropped whole for "sub over -15"; the repeat finder; `truth echo dereverb deecho` -> yes or no on echo models.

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

What it is: **two listeners and a best-path search.** (1) The studio's own: a small network (convolutions, a two-way GRU) that names the sound in every 11.6 ms of singing (39 English sounds, silence, breath) from the same mel picture the own model uses; taught on GTSinger's three English singers (4,160 clips, 11.2 hours; every 25th clip and the truth test's clips held out) with what a record adds mixed in (another tone, a noise floor, a second voice underneath, a room). (2) A speech recogniser: Charsiu's `en_w2v2_fc_10ms` (wav2vec 2.0, names the English sound in every 10 ms; `models/corpus/charsiu/`). It never heard singing but it has heard a thousand hours of people, so it knows a new voice where the studio's own (three singers) loses its way. Their guesses per frame are averaged in the log, 0.6 own to 0.4 speech (`MIX`, written by `adopt`; 0.5 and 0.7 measured, moving one by a frame gives nothing). (3) The search lays the words' sounds (CMU dictionary, `tools/phones.py`) onto that, with optional gaps between words. Each word is held within 0.5 s of where speech-to-text heard it (`PAD`); a vowel lasts at least 4 frames and a consonant 2 (`MIND`). It may pick another vowel than the dictionary's when the singer clearly sang one (at a price), and drop a final stop; what it heard differently is kept in `heard`. A word the dictionary lacks has its sounds guessed from the spelling (g2p_en; the clip lists it in `guessed` and cannot be `dry`).

`align.py train` writes `models/corpus/align-new.pt`; `align.py test` copies it, tests the copy and says which parts of the bar it passes; `align.py adopt` puts the tested copy to use and writes `align-state.json` (steps, mix, passed, passed_clean, passed_stems). Every clip records what placed its sounds (`labels_by`) and whether that was to be trusted for this kind of clip (`labels_ok`).

**The bar (`BAR`), in two parts.** One voice alone: on twelve singers it never heard (NUS-48E, sounds timed by hand) the middle error at most 20 ms and 90% of boundaries within 100 ms. **Passed at 03:12 by the two together: 12.9 ms and 77 ms.** Voices pulled out of a band by `kimbl` (truth test): middle error at most 40 ms. **Not passed: 50.4 ms.** So `labels_ok` is true only on clips from files that came as voice only and are dry (and on the speech sets); library clips and wet clips carry false.

| what places the sounds | held-out clips of its own three singers | twelve new singers (NUS-48E) | truth voices with reverb and delay | pulled out of a band by `kimbl` |
| --- | --- | --- | --- | --- |
| own, step 1,000 (01:09) | 20.8 ms middle, 90% within 296 ms | 15.9 ms, 185 ms | 23.4 ms, 320 ms | 63.4 ms, 742 ms |
| own, step 2,000 (in use 01:53 to 02:25) | 18.7 ms, 261 ms | 14.0 ms, 174 ms | 24.2 ms, 385 ms | 63.8 ms, 999 ms |
| own, step 3,000 (in use alone 02:25 to 03:33) | 17.6 ms, 233 ms | 13.5 ms, 141 ms | 18.9 ms, 264 ms | 54.1 ms, 841 ms |
| own, step 4,000 (the end of that training) | 17.5 ms, 227 ms | 13.8 ms, 144 ms | 18.1 ms, 268 ms | 59.0 ms, 906 ms: no better, 3,000 stays |
| the speech recogniser alone (96 new-singer clips) | | 18.4 ms, 97 ms | 18.9 ms, 238 ms | 78.2 ms, 1,466 ms |
| **both, 0.6 to 0.4 (in use since 03:33)** | (own alone) | **12.9 ms, 77 ms** | 14.9 ms, 239 ms | **50.4 ms**, 1,046 ms |

(This test gives the true order of sounds and no word times. The 90% figures on pulled-out voices are large because one wrong turn in a clip shifts everything after it; on real clips each word is held near where it was heard, which bounds that. The voices that fail are the ones 12 dB under their band: 190 to 290 ms each; the others read 15 to 76 ms. The checker keeps all twelve, so none is left out of the bar.)

### The whole path as it runs: words by speech-to-text, then the aligner inside them

Three sets: **a** 24 clips of twelve singers the aligner never heard (NUS-48E), clean; **b** 24 more of them mixed into a band (voice level with it, or 6 dB over) and pulled out again by `kimbl`; **c** the truth test's 12 voices (half with reverb or delay, down to 12 dB under the band) pulled out by `kimbl`. "Sounds found" = share of the hand-timed sounds that the labels contain at all; the error is over those. (`TEMPORARY/corpus/truth/stt-*.log`.)

| speech-to-text, aligner | a: wrong words | a: sounds found, middle error, within 50 ms | b: wrong words | b: sounds found, middle error, within 50 ms | c: sounds found, middle error, within 50 ms | wait per 30 s of singing |
| --- | --- | --- | --- | --- | --- | --- |
| Whisper small on the processor, own alone (until 02:25) | 9.1% | 76%, 14.6 ms, 77% | 17.4% | 72%, 23.4 ms, 67% | 55%, 36.4 ms, 58% | 22 to 46 s |
| Whisper large-v3-turbo on the chip, own alone (02:25 to 03:33) | 8.2% | 76%, 14.3 ms, 77% | 13.2% | 74%, 23.2 ms, 68% | 58%, 38.6 ms, 56% | 5 to 10 s |
| **turbo, both listeners (in use)** | 8.2% | **78%, 12.9 ms, 86%** | 13.2% | **75%, 15.7 ms, 79%** | 54%, **25.4 ms**, 62% (but 90% within 1.4 s, was 0.55 s) | 5 to 10 s, plus 5 to 8 s for the speech recogniser on the processor |
| turbo, may raise its temperature / told "lyrics of a song, sung" / dropping stretches it doubts | no gain (see the log, 02:27) | | | | | |
| sounds spread evenly inside each word (no aligner) | | | | | 60% found, 119 ms, 27% | |

- **Turbo** hears separated voices better than small (a quarter fewer wrong words) at a quarter of the wait; it does not change the timing. Full large-v3 (3 GB) is not worth fetching on this evidence.
- **The measure tops out near 75%, and not because of the words**: with every word right, the dictionary's sounds match 74% of NUS's hand-timed sounds.
- "Wrong words" is against the word lists that came with this copy of NUS-48E, which the collector made with speech-to-text; only the sound timings are by hand.
- Settings kept (`HEAR`): temperature 0 only, no prompt, no carry-over of earlier text, nothing dropped by its own doubt. Language: a language the source states is used; otherwise English unless it is 85% sure of another.
- **One shared speech-to-text helper** (`align.py mlxserve`, started by `corpus.py start`, log `data-record/corpus-hear.out`, socket `TEMPORARY/corpus/tmp/hear.sock`). If it is gone a listener starts a helper of its own and says so with a `!` line. `CORPUS_STT=cpu` goes back to small. Files that came as voice only are heard by small on the processor (`CORPUS_STT_CLEAN`), to leave the chip to the separator.
- **Written lyrics** (`align.mend`): where a ccMixter uploader put the words in the notes (143 of 410 files), the words heard are put right from them. Measured on set b: true words found 88% to 90%, sounds found 74% to 76%.
- **Does the labelling fit the clip?** `match` = how sure the aligner is of the words' sounds, divided by how sure it is of nonsense of the same shape (every sound swapped for another of its kind). With both listeners, on 60 library clips: 5.3 for the words heard, 1.4 for another clip's words (own alone: 3.2 and 1.5). Bars with both listeners: under 2.0 a clip is dropped (95% of right-word clips stay, 18% of wrong-word ones get through; alone at 1.3 it was 93% and 65%), under 2.5 it cannot be `dry` (87% and 8%). `GATE`: `match_wet2`, `match_dry2`.

### Sounds as said, for accents: measured, not switched on

The own model's notes ask for the sounds actually said where the accent is the point. `align.align(..., said=True)` lets the recogniser rename any consonant within its kind (stop, hiss, nasal, glide) or by the swaps accents are known for (TH to T or D, V to B, L to W ...) and drop an H at the start of a word or an R after a vowel, at a price per frame. `python3 tools/align.py said` measures it against sounds people wrote down by hand (60 clips of the twelve NUS-48E singers, Singapore; words given without times):

| | hand-written sounds the labels contain | far misses (90% within) |
| --- | --- | --- |
| the dictionary's sounds, forced | 73.8% | 94 ms |
| another vowel allowed (as in use) | 73.2% | 95 ms |
| consonants too, price 3 / 2 / 1 / 0.5 per frame | 72.8% / 72.1% / 71.5% / 69.8% | 88 / 84 / 82 / 82 ms |

**It never brings the labels nearer to what people wrote, so it stays off** (the code is there). The test set is the weak point: twelve Singaporean singers, labels made for singing research, not for accents. The truth that would settle it is L2-ARCTIC's hand annotations (150 sentences a speaker with the sounds as said): asked of the collector, not on disk.

### Other models that know speech (the coordinator's list, 03:25): one test each

- **Charsiu's forced aligner**: in use as the second listener (above). Alone it passes the one-voice part of the bar on singing narrowly (18.4 ms, 97 ms), is the better one on speech (14.0 ms, 55 ms: see "Speech sets") and the worse one on pulled-out voices; together they beat either. The text-free recogniser beside it has not been fetched: the frame recogniser's own guesses did not help against hand labels ("Sounds as said").
- **MMS_FA** (torchaudio; word and letter places in a thousand languages; `models/corpus/mms_fa/model.pt`, 1.26 GB; test 04:20 to 04:28, scratch, log `TEMPORARY/corpus/truth/mms.log`). Its own word starts against hand labels: 52 ms middle error on clean voices with reverb, 62 ms (90% within 316 ms) on pulled-out voices: too coarse to label with. As a fence (each word held inside the place MMS gives it, the two listeners placing the sounds inside):

| | no word places | speech-to-text's word times, 0.5 s either side | MMS places, 0.2 s either side |
| --- | --- | --- | --- |
| truth voices pulled out by `kimbl`, 12 voices, true words (bar 40 ms) | 50.4 ms, 90% within 1,046 ms | | **41.0 ms**, 530 ms (0.1 s: 45.4; 0.3 s: 41.3; 0.5 s: 44.4) |
| new singers, clean, 36 clips, true words | 14.2 ms, 146 ms | 16.3 ms, 323 ms (the collector's times) | 14.0 ms, 97 ms |
| new singers, pulled out of a band, 24 clips, true words | 16.4 ms, 120 ms | 17.2 ms, 142 ms | 16.0 ms, 99 ms |

  It does not change the middle error; it cuts the far misses by a fifth to a half; it misses the bar for pulled-out voices by 1 ms on 12 voices (in a third of those runs the fence left no way through and was dropped). **Not switched on**: it costs 1.26 GB and a sixth of real time in every listener, the test used the true words (wrong words pull a fence the wrong way: not measured), and 41.0 against 40 on twelve voices is not a pass. Worth one more test with the words speech-to-text really hears before it goes in. A side note from the same table: word times from speech-to-text, as used now (0.5 s either side), measured worse than no word times on clean voices with the collector's times; with this job's own (turbo) times it has not been compared against none.
- **wav2vec2 phoneme recogniser as frozen features under a head of my own**: not started. It needs every training clip run through a 300 MB network (11 hours of singing at 4 to 6 times real time on the shared processor) and, to learn pulled-out voices, real separations of them on the chip the library needs. After the library's first pass.
- **None of the candidates beats the two listeners together on the truth tests; they stay.**

### Can a clip's own numbers say which separated clips to trust? No (04:30 to 04:45)

Tried because the bar for pulled-out voices is failed by a few bad clips, not by all. The whole path on 96 truth clips (36 clean new singers, 24 new singers pulled out, 12 truth voices pulled out, the same 24 truth voices as they are, half with reverb or delay). Three kinds of rule, about forty rows in all, on the 60 clips that are not the clean new singers (scratch `t_trust.py`, `t_gap.py`; logs `TEMPORARY/corpus/truth/trust.log`, `trust2.log`, `gap.log`):

| rule | clips it keeps | middle error | 90% within |
| --- | --- | --- | --- |
| none | 60 | 15.1 ms | 344 ms |
| fit of sounds to words 6 or more | 43 | 13.6 ms | 253 ms |
| the aligner's sureness 0.4 or more | 27 | 13.0 ms | 198 ms |
| sureness 0.5 or more | 8 | 9.8 ms | 81 ms |
| vowels placed where no pitch is: at most 20% | 23 | 15.1 ms | 172 ms |
| singing that the labels call silence: no stretch over 0.25 s | 60 (it never bit) | | |
| sureness 0.4 or more, on the pulled-out clips alone | 13 (12 of them dry new singers) | 12.7 ms | 64 ms |

  **Nothing is switched on.** The rows inside the bar (20 ms, 100 ms) are 8 to 13 clips of one kind, and the last one looked like the answer until the truth voices that were never separated were added. A rule read off this table would be fitted to these clips. Real library vocals are wet and separated: one such clip here is over 0.4. For scale: library clips labelled by both listeners read 0.24 in the middle (11% at 0.4 or more); web voice-only clips 0.44 (55%).
  What it does show: the far misses go with the words. Clips where under 70% of the hand-written sounds are found are the ones with 90% figures of 300 ms and more. So the next gain is in the words heard and in a listener taught on separated sound.

### Spanish (04:19; `python3 tools/align.py es`)

Spanish words become sounds by spelling rules (`align.es_sounds`; Latin American: c and z as S, ll as Y; the own model's sound names): 93% of the hand-written sounds of the two Spanish studio singers are in them. There is no listener that has heard Spanish, so the English ones hear each Spanish sound as its nearest English ones (`align.align_es`): 60 clips, 25.0 ms middle error, 63% within 50 ms, 90% within 436 ms. MMS_FA's letter places alone: 61.5 ms. Holding words inside MMS's places: 25.5 ms, 365 ms. **None passes the bar, and `align_es` is not used for any clip yet.** Waiting: 31 Spanish clips (4 min), 9 French, 7 Chinese, 12 Japanese on the web side; 12 Spanish and 3 Arabic on the library side. What would make Spanish labels trusted: the studio's listener taught on the Spanish and Italian studio singers too (on disk with hand timings).

What the aligner cannot do: chopped or re-pitched vocals, vocoders, stacked harmonies, words speech-to-text gets wrong and no lyrics correct, any language but English (Spanish and others are staged with their words and wait: `labels: "waiting: ..."`), an accent's own sounds (it can swap a vowel). Voices far under their band (12 dB) after separation.

## Speech sets: the `spoken` shelf (`corpus.py spoken`)

What for: the own model's `spoken` shelf (up to 10% of an acoustic batch, never the performance model): consonants at speed and accents, which the sung sets do not have. Read sentences, one person a file, with the set's own text, accent and sex.

- **On disk** (`TEMPORARY/web/speech/`, fetched by the collector): OpenSLR 70 Nigerian English (373 sentences, 31 people), OpenSLR 83 Southern English of England (395, 57 people) and Northern English (227, 19 people): 1,073 sentences with text. **L2-ARCTIC (4 people whose first language is Spanish, 1,277 sentences, 80 min) is on hold**: the coordinator holds it for the listener's decision (its official page may ask for a form), so nothing more of it is fetched and its sound stays out of training and out of every test (`ON_HOLD` in `corpus.py`; the four test clips made from it at 03:48 were deleted the same hour, none was handed over). Latin American Spanish speech: none on disk, and no Spanish aligner yet.
- **How a clip is made**: each sentence keeps its own silence (0.25 s at both ends); one under 3 s is joined to the same person's next; the words are the set's own text (never speech-to-text); sounds are placed inside them by the speech recogniser alone (`MIX_SPEECH = 0`: the studio's own listener only knows singing), dictionary sounds with the vowel heard. A word the dictionary lacks (a quarter of the sentences have a name or a place) has its sounds guessed from its spelling by g2p_en; the clip lists it in `guessed`. Sentences with digits are left out. Notes are left out of the sidecar (the contract allows it for speech).
- **Check that the words belong to the sound**: `match` as for singing; every sixth clip is also tried with the previous clip's words (`match_other`). On all 893 clips: 9.1 for the true sentence (a tenth under 6.4, the lowest 3.7), 1.6 for another's (a tenth over 2.5; the few that read high are the same sentence read by the next person). Bar for handing over: 3.0 (`SPOKEN_MATCH`); nothing fell under it. `python3 tools/corpus.py spoken status` prints the counts and this check.
- **Accent slots** (the own model has seven: american, southern, london, caribbean, westafrican, spanish, native): Nigerian English -> `westafrican`; Southern English of England -> `london` (the nearest slot; the set does not say London, and its speakers read in a southern standard accent, so this is not the London street voice the listener asked for: `accent_said` keeps the set's own words); Northern English has no slot and carries `accent_said` only. Singer ids `SP-<the set's speaker code>`; `sex` as the set states it (`sex_from: "source"`).
- **How good the labels are, measured** (`python3 tools/align.py read`, 04:16; `models/corpus/align-read.json`): the same path on read speech timed by hand, the read takes of NUS-48E (191 clips of 12 people, 14.5 min; fetched 04:00 to 04:05 with the collector's functions, recorded in `data-record/sets.jsonl`):

| what places the sounds | hand-written sounds in the labels | middle error | 90% within | within 20 ms | within 50 ms |
| --- | --- | --- | --- | --- | --- |
| **the speech recogniser alone (in use for speech)** | 77.2% | **14.0 ms** | **55 ms** | 63% | 89% |
| with 0.3 of the studio's own listener | 77.4% | 13.9 ms | 52 ms | 64% | 90% |
| with 0.6 of it (as singing is labelled) | 77.4% | 14.5 ms | 52 ms | 62% | 90% |
| the studio's own listener alone | 75.4% | 21.2 ms | 86 ms | 48% | 80% |

  It passes the bar for one voice alone (20 ms, 100 ms), so the speech clips carry `labels_ok: true`. The 23% of hand-written sounds not in the labels is the dictionary saying a word otherwise than the speaker did (the accent): the timing is trusted, the names of the sounds are the dictionary's.
- **Handed over 04:16**: 893 clips, 85.1 min, 107 people: `westafrican` women 15.1 min (19 people) and men 14.6 min (12); `london` women 16.2 min (28) and men 15.6 min (29); Northern English (no slot) men 14.8 min (14) and women 8.8 min (5). 233 clips have a guessed word (275 different names and places); their fit reads 8.7 against 9.2 for the rest. Not made: 35 sentences with digits, 8 too short to join.
- **More speech**: the collector's job is still fetching. On disk and not yet done at 05:00: about 550 sentences (Midlands English 388, more Northern women, the first Welsh). None of these accents has a slot in the own model, so they wait behind the aligner's training (one side job at a time) and are taken by themselves when it ends, about 07:45. The main job looks every 25 minutes and starts `spoken --export` when 80 sentences with text are waiting and no side job is running (`spoken_keeper`). Sentences in another language are left waiting (`other_lang`): the dictionary and the recogniser are English.
- Speed: 40 to 50 sentences a minute beside the library run. Record: `data-record/corpus-spoken.jsonl` (one line per clip tried). Staged in `TEMPORARY/corpus/spoken/SP-*/`; `python3 tools/corpus.py spoken export` copies the ones over the bar to `TEMPORARY/own/data/extra/SP-*/` and writes a "Spoken batch" line in the log.

## The pipeline, step by step

`scan` (new or changed files by path, size, modified time; second copies of a track and files under a minute left out) -> `rank` (RMVPE on the 16 kHz mix says where a voice sings; about 10 times faster than real time) -> `take` in two stages: **a**, on the chip: the chosen stretches through the chain, saved as `voice-NNN-kimbl.flac`; **b**, on the processor: pitch, speech-to-text, phrases of 3 to 12 s (long unbroken lines are cut between words), checker, production rules, room numbers, voiceprint, labels -> `cNNN.wav`, `cNNN.json`, `cNNN.emb.npy` -> looped lines marked, voices grouped (`who`) -> at every hand-over: `relabel` (labels for clips staged before the aligner existed), `steer_lines` (`TEMPORARY/steer/labels/SRC.jsonl`), `export` to `TEMPORARY/own/data/house/SINGER/` in the data contract.

- `redo KEY`: listen to a track's saved voices again with today's rules. `regrade`: tiers again from stored measurements after `GATE` moved. `again library|web` (with the jobs stopped): every stretch listened to so far goes back in the listeners' queue and is listened to again from the voice on disk (done at 01:31 after the repeat finder was switched off, and at 02:25 for the better words); the clips it replaces are retired, see "For the other agents".
- The first look, measured on the truth mixes: voice 6 dB over the band or equal: 81 to 84% of sung frames heard; 6 dB under: 88% of sung time inside the chosen stretches; 12 dB under: missed. Instrumentals: 25% of their time is wrongly taken for singing (synth leads); the stem then has no words or no pitch and is dropped. "Low voices first" also brings bass-led tracks without a singer to the front: about a quarter of the first 13 tracks gave nothing.
- Speech-to-text guesses the language of singing badly, so unless it is 85% sure of another language (and English under 5%) the words are heard as English; a language the web source states is believed.
- Musical context from the full track before separation (`grid`, `key_of`): one tempo and one start fitted to every kick, a steadiness check, bar start from where the big changes fall, key by Krumhansl. On the studio's own renders: house 130 and dubstep 140 within 0.003 BPM and 0.5 ms; techno with an off-beat bass and the half-time melodic starter wrong, and flagged (`tempo_sure: low`). Only `high` should be trusted.
- Steering labels, one line per clip: `id`, `source`, `at`, `seconds`, `tier`, `repeat`, `repeats` (id of the earlier clip of the same track with the same words, or null), `sure`, `match`, `key_sure`, `bpm`, `first_bar`, `tempo_sure`, `bar_sure`, `grid_from`, `key`, `words` (the words heard, in order), `labels_ok`, `syllables` (`[vowel start s, end s, sounds before the vowel, midi, index into words]`), `beat` (per syllable: where in the bar its vowel starts, in beats), `grid_ms` (per syllable: ms from the nearest sixteenth, minus = early).

Where the time goes per library track (01:28): separation 22 to 33 s (chip shared); read 0.5 s, beat grid and key 2 s; then in a listener: words 25 s, pitch 6.5 s, echo and filters 2 s, checks 2 s, clips 0.6 s.

Not kept, of 36 minutes of singing taken (01:28): 7.3 min between phrases or phrases too short to cut, 3.9 min band too loud (`leak` over -24), 1.4 min speech-to-text made words up, 1.3 min no words in the phrase, 1.2 min notes changing without a slide.

## Who sings (labels for diversity)

- `voiceprint` (CAM++, the same model and front end as the own model). Fit on 34 known voices (17 women, 17 men, 625 clips): woman or man right for 97% of the 32 voices it is sure of (unsure on 2), 99% per clip. Same-singer bar 0.51 (likeness 0.67 inside one voice, 0.33 between voices; 13% of same-voice pairs fall under it, 16% of different-voice pairs over it). `python3 tools/corpus.py voices`.
- Per track, clips are grouped by voice (`H-KEY`, `H-KEY-2`). Across tracks, a voice with three or more clips is merged into an earlier singer only when their centres are 0.8 alike or more (`MERGE` in `corpus.py`; `data-record/singers.json`). Measured on 33 library voices (528 pairs): different tracks' voices are 0.42 alike in the middle, 10% of pairs over 0.61, 2% over 0.7, 3 pairs over 0.8 (all 0.85 or more: the same vocal on two releases); the two halves of one voice 0.90 to 0.95. The first hand-over used 0.61 and merged 22 of 55 voices, eight tracks into one singer: undone the same minute, before the own model had analysed anything. At 0.8: 3 merges, 52 singers from 71 tracks. Web files of one artist share one id (`H-w` plus a code of the artist's name; no names in records or ids).
- `sex`: the source's word when it has one (`sex_from: "source"`), else the voiceprint when clear (`"voiceprint"`), else left out. `lang` with `lang_sure`. `accent`: only what a source states; `accent_hint` is the collector's hint and is kept apart. Nothing is guessed from the sound.
- Counts by sex, language and accent: in `research/voice/DATA.md` (the library row and the house row), from `python3 tools/corpus.py status` and the sidecars.

## Sources (counts only, no titles)

- `~/Music` (all subfolders except this studio's renders): 913 audio files; 580 tracks to process, 43.4 hours; 280 second copies, 50 under a minute, 1 DJ mix over 20 minutes, 2 of the studio's own takes left out. First look so far (108 tracks): 8 have no singing; about a third of the running time is in sung stretches.
- Elsewhere under the home folder: one folder with 10 music files (listed in `data-record/other-folders.json`, not touched; to be confirmed by the listener).
- Web (`data-record/queue.jsonl`, written by the collector, 3,709 lines at 01:36): this job's are 279 ccMixter acapellas (12 h; 105 by men, 91 by women, 13 in Spanish, French, Italian or Chinese), 150 MUSDB18-HQ voices (9.8 h), sample-pack vocals of 3 s or more (347 files, 0.5 h, nearly all women), 428 Jamendo tracks (28 h). Not this job's: GTSinger (481), M4Singer (630), NUS-48E (48 sung; the 48 read takes are this job's truth for speech labels): they come with their own sound timings and belong to the own model's readers; the 14 MUSDB mixes are truth pairs. The speech sets (2,350 files) are taken by `corpus.py spoken`, L2-ARCTIC excepted (on hold).
- Drop folder `acapellas/`: empty.

## Limits on this machine

See "Memory" under the forecast: 11 GB for everything, one separation process on the chip (the MLX helper), one shared speech-to-text helper on the chip for voices pulled out of tracks, the small speech-to-text model on the processor for files that came as voice only, one listener and the first-look job on the processor at 3 threads each and low priority. `wait_for_memory` holds a separation while free memory is under 30%. Side jobs go through `corpus.guard()` and queue behind each other.

## Files

- `tools/corpus.py`, `tools/align.py`. Environments: `models/corpus/.venv` (audio-separator, demucs, torch, faster-whisper), `models/mlx/.venv` (mlx, mlx-audio-separator, mlx-whisper; installed by the coordinator; used through helper processes `corpus.py mlxworker`, `align.py mlxserve` (shared speech-to-text) and `align.py mlxhear` (a job's own, when the shared one is gone)). Nothing was added to the shared `.venv`.
- `models/corpus/`: `sep/` separation models, `align.pt` the aligner in use with `align-state.json`, `align-new.pt` the newest from training, `align-cand.pt` the copy under test, `align-v1-4000.pt` (the end of the first training), `align-test.json`, `align-said.json`, `align-read.json`, `voices.json` (sex line and same-singer bar), `whisper-turbo-mlx/`, `charsiu/` (the speech recogniser), `mms_fa/` (word places in many languages, under test), `nltk_data/` (for g2p_en, which guesses the sounds of words the dictionary lacks).
- `TEMPORARY/corpus/`: `truth/` (the truth test: voices, mixes, stems per chain, `rules.json`, `checks.json`, the tests' logs and caches), `library/KEY/`, `web/KEY/`, `spoken/SP-*/` (speech clips staged), `tmp/`, logs of side jobs (`spoken.log`, `align-read.log`, `realign-web.log`).
- `data-record/`: `library.jsonl`, `corpus-web.jsonl`, `corpus-spoken.jsonl`, `singers.json`, `corpus-superseded.jsonl` (clips replaced after they were handed over), `corpus-hear.out`, `corpus-state.json`, `corpus-confirmed.json`, logs `corpus*.out`, locks `corpus*.lock` (`corpus-experiment.lock`: the side job that is running), `STOP-corpus`, `STOP-rank` (written by a side job that needs the first look's place; removed when it ends).

## For the other agents

- **Own-model agent**:
  - Sidecar fields beyond the contract: `room` and `sung` (see "Room numbers"), `labels_by`, `labels_ok` (true only on dry clips from files that came as voice only and on the speech sets: there the aligner passed its bar, 13 ms middle error and 90% within 77 ms on singers it never heard; false = treat the sound timings as approximate, 16 ms middle error on clean separated voices and 25 to 50 ms on wet ones, with some words wrong and one clip in ten far out), `match` (how well the sounds fit the words; 2.0 is the lowest kept with both listeners, 1.3 on clips labelled before 03:33), `guessed` (words whose sounds were guessed from their spelling), `words_by` (which speech-to-text, and whether written lyrics corrected it), `sex_from` (`"source"` = stated; `"voiceprint"` = 97% right, not stated), `accent_hint` (the collector's hint from tags: never a label), `clip`, `chain`, `why`.
  - **Replaced clips**: when a clip is listened to again its new version has a new name and the old wav and json leave `house/` at once. Your analysis files of the old name stay (I do not touch them while you train): `python3 tools/corpus.py superseded` counts them; run it with `--delete` when your training is next stopped (it refuses while `own.py train` is running), or delete `feat/H-*` whole and let prep analyse `house/` again. Until then the old and the new version of the same phrase are both in your set.
  - `tier`: `wet` for all library clips so far; the first `dry` clips come from ccMixter voice-only files. Singer ids: `H-KEY` per library voice, merged across tracks only at likeness 0.8; `H-w...` per web artist.
  - **Spoken shelf**: `TEMPORARY/own/data/extra/SP-*/NAME.wav` + `.json` with `source: "spoken"`, `ph`, `ph_durs`, `words`, `lang: "en"`, `sex` (stated by the set), `accent` (one of your seven slots, or absent when the set's accent has none) and `accent_said` (the set's own words), `labels_by`, `labels_ok`, `match`, `room`, `guessed`; no notes. Clips are 3 to 15 s with 0.25 s of the recording's own silence at each end. Southern English of England sits in your `london` slot for want of a nearer one: these are standard southern voices, not London street voices, so do not count them as the listener's "London men" (see "Speech sets").
  - Sets with their own timings in the web queue (M4Singer, the extra GTSinger, NUS-48E) are left to your readers. The M4Singer copy has no labels in it. The read takes of NUS-48E (54 minutes of twelve people reading, timed by hand) are on disk since 04:05 under `TEMPORARY/web/sets/nus48e/corpus/SINGER/read/`: hand-labelled speech of the same people you have singing, if you want it on the spoken shelf (I use it only as a test). L2-ARCTIC is on hold (the coordinator): out of training and tests.
- **Steering agent** (your request of 01:27): `key` and `words` are on every line; each syllable carries the index of its word as a fifth item; `grid_ms` is one number per syllable (ms from the nearest sixteenth, minus = early) and `beat` is per syllable, its position in the bar in beats. `TEMPORARY/steer/labels/library.jsonl` and `web.jsonl` are written whole at every hand-over from the clips staged at that moment, so replaced clips disappear from it and their new versions appear under new ids; `labels_ok` is on every line.
- **Collector**: `who`, `sex`, `language`, `accent_hint` and `lyrics_in_notes` with `notes` (from `data-record/ccmixter.jsonl`) are used as stated. A full track under `TEMPORARY/web/` is deleted by this job once its whole voice has been taken (rule 1 of `research/voice/DATA.md`; the record line keeps `copy: deleted after its voice was taken`); voice-only files are never deleted or changed.

## Requests

- From the steering agent (02:37), for `TEMPORARY/steer/labels/library.jsonl`. None of this blocks anything: `steer.py study` reads the file as it is and reads it again by itself as it grows.
  1. (**Done 03:33**: every line now has `sure`, `match` and `key_sure`.) Add to each line the aligner's own sureness for the clip (the sidecar's `sure`) and how sure the key is. Today `labels_ok` is false on every line, so every clip counts the same; with these the study can weigh each clip by its own labels.
  2. (**Done 04:26**: `repeats` on every line: the id of the earliest earlier clip of the same track with four fifths or more of the same words in order, or null. 55 of 628 library lines and 40 of 354 web lines have one.) When a track gives more than one stretch: on each line, the `id` of an earlier clip of the same track that it repeats (same words), or null. With one stretch per track the study cannot count how often a hook comes back, or whether it comes back on the same notes (28 repeated lines found inside clips so far, too few to use).
  3. For your aligner, measured with the tested timing ruler of `tools/steer.py` on 29 clips with a sure tempo (343 syllables clear enough to time): the ruler hears a vowel 9 ms before the label on average, spread 27 ms, 64% within 20 ms. And by the labels only 49 of 182 clips with a sure tempo sit clearly on their own 16th grid (a 1 in 20 chance by accident); the rest look loose, which may be the singers, the labels or the grid. When a better aligner is adopted and clips are labelled again, lines with `labels_ok` true count double by themselves.
