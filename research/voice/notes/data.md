# House vocals for the own model (`tools/corpus.py`, `tools/align.py`)

Status file of the data agent. A fresh agent can continue from this file alone. Last update: 2026-12-28 01:00.

## Forecast (read this first)

`python3 tools/corpus.py status` prints this forecast fresh at any time, from the pace of the last 40 tracks. At 00:58, after 8 library tracks (8.3 minutes of singing taken), with the graphics chip given to this job at 00:54:

| | now | what it rests on |
| --- | --- | --- |
| Tracks with singing | 20 of 22 looked at | the cheap first look (a pitch tracker on the full mix) |
| Share of a track that is singing | 35% | 22 tracks |
| Kept as clips, of the singing taken | 73% | the rest: between phrases, no words heard, too much band |
| Of that, voice-only and dry (tier `dry`) | 0% so far | every clip so far has a delay or reverb on the voice, or band audible under it; see "What dry means on real records" |
| Computing per track on the first pass | 73 s falling toward 45 s | first tracks shared the chip with training; the latest took 42 s |
| Computing per second of singing | 1.7 s (two thirds of it separation) | falls as the chip is free |
| First look | 16 s per track, in a job of its own on the processor | so it does not hold up the main job |

- **First pass of their library** (580 tracks; the clearest 30 s or so of singing from every track, so every singer is in): **done around Mon 28 Dec 11:30** at the pace so far; around 08:30 if the latest pace (42 s a track) holds. The line "first pass of the library finished" is written to `research/voice/LOG.md` when it is.
- **Their whole library** (about 14 hours of singing in 43.4 hours of music): **about 10 hours of clips, done around Tue 29 Dec 00:00**, expected nearly all tier `wet` (pitch, timing, phrasing); the `dry` share is 0 so far and will be small.
- **Web queue as it stands** (849 files for this job: 6.1 hours stated to be voice only, 12.7 hours of full tracks; 481 GTSinger clips are left to the own model, which reads their hand-made labels): first visit right after the library's first pass (about 2 hours for the voice-only files, 3 hours for the clearest stretch of each track), the rest after the library: **about 12 hours in all, done around Tue 29 Dec 12:00**.
- **What would bring the dates forward**: (1) the MLX separator the coordinator is timing (claimed 2.2 to 2.5 times faster): separation is two thirds of the cost, so that alone would cut the whole library to about 13 hours; (2) speech-to-text on the graphics chip between separations; (3) one pass of the separator instead of two (same truth numbers, but joins every 8 s are unblended: open).
- These hours are good to within a third; they tighten with every batch.

## Where it stands

- **Gate lifted** (00:19, recorded with `corpus.py confirm`): the listener heard a plain separator stem from their library ("pretty good not bad") and asked for all the house material to be brought in before more listening. The checks below decide each clip's tier; nothing waits on their ears.
- **Running now**: `corpus.py run` on the graphics chip since 00:56 (log `data-record/corpus.out`, record `data-record/library.jsonl`, clips staged in `TEMPORARY/corpus/library/KEY/`); `corpus.py run --rank`, the cheap first look, beside it on the processor (log `data-record/corpus-rank.out`); and the aligner's training on the processor, not on the chip (`TEMPORARY/corpus/align-train.log`, done about 02:05). Until the aligner is tested and adopted (`align.py test`, `align.py adopt`) clips are staged with `labels: pending` and none is in the own model's folder; the first hand-over after that labels and exports everything staged. Training of the own model is paused until the first pass is done.
- **Start**: `CORPUS_DEVICE=mps nohup python3 tools/corpus.py run >> data-record/corpus.out 2>&1 &` and `nohup python3 tools/corpus.py run --rank >> data-record/corpus-rank.out 2>&1 &`.  **Stop both** (after the track in hand; safe to start again, nothing is done twice): `touch data-record/STOP-corpus`.
- **Order of work** (diversity first): the clearest stretch of singing (about 30 s) of every library track, twelve tracks to a batch, low voices (most likely men) first; then the first visit of the web queue (voice-only files whole, the clearest stretch of each full track; men, Spanish and UK-tagged first); then the rest of each library track; then the rest of the web tracks. Each batch ends with one line in `research/voice/LOG.md`.
- **Chain in use**: `kimbl` (Mel-Band RoFormer, Kim ft2 bleedless) on the graphics chip. It measures the same as `bs1296` (the one the listener heard) on the truth test and runs three times as fast there (1.0 against 0.36 times real time; `bs1296` gains nothing from the chip). Each clip records the chain that made it; `CORPUS_CHAIN=bs1296` switches back.
- **Echo removal by a model**: `bs1296+dereverb` was heard and rejected by the listener ("took away voice ... thinner, and it's choppy"). The rule: an echo pass must return a dry voice within 1 dB and with the same share of sung pitch (`corpus.py truth echo NAME`), or it is not used. Not yet run for the other models; until then echo is handled by selection only (below).
- **Next, in order**: (1) aligner: test, adopt, restart the run so clips flow to the own model; (2) `samples` -> six "acapella check" files in `~/Downloads` (for the retest, no longer a gate); (3) `truth echo dereverb deecho` -> yes or no on echo models; (4) `truth rules` -> how well the repeat, fade and filter rules work, minutes each re-tiers; (5) a way to place Spanish sounds; (6) the one-pass separator question.

## Separator comparison (truth test)

How it is measured: known clean voices (12 GTSinger stretches with hand-aligned sounds, 6 local singers; rests between phrases are true silence) over 12 instrumental sections rendered by this studio from `starters/*.song` (drop, middle and quiet part of each), at voice levels 6 dB over the band, equal, 6 under and 12 under; half the voices with a plate reverb and a tempo delay added (then the wet voice is the truth). Voice and band are both known, so each stem is split by least squares on the spectra into "true voice", "band" and "neither"; the same split against the band moved 7.3 s gives what chance alone reads, and only what stands above that counts (`left_net`). All numbers are dB under the voice; more negative is cleaner. Demucs: all 36 mixes; RoFormers: the first 18 (each voice once, all four levels).

| chain | band left while singing (median) | worst tenth | band left between phrases | everything left where the voice is silent | bass | middle | hats | voice lost | consonants kept | breaths kept | speed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Demucs htdemucs (used before; rated 1 of 5 four times) | -21.9 | -17.7 | -52 | -35 | -36 | -22.6 | -37 | -16.4 | -1.6 | -12.3 | 7x real time, graphics chip |
| Demucs htdemucs_ft | -22.2 | -17.6 | -65 | -36 | -38 | -22.8 | -37 | -16.7 | -1.6 | -11.6 | 9x, graphics chip |
| BS-RoFormer `bs1296` | -28.8 | -26.5 | -96 | -76 | -52 | -30.0 | -39 | -20.2 | -1.9 | -5.0 | 0.3x, processor, 3 threads |
| Mel-Band RoFormer `kimbl` | -29.3 | -25.6 | -99 | silence | -47 | -29.9 | -40 | -19.8 | -1.6 | -6.3 | 0.7x, processor |
| both, keeping what they agree on `bs1296&kimbl` | -29.6 | -26.9 | -100 | silence | -51 | -30.8 | -41 | -19.6 | -2.0 | -9.3 | 0.2x |

Reading: the RoFormers leave 7 dB less band under the voice than Demucs and, between phrases, nothing (Demucs: -35 dB, which is the "background song" the listener heard). Kick: gone in all RoFormer stems (under -90). The two RoFormers are within half a dB of each other; joining them gains 0.3 dB and costs breaths, so it is not used. What is left sits in the middle of the spectrum, under the voice's own harmonics.

Limits of this measurement: (1) it cannot read below about -30 dB: chance alone reads -28 (`left_floor`), so "-29" means "at or under the floor"; a finer split is on the list. (2) The bands are this studio's renders, not dense commercial masters, and the mix is a plain sum. Real-record truth (MUSDB18-HQ and others, from the gather agent) will be added. (3) In the first 18 mixes the dry voices sit at +6 and -6 dB and the wet ones at 0 and -12: the other 18 swap that.

Speed and the training run: BS-RoFormer on the graphics chip slowed the own model's training by 50%, so separation runs on the processor: 3 threads, 3.4 GB, training pace unchanged.

Other models on disk, not yet compared: `kim`, `revive2`, `mdx23c`, `deecho`. The lead/backing model did not download (no host answered).

## The checker (needs no truth)

`corpus.py check STEM [--mix FILE]`, class `Looker`. What it measures on a stem, and with the full track the rest (mix minus stem):

- `leak`: where the voice is absent (between phrases, under its pitch, between its harmonics) the stem is compared wave for wave with the rest; what moves in step with it is band. The gain found there is applied to the whole 3 s block per frequency band. `leak_floor` is the same against the rest shifted in time: what chance gives; a clip is only called clean when the floor is under the bar.
- `sub`: sound below the sung note. `low_gap`: sound under 300 Hz between phrases. `between`: sound between the voice's harmonics. `tail`: ring after a phrase ends (reverb, delay). `flat`, `jumps`: pitch held machine-still, notes changed without a slide (vocoder, hard tuning, synth).
- First result (Demucs stems only): every true voice reads -50 dB or lower, Demucs stems -23 to -46. The estimate reads about 15 dB lower than the true leftover band (most of what a separator lets through sits under the voice's harmonics, where nothing can see it without the truth), so the bar is set on the truth test, not read as an absolute. Calibration with the RoFormer stems (miss rate, clean voices refused): `corpus.py truth calibrate`, numbers go here.
- No words heard by speech-to-text in a stretch (a wordless voice, a chopped sample, a synth lead) -> dropped. Seen on the first pilot track: a 28 s stretch 76% "sung" with no words.

## Production on the voice: echo, repeats, fades (the listener: "just straight up the voice, and we can add repeats and effects on it anyway")

- **Echo by a model**: see above; test command `corpus.py truth echo dereverb deecho dereverb~50` (dry voice in: what comes back; wet voice in: how much room is gone). Numbers go here.
- **Repeats, delay** (`echoes`): a repeat is the same wave again, quieter, after a fixed time (the tempo's sixteenth to dotted quarter, or any sharp peak in the voice's likeness to itself). Frames that are mostly a copy are muted with 15 ms slopes; a clip ending in copies ends where the real voice ends. A delay that is on all the time, or copies that run straight into the next words, make the clip wet.
- **Repeats, looped phrases** (`same_line`): the same sample has the same pitch curve; the two cleanest copies stay, the rest are marked `repeat` and not exported.
- **Fades and filters** (`produced`): level going steadily up or down over a phrase by 12 dB or more; the top of the voice's spectrum an octave under the same stretch's other phrases or under 3 kHz; the top moving 1.6 octaves while the voice sings; the bottom missing. All go to the wet tier.
- Check of the rules where the truth is known: `corpus.py truth rules`. Minutes each rule moves on the pilot: after `redo`. Numbers go here.

## The pipeline (`corpus.py run`)

One resumable job; every finished file is a line in `data-record/library.jsonl` (path, bytes, seconds, sha1, sung stretches, clip ids, seconds kept per tier, seconds rejected by reason, chain, date).

    nohup nice -n 10 python3 tools/corpus.py run > data-record/corpus.out 2>&1 &     # start (it re-runs itself under models/corpus/.venv, 3 threads)
    touch data-record/STOP-corpus                                                    # stop after the current track
    python3 tools/corpus.py status                                                   # progress, pace, estimate

Per pass: `scan` (new or changed files by path, size, modified time) -> `rank` (RMVPE on the 16 kHz mix says where a voice sings: no separation; about 10 times faster than real time with decoding) -> tracks with the most singing first -> per track `take`: every sung stretch through the chain (stems kept as `voice-NNN-CHAIN.flac`), the models let go, then per stretch: pitch, speech-to-text, phrases of 3 to 12 s, checker, production rules, voiceprint, labels -> clip files in `TEMPORARY/corpus/library/KEY/` (`cNNN.wav`, `cNNN.json`, `cNNN.emb.npy`) -> looped lines marked, singers grouped -> steering labels in `TEMPORARY/steer/labels/library.jsonl` -> export to `TEMPORARY/own/data/house/SINGER/` in the data contract (only after `confirm`).

- `redo`: listen to the saved stems again with today's rules. `regrade`: tiers again from stored measurements after `GATE` moved. `labels`: sounds and notes for staged clips once the aligner exists.
- The first look, measured on the truth mixes: voice 6 dB over the band or equal: 81 to 84% of sung frames heard, all sung time inside the chosen stretches; 6 dB under: 88% of sung time inside; 12 dB under: missed (a voice that buried is not wanted). Instrumentals alone: 25% of their time is wrongly taken for singing (synth leads); that costs separation time, not quality, because the stem then has no words and is dropped.
- Speech-to-text (faster-whisper small) guesses the language of singing badly (an English vocal came back as Korean, no words). So unless it is very sure of another language (85% or more, English under 5%) the words are heard as English.
- Tiers (data contract words): `dry` = voice only and dry, trains everything; `wet` = voice clearly in front and words placed, trains pitch, timing and expression; else dropped with the reason recorded.

Musical context from the full track before separation (`grid`, `key_of`): one tempo and one start fitted to every kick, a check that the tempo is steady, the exact start of the kick from the average shape of the sound around every beat, bar start from where the big changes fall, key by Krumhansl. Checked on the studio's own renders (tempo and bar start known): house 130 and dubstep 140: tempo within 0.003 BPM, beat within 0.5 ms (3 ms from the middle of the track), bar start right. Techno with an off-beat bass and the half-time melodic starter: beat or tempo wrong, and flagged (`beat_sure` under 1.3 or `steady` false) -> steering labels say `tempo_sure: low`. Only `high` should be trusted.

## Who sings (labels for diversity)

`voiceprint` (CAM++, the same model file and front end as the own model), `singers_of` (clips of a track grouped by voice), `sex_of` (a line through the voiceprints of voices of known sex; `unknown` unless clear), `lang` + `lang_sure`, `accent` = `unknown` (no accent model is trusted on singing yet). Fit and check: `corpus.py voices`. Numbers go here.

## Sources (counts only, no titles)

- `~/Music` (all subfolders except this studio's renders): 913 audio files. 580 tracks to process, 43.4 hours; 280 second copies of the same track, 50 shorter than a minute, 1 longer than 20 minutes (a DJ mix), 2 of the studio's own takes left out. 4 files are named as acapellas (taken without separation, still checked).
- First look at 16 tracks: 14 have 20 s or more of singing; 37% of their running time is in sung stretches.
- Elsewhere under the home folder: one folder with 10 music files (listed in `data-record/other-folders.json`, not touched).
- Web (acapellas, true stems, full tracks): fetched by the gather agent into `TEMPORARY/web/`, order in `data-record/queue.jsonl`; `corpus.py run` will take them after the library (not wired yet).
- Drop folder `acapellas/`: empty.

## Hard limits on this machine (from the coordinator)

One compute process at a time, at most 3 threads, `nice -n 10`, under 4 GB, at most 4 download connections, one file at a time. `memory_pressure | tail -1` before a separation run (the tools wait under 30% free). Training has the graphics chip.

## Files

- `tools/corpus.py`, `tools/align.py`; environment `models/corpus/.venv` (audio-separator, demucs, torch, faster-whisper; nothing was added to the shared `.venv`); separation models in `models/corpus/sep/` (fetch: `models/corpus/dl_models.sh`); comparison aligner in `models/corpus/charsiu/`; aligner in `models/corpus/align.pt`.
- Working audio: `TEMPORARY/corpus/` (truth test in `truth/`, clips per source). Records: `data-record/library.jsonl`, `data-record/acapella-check.json`, `data-record/other-folders.json`.

## Needs from others

- Own-model agent: nothing blocking. Clips carry `tier`, `origin`, `bpm`, `beat0`, `key`, `lang`; extra fields `first_bar`, `clip`, `chain`, `lang_sure`, `sex`, `accent` ride along. Singer folder: `H-KEY` per track, `H-KEY-2` for a second voice in the same track.
- Gather agent: true-stem sets first (they become the realistic truth test); `sex` and language tags where the source has them.

## Requests

- From the steering agent (12-28 01:27), for `TEMPORARY/steer/labels/library.jsonl` (still empty when I looked): besides `bpm`, `first_bar`, `syllables` as `[vowel start, end, sound before the vowel, midi]` and `grid_ms`, please put on every line (1) `key`, the track's key as "A minor" (your clips already carry one), so scale steps and leaps can be counted against it, and (2) `words`, the words of the clip in order, or a fifth item in each syllable with its word, so stress against the bar can be counted. Also say in one line what `grid_ms` holds (one number for the clip, or one per syllable). `steer.py study` reads the file as it grows and keeps numbers only (`models/steer/lines.json`); it works without `key` and `words` but then learns no notes and no stress.
