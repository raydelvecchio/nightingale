# House vocals for the own model (`tools/corpus.py`, `tools/align.py`)

Status file of the data agent. A fresh agent can continue from this file alone. Last update: 2026-12-27 23:40.

## Where it stands (read this first)

- **Gate**: nothing past the pilot (30 library tracks) is processed, and no clip is handed to the own model, until the listener has rated the six "acapella check" files. `corpus.py confirm "what they said"` lifts it.
- **Running now**: BS-RoFormer over the 36 truth mixes on the processor (`TEMPORARY/corpus/truth/run-bs1296.log`, done about 00:10). Separation models still downloading one file at a time (`models/corpus/dl.log`; restart with `models/corpus/dl_models.sh`, it resumes).
- **Next, in order**: (1) `truth more` + rerun (voice-forward mixes), `truth run kimbl --only 0-17`, chains `bs1296+kimbl`, `bs1296&kimbl`; (2) `truth calibrate` and set `GATE` in corpus.py; (3) `run --rank`, then `run --limit 12 --once` on the most vocal tracks, `samples` -> six files in `~/Downloads`; (4) `align.py train --hold EN-Alto-2`, `align.py test --hold`, `align.py train`, `align.py test`; (5) finish the pilot (30 tracks), yield numbers here.

## Separator comparison (truth test)

How it is measured: 36 mixes, 11 minutes: 18 known clean voices (12 GTSinger stretches with hand-aligned sounds, 6 local singers; rests between phrases are true silence) over 12 instrumental sections rendered by this studio from `starters/*.song` (drop, middle and quiet part of each), at voice levels 6 dB over the band, equal, 6 under and 12 under; half the voices with a plate reverb and a tempo delay added (then the wet voice is the truth). Because voice and band are both known, each stem is split by least squares on the spectra into "true voice", "band" and "neither". All numbers are dB under the voice; more negative is cleaner.

| chain | band left (median) | worst tenth | between phrases | kick | bass | middle | hats | voice lost | consonants kept | breaths kept | speed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Demucs htdemucs (what was used before) | -19.8 | -14.7 | -35.2 | -40.6 | -31.1 | -20.4 | -37.0 | -16.4 | -1.6 | -12.3 | 7x real time, graphics chip |
| Demucs htdemucs_ft (vocal model) | -19.9 | -14.6 | -36.2 | -47.0 | -33.6 | -20.4 | -36.7 | -16.7 | -1.6 | -11.6 | 9x, graphics chip |
| BS-RoFormer (viperx ep 368) | running | | | | | | | | | | 0.3x, processor, 3 threads |

Reading so far: Demucs leaves the band only 20 dB under the voice, and 15 dB in the worst tenth: this is the bleed the listener heard and rated 1 of 5. The published scores agree (band rejection 18 dB for Demucs against 26 to 28 dB for the RoFormers). First eight mixes of BS-RoFormer: 22 to 33 dB, and true silence between phrases in most.

Limits of this truth test: the bands are this studio's renders, not dense commercial masters; the mix is a plain sum (no bus compression). Real-record truth (MUSDB18-HQ and others) is being fetched by the gather agent and will be added.

Speed and the training run: BS-RoFormer on the graphics chip took 10 s per 8 s chunk at low priority and slowed the own model's training from 0.36 to 0.54 s/step (+50%), so it runs on the processor: 3 threads, 3.4 GB, about 0.35 times real time with chunk overlap 2, and training pace is unchanged.

## The checker (needs no truth)

`corpus.py check STEM [--mix FILE]`, function `look()`. What it measures on a stem, and with the full track the rest (mix minus stem):

- `leak`: where the voice is absent (between phrases, under its pitch, between its harmonics) the stem is compared wave for wave with the rest; what moves in step with it is band. The gain found there is applied to the whole block (3 s, per frequency band). `leak_floor` is the same measurement against the rest shifted in time: what chance alone gives; a clip is only called clean when the floor is below the bar.
- `sub`: sound below the sung note while the voice sounds. `low_gap`: sound under 300 Hz between phrases. `tail`: ring after a phrase ends (reverb, delay). `flat`, `jumps`: pitch held machine-still, notes changed without a slide (vocoder, hard tuning, synth).
- First result on the Demucs stems: every true voice reads -50 dB or lower, the Demucs stems read -23 to -46 dB. The estimate reads about 15 dB lower than the true leftover band, because most of what a separator lets through sits under the voice's own harmonics, where no checker can see it without the truth. So the bar is set on the truth test, not read as an absolute.
- Calibration (miss rate, clean voices refused) is done by `corpus.py truth calibrate` once the RoFormer stems exist: numbers go here.

## The pipeline (`corpus.py run`)

One resumable job; every finished file is a line in `data-record/library.jsonl` (path, bytes, seconds, sha1, clip ids, seconds kept per tier, seconds rejected by reason, chain, date).

    nohup nice -n 10 python3 tools/corpus.py run > data-record/corpus.out 2>&1 &     # start (it re-runs itself under models/corpus/.venv, 3 threads)
    touch data-record/STOP-corpus                                                    # stop after the current track
    python3 tools/corpus.py status                                                   # progress, pace, estimate

Per pass: `scan` (new or changed files by path, size, modified time) -> `rank` (RMVPE on the 16 kHz mix says where a voice sings: no separation) -> tracks with the most singing first -> for each sung stretch: chain -> checker -> speech-to-text -> phrases of 3 to 12 s -> phonemes (align.py) -> notes -> position of every syllable against the track's beat grid -> tier -> clip files in `TEMPORARY/corpus/library/KEY/` -> steering labels in `TEMPORARY/steer/labels/library.jsonl` -> export to `TEMPORARY/own/data/house/H-KEY/` in the data contract (only after `confirm`).

Tiers (data contract words): `dry` = voice only and dry, trains everything; `wet` = voice clearly in front and words placed, trains pitch, timing and expression; else dropped with the reason recorded. A sampled line repeated through a track keeps its two cleanest copies; the rest are marked `repeat` and not exported.

Musical context from the full track before separation: one tempo and one start fitted to every kick (so the grid holds in breakdowns), a check that the tempo is steady, bar start from where the big changes fall, key by Krumhansl. Each syllable gets its beat in the bar and its distance in ms from the nearest sixteenth. Not yet validated against a known grid: do that on the studio renders before trusting `first_bar`.

## Sources (counts only, no titles)

- `~/Music` (all subfolders except this studio's renders): 913 audio files. 580 tracks to process, 43.4 hours; 280 second copies of the same track, 50 shorter than a minute, 1 longer than 20 minutes (a DJ mix), 2 of the studio's own takes left out.
- Elsewhere under the home folder: one folder with 10 music files (listed in `data-record/other-folders.json`, not touched).
- Web (acapellas, true stems, full tracks): fetched by the gather agent into `TEMPORARY/web/`, order in `data-record/queue.jsonl`; `corpus.py run` will take them after the library (not wired yet).
- Drop folder `acapellas/`: empty.

## Hard limits on this machine (from the coordinator)

One compute process at a time, at most 3 threads, `nice -n 10`, under 4 GB, at most 4 download connections, one file at a time. `memory_pressure | tail -1` before a separation run (the tools wait under 30% free). Training has the graphics chip.

## Files

- `tools/corpus.py`, `tools/align.py`; environment `models/corpus/.venv` (audio-separator, demucs, torch, faster-whisper; nothing was added to the shared `.venv`); separation models in `models/corpus/sep/`; aligner in `models/corpus/align.pt`.
- Working audio: `TEMPORARY/corpus/` (truth test in `truth/`, clips per source). Records: `data-record/library.jsonl`, `data-record/acapella-check.json`, `data-record/other-folders.json`.

## Needs from others

- Own-model agent: nothing blocking. The contract's `H-KEY` singer id per track, `tier`, `origin`, `bpm`, `beat0`, `key` are written as specified; extra fields `first_bar`, `clip`, `chain` ride along.
- Gather agent: true-stem sets first (they become the realistic truth test).
