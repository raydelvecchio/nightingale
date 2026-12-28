# The judge (`tools/judge.py`)

Running notes. A fresh agent can continue from this file alone. Last full update: 2026-12-27 22:40.

## Verdict so far, plainly

- **It does not yet predict the person's ears on a kind of voice they have not rated.** With a whole approach held out, rank agreement with their stars is +0.41 (1 = their order, 0 = chance), off by 1.0 stars. Use it there only to sort the clearly bad from the rest.
- **On a new take of an approach they have rated, it is usable but rough:** one take held out, rank agreement +0.73, off by 0.7 stars. This is the case that matters for the own model's checkpoints once a few are rated.
- **The first frozen forecasts failed.** 32 takes were forecast before the person rated them: rank agreement +0.20, off by 1.1 stars. Biggest misses: `reskinned/seed-m1-low` forecast 4.5, the person 2; `voices/wren-soft-breathy-indie-voice` and `voices/gloria-powerful-gospel-belter` forecast 1.6, the person 4; the steering takes forecast about 2, the person 4. The judge that made those forecasts measured 1.5 s of sound texture only: Seed-VC copies a real singer's texture and passed; DiffSinger voices have an unfamiliar texture and failed. The person hears the performance.
- **It was leaning on one room.** Real singing from another corpus (GTSinger, 36 files, 6 singers, 3 languages), judged by a model shown none of it, scored middle 54 of 100 against 91 for the home corpus; 3% passed as real. GTSinger is now in training (`models/judge/data/real/gtsinger/`), singers held out in turn; more corpora would help further.
- `tools/ear.py` (known-defect checklist) stays discredited as a humanness measure.

## What it is

Three parts, all trained by `judge.py train` (about 2 minutes when the machine is busy):

1. **Discriminator** ("not told from built"): logistic regression and gradient boosting on 444 measures per 1.5 s window; real singers against every version of the hand-built voice (150 fresh renders per version of `tools/vocal.py`, older versions kept), macOS `say`, sawtooth vowels. The person's ratings enter as part-real labels (5 = real, 4 = 0.75, 3 = 0.4, 2 = 0.1, 1 = built), five times the weight of a file.
2. **Inside the real range**: distance from the space real singers occupy, knowing nothing about fakes. Needed because the discriminator alone passed fakes it was never shown (`say` 90 of 100).
3. **The ears** (the stars it prints): a ridge from a take's typical measures straight to the person's 1-5, trained on their ratings (51 so far) with fixed points (real singers 5, hand-built renders 1.5). Tested with a whole approach held out and with one take held out; both numbers print on every run. A take the person rated always shows their stars, with the judge's beside it.

Measures (generic, none is a hand-picked defect): tone in 64 bands, how each band moves, movement rates 0.7-100 Hz per band and for loudness and pitch, vocal-tract shape and its speed, noisiness per band, pulse-to-pulse jitter, shimmer and shape change; and, new after the failed forecasts, **performance over 4 seconds**: pitch and loudness movement 0.25-14 Hz, vibrato purity, speed, depth and how loudness and brightness swing with it, and for every held note: pitch wander, slide, vibrato depth, growth, evenness, arrival, loudness spread, slope, arc and flutter, how much the tone and the breathiness move inside the note, how different its second half is from its first; and the time, overshoot and speed of moves between notes.

## How to run

    python tools/judge.py FILE.wav ...     stars 1-5, score 0-100, the two parts, agreement with the person (0.3 to 2 s a file, cached)
    python tools/judge.py rank FILES       the same, best first
    python tools/judge.py why FILE         what gives it away: kinds of measure, single measures against the real range, bands, movement rates, worst seconds
    python tools/judge.py train [EXTRA.wav ...]   retrain on the newest renders and ratings
    python tools/judge.py auditions        table of every take on the auditions page; first verdict on an unrated take is frozen in `research/voice/notes/judge-forecasts.json`
    python tools/judge.py progress         scoreboard for the own model's checkpoints (see below)
    python tools/judge.py calibrate | setup

It re-runs itself with `models/judge/.venv/bin/python` (torch, scikit-learn; 1 GB). Nothing is downloaded while judging.

## Numbers (trained 2026-12-27 22:31: 74 real recordings, 1073 built or bad, 51 rated takes)

- Real against hand-built, singers and bodies held out: 99.7% of window pairs told apart. Real singers 61 to 98 (middle 91); hand-built voice middle 0.
- Sawtooth never shown: 0. `say` never shown: 40.
- The ears, a whole approach held out (takes, the person's average, the judge's): ace-step 4, 1.5, 4.4; built 2, 1.5, 1.9; diffsinger 18, 3.4, 4.1; own-model 2, 2.5, 3.0; real 2, 5.0, 4.8; seed-vc 9, 3.2, 3.9; soulx 2, 2.0, 3.7; vocoder 6, 4.3, 4.4; voices 6, 3.3, 2.8. Worst: ACE-Step (music in the background, person 1-2, judge 4.3-4.9) and a DiffSinger line below the voice's range (person 1, judge 5.0).
- Which single measures follow the person's stars across the 51 takes (rank agreement): movement of the 1.0-1.6 kHz band 0.7-2 times a second +0.63; how much the bands near 2 kHz rise and fall +0.5; how much noisiness changes in 470-900 Hz +0.5; movement of the 2.8-4.1 kHz band 2-6 times a second +0.5; how much tone and breathiness move inside a held note +0.43. All point the same way: **the person rewards a voice whose colour keeps moving, and calls a voice whose colour stands still a robot.**

## Why Seed-VC fooled it, and what separates it from DiffSinger and from real singers

Measured on `reskinned/seed-m1-low`, `seed-f3-solo`, `seed-nsf-m1-low` (the person: 2, 2, 3) against DiffSinger azure, leona and tiger (4, 4, 4). Distances are in spreads among real singers (0 = a typical real singer).

- Texture over 1.5 s (tone, band rhythm, pulse-to-pulse): Seed-VC is as close to real singers as DiffSinger or closer (pulse-to-pulse 0.2 against 0.7). That is all the first judge measured, so it passed.
- The mouth moves too slowly: speed and acceleration of the vocal-tract shape are 1.0 to 1.3 spreads below real singers on a dozen numbers; DiffSinger is within 0.3. The words are smeared.
- Moves between notes are too abrupt: time between two notes 1.3 spreads below real (DiffSinger +0.2).
- A held note does not change: the second half sounds like the first (1.0 spread below real; DiffSinger -0.2; the hand-built voice -1.3).
- The top is dull and its noise is steady: bands at 6-9 kHz 0.9 to 1.0 spreads too quiet, noise in 9.5-13 kHz does not come and go (-1.4; the hand-built voice -2.6; DiffSinger -0.1). This is probably the "static".
- What still separates DiffSinger from real singers: pitch movement over seconds is the furthest kind (1.1 spreads: slow pitch movement is too tidy), then mouth shape (0.7), pulse-to-pulse (0.7: too clean) and noisiness (0.7). The person's note on two of them: "end note hold is too monotone".

## What gives the hand-built voice away

Above 4 kHz it is steady hiss (noisiness -3 dB where real singers are -11 to -5; its change 0.6 where real is 1.3 to 4.0); noisiness is frozen in every band; jitter is random, not slow; the band near 1.2 kHz is too loud.

## Every take on the auditions page

judge trained 2026-12-27 22:31; 54 takes, 51 rated

| take | person | judge 1-5 | fools the judge 0-100 | not told from built | inside real range |
|---|---|---|---|---|---|
| reskinned/control-real-singer-f1-through-nsf-vocoder-only | 5 | 5.0 | 98 | 99 | 99 |
| reskinned/control-real-singer-m3-through-nsf-vocoder-only | 5 | 5.0 | 97 | 97 | 99 |
| reference/woman-studio-recording | 5 | 5.0 | 97 | 98 | 99 |
| reskinned/control-real-singer-f1-untouched | 5 | 5.0 | 97 | 98 | 99 |
| reskinned/control-real-singer-f1-through-bigvgan-vocoder-only | 5 | 4.9 | 97 | 98 | 99 |
| reference/man-studio-recording | 5 | 4.9 | 96 | 98 | 97 |
| reskinned/control-real-singer-m3-through-bigvgan-vocoder-only | 5 | 4.8 | 96 | 97 | 99 |
| reskinned/grid-hook-as-f1-seed | 5 | 4.8 | 79 | 95 | 82 |
| reskinned/grid-man-as-m1-seed | 5 | 4.6 | 93 | 97 | 96 |
| reskinned/grid-man-as-m3-seed | 4 | 4.2 | 88 | 94 | 94 |
| reskinned/grid-hook-as-f3-seed | 4 | 4.1 | 81 | 94 | 86 |
| steering/belted | 4 | 4.1 | 79 | 96 | 82 |
| neural-singer/diffsinger-chiaki-hold-me-close | 4 | 4.1 | 73 | 93 | 78 |
| steering/hook-with-a-click-on-every-beat-128-bpm | 4 | 4.1 | 87 | 97 | 90 |
| voices/bruno-deep-bass-older-man | 4 | 4.0 | 73 | 92 | 80 |
| neural-singer/diffsinger-azure-hold-me-close-tonight | 4 | 4.0 | 86 | 95 | 91 |
| voices/gloria-powerful-gospel-belter | 4 | 4.0 | 61 | 90 | 68 |
| steering/a-man-an-octave-lower | 4 | 4.0 | 90 | 92 | 98 |
| steering/same-words-a-different-melody | 4 | 4.0 | 52 | 92 | 55 |
| neural-singer/diffsinger-leona-hold-me-close-tonight | 4 | 3.9 | 86 | 91 | 94 |
| voices/wren-soft-breathy-indie-voice | 4 | 3.9 | 69 | 91 | 76 |
| neural-singer/diffsinger-tiger-hold-me-close-tonight | 4 | 3.9 | 86 | 93 | 92 |
| neural-singer/diffsinger-chiaki-tiger-stack | 4 | 3.8 | 64 | 88 | 73 |
| steering/sung-soft-and-breathy | 4 | 3.7 | 85 | 93 | 91 |
| steering/the-man-at-140-bpm | 3 | 3.3 | 87 | 89 | 98 |
| steering/140-bpm-and-three-semitones-higher | 3 | 3.2 | 79 | 89 | 89 |
| neural-singer/diffsinger-chiaki-stack | 3 | 3.2 | 45 | 83 | 53 |
| neural-singer/diffsinger-tiger-life-is-but-a-dream | 3 | 3.2 | 80 | 82 | 98 |
| neural-singer/diffsinger-tiger-life-is-but-a-dream-2 | 3 | 3.0 | 77 | 79 | 98 |
| own-model/early-alto-soft-12k-steps | 3 | 3.0 | 72 | 76 | 95 |
| voices/gloria-singing-the-hook | 3 | 2.9 | 54 | 77 | 71 |
| reskinned/seed-nsf-m1-low | 3 | 2.9 | 67 | 71 | 94 |
| steering/in-a-house-beat-at-128-bpm-two-melodies | 3 | 2.9 | 68 | 78 | 86 |
| voices/wren-singing-the-hook | 3 | 2.8 | 66 | 77 | 86 |
| neural-singer/diffsinger-canary-life-is-but-a-dream | 3 | 2.7 | 77 | 80 | 97 |
| reskinned/seed-m1-low | 2 | 2.4 | 56 | 61 | 92 |
| reskinned/seed-f1-solo | 2 | 2.2 | 49 | 55 | 88 |
| neural-singer/soulx-singer-f1 | 2 | 2.2 | 45 | 66 | 68 |
| reskinned/seed-f3-solo | 2 | 2.2 | 54 | 57 | 94 |
| neural-singer/soulx-singer-m1 | 2 | 2.2 | 47 | 55 | 85 |
| own-model/early-alto-hook-12k-steps | 2 | 2.2 | 40 | 44 | 89 |
| voices/bruno-singing-the-hook | 2 | 2.1 | 38 | 44 | 86 |
| song-model/ace-step-1-5-turbo-raw-output-female-a-cappella-prompt-t | 2 | 2.1 | 45 | 55 | 79 |
| reskinned/seed-nsf-f1-solo | 2 | 2.1 | 33 | 42 | 75 |
| song-model/ace-step-1-5-turbo-raw-output-female-a-cappella-prompt-t-2 | 2 | 2.0 | 47 | 53 | 84 |
| built-voice/latest-after-five-rounds-of-fixes | 2 | 1.7 | 3 | 4 | 85 |
| neural-singer/diffsinger-chiaki-low-life-is-but-a-dream | 1 | 1.5 | 33 | 35 | 95 |
| song-model/voice-only-ace-step-1-5-turbo-take-1-4-bar-hook-on-the-g | 1 | 1.4 | 30 | 32 | 96 |
| song-model/voice-only-ace-step-1-5-turbo-take-1-whole-20-s-separate | 1 | 1.3 | 29 | 31 | 97 |
| built-voice/first-attempt | 1 | 1.3 | 3 | 4 | 81 |
| reskinned/nsf-f1-control-vocoder-only | 1 | 1.2 | 15 | 16 | 95 |
| reskinned/skin-test-grid-hook-as-f3-clean-seed |  | 4.7 | 77 | 95 | 80 |
| steering/in-a-house-beat-voice-in-front-and-through-the-vocal-cha |  | 3.4 | 47 | 52 | 91 |
| steering/in-a-house-beat-voice-in-front |  | 3.2 | 51 | 55 | 92 |

against the person's ears (51 ratings at training): a whole approach held out: rank agreement +0.41, off by 1.0 stars: NOT good enough to rank a kind of voice the person has not rated yet: trust it only to sort the clearly bad from the rest.
  one take held out: rank agreement +0.73, off by 0.7 stars: ranks new takes of approaches it knows usefully. (1 = the person's order exactly, 0 = no better than chance)
  by approach, held out (takes, the person's average, the judge's): ace-step 4, 1.5, 4.4; built 2, 1.5, 1.9; diffsinger 18, 3.4, 4.1; own-model 2, 2.5, 3.0; real 2, 5.0, 4.8; seed-vc 9, 3.2, 3.9; soulx 2, 2.0, 3.7; vocoder 6, 4.3, 4.4; voices 6, 3.3, 2.8
  ! disagrees: neural-singer/diffsinger-chiaki-low-life-is-but-a-dream: the person 1, the judge 5.0 (the judge is too kind)
  ! disagrees: song-model/voice-only-ace-step-1-5-turbo-take-1-4-bar-hook-on-the-g: the person 1, the judge 4.9 (the judge is too kind)
  ! disagrees: song-model/voice-only-ace-step-1-5-turbo-take-1-whole-20-s-separate: the person 1, the judge 4.6 (the judge is too kind)
  ! disagrees: song-model/ace-step-1-5-turbo-raw-output-female-a-cappella-prompt-t: the person 2, the judge 4.3 (the judge is too kind)
forecasts written down before the person rated the take: 32. First verdicts: rank agreement +0.20, off by 1.1 stars. Last verdict before the rating: +0.20, off by 1.1.
  biggest forecast miss: reskinned/seed-m1-low: forecast 4.5, the person 2
  biggest forecast miss: voices/wren-soft-breathy-indie-voice: forecast 1.6, the person 4
  biggest forecast miss: voices/gloria-powerful-gospel-belter: forecast 1.6, the person 4
  biggest forecast miss: steering/same-words-a-different-melody: forecast 1.8, the person 4

<!-- progress -->
## The own model, checkpoint by checkpoint (`judge.py progress`, 2026-12-27 22:39)

| take | steps | line | words heard | word ends | pitch off | in tune | timing | air | presence | mud | definition | judge 1-5 | fools 0-100 | person |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step10000-leo | 10000 | first/low | 80% | 4 of 4 | 9 cents | 100% | ±34 ms | -30 | -19 | 13 | 15.2 | 3.4 | 45 |  |
| step5000-ana | 5000 | first/solo | 0% | 2 of 4 | 0 cents | 100% | ±39 ms | -33 | -23 | 6 | 16.2 | 3.0 | 31 |  |
| step10000-ana | 10000 | first/solo | 0% | 3 of 4 | 0 cents | 100% | ±42 ms | -32 | -22 | 4 | 16.3 | 3.1 | 35 |  |
| early-alto-hook-12k-steps | 12000 | grid/hook | 73% | 6 of 9 | 6 cents | 100% | -65 ms, ±82 ms | -35 | -23 | 7 | 15.8 | 2.2 | 40 | 2 |
| early-alto-soft-12k-steps | 12000 | grid/soft | 50% | 6 of 9 | 7 cents | 100% | -88 ms, ±89 ms | -33 | -31 | 19 | 12.9 | 3.0 | 72 | 3 |
| DiffSinger: alt-v1-1 |  | grid/alt | 57% | 7 of 9 | 9 cents | 91% | -17 ms, ±22 ms | -24 | -17 | -4 | 16.6 | 3.3 | 51 |  |
| DiffSinger: belt-v1-1 |  | grid/belt | 100% | 7 of 9 | 10 cents | 82% | -20 ms, ±22 ms | -21 | -16 | -6 | 16.7 | 3.5 | 70 |  |
| DiffSinger: hook-v1-1 |  | grid/hook | 100% | 8 of 9 | 10 cents | 91% | -48 ms, ±64 ms | -27 | -22 | 7 | 16.7 | 4.1 | 82 |  |
| DiffSinger: man-v1-1 |  | grid/man | 100% | 6 of 9 | 9 cents | 73% | -95 ms, ±90 ms | -40 | -20 | 12 | 17.7 | 4.1 | 92 |  |
| DiffSinger: soft-v1-1 |  | grid/soft | 90% | 6 of 9 | 7 cents | 82% | -20 ms, ±26 ms | -34 | -31 | 18 | 14.2 | 3.4 | 83 |  |
| real singers (92 recordings): 5th to 95th percentile (middle) | | | | | | | | -45 to -30 (-38) | -35 to -10 (-22) | 3 to 26 (16) | 14.5 to 19.0 (16.3) | | | |

How to read it. words heard: share of the written words a speech recogniser gets back. word ends: closing consonants found at the ends of words (hiss for s and f, a gap or burst for t, d, k, a dulled hum for m, n, l), out of those written; the DiffSinger rows sing the same words and show what a good take scores, since singers swallow some of them too. pitch off: typical distance of a held note from the written one; in tune: notes within 50 cents. timing: average lateness of vowels against the beat (only where the take's place on the grid is known) and their spread. air: level above 4 kHz against the body below 1 kHz, dB (lower = duller, 'too soft'). presence: 2-5 kHz against the body. mud: 150-500 Hz against 1-4 kHz (higher = muddier). definition: how sharply the resonances stand out in each instant, dB (lower = blurred). judge 1-5 is the estimate of the person's stars (rough: see the agreement lines above); person is what they said.

- step10000-leo: heard "Life is not a dream" for "life is but a dream"; every word end found; line found 0.42 s into the file
- step5000-ana: heard "Holy gospel night" for "hold me close tonight"; unfinished: hold (d), tonight (t); line found 0.41 s into the file
- step10000-ana: heard "Only for us, my love." for "hold me close tonight"; unfinished: tonight (t); line found 0.41 s into the file
- early-alto-hook-12k-steps: heard "Hold me close to the light Don't let go of the light" for "hold me close tonight don't let go till the light"; unfinished: tonight (t), till (l), light (t); line found 1.80 s into the file; against DiffSinger singing the same line: air -8 dB, presence -2 dB, mud -0 dB, definition -0.9 dB, word ends 6 against 8, words heard 73% against 100%
- early-alto-soft-12k-steps: heard "Hold me close the light Hold me close the light" for "hold me close tonight don't let go till the light"; unfinished: tonight (t), till (l), light (t); line found 1.80 s into the file; against DiffSinger singing the same line: air +1 dB, presence -0 dB, mud +1 dB, definition -1.4 dB, word ends 6 against 6, words heard 50% against 90%
- DiffSinger: alt-v1-1: heard "Hold me close to light, don't let go of your delight" for "hold me close tonight don't let go till the light"; unfinished: till (l), light (t)
- DiffSinger: belt-v1-1: heard "Hold me close tonight Don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: tonight (t), light (t)
- DiffSinger: hook-v1-1: heard "Hold me close tonight Don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: light (t)
- DiffSinger: man-v1-1: heard "Hold me close tonight Don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: tonight (t), till (l), light (t)
- DiffSinger: soft-v1-1: heard "Hold me close tonight. Don't let go to the light." for "hold me close tonight don't let go till the light"; unfinished: tonight (t), till (l), light (t)
<!-- /progress -->

## Outside judges (pretrained models)

Tried on a first set of files (real singers, built voice, DiffSinger, vocoder control, `say`, sawtooth, text-to-speech):

| judge | result | keep? |
|---|---|---|
| audiobox-aesthetics (Meta), `models/judge/ext/audiobox.pt` | content enjoyment: real 6.0-7.0; built 5.6-6.4; a DiffSinger take the person gave 3: 6.6, one they gave 1: 4.5; sawtooth 3.4. Production quality useless (all 7-8). 0.2 s a file | maybe: test against all ratings |
| AASIST anti-spoofing (ASVspoof 2019), `models/judge/ext/AASIST.pth` | real -3.3 to +2.6; built -6.6 to -10.9; DiffSinger -5.6 to -12; sawtooth -23.6; but text-to-speech +7.5 (passes) | maybe: separates real from sung fakes, does not follow the person inside the fakes |
| SQUIM subjective MOS (torchaudio) | built 4.5, real 2.4 to 4.5 | no |
| NISQA, NISQA-TTS | weights in `models/judge/ext/`, needs pandas (install was blocked by the network) | not run |
| UTMOS, SingMOS (CALMOS), WavLM, MERT, wav2vec2 deepfake detectors | `models/judge/dl/hf.py` downloads them to `models/judge/hf/` when huggingface.co answers | not run |

The scratch scripts that ran these were lost in a restart; the hooks in `tools/judge.py` are `EXTERNAL` and `ext()` (calibration in `models/judge/ext.json`). None is wired in yet.

## Next steps

1. `judge.py progress` for the own model (in progress).
2. Test the outside judges against all ratings (rank agreement, approach held out); wire in the ones that beat +0.41. The best candidates are embeddings (WavLM, MERT) fed to the ears model and SingMOS.
3. More real singing from other corpora in `models/judge/data/real/CORPUS/SINGER__name.wav`, then `train`.
4. After every batch of ratings: `train`, `auditions`, and read the forecast line.
