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
## The own model, checkpoint by checkpoint (`judge.py progress`, 2026-12-27 23:33)

No render of the own model beats the one before it on words, word endings and mud together: nothing new for the person to hear yet. Not ahead on all three of a take the person has already rated on: grid/hook (grid-own hook (step20000) against early-alto-hook-12k-steps, which the person gave 2); grid/soft (grid-own soft (step20000) against early-alto-soft-12k-steps, which the person gave 3). (Each row is one render, and one render's words move by 15 points or more by chance: `judge.py sweep` sings the hook three times per setting and compares checkpoints on the averages.)

- first/low: step20000-leo (23:27) against the render before it (step15000-leo, 23:14): words heard 100% to 100% (about the same); word endings 3 of 3 to 3 of 3 (about the same); mud (harmonics over the gaps) 8 to 9 dB (about the same). Does not beat it on all three.
- first/solo: step20000-ana (23:27) against the render before it (step15000-ana, 23:14): words heard 100% to 60% (worse); word endings 2 of 3 to 1 of 3 (worse); mud (harmonics over the gaps) 35 to 36 dB (better). Does not beat it on all three.
- grid/alt: grid-own alt (step20000) (23:27) against the render before it (grid-own alt (step15000), 23:14): words heard 50% to 50% (about the same); word endings 4 of 6 to 4 of 6 (about the same); mud (harmonics over the gaps) 35 to 38 dB (better). Does not beat it on all three.
- grid/belt: grid-own belt (step20000) (23:27) against the render before it (grid-own belt (step15000), 23:14): words heard 45% to 45% (about the same); word endings 1 of 6 to 1 of 6 (about the same); mud (harmonics over the gaps) 33 to 34 dB (better). Does not beat it on all three.
- grid/hook: grid-own hook (step20000) (23:27) against the render before it (grid-own hook (step15000), 23:14): words heard 78% to 73% (about the same); word endings 3 of 6 to 3 of 6 (about the same); mud (harmonics over the gaps) 36 to 37 dB (about the same). Does not beat it on all three. Against the last one the person rated (early-alto-hook-12k-steps, 2 stars): words heard 73% to 73% (about the same); word endings 3 of 6 to 3 of 6 (about the same); mud (harmonics over the gaps) 37 to 37 dB (about the same).
- grid/man: grid-own man (step20000) (23:27) against the render before it (grid-own man (step15000), 23:14): words heard 90% to 90% (about the same); word endings 1 of 6 to 1 of 6 (about the same); mud (harmonics over the gaps) 15 to 16 dB (about the same). Does not beat it on all three.
- grid/soft: grid-own soft (step20000) (23:27) against the render before it (grid-own soft (step15000), 23:14): words heard 80% to 60% (worse); word endings 2 of 6 to 1 of 6 (worse); mud (harmonics over the gaps) 23 to 22 dB (about the same). Does not beat it on all three. Against the last one the person rated (early-alto-soft-12k-steps, 3 stars): words heard 50% to 60% (about the same); word endings 1 of 6 to 1 of 6 (about the same); mud (harmonics over the gaps) 22 to 22 dB (about the same).

| take | sung at | steps | line | words heard | word endings | pitch | timing | air | low-mid | harmonics over gaps | judge 1-5 | fools 0-100 | person |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steptest-leo | 12-27 22:40 |  | first/low | 80% | 2 of 3 | 24 cents, 80% in tune | ±36 ms | -47 | 37 | 6 | 4.4 | 45 |  |
| step5000-leo † | 12-27 22:46 | 5000 | first/low | 40% | 2 of 3 | 23 cents, 80% in tune | ±37 ms | -48 | 38 | 6 | 4.7 | 42 |  |
| step10000-leo | 12-27 22:58 | 10000 | first/low | 80% | 3 of 3 | 28 cents, 80% in tune | ±40 ms | -42 | 25 | 7 | 4.3 | 88 |  |
| step5000-leo | 12-27 23:05 | 5000 | first/low | 100% | 3 of 3 | 19 cents, 80% in tune | ±43 ms | -41 | 25 | 8 | 4.7 | 90 |  |
| step15000-leo | 12-27 23:14 | 15000 | first/low | 100% | 3 of 3 | 19 cents, 80% in tune | ±41 ms | -40 | 25 | 8 | 4.5 | 91 |  |
| step20000-leo | 12-27 23:27 | 20000 | first/low | 100% | 3 of 3 | 11 cents, 80% in tune | ±38 ms | -40 | 23 | 9 | 4.3 | 90 |  |
| steptest-ana | 12-27 22:40 |  | first/solo | 100% | 1 of 3 | 10 cents, 80% in tune | ±44 ms | -30 | 16 | 14 | 3.8 | 45 |  |
| step5000-ana † | 12-27 22:46 | 5000 | first/solo | 67% | 1 of 3 | 9 cents, 100% in tune | ±50 ms | -30 | 16 | 14 | 3.5 | 47 |  |
| step10000-ana | 12-27 22:57 | 10000 | first/solo | 100% | 2 of 3 | 4 cents, 100% in tune | ±57 ms | -34 | 9 | 29 | 3.3 | 55 |  |
| step5000-ana | 12-27 23:05 | 5000 | first/solo | 100% | 2 of 3 | 4 cents, 100% in tune | ±41 ms | -33 | 6 | 34 | 3.6 | 67 |  |
| step15000-ana | 12-27 23:14 | 15000 | first/solo | 100% | 2 of 3 | 7 cents, 100% in tune | ±44 ms | -33 | 5 | 35 | 3.6 | 70 |  |
| step20000-ana | 12-27 23:27 | 20000 | first/solo | 60% | 1 of 3 | 6 cents, 100% in tune | ±45 ms | -33 | 5 | 36 | 3.4 | 76 |  |
| grid-own alt (step10000) † | 12-27 22:58 | 10000 | grid/alt | 30% | 3 of 5 | 14 cents, 91% in tune | -34 ms, ±33 ms | -31 | 7 | 26 | 2.3 | 31 |  |
| grid-own alt (step5000) | 12-27 23:05 | 5000 | grid/alt | 32% | 3 of 6 | 19 cents, 91% in tune | -30 ms, ±34 ms | -33 | 2 | 34 | 2.7 | 36 |  |
| grid-own alt (step15000) | 12-27 23:14 | 15000 | grid/alt | 50% | 4 of 6 | 17 cents, 91% in tune | -31 ms, ±34 ms | -33 | -0 | 35 | 2.8 | 29 |  |
| grid-own alt (step20000) | 12-27 23:27 | 20000 | grid/alt | 50% | 4 of 6 | 13 cents, 91% in tune | -21 ms, ±18 ms | -34 | -2 | 38 | 3.0 | 30 |  |
| grid-own belt (step10000) † | 12-27 22:58 | 10000 | grid/belt | 29% | 2 of 5 | 13 cents, 91% in tune | -19 ms, ±34 ms | -28 | 10 | 27 | 3.2 | 69 |  |
| grid-own belt (step5000) | 12-27 23:05 | 5000 | grid/belt | 30% | 2 of 6 | 12 cents, 91% in tune | -21 ms, ±25 ms | -28 | 8 | 32 | 3.5 | 71 |  |
| grid-own belt (step15000) | 12-27 23:14 | 15000 | grid/belt | 45% | 1 of 6 | 19 cents, 91% in tune | -61 ms, ±81 ms | -29 | 7 | 33 | 3.4 | 69 |  |
| grid-own belt (step20000) | 12-27 23:27 | 20000 | grid/belt | 45% | 1 of 6 | 15 cents, 91% in tune | -18 ms, ±23 ms | -28 | 6 | 34 | 3.2 | 68 |  |
| early-alto-hook-12k-steps | 12-27 22:22 | 12000 | grid/hook | 73% | 3 of 6 | 6 cents, 100% in tune | -65 ms, ±82 ms | -35 | 7 | 37 | 2.3 | 34 | 2 |
| grid-own hook (step10000) † | 12-27 22:58 | 10000 | grid/hook | 42% | 2 of 5 | 13 cents, 91% in tune | -7 ms, ±37 ms | -35 | 13 | 29 | 3.4 | 58 |  |
| grid-own hook (step5000) | 12-27 23:05 | 5000 | grid/hook | 30% | 2 of 6 | 12 cents, 91% in tune | -37 ms, ±43 ms | -34 | 8 | 35 | 3.3 | 56 |  |
| grid-own hook (step15000) | 12-27 23:14 | 15000 | grid/hook | 78% | 3 of 6 | 12 cents, 91% in tune | -14 ms, ±18 ms | -35 | 8 | 36 | 3.0 | 52 |  |
| grid-own hook (step20000) | 12-27 23:27 | 20000 | grid/hook | 73% | 3 of 6 | 16 cents, 91% in tune | -62 ms, ±85 ms | -34 | 7 | 37 | 3.3 | 60 |  |
| steered-to-a-techno-track-hook-with-harmony-and-double-1 | 12-27 23:26 |  | grid/hook (the words only: sung in another key, tempo or arrangement) | 80% |  |  |  | -25 | 14 | 14 | 2.5 | 35 |  |
| steered-to-a-techno-track-hook-alone-with-a-click-on-eve | 12-27 23:26 |  | grid/hook (the words only: sung in another key, tempo or arrangement) | 70% |  |  |  | -33 | 7 | 28 | 4.1 | 72 |  |
| grid-own man (step10000) † | 12-27 22:58 | 10000 | grid/man | 76% | 1 of 5 | 15 cents, 91% in tune | -40 ms, ±56 ms | -41 | 25 | 12 | 5.0 | 92 |  |
| grid-own man (step5000) | 12-27 23:05 | 5000 | grid/man | 90% | 1 of 6 | 10 cents, 91% in tune | -73 ms, ±80 ms | -41 | 25 | 14 | 5.0 | 94 |  |
| grid-own man (step15000) | 12-27 23:14 | 15000 | grid/man | 90% | 1 of 6 | 12 cents, 91% in tune | -67 ms, ±82 ms | -41 | 25 | 15 | 5.0 | 93 |  |
| grid-own man (step20000) | 12-27 23:27 | 20000 | grid/man | 90% | 1 of 6 | 8 cents, 91% in tune | -63 ms, ±67 ms | -41 | 24 | 16 | 5.0 | 94 |  |
| early-alto-soft-12k-steps | 12-27 22:22 | 12000 | grid/soft | 50% | 1 of 6 | 7 cents, 100% in tune | -88 ms, ±89 ms | -33 | 19 | 22 | 2.8 | 63 | 3 |
| grid-own soft (step10000) † | 12-27 22:58 | 10000 | grid/soft | 50% | 2 of 5 | 10 cents, 91% in tune | -60 ms, ±81 ms | -29 | 15 | 23 | 2.8 | 52 |  |
| grid-own soft (step5000) | 12-27 23:05 | 5000 | grid/soft | 60% | 2 of 6 | 12 cents, 91% in tune | -44 ms, ±85 ms | -31 | 16 | 23 | 3.1 | 58 |  |
| grid-own soft (step15000) | 12-27 23:14 | 15000 | grid/soft | 80% | 2 of 6 | 16 cents, 91% in tune | -68 ms, ±96 ms | -32 | 16 | 23 | 2.7 | 56 |  |
| grid-own soft (step20000) | 12-27 23:27 | 20000 | grid/soft | 60% | 1 of 6 | 13 cents, 91% in tune | -20 ms, ±33 ms | -31 | 16 | 22 | 3.6 | 61 |  |
| own model - invented people round 2 - 1 (original) | 12-27 23:17 |  |  |  |  |  |  | -33 | 13 | 32 | 4.7 | 95 |  |
| own model - invented people round 2 - 2 (altered recording) | 12-27 23:17 |  |  |  |  |  |  | -38 | 16 | 28 | 4.5 | 96 |  |
| own model - invented people round 2 - 3 (altered recording) | 12-27 23:17 |  |  |  |  |  |  | -37 | 15 | 33 | 5.0 | 94 |  |
| own model - invented people round 2 - 4 (altered recording) | 12-27 23:17 |  |  |  |  |  |  | -32 | 11 | 29 | 4.3 | 96 |  |
| demo-breath | 12-27 23:22 |  |  |  |  |  |  | -34 | 4 | 36 | 4.7 | 68 |  |
| DiffSinger alt |  |  | grid/alt | 57% | 4 of 6 | 9 cents, 91% in tune | -17 ms, ±22 ms | -24 | -4 | 49 | 2.8 | 58 |  |
| DiffSinger belt |  |  | grid/belt | 100% | 4 of 6 | 10 cents, 82% in tune | -20 ms, ±22 ms | -21 | -6 | 49 | 3.0 | 73 |  |
| DiffSinger hook |  |  | grid/hook | 100% | 4 of 6 | 10 cents, 91% in tune | -48 ms, ±64 ms | -27 | 7 | 45 | 3.7 | 85 |  |
| DiffSinger man |  |  | grid/man | 100% | 4 of 6 | 9 cents, 73% in tune | -95 ms, ±90 ms | -40 | 12 | 26 | 4.2 | 92 |  |
| DiffSinger soft |  |  | grid/soft | 90% | 4 of 6 | 7 cents, 82% in tune | -20 ms, ±26 ms | -34 | 18 | 31 | 3.2 | 81 |  |
| real singers (92 recordings): 5th to 95th percentile (middle) | | | | | | | | -45 to -30 (-38) | 3 to 26 (16) | 17 to 39 (27) | | | |

How to read it. Rows are in the order they were sung, line by line. steps is what the render's name says: the own model's two parts (the voice and the performance) count their steps separately, so go by the time. words heard: share of the written words a speech recogniser gets back. word endings: of the words that end in a consonant, how many have that consonant in the sound (a small classifier taught on real singers with hand-timed consonants; kinds of consonant it cannot find reliably in real singing are left out and listed as not judged; the DiffSinger rows sing the same words and show what a 4-star take scores). pitch: typical distance of a held note from the written one, and notes within 50 cents. timing: average lateness of vowels against the beat (only where the take's place on the grid is known) and their spread. air: level above 4 kHz against the body below 1 kHz, dB (lower = duller, 'too soft'). low-mid: 150-500 Hz against 1-4 kHz, dB. harmonics over gaps: how far the harmonics stand above the gaps between them, 300-3000 Hz, dB: THE MUD MEASURE (low = smeared or noisy). judge 1-5 is the estimate of the person's stars (rough: see the agreement lines); person is what they said. A render 'beats' another when it has at least 15 points more of the words, at least one more word ending and at least 1 dB more harmonics over gaps. † the file has since been replaced and the row was measured with an earlier version of the word-ending count: it is kept for the record and left out of the comparisons.

The judge 1-5 column is not to be trusted on this model yet: the person has rated only two of its takes, and it gives the muddiest renders its highest marks. Go by words, word endings and mud.

word-ending detector (taught on 600 timed clips of real singers, 2026-12-27 23:00), tested on a singer it never heard (EN-Alto-2): names the kind of sound right in 76% of instants.
  hisses (s z f v th sh) before a pause: found 66% of 44 that were sung, and 10% of 78 that were not (bar 19 ms): counted
  hisses (s z f v th sh) running into the next word: found 87% of 100 that were sung, and 7% of 353 that were not (bar 15 ms): counted
  glides (l r) before a pause: found 14% of 29 that were sung, and 11% of 82 that were not (bar 183 ms): cannot be told, left out of the count
  glides (l r) running into the next word: found 32% of 81 that were sung, and 10% of 323 that were not (bar 29 ms): counted, but a miss proves little: real singers swallow these or the detector misses them
  hums (m n ng) before a pause: found 14% of 43 that were sung, and 10% of 89 that were not (bar 173 ms): cannot be told, left out of the count
  hums (m n ng) running into the next word: found 72% of 160 that were sung, and 10% of 404 that were not (bar 41 ms): counted
  stops (t d k p b g) before a pause: found 44% of 43 that were sung, and 11% of 76 that were not (bar 36 ms): counted, but a miss proves little: real singers swallow these or the detector misses them
  stops (t d k p b g) running into the next word: found 39% of 176 that were sung, and 4% of 324 that were not (bar 15 ms): counted, but a miss proves little: real singers swallow these or the detector misses them
  So a word ending that is found is almost surely there; one that is not found may still be there. Read the count against the DiffSinger rows, which sing the same words.

- steptest-leo: heard "Life is not a dream" for "life is but a dream"; unfinished: but (t); not judged: dream (m); line found 0.43 s into the file
- step5000-leo: heard "Life is not for free" for "life is but a dream"; unfinished: but (t); not judged: dream (m); line found 0.43 s into the file
- step10000-leo: heard "Life is not a dream" for "life is but a dream"; every judged word ending found; not judged: dream (m); line found 0.44 s into the file
- step5000-leo: heard "Life is but a dream" for "life is but a dream"; every judged word ending found; not judged: dream (m); line found 0.42 s into the file
- step15000-leo: heard "Life is but a dream" for "life is but a dream"; every judged word ending found; not judged: dream (m); line found 0.45 s into the file
- step20000-leo: heard "Life is but a dream" for "life is but a dream"; every judged word ending found; not judged: dream (m); line found 0.42 s into the file
- steptest-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d), tonight (t); line found 0.41 s into the file
- step5000-ana: heard "Hold me close to me" for "hold me close tonight"; unfinished: hold (d), tonight (t); line found 0.41 s into the file
- step10000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.43 s into the file
- step5000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.42 s into the file
- step15000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.42 s into the file
- step20000-ana: heard "Hold me close to the light" for "hold me close tonight"; unfinished: hold (d), tonight (t); line found 0.41 s into the file
- grid-own alt (step10000): heard "Oh, we're close tonight, though we're both in the night." for "hold me close tonight don't let go till the light"; unfinished: till (l), light (t); not judged: tonight (t), let (t); line found 1.85 s into the file; against DiffSinger singing the same line: words 30% against 57%, word endings 3 against 4 of 6, air -7 dB, harmonics over gaps -23 dB
- grid-own alt (step5000): heard "Oh we're close tonight, down to the bottom tonight." for "hold me close tonight don't let go till the light"; unfinished: tonight (t), till (l), light (t); not judged: let (t); line found 1.84 s into the file; against DiffSinger singing the same line: words 32% against 57%, word endings 3 against 4 of 6, air -9 dB, harmonics over gaps -15 dB
- grid-own alt (step15000): heard "Oh, we're close tonight! Don't let balls in the night!" for "hold me close tonight don't let go till the light"; unfinished: tonight (t), till (l); not judged: let (t); line found 1.84 s into the file; against DiffSinger singing the same line: words 50% against 57%, word endings 4 against 4 of 6, air -9 dB, harmonics over gaps -14 dB
- grid-own alt (step20000): heard "Oh, we're close tonight. Don't let balls in the night." for "hold me close tonight don't let go till the light"; unfinished: tonight (t), till (l); not judged: let (t); line found 1.85 s into the file; against DiffSinger singing the same line: words 50% against 57%, word endings 4 against 4 of 6, air -10 dB, harmonics over gaps -11 dB
- grid-own belt (step10000): heard "Oh, we've lost a light, don't we both hear the light?" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l), light (t); not judged: tonight (t), let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 29% against 100%, word endings 2 against 4 of 6, air -7 dB, harmonics over gaps -21 dB
- grid-own belt (step5000): heard "Hold me close to life, hold me close to life" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l), light (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 30% against 100%, word endings 2 against 4 of 6, air -7 dB, harmonics over gaps -17 dB
- grid-own belt (step15000): heard "Hold me close to the light Hold me close to the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 45% against 100%, word endings 1 against 4 of 6, air -8 dB, harmonics over gaps -16 dB
- grid-own belt (step20000): heard "Hold me close to the light Hold me close to the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 45% against 100%, word endings 1 against 4 of 6, air -7 dB, harmonics over gaps -14 dB
- early-alto-hook-12k-steps: heard "Hold me close to the light Don't let go of the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l); not judged: let (t); line found 1.80 s into the file; against DiffSinger singing the same line: words 73% against 100%, word endings 3 against 4 of 6, air -8 dB, harmonics over gaps -8 dB
- grid-own hook (step10000): heard "Hold me close tonight, talk to me boldly tonight." for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l), light (t); not judged: tonight (t), let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 42% against 100%, word endings 2 against 4 of 6, air -7 dB, harmonics over gaps -16 dB
- grid-own hook (step5000): heard "Oh we're close tonight, close my balls in the night" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l), light (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 30% against 100%, word endings 2 against 4 of 6, air -7 dB, harmonics over gaps -9 dB
- grid-own hook (step15000): heard "Hold me close tonight, don't let go tonight" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 78% against 100%, word endings 3 against 4 of 6, air -7 dB, harmonics over gaps -9 dB
- grid-own hook (step20000): heard "Hold me close to the light Don't let go to the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 73% against 100%, word endings 3 against 4 of 6, air -7 dB, harmonics over gaps -8 dB
- steered-to-a-techno-track-hook-with-harmony-and-double-1: heard "Hold me close tonight Don't let go from the line" for "hold me close tonight don't let go till the light"
- steered-to-a-techno-track-hook-alone-with-a-click-on-eve: heard "Hold me close tonight, don't let go until I lie" for "hold me close tonight don't let go till the light"
- grid-own man (step10000): heard "Hold me close, don't lie Don't let go in the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), don't (t), till (l), light (t); not judged: tonight (t), let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 76% against 100%, word endings 1 against 4 of 6, air -1 dB, harmonics over gaps -14 dB
- grid-own man (step5000): heard "Hold me close tonight Don't let go of the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 90% against 100%, word endings 1 against 4 of 6, air -1 dB, harmonics over gaps -13 dB
- grid-own man (step15000): heard "Hold me close tonight Don't let go of the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 90% against 100%, word endings 1 against 4 of 6, air -1 dB, harmonics over gaps -12 dB
- grid-own man (step20000): heard "Hold me close tonight, don't let go in the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 90% against 100%, word endings 1 against 4 of 6, air -2 dB, harmonics over gaps -11 dB
- early-alto-soft-12k-steps: heard "Hold me close the light Hold me close the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.80 s into the file; against DiffSinger singing the same line: words 50% against 90%, word endings 1 against 4 of 6, air +1 dB, harmonics over gaps -10 dB
- grid-own soft (step10000): heard "Hold me close tonight Don't I pull you to lie?" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l), light (t); not judged: tonight (t), let (t); line found 1.80 s into the file; against DiffSinger singing the same line: words 50% against 90%, word endings 2 against 4 of 6, air +5 dB, harmonics over gaps -8 dB
- grid-own soft (step5000): heard "Hold me close tonight Don't let both of you lie" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l), light (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 60% against 90%, word endings 2 against 4 of 6, air +3 dB, harmonics over gaps -9 dB
- grid-own soft (step15000): heard "Hold me close tonight Don't let go of your light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l), light (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 80% against 90%, word endings 2 against 4 of 6, air +3 dB, harmonics over gaps -9 dB
- grid-own soft (step20000): heard "Hold me close tonight Hold me close, you're the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 60% against 90%, word endings 1 against 4 of 6, air +3 dB, harmonics over gaps -10 dB
- DiffSinger alt: heard "Hold me close to light, don't let go of your delight" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t)
- DiffSinger belt: heard "Hold me close tonight Don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t)
- DiffSinger hook: heard "Hold me close tonight Don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t)
- DiffSinger man: heard "Hold me close tonight Don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t)
- DiffSinger soft: heard "Hold me close tonight. Don't let go to the light." for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t)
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

<!-- sweep -->
## Render settings of the own model's current checkpoint (`judge.py sweep`, 2026-12-27 23:29)

**Against the checkpoint swept before it (step6000, 23:23), default settings: words heard 80% to 74% (about the same); word endings 2.33 of 6 to 2 of 6 (about the same); mud (harmonics over the gaps) 37 to 38 dB (about the same). Does not beat it on all three.** Best setting against its best setting (`sharp=2.5`): words heard 81% to 74% (about the same); word endings 2.67 of 6 to 2.33 of 6 (about the same); mud (harmonics over the gaps) 38 to 38 dB (about the same).

Checkpoint: step 7000 of `models/own/ckpt/acoustic.pt` (a copy taken at 23:18). Line: `hook` of `scores/grid.txt`, each setting sung with 3 seeds and averaged (words heard also shows the lowest and highest seed). Each setting was moved alone away from the model's default, then the best of each were sung together. Best first: ordered by the sum of ranks on words heard, word endings and harmonics over gaps (mud).

| setting | words heard | word endings | pitch | timing | air | low-mid | harmonics over gaps | judge 1-5 | fools 0-100 | rank sum |
|---|---|---|---|---|---|---|---|---|---|---|
| `sharp=1.5` | 74% (60% to 90%) | 2.33 of 6 | 13 cents, 88% in tune | -56 ms, ±76 ms | -33 | 5 | 38 | 3.5 | 64 | 12.0 |
| `life=1.5` | 74% (60% to 90%) | 2.33 of 6 | 13 cents, 91% in tune | -57 ms, ±78 ms | -33 | 5 | 38 | 3.6 | 63 | 13.0 |
| `sharp=2.5` | 71% (60% to 90%) | 2.33 of 6 | 14 cents, 88% in tune | -55 ms, ±78 ms | -32 | 4 | 39 | 3.5 | 68 | 14.5 |
| `depth=0.3` | 77% (61% to 90%) | 2.33 of 6 | 13 cents, 91% in tune | -56 ms, ±75 ms | -34 | 6 | 37 | 3.3 | 49 | 14.5 |
| `depth=0` | 93% (90% to 100%) | 2 of 6 | 14 cents, 91% in tune | -54 ms, ±73 ms | -36 | 6 | 37 | 3.3 | 38 | 17.0 |
| `steps=12` | 74% (60% to 90%) | 2 of 6 | 13 cents, 88% in tune | -58 ms, ±76 ms | -34 | 6 | 38 | 3.5 | 63 | 18.5 |
| `default` | 74% (60% to 90%) | 2 of 6 | 13 cents, 88% in tune | -58 ms, ±76 ms | -34 | 6 | 38 | 3.5 | 63 | 19.5 |
| `steps=48` | 74% (60% to 90%) | 2 of 6 | 13 cents, 88% in tune | -58 ms, ±76 ms | -34 | 6 | 38 | 3.5 | 63 | 20.5 |
| `depth=0.7` | 43% (22% to 60%) | 2 of 6 | 13 cents, 88% in tune | -55 ms, ±74 ms | -33 | 5 | 39 | 3.6 | 71 | 21.0 |
| `depth=0.3 sharp=1.5 steps=12 life=1.5` | 65% (35% to 90%) | 2.67 of 6 | 11 cents, 94% in tune | -40 ms, ±51 ms | -33 | 5 | 37 | 3.0 | 54 | 21.0 |
| `life=0.5` | 74% (60% to 90%) | 1.67 of 6 | 13 cents, 88% in tune | -44 ms, ±63 ms | -34 | 6 | 36 | 3.4 | 64 | 28.5 |
| `clarity=1.5` | 65% (48% to 74%) | 1.33 of 6 | 13 cents, 88% in tune | -70 ms, ±77 ms | -33 | 6 | 37 | 3.6 | 65 | 34.5 |
| `clarity=3` | 14% (0% to 24%) | 1.33 of 6 | 13 cents, 91% in tune | -60 ms, ±64 ms | -32 | 7 | 35 | 3.5 | 59 | 38.5 |
| DiffSinger, the same line (the 4-star bar) | 100% | 4 of 6 | 10 cents, 91% in tune | -48 ms, ±64 ms | -27 | 7 | 45 | 3.7 | 85 |  |
| the last take of the own model the person rated (early-alto-hook-12k-steps: 2 stars) | 73% | 3 of 6 | 6 cents, 100% in tune | -65 ms, ±82 ms | -35 | 7 | 37 | 2.3 | 34 |  |

Best setting: `sharp=1.5` (its best-understood render: `models/judge/sweep/step7000/hook sharp=1.5 seed3.wav`). Against the default: words heard 74% to 74% (about the same); word endings 2 of 6 to 2.33 of 6 (about the same); mud (harmonics over the gaps) 38 to 38 dB (about the same).
Against the last take the person rated on this line: words heard 73% to 74% (about the same); word endings 3 of 6 to 2.33 of 6 (worse); mud (harmonics over the gaps) 37 to 38 dB (about the same). Does not beat it on all three: not worth their ears yet.

Read it with care: 3 seeds per setting. The same checkpoint and settings give 'words heard' anywhere in the range shown, so a difference smaller than that range between two settings is chance; trust a setting only when it wins by more, or wins again on the next checkpoint. On these averages 'better' means at least 10 points more of the words, half a word ending more, 1 dB more harmonics over gaps. How the columns are measured is under the progress table.
<!-- /sweep -->
