# The judge (`tools/judge.py`)

Running notes. A fresh agent can continue from this file alone. Last full update: 2026-12-27 23:35.

## What it is for now

It is the scoreboard for the studio's own singing model (`tools/own.py`), so the person's ears are spent only on takes worth hearing:

- `python tools/judge.py progress`: one row for every render the own model makes (words heard, word endings, pitch, timing, tone and mud, the judge's estimate, the person's stars), and at the top whether the newest render beats the one before it on words, word endings and mud. A minute; only new files are measured.
- `python tools/judge.py sweep`: sings the hook of `scores/grid.txt` with the current checkpoint over a small grid of its render settings (depth, sharp, clarity, steps, life), three seeds each, and says which settings are best and whether this checkpoint beats the last one swept. About six minutes at low priority.

Both write their table into this file (the two sections below) and add one line to `research/voice/LOG.md` when they measured something new.

## Verdict so far, plainly

- **The own model is not ahead of the take the person gave 2 stars yet.** Hook, default settings, three seeds, acoustic step 7000: 74% of the words heard, 2 of 6 word endings, harmonics 38 dB over the gaps. The old model's take they gave 2: 73%, 3 of 6, 37 dB. DiffSinger on the same line (the 4-star bar): 100%, 4 of 6, 45 dB. Step 6000 to step 7000 did not move any of the three beyond chance.
- **Which word endings it drops.** In all 17 grid renders of the own model measured so far (five sounds, old and new model) the t that ends "tonight" before the rest is missing; the t of "light" is missing in 12 and the t of "don't" in 7. DiffSinger has all three on all five sounds. That is the person's "doesn't finish the consonants at the end of words", located: the phrase-final t.
- **Render settings (two sweeps agree):** lower `depth` gives more words (depth 0: 90 to 93% on every seed; default .5: 74 to 80%; .7: 36 to 43%) at the same word endings and mud; `clarity` above 0 loses words (3: 14 to 25%; 1.5: 65%) and finds no more word endings; `steps` 12, 24 and 48 measure the same within chance; `sharp` and `life` do nothing beyond chance, and `sharp` does nothing at all at depth 0 (the files are identical). No setting brings the word endings or the mud near DiffSinger: that has to come from training.
- **One render is a noisy measurement.** The same acoustic checkpoint and settings gave 30% and 60% of the words four minutes apart (only the performance model had moved on), and 60 to 90% across three seeds. So a single checkpoint render "beating" the last is weak evidence; the sweep's three-seed averages are the number to act on.
- **The judge's 1-5 estimate does not predict the person on a kind of voice they have not rated.** A whole approach held out: rank agreement +0.27 (1 = their order, 0 = chance), off by 1.0 stars. On a new take of an approach they have rated: +0.66, off by 0.7 stars: rough. On the own model it is not to be trusted: it gives the muddiest renders (the man's line: 12 to 16 dB of harmonics over gaps, 1 word ending of 6) 5.0.
- **The frozen forecasts failed.** 35 takes were forecast before the person rated them: rank agreement +0.22, off by 1.1 stars, 19 of 35 within one star, 17 of 35 on the right side of 4 (a coin). By approach (takes, forecast, person): DiffSinger 17, 2.5, 3.6; Seed-VC 6, 3.7, 2.3; cast voices 3, 1.7, 4.0; vocoder controls 5, 4.7, 5.0; ACE-Step 2, 1.9, 2.0; SoulX 2, 2.2, 2.0. Biggest misses: `reskinned/seed-m1-low` 4.5 against 2; `voices/wren-soft-breathy-indie-voice`, `voices/gloria-powerful-gospel-belter`, `voices/bruno-deep-bass-older-man` 1.6 to 1.8 against 4; the steering takes about 2 against 4. Fourteen more forecasts are frozen and waiting for ratings (`research/voice/notes/judge-forecasts.json`).
- **Tone numbers are checks, not a humanness score.** Across the 82 rated takes none of them follows the person's stars (harmonics over gaps +0.10, air -0.08, low-mid -0.05). They are on the scoreboard because the person named these faults in this model ("too soft", "way muddier"), and they do separate its early checkpoints (6 to 14 dB) from its later ones (35 to 38) and from DiffSinger (45).
- **It leaned on one room, less now.** Real singing from another corpus (GTSinger, 54 clips, 9 singers, 4 languages), judged by a model shown none of it: middle 58 of 100 against 90 for singers it knows the room of; 22% pass as real. With it in training the singers are held out in turn.

## How the scoreboard measures

- **words heard**: speech-to-text (faster-whisper small, in the repo's own environment) against the written words.
- **word endings**: a small classifier (`models/judge/coda-v1.pkl`) says for every 5 ms whether the sound is silence, a vowel, a stop, a hiss, a hum, a glide or an h. It was taught on 600 clips of three real singers whose consonants were timed by hand (GTSinger English) and tested on a singer it never heard. Between the vowel of a word's last syllable and the next word's vowel the sound has to pass through the written consonants in order; the ms of the closing consonant's own kind of sound is the evidence, and the bar for "there" is what 9 in 10 unsung ones stay under. On the unheard singer it finds 87% of hisses and 72% of hums that run into the next word, 66% of hisses before a pause, but only 39 to 44% of stops and 32% of glides (false alarms 4 to 11%); hums and glides before a pause cannot be told and are left out. So: an ending that is found is almost surely there; one that is not found may still be there. Read the count against the DiffSinger rows, which sing the same words: 4 of 6 on every sound of the grid, missing only the d of "hold" and the l of "till" (which the own model's renders miss too, so those two say nothing). When the next word opens with the same kind of sound ("let go") the ending is not judged.
- **pitch**: the middle of every written note against the sung pitch; **timing**: where each vowel starts against the beat. A take that does not sing the written notes at the written tempo (another key, tempo or arrangement) keeps only its words and tone.
- **mud**: harmonics over gaps, 300 to 3000 Hz: how far the harmonics stand above the gaps between them. Real singers 17 to 39 dB (middle 27), DiffSinger 26 to 49, the own model 6 to 38. **air**: above 4 kHz against below 1 kHz. **low-mid**: 150-500 Hz against 1-4 kHz.
- "Beats": one render against another needs 15 points more of the words, one more word ending and 1 dB more harmonics over gaps; three-seed averages need 10 points, half an ending, 1 dB.
- Which render is which checkpoint: `models/own/renders/stepN-ana.wav` and `-leo.wav` sing the two lines of `scores/first.txt`; `sounds/grid-own/*.wav` are the newest grid renders (named after the last tag in `models/own/logs/renders.log`); takes under `auditions/own-model/` named hook, soft, belt, alt or man are measured against that sound of `scores/grid.txt`. The own model's two parts count steps separately and both name renders `stepN`, so go by the time column. Rows of files that were since replaced stay in `research/voice/notes/judge-progress.json`; sweeps in `research/voice/notes/judge-sweeps.json`.

<!-- progress -->
## The own model, checkpoint by checkpoint (`judge.py progress`, 2026-12-28 04:44)

No render of the own model beats the one before it on words, word endings and mud together: nothing new for the person to hear yet. Not ahead on all three of a take the person has already rated on: grid/hook (grid-own hook (04:43) against early-alto-hook-12k-steps, which the person gave 2). (Each row is one render, and one render's words move by 15 points or more by chance: `judge.py sweep` sings the hook three times per setting and compares checkpoints on the averages.)

- first/low: step30000-perf20000-leo (03:53) against the render before it (step17000-perf35000-leo, 02:47): words heard 100% to 91% (about the same); word endings 3 of 3 to 2 of 3 (worse); mud (harmonics over the gaps) 9 to 12 dB (better). Does not beat it on all three.
- first/solo: step30000-perf20000-ana (03:52) against the render before it (step17000-perf35000-ana, 02:47): words heard 60% to 100% (better); word endings 2 of 3 to 2 of 3 (about the same); mud (harmonics over the gaps) 35 to 35 dB (about the same). Does not beat it on all three.
- grid/alt: grid-own alt (04:43) (04:43) against the render before it (grid-own alt (step17000-perf35000), 02:48): words heard 70% to 76% (about the same); word endings 5 of 6 to 4 of 6 (worse); mud (harmonics over the gaps) 38 to 51 dB (better). Does not beat it on all three.
- grid/belt: grid-own belt (04:43) (04:43) against the render before it (grid-own belt (step17000-perf35000), 02:49): words heard 76% to 76% (about the same); word endings 3 of 6 to 3 of 6 (about the same); mud (harmonics over the gaps) 36 to 46 dB (better). Does not beat it on all three.
- grid/hook: grid-own hook (04:43) (04:43) against the render before it (grid-own hook (step17000-perf35000), 02:48): words heard 100% to 76% (worse); word endings 5 of 6 to 4 of 6 (worse); mud (harmonics over the gaps) 40 to 47 dB (better). Does not beat it on all three. Against the last one the person rated (early-alto-hook-12k-steps, 2 stars): words heard 73% to 76% (about the same); word endings 3 of 6 to 4 of 6 (better); mud (harmonics over the gaps) 37 to 47 dB (better).
- grid/man: grid-own man (04:43) (04:43) against the render before it (grid-own man (step17000-perf35000), 02:49): words heard 90% to 90% (about the same); word endings 3 of 6 to 4 of 6 (better); mud (harmonics over the gaps) 19 to 29 dB (better). Does not beat it on all three.
- grid/soft: grid-own soft (04:43) (04:43) against the render before it (grid-own soft (step17000-perf35000), 02:49): words heard 100% to 86% (about the same); word endings 3 of 6 to 3 of 6 (about the same); mud (harmonics over the gaps) 24 to 30 dB (better). Does not beat it on all three. Against the last one the person rated (early-alto-soft-12k-steps, 3 stars): words heard 50% to 86% (better); word endings 1 of 6 to 3 of 6 (better); mud (harmonics over the gaps) 22 to 30 dB (better).

| take | sung at | steps | line | words heard | word endings | pitch | timing | air | low-mid | harmonics over gaps | judge 1-5 | fools 0-100 | person |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steptest-leo | 12-27 22:40 |  | first/low | 80% | 2 of 3 | 24 cents, 80% in tune | ±36 ms | -47 | 37 | 6 | 4.4 | 45 |  |
| step5000-leo † | 12-27 22:46 | 5000 | first/low | 40% | 2 of 3 | 23 cents, 80% in tune | ±37 ms | -48 | 38 | 6 | 4.7 | 42 |  |
| step10000-leo | 12-27 22:58 | 10000 | first/low | 80% | 3 of 3 | 28 cents, 80% in tune | ±40 ms | -42 | 25 | 7 | 4.3 | 88 |  |
| step5000-leo | 12-27 23:05 | 5000 | first/low | 100% | 3 of 3 | 19 cents, 80% in tune | ±43 ms | -41 | 25 | 8 | 4.7 | 90 |  |
| step15000-leo | 12-27 23:14 | 15000 | first/low | 100% | 3 of 3 | 19 cents, 80% in tune | ±41 ms | -40 | 25 | 8 | 4.5 | 91 |  |
| step20000-leo | 12-27 23:27 | 20000 | first/low | 100% | 3 of 3 | 11 cents, 80% in tune | ±38 ms | -40 | 23 | 9 | 4.3 | 90 |  |
| step10000-leo | 12-27 23:36 | 10000 | first/low | 33% | 3 of 3 | 12 cents, 100% in tune | ±29 ms | -42 | 26 | 9 | 4.4 | 80 |  |
| step15000-leo | 12-28 00:02 | 15000 | first/low | 33% | 3 of 3 | 10 cents, 100% in tune | ±30 ms | -44 | 27 | 9 | 3.5 | 71 |  |
| step18000-perf25000-leo | 12-28 00:30 | 18000 | first/low | 33% | 3 of 3 | 11 cents, 100% in tune | ±30 ms | -43 | 27 | 9 | 3.7 | 64 |  |
| step20000-perf20000-leo | 12-28 00:45 | 20000 | first/low | 33% | 3 of 3 | 11 cents, 100% in tune | ±29 ms | -41 | 23 | 11 | 3.2 | 43 |  |
| step17000-perf30000-leo | 12-28 00:50 | 17000 | first/low | 100% | 3 of 3 | 11 cents, 100% in tune | ±31 ms | -42 | 26 | 10 | 4.4 | 75 |  |
| step25000-perf20000-leo | 12-28 02:19 | 25000 | first/low | 91% | 2 of 3 | 11 cents, 100% in tune | ±33 ms | -43 | 28 | 12 | 3.8 | 34 |  |
| step23000-perf20000-leo | 12-28 02:28 | 23000 | first/low | 91% | 2 of 3 | 12 cents, 100% in tune | ±33 ms | -42 | 26 | 11 | 4.4 | 42 |  |
| step17000-perf35000-leo | 12-28 02:47 | 17000 | first/low | 100% | 3 of 3 | 12 cents, 100% in tune | ±32 ms | -43 | 26 | 9 | 4.5 | 64 |  |
| step30000-perf20000-leo | 12-28 03:53 | 30000 | first/low | 91% | 2 of 3 | 11 cents, 100% in tune | ±33 ms | -44 | 29 | 12 | 4.4 | 52 |  |
| steptest-ana | 12-27 22:40 |  | first/solo | 100% | 1 of 3 | 10 cents, 80% in tune | ±44 ms | -30 | 16 | 14 | 3.8 | 45 |  |
| step5000-ana † | 12-27 22:46 | 5000 | first/solo | 67% | 1 of 3 | 9 cents, 100% in tune | ±50 ms | -30 | 16 | 14 | 3.5 | 47 |  |
| step10000-ana | 12-27 22:57 | 10000 | first/solo | 100% | 2 of 3 | 4 cents, 100% in tune | ±57 ms | -34 | 9 | 29 | 3.3 | 55 |  |
| step5000-ana | 12-27 23:05 | 5000 | first/solo | 100% | 2 of 3 | 4 cents, 100% in tune | ±41 ms | -33 | 6 | 34 | 3.6 | 67 |  |
| step15000-ana | 12-27 23:14 | 15000 | first/solo | 100% | 2 of 3 | 7 cents, 100% in tune | ±44 ms | -33 | 5 | 35 | 3.6 | 70 |  |
| step20000-ana | 12-27 23:27 | 20000 | first/solo | 60% | 1 of 3 | 6 cents, 100% in tune | ±45 ms | -33 | 5 | 36 | 3.4 | 76 |  |
| step10000-ana | 12-27 23:36 | 10000 | first/solo | 60% | 1 of 3 | 2 cents, 100% in tune | ±27 ms | -32 | 5 | 35 | 3.6 | 74 |  |
| step15000-ana | 12-28 00:02 | 15000 | first/solo | 60% | 2 of 3 | 2 cents, 100% in tune | ±27 ms | -31 | 5 | 36 | 3.4 | 76 |  |
| step18000-perf25000-ana | 12-28 00:30 | 18000 | first/solo | 60% | 2 of 3 | 6 cents, 100% in tune | ±48 ms | -32 | 6 | 34 | 3.8 | 65 |  |
| step20000-perf20000-ana | 12-28 00:45 | 20000 | first/solo | 100% | 2 of 3 | 2 cents, 100% in tune | ±26 ms | -33 | 6 | 34 | 3.6 | 67 |  |
| step17000-perf30000-ana | 12-28 00:50 | 17000 | first/solo | 100% | 2 of 3 | 5 cents, 100% in tune | ±24 ms | -32 | 6 | 36 | 3.8 | 71 |  |
| step25000-perf20000-ana | 12-28 02:19 | 25000 | first/solo | 100% | 2 of 3 | 3 cents, 100% in tune | ±46 ms | -34 | 6 | 34 | 4.3 | 56 |  |
| step23000-perf20000-ana | 12-28 02:27 | 23000 | first/solo | 100% | 2 of 3 | 1 cents, 100% in tune | ±44 ms | -34 | 7 | 34 | 4.2 | 58 |  |
| step17000-perf35000-ana | 12-28 02:47 | 17000 | first/solo | 60% | 2 of 3 | 4 cents, 100% in tune | ±26 ms | -33 | 6 | 35 | 3.8 | 63 |  |
| step30000-perf20000-ana | 12-28 03:52 | 30000 | first/solo | 100% | 2 of 3 | 2 cents, 100% in tune | ±55 ms | -33 | 6 | 35 | 4.0 | 62 |  |
| grid-own alt (step10000) † | 12-27 22:58 | 10000 | grid/alt | 30% | 3 of 5 | 14 cents, 91% in tune | -34 ms, ±33 ms | -31 | 7 | 26 | 2.3 | 31 |  |
| grid-own alt (step5000) | 12-27 23:05 | 5000 | grid/alt | 32% | 3 of 6 | 19 cents, 91% in tune | -30 ms, ±34 ms | -33 | 2 | 34 | 2.7 | 36 |  |
| grid-own alt (step15000) | 12-27 23:14 | 15000 | grid/alt | 50% | 4 of 6 | 17 cents, 91% in tune | -31 ms, ±34 ms | -33 | -0 | 35 | 2.8 | 29 |  |
| grid-own alt (step20000) | 12-27 23:27 | 20000 | grid/alt | 50% | 4 of 6 | 13 cents, 91% in tune | -21 ms, ±18 ms | -34 | -2 | 38 | 3.0 | 30 |  |
| grid-own alt (step17000-perf35000) | 12-28 02:48 | 17000 | grid/alt | 70% | 5 of 6 | 6 cents, 100% in tune | -42 ms, ±61 ms | -36 | -3 | 38 | 2.9 | 32 |  |
| grid-own alt (04:43) | 12-28 04:43 |  | grid/alt | 76% | 4 of 6 | 15 cents, 100% in tune | -42 ms, ±64 ms | -31 | -9 | 51 | 3.5 | 50 |  |
| grid-own belt (step10000) † | 12-27 22:58 | 10000 | grid/belt | 29% | 2 of 5 | 13 cents, 91% in tune | -19 ms, ±34 ms | -28 | 10 | 27 | 3.2 | 69 |  |
| grid-own belt (step5000) | 12-27 23:05 | 5000 | grid/belt | 30% | 2 of 6 | 12 cents, 91% in tune | -21 ms, ±25 ms | -28 | 8 | 32 | 3.5 | 71 |  |
| grid-own belt (step15000) | 12-27 23:14 | 15000 | grid/belt | 45% | 1 of 6 | 19 cents, 91% in tune | -61 ms, ±81 ms | -29 | 7 | 33 | 3.4 | 69 |  |
| grid-own belt (step20000) | 12-27 23:27 | 20000 | grid/belt | 45% | 1 of 6 | 15 cents, 91% in tune | -18 ms, ±23 ms | -28 | 6 | 34 | 3.2 | 68 |  |
| grid-own belt (step17000-perf35000) | 12-28 02:49 | 17000 | grid/belt | 76% | 3 of 6 | 7 cents, 100% in tune | -48 ms, ±63 ms | -30 | 8 | 36 | 3.5 | 66 |  |
| grid-own belt (04:43) | 12-28 04:43 |  | grid/belt | 76% | 3 of 6 | 9 cents, 100% in tune | -17 ms, ±18 ms | -25 | -5 | 46 | 3.3 | 75 |  |
| early-alto-hook-12k-steps | 12-27 22:22 | 12000 | grid/hook | 73% | 3 of 6 | 6 cents, 100% in tune | -65 ms, ±82 ms | -35 | 7 | 37 | 2.3 | 34 | 2 |
| grid-own hook (step10000) † | 12-27 22:58 | 10000 | grid/hook | 42% | 2 of 5 | 13 cents, 91% in tune | -7 ms, ±37 ms | -35 | 13 | 29 | 3.4 | 58 |  |
| grid-own hook (step5000) | 12-27 23:05 | 5000 | grid/hook | 30% | 2 of 6 | 12 cents, 91% in tune | -37 ms, ±43 ms | -34 | 8 | 35 | 3.3 | 56 |  |
| grid-own hook (step15000) | 12-27 23:14 | 15000 | grid/hook | 78% | 3 of 6 | 12 cents, 91% in tune | -14 ms, ±18 ms | -35 | 8 | 36 | 3.0 | 52 |  |
| grid-own hook (step20000) | 12-27 23:27 | 20000 | grid/hook | 73% | 3 of 6 | 16 cents, 91% in tune | -62 ms, ±85 ms | -34 | 7 | 37 | 3.3 | 60 |  |
| 15k-steps-hook-woman | 12-28 00:07 | 15000 | grid/hook | 86% | 4 of 6 | 11 cents, 100% in tune | -16 ms, ±22 ms | -33 | 9 | 39 | 3.3 | 72 |  |
| 15k-steps-hook-sung-softly-woman | 12-28 00:07 | 15000 | grid/hook | 70% | 3 of 6 | 5 cents, 100% in tune | -69 ms, ±98 ms | -31 | 16 | 23 | 3.0 | 54 |  |
| hook-alto-15k-steps | 12-28 00:10 | 15000 | grid/hook | 100% | 4 of 6 | 11 cents, 100% in tune | -76 ms, ±82 ms | -33 | 3 | 39 | 3.4 | 65 |  |
| grid-own hook (step17000-perf35000) | 12-28 02:48 | 17000 | grid/hook | 100% | 5 of 6 | 12 cents, 100% in tune | -39 ms, ±60 ms | -34 | 9 | 40 | 3.5 | 60 |  |
| grid-own hook (04:43) | 12-28 04:43 |  | grid/hook | 76% | 4 of 6 | 12 cents, 100% in tune | -20 ms, ±28 ms | -31 | 2 | 47 | 3.3 | 68 |  |
| steered-to-a-techno-track-hook-with-harmony-and-double-1 | 12-27 23:26 |  | grid/hook (the words only: sung in another key, tempo or arrangement) | 80% |  |  |  | -25 | 14 | 14 | 2.5 | 35 | 1 |
| steered-to-a-techno-track-hook-alone-with-a-click-on-eve | 12-27 23:26 |  | grid/hook (the words only: sung in another key, tempo or arrangement) | 70% |  |  |  | -33 | 7 | 28 | 4.1 | 72 | 2 |
| grid-own man (step10000) † | 12-27 22:58 | 10000 | grid/man | 76% | 1 of 5 | 15 cents, 91% in tune | -40 ms, ±56 ms | -41 | 25 | 12 | 5.0 | 92 |  |
| grid-own man (step5000) | 12-27 23:05 | 5000 | grid/man | 90% | 1 of 6 | 10 cents, 91% in tune | -73 ms, ±80 ms | -41 | 25 | 14 | 5.0 | 94 |  |
| grid-own man (step15000) | 12-27 23:14 | 15000 | grid/man | 90% | 1 of 6 | 12 cents, 91% in tune | -67 ms, ±82 ms | -41 | 25 | 15 | 5.0 | 93 |  |
| grid-own man (step20000) | 12-27 23:27 | 20000 | grid/man | 90% | 1 of 6 | 8 cents, 91% in tune | -63 ms, ±67 ms | -41 | 24 | 16 | 5.0 | 94 |  |
| 15k-steps-hook-man | 12-28 00:07 | 15000 | grid/man | 90% | 2 of 6 | 8 cents, 100% in tune | -52 ms, ±69 ms | -42 | 25 | 20 | 5.0 | 94 |  |
| hook-man-16k-steps | 12-28 00:10 | 16000 | grid/man | 100% | 3 of 6 | 7 cents, 100% in tune | -47 ms, ±67 ms | -42 | 25 | 18 | 5.0 | 91 |  |
| grid-own man (step17000-perf35000) | 12-28 02:49 | 17000 | grid/man | 90% | 3 of 6 | 9 cents, 100% in tune | -16 ms, ±18 ms | -43 | 25 | 19 | 4.6 | 77 |  |
| grid-own man (04:43) | 12-28 04:43 |  | grid/man | 90% | 4 of 6 | 10 cents, 100% in tune | -46 ms, ±71 ms | -44 | 25 | 29 | 4.3 | 93 |  |
| early-alto-soft-12k-steps | 12-27 22:22 | 12000 | grid/soft | 50% | 1 of 6 | 7 cents, 100% in tune | -88 ms, ±89 ms | -33 | 19 | 22 | 2.8 | 63 | 3 |
| grid-own soft (step10000) † | 12-27 22:58 | 10000 | grid/soft | 50% | 2 of 5 | 10 cents, 91% in tune | -60 ms, ±81 ms | -29 | 15 | 23 | 2.8 | 52 |  |
| grid-own soft (step5000) | 12-27 23:05 | 5000 | grid/soft | 60% | 2 of 6 | 12 cents, 91% in tune | -44 ms, ±85 ms | -31 | 16 | 23 | 3.1 | 58 |  |
| grid-own soft (step15000) | 12-27 23:14 | 15000 | grid/soft | 80% | 2 of 6 | 16 cents, 91% in tune | -68 ms, ±96 ms | -32 | 16 | 23 | 2.7 | 56 |  |
| grid-own soft (step20000) | 12-27 23:27 | 20000 | grid/soft | 60% | 1 of 6 | 13 cents, 91% in tune | -20 ms, ±33 ms | -31 | 16 | 22 | 3.6 | 61 |  |
| grid-own soft (step17000-perf35000) | 12-28 02:49 | 17000 | grid/soft | 100% | 3 of 6 | 6 cents, 100% in tune | -60 ms, ±82 ms | -31 | 15 | 24 | 3.4 | 60 |  |
| grid-own soft (04:43) | 12-28 04:43 |  | grid/soft | 86% | 3 of 6 | 7 cents, 100% in tune | -17 ms, ±29 ms | -32 | 13 | 30 | 3.5 | 75 |  |
| own model - invented people round 2 - 1 (original) | 12-27 23:17 |  |  |  |  |  |  | -33 | 13 | 32 | 4.7 | 95 |  |
| own model - invented people round 2 - 2 (altered recording) | 12-27 23:17 |  |  |  |  |  |  | -38 | 16 | 28 | 4.5 | 96 |  |
| own model - invented people round 2 - 3 (altered recording) | 12-27 23:17 |  |  |  |  |  |  | -37 | 15 | 33 | 5.0 | 94 |  |
| own model - invented people round 2 - 4 (altered recording) | 12-27 23:17 |  |  |  |  |  |  | -32 | 11 | 29 | 4.3 | 96 |  |
| demo-breath | 12-27 23:22 |  |  |  |  |  |  | -34 | 4 | 36 | 4.7 | 68 |  |
| resynth-0 | 12-27 23:39 |  |  |  |  |  |  | -32 | 19 | 24 | 3.8 | 87 |  |
| resynth-1 | 12-27 23:39 |  |  |  |  |  |  | -41 | 25 | 18 | 3.2 | 66 |  |
| resynth-2 | 12-27 23:39 |  |  |  |  |  |  | -36 | 13 | 33 | 5.0 | 86 |  |
| one-line-breath-low-then-high-16k-steps | 12-28 00:10 | 16000 |  |  |  |  |  | -31 | 6 | 39 | 3.8 | 60 |  |
| own model - invented people round 3 - 1 (the real tenor, original) | 12-28 00:10 |  |  |  |  |  |  | -42 | 14 | 34 | 5.0 | 96 |  |
| own model - invented people round 3 - 2 (an invented man, lower than him) | 12-28 00:11 |  |  |  |  |  |  | -39 | 12 | 31 | 4.8 | 93 |  |
| own model - invented people round 3 - 3 (an invented man, higher than him) | 12-28 00:11 |  |  |  |  |  |  | -37 | 10 | 35 | 4.8 | 93 |  |
| own model - invented people round 3 - 4 (a man made from a woman) | 12-28 00:11 |  |  |  |  |  |  | -38 | 22 | 16 | 3.7 | 77 |  |
| own model - invented people round 3 - 5 (a woman made from the tenor) | 12-28 00:11 |  |  |  |  |  |  | -31 | 13 | 36 | 5.0 | 94 |  |
| own model - invented people round 3 - 6 (a woman made from a woman, as different as the rule allows) | 12-28 00:12 |  |  |  |  |  |  | -31 | 20 | 19 | 4.5 | 91 |  |
| my-booty-shake-a-as-tuned-17k-steps | 12-28 00:14 | 17000 |  |  |  |  |  | -31 | 7 | 38 | 5.0 | 83 |  |
| my-booty-shake-b-steadier-notes-17k-steps | 12-28 00:14 | 17000 |  |  |  |  |  | -32 | 8 | 38 | 4.7 | 81 |  |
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
- step10000-leo: heard "And I feel it's not a dream" for "life is but a dream"; every judged word ending found; not judged: dream (m); line found 0.42 s into the file
- step15000-leo: heard "And I feel it's not a dream" for "life is but a dream"; every judged word ending found; not judged: dream (m); line found 0.48 s into the file
- step18000-perf25000-leo: heard "And I feel it's not a dream" for "life is but a dream"; every judged word ending found; not judged: dream (m); line found 0.45 s into the file
- step20000-perf20000-leo: heard "And I feel it's not a dream" for "life is but a dream"; every judged word ending found; not judged: dream (m); line found 0.49 s into the file
- step17000-perf30000-leo: heard "Life is but a dream" for "life is but a dream"; every judged word ending found; not judged: dream (m); line found 0.49 s into the file
- step25000-perf20000-leo: heard "My life is but a dream" for "life is but a dream"; unfinished: but (t); not judged: dream (m); line found 0.51 s into the file
- step23000-perf20000-leo: heard "My life is but a dream" for "life is but a dream"; unfinished: but (t); not judged: dream (m); line found 0.50 s into the file
- step17000-perf35000-leo: heard "Life is but a dream" for "life is but a dream"; every judged word ending found; not judged: dream (m); line found 0.49 s into the file
- step30000-perf20000-leo: heard "My life is but a dream" for "life is but a dream"; unfinished: but (t); not judged: dream (m); line found 0.50 s into the file
- steptest-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d), tonight (t); line found 0.41 s into the file
- step5000-ana: heard "Hold me close to me" for "hold me close tonight"; unfinished: hold (d), tonight (t); line found 0.41 s into the file
- step10000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.43 s into the file
- step5000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.42 s into the file
- step15000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.42 s into the file
- step20000-ana: heard "Hold me close to the light" for "hold me close tonight"; unfinished: hold (d), tonight (t); line found 0.41 s into the file
- step10000-ana: heard "Hold me close to the light" for "hold me close tonight"; unfinished: hold (d), tonight (t); line found 0.49 s into the file
- step15000-ana: heard "Hold me close to the light" for "hold me close tonight"; unfinished: hold (d); line found 0.49 s into the file
- step18000-perf25000-ana: heard "Hold me close to the nightlight" for "hold me close tonight"; unfinished: hold (d); line found 0.53 s into the file
- step20000-perf20000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.49 s into the file
- step17000-perf30000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.53 s into the file
- step25000-perf20000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.50 s into the file
- step23000-perf20000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.49 s into the file
- step17000-perf35000-ana: heard "Hold me close to my fate" for "hold me close tonight"; unfinished: hold (d); line found 0.51 s into the file
- step30000-perf20000-ana: heard "Hold me close tonight" for "hold me close tonight"; unfinished: hold (d); line found 0.49 s into the file
- grid-own alt (step10000): heard "Oh, we're close tonight, though we're both in the night." for "hold me close tonight don't let go till the light"; unfinished: till (l), light (t); not judged: tonight (t), let (t); line found 1.85 s into the file; against DiffSinger singing the same line: words 30% against 57%, word endings 3 against 4 of 6, air -7 dB, harmonics over gaps -23 dB
- grid-own alt (step5000): heard "Oh we're close tonight, down to the bottom tonight." for "hold me close tonight don't let go till the light"; unfinished: tonight (t), till (l), light (t); not judged: let (t); line found 1.84 s into the file; against DiffSinger singing the same line: words 32% against 57%, word endings 3 against 4 of 6, air -9 dB, harmonics over gaps -15 dB
- grid-own alt (step15000): heard "Oh, we're close tonight! Don't let balls in the night!" for "hold me close tonight don't let go till the light"; unfinished: tonight (t), till (l); not judged: let (t); line found 1.84 s into the file; against DiffSinger singing the same line: words 50% against 57%, word endings 4 against 4 of 6, air -9 dB, harmonics over gaps -14 dB
- grid-own alt (step20000): heard "Oh, we're close tonight. Don't let balls in the night." for "hold me close tonight don't let go till the light"; unfinished: tonight (t), till (l); not judged: let (t); line found 1.85 s into the file; against DiffSinger singing the same line: words 50% against 57%, word endings 4 against 4 of 6, air -10 dB, harmonics over gaps -11 dB
- grid-own alt (step17000-perf35000): heard "I'll be close tonight, don't let go through the light" for "hold me close tonight don't let go till the light"; unfinished: till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 70% against 57%, word endings 5 against 4 of 6, air -12 dB, harmonics over gaps -11 dB
- grid-own alt (04:43): heard "Hold me close to light Don't let go to the light" for "hold me close tonight don't let go till the light"; unfinished: don't (t), till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 76% against 57%, word endings 4 against 4 of 6, air -7 dB, harmonics over gaps +2 dB
- grid-own belt (step10000): heard "Oh, we've lost a light, don't we both hear the light?" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l), light (t); not judged: tonight (t), let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 29% against 100%, word endings 2 against 4 of 6, air -7 dB, harmonics over gaps -21 dB
- grid-own belt (step5000): heard "Hold me close to life, hold me close to life" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l), light (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 30% against 100%, word endings 2 against 4 of 6, air -7 dB, harmonics over gaps -17 dB
- grid-own belt (step15000): heard "Hold me close to the light Hold me close to the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 45% against 100%, word endings 1 against 4 of 6, air -8 dB, harmonics over gaps -16 dB
- grid-own belt (step20000): heard "Hold me close to the light Hold me close to the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 45% against 100%, word endings 1 against 4 of 6, air -7 dB, harmonics over gaps -14 dB
- grid-own belt (step17000-perf35000): heard "Hold me close to light Don't let go of the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), don't (t), till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 76% against 100%, word endings 3 against 4 of 6, air -9 dB, harmonics over gaps -13 dB
- grid-own belt (04:43): heard "Help me close the light. Don't let go till the light." for "hold me close tonight don't let go till the light"; unfinished: hold (d), don't (t), till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 76% against 100%, word endings 3 against 4 of 6, air -4 dB, harmonics over gaps -3 dB
- early-alto-hook-12k-steps: heard "Hold me close to the light Don't let go of the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l); not judged: let (t); line found 1.80 s into the file; against DiffSinger singing the same line: words 73% against 100%, word endings 3 against 4 of 6, air -8 dB, harmonics over gaps -8 dB
- grid-own hook (step10000): heard "Hold me close tonight, talk to me boldly tonight." for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l), light (t); not judged: tonight (t), let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 42% against 100%, word endings 2 against 4 of 6, air -7 dB, harmonics over gaps -16 dB
- grid-own hook (step5000): heard "Oh we're close tonight, close my balls in the night" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l), light (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 30% against 100%, word endings 2 against 4 of 6, air -7 dB, harmonics over gaps -9 dB
- grid-own hook (step15000): heard "Hold me close tonight, don't let go tonight" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 78% against 100%, word endings 3 against 4 of 6, air -7 dB, harmonics over gaps -9 dB
- grid-own hook (step20000): heard "Hold me close to the light Don't let go to the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 73% against 100%, word endings 3 against 4 of 6, air -7 dB, harmonics over gaps -8 dB
- 15k-steps-hook-woman: heard "Hold me close to light, don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 86% against 100%, word endings 4 against 4 of 6, air -6 dB, harmonics over gaps -6 dB
- 15k-steps-hook-sung-softly-woman: heard "Hold me close tonight Don't get cold until the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l); not judged: let (t); line found 1.80 s into the file; against DiffSinger singing the same line: words 70% against 100%, word endings 3 against 4 of 6, air -4 dB, harmonics over gaps -22 dB
- hook-alto-15k-steps: heard "Hold me close tonight, don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t); line found 1.80 s into the file; against DiffSinger singing the same line: words 100% against 100%, word endings 4 against 4 of 6, air -5 dB, harmonics over gaps -6 dB
- grid-own hook (step17000-perf35000): heard "Hold me close tonight, don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 100% against 100%, word endings 5 against 4 of 6, air -7 dB, harmonics over gaps -5 dB
- grid-own hook (04:43): heard "Hold me close to light Don't let go till they're light" for "hold me close tonight don't let go till the light"; unfinished: don't (t), till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 76% against 100%, word endings 4 against 4 of 6, air -3 dB, harmonics over gaps +2 dB
- steered-to-a-techno-track-hook-with-harmony-and-double-1: heard "Hold me close tonight Don't let go from the line" for "hold me close tonight don't let go till the light"
- steered-to-a-techno-track-hook-alone-with-a-click-on-eve: heard "Hold me close tonight, don't let go until I lie" for "hold me close tonight don't let go till the light"
- grid-own man (step10000): heard "Hold me close, don't lie Don't let go in the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), don't (t), till (l), light (t); not judged: tonight (t), let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 76% against 100%, word endings 1 against 4 of 6, air -1 dB, harmonics over gaps -14 dB
- grid-own man (step5000): heard "Hold me close tonight Don't let go of the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 90% against 100%, word endings 1 against 4 of 6, air -1 dB, harmonics over gaps -13 dB
- grid-own man (step15000): heard "Hold me close tonight Don't let go of the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 90% against 100%, word endings 1 against 4 of 6, air -1 dB, harmonics over gaps -12 dB
- grid-own man (step20000): heard "Hold me close tonight, don't let go in the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 90% against 100%, word endings 1 against 4 of 6, air -2 dB, harmonics over gaps -11 dB
- 15k-steps-hook-man: heard "Hold me close tonight, don't let go to the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 90% against 100%, word endings 2 against 4 of 6, air -2 dB, harmonics over gaps -7 dB
- hook-man-16k-steps: heard "Hold me close tonight, don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), don't (t), till (l); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 100% against 100%, word endings 3 against 4 of 6, air -2 dB, harmonics over gaps -9 dB
- grid-own man (step17000-perf35000): heard "Hold me close tonight Don't let go to the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 90% against 100%, word endings 3 against 4 of 6, air -3 dB, harmonics over gaps -7 dB
- grid-own man (04:43): heard "Hold me close tonight, don't let go till I light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), don't (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 90% against 100%, word endings 4 against 4 of 6, air -4 dB, harmonics over gaps +3 dB
- early-alto-soft-12k-steps: heard "Hold me close the light Hold me close the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.80 s into the file; against DiffSinger singing the same line: words 50% against 90%, word endings 1 against 4 of 6, air +1 dB, harmonics over gaps -10 dB
- grid-own soft (step10000): heard "Hold me close tonight Don't I pull you to lie?" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l), light (t); not judged: tonight (t), let (t); line found 1.80 s into the file; against DiffSinger singing the same line: words 50% against 90%, word endings 2 against 4 of 6, air +5 dB, harmonics over gaps -8 dB
- grid-own soft (step5000): heard "Hold me close tonight Don't let both of you lie" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l), light (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 60% against 90%, word endings 2 against 4 of 6, air +3 dB, harmonics over gaps -9 dB
- grid-own soft (step15000): heard "Hold me close tonight Don't let go of your light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l), light (t); not judged: let (t); line found 1.81 s into the file; against DiffSinger singing the same line: words 80% against 90%, word endings 2 against 4 of 6, air +3 dB, harmonics over gaps -9 dB
- grid-own soft (step20000): heard "Hold me close tonight Hold me close, you're the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), don't (t), till (l), light (t); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 60% against 90%, word endings 1 against 4 of 6, air +3 dB, harmonics over gaps -10 dB
- grid-own soft (step17000-perf35000): heard "Hold me close tonight Don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), tonight (t), till (l); not judged: let (t); line found 1.80 s into the file; against DiffSinger singing the same line: words 100% against 90%, word endings 3 against 4 of 6, air +3 dB, harmonics over gaps -8 dB
- grid-own soft (04:43): heard "Hold me close to light, don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), don't (t), till (l); not judged: let (t); line found 1.82 s into the file; against DiffSinger singing the same line: words 86% against 90%, word endings 3 against 4 of 6, air +2 dB, harmonics over gaps -2 dB
- DiffSinger alt: heard "Hold me close to light, don't let go of your delight" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t)
- DiffSinger belt: heard "Hold me close tonight Don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t)
- DiffSinger hook: heard "Hold me close tonight Don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t)
- DiffSinger man: heard "Hold me close tonight Don't let go till the light" for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t)
- DiffSinger soft: heard "Hold me close tonight. Don't let go to the light." for "hold me close tonight don't let go till the light"; unfinished: hold (d), till (l); not judged: let (t)
<!-- /progress -->

<!-- sweep -->
## Render settings of the own model's current checkpoint (`judge.py sweep`, 2026-12-28 00:05)

**Against the checkpoint swept before it (step7000, 23:29), default settings: words heard 74% to 79% (about the same); word endings 2 of 6 to 4 of 6 (better); mud (harmonics over the gaps) 38 to 39 dB (better). Does not beat it on all three.** Best setting against its best setting (`sharp=1.5`): words heard 74% to 84% (better); word endings 2.33 of 6 to 4 of 6 (better); mud (harmonics over the gaps) 38 to 39 dB (about the same).

Checkpoint: step 15000 of `models/own/ckpt/acoustic.pt` (a copy taken at 00:02). Line: `hook` of `scores/grid.txt`, each setting sung with 3 seeds and averaged (words heard also shows the lowest and highest seed). Each setting was moved alone away from the model's default. Best first: ordered by the sum of ranks on words heard, word endings and harmonics over gaps (mud).

| setting | words heard | word endings | pitch | timing | air | low-mid | harmonics over gaps | judge 1-5 | fools 0-100 | rank sum |
|---|---|---|---|---|---|---|---|---|---|---|
| `depth=0.3` | 84% (73% to 100%) | 4 of 6 | 11 cents, 97% in tune | -41 ms, ±61 ms | -33 | 6 | 39 | 3.5 | 66 | 7.0 |
| `default` | 79% (70% to 86%) | 4 of 6 | 11 cents, 97% in tune | -40 ms, ±49 ms | -32 | 5 | 39 | 3.5 | 73 | 8.0 |
| `depth=0.5` | 79% (70% to 86%) | 4 of 6 | 11 cents, 97% in tune | -40 ms, ±49 ms | -32 | 5 | 39 | 3.5 | 73 | 8.0 |
| `depth=0.2` | 84% (73% to 90%) | 3.67 of 6 | 11 cents, 97% in tune | -46 ms, ±54 ms | -33 | 6 | 39 | 3.5 | 59 | 11.0 |
| `depth=0` | 84% (73% to 90%) | 3.33 of 6 | 10 cents, 97% in tune | -44 ms, ±54 ms | -34 | 6 | 39 | 3.2 | 48 | 11.0 |
| DiffSinger, the same line (the 4-star bar) | 100% | 4 of 6 | 10 cents, 91% in tune | -48 ms, ±64 ms | -27 | 7 | 45 | 3.7 | 85 |  |
| the last take of the own model the person rated (steered-to-a-techno-track-hook-alone-with-a-click-on-eve: 2 stars) | 70% |  |  |  | -33 | 7 | 28 | 4.1 | 72 |  |

Best setting: `depth=0.3` (its best-understood render: `models/judge/sweep/step15000/hook depth=0.3 seed3.wav`). Against the default: words heard 79% to 84% (about the same); word endings 4 of 6 to 4 of 6 (about the same); mud (harmonics over the gaps) 39 to 39 dB (about the same).

Read it with care: 3 seeds per setting. The same checkpoint and settings give 'words heard' anywhere in the range shown, so a difference smaller than that range between two settings is chance; trust a setting only when it wins by more, or wins again on the next checkpoint. On these averages 'better' means at least 10 points more of the words, half a word ending more, 1 dB more harmonics over gaps. How the columns are measured is under the progress table.
<!-- /sweep -->

## How to run

    python tools/judge.py progress                       the scoreboard above (a minute)
    python tools/judge.py sweep [same] [SOUND] [KEY=V1,V2 ...] [seeds=N]   the settings table above; `same` re-reads the last sweep without singing anything
    python tools/judge.py FILE.wav ...                   stars 1-5, score 0-100, its two parts, agreement with the person (0.3 to 2 s a file, cached)
    python tools/judge.py rank FILES                     the same, best first
    python tools/judge.py why FILE                       what gives it away: kinds of measure, single measures against the real range, bands, movement rates, worst seconds
    python tools/judge.py train [EXTRA.wav ...]          retrain the humanness judge on the newest renders and ratings (two to three minutes)
    python tools/judge.py auditions                      every take on the auditions page; the first verdict on an unrated take is frozen as a forecast
    python tools/judge.py codas [CLIPS_PER_SINGER]       teach the word-ending classifier again (six minutes; needs the timed GTSinger English clips)
    python tools/judge.py calibrate | setup

It re-runs itself with `models/judge/.venv/bin/python` (torch, scikit-learn). One process, two threads, low priority (`JUDGE_JOBS=N` to use more); before anything heavy it waits while free memory is under 30%. Nothing is downloaded while judging.

Retrain (`train`) only when new ratings arrive: the agreement lines say "N takes rated since the judge was trained". Then `auditions`, so every new take has a frozen forecast.

## Where things live

- `tools/judge.py`: all of it. `models/judge/.venv` (1.0 GB), `models/judge/disc-v4.pkl` (the trained humanness judge), `models/judge/coda-v1.pkl` (the word-ending classifier), `models/judge/data/synth` and `data/bad` (renders of the hand-built voice, `say`, sawtooth: 0.7 GB), `models/judge/sweep/` (a copy of the checkpoint being swept and the renders of the last two sweeps, 0.4 GB), `models/judge/ext` (weights of outside judges, 0.4 GB).
- `TEMPORARY/judge/`: everything derived from recordings of real singers: `cache/` (the measures of every file) and `real/CORPUS/SINGER__name.wav` (real singing from other corpora: 54 GTSinger clips). It goes when training ends. After that `train` still runs on `singers/` alone (the room test then has nothing to test on), and the trained judge and the word-ending classifier keep working.
- `research/voice/notes/`: this file, `judge-forecasts.json`, `judge-progress.json`, `judge-sweeps.json`.

## The humanness estimate

Three parts, all trained by `judge.py train`:

1. **Discriminator** ("not told from built"): logistic regression and gradient boosting on 444 measures per 1.5 s window; real singers against every version of the hand-built voice, macOS `say`, sawtooth vowels. The person's ratings enter as part-real labels (5 = real, 4 = 0.75, 3 = 0.4, 2 = 0.1, 1 = built), five times the weight of a file.
2. **Inside the real range**: distance from the space real singers occupy, knowing nothing about fakes. Needed because the discriminator alone passed fakes it was never shown (`say` 80 of 100).
3. **The ears** (the stars it prints): a ridge from a take's typical measures straight to the person's 1-5, trained on their ratings (82 so far) with fixed points (real singers 5, hand-built renders 1.5). Tested with a whole approach held out and with one take held out; both numbers print on every run. A take the person rated always shows their stars, with the judge's beside it.

Measures (generic, none is a hand-picked defect): tone in 64 bands, how each band moves, movement rates 0.7-100 Hz per band and for loudness and pitch, vocal-tract shape and its speed, noisiness per band, pulse-to-pulse jitter, shimmer and shape change; and performance over 4 seconds: pitch and loudness movement 0.25-14 Hz, vibrato, and for every held note its wander, slide, vibrato growth, loudness arc, how much tone and breathiness move inside it, how its second half differs from its first; and the time, overshoot and speed of moves between notes.

Numbers (trained 2026-12-27 23:20: 92 real recordings, 1073 built or bad, 82 rated takes):

- Real against hand-built, singers and bodies held out: 99.7% of window pairs told apart. Real singers 31 to 97 (middle 90; the lowest are a bass singing glissando and breathy); hand-built voice middle 1.
- Sawtooth never shown: 0. `say` never shown: 54.
- The ears, a whole approach held out (takes, the person's average, the judge's): ace-step 7, 1.6, 4.3; built 2, 1.5, 2.0; diffsinger 36, 3.7, 3.6; invented-people 4, 5.0, 4.2; own-model 2, 2.5, 2.6; real 2, 5.0, 4.7; seed-vc 13, 3.2, 3.8; soulx 2, 2.0, 3.5; vocoder 6, 4.3, 4.5; voices 8, 3.0, 3.2. Worst: ACE-Step (music in the background; the person 1, the judge 4.0 to 4.9) and a DiffSinger line below the voice's range (the person 1, the judge 4.5).
- Single measures that follow the person's stars (rank agreement, measured on 51 takes): movement of the 1.0-1.6 kHz band 0.7-2 times a second +0.63; how much the bands near 2 kHz rise and fall +0.5; how much noisiness changes in 470-900 Hz +0.5; how much tone and breathiness move inside a held note +0.43. The person rewards a voice whose colour keeps moving.

## Why Seed-VC fooled it, and what separates it from DiffSinger and from real singers

Measured on `reskinned/seed-m1-low`, `seed-f3-solo`, `seed-nsf-m1-low` (the person: 2, 2, 3) against DiffSinger azure, leona and tiger (4, 4, 4). Distances are in spreads among real singers (0 = a typical real singer).

- Texture over 1.5 s (tone, band rhythm, pulse-to-pulse): Seed-VC is as close to real singers as DiffSinger or closer. That is all the first judge measured, so it passed.
- The mouth moves too slowly: speed and acceleration of the vocal-tract shape are 1.0 to 1.3 spreads below real singers; DiffSinger is within 0.3. The words are smeared.
- Moves between notes are too abrupt (1.3 spreads below real; DiffSinger +0.2), and a held note does not change: its second half sounds like its first (1.0 below; DiffSinger -0.2; the hand-built voice -1.3).
- The top is dull and its noise is steady: 6-9 kHz about 1 spread too quiet, noise in 9.5-13 kHz does not come and go (-1.4; the hand-built voice -2.6; DiffSinger -0.1).
- What still separates DiffSinger from real singers: slow pitch movement is too tidy (1.1 spreads), then mouth shape, pulse-to-pulse (too clean) and noisiness (0.7 each). The person's note: "end note hold is too monotone".

The hand-built voice (ended): steady hiss above 4 kHz, noisiness frozen in every band, random jitter, the band near 1.2 kHz too loud.

## Every take on the auditions page

judge trained 2026-12-27 23:20; 96 takes, 82 rated

| take | person | judge 1-5 | fools the judge 0-100 | not told from built | inside real range |
|---|---|---|---|---|---|
| invented-people/person-check-2-altered-recording | 5 | 5.0 | 96 | 97 | 99 |
| invented-people/person-check-4-altered-recording-further | 5 | 5.0 | 96 | 96 | 99 |
| reskinned/control-real-singer-m3-through-nsf-vocoder-only | 5 | 5.0 | 95 | 96 | 99 |
| reference/woman-studio-recording | 5 | 5.0 | 96 | 97 | 99 |
| reskinned/control-real-singer-f1-untouched | 5 | 5.0 | 96 | 97 | 99 |
| reskinned/control-real-singer-f1-through-bigvgan-vocoder-only | 5 | 4.9 | 96 | 97 | 99 |
| reskinned/control-real-singer-f1-through-nsf-vocoder-only | 5 | 4.9 | 96 | 97 | 99 |
| reference/man-studio-recording | 5 | 4.9 | 96 | 97 | 98 |
| reskinned/control-real-singer-m3-through-bigvgan-vocoder-only | 5 | 4.8 | 94 | 95 | 99 |
| invented-people/person-check-3-altered-recording | 5 | 4.8 | 97 | 98 | 99 |
| invented-people/person-check-1-original | 5 | 4.7 | 95 | 96 | 99 |
| reskinned/grid-man-as-m1-seed | 5 | 4.5 | 92 | 95 | 98 |
| reskinned/grid-hook-as-f1-seed | 5 | 4.5 | 81 | 91 | 88 |
| neural-singer/diffsinger-tiger-held-notes-before-2 | 4 | 4.2 | 89 | 92 | 97 |
| neural-singer/diffsinger-tiger-held-notes-before | 4 | 4.2 | 89 | 92 | 97 |
| neural-singer/diffsinger-azure-hook-140bpm-a-minor | 4 | 4.1 | 87 | 90 | 96 |
| neural-singer/diffsinger-azure-hold-me-close-tonight | 4 | 4.1 | 90 | 94 | 95 |
| steering/a-man-an-octave-lower | 4 | 4.1 | 91 | 92 | 98 |
| reskinned/grid-man-as-m3-seed | 4 | 4.1 | 86 | 90 | 96 |
| steering/in-a-house-beat-voice-in-front-and-through-the-vocal-cha | 4 | 4.1 | 86 | 90 | 96 |
| neural-singer/diffsinger-tiger-dream-after-life-1 | 4 | 4.1 | 89 | 90 | 99 |
| steering/hook-with-a-click-on-every-beat-128-bpm | 4 | 4.0 | 87 | 92 | 94 |
| voices/gloria-powerful-gospel-belter | 4 | 4.0 | 76 | 84 | 89 |
| voices/wren-soft-breathy-indie-voice | 4 | 4.0 | 84 | 89 | 95 |
| steering/same-words-a-different-melody | 4 | 4.0 | 62 | 84 | 71 |
| voices/bruno-deep-bass-older-man | 4 | 4.0 | 84 | 89 | 94 |
| neural-singer/diffsinger-tiger-held-notes-after-life-1 | 4 | 4.0 | 87 | 90 | 96 |
| steering/belted | 4 | 3.9 | 82 | 91 | 90 |
| neural-singer/diffsinger-tiger-dream-before | 4 | 3.9 | 89 | 90 | 99 |
| neural-singer/diffsinger-tiger-hold-me-close-tonight | 4 | 3.9 | 84 | 87 | 97 |
| neural-singer/diffsinger-azure-held-notes-before-2 | 4 | 3.9 | 71 | 89 | 81 |
| neural-singer/diffsinger-azure-held-notes-before | 4 | 3.9 | 71 | 89 | 81 |
| reskinned/grid-hook-as-f3-seed | 4 | 3.9 | 80 | 86 | 92 |
| neural-singer/diffsinger-chiaki-hold-me-close | 4 | 3.9 | 79 | 88 | 89 |
| neural-singer/diffsinger-azure-hook-140bpm-c-minor | 4 | 3.9 | 82 | 87 | 94 |
| neural-singer/diffsinger-leona-hook-128bpm | 4 | 3.9 | 85 | 90 | 94 |
| neural-singer/diffsinger-leona-hold-me-close-tonight | 4 | 3.9 | 83 | 87 | 96 |
| steering/in-a-house-beat-voice-in-front | 4 | 3.8 | 86 | 89 | 96 |
| neural-singer/diffsinger-tiger-hook-140bpm-a-minor | 4 | 3.8 | 92 | 94 | 98 |
| neural-singer/diffsinger-chiaki-tiger-stack | 4 | 3.7 | 72 | 83 | 86 |
| steering/sung-soft-and-breathy | 4 | 3.7 | 83 | 88 | 95 |
| neural-singer/diffsinger-tiger-dream-before-2 | 4 | 3.6 | 85 | 87 | 98 |
| neural-singer/diffsinger-tiger-held-notes-after-life-1-2 | 4 | 3.6 | 87 | 90 | 97 |
| neural-singer/diffsinger-azure-held-notes-after-life-1-2 | 4 | 3.6 | 73 | 87 | 84 |
| neural-singer/diffsinger-tiger-dream-after-life-1-2 | 4 | 3.6 | 83 | 85 | 98 |
| neural-singer/diffsinger-tiger-life-is-but-a-dream-2 | 3 | 3.6 | 85 | 86 | 98 |
| reskinned/real-f1-re-sung-as-f3-seed | 3 | 3.5 | 87 | 88 | 99 |
| steering/the-man-at-140-bpm | 3 | 3.5 | 86 | 87 | 98 |
| neural-singer/diffsinger-azure-held-notes-after-life-1 | 3 | 3.4 | 71 | 86 | 83 |
| neural-singer/diffsinger-tiger-life-is-but-a-dream | 3 | 3.3 | 84 | 85 | 98 |
| reskinned/real-m1-re-sung-as-m3-seed | 3 | 3.3 | 87 | 88 | 98 |
| steering/140-bpm-and-three-semitones-higher | 3 | 3.3 | 77 | 82 | 94 |
| reskinned/grid-hook-as-f3-clean-seed | 3 | 3.2 | 71 | 81 | 87 |
| reskinned/skin-test-grid-hook-as-f3-clean-seed | 3 | 3.2 | 71 | 81 | 87 |
| neural-singer/diffsinger-chiaki-stack | 3 | 3.2 | 54 | 76 | 70 |
| song-model/voice-only-guided-timing-only-new-melody-ace-step-cover- | 3 | 3.1 | 68 | 70 | 97 |
| steering/in-a-house-beat-at-128-bpm-two-melodies | 3 | 2.9 | 71 | 75 | 94 |
| reskinned/seed-nsf-m1-low | 3 | 2.8 | 60 | 61 | 97 |
| voices/wren-singing-the-hook | 3 | 2.8 | 57 | 60 | 95 |
| neural-singer/diffsinger-canary-life-is-but-a-dream | 3 | 2.8 | 71 | 73 | 98 |
| own-model/early-alto-soft-12k-steps | 3 | 2.8 | 63 | 65 | 97 |
| voices/gloria-singing-the-hook | 3 | 2.8 | 55 | 61 | 91 |
| reskinned/seed-m1-low | 2 | 2.5 | 52 | 54 | 96 |
| reskinned/seed-f1-solo | 2 | 2.4 | 45 | 47 | 94 |
| voices/gloria-singing-the-hook-guide-sung-by-azure | 2 | 2.3 | 44 | 51 | 85 |
| own-model/early-alto-hook-12k-steps | 2 | 2.3 | 34 | 36 | 93 |
| neural-singer/soulx-singer-f1 | 2 | 2.2 | 39 | 45 | 85 |
| song-model/ace-step-1-5-turbo-raw-output-female-a-cappella-prompt-t-2 | 2 | 2.2 | 44 | 46 | 94 |
| voices/wren-singing-the-hook-guide-sung-by-azure | 2 | 2.2 | 47 | 50 | 95 |
| neural-singer/soulx-singer-m1 | 2 | 2.1 | 69 | 71 | 97 |
| reskinned/seed-f3-solo | 2 | 2.1 | 48 | 50 | 96 |
| song-model/ace-step-1-5-turbo-raw-output-female-a-cappella-prompt-t | 2 | 2.1 | 47 | 53 | 87 |
| voices/bruno-singing-the-hook | 2 | 2.1 | 30 | 32 | 96 |
| reskinned/seed-nsf-f1-solo | 2 | 1.9 | 28 | 31 | 87 |
| built-voice/latest-after-five-rounds-of-fixes | 2 | 1.8 | 4 | 4 | 94 |
| neural-singer/diffsinger-chiaki-low-life-is-but-a-dream | 1 | 1.5 | 39 | 40 | 98 |
| song-model/voice-only-guided-by-the-grid-hook-ace-step-cover-start- | 1 | 1.5 | 38 | 40 | 96 |
| song-model/voice-only-ace-step-1-5-turbo-take-1-whole-20-s-separate | 1 | 1.3 | 27 | 28 | 98 |
| song-model/voice-only-ace-step-1-5-turbo-take-1-4-bar-hook-on-the-g | 1 | 1.3 | 29 | 30 | 97 |
| built-voice/first-attempt | 1 | 1.3 | 3 | 3 | 92 |
| reskinned/nsf-f1-control-vocoder-only | 1 | 1.3 | 15 | 15 | 97 |
| song-model/voice-only-guided-by-the-grid-hook-ace-step-cover-start--2 | 1 | 1.1 | 28 | 29 | 97 |
| invented-people/person-round-2-3-altered-recording |  | 4.7 | 92 | 93 | 99 |
| invented-people/person-round-2-1-original |  | 4.7 | 95 | 96 | 99 |
| invented-people/person-round-2-2-altered-recording |  | 4.5 | 96 | 97 | 99 |
| invented-people/person-round-2-4-altered-recording |  | 4.3 | 96 | 97 | 99 |
| own-model/steered-to-a-techno-track-hook-alone-with-a-click-on-eve |  | 4.1 | 72 | 75 | 96 |
| steering/own-model-hook-alone-with-a-click-on-every-beat-136-bpm |  | 4.1 | 72 | 75 | 96 |
| neural-singer/diffsinger-tiger-held-notes-after-life-1-3 |  | 4.1 | 88 | 91 | 97 |
| neural-singer/diffsinger-leona-hook-128bpm-2 |  | 4.0 | 86 | 90 | 96 |
| neural-singer/diffsinger-azure-hook-128bpm |  | 3.7 | 86 | 90 | 96 |
| song-model/voice-only-ace-step-1-5-turbo-take-2-whole-20-s-separate |  | 3.7 | 73 | 82 | 90 |
| neural-singer/diffsinger-azure-held-notes-after-life-1-3 |  | 3.5 | 72 | 87 | 83 |
| neural-singer/diffsinger-tiger-dream-after-life-1-3 |  | 3.4 | 82 | 84 | 98 |
| own-model/steered-to-a-techno-track-hook-with-harmony-and-double-1 |  | 2.5 | 35 | 38 | 93 |
| steering/own-model-hook-with-harmony-and-double-in-the-techno-dro |  | 2.5 | 35 | 38 | 93 |

## Outside judges (pretrained models)

Tried on a first set of files only; none is wired in (`EXTERNAL` and `ext()` in `tools/judge.py` are the hooks). New downloads are stopped by the machine limits.

| judge | result | keep? |
|---|---|---|
| audiobox-aesthetics, `models/judge/ext/audiobox.pt` | content enjoyment: real 6.0-7.0; built 5.6-6.4; a DiffSinger take the person gave 3: 6.6, one they gave 1: 4.5; sawtooth 3.4. Production quality useless. 0.2 s a file | untested against all ratings |
| AASIST anti-spoofing, `models/judge/ext/AASIST.pth` | real -3.3 to +2.6; built -6.6 to -10.9; DiffSinger -5.6 to -12; sawtooth -23.6; text-to-speech +7.5 (passes) | separates real from sung fakes, does not follow the person inside the fakes |
| SQUIM subjective MOS | built 4.5, real 2.4 to 4.5 | dropped |
| NISQA, UTMOS, SingMOS, WavLM, MERT, deepfake detectors | not run (the coordinator's listening-model trial did not predict the person either) | no |

## Next steps

1. After every 5000 acoustic steps, or when the own model's agent asks: `judge.py sweep` (compares the checkpoint with the last one swept on three-seed averages), then `judge.py progress`. A take goes to the person when the sweep says the checkpoint beats the last on all three, or beats the take they last rated.
2. The word-ending count is weak on stops (the hook's endings are mostly t and d). Better: more timed clips (only 600 of 4,800 were used), a wider context, and the own model's own `phones.json` timings for its renders.
3. Sweep the other sounds (`judge.py sweep soft`, `man`) and `style=house` once house clips are trained in.
4. When there are a dozen ratings of own-model takes, check the scoreboard columns against them (which of words, endings, mud the person's stars follow), and only then let the judge's estimate back in.
5. After every batch of ratings: `train`, `auditions`, and read the forecast line.
