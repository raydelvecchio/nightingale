# The voice lab

**Ended, and moved here on 2026-12-28.** The person rated the hand-built voice 1 to 2 of 5. This file was `voice-lab.md` in the skill; the text below is as it was. `./nightingale vocal lab ...` is gone: run `.venv/bin/python research/voice/tools/mimic.py ...`. Where it says `tools/NAME.py`, read `research/voice/tools/NAME.py`. The singer it calls `vocal.py` is `research/voice/tools/built.py`. `scores/voice-lab.json`, `scores/voice-tables.json`, `scores/voicebox.txt` and `scores/bodies.txt` are in `research/voice/data/`.

How the built voice is brought closer to a real singer, and what was learned doing it. The tool is `tools/mimic.py` (`./nightingale vocal lab ...`). Real recordings are only ever measured: nothing of their sound goes into anything the studio writes. What is kept is numbers.

**The person's ears outrank every number here.** Twice the scores said "human" while the person said "robot". Each time the fix was a harder comparison, not a better argument.

## The loop

    mimic.py study RECORDING          measure a real vocal: pitch, loudness, notes, vibrato, slides, noise, breaths (numbers only)
    mimic.py rules                    what real singers do inside a held note, printed and kept in scores/voice-lab.json
    mimic.py sing-like RECORDING      the built voice sings the same words at the same times, twice (see below), and is scored
    mimic.py ab [SINGER...]           the straight comparison with the real take, beside another real singer's distance
    mimic.py tells FILE...            which fine measures fall outside every real singer, worst first
    mimic.py stand [box]              the whole table: every reference singer, puppet and own
    mimic.py fit [ROUNDS] [all|throat|habit] [box]   search bodies and habits; `bake` prints what it found
    mimic.py match RECORDING NAME [box]  fit a body to any isolated vocal; prints a `body NAME ...` line and adds it to scores/bodies.txt
    mimic.py learn                    teach the voice box again from singers/ (writes scores/voice-tables.json)
    mimic.py crowd                    measure the real singers against each other again (scores/voice-lab.json)

1. **Study** the real vocal. Read the numbers before changing anything.
2. **Puppet**: the real singer's pitch and loudness move our throat. Whatever still differs is the *sound of the throat*, not the performance. Fix that in `throat.py`, `voicebox.py`, or the body.
3. **Own**: the built voice performs the line itself. Whatever gets worse than puppet is *performance*: pitch, vibrato, loudness, timing. Fix that in `perform()` and `HABIT` in `vocal.py`.
4. **`ab`** after every change. It is the only table that has so far agreed with the person's ears.
5. **Check** with `ear.py check` (known defects), `judge.py` (a trained listener), speech-to-text (`vocal.py judge`: can the words be understood), and then play it to the person.

Set `HF_HUB_OFFLINE=1` before anything that uses speech-to-text. Set `MIMIC_DIR` to move the cache (default `build/mimic`).

## What each number means

- **`ab`** (trust this one). Six distances between a built take and the real take it copies, frame by frame, each shown as a multiple of how far *another real singer of the same sex singing the same line* is. 1.0x means "as different from this singer as another person". Under 1 is closer than another person.
  - shape: mel-cepstral distortion, the broad spectrum of the vowels. detail: the fine ripple of the spectrum. movement: whether the tone changes when and how the real one does. consonants: spectrum of the unvoiced moments. overtone_noise: how clean the overtones stand above the noise between them, in six regions. cycle: how alike one swing of the folds is to the next above 1.5 kHz.
  - The **copy** column hands the voice box that very take's own spectra. It is never written to a file. It is the ceiling of "overtones plus noise" as a method: about 0.5x on everything, so the method is not the limit; what we feed it is.
- **`score` / `stand`**: a percentage built from three thirds. (a) Likeness to the target part by part (mel, mouth, colour, pitch, vibrato, dynamics, noise), where 95 is the usual distance between two real singers and 90 the distance only one pair in ten exceeds. (b) `ear.py`. (c) `real`: the share of 130 fine measures inside the range real singers cover. Real singers score 95-99 against each other.
  **This percentage is blunt.** The first "insane robot" voice scored 94 on it. It can tell you a change made things worse; it cannot tell you the voice sounds human. Do not report it to the person as "95% human".
- **`ear.py`**: a checklist of known defects. Passing it means those defects are gone, nothing more. Never search toward it (`fit` leaves it out).
- **`judge.py`**: a discriminator trained on real against built. Useful only once it has been trained on the engine being judged: a new engine fools an old judge.

## What real singers do (38 takes, 20 trained singers, measured with `rules`)

Inside a held note (0.6 s or longer, median 0.9 s):

- **Loudness is an arch.** It starts 3-4 dB under the peak, peaks about a third of the way in, eases 1-2 dB, and drops 6-8 dB in the last tenth. (`HABIT` swell, peak, ease, taper.)
- **Brightness lags loudness.** The first 10% of a note is 5 dB duller (2-5 kHz against under 1 kHz), the last 10% is 7 dB duller. (veil.)
- **Nothing is still.** Loudness moves 1.4 dB quickly (under 0.1 s) and 1.2 dB slowly. Brightness moves 3.3 dB quickly and 2.2 dB slowly. Pitch drifts 10 cents. (waver, tremble, flicker, wander, body drift.)
- **Vibrato is there from the first 50 ms** at about 70% of its depth, is full by 0.3 s, then narrows to about 75% by the end while it speeds up from 5.4 to 6.2 Hz. Depth 60-67 cents each way when used, 15-17 cents of wobble left when a trained singer tries to sing straight. Depth varies about 20% inside one note. (vib_start, vib_grow, vib_end, hurry, vib_wander; body vib, rate.)
- Vibrato barely moves loudness: about 0.6 dB per 100 cents, and not always in the same direction. (throb.)
- Breath noise rises at both ends of a note: the voice is 1.4 dB less clean in the first tenth and 2.8 dB (7-8 dB in straight tone) in the last. (sigh.)

Between notes and across a phrase:

- **Slides are fast**: the middle 60% of a step between notes takes 25-50 ms, and overshoots by 20-55 cents without vibrato. (quick=9 Hz, damp=0.6.) The pitch starts to move about 45 ms before the vowel. (early.)
- **Phrases do not scoop.** The first 20 ms of a phrase is within about 20 cents of the note, as often above as below. The old model slid up 1.2-2 semitones. (body scoop is now 0.3-0.6.)
- **Notes are not in tune.** Each lands 24-28 cents (one standard deviation) off the exact pitch. (sour, kept at 12 because part of the measured figure is vibrato.)
- **Higher is louder**: 10-11.5 dB per octave. Note-to-note loudness differs by 4-5 dB. (loud_oct, uneven.)
- **Louder is brighter**: 0.46-0.68 dB more upper tone (2-5 kHz) for every dB. (bright_db; the voice box uses 0.68 directly.)
- Loudness range of a take: 12-13 dB between soft and loud voiced moments. `polish` squeezes this (squeeze=0.4).
- Women sat around note 64 (E4), men around 52 (E3). (body centre.)

## What made it robotic, and what changed

| Heard as | Cause found | Change |
| --- | --- | --- |
| held notes monotone | constant vibrato depth and speed, loudness 0.5 dB flat, brightness tied only to pitch | the arch, veil, sigh, waver/tremble, flicker, mouth wander, vibrato that opens, narrows and quickens (`perform`) |
| pitch like a slide whistle | 1.2-2 semitone scoop into every phrase, slow slides (6.5 Hz), half-semitone sag at the end | scoop 0.3, slides at 9 Hz with overshoot, sag 0.1 |
| too quiet high, too bright high | loudness rose 2 dB per octave (real: 10), brightness 0.9 octave per octave | loud_oct=10, brightness follows loudness (bright_db) |
| too in tune | every note exactly on pitch | sour, drift 10 |
| a synthesiser's vowels | hand-set resonances: 1.4x a human's distance in spectral shape, overtones 6 dB less clean than real below 5 kHz when driven by a real pitch track | the voice box (below) |

The drawn mouth scores 100 on `ear.py` for some lines and 0.1 on `judge.py`. That gap is the lesson: a checklist of defects is not likeness.

## The voice box (`tools/voicebox.py`, body `box=1`, bodies `mae` and `sol`)

`mimic.py learn` measures, for every speech sound the reference singers sang, how strong each overtone is and how much noise lies between overtones, at four moments through the sound and (vowels) at low, middle and high pitch, averaged over 17 women and 15 men. The six test singers are left out. The result is `scores/voice-tables.json` (275 KB of dB values, no audio). The voice box sings by adding overtones at those strengths plus noise at those levels.

- **Vowels come from the voice box, consonants from the drawn mouth.** The tables alone were unintelligible (speech-to-text heard 0-14% of the words): averaging smears the exact instant of a t or a b. The drawn mouth is clear (94-100%), so it keeps the consonants. Mixed: 72-100%.
- Overtone strength is averaged as power, not dB: a few frames where an overtone is lost otherwise drag the average down 6-9 dB and the voice turns to hiss.
- The measured noise between overtones is 6 dB too high (vibrato smears overtones into the gaps), so it is sung 6 dB lower (`AIR`).
- Jitter must be tiny (`ROUGH`): 1% of pitch wobble per cycle destroyed the cycle-to-cycle likeness (0.26 against 0.73 real).
- Body controls still work: `mouth` slides the resonances, `bright`, `ring`, `breath`, `rough`, `centre`, and all of the performance.
- **Sounds it has never met** (UW, AA, AE, K, G, P, SH, HH, W, NG ...) borrow a relative (`KIN`). Only vowels matter, since consonants are drawn. Vowels learned: AH AO AW AY EH IH IY OW. To add more: put recordings with word times in `scores/singers.json` and run `learn`.

## Where it stands (`ab`, six singers never used for learning, puppet mode)

| distance from the real take | drawn mouth | voice box | copy (ceiling) | another human |
| --- | --- | --- | --- | --- |
| shape | 1.4x | 1.1x | 0.6x | 60 |
| detail | 0.9x | 0.8x | 0.5x | 45 |
| movement | 1.2x | 1.1x | 0.6x | 0.53 |
| consonants | 1.2x | 1.3x | 0.7x | 6.2 |
| overtones against noise | 1.7x | 0.7x | 1.0x | 2.5 |
| cycle likeness | 1.4x | 0.7x | 1.0x | 0.10 |

A table averaged over many singers cannot be closer to one singer than about 1.0x: it *is* another, average, human. So 1.1x is near the end of what tables can do against one target, and the ceiling (0.5x) is only reachable by fitting one singer.

## What a tube of six resonances cannot do

- **Fine spectral detail and its movement.** A real spectrum has dips (the nose, the space under the tongue, the folds opening onto the lungs) and many small peaks that move with every sound. Six peaks cannot draw them. Measured: shape 1.4x.
- **Resonances that depend on pitch.** Singers retune the mouth to the note (women above E4 most of all). The tables have one shape per vowel.
- **The source changing with the mouth.** In a real throat the folds and the tube push on each other; in the model they are separate.
- **Consonants as events.** A t is a closure, a burst, a hiss and a release into the vowel, each shaped by the tongue moving. Drawn noise through one filter is 1.2-1.3x away, and no setting closes it.

What it *can* do, and did: all of pitch, vibrato, loudness and timing. Those were never the engine's limit.

## Unsolved

- The person has not yet said the voice box sounds human. The judge passes it (90-99) but had not been trained against it. Retrain (`judge.py train`) and expect that number to fall.
- Consonants are still drawn (1.3x), and the join between a drawn consonant and a measured vowel is a 12 ms crossfade of two different sounds.
- Averaged vowels are blurred vowels. `SHARP` (1.3) re-sharpens them crudely. A table per singer type (bright, dark, breathy) would do better, and needs more singers with word times.
- Eight vowels learned. Everything else is a borrowed neighbour.
- Notes below C3 and above C5 are outside what the singers sang; the tables are stretched there (the 4-beat A2 in scores/voicebox.txt measures frozen and buzzy).
- Timing: `rules` prints seconds from word start to vowel opening per consonant, but the word starts in singers.json are from a rough alignment (R reads 0.00 s), so consonant lengths in `phones.py` were not changed from it.
- `match` on a vocal with unknown words sings open vowels, so it can fit colour, noise and manner, not diction.
- The percentage from `score` does not separate "passable" from "robot". Do not rest anything on it.
