# The judge (`tools/judge.py`)

Running notes, newest facts first. A fresh agent can continue from this file alone.

## What it is

A discriminator trained to tell real singers from every built voice we have, plus a check that a voice lies inside what real singers do at all. It replaces `tools/ear.py` as the measure of "does it sound human" (`ear.py` only finds known defects: the built voice scored 93 to 100 there and the person called it a robot).

- Real: the 38 recordings in `singers/` (20 singers). Built: fresh phrases rendered with the current `tools/vocal.py` at every `train` (150 per version of the code, older versions kept), every set a score has written, old renders, macOS `say` (spoken and "sung") and sawtooth vowels. All under `models/judge/data/` (not in git).
- Measures: 396 generic numbers per 1.5 s window (64-band tone, how each band moves, movement rates 0.7 to 100 Hz per band and for loudness and pitch, vocal-tract shape and its speed, noisiness per band, pulse-to-pulse jitter, shimmer and shape change). None is a hand-picked defect.
- Two parts, multiplied: "not told from built" (logistic regression and gradient boosting, both must be fooled) and "inside real range" (distance from the space real singers occupy, knowing nothing about fakes). The second part exists because the first alone passed kinds of fake it was never shown (held-out `say` scored 80 to 90, a sawtooth up to 13).
- The person's ratings (`auditions/ratings.json`) are labels that count five times a normal file: 5 = real, 1 = built, 2 = 0.1, 3 = 0.4, 4 = 0.75. A rated take always shows the person's stars; the judge's own number is printed beside it.
- Stars 1-5: the judge's evidence mapped onto the person's scale through their ratings (held in order), with fixed points until there are many (typical real singer 5, typical built render 1.5, sawtooth 1).

## How to run

    python tools/judge.py FILE.wav ...     stars, score 0-100, the two parts, agreement with the person (0.1 to 0.4 s a file)
    python tools/judge.py rank FILES       the same, best first
    python tools/judge.py why FILE         what gives it away: kinds of measure, single measures against the real range, bands, movement rates, the worst seconds
    python tools/judge.py train [EXTRA.wav ...]   retrain on the newest renders and ratings (about a minute)
    python tools/judge.py auditions        table of every take on the auditions page; writes first verdicts to `research/voice/notes/judge-forecasts.json`
    python tools/judge.py calibrate        real, built, bad and outside-corpus voices in one list
    python tools/judge.py setup            builds `models/judge/.venv` (torch, scikit-learn; about 1 GB)

It re-runs itself with `models/judge/.venv/bin/python`. Nothing is downloaded while judging (`HF_HUB_OFFLINE=1`).

## Numbers (trained 2026-12-27, 38 real, about 1080 built or bad files, 8 rated takes)

Every number here is from a model that had not heard that singer, body or take (five folds, whole singers and bodies held out).

- Tells real from built: 99.9% of window pairs, 100% of file pairs.
- Real singers: 82 to 99, middle 95. Built voice (hand-written larynx): middle 0, best single render 66.
- A sawtooth vowel it was never shown: 0. macOS `say` never shown: 26 (discriminator alone 80: this is why the second part exists).
- Voices from outside the training recordings: audiobook speech (`people/`) about 45 to 55; text-to-speech (`cast/`) 0 to 4; a real singer through a neural vocoder 12 to 31.
- Against the person's 8 ratings (held out): rank agreement +0.47; 16 of 23 pairs in their order; off by 0.7 stars on average. Worst: a DiffSinger line below the voice's range (person 1, judge 2.3), the vocoder-only control (person 1, judge 2.2), a DiffSinger stack (person 3, judge 2.1).

Honest limits:
- All real singing comes from one corpus (one song, one room). The judge may lean on that room. The check so far: speech from other recordings scores mid, not zero; real singing from another corpus has not been tested (none on disk). More real singing from elsewhere is the most valuable thing to add.
- It cannot yet separate the person's 1 from their 2 or 3 among neural takes; with 8 ratings that is expected. It improves only with more ratings.
- A short file (under 1.5 s) is padded and scores low; it says so.

## What gives the built voice away (`why` on `auditions/built-voice/latest-after-five-rounds-of-fixes.wav`)

1. Above 4 kHz it is steady hiss. Real singers' highs are mostly harmonic and come and go: noisiness of the 6.4-9.1 kHz band is -3.0 dB here (0 = pure noise), real -11.2 to -5.3; how much it changes is 0.6 here, real 1.3 to 4.0. The same in 4.3-6.1 and 9.5-13.4 kHz. Alone these tell real from built 90 to 95% of the time.
2. Noisiness is frozen in every band from 470 Hz up: real voices get breathier and clearer inside a note.
3. Pulse-to-pulse jitter with the slow trend removed is too high (random, not the slow wander real folds have), and the hiss inside neighbouring pulses is unlike (real hiss is shaped by each pulse).
4. The band near 1.2 kHz is too loud against the rest; vocal-tract shape numbers 3 and 4 sit outside the real range.
5. Worst seconds: 1.5-5.2 s.

The DiffSinger voice (`neural-singer/diffsinger-chiaki-hold-me-close`, person 3) fails the other way: too little jitter and shimmer (too clean) and highs that are too harmonic.

## Every take on the auditions page

First verdicts are frozen in `research/voice/notes/judge-forecasts.json`. When the person rates a take, `judge.py` prints how well those forecasts did.

judge trained 2026-12-27 18:53; 32 takes, 8 rated

| take | person | judge 1-5 | fools the judge 0-100 | not told from built | inside real range |
|---|---|---|---|---|---|
| reference/woman-studio-recording | 5 | 4.8 | 98 | 100 | 99 |
| reference/man-studio-recording | 5 | 4.8 | 96 | 99 | 96 |
| neural-singer/diffsinger-chiaki-hold-me-close | 3 | 2.3 | 56 | 83 | 65 |
| neural-singer/diffsinger-chiaki-stack | 3 | 2.2 | 32 | 88 | 36 |
| built-voice/latest-after-five-rounds-of-fixes | 2 | 2.1 | 12 | 21 | 68 |
| reskinned/nsf-f1-control-vocoder-only | 1 | 2.1 | 12 | 14 | 87 |
| neural-singer/diffsinger-chiaki-low-life-is-but-a-dream | 1 | 2.1 | 11 | 13 | 86 |
| built-voice/first-attempt | 1 | 1.6 | 2 | 5 | 61 |
| reskinned/seed-m1-low |  | 4.5 | 90 | 95 | 95 |
| reskinned/seed-nsf-m1-low |  | 4.1 | 79 | 85 | 92 |
| reskinned/seed-f3-solo |  | 4.0 | 78 | 94 | 83 |
| neural-singer/diffsinger-tiger-life-is-but-a-dream-2 |  | 3.3 | 74 | 78 | 95 |
| neural-singer/diffsinger-tiger-hold-me-close-tonight |  | 3.2 | 72 | 88 | 81 |
| neural-singer/diffsinger-tiger-life-is-but-a-dream |  | 3.2 | 72 | 74 | 98 |
| reskinned/seed-f1-solo |  | 2.8 | 66 | 89 | 72 |
| neural-singer/diffsinger-azure-hold-me-close-tonight |  | 2.6 | 64 | 88 | 71 |
| steering/the-man-at-140-bpm |  | 2.2 | 54 | 56 | 96 |
| neural-singer/soulx-singer-m1 |  | 2.2 | 53 | 74 | 76 |
| steering/a-man-an-octave-lower |  | 2.2 | 48 | 51 | 93 |
| reskinned/seed-nsf-f1-solo |  | 2.2 | 51 | 75 | 62 |
| neural-singer/soulx-singer-f1 |  | 2.2 | 43 | 82 | 49 |
| steering/hook-with-a-click-on-every-beat-128-bpm |  | 2.2 | 42 | 55 | 68 |
| steering/140-bpm-and-three-semitones-higher |  | 2.2 | 31 | 40 | 72 |
| neural-singer/diffsinger-leona-hold-me-close-tonight |  | 2.2 | 35 | 40 | 78 |
| neural-singer/diffsinger-chiaki-tiger-stack |  | 2.1 | 31 | 77 | 42 |
| neural-singer/diffsinger-canary-life-is-but-a-dream |  | 2.1 | 24 | 26 | 93 |
| steering/belted |  | 2.1 | 15 | 26 | 56 |
| steering/in-a-house-beat-at-128-bpm-two-melodies |  | 2.0 | 8 | 16 | 52 |
| song-model/ace-step-1-5-turbo-raw-output-female-a-cappella-prompt-t-2 |  | 2.0 | 20 | 32 | 54 |
| steering/same-words-a-different-melody |  | 1.8 | 10 | 28 | 25 |
| steering/sung-soft-and-breathy |  | 1.8 | 10 | 14 | 73 |
| song-model/ace-step-1-5-turbo-raw-output-female-a-cappella-prompt-t |  | 1.8 | 16 | 28 | 48 |

against the person's 8 ratings: rank agreement +0.47 (1 = same order); 16 of 23 pairs they rated differently are in their order; off by 0.7 stars on average
  ! disagrees: neural-singer/diffsinger-chiaki-low-life-is-but-a-dream: the person 1, the judge 2.3 (the judge is too kind)
  ! disagrees: reskinned/nsf-f1-control-vocoder-only: the person 1, the judge 2.2 (the judge is too kind)
  ! disagrees: neural-singer/diffsinger-chiaki-stack: the person 3, the judge 2.1 (the judge is too harsh)

## Outside judges (pretrained models)

huggingface.co is blocked on this connection and hf-mirror.com only redirects to it. GitHub, download.pytorch.org and dl.fbaipublicfiles.com work. Weights are in `models/judge/ext/` and `models/judge/torch/`; sources cloned to `models/judge/dl/*-src`. Downloads resume with `models/judge/dl/get.sh < urls.txt`.

| judge | weights | state |
|---|---|---|
| audiobox-aesthetics (Meta) | `ext/audiobox.pt` 415 MB | downloaded, not yet run |
| SQUIM subjective and objective (torchaudio) | `torch/hub/checkpoints/squim_*.pth` | downloaded, not yet run |
| AASIST anti-spoofing (ASVspoof 2019) | `ext/AASIST.pth` | downloaded, not yet run |
| NISQA and NISQA-TTS naturalness | `ext/nisqa*.tar` | downloaded, not yet run |
| UTMOS22 strong (tarepan/SpeechMOS) | downloading | |
| SingMOS (singing MOS, wav2vec2) | downloading; needs s3prl and its upstream checkpoint, which lives on huggingface.co | may not be possible offline |
| WavLM base+ embeddings, distance to real singers | downloading | |

## Next steps

1. Run each outside judge on real singers, built voice, neural takes and the rated takes; keep those that separate real from built and agree with the person; print them beside the discriminator (the hooks are `EXTERNAL` and `ext()` in `tools/judge.py`, calibration in `models/judge/ext.json`).
2. Add real singing from another corpus as a test of "human or this room".
3. Retrain (`judge.py train`) whenever ratings arrive; read the forecast line.
