# Voice research

Experiments toward a singing voice that sounds human and can be steered note by note. This folder is a lab notebook: what was tried, what was measured, what a person said when they heard it. Nothing here is finished. Tools that prove themselves move to `tools/` and get documented in GUIDE.md.

The rule for every entry: a person's ears outrank every score.

## Log

| # | Approach | State | What a listener said | What we learned |
| --- | --- | --- | --- | --- |
| 1 | Words cut from recordings of real singers (`tools/sing.py`) | works | too choir-like, not a pop voice | real, but only the words and notes those singers happened to sing |
| 2 | Hand-written larynx and mouth (`tools/throat.py`, `tools/vocal.py`) | works, fully steerable | "way better" at first, then "insanely robotic, not human whatsoever". Rated 1 of 5, then 2 after five rounds of fixes | a hand-set source and filter does not sound human, however well it measures. Kept as a guide: it says exactly what to sing |
| 3 | Defect detectors (`tools/ear.py`) | works | the voice scored 93 to 100 and still sounded like a robot | a checklist of known defects is not a measure of humanness. Use it to catch scratches, clicks and frozen notes only |
| 4 | Vocal booth (`tools/booth.py`) | works, measured | not yet heard | de-ess, level, tone, doubles, plate, delay, ad-lib effects |
| 5 | A judge that is trained to tell real from built (`tools/judge.py`) | in progress | | score = how often it is fooled, on singers it has never heard; retrained on every new render so it only gets harder |
| 6 | Measured mouth shapes in place of hand-set ones (`tools/voicebox.py`, `tools/mimic.py`) | in progress | | |
| 7 | Neural singer driven by our score (`tools/neural.py`): DiffSinger voices, SoulX-Singer | works, more voices arriving | "neural singer is better". 3 of 5 for a community voice in its range, 1 of 5 on a line below its range | steerable by construction: on a 128 BPM hook the notes are typically 8 cents off, syllables start 10 to 34 ms early on average with 31 to 46 ms of spread, words 100% understood. A voice outside its range falls apart, so ranges must be checked |
| 8 | Re-skin: the built voice as the performance, a model as the timbre; spectrogram pictures to sound (`tools/skin.py`) | in progress | the built voice passed only through the sound generator: 1 of 5 | a sound generator alone does not make the built voice human. Real singers pass through it unchanged by measurement, so the generator is not the weak part: the performance fed to it is |
| 9 | Song models from lyrics and a style, vocal pulled out as a stem (`tools/muse.py`) | in progress | | |
| 10 | Our own singing model, trained here on real singing (`tools/own.py`) | in progress | | |

| 11 | Auditions page (`./nightingale audition`) | works | used it at once | ratings from the person are the ground truth. Real singers 5 and 5 on the first pass, so the scale is anchored |

Each approach keeps its own running notes in `notes/`, written as it goes, so work survives a dropped connection.

## How a test is judged

1. The person listens on the auditions page (`./nightingale audition`) and rates each take from 1, a robot, to 5, a person. `./nightingale audition ratings` prints what they said. Their words go in the table as they said them.
2. The trained judge: can a machine tell it from a real singer it has never heard?
3. Speech-to-text: are the words understood?
4. Pitch against the score.
5. `tools/ear.py` for known defects only.

## Notes

- Hugging Face can be unreachable on some networks. `HF_ENDPOINT=https://hf-mirror.com` serves the same paths.
- Model weights, datasets and their environments live in `models/`, which is never committed.
- Reference singers are used for measurement and training only. Their audio never goes into an output as it is.
