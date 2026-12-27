# Voice research

Experiments toward a singing voice that sounds human and can be steered note by note. This folder is a lab notebook: what was tried, what was measured, what a person said when they heard it. Nothing here is finished. Tools that prove themselves move to `tools/` and get documented in GUIDE.md.

The rule for every entry: a person's ears outrank every score.

## Log

| # | Approach | State | What a listener said | What we learned |
| --- | --- | --- | --- | --- |
| 1 | Words cut from recordings of real singers (`tools/sing.py`) | works | too choir-like, not a pop voice | real, but only the words and notes those singers happened to sing |
| 2 | Hand-written larynx and mouth (`tools/throat.py`, `tools/vocal.py`) | works, fully steerable | "way better" at first, then "insanely robotic, not human whatsoever" | a hand-set source and filter does not sound human, however well it measures. Kept as a guide: it says exactly what to sing |
| 3 | Defect detectors (`tools/ear.py`) | works | the voice scored 93 to 100 and still sounded like a robot | a checklist of known defects is not a measure of humanness. Use it to catch scratches, clicks and frozen notes only |
| 4 | Vocal booth (`tools/booth.py`) | works, measured | not yet heard | de-ess, level, tone, doubles, plate, delay, ad-lib effects |
| 5 | A judge that is trained to tell real from built (`tools/judge.py`) | in progress | | score = how often it is fooled, on singers it has never heard; retrained on every new render so it only gets harder |
| 6 | Measured mouth shapes in place of hand-set ones (`tools/voicebox.py`, `tools/mimic.py`) | in progress | | |
| 7 | Neural singer driven by our score (`tools/neural.py`) | in progress | | |
| 8 | Re-skin: the built voice as the performance, a model as the timbre; spectrogram pictures to sound (`tools/skin.py`) | in progress | | |
| 9 | Song models from lyrics and a style, vocal pulled out as a stem (`tools/muse.py`) | in progress | | |
| 10 | Our own singing model, trained here on real singing (`tools/own.py`) | in progress | | |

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
