# Research tools for the singing voice

Every file here is an experiment that ended or is paused. **Nothing in the studio needs this folder.** `./nightingale sing` and the `sing` statement of a song run on `tools/` alone. These files are kept because each one cost real work and its results are in the report.

- What was tried, what the person rated and what was decided: [the report](../README.md).
- Every data and training action, by time: [the log](../LOG.md).
- These files lived in `tools/` until 2026-12-28. In older notes and in the log, `tools/NAME.py` means `research/voice/tools/NAME.py`.

## One line each

| Tool | What it was for | How it ended | Its story |
| --- | --- | --- | --- |
| `own.py` | the studio's own singing model, trained on this computer from recordings of real singers | stopped at step 46,000 on 2026-12-28: "converges on the same style". Every save is kept in `models/own/` | [own.md](../notes/own.md) |
| `teach.py` | sung lines with exact timings, made by the neural singer for `own.py` to learn from | stopped with the model it taught | [neural.md](../notes/neural.md), "Teacher clips" |
| `corpus.py` | house vocals as lessons for `own.py`: takes the voice out of a track, checks it and labels it | stopped with the model. Its data is in `TEMPORARY/` and is deleted when training ends | [data.md](../notes/data.md) |
| `align.py` | where every word and speech sound starts and ends in a sung recording | works. `corpus.py` and `chant.py` use it | [data.md](../notes/data.md) |
| `gather.py` | fetches sung vocals that websites offer as downloads, and keeps a record of each file | stopped with the model | [sources.md](../notes/sources.md) |
| `cast.py` | voices made from a description, and an index of real singers | the speaking voices were liked. A sung take re-recorded in an invented voice was rated 2 to 3 | [cast.md](../notes/cast.md) |
| `chant.py` | a spoken or chanted hook on the beat, in a described voice | closed. Rated 1 to 3: "the ai generated tiktok voice, not sang, just spoken" | [chant.md](../notes/chant.md) |
| `sampler.py` | a singer joined together from pieces of real singers' recordings | closed. Rated 2: "super choppy / fading in and out" | [sampler.md](../notes/sampler.md) |
| `judge.py` | a model trained to tell a real voice from a built one, and the scoreboard for `own.py` | does not predict the person's ratings: right about as often as a coin | [judge.md](../notes/judge.md) |
| `listener.py` | a model that listens to a vocal and says in words what is wrong | paused. It called every hand-built take human | [listener.md](../notes/listener.md) |
| `muse.py` | sung vocals from a model that writes whole songs (ACE-Step) | ended. It writes its own tune, so it cannot be steered note by note | [muse.md](../notes/muse.md) |
| `throat.py` | the hand-built voice: a larynx and a mouth drawn by hand, with no recordings | ended. Rated 1 to 2 after five rounds of fixes | [voice-lab.md](../notes/voice-lab.md) |
| `voicebox.py` | a second throat for the hand-built voice, made from measurements of real singers | ended with it | [voice-lab.md](../notes/voice-lab.md) |
| `built.py` | the singer that drove the throat: it reads a score and performs it. Until 2026-12-28 it was the larger half of `tools/vocal.py` | ended with it | [voice-lab.md](../notes/voice-lab.md) |
| `mimic.py` | the voice lab: measures real singers and fits the hand-built voice to them | ended with it | [voice-lab.md](../notes/voice-lab.md) |

## Running one

    .venv/bin/python research/voice/tools/NAME.py

- Each finds the repository by itself, so it runs from any folder.
- With no arguments each prints its commands, or lists what it has. That changes nothing. `throat.py` and `voicebox.py` have no commands: other files import them.
- Most start again in their own Python under `models/NAME/` when that folder exists.
- Their data is in `models/`, `cast/`, `TEMPORARY/` and `singers/`, which are never in git. On a fresh copy of the repository most commands will only say what is missing.
- Older helper scripts under `models/own/src/` (never in git) still look for `own.py` in `tools/`. Start them with `PYTHONPATH=research/voice/tools` in front.
- Do not start training, a download or a long render to see whether a tool works. Read its first lines.

## Where they touch the studio

These files import the studio's tools, and the studio does not import them. They use `tools/phones.py` (the speech sounds of a word) and `tools/vocal.py` (the score format). Some also use `tools/neural.py`, `tools/steer.py`, `tools/ear.py` and `tools/booth.py`.

Their own data is in [../data/](../data): the numbers measured for the hand-built voice, and one test score for it. The test lines they sing are in `scores/` at the top, shared with the studio.

Two things in the studio still reach into this folder. Both work when it is absent:

- `tools/steer.py` runs `own.py` for `--engine own`, `steer.py cast` and `steer.py prove own`. Without `own.py` it says so. The neural singer is the default and needs nothing from here.
- `tools/vocal.py` hands `perform` on to `built.py`. This is for one setting of `tools/neural.py`, `pitch=curve`, which borrows the hand-built voice's pitch line and which nothing uses. Without `built.py` the neural singer keeps its own pitch.
