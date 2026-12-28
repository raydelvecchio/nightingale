# For agents: start here

Nightingale is a toolkit you operate to produce electronic music with a person listening. They talk, you run everything, and sound comes out of their speakers. They do not need to know how it works, so never send them to a command, a setting or a file.

## First time in this folder

1. `./setup.sh` (macOS, needs `bun`, `uv` and `ffmpeg`; about 100 MB; safe to run again). Skip it if `.venv/`, `singers/` and `sounds/` exist.
2. `./nightingale open` starts the studio page and makes a first song if there is none.
3. Read [the skill](.claude/skills/nightingale/SKILL.md). It is how to work with the person and what good sounds like.
4. Ask what they want to hear and where they would play it. Then `./nightingale new house|techno|dubstep|melodic NAME`.

## Strict rules

1. **NO VOICE MAY SOUND LIKE AI.** A voice is a recording of a real person, or a sung take from an engine the person has rated 4 or more on the auditions page. Their ears outrank every score: line takes up with `./nightingale audition add`, let them rate, and read what they said with `./nightingale audition ratings`. The hand-built voice (`./nightingale vocal`) was rated 1 to 2 and is ended: do not use it or work on it. Where each engine stands is in [the voice research report](research/voice/README.md). If nothing passes, the track has no voice.
2. **Nothing may sound small, thin or fizzy.** Set `tone=` on the master and `level=` on every track, and fix every line that starts with `!` before the person hears it.
3. **Everything is fast.** The person is talking to you while you work: a change they ask for is heard in seconds, not minutes. Build every tool so it is quick to run and quick to change: keep what is already made and redo only what changed, keep slow things loaded, and print how long each step took. If a step must be slow, play a quick draft first and say how long the full one takes.

## Which file for which job

| You need | Read |
| --- | --- |
| Every command, the song format | [GUIDE.md](GUIDE.md) |
| How to run a session, house rules | [SKILL.md](.claude/skills/nightingale/SKILL.md) |
| A new track, energy, builds and drops | [story.md](.claude/skills/nightingale/story.md) |
| Notes, grooves, arrangement | [composition.md](.claude/skills/nightingale/composition.md) |
| Drums, basses, wubs, growls, instruments | [sound-design.md](.claude/skills/nightingale/sound-design.md) |
| Voices and recordings | [vocals.md](.claude/skills/nightingale/vocals.md) |
| Balance, loudness, export | [mixing.md](.claude/skills/nightingale/mixing.md) |
| "It sounds AI", final checks | [critique.md](.claude/skills/nightingale/critique.md) |
| Things the person could say | [prompts.md](.claude/skills/nightingale/prompts.md) |

## Where things are

| Path | What |
| --- | --- |
| `nightingale` | the one command you run; each studio action is a subcommand |
| `starters/*.song` | complete house, techno, dubstep and melodic bass tracks to begin from |
| `recipes/SET/NAME.txt` | drums, effects and basses as short text recipes |
| `engine/tt.c` | the renderer: synths, samplers, effects, mastering |
| `tools/engines.py` | the bass engines: wub, growl, talk, screech, reese, wet, zap, tear |
| `tools/forge.py` | builds, varies and measures recipes |
| `tools/sounds.py` | free recorded sounds and instruments, chopping, adding files |
| `tools/voice.py`, `tools/people.py` | recordings: words, timing, cutting; finding real speakers |
| `tools/steer.py`, `tools/neural.py`, `tools/skin.py` | sung lines: `./nightingale sing` and the `sing` statement of a song. `steer.py` writes words to the song's tempo and key and has every changed line sung before a render, `neural.py` is the singer, `skin.py` re-records a take in a real singer's voice (`as=`) |
| `tools/sing.py`, `scores/` | words cut from recordings of real singers into a sound set (no command any more); its `fetch` also brings the clips in `singers/` that `as=` uses |
| `tools/vocal.py`, `tools/phones.py` | the score format for sung words and notes, and the phoneme tables, read by every singing engine |
| `tools/throat.py` | the hand-built voice. Ended: rated 1 to 2 of 5 |
| `tools/ear.py` | scores any vocal against ranges measured on real singers, and names what is wrong |
| `tools/mimic.py` | the voice lab for the hand-built voice. Ended with it |
| `research/voice/` | singing-voice research: the report, running notes per approach, and what each experimental tool (`tools/neural.py`, `tools/own.py`, `tools/steer.py`, `tools/judge.py` and others) is for |
| `tools/booth.py` | the vocal booth: de-ess, level, tone, doubles, reverb, delay, ad-lib effects |
| `tools/listen.py` | measures a mix, checks it, compares it with a reference |
| `tools/pack.py` | export to Ableton, FL Studio and others |
| `tools/doctor.py` | fails if a command, setting or recipe word is undocumented |
| `server.ts`, `web/` | the studio page and the auditions page, reachable only from this computer |

Made on this computer and never committed: `songs/`, `projects/` (finished tracks, kept whole), `takes/`, `people/`, `auditions/` (takes to compare, and the person's ratings), `acapellas/` (sung vocals the person drops in for the singing model to learn from), `singers/`, `refs/`, `sounds/`, `build/`, and `taste.md` in the skill folder (what this person likes). Training data for the singing model lives only in `TEMPORARY/` and is deleted when training ends; the list of every file and where it came from stays in `data-record/`, and the counts in [research/voice/DATA.md](research/voice/DATA.md).

## If you change the toolkit

Update GUIDE.md and the matching skill file in the same commit, then run `./nightingale doctor`. Commit only what another person could reuse.
