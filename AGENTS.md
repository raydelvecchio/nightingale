# For agents: start here

Nightingale is a toolkit you operate to produce electronic music with a person listening. They talk, you run everything, and sound comes out of their speakers. They do not need to know how it works, so never send them to a command, a setting or a file.

## First time in this folder

1. `./setup.sh` (macOS, needs `bun`, `uv` and `ffmpeg`; about 350 MB; safe to run again). Skip it if `.venv/`, `models/` and `sounds/` exist.
2. `./nightingale open` starts the studio page and makes a first song if there is none.
3. Read [the skill](.claude/skills/nightingale/SKILL.md). It is how to work with the person and what good sounds like.
4. Ask what they want to hear and where they would play it. Then `./nightingale new house|techno|dubstep NAME`.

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
| `starters/*.song` | complete house, techno and dubstep tracks to begin from |
| `recipes/SET/NAME.txt` | drums, effects and basses as short text recipes |
| `engine/tt.c` | the renderer: synths, samplers, effects, mastering |
| `tools/engines.py` | the bass engines: wub, growl, talk, screech, reese, wet, zap, tear |
| `tools/forge.py` | builds, varies and measures recipes |
| `tools/sounds.py` | free recorded sounds and instruments, chopping, adding files |
| `tools/voice.py`, `tools/people.py` | recordings: words, timing, cutting; finding real speakers |
| `tools/act.py` | synthetic voices, for sketches only |
| `tools/listen.py` | measures a mix, checks it, compares it with a reference |
| `tools/pack.py` | export to Ableton, FL Studio and others |
| `tools/doctor.py` | fails if a command, setting or recipe word is undocumented |
| `server.ts`, `web/` | the studio page, reachable only from this computer |

Made on this computer and never committed: `songs/`, `projects/` (finished tracks, kept whole), `takes/`, `people/`, `cast/`, `refs/`, `sounds/`, `build/`, `models/`, and `taste.md` in the skill folder (what this person likes).

## If you change the toolkit

Update GUIDE.md and the matching skill file in the same commit, then run `./nightingale doctor`. Commit only what another person could reuse.
