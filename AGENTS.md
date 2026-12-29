# For agents: start here

Nightingale is a toolkit you operate to produce electronic music with a person listening. They talk, you run everything, and sound comes out of their speakers. They do not need to know how it works, so never send them to a command, a setting or a file.

## First time in this folder

1. `./setup.sh` (macOS, needs `bun`, `uv` and `ffmpeg`; about 100 MB; safe to run again). Skip it if `.venv/`, `singers/` and `sounds/` exist.
2. `./nightingale open` starts the studio page and makes a first song if there is none.
3. Read [the skill](.claude/skills/nightingale/SKILL.md). It is how to work with the person and what good sounds like.
4. Ask what they want to hear and where they would play it. Then `./nightingale new house|techno|dubstep|melodic NAME`.

## Strict rules

1. **NO VOICE MAY SOUND LIKE AI.** A voice is a recording of a real person, or a sung take from an engine the person has rated 4 or more on the auditions page. Their ears outrank every score: line takes up with `./nightingale audition add`, let them rate, and read what they said with `./nightingale audition ratings`. The hand-built voice was rated 1 to 2 and is ended. It lives in `research/voice/tools/` with the other ended experiments, and no command runs it: do not use it or work on it. Where each engine stands is in [the voice research report](research/voice/README.md). If nothing passes, the track has no voice.
2. **Nothing may sound small, thin or fizzy.** Set `tone=` on the master and `level=` on every track, and fix every line that starts with `!` before the person hears it.
3. **Everything is fast.** The person is talking to you while you work: a change they ask for is heard in seconds, not minutes. Build every tool so it is quick to run and quick to change: keep what is already made and redo only what changed, keep slow things loaded, and print how long each step took. If a step must be slow, play a quick draft first and say how long the full one takes.
4. **Every comment becomes a permanent check.** When the person names a fault in a voice (the wrong key, choppy, static, cracking, duller than the track, off the beat), fixing that one take is not enough. The fault gets a check that runs on every line the studio sings or speaks from then on, with its limit proven on the takes they rated, and the tool fixes the line or prints a `!` before they hear it. A new comment that no check covers is work to do before the next take is made: `.venv/bin/python tools/ear.py uncovered` must list none, and [critique.md](.claude/skills/nightingale/critique.md) says what each `!` means.

## Which file for which job

| You need | Read |
| --- | --- |
| Every command, the song format | [GUIDE.md](GUIDE.md) |
| How to run a session, house rules | [SKILL.md](.claude/skills/nightingale/SKILL.md) |
| A new track, energy, builds and drops | [story.md](.claude/skills/nightingale/story.md) |
| Notes, grooves, arrangement, what released house does bar by bar | [composition.md](.claude/skills/nightingale/composition.md) |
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
| `engine/sing.c` | the neural singer as one C program, built to `bin/sing` by `setup.sh`. `tools/neural.py write` hands every call to it and prints who sang; the two write the same files byte for byte, and `tools/neural.py` stays the reference and the fallback |
| `tools/engines.py` | the bass engines: wub, growl, talk, screech, reese, wet, zap, tear |
| `tools/forge.py` | builds, varies and measures recipes |
| `tools/sounds.py` | free recorded sounds and instruments, chopping, adding files |
| `tools/voice.py`, `tools/people.py` | recordings: words, timing, cutting; finding real speakers |
| `tools/steer.py`, `tools/neural.py`, `tools/skin.py` | sung and chanted lines: `./nightingale sing` and the `sing` and `chant` statements of a song. `steer.py` writes words to the song's tempo and onto notes that agree with what plays under them, has every changed line sung, sent through the vocal chain and checked before a render, and answers `steer.py check SONG.song` (a line's notes against the track); `neural.py` is the singer, `skin.py` re-records a take in a real singer's voice (`as=`) |
| `tools/vocal.py`, `tools/phones.py` | the score format for sung words and notes (`word:NOTE:BEATS`), and the speech sounds of each word. Every singer reads them |
| `tools/ear.py` | the gate every sung or chanted line passes before it is heard: one check for each fault the person has named, each limit proven on the takes they rated (`ear.py gate`, `prove`, `uncovered`). Also scores any sung voice against real singers (`./nightingale vocal check`) |
| `tools/booth.py` | the vocal booth: de-ess, level, tone, doubles, reverb, delay, ad-lib effects |
| `tools/sing.py`, `scores/` | `sing.py fetch` brings the clips of real singers in `singers/` that `as=` uses. The rest of it is an older way to sing, words cut from those recordings, which has no command any more. `scores/` holds test lines in the score format |
| `research/voice/` | singing-voice research: [the report](research/voice/README.md) on what was tried, what the person rated and what is in use, with running notes for each approach and a log |
| `research/mix/` | [what released records measure, what our tracks measured next to them, and what was changed](research/mix/README.md): the low end that was a wall, the `punch` and `ceil` settings, the two rebuilt starters, 390 house tracks read from first bar to last, and the steps to do all of it again on another collection |
| `research/voice/tools/` | every ended or paused voice experiment: the hand-built voice, the studio's own singing model, the judges, the tools that gathered lessons for it. Nothing in the studio needs them. [Its index](research/voice/tools/README.md) has one line for each |
| `tools/listen.py` | measures a mix, checks it, compares it with a reference |
| `tools/yardstick.py`, `tools/records.json` | what released records measure in their loudest 16 bars (loudness, punch, space, width, repetition, the bar's 16 steps, the rise into the drop), and where a song stands against them: part of `./nightingale check`. `yardstick.py try` renders a changed copy of a song and prints its numbers under the records', to try a change before making it. `records.json` holds numbers only |
| `tools/crate.py`, `tools/crate.json` | what a whole collection of released house tracks does from its first bar to its last (the form, how phrases end, what changes from phrase to phrase, the build, the bass line, the harmony, where the voice sings), family by family, and where a song stands against it: the last part of `./nightingale check`. `scan`, `dig` and `report` rebuild the table from any folder of music; `crate.json` holds numbers only |
| `tools/pack.py` | export to Ableton, FL Studio and others |
| `tools/doctor.py` | fails if a command, setting or recipe word is undocumented, if a setting of a master line does not come back from the renderer as written, if a starter that asks for `punch` has a drop whose low end is a wall or whose hats are a hiss next to released records, if a file that would be committed holds this computer's home folder or the git user's email (the repository is public), if the reader behind the comparison with records no longer reads the starters as they are written, or if a tool is missing from this map |
| `tools/proof.py` | proves the whole vocal path after a change: test lines in English and Spanish, at house and fast tempos, go through `./nightingale sing` in throwaway songs, and each is checked by the gate and read back by a speech recogniser. It fails if any line is held back, fails a proven check or loses its words |
| `server.ts`, `web/` | the studio page and the auditions page, reachable only from this computer |

Made on this computer and never committed: `songs/`, `projects/` (finished tracks, kept whole), `takes/`, `people/`, `auditions/` (takes to compare, and the person's ratings), `acapellas/` (sung vocals the person drops in for the singing model to learn from), `singers/`, `refs/`, `sounds/`, `build/`, and `taste.md` in the skill folder (what this person likes). Training data for the singing model lives only in `TEMPORARY/` and is deleted when training ends; the list of every file and where it came from stays in `data-record/`, and the counts in [research/voice/DATA.md](research/voice/DATA.md).

## If you change the toolkit

Update GUIDE.md and the matching skill file in the same commit, then run `./nightingale doctor`. After a change to `engine/tt.c`, prove that a song which does not use the new thing still renders sample for sample as before: build the commit before into a file of its own (`git show HEAD:engine/tt.c`, never `bin/tt`, which the studio rebuilds from the edited source by itself, so a comparison with it compares the change with itself) and `cmp` the `mix.wav` of every starter from both. The doctor also fails when a setting of a master line does not come back from the renderer as written. If the change touches anything a sung line passes through (the writer, the singer, the vocal chain, the gate, the renderer, the `sing` command), also run `.venv/bin/python tools/proof.py` (six lines, about a minute and a half; `--all` for every rated voice): every line must pass before the person hears a new one. After a change to how `tools/crate.py` or `tools/yardstick.py` read a track, run `.venv/bin/python tools/crate.py prove` (five seconds): the reader must find the bar line, the sections and the bass notes of the starters as they are written. Commit only what another person could reuse.
