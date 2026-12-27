# Nightingale guide

Nightingale is a studio you talk to. The person describes a sound; the assistant edits a text file, renders it in a second or two, and plays it back on the studio page. The next step after any change is always to let them hear it.

This file is the reference: commands and song format. How to work, and how to make it good, is in the skill at [.claude/skills/nightingale/SKILL.md](.claude/skills/nightingale/SKILL.md). Read that first.

There is no interface for most of this. The person talks; the agent runs the commands.

## Commands

    ./nightingale open                 open the studio page
    ./nightingale songs | new house|techno|dubstep NAME | use NAME
    ./nightingale render "note"        render, save a version, load it in the page
    ./nightingale versions | undo | restore N
    ./nightingale ab 3 5               load two versions; X switches between them
    ./nightingale now                  what they are hearing right now
    ./nightingale play [drop1a | 40 | 1:20] | pause | loop drop1a | loop 41 49 | loop off
    ./nightingale solo bass,kick | mute vox | full
    ./nightingale say "text"           show a line on the page
    ./nightingale check [reference]    levels, repetition, parts and energy per section, and warnings
    ./nightingale ref FILE NAME        measure a reference track (saves numbers only)
    ./nightingale takes | take [NAME] [es|en]    list recordings; words, timing and melody of one (newest by default)
    ./nightingale import FILE NAME     use an audio file as a recording
    ./nightingale export [zip]         a package for Ableton, FL Studio and others: stems, MIDI, sounds, settings
    ./nightingale snapshot "note"      keep a finished track whole in projects/: master, stems, MIDI, sounds, voices, settings
    ./nightingale spark                random creative constraints
    ./nightingale doctor               check that tools, docs, recipes and songs agree

Sounds, drums and the bass engines for wubs and growls (details in the skill's sound-design.md):

    ./nightingale hear SET | SET/SOUND | RECORDING ...     play sounds or recordings as pads
    ./nightingale sound list | fetch | make | vary | keep | info | all | add | chop | resample | pack

Voices (details in vocals.md). Real people first; `cast` and `act` are synthetic and only for sketches:

    ./nightingale people [search "WORDS" [LANGUAGE] | get ITEM [CHAPTER NAME] | find "WORDS" | fetch]

    ./nightingale cast NAME "description" | cast NAME pick N | cast NAME from RECORDING
    ./nightingale act NAME "words" [COUNT] [LABEL]

Every render writes a tagged 24-bit AIFF to `~/Music/Nightingale`. A package goes to `~/Music/Nightingale/TITLE project` and opens with `START HERE.txt`, which has the steps for each program.

## Song format

One statement per line. `#` starts a comment. A step is a 16th note; 16 steps are a bar.

    title, key (A minor), bpm (60-220), swing (50 straight to 75), master loud=-9 drive=1.3
    seed 7                 which random choices are used
    groove 0 5 1 8 ...     16 numbers: ms late (or early) for each step of the bar
    accent 0 -1 0.5 ...    16 numbers: dB for each step of the bar
    story SECTION | what happens here (optional planning note, not shown on the page)
    voice NAME settings | words
    track NAME KIND settings
    pattern NAME TRACK steps
    section NAME BARS pattern pattern[changes] ...

**voice**: `take=RECORDING` plays a recording or performance. `from` `to` (seconds of the original) keep part of it, and `land` (seconds) is the moment that falls on the step, with whatever comes before it played early. `snap` 0-1 pulls word starts to the grid, `beats` sets an exact length, `shift` semitones, `formant` (below 1 is a bigger body), `dirt` 0-1, `dry=1` skips the vocal chain. `tune` 0-1 pulls the pitch to the key (off unless set), `notes=A2,C3` to exact notes. With a take, `speed` works like a sampler: 1.189 is three semitones up and faster. Without `take`, `by` picks a quick sketch voice (Spanish: em_alex, em_santa, ef_dora; English with `lang=en-us`: am_michael, af_heart).

**track kinds**: kick, hat, clap, snare, perc, shaker, ride, crash, riser, down, impact, synth, vox, kit, keys.
Any track: `gain` dB, `pan`, `hp`, `lp`, `drive`, `duck` 0-1 (dips under the kick) with `rel` seconds, `rev` with `size`, `dly` with `dtime` steps and `dfb`, `crush` (old sampler rate, Hz), `wow` (tape wobble, ms).
Feel, on any track: `loose` (random timing, ms), `push` (always late by ms, minus is early), `vary` 0-1 (each hit a little different), `hum` (loudness differences), `drift` (slow wandering, octaves).
kit: `set=NAME` plays recordings from `sounds/NAME`, a new take each hit. `pitch`, `decay`, `back=1` reverse, `loop=1` fills held notes, `trigger=1` makes it duck the others as a kick does, `art=NAME` is the sound `x` plays.
keys: `set=piano`, `set=sax` or `set=vibes` plays a recorded instrument by note, like a synth track. `r` is the ring after the finger lifts, `strum` the ms between fingers.
Drums: `tune` Hz, `decay`, `open`, `tone` Hz, `punch`, `click`, `snap`, `width`, `noise`, `fm`, `ratio`. riser, down, impact: `len` bars.
synth: `wave` saw|square|sine|tri|fm, `uni` 1-7 with `det` cents, `sub`, filter `cut` `res` `env` (octaves) `fd` (seconds), amp `a d s r`, `gate`, `glide`, `fm`, `ratio`, `lfo` (length in steps) with `lfoamt` octaves, `width`, `noise`.

**steps**: drums use `x` hit, `X` accent, `g` ghost, `o` open, `.` rest. Notes are separated by spaces: `A1`, `A3+C4+E4` chord, `!` accent, `?` soft, `~` slide into the next note, `_` hold, `.` rest, `.*7` repeat. vox patterns use voice names and kit patterns use sound names, which also pitch with the track's `pitch`. After any note or name: `%60` plays 60% of the time, `/4` only every fourth time round, `:3` rolls, `^` throws it into the delay, `<` backwards, `@2.5` starts that many steps in. In grids, `r` is a hit half the time. `|` is only for reading. Patterns must fill whole bars, and they loop.

**changes in a section**, no spaces inside the brackets: `gain lp hp cut rev dly` take a value or a sweep (`lp=300>9000`), `lfo=2`, `from=9`, `to=12` (bars, counted from 1), `on=8/8` (bar 8 of every 8), `gap=8/4` (silence the last 4 steps of every 8 bars), `swap=0.25` (that share of off-beat hits dropped, softened or lifted). They apply to the whole track while that pattern runs.
