# Nightingale guide

Nightingale is a studio you talk to. The person describes a sound; the assistant edits a text file, renders it in a second or two, and plays it back on the studio page. The next step after any change is always to let them hear it.

This file is the reference: commands and song format. How to work, and how to make it good, is in the skill at [.claude/skills/nightingale/SKILL.md](.claude/skills/nightingale/SKILL.md). Read that first.

There is no interface for most of this. The person talks; the agent runs the commands.

## Commands

    ./nightingale open                 open the studio page
    ./nightingale songs | new house|techno|dubstep|melodic NAME | use NAME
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

Voices (details in vocals.md). Recordings of real people, or sung takes from an engine the person rated 4 or more. The built voice behind `vocal` is ended (rated 1 to 2); its commands remain for the score format:

    ./nightingale sing "WORDS" [--who "a deep man"] [--as f1|f3|m1|m3] [--at SECTION | --bar N] [--name NAME] [--level -9]
                                                           words in, a sung line in the current song out: written to its tempo, key and swing, sung by the neural singer,
                                                           put in front in that section (the first drop when none is given), rendered and played. It prints the seconds of each step.
                                                           Also --voice azure|leona|tiger|canary, --bars 2, --feel chant|sung, --seed N, --once (no answering repeat), --quiet (do not start playing).
                                                           The same --name again replaces that line and keeps its place, voice and track
    ./nightingale vocal SCORE                              sing a score of words and notes with the built voice, as a playable sound set
    ./nightingale vocal try "words" [BODY] [NOTE] | bodies | judge SET     test a body or a word; list bodies; can the words be understood
    ./nightingale vocal check FILE... | compare A B        human score 0-100 against real singers, with a `!` line for each defect
    ./nightingale vocal lab ...                            the voice lab (tools/mimic.py): study, re-sing and fit against a real vocal
    ./nightingale audition                                 open the auditions page: takes lined up to play, compare and rate from 1 (a robot) to 5 (a person)
    ./nightingale audition add GROUP FILE... [--line "text"] | about GROUP "Title" "what it is" [PLACE] | ratings | drop GROUP[/NAME]
    ./nightingale audition shelve [GROUP[/NAME]...] | unshelve GROUP[/NAME]...   put groups or single takes away so the page shows only what is being worked on (takes and ratings are kept), or bring them back
    ./nightingale people [search "WORDS" [LANGUAGE] | get ITEM [CHAPTER NAME] | find "WORDS" | fetch]

Every render writes a tagged 24-bit AIFF to `~/Music/Nightingale`. A package goes to `~/Music/Nightingale/TITLE project` and opens with `START HERE.txt`, which has the steps for each program.

## Song format

One statement per line. `#` starts a comment. A step is a 16th note; 16 steps are a bar.

    title, key (A minor), bpm (60-220), swing (50 straight to 75), master loud=-9 drive=1.3
    seed 7                 which random choices are used
    groove 0 5 1 8 ...     16 numbers: ms late (or early) for each step of the bar
    accent 0 -1 0.5 ...    16 numbers: dB for each step of the bar
    story SECTION | what happens here (optional planning note, not shown on the page)
    voice NAME settings | words
    sing NAME settings | @BEAT word:NOTE:BEATS ...
    track NAME KIND settings
    pattern NAME TRACK steps
    section NAME BARS pattern pattern[changes] ...

**voice**: `take=RECORDING` plays a recording of a person. `from` `to` (seconds of the original) keep part of it, and `land` (seconds) is the moment that falls on the step, with whatever comes before it played early. `snap` 0-1 slides the whole line toward the grid without stretching it, `speed` works like a sampler and is limited to one semitone (0.944 to 1.059), `dirt` 0-1, `dry=1` skips the vocal chain. A recording is never tuned, stretched or shifted. A voice in a song is a recording of a real person (`voice`), or a line sung by an engine the person rated 4 or more (`sing`); nothing else exists here, on purpose.

**sing**: a line sung from text. `sing hook voice=tiger | @0.5 my:E3:0.5 boo/ty:E3/G3:0.5/0.5 shake:G3:1 @8.5 my:E3:0.5 ...` After the `|`, each phrase starts with `@BEAT` and each word is `word:NOTE:BEATS`. The syllables of a word share it with `/` (`boo/ty:E3/G3:0.5/0.5`), `~` moves inside one syllable (`oh:E3~G3:0.5~0.5`), and `_:1` is a rest of one beat. Beat 0 is the step where a pattern puts the line, which should be a bar line; `@-0.5` starts half a beat before it. Beats are plain musical beats: the song's swing and groove are applied when the line is sung.
`voice` is the singer: `azure` or `leona` (women), `tiger` or `canary` (men), or one of its colours as `tiger/tiger_disco`. `as=f1`, `f3`, `m1` or `m3` re-records the sung take in the voice of a real trained singer (two women, two men, from a clip of them singing); the person rated those re-recordings 4 and 5. Leave `as` out for the singer's own voice, which is faster. Optional controls: `gender` -1 to 1 (a smaller, brighter throat or a larger, darker one), `breath` and `voicing` in dB, `tension` -1 to 1, `vib` 0-2, `life` 0-2, `expr` 0-1, `tune` 0-1, `push` (ms late), `key` (semitones the singer hears the line moved by, to reach a better register), `speed`, `rate`, `air`, `tight=1` (sung three times to pull each vowel onto the beat: three times the wait, and no closer when measured), `seed` (another performance of the same line). Only azure has `breath`, `tension` and `voicing`; the others take `gender` up to 0.15; `energy` is for voices that have a loudness control, which none of the four has.
A sung line plays like a recording: `track hook vox lead=1 level=-9`, `pattern hook_drop1 hook hook .*255`, and the pattern named in a section. So it has what any track has: `level`, `rev`, `dly`, `hp`, `duck`, changes in a section, mute and solo, a stem. A render sings again only the lines whose text changed (or the song's tempo, swing or groove) and plays the others from what is already sung: about 10 seconds for a changed four-bar line, nothing for the rest. A line with `as=` plays in the singer's own voice first and takes about 35 seconds more the first time; after that the re-recording is kept.

**master**: `loud` is the finished loudness, `drive` the density. `tone=house|techno|melodic|heavy` measures the loud parts after mastering and corrects the balance to what released records of that kind measure, so low end and hiss come out right without anyone diagnosing them. A render prints a line starting with `!` for anything it could not fix.

**level**: on any track, sets how loud its loud moments are, in dB, after every filter, drive and effect. Use it instead of `gain`: it always does what it says. Kick, snare and bass sit around -9 to -14, chords and voices -14 to -18, hats and air -24 to -30.

**track kinds**: kick, hat, clap, snare, perc, shaker, ride, crash, riser, down, impact, synth, vox, kit, keys.
Any track: `level` dB (or `gain`), `lead=1` (this track is in front, usually the voice: the master leaves it out when it measures the balance, so it is not turned down to fit), `pan`, `hp`, `lp`, `drive`, `duck` 0-1 (dips under the kick) with `rel` seconds, `rev` with `size`, `dly` with `dtime` steps and `dfb`, `crush` (old sampler rate, Hz), `wow` (tape wobble, ms).
Feel, on any track: `loose` (random timing, ms), `push` (always late by ms, minus is early), `vary` 0-1 (each hit a little different), `hum` (loudness differences), `drift` (slow wandering, octaves).
kit: `set=NAME` plays recordings from `sounds/NAME`, a new take each hit. `pitch`, `decay`, `back=1` reverse, `loop=1` fills held notes, `trigger=1` makes it duck the others as a kick does, `art=NAME` is the sound `x` plays.
keys: `set=piano`, `set=sax` or `set=vibes` plays a recorded instrument by note, like a synth track. `r` is the ring after the finger lifts, `strum` the ms between fingers.
Drums: `tune` Hz, `decay`, `open`, `tone` Hz, `punch`, `click`, `snap`, `width`, `noise`, `fm`, `ratio`. riser, down, impact: `len` bars.
synth: `wave` saw|square|sine|tri|fm, `uni` 1-7 with `det` cents, `sub`, filter `cut` `res` `env` (octaves) `fd` (seconds), amp `a d s r`, `gate`, `glide`, `fm`, `ratio`, `lfo` (length in steps) with `lfoamt` octaves, `width`, `noise`.

**steps**: drums use `x` hit, `X` accent, `g` ghost, `o` open, `.` rest. Notes are separated by spaces: `A1`, `A3+C4+E4` chord, `!` accent, `?` soft, `~` slide into the next note, `_` hold, `.` rest, `.*7` repeat. vox patterns use the names of `voice` and `sing` lines, and kit patterns use sound names, which also pitch with the track's `pitch`. After any note or name: `%60` plays 60% of the time, `/4` only every fourth time round, `:3` rolls, `^` throws it into the delay, `<` backwards, `@2.5` starts that many steps in. In grids, `r` is a hit half the time. `|` is only for reading. Patterns must fill whole bars, and they loop.

**changes in a section**, no spaces inside the brackets: `gain lp hp cut rev dly` take a value or a sweep (`lp=300>9000`), `lfo=2`, `from=9`, `to=12` (bars, counted from 1), `on=8/8` (bar 8 of every 8), `gap=8/4` (silence the last 4 steps of every 8 bars), `swap=0.25` (that share of off-beat hits dropped, softened or lifted). They apply to the whole track while that pattern runs.
