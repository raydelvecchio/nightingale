# Nightingale guide

Nightingale is a studio you talk to. The person describes a sound; the assistant edits a text file, renders it in a second or two, and plays it back on the studio page. The next step after any change is always to let them hear it.

## Working together

1. Run `./nightingale now` first. It says what they are hearing: song, version, bar, section, loop, markers (they press M) and which take is being recorded. "This part" means that bar.
2. Edit `songs/<song>.song`. Change what was asked and little else.
3. `./nightingale render "what changed"`, then `./nightingale play <section>` or `loop <section>` at the spot that changed.
4. Run `check` after mix or arrangement changes, with a reference when there is one. It measures; it cannot judge taste. Never claim to have heard the track.
5. Reply in one or two spoken-style sentences: what changed and what to listen for. Then ask one question that moves the track forward, or offer two versions with `ab`.

When they like a change, commit the song with a short message about the sound ("Deeper bass in both drops") and push. Commit tool changes separately. Commits carry only the owner's name: no co-author or "generated with" lines.

Messages are dictated, so expect misheard words ("high hats", "base", "cloney"). Go with the obvious musical meaning. If a request is vague ("make it dirtier"), make a clear first move instead of asking.

A reference track sets targets for tempo, balance, energy and structure. Do not copy its melody, lyrics or audio.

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
    ./nightingale check [reference]    levels per section, silent tracks, notes outside the key
    ./nightingale ref FILE NAME        measure a reference track (saves numbers only)
    ./nightingale takes | take [NAME] [es|en]    list recordings; words, timing and melody of one (newest by default)
    ./nightingale import FILE NAME     use an audio file as a recording
    ./nightingale export               mix and stems to ~/Music/Nightingale, ready for a DAW

## Voice recordings

They record on the page with Record, over a section or free. Then `take` returns the words with their step, `starts_at_step` (where the first sound falls, counted from the start of the section), `beats`, and `melody`, which is a ready pattern in the song's key.

- Clean up their own voice: `voice hook take=idea-1 tune=0.8 snap=0.7 |`
- Hard auto-tune: `tune=1`. Exact notes: `notes=A2,C3,E3`. Deeper: `shift=-3 formant=0.93`.
- Another voice performs it, keeping their melody and timing: `voice hook take=idea-1 by=em_alex tune=0.9 | the words sung`
- A hum becomes an instrument: paste `melody` into a synth pattern.

Place it where they sang it: put the voice at step `starts_at_step` (rounded) of a pattern used in that section. Correct the words if the transcript is wrong; they steer the other voice. Takes are never edited or uploaded.

## Song format

One statement per line. `#` starts a comment. A step is a 16th note; 16 steps are a bar.

    title, key (A minor), bpm (60-220), swing (50 straight to 75), master loud=-9 drive=1.3
    voice NAME settings | words
    track NAME KIND settings
    pattern NAME TRACK steps
    section NAME BARS pattern pattern[changes] ...

**voice**: `by` (Spanish: em_alex, em_santa, ef_dora; English with lang=en-us: am_michael, am_fenrir, af_heart, af_bella), `beats` exact length, `notes`, `tune` 0-1, `shift` semitones, `formant` (below 1 is a bigger body), `speed`, `breath`, `take`, `snap` 0-1.

**track kinds**: kick, hat, clap, snare, perc, shaker, ride, crash, riser, down, impact, synth, vox.
Any track: `gain` dB, `pan`, `hp`, `lp`, `drive`, `duck` 0-1 (dips under the kick) with `rel` seconds, `rev` with `size`, `dly` with `dtime` steps and `dfb`.
Drums: `tune` Hz, `decay`, `open`, `tone` Hz, `punch`, `click`, `snap`, `width`, `noise`, `fm`, `ratio`, `hum` (level variation). riser, down, impact: `len` bars.
synth: `wave` saw|square|sine|tri|fm, `uni` 1-7 with `det` cents, `sub`, filter `cut` `res` `env` (octaves) `fd` (seconds), amp `a d s r`, `gate`, `glide`, `fm`, `ratio`, `lfo` (length in steps) with `lfoamt` octaves, `width`, `noise`.

**steps**: drums use `x` hit, `X` accent, `g` ghost, `o` open, `.` rest. Notes are separated by spaces: `A1`, `A3+C4+E4` chord, `!` accent, `?` soft, `~` slide into the next note, `_` hold, `.` rest, `.*7` repeat. vox patterns use voice names. `|` is only for reading. Patterns must fill whole bars, and they loop.

**changes in a section**, no spaces inside the brackets: `gain lp hp cut rev dly` take a value or a sweep (`lp=300>9000`), `lfo=2`, `from=9`, `to=12` (bars, counted from 1), `on=8/8` (bar 8 of every 8). They apply to the whole track while that pattern runs.

## Ears

- House 122-130 BPM: kick on every beat, open hat between, clap on 2 and 4, bass in the gaps with `duck`. Swing 52-56.
- Techno 130-145: longer kick, rumble bass, few chords, slow filter sweeps.
- Dubstep 140: snare on beat 3, sub under a wobble synth, change `lfo` per section.
- For mixing, give 16 bars of drums at each end, and change things every 8 bars.
- Deeper bass: raise `sub` or drop the notes before raising `gain`. Brighter hats: `tone` and `gain` on hat and open. Muddy: raise `hp` on stab, pad and vox.
