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

Voices (details in vocals.md). A voice is a recording of a real person, or a line made by `sing`: sung by the one singing engine the person rated 4 or more, or chanted by the one spoken recipe they rated 4:

    ./nightingale sing "WORDS" [--who "a deep man"] [--as f1|f3|m1|m3] [--at SECTION | --bar N] [--name NAME] [--level -9]
                                                           words in, a sung line in the current song out: written to its tempo and swing, on notes that agree with the bass and chords where it plays and move like a hook,
                                                           sung by the neural singer in its own pitch style, put in front in that section (the first drop when none is given) through the vocal chain, checked, rendered and played.
                                                           It prints the seconds of each step and a `!` for everything a check found (the **checks** paragraph below).
                                                           --who picks among the voices the person rated 4: "a woman" is azure (or leona), "a man" tiger (or triton), "a deep man" or "a baritone" apollo. It says which it picked;
                                                           --voice azure|leona|tiger|triton|apollo names one (canary too, with a `!`: its one rated take is a 3).
                                                           --as f1|f3 (women) or m1|m3 (men) re-records the line in a real singer's voice: the notes are then written inside what that singer sings, and it says which notes moved and why.
                                                           Tempo: the writer thinks in seconds. While an 8th note lasts 0.22 s or more (up to 136 BPM) a line is written on the song's own 16ths: two bars, and its answer.
                                                           Faster than that it is written in half time: the same words over four bars, every stressed word 0.43 s or longer, the little words tucked in as short pickups on the note
                                                           before, the last word held. It says so in a `tempo` line and the statement ends in `# in half time`. When the gate hears a line as spoken or choppy as sung, the command
                                                           writes the same words one setting slower and sings that, twice at most: longer notes, not another performance.
                                                           Also --bars N (the bars one line lasts: two unless given, four in half time), --slow 1|2|4 (the song's own time, half time or quarter time, in place of what the tempo needs),
                                                           --slower (the line of that --name again, one setting slower), --feel chant (one or two notes, on purpose) | robot (the pitch held flat on every note: an effect) | sung,
                                                           --seed N, --once (no answering repeat), --quiet (do not start playing).
                                                           The same --name again replaces that line and keeps its place, voice and track
    ./nightingale sing "WORDS" --spoken [--who "a description"] [--repeat 4] [--at SECTION | --bar N] [--name NAME] [--level -9]
                                                           a chanted line in place of a sung one (the `chant` statement): the words spoken on the beat and on two notes of the key. A spoken hook, which the person rated 4 once
    ./nightingale vocal check FILE... | compare A B        measure a sung voice in a file: a score from 0 to 100 against real singers, with a `!` line for each defect; or two files side by side
    ./nightingale audition                                 open the auditions page: takes lined up to play, compare and rate from 1 (a robot) to 5 (a person)
    ./nightingale audition add GROUP FILE... [--line "text"] | about GROUP "Title" "what it is" [PLACE] | ratings | drop GROUP[/NAME]
    ./nightingale audition line GROUP "Title" [NAME] [--line "what changed"]   a sung or chanted line of the current song as it plays in the track, cut from the last render and put on the page: its line names the voice
                                                           (and the `as=` singer), and the voice alone and the song as it was are kept in build/gate, so the checks can learn from the rating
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
    chant NAME settings | words
    track NAME KIND settings
    pattern NAME TRACK steps
    section NAME BARS pattern pattern[changes] ...

**voice**: `take=RECORDING` plays a recording of a person. `from` `to` (seconds of the original) keep part of it, and `land` (seconds) is the moment that falls on the step, with whatever comes before it played early. `snap` 0-1 slides the whole line toward the grid without stretching it, `speed` works like a sampler and is limited to one semitone (0.944 to 1.059), `dirt` 0-1, `dry=1` skips the vocal chain. A recording is never tuned, stretched or shifted. A voice in a song is a recording of a real person (`voice`), a line sung by an engine the person rated 4 or more (`sing`), or a line chanted by the one spoken recipe they rated 4 (`chant`); nothing else exists here, on purpose.

**sing**: a line sung from text. `sing hook voice=tiger | @0.5 my:E3:0.5 boo/ty:E3/G3:0.5/0.5 shake:G3:1 @8.5 my:E3:0.5 ...` After the `|`, each phrase starts with `@BEAT` and each word is `word:NOTE:BEATS`. The syllables of a word share it with `/` (`boo/ty:E3/G3:0.5/0.5`), `~` moves inside one syllable (`oh:E3~G3:0.5~0.5`), and `_:1` is a rest of one beat. Beat 0 is the step where a pattern puts the line, which should be a bar line; `@-0.5` starts half a beat before it. Beats are plain musical beats: the song's swing and groove are applied when the line is sung.
`voice` is the singer, one the person rated 4: `azure` or `leona` (women), `tiger`, `triton` (written `triton/triton_tempest`, the colour they heard) or `apollo` (a baritone, `apollo/apollo-hard`), or another of a voice's colours as `tiger/tiger_disco`. `canary` and any other installed voice sing with a `!` until the person has rated them 4. `as=f1`, `f3`, `m1` or `m3` re-records the sung take in the voice of a real trained singer (two women, two men, from a clip of them singing); the person rated those re-recordings 4 and 5. Leave `as` out for the singer's own voice, which is faster. `feel=robot` holds the pitch flat on every note, which is heard as autotune: an effect to ask for by name, never the default (a line is sung in the singer's own pitch style, as every take rated 4 or 5 was). `feel=chant` says the line is meant to sit on one or two notes, so the check for a hook's contour leaves it alone. `dry=1` plays the line as it was sung, without the vocal chain, and `chain=NAME` uses another chain of the vocal booth (`hook-wide`, `radio`, ...). Optional controls: `gender` -1 to 1 (a smaller, brighter throat or a larger, darker one), `breath` and `voicing` in dB, `tension` -1 to 1, `vib` 0-2, `life` 0-2, `expr` 0-1 (how much of the singer's own pitch style is used; 1 unless `feel=robot`), `tune` (`vowel`, the default: the singer's own intonation, and a note that arrives more than `near` cents from its written pitch, 35 unless given, is moved onto it whole by a smooth shift, with the slide, the drift and the vibrato left as sung; or a number 0-1: how far the middle of each whole note is pulled onto the score, the older way, which at 1 throws the vowel of a note that is half consonants up to three semitones sharp), `push` (ms late), `key` (semitones the singer hears the line moved by, to reach a better register), `speed`, `rate`, `air`, `tight=1` (sung three times to pull each vowel onto the beat: three times the wait, and no closer when measured), `seed` (another performance of the same line). Only azure has `breath`, `tension` and `voicing`; the others take `gender` up to 0.15; `energy` is for voices that have a loudness control, which none of these has.
A sung line plays like a recording: `track hook vox lead=1 level=-9`, `pattern hook_drop1 hook hook .*255`, and the pattern named in a section. So it has what any track has: `level`, `rev`, `dly`, `hp`, `duck`, changes in a section, mute and solo, a stem. A render sings again only the lines whose text changed (or the song's tempo, swing or groove) and plays the others from what is already sung: a few seconds for a changed four-bar line (three times that when the tuning has to be searched), nothing for the rest. A line with `as=` plays in the singer's own voice first and takes about 35 seconds more the first time; after that the re-recording is kept.
A re-recording only holds inside what the real singer sings in the clip it copies (f1 B3 to C5, f3 C4 to C5, m1 C3 to C4, m3 B2 to B3): above it the voice breaks up, which the person heard as cracking. So `./nightingale sing ... --as m1` writes the notes for that singer, half a semitone past the range at most, and says which notes moved and why; a line written by hand that runs more than a semitone outside is not re-recorded, plays in the singer's own voice, and a `!` names the other singer of that sex when the line fits them. When the notes lie where the neural voice is not steady (more than 5 semitones under its usual pitch), that voice sings the line once more, moved by whole semitones to where it is steady, and the re-recording's own pitch shift brings it back to the written notes.
The re-recording is made exactly as the person rated it 5, then heard by the gate. If it fails, other ways are tried, each once, cheapest first, and the first that passes is kept: its level brought back to the performance's own outline where it drops inside words (the voice changer sings the consonants between short syllables 8 to 14 dB quieter than the performance, which is heard as choppy; this needs no new re-recording), the singer's other clip, another seed, the other singer of that sex (a `!` says so, because the line then names one singer and plays another). Each new re-recording takes about 30 seconds and the tool prints which try passed. If none passes, the line plays in the singer's own voice and a `!` says so. A line that already fails a check as sung is not re-recorded at all: a re-recording copies the performance, faults and all.
The vocal chain is the booth's `lead` (rumble out, de-ess, level, tone, a short plate and a slap) with 8 dB of air above 10 kHz, because the singer's own top measures 12 dB under a released lead's. Its result is kept for each line (under half a second when made) and the file the song plays is stereo.

**chant**: a line spoken on the beat, from text: `chant hook | my booty shake from the left to the right`. It is the one spoken recipe the person rated 4 ("very well timed, cool voice"), once, on one line: a speech model says the words three times in one breath in a bored, flat delivery, the middle statement is kept, its stressed syllables are put on the song's 16ths, and each syllable is moved to the nearer of two notes of the key: its first note and its fifth, or the next of the key's five main notes when one of those would clash with the bass under the line. It is spoken, not sung, and it is a guide: say so to the person. Settings: `repeat` (how many times the words are said, 4), `seed` (3: the readings of the rated take), `who="a description"` (another described voice: nobody has rated it, so it prints a `!`), `dry=1`, `chain=NAME`. It plays like a sung line: a `vox` track with `lead=1`, a pattern with its name, the booth's `lead` chain. New words are read by the speech model once (two to four minutes, printed) and kept; after that a change of tempo, key or place takes about 15 seconds. It needs `research/voice/tools/chant.py` and its speech model in `models/cast`, and says so in one line when they are missing.

**checks**: every line the studio sings or chants is checked before it is heard, on every render that changes a line or what the song plays under it, and each fault is fixed by the tool or printed with `!`:
the notes against the track (`.venv/bin/python tools/steer.py check songs/NAME.song [--line NAME] [--fix]`: one `!` for each sung note a semitone or a tritone from a bass or chord note, outside the key, or held outside the key's five main notes and the chord; `--fix` writes the nearest notes that agree); a hook's contour; where each stressed and held note arrives against its written pitch (a `!` beyond 50 cents; the slide into a note is not counted, and short unstressed notes that arrive further off are counted in a `pitch` line without a `!`); the sound itself (`.venv/bin/python tools/ear.py gate FILE.wav [--song SONG.song --line NAME] [--kind sung|spoken] [--json] [--words]`: one `!` for each fault the person has named that its number finds: wrong key, autotuned or pitch too flat, choppy, spoken where sung was asked, too soft with word endings missing, music left in the file, a voice or `as=` singer they have not rated 4 or more. It exits 1 when a check proven on their rated takes fails; a `!` that ends in "a warning" (cracking, spiky and jumpy, flat held notes) and every `note` line do not stop a line. About a second for a four-bar line, nothing for a file already heard; `--words` adds the speech recogniser, a few seconds, kept. `feel=robot` is not checked for autotune. `tools/ear.py prove` shows what each check is worth on the rated takes and `tools/ear.py uncovered` lists the person's notes no check answers: it must list none); where the vowels open against the beat (a warning beyond 30 ms on average or 35 ms of spread); and the voice against the band (the `front` line of a render). The gate listens after the singing, after a re-recording and after the vocal chain, and the tool takes the remedy that fits by itself: a slower setting of the same words for a line heard as spoken or choppy (`./nightingale sing` does it for the line it wrote; a render prints a `slower` line with the command for any other), another performance for the other faults (twice at most), another way to re-record (the **sing** paragraph), the singer's own voice in place of a re-recording that still fails, the chain without its room. Its answer is kept with the sound, so a line made again from sound that did not change is not heard again. A line that still fails is not played by `./nightingale sing`: it prints `! not played` and why. What each `!` means and what to do is in the skill's critique.md.

**master**: `loud` is the finished loudness, `drive` the density. `tone=house|techno|melodic|heavy` measures the loud parts after mastering and corrects the balance to what released records of that kind measure, so low end and hiss come out right without anyone diagnosing them. A render prints a line starting with `!` for anything it could not fix. With a voice in front (`lead=1`) it also prints a `front` line: how the voice sits against the band while it sings, as a whole, at 2-8 kHz and above 8 kHz, with a `!` when it is more than 4 dB under the band (drowned out), more than 4.5 dB over it at 2-8 kHz (it pokes out and sounds cheaper than the track), more than 5.5 under at 2-8 kHz (dull) or more than 13.5 under above 8 kHz (no top).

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
