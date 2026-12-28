# The gate: every fault the listener has named, as a check on every vocal

Built 2026-12-28. Tool: `tools/ear.py` (`gate`, `prove`, `uncovered`). State: **in use.** `tools/steer.py` runs it on every line the studio sings: after the singing, after a re-recording and after the vocal chain.

## Why it exists

Measures have been wrong about this listener's ear more than once: the 0 to 100 score of `ear.py check` gave 93 to 100 to a voice he called a robot, and a trained judge forecast his lowest-rated takes as the best. So a check here counts only when it is proven on the takes he rated. Each row of the table has a number, a limit and the place the limit comes from (real singers, or his own 4s and 5s), and `prove` says what the row is worth.

## The three commands

    .venv/bin/python tools/ear.py gate FILE.wav [--song SONG.song --line NAME] [--kind sung|spoken] [--json] [--words]
    .venv/bin/python tools/ear.py prove [CHECK]
    .venv/bin/python tools/ear.py uncovered

`gate` prints one `!` line for each failed check (the fault in a listener's words, the number, the limit), a `try:` line with what to do, `note` lines for numbers that are not proven, and one line with what passed. Exit status: 0 passes, 1 a proven check failed, 2 it could not run. With `--song` and `--line` it also asks `tools/steer.py check SONG --line NAME` for the notes against the track and passes on its `!` lines, and it checks who sings against the ratings. `--json` gives the same as one object: `ok`, `fails` (each with `check`, `name`, `says`, `proven`, `value`, `limit`, `do`), `notes`, `passed`, `numbers`.

Speed, measured on a 9.7 s file (a four-bar line with its lead-in) at a load of 9: the whole command takes 1.7 to 1.8 s the first time on a one-channel sung line given with its song (1.1 to 1.2 s of work, 0.9 to 1.0 s of it following the pitch through the written notes, the rest the start of Python and its libraries), and 1.0 s on the vocal chain's stereo file, where the notes are not read again. The pitch step is the slow one and the one that suffers when the machine is busy: at a load of 38 it took 3 s of processor, and once, at 59, 109 s by the clock. The last line of the gate says how many of its seconds it took. A file it has heard before is answered before the libraries load: 0.03 to 0.08 s for the whole command. The answer is kept as `NAME.gate.json` beside files under `build/` and in `build/gate/keep/` for any other file, by the file's checksum and the text of its line, so a change elsewhere in the song costs only the question to `steer.py`. The words check (`--words`) loads the speech recogniser: 3.8 s, once for each file, then kept.

`prove` runs every check over every rated take on the computer (half a minute to three minutes the first time, by how busy the machine is; 4 s after). `prove CHECK` lists every named take and every flagged 4 or 5 with its number, and the spread of the 4s and 5s and of the real singers: a limit is set from that list.

`uncovered` lists every note in the ratings whose words match no row. It lists none today (64 notes). A note that shows up there is a comment that needs a check.

## How a verdict is reached

- **caught**: of the takes whose note names the fault and that can be measured, how many are beyond the limit.
- **flagged**: of the takes rated 4 or 5 whose note does not name the fault, how many are beyond it. The 38 real singers in `singers/` are counted beside them.
- **proven**: it catches two or more, and two thirds or more, of the named takes, and flags at most 1 in 20 of the 4s and 5s. A failure stops the line.
- **partly**: it catches one or more and flags at most 1 in 10. It prints a `!` marked as a warning and does not stop the line.
- **unproven**: anything else, and any tuned number that no 4 or 5 can be measured with. It prints its number as a note when the number is beyond anything he rated 4 or 5.

Limits come from the real singers' range or from the edge of his 4s and 5s, never from the named takes themselves. The verdict is written into each row (`proof=`); `prove` ends with a `!` line and status 1 when the table and the takes disagree, which is how a later rating that breaks a check is noticed.

## The proof, 28 December

121 rated takes, 64 with a note, 112 that can be measured, 54 rated 4 or 5; 38 real singers.

| Fault | What is measured | Caught | 4s and 5s flagged | Real singers flagged | Verdict | Limit, and where it comes from |
| --- | --- | --- | --- | --- | --- | --- |
| wrong key | the written notes against the bass and chords under them (`steer.py check`) | 4 of 4 | none has a sung line in a song yet | | proven, as a rule | no clash. A rule of harmony, not a tuned number |
| wrong key | the share of a line's stressed and held notes that arrive more than half a semitone from their written pitch | 1 of 3 | 0 of 10 | | partly | over a quarter; his 4s and 5s with a known score have 2 in 8 at most |
| music or another voice in the file | left and right differ, in a file given without a song line | 7 of 7 | 1 of 50 | 0 of 38 | proven | over 0.03; one dry voice measures 0 |
| music or another voice in the file | sound under 60 Hz against the voice | 2 of 7 | 0 of 51 | 0 of 38 | partly | over -16 dB; real singers reach -18 |
| choppy | drops of 6 dB or more that come back inside one stretch of voice, in each second of singing | 2 of 3 | 1 of 49 | 2 of 38 | proven | over 1.2; 97 in 100 real singers are under it, his sung 4s and 5s reach 1.15 |
| autotuned or pitch too flat | share of the singing whose pitch stays inside a fifth of a semitone for a tenth of a second | 3 of 3 | 0 of 51 | 2 of 38 | proven | over 47.5%; his 4s and 5s reach 47% |
| spoken, not sung | share of the voice that holds a note for 0.15 s, vibrato smoothed out | 4 of 4 | 0 of 48 | 0 of 38 | proven | under 39%; his 4s and 5s start at 40%, real singers at 55% |
| too soft, word endings missing | the frequency 99% of the sound lies under | 2 of 2 | 0 of 51 | 5 of 38 | proven | under 2700 Hz; none of his 4s and 5s is under it |
| robotic | the same number as autotuned | 3 of 20 | 0 of 51 | 2 of 38 | partly | as above |
| robotic | who sang: a voice or `as=` singer he has not rated 4 or more | 14 of 20 | | | the guard, not a number | read from the ratings |
| cracking | a re-recording's notes against the notes its real singer sings in the clip | 1 of 1 | none has a song | | partly, as a rule | more than a semitone outside |
| cracking | fastest pitch movement inside a note | 1 of 1 | 1 of 51 | 3 of 38 | partly | over 52 semitones a second; his 4s and 5s reach 51 |
| spiky and jumpy | how far the highs jump in 5 ms | 1 of 2 | 2 of 51 | 0 of 38 | partly | over 12.4 dB; 97 in 100 real singers are under it |
| flat held notes | how far the tone moves inside held notes | 2 of 2 | 5 of 51 | 0 of 38 | partly | under 2.27 dB; 97 in 100 real singers are over it |
| static | crackle in the highs during vowels | 0 of 3 | 0 of 49 | 0 of 38 | unproven | over 8.3 dB, the edge of his 4s and 5s |
| shaky | how uneven the vibrato is | 0 of 1 | 0 of 51 | 0 of 38 | unproven | over 1.7 |
| too high or childlike | the top of the sung pitch | 0 of 4 | 0 of 50 | 0 of 38 | unproven | over E5, the top of his 4s and 5s |
| duller or quieter than the track | share of the voice above 8 kHz | 0 of 3 | 0 of 51 | 2 of 38 | unproven | under -37 dB |
| echoey | how far the level has fallen 0.2 s after a phrase ends | 0 of 1 | 0 of 51 | 3 of 35 | unproven | under 11 dB |
| peaking | moments stuck at the file's top level | 0 of 1 | 0 of 51 | 1 of 38 | unproven | more than 1 |
| skipping | drops of 9 dB shorter than 40 ms, each second | 0 of 2 | 0 of 50 | 0 of 38 | unproven | over 0.73 |
| words lost | share of the written words the speech recogniser gets back (`--words`) | none can be measured | | | unproven | under 72% |
| too deep, off the beat, nasal, wrong accent | no number | named 1, 1, 1 and 2 times | | | no check | see below |

Three kinds of note need no check and have a row so that `uncovered` stays honest: praise, a remark that two takes sound the same, and dislike that names no fault.

## What the proven checks rest on, and where they are thin

- **Wrong key.** The four takes he called off key were sung from notes that fail the rule with 5 and 7 faults; the lines written since pass. No take rated 4 or 5 has a sung line in a song yet, so the rule has never been tested for false alarms on his ear. It stops a line all the same: it is a rule about the notes, and the same check already stops them in `steer.py`.
- **Autotuned.** The cleanest set of all: three takes he called autotuned differ from his 4s and 5s in one known way, a flattened pitch style on a line that repeats one note. All three are beyond every 4 and 5. The margin is wide for the man (62 and 67% against 47%) and thin for the woman (48 and 51%): one more rating near the line could move it. Two of 38 real singers are over it, both on plain held tones. The same number also catches three of the takes he called robotic.
- **Choppy.** The margin is thin: the caught takes measure 1.25 and 1.39, his sung 4s and 5s reach 1.15. The third named take is the same recording as one he rated 4 on another day, so two of three is the most any number can catch. The vocal chain raises this number on a line that is fine (0.99 to 1.81 on one line: its room fills the gaps between words and its levelling lifts the quiet part of each consonant), so it is read only on a dry voice in one channel, which is where a singer or a re-recording can add the fault.
- **Spoken, not sung.** With the pitch smoothed over 50 ms a real singer's vibrato still counts as a held note; without that step the same check flagged 13 of 38 real singers. It also catches the two spoken hooks he heard as a key mismatch in a track.
- **Too soft, word endings missing.** It catches both named takes through how dark they are, not by finding each consonant. Five of 38 real singers are under the limit (dark recordings), so the limit is his, not theirs. A check that listens for each word's last sound needs the place of every word in the file.
- **Music in the file.** The left and right test is for a file from outside the studio. The studio's own chain makes a voice wide on purpose, so with a song line given only the test under 60 Hz runs.

## What is not proven, and what it would take

- **Robotic** as a whole. Twenty notes name it and no number separates them from the 4s and 5s; the part that has a number is a pitch held too still. The guard is who sang: `gate` reads from the ratings which voices and `as=` singers he has rated 4 or more and flags a line that names any other. It finds them by name in a rated take's title or line, so **name the voice and the singer when a take is added to the auditions page**. Today's reading: rated 4 or more are apollo, azure, chiaki, leona, tiger, triton, f1, f3, m1, m3; canary and nishiren have a best rating of 3; liee has none.
- **Notes sung off their written pitch** (a warning, not a stop). See the section below: it catches one of three, and the one hook take he called off key has no such note.
- **Static, skipping, peaking.** The named takes measure the same as takes he rated 4 and 5 on every number tried (noise between the harmonics, holes, clicks, crackle). It may take the exact moment he heard it.
- **Shaky, echoey.** One named take each, inside the range of his 4s and 5s.
- **Too high or childlike.** His 4s reach E5, higher than two of the named takes; a childlike voice at the same pitch (a throat made smaller) was rated 5. The writer keeps lines low instead (`steer.py`).
- **Duller or quieter than the track.** A fault of the voice against the track, not of the voice alone: his 4s and 5s heard alone are as dark as the named takes. It needs the track's own level and tone beside the voice.
- **Words lost.** Three notes, all about a voice inside a track; no rated take has its words on file.
- **Too deep** needs to know who was meant to sing. **Off the beat** is measured where the line is sung (`steer.py`), not here: a number read from the file alone was 176 ms out on a line that was in time. **Nasal** and **accent** need a listener.

## Where a note arrives: the off-pitch number

The first number here was the share of each note's time more than half a semitone off. It counted the slide into a note as a fault: it read 36 to 42% on lines whose notes all settle within 24 cents. It is gone. The studio has one reading of "is this note on pitch" now (`fast.md`, "One definition: where a note ARRIVES"), and the gate uses it as `tools/steer.py` does: the pitch every 5 ms from the same tracker; for each written note the longest unbroken run of pitch inside it; the middle of a long note, or the calm stretch nearest the written pitch on a short one; whole octaves taken off. `arrives` is taken from the text of `tools/neural.py`, so there is one definition. Checked on two lines against `steer.py`'s own function: the same notes named, the same worst note, every note within 0.04 cents (the gate keeps one decimal).

Only strong notes are judged, by `steer.py`'s rule: the first note of a stressed syllable, a note of a beat or more, the last syllable of a phrase. The number is how many of them arrive more than 50 cents off, of how many, and the furthest; every note's reading is kept in the answer (`numbers.arrive` in `--json`) for a tool that wants it without tracking the pitch again. In the gate it is read on a one-channel voice, which is the sung take and a re-recording: the vocal chain adds a room and changes no pitch. `prove` reads it on any file.

What it is worth on what exists, 28 December:

| Takes | Rating | Stressed and held notes beyond 50 cents | Furthest |
| --- | --- | --- | --- |
| his line in a house drop, re-recorded as a real singer, woman ("the key is horribly mismatched") | 2 | 2 of 8 | 158 |
| the same, man (also "cracking") | 2 | 3 of 8 | 101 |
| the hook, contralto ("off key and shaky voice") | 3 | 0 of 8 | 23 |
| his line in key, four takes ("autotuned", "super robotic") | 2, 3, 2, 3 | 0 of 8 each | 39, 2, 34, 2 |
| the hook, ten ratings of eight sounds (128 and 140 BPM, A minor and C minor) | 5, 5, 5, 5, 4, 4, 4, 4, 4, 4 | 1 or 2 of 8, every one | 68 to 332 |
| his line, light correction, woman | not rated | 4 of 8 | 73 |
| his line, light correction, man | not rated | 0 of 8 | 31 |
| his line, no correction, woman and man | not rated | 0 of 8 each | 24, 28 |
| his line re-recorded, woman | not rated | 4 of 8 | 69 |
| his line re-recorded, man | not rated | 0 of 8 | 36 |
| his line at 144 BPM, man and woman | not rated | 0 of 16, 0 of 14 | 20, 11 |

So "no stressed or held note beyond 50 cents" is not a limit his ear supports: every take of the hook he rated 4 or 5 breaks it, on 'don't', 'let', 'hold', 'close' or 'go' (the two sounds he rated 5 twice: one note at 74 cents, and two at 192 and 107), and the one hook take he called off key keeps it. The limit is set at the edge of those 4s and 5s instead: more than a quarter of the judged notes. At that limit it catches one of the three named takes it can measure (the man, three notes of eight), misses the woman (two of eight, 125 and 158 cents: no more than a take he rated 5) and the contralto, and flags none of the ten. By the rule above that is **partly**: a `!` marked as a warning, never a stop. Four named takes cannot be measured (two voice files were lost; the two spoken hooks have no notes of their own).

It stays there until he rates the eight takes of his line. They are in the evidence already, so the next `prove` counts them by itself, and prints a `!` if the verdict written in the row no longer holds. Two of the eight are over the limit today (both women at the light correction, four notes of eight on 'shake' and 'left'): if he rates those 4 or more, the limit is wrong and the row goes back to unproven; if he names the key or the pitch on them, the check has three catches.

Two things this turned up that belong to the checks in `tools/steer.py`, which is not this tool's to change:

- Its stress rule calls every one-syllable word outside a short list stressed, so 'let' in the hook is a stressed syllable though it lasts half a beat between two longer notes. `fast.md` counts 'let' as unstressed when it says a check on stressed and held notes passes his 5s. With the rule as written, `steer.py`'s own off-pitch `!` (any strong note beyond 50 cents) fires on every hook take he rated 4 or 5.
- For the same reason `steer.py check` puts a `!` on the written notes of that hook: 'let' on B4 is "stressed on a note outside the five this key leans on". He rated it 5 heard alone. The hook takes are marked `alone` in the evidence, so the notes-against-the-track rule is not counted on them, with or without this.

One fault of this tool was found and mended on the way: the pitch tracker kept its last answer by a key that two files of one length that both start and end in silence share, so in a `prove` run one take could be given another's pitch. Every sample is in the key now, every kept answer was made again, and no count in the table moved.

## Evidence that is not a voice alone

A take rated inside a track cannot be measured as it is. `prove` reads `build/gate/evidence.json` (on this computer only), one line for each such take:

    {"GROUP/NAME": {"voice": "build/gate/voice/FILE.wav", "song": "build/gate/song/NAME.song", "line": "hook", "lead": 0, "alone": true}}

`voice` is the voice alone as the studio made it, `song` the song as it was when the take was made, `line` the sung line's name. Two more fields are for a take that was rated as a file by itself and whose notes are known: `lead` is the number of beats in the file before the line's beat 0 when that is not the studio's four (the hook takes start at beat 0), and `alone` says no track played under it, so its notes are not read against one. Thirty-two takes have a line today: thirteen rated inside a track (two of them without a voice file kept), eleven rated hook takes whose score is `scores/grid.txt` (written as one sung line in `build/gate/song/grid_hook*.song`), and eight takes of his line that are waiting for a rating.

A take named in the evidence that has no rating yet is measured and listed by `prove CHECK` as "not rated yet", and counts for nothing. The moment it is rated it counts, with no step in between: its line is already there. Copy the files into `build/gate/` when a take is rated: the studio overwrites a line's files the next time it is sung. Two of the four takes he called off key lost their voice files that way, so their notes are checked and their sound is not. Nine rated takes cannot be measured at all: one has no file, and eight were rated inside a track with no voice alone kept.

## Adding a check

1. `uncovered` must list none. If a note is listed, add its words to a row of `FAULTS`, or a new row.
2. Add the number to `numbers` in `tools/ear.py`, and a row with its limit.
3. `prove CHECK`, set the limit from the list, write the verdict into the row, raise `GATEV` so kept answers are made again.
4. Write the result here.
