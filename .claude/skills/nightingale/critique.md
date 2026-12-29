# Critique

Run this when they say "it sounds AI", "boring" or "off", and always before calling a track finished. Be a hard judge. Name the worst thing first and fix that before anything small.

## Ask

1. Could I describe this track to a friend in one sentence that fits no other track?
2. What is the best four seconds? Does it come back changed?
3. Where would someone skip? What should have happened eight bars earlier?
4. Which sound is there only because tracks like this usually have it?
5. If the voice walked into the room, would I believe it?
6. What is surprising? If nothing is, what is the smallest brave thing to add or remove?
7. Does it still work with half the tracks muted?

## Measure

`./nightingale check REFERENCE`:

- `same_mid` and `same_top` under 0.7 in the drops, falling as the track goes on
- the two drops differ in bass rhythm as well as layers
- `deep` at or above the reference if they want it deep
- breaks at least 4 dB below drops
- it does its job in the slot it was made for
- seven parts or fewer, no synthetic voices, no forced pitch
- drops at least 2 dB above what comes before them
- nothing silent, no accidental notes outside the key
- for house, the whole track next to 390 released records (the last table of `check`). Its three `!` lines are the measured form of "copy-paste":
  - `8-bar phrases whose last bar does something`: under the records, phrases end the way they began. On records half of them turn in bar 8: the kick leaves, the low end drops, the top changes. `gap=8/4` on the kick or bass, a hit with `on=8/8`, a different last bar in the pattern.
  - `phrase starts where a band moves 2 dB`: under the records, nothing enters or leaves. On records something does at every other phrase line. Add or take away one part at the next 8 or 16.
  - `longest stretch where no band moves 2 dB`: over the records (24 bars in the middle, 48 at the outside), a drop is coasting. Change something at its bar 9 or 17.
  - A `<` or `>` without a `!` (no break, a late bass, a short track, a bass line on one note) is a difference, not a fault: say it to the person if it was not meant.

The numbers find photocopies and holes. They cannot find boring. That is what the questions are for.

## From complaint to cause

| They say | Usually |
| --- | --- |
| sounds AI, soulless | loop repeats, tuned voice, generic words. Fix in that order |
| robotic voice, autotuned | run the gate on the line (see "The voice" below). Autotuned means the singer's pitch was flattened: take `expr` off the line and write a line that moves. Otherwise it is who sang: use a voice they rated 4 or more |
| too much going on | more than seven parts, or two things leading at once. Cut to three, add back what you miss |
| not hype, can't dance to it | no jump into the drop, bass sitting on the beat, a build where only one thing climbs |
| the drop coasts, it loops, nothing happens | phrases that never turn in bar 8 and nothing entering at the phrase lines: the last table of `check` says which |
| the build is cheesy, too EDM (house) | a riser and a doubling snare where released house only takes away: mute them, let the kick and bass leave for 8 bars and the last bar fall quiet |
| busy but empty | no hook. Mute until one thing leads |
| doesn't hit | the bar before is too full, or kick and sub overlap |
| amateur | too bright, too many effects, every part the same loudness |
| been done | the scene is missing. Rewrite the three lines at the top |

## The voice

Every fault the person has ever named in a voice is a check, and every line the studio sings or speaks goes through all of them before it plays: `./nightingale sing` and every render run them after the singing, after a re-recording and after the vocal chain. The checks live in one table in `tools/ear.py`, and each one's limit comes from the takes the person rated, not from taste. To run them on any file:

    .venv/bin/python tools/ear.py gate FILE.wav --song songs/NAME.song --line LINE     (add --kind spoken for a spoken line, --json for a program)

It prints one `!` line for each fault, with the number and the limit, a `try:` line under it, and a last line with what passed. It ends with status 1 when a proven check failed. One to two seconds for a four-bar line (about one of them is following the pitch through the written notes, on the sung take and on a re-recording), and nothing for a file it has already heard (the answer is kept beside the file). Without `--song` and `--line` it judges the sound alone: the notes against the track and who sings are not checked.

What each `!` means, and what to do. Fix every one before the person hears the line.

| `!` | What was found | Do this |
| --- | --- | --- |
| wrong key | a sung note is a semitone or a tritone from the bass or chord under it, or a held note sits on a note the key does not lean on | change the notes: `.venv/bin/python tools/steer.py check songs/NAME.song --fix`. Singing the same notes again changes nothing |
| autotuned or pitch too flat | more than 47% of the singing stays inside a fifth of a semitone, as a hard pitch correction does | take `expr` off the line so the singer uses its own pitch style, and give the line a contour: fewer repeats of one note |
| choppy | inside words the level drops 6 dB and comes back more than 1.2 times a second | a sung line as sung: too little of it is long notes for the tempo, so the same words in a slower setting, not another performance (`./nightingale sing "THE WORDS" --name NAME --slower`; the sing command does this by itself for the line it wrote). A re-recording (`as=`): the tool brings its level back and tries its other ways by itself; if none passes, leave the re-recording out |
| spoken, not sung | less than 40% of the voice holds a note | a sung line: the same words in a slower setting, as for choppy (`--slower`: half time, then quarter time; above 136 BPM the writer starts in half time). A spoken voice cannot stand in for a sung line: have `sing` sing it |
| too soft, word endings missing | 99% of the sound lies under 2700 Hz, so t, s and k are not there | leave the vocal chain on; another voice. Never the studio's own model |
| music or another voice in the file | sound under 60 Hz below the voice, or left and right differ in a file that should be one dry voice | use the voice alone: a line the studio sang, or a cleaner separation |
| robotic (the guard) | the line names a voice or an `as=` singer the person has not rated 4 or more | use one they have, or line this one up on the auditions page first. Singing it again cannot fix it |

A `!` that ends in "a warning" was seen too few times to stop a line, so it does not set status 1. Treat it as a fault all the same: cracking (a re-recording outside the notes its real singer sings in the clip, or the pitch breaking inside a note: write the line lower, or leave `as=` out), spiky and jumpy (another `seed=`), flat held notes (`life` and `vib` up, shorter held notes), and notes sung off their written pitch (below).

A line that starts with `note` is a number with no proof behind it yet: static, shaky, echoey, peaking, skipping, duller than the track, words lost (`--words` runs the speech recogniser, a few seconds, kept). It never stops a line. Read it, and trust the person's ear over it.

Notes sung off their written pitch: `! wrong key: 1 of the 2 long notes (sung through for 0.55 s or more) arrives more than half a semitone from its written pitch: 'right' 80 cents sharp ... a warning`. It is the reading `tools/steer.py` takes from the gate for the same line (one pitch tracking per file): where each note settles, so a slide into a note is not counted against it. Only a note sung through for 0.55 s or more is judged, by time and not by the kind of word: there the reading is the middle of the note. A shorter note is read at its calmest moment, and on both hooks the person rated 5 that reads 74 to 192 cents off on one or two notes that were liked all the same, so shorter notes are counted (`steer.py` prints a `pitch` line) and never judged. No take rated 4 or 5 has a long note beyond half a semitone; no take called off key has one either, so this stays a warning until the person rates a line that does. The cure is another performance (`seed=N`) or a different note at that word.

No check hears these, so only the person can judge them: robotic beyond a flattened pitch, an accent, a nasal tone, whether a line sits on the beat, two voices that sound the same. Line the take up on the auditions page and ask.

When the person names a fault in a voice:

1. Fix the take they heard.
2. `.venv/bin/python tools/ear.py uncovered` lists every note of theirs that no check answers. It must list none. If the new note is there, add its words to a row of `FAULTS` in `tools/ear.py`, or add a row with a number that catches it.
3. `.venv/bin/python tools/ear.py prove` runs every check over every take they rated and prints, for each, how many of the named takes it catches, how many of their 4s and 5s it flags, and a verdict. `prove CHECK` lists each take's number: set the limit from those, never from taste. Write the verdict it prints into the row (`proof=`); only a proven check stops a line.
4. A take rated inside a track cannot be measured as it is. Give `prove` the voice alone and the song: one line in `build/gate/evidence.json`, as the top of `takes` in `tools/ear.py` describes.
5. Write what was found in `research/voice/notes/gate.md`.

## A fresh ear

If you can start another agent, give it the song file, the check output and these questions, not your opinion. Ask for the three weakest moments with bar numbers. Decide yourself what to act on.
