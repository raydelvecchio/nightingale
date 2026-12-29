# Vocals

**STRICT RULE: no voice may sound like AI.** A voice in a track is a recording of a real person, at the pitch and pace they performed it, or a line sung by an engine the person rated 4 or more on the auditions page. A recording is never tuned, stretched or shifted, and a render stops if a song asks for that. Do not add another voice generator, and do not work around this. People hear a fake voice in half a second and it ruins everything around it.

Best to worst: **their own voice**, **a real reader** from the people library, **a sung line** from `./nightingale sing` (a guide vocal: something to lay over the track, edit and judge the idea by), **a chanted line** from `./nightingale sing --spoken` (a spoken hook, rated 4 once: also a guide), then nothing at all. No voice beats a doubtful voice.

What made earlier voices sound fake, so nobody repeats it: text-to-speech of any kind (one recipe is the exception, the chanted line below, and only as it was rated), tuning onto exact notes, moving a hook around in pitch, echo throws on every word, stretching a line to fit a bar, and flat sentences read by someone who was not performing.

## A voice in front of a track

Give the track that carries the lead vocal `lead=1`. The master measures the balance of the band without it, so a voice in front is not turned down to make the whole mix match the `tone` target (a sparse beat with a loud voice lost 5.7 dB of the voice's range before this existed). Set how loud it is with `level`, around -11 to -14 for a lead.

## Where a voice goes in a house track

Measured on 340 released house tracks that were searched for singing (`tools/crate.py`, the numbers are in [composition.md](composition.md)): 93% have a voice, for a third of their length. It sings in 62% of the bars of a break and 44% of the 8 bars before the drop, and in 6% of the drop's first 16 bars. Phrase by phrase, the voice is most present where the kick is most absent. So the default place for a line is the break and the build, ending on or just before the drop, and the drop belongs to the groove; `./nightingale sing` puts a line in the first drop unless told otherwise, so say `--at break` or `--at build2` when the line is the song's voice and not a chant over the groove. A quarter of the records keep the voice through half the drop or more: do it when the hook is the track, and say that it is a choice.

## Auditions

You cannot hear, and a voice can pass every measurement and still sound like a machine. So the person judges voices, not you.

- Put every candidate on the auditions page: `./nightingale audition add GROUP FILE --line "what was measured"`. A group is one approach or one idea; give it a title with `audition about GROUP "Title" "what it is"`.
- `./nightingale audition` opens the page. They play each take at matched loudness and rate it from 1, a robot, to 5, a person, with a note on what they hear.
- `./nightingale audition ratings` prints their ratings and notes, best first. Read it before deciding what to do next, and before saying anything is good.
- Keep the page short: a few groups, a few takes in each, the best first. When a line of work is over, put its groups away with `./nightingale audition shelve GROUP...` (takes and ratings are kept, `unshelve` brings them back; `shelve` alone lists them). When a new round answers what they said about a take, put the old take away with `audition shelve GROUP/NAME` (never `drop` a take they rated), so a group holds only the current round.
- Keep a real recording in the `reference` group, so a 5 has something to be compared with.
- Never tell them a take is human because it scored well. Say what was measured and ask them to listen.

## A sung line in the track

When they give you words to hear in the track, one command does all of it on the current song:

    ./nightingale sing "my booty shake from the left to the right" --who "a woman" --name hook

1. It writes the words as a line: a rhythm on the song's grid, and notes chosen against the song where the line plays. Stressed and held syllables take a note of the chord the bass implies, every note is one of the key's five main notes or a note the track plays there, and no note sits a semitone or a tritone from the bass or a chord. The line moves like a hook (three or more notes, none more than twice in a row, a rise or a fall onto a stressed word) and is answered by a repeat that ends somewhere else. `--once` leaves the repeat out, `--bars N` is the length of one pass, `--feel chant` asks for one or two notes on purpose.
   **A fast track gets a slower line.** The writer thinks in seconds: on the hook the person rated 5 and 4, an unstressed syllable lasts 0.21 to 0.23 s, a stressed one 0.43 to 0.47 s, a held one 0.64 s and more, and three quarters of the singing is on long notes. Up to 136 BPM an 8th note is long enough and the line is written on the song's own grid, over two bars. Above that (melodic bass at 144, dubstep at 140 to 150) it is written in half time: the same words over four bars, stressed words 0.43 s or longer, little words like "from the" tucked in as short pickups on the note before, the last word held. It prints one `tempo` line saying so. The reason is the gate, not a fashion: at 144 BPM the writer's lines in the song's own time are heard as spoken (25 to 32% of the voice holds a note, limit 40) and in half time as sung (61%). The person's own records between 142 and 152 BPM mostly keep house pace in seconds (the middle gap between syllables is 0.23 s on 50 clips; above 152 it is 0.34 s, which is half time), so half time is what this singer needs, and whether it drags is for the person's ears. `--slow 1` forces the song's own time and `--slow 2` half time; say which you used when the person compares them.
2. It picks the singer from `--who`, among the voices the person rated 4: a woman (azure, or leona), a man (tiger, or triton), a deep man or a baritone (apollo); `low` or `high`, and for azure also `soft`, `breathy`, `belting`, `bright`, `warm`. `--voice NAME` names one. It prints which voice it picked, what it honoured, what it only approximated and what it could not do. Tell the person the last two. With `--lang es` only voices that have Spanish sounds are picked (see **In Spanish** below).
3. It puts the line in front (its own track, `lead=1`, at `--level -9`) at the first drop, or `--at SECTION`, or `--bar N`.
4. It sings in the singer's own pitch style, checks the result, sends it through the vocal chain, renders and plays from that bar, and prints the seconds of each step. A four-bar line takes a few seconds to sing, once; the rest of the wait is the render of the song. The pitch is the singer's own intonation with a guard: a note that arrives more than 35 cents from its written pitch is moved onto it whole, slide and vibrato left as sung (`tune=vowel`, the default; a number such as `tune=0.2` on the line is the older way, which pulls the middle of every note toward the score). If a check still fails it prints `! not played` and does not start playback: fix it, or tell the person what is wrong first.

The line is now text in the song (the **sing** paragraph of GUIDE.md has every setting):

    sing hook voice=azure | @-0.5 my:C4:0.5 boo/ty:C4/D4:0.5/0.5 shake:G4:1 from:E4:0.5 ... @7.5 my:C4:0.5 ...
    track hook vox lead=1 level=-9
    pattern hook_drop1 hook hook .*255

- **To change it, edit the text and render.** Another word, a note (`shake:G4:1`), a length, a start (`@1` instead of `@0.5`), a setting (`gender=0.2`, or `seed=2` for another performance of the same line). Only the line that changed is sung again. A render where no sung line changed costs nothing extra.
- **Other words in the same place, same singer**: the command again with the same `--name`.
- **Another place**: the same `--name` with `--at` or `--bar`. For a second place as well, write a second pattern by hand and name it in that section.
- **Mix it like any track**: `level`, `rev`, `dly`, `hp`, `duck` on its track, changes in the section (`hook_drop1[from=9]`), `./nightingale mute hook`, `./nightingale solo hook`.
- **A real singer's voice on it**: `--as f1` or `f3` (women), `m1` or `m3` (men) re-records the sung take in the voice of a trained singer, from a clip of them singing. The line plays at once in the singer's own voice and again about 35 seconds later re-recorded; after that it is kept and costs nothing. `--as off` takes it away. The person rated these re-recordings 4 and 5 on a hook with long notes, gave one of the same files 2 the next morning, and has not yet rated one of a new line: play it and ask before relying on it. Two things had to become rules for it to work on a new line at all. It only holds inside the notes the real singer sings in their clip (a man's line a tone above came out "cracking"), so say `--as` when you ask for the line: the tool then writes the tune for that singer and tells you which notes moved. And the voice changer swallows the consonants between short syllables ("from the", "to the"), which the gate hears as choppy: the tool then brings the level back to what the performance did, and if that is not enough tries the singer's other clip, another seed and the other singer of that sex, and prints which try passed. If it says the line plays as another singer than the one named, or in the singer's own voice, tell the person. A line that fails a check as sung is not re-recorded: fix the line first.
- **The flat, tuned sound as an effect**: `--feel robot` (or `feel=robot` on the line) holds the pitch flat on every note. The person called it "autotuned" and "super robotic" when it was the default, and "daft punk style hell yea" on a man's voice: use it only when they ask for that sound.
- **With an accent** (off unless the person asks; nobody has heard or rated it yet): add `--accent british`, `--accent london` or `--accent latin` to an English line, as in `./nightingale sing "hold me close until the morning light" --voice tiger --accent london`. An accent here is other sounds for the same words, by rule: the line keeps its rhythm and its notes, carries `accent=NAME`, and the command prints an `accent` line that lists which sound changed in which word; say that list to the person, since it is all the accent is. `british` drops the r after a vowel and uses the broad a of "dance" and the rounded o of "hot"; `london` adds th as d or f, the t stopped in the throat and the long a and o as single vowels; `latin` says the whole word with the voice's own Spanish sounds, so only tiger, triton, apollo, chiaki and canary sing it. `--accent off` takes it away, `NAME-full` is more of it and loses words. What was measured before the work stopped (research/voice/notes/accents.md): the words stay (98 to 100% on three lines), the changed sounds can be measured in the singing on tiger and triton, less on apollo, and azure with `london` lost a sentence full of stopped t's (44%). In "my booty shake from the left to the right" `british` changes one sound only, so it cannot be heard there. Never title a take with an accent the listener cannot hear, and put a take on the auditions page before an accent goes in a track: the gate adds a `note` until the person has rated that voice with that accent.
- **In Spanish**: add `--lang es` and write the words as Spanish spells them, accents included: `./nightingale sing "no puedo dormir sin ti" --lang es --who "a man"`. The line then carries `lang=es`, the syllables and the stress come from the rules of Spanish spelling (the command prints them: NO PUE-do dor-MIR sin TI; say them to the person if a stress looks wrong), and the voice sings with its own Spanish sounds: the tapped and the rolled r, the soft b, d and g, the ñ. Who sings: "a man", or nobody named, is tiger; "a deep man" is apollo; "a woman" is tiger re-recorded as f1, because the one woman's voice with Spanish sounds (chiaki) lost words when read back, and the command says so. azure and leona have no Spanish sounds and refuse: a voice never sings Spanish words with an English mouth. The gate reads a Spanish line's words in Spanish (`tools/ear.py gate FILE --song SONG --line NAME --words`) and adds one `note`, never a stop, until the person has rated that voice in Spanish: tell them it is the first time they hear it. One word came back less often than the rest, "brilla" (a short tap after the b, then a faint ll), least on canary and triton; prefer plain words for a hook, and check with `--words`. Only Spanish has rules so far; the same voices ship Portuguese, French and Italian sounds, not wired yet. Measured in `research/voice/notes/spanish.md`.
- **Check the words** as for any voice: speech-to-text on the sung line or the mix. If it cannot hear them, neither can a crowd.
- **Measure a sung file**: `./nightingale vocal check FILE...` gives a sung voice a score from 0 to 100 against ranges measured on real singers, with a `!` line for each defect. `./nightingale vocal compare A B` puts two files side by side. It finds scratches, clicks and frozen notes. It cannot tell whether a voice sounds human: only the person can.
- It is a guide vocal. Their own voice or a real recording still comes first for a release, and the terms of the singing voice used have to be checked before a track with it goes out. The terms of triton and apollo need their maker's permission for a commercial release.

### What is checked on every line, and what each `!` means

Everything the person has said about a sung voice is a check that runs on every line the studio sings or chants, on every render that changes a line or what the song plays under it. The tool fixes what it can by itself and says what it changed; what is left is printed with `!`. Fix those before they hear the line, or tell them what is wrong first.

**The gate.** Every sung or chanted line goes through `tools/ear.py gate` before the person hears it: after the singing, after a re-recording and after the vocal chain. Fix every `!` first; [critique.md](critique.md) says what each one means and what to do. A `!` marked "a warning" and a `note` do not stop a line, but read them.

The checks the line writer adds to the gate's:

| The `!` says | They said | What the tool did, and what to do |
| --- | --- | --- |
| `'shake' F4 over a bass E, a semitone apart` (or a tritone, or outside the key, or held outside the key's five main notes) | "the key is horribly mismatched" | A line the tool wrote is rewritten by itself. For a line edited by hand, take the note it offers, or run `tools/steer.py check songs/NAME.song --fix`. A stressed or held note is judged this strictly only when it is written 0.3 s long or more: a shorter one is a passing note (the hooks rated 5 pass through one on a stressed word). |
| `phrase 1 has no hook's contour` | "super robotic", "sounds autotuned" on lines that sat on one note | Change the notes so the phrase moves, or write `feel=chant` on the line if one note is meant. |
| `'right' arrives 80 cents sharp of its written note` | the same key complaint | A long note, sung through for 0.55 s or more, sits more than 50 cents from its pitch, read in the middle of the note and not on the slide into it. The singer's own guard has already tried to move it. Change that note or the ones around it, or `seed=2`. A `pitch` line that counts shorter notes is not a fault: both hooks rated 5 have two or three, 74 to 192 cents off as read. |
| `wrong key: 1 of the 2 long notes (sung through for 0.55 s or more) arrives more than half a semitone from its written pitch ... a warning` | the same key complaint | The gate's count of the notes above, from the same reading. No take the person rated 4 or 5 has a long note that far off; no take they called off key has one either, so it is a warning and does not stop a line. Another performance (`seed=N`), or another note at the named word. |
| `slower  hook: heard as spoken or choppy as sung` | "didn't sing", "hella choppy" | Too little of the line is long notes for this tempo: the writing, not the performance. `./nightingale sing` writes the line it made one setting slower by itself and sings that. For any other line run the command it prints (`./nightingale sing "THE WORDS" --name hook --slower`): half time, then quarter time. If quarter time still fails, use fewer words. |
| `the re-recording as m1 is not used` | "his voice sounds like it's cracking" | The line runs outside what that singer sings, and plays in the singer's own voice. Take the singer it names, or run the sing command again with `--as m1` so the tune is written for them. |
| `no re-recording passed the checks` / `not re-recorded ... the line as sung fails a check` | "hella choppy", "robotic, choppy" | The line plays in the singer's own voice. Other words or longer notes re-record better; fix the line as sung first. |
| `It is f3, not the f1 the line names` | | The other singer of that sex passed where the named one did not. Write `as=f3` on the line to keep it, and say so. |
| `off the beat` | (nobody has said it of a sung line yet: a warning) | `seed=2` on the line for another performance, or longer notes. |
| `the voice in front pokes out of the track` / `is duller than the track` / `has no top` / `will be drowned out` (the `front` line of a render) | "the singing seems to be much lower quality than the background track itself", "lyrics get drowned out" | `./nightingale sing` sets the level of a line it adds by itself: when the render measures that line more than 4 dB under the band where it sings (drowned out), or more than 3 over, it gets the level that puts it 1.5 dB under, where released records keep a lead, and one more render (a `level` line says so). So this `!` is left for a line that was already in the song, or one given `--level`: keep the vocal chain on (no `dry=1`), then move the track's `level` by what the line says. `front` of each track in `build/SONG/info.json` is that one line against the band. |
| `! not played` | | A line still failed a proven check. Nothing is played until you fix it or have told them. |

The limits behind these are measured on the takes they rated, and are in the code beside each check. Passing every check does not make a voice good: only the person's rating does.

**When the person names a fault in a voice**, fixing the take is half the job. Run `.venv/bin/python tools/ear.py uncovered`: it must list none. If their note is listed, give it a row in `tools/ear.py`, set its limit with `ear.py prove CHECK`, and write it up in `research/voice/notes/gate.md`.

**To put a line of a song on the auditions page**, use `./nightingale audition line GROUP "Title" [NAME] --line "what changed since the last take"` after a render. It cuts the line as it plays in the track, names the voice and the `as=` singer in the take's line ("tiger as m1"), and keeps the voice alone and the song as it was in `build/gate/` with a line in `build/gate/evidence.json`. Both matter: the gate reads from the ratings which voices the person has rated 4 or more and finds them by name, and it can only learn from a take rated inside a track if it has the voice alone (the studio overwrites a line's files the next time it is sung). A take added by hand with `audition add` needs the same two things done by hand: the voice named in its title or line, and `{"GROUP/NAME": {"voice": FILE, "song": SONG, "line": NAME}}` added to the evidence file.

## A chanted line

    ./nightingale sing "my booty shake from the left to the right" --spoken --name hook

This writes `chant hook | my booty shake from the left to the right` into the song, with a track and a pattern like a sung line. A speech model says the words three times in one breath, bored and flat, and the middle statement is kept; its stressed syllables go on the song's 16ths and every syllable is moved to the nearer of two notes that agree with the bass (the key's first note and fifth unless one would clash). It is **spoken, not sung**, and the person rated this recipe 4 once, on one line ("very well timed, cool voice"); every other spoken voice they heard got 1 to 3. So it is a guide for a chanted hook and nothing more: say so, and play it before relying on it. New words take two to four minutes the first time (the speech model reads them; the tool prints the time) and are kept; `repeat=2` on the line says the words twice instead of four times. `--who "a description"` asks for another voice, which nobody has rated: it prints a `!`. The weights of the speech model have their own terms: check them before a release.

Two older ways to sing have no command any more:

- Words cut out of studio recordings of 20 singers (`tools/sing.py`, which made the `dream` sound set). These are real people, so a set made this way may still be played.
- The hand-built voice, a throat made from nothing. The person rated it 1 to 2 and it is ended. It is in `research/voice/tools/`: do not use it or work on it.

## Real people

LibriVox volunteers read poems, plays and old books aloud and give the recordings to the public domain, so they are the easiest to release later. Any other source is fine for a prototype: note it in the song. Real breath, real pauses, real intent.

    ./nightingale people search "amor noche"             books and poems (add a language: english, portuguese, french...)
    ./nightingale people get ITEM                        its chapters
    ./nightingale people get ITEM 5 poem-5               download chapter 5 and write down every word with its time
    ./nightingale people find "noche"                    every phrase with that word, as numbered pads, with a voice line to paste
    ./nightingale people fetch                           download everything listed in people/ again

- Search for a **situation**: a knock at the door, a letter, a fight, a feast. Old plays, love poems and the Song of Songs are full of lines that work at 3 am.
- Look for imperatives. "Open up", "get up", "drink" become chants.
- Tell the person where the words come from. Some texts are sacred to people, so let them decide.
- Do not make the reader appear to say something they did not: whole phrases are fine, splicing words into new sentences is not.
- Check the pace: a 2 second line is about a bar at 128 BPM. Take a line that fits instead of stretching one that does not.

In the song, cut with `from` and `to`, leaving 0.1 to 0.2 seconds of breath in front, and give `land` the time of the word that should hit the step. What comes before it plays early, the way a singer leans into a line:

    voice line take=poem-5 from=32.95 to=34.95 land=33.64 |

## Short spoken lines

For a hook of two or three plain words, [Tatoeba](https://tatoeba.org) has everyday sentences read by real people in many languages. Search `https://tatoeba.org/en/api_v0/search?query="wait a minute"&from=eng&has_audio=yes&sort=words`, download `https://tatoeba.org/audio/download/AUDIO_ID` one at a time, then `./nightingale import FILE NAME` and `take NAME en` for the word times. Pick lines by one speaker so they become a character. Licences differ per speaker: note the sentence in the song.

## Their recording

They press Record on the studio page. Then:

1. `./nightingale take` gives the words, timing, melody and how far off pitch it is.
2. Clean it with a light hand first: `voice hook take=idea-1 |`. That trims, levels and warms, and keeps everything human.
3. `snap=0.5` slides the whole line toward the beat if the timing bothers them. If a note is off, ask for another take. There is no tuning.
4. Ask for three more takes and use different ones when the line returns. Double a hook with a second take panned or low, not with a copy.

To coach a take: give a picture, not a pitch. "Say it as if you're about to leave." "Now bored." "Now smiling, closer to the mic." Phone recordings are welcome: `./nightingale import FILE NAME`.

## Words

- Write a situation, not a slogan. A stranger at the door, a joke that got out of hand, someone lying about going home.
- Short beats clever. One line people can shout, one they only notice the third time.
- Say it aloud over the beat. Stress should land on or just before a beat.
- For Spanish, pick a place and use its words; do not mix Madrid, San Juan and Mexico City in one mouth. Ask a native speaker when unsure.
- Skip fire, night, dance, feel the music, hands up, unless you are making fun of them.

## Placing

- A line should start a little early or late, rarely on bar 1 beat 1. Leave two empty bars after it.
- Chops: `from=1.3 to=2.2` cuts a word out, in seconds of the original recording (see `take` or `people find` for word times). In a pattern, `seis@3` starts three steps in, `seis<` plays backwards, `no:3` stutters, `shh^` throws it into the echo.
- Want a lower or dirtier answer? Use a different person. `dirt=0.5` roughens a voice without changing who it is.
- Keep the main voice dry and close. Put the space on the chops.
