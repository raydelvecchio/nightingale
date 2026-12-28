# Vocals

**STRICT RULE: no voice may sound like AI.** A voice in a track is a recording of a real person, at the pitch and pace they performed it, or a line sung by an engine the person rated 4 or more on the auditions page. A recording is never tuned, stretched or shifted, and a render stops if a song asks for that. Do not add another voice generator, and do not work around this. People hear a fake voice in half a second and it ruins everything around it.

Best to worst: **their own voice**, **a real reader** from the people library, **a sung line** from `./nightingale sing` (a guide vocal: something to lay over the track, edit and judge the idea by), then nothing at all. No voice beats a doubtful voice.

What made earlier voices sound fake, so nobody repeats it: text-to-speech of any kind, tuning onto exact notes, moving a hook around in pitch, echo throws on every word, stretching a line to fit a bar, and flat sentences read by someone who was not performing.

## A voice in front of a track

Give the track that carries the lead vocal `lead=1`. The master measures the balance of the band without it, so a voice in front is not turned down to make the whole mix match the `tone` target (a sparse beat with a loud voice lost 5.7 dB of the voice's range before this existed). Set how loud it is with `level`, around -11 to -14 for a lead.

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

1. It writes the words as a line: a rhythm on the song's grid and notes in its key, answered by a varied repeat. `--once` leaves the repeat out, `--bars 2` is the length of one pass, `--feel chant` or `sung` chooses between one note with lifted stresses and a tune.
2. It picks the singer from `--who`: a woman (azure) or a man (tiger), `low` or `high`, and for the woman also `soft`, `breathy`, `belting`, `bright`, `warm`. It prints what it honoured, what it only approximated and what it could not do. Tell the person the last two.
3. It puts the line in front (its own track, `lead=1`, at `--level -9`) at the first drop, or `--at SECTION`, or `--bar N`.
4. It sings, renders and plays from that bar, and prints the seconds of each step. A four-bar line takes about 10 seconds to sing; the rest of the wait is the render of the song.

The line is now text in the song (the **sing** paragraph of GUIDE.md has every setting):

    sing hook voice=azure | @0.5 my:A4:0.5 boo/ty:A4/F4:0.5/0.5 shake:F4:1 from:G4:0.5 ... @8.5 my:A4:0.5 ...
    track hook vox lead=1 level=-9
    pattern hook_drop1 hook hook .*255

- **To change it, edit the text and render.** Another word, a note (`shake:G4:1`), a length, a start (`@1` instead of `@0.5`), a setting (`gender=0.2`, or `seed=2` for another performance of the same line). Only the line that changed is sung again. A render where no sung line changed costs nothing extra.
- **Other words in the same place, same singer**: the command again with the same `--name`.
- **Another place**: the same `--name` with `--at` or `--bar`. For a second place as well, write a second pattern by hand and name it in that section.
- **Mix it like any track**: `level`, `rev`, `dly`, `hp`, `duck` on its track, changes in the section (`hook_drop1[from=9]`), `./nightingale mute hook`, `./nightingale solo hook`.
- **A real singer's voice on it**: `--as f1` or `f3` (women), `m1` or `m3` (men) re-records the sung take in the voice of a trained singer, from a clip of them singing. The line plays at once in the singer's own voice and again about 35 seconds later re-recorded; after that it is kept and costs nothing. `--as off` takes it away. The person rated these re-recordings 4 and 5 one evening and gave one of the same files 2 the next morning, so play it and ask before relying on it.
- **Check the words** as for any voice: speech-to-text on the sung line or the mix. If it cannot hear them, neither can a crowd.
- **Measure a sung file**: `./nightingale vocal check FILE...` gives a sung voice a score from 0 to 100 against ranges measured on real singers, with a `!` line for each defect. `./nightingale vocal compare A B` puts two files side by side. It finds scratches, clicks and frozen notes. It cannot tell whether a voice sounds human: only the person can.
- It is a guide vocal. Their own voice or a real recording still comes first for a release, and the terms of the singing voice used have to be checked before a track with it goes out.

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
