# Vocals

Best to worst: **their own voice**, **a real reader** from the people library, then nothing at all. Synthetic voices are only for sketching. People reject them, however well they measure.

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
3. Only if they ask: `snap=0.5` for timing, `tune=0.4` to steady the pitch, `tune=1` for the hard effect. Tuning everything is what makes it robotic.
4. Ask for three more takes and use different ones when the line returns. Double a hook with a second take panned or low, not with a copy.

To coach a take: give a picture, not a pitch. "Say it as if you're about to leave." "Now bored." "Now smiling, closer to the mic." Phone recordings are welcome: `./nightingale import FILE NAME`.

## Sketching with a synthetic voice

For trying out words before a person says them. Replace it before calling anything finished.

    ./nightingale cast ana "description" ["audition line"] [spanish|english]
    ./nightingale cast ana pick 2
    ./nightingale cast me from idea-1             use a recording as the voice
    ./nightingale act ana "Baja la luz... sube el bajo." 4 luz
    ./nightingale hear act-ana-luz-1 act-ana-luz-3
    ./nightingale cast                            who is in the cast

- Describe a person in a situation, not a sound: age, city, how close they are to the microphone, what kind of night it has been, what they want. Add "natural, uneven, audible breaths, not a narrator".
- `act` records several takes and reports how many words came through, length in beats, and pitch movement. Drop takes under 90% unless the slip is charming. Under 3 semitones of movement usually sounds read aloud; very high can be comic.
- Punctuation directs: `...` waits, `!` lifts, `¿?` curls up. Write how people talk, with half sentences and repeats.
- Performances land in `takes/`. All recordings stay out of git.
- Only copy the voice of the person asking, or of someone who has agreed. Never imitate an artist or any real person who has not.

## Words

- Write a situation, not a slogan. A stranger at the door, a joke that got out of hand, someone lying about going home.
- Short beats clever. One line people can shout, one they only notice the third time.
- Say it aloud over the beat. Stress should land on or just before a beat.
- For Spanish, pick a place and use its words; do not mix Madrid, San Juan and Mexico City in one mouth. Ask a native speaker when unsure.
- Skip fire, night, dance, feel the music, hands up, unless you are making fun of them.

## Placing

- A line should start a little early or late, rarely on bar 1 beat 1. Leave two empty bars after it.
- Chops: `from=1.3 to=2.2` cuts a word out, in seconds of the original recording (see `take` or `people find` for word times). In a pattern, `seis@3` starts three steps in, `seis<` plays backwards, `no:3` stutters, `shh^` throws it into the echo.
- Lower and dirtier answer: `shift=-5 formant=0.88 dirt=0.5`. `shift` and `formant` move the voice without the robot; past 7 semitones it is an effect.
- Keep the main voice dry and close. Put the space on the chops.
- `beats=` forces a length. Beyond about 20% you will hear it.

## The sketch voice

`voice x by=em_alex | words` speaks at once and sounds like a machine. Use it to test where words go, then replace it. `take=... by=...` makes that voice follow a recording's melody: a demo, not a vocal.
