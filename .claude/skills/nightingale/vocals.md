# Vocals

**STRICT RULE: no voice may sound like AI.** Every voice is a real person, at the pitch and pace they performed it. This studio has no voice generator, and a render stops if a song asks for generated, tuned, stretched or shifted voices. Do not install one, and do not work around it. People hear a fake voice in half a second and it ruins everything around it.

Best to worst: **their own voice**, **real singers** through `./nightingale sing`, **a real reader** from the people library, then nothing at all. No voice beats a doubtful voice.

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

## Writing a voice file

A score is a text file that says who sings which word on which beat. `./nightingale sing SCORE` cuts those words out of studio recordings of 20 professional singers (VocalSet, CC BY 4.0: note it in the song) and writes them as a sound set to play with a `kit` track. See [scores/dream.txt](../../../scores/dream.txt).

    bpm 144
    sound life                            one file; the lines under it are layered into it
    f1 life-dream @8                      singer f1, from "life" to "dream", with "dream" landing on beat 8
    m3 life-dream @8 pan=0.6 gain=-6 late=-12

- `./nightingale sing who` lists the singers (f women, m men, `v` with vibrato); `sing who f1` gives every word with its note and length. `merrily3` is the third time a word is sung.
- `@` is the beat where the vowel of the last word opens, because that is what the ear hears as "on the beat". Leave room before it for the words that lead in.
- Options: `gain` dB, `pan` -1 to 1, `late` ms, `len` beats (shorter only), `fade` beats, `soft` 0-1 (darker), `back=1`, and `to=NOTE`, which refuses anything over one semitone.
- **Write the song around the singer**, not the reverse. Choose the key from the notes they sang and the tempo from how long the phrase takes. The words in the library are in C major, so they fit A minor untouched.
- **A choir** is six to ten people whose phrase takes the same time in `sing who`, 6 dB under one clear lead, spread out, each 5 to 20 ms off. Singers with different pace turn the words to mush.
- **An instrument** made of voice: one word per note (`vc`, `ve`, `vg`) from one singer, played in a pattern. Every note was really sung, so it never sounds like a sampler. Look for the longest version of each note.
- To check the words, run speech-to-text on the finished mix. If it cannot hear them, neither can a crowd.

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
