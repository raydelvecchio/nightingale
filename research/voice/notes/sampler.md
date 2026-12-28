# Route C: a singer assembled from real singers' recordings

Tool: `tools/sampler.py`. Started and stopped on 12-28. State: **research, not in use.** The listener rated the first take 2 of 5 ("super choppy / fading in and out"), then decided to settle on the chains he had already rated 4 and 5 (the neural singer and its re-voicing into real singers). This route got one more round to fix the named fault; two fixed takes are on the auditions page, unrated at the time of writing. If he likes them the route reopens. If not, this file is what is left.

Every number below is a measure. Our measures have misled us before: the first take scored 90% of words, 4 cents and 3 ms, and he rated it 2.

## What it does

A line is sung by one real singer, from pieces of that singer's own recordings, joined in the spectrogram and sounded by the generator he rated 5 on real singers. Nothing is learned and nothing is generated except the sound from the joined spectrogram.

1. **Pieces.** Every syllable a singer ever sang is indexed: its sounds, its neighbours, its note, its length, loudness, brightness, air, vibrato, technique. Clips named H-, WET-, T-, SP- and VS- are refused.
2. **Choosing.** Each syllable of the score is split in two halves (start: consonants and the start of the vowel; end: the end of the vowel and its consonants). A search over the whole line picks pieces with the same sounds and like neighbours, within 4 semitones, sung about as long as the note, alike in effort, brightness and air. Two halves cut from the same recording side by side cost nothing, so whole words stay together when they fit.
3. **Joining.** Pieces overlap by 23 ms, or 46 ms where both sides are voiced. Tone is matched across a join inside a vowel.
4. **One line of sound per phrase** (added after the rating; see below).
5. **Pitch.** One curve for the line. Where a piece is long enough its own pitch movement is kept and shifted to the written note; elsewhere the studio's performance model draws the curve, held to 0.7 semitones of the note.
6. **Dials**, each a number: who (one singer or a blend of two), bright, breath, size (mouth and throat), vib and rate, attack, release, push and late (timing, per syllable), oct, seed. All listed with `tools/sampler.py` and no arguments.

One two-phrase hook takes 7 seconds on this computer's processor, including two passes of listening to its own output.

## Commands

    tools/sampler.py write scores/grid.txt --who EN-Alto-1 --out sampler-a1 --only hook --set best=2,lock=1
    tools/sampler.py write scores/grid.txt --who NUS-VKOW --out sampler-n2 --only man --set best=2
    tools/sampler.py line "hold:A4:1 me:G4:0.5 close:E4:1.5" out.wav --bpm 128 --who EN-Alto-1 --set bright=2.5
    tools/sampler.py singers                 # every usable singer: recordings, syllables, minutes, range
    tools/sampler.py reach EN-Alto-1 12      # how far the generator can move a real piece
    tools/sampler.py outline real EN-Alto-1  # does a line hold together: the real range of one singer
    tools/sampler.py outline take sampler-a1 hook EN-Alto-1   # the same on a take, with the real range beside it
    tools/sampler.py outline file FILE.wav scores/grid.txt hook SECONDS_OF_BEAT_0 EN-Alto-1   # the same on any file
    tools/steer.py check scores/grid.txt sampler-a1 hook --each   # words, notes, timing

## How far a real piece can be moved (`reach`, 12 held vowels of EN-Alto-1)

| Change | What was measured |
| --- | --- |
| Pitch, 7 semitones down to 7 up | followed to 1 cent |
| Noise against harmonics | +0.3 to +2.8 dB within 5 semitones; +4.5 dB at 7 down |
| Broad tone | moves 2.1 to 2.5 dB shifting down; 2.7 dB at 2 up, 3.0 at 3, 3.5 at 4, 3.7 at 5 (1.0 with no change) |
| Stretching | the voice's own movement slows from 6.3 per second to 5.2 (1.15 times), 4.9 (1.3), 4.7 (1.5, where the checker names the vibrato too slow), 3.9 (3 times) |
| Flattening a piece's own pitch under its own spectrogram | +0.1 dB of noise |

Rules taken from it: a piece is moved 4 semitones at most and costs from 1 semitone; a vowel is lengthened 1.3 times at most; a longer piece is cut, never a shorter one stretched far; held notes take pieces that were held.

## The bank

| Singer | Recordings | Syllables | Minutes | Notes |
| --- | --- | --- | --- | --- |
| EN-Alto-1 | 1,255 | 20,259 | 139 | 57 to 70 |
| EN-Alto-2 | 1,727 | 26,111 | 191 | 56 to 70 |
| EN-Tenor-1 | 1,845 | 28,580 | 218 | 54 to 68 |
| each NUS singer (12) | 80 to 98 | 1,400 to 1,910 | 7 to 10 | no written notes |

How fast these singers sing: 22% of syllables are shorter than 240 ms and 4 to 5% shorter than 120 ms; the median is 383 ms. An eighth note at 128 BPM is 234 ms.

## The fault he named, measured

"Super choppy / fading in and out." Looking at the rated take: every piece arrived with the swell and the fall of the note it was cut from. The word "hold", 0.3 seconds long, was the first and last 13 frames of a vowel held for 1.1 seconds, so a long note's way in and its dying away sat back to back. Each piece also kept the loudness, brightness and air of its own recording.

The measure (`outline`): loudness, brightness and air per 11.6 ms. For every join inside a phrase, how far loudness falls under the quieter of the two vowels either side, by what lies between (voiced sound only, a hiss, a stop). For every vowel of 90 ms or more, how far under its own middle it starts and ends. Between neighbouring vowels, the steps in loudness, brightness and air, brightness and air each against what is usual for that vowel in that singer. The same was run on 490 real phrases of EN-Alto-1 for the real range.

The hook, EN-Alto-1. Median, then the value a tenth of cases exceed, in dB:

| | Real phrases | Rated take (2) | Fixed take |
| --- | --- | --- | --- |
| Vowel starts under its own middle | 0.9, 6.1 | **3.2, 11.5** | 0.1, 1.6 |
| Vowel ends under its own middle | 1.7, 8.1 | 2.5, 4.9 | 1.3, 7.2 |
| Loudness step between neighbours | 2.7, 7.4 | **2.7, 12.7** | 1.5, 3.1 |
| Brightness step between neighbours | 4.1, 10.7 | **6.5, 25.8** | 3.8, 8.0 |
| Air step between neighbours | 4.5, 12.0 | **8.2, 27.2** | 2.5, 3.9 |
| Dip at a join through voiced sound | 3.5, 17.2 | 5.6, 14.2 | 4.9, 5.7 |
| Dip at a join through a stop | 18.0, 28.0 | 18.6, 25.8 | 21.0, 26.0 |

Bold is outside the real range. The rated take was outside on four of seven; the fixed take is inside on all seven. Two cautions. The rated take's vowels were found by the timing ruler and the fixed take's are known exactly, so the two columns are not measured in quite the same way. And the fixed take is now *more even* than a real singer in loudness and air: the fault on that side is a static, flat line, which he also names as sounding like a machine. Only his ear says which side it fell.

The man's hook (NUS-VKOW) against that singer's own real range: inside on all seven after the fixes (voiced dip 4.8 against 3.3 real; it was 10.3 and outside before the last fix). The tenth-highest brightness step is 11.2 against 7.8 real: one or two joins still switch tone.

What was changed to get there:

- A piece sung about as long as the note is preferred at every length, and a short note cut out of a long held one no longer keeps the long note's pitch movement.
- One loudness line per phrase: each vowel's own slow loudness is taken off it frame by frame (the flutter faster than 60 ms stays) and the phrase's line is put on, falling 1.5 dB from first note to last. The last note keeps its real dying away.
- Through m, n, l, r, w, y, v and z between two vowels the line may fall 3 dB and no more. Pieces from different places fell 9 to 10 dB there; real singers fall 2 to 3.
- Each piece's brightness is moved toward what is usual for that vowel in that singer.
- Air: the take is listened to after it is sung, the air in every vowel is compared with the middle one of its phrase, and the valleys between that vowel's harmonics are filled or deepened by what it missed. Twice. This took the air step from 8.8 dB to 2.5.
- Joins between two voiced sounds cross over 46 ms.

## Words, notes, timing

| Take | Words heard | Notes | Vowels against the beat |
| --- | --- | --- | --- |
| Hook, EN-Alto-1, fixed (on the page) | 80% from the file ("Pull me close tonight, don't let go from the light"), 90% before the final polish | 2 cents typical, 10 of 11 within 30 | 28 ms mean miss; "let" 90 ms late by the ruler in every take |
| Hook, NUS-VKOW, a man (on the page) | 90% | 9 cents typical, 8 of 11 within 30 | 11 ms mean miss |
| Hook, EN-Tenor-1 | 67 to 73% | "to" and "the" about 200 cents off | 23 to 32 ms mean miss |
| His sentence, EN-Alto-1 | 67% ("Map the t-shirt from the left to the right") | 2 cents typical, 10 of 10 | 7 ms mean miss |

"Hold" is heard as "pull" or "call" in about half the takes of both studio singers.

## Fast short syllables: called

His sentence, "my booty shake from the left to the right" in eighth notes at 128 BPM, is the test of whether this route can do what house hooks are made of. **It cannot, with these banks.** Across the session it was heard at 27%, then between 56 and 100% from one try to the next; in the last round four tries gave 67, 89, 67 and 67%, and the take kept by that score was heard as 67% from its file. The second half ("from the left to the right") is heard every time. The first half is not, for reasons that do not go away with tuning:

- The singer never sang "boo" or "shay" at all. Those vowels are borrowed from other words and given a consonant from a third place: three recordings inside 230 ms.
- Only a fifth of the bank is sung this fast, so most short notes are cut out of longer ones, and a consonant sung slowly does not become a quick one by being cut.
- At this speed the joins outnumber the steady sound. The dips at joins were outside the real range on this line (11.3 dB through voiced sound against 3.5 real; 26.1 at stops against 18.0), measured before the last fix and not sung again after it.

It is not on the page. Sixteenth notes were not tried. What it would take: a bank of fast, rhythmic singing by one singer, with sound timings, several times the size of what one NUS singer gives; or pieces smaller than a half syllable (one sound into the next), which needs many more joins made inaudible than this round managed.

## Other things that failed

- The EN-Tenor-1 man: words 67 to 73%, two short syllables 200 cents off. Not on the page.
- Timing lock (`lock`): moving each syllable by what the ruler says it missed improved the alto (mean miss 40 to 28 ms) and broke the tenor when it moved a short syllable 70 ms into its neighbour. Now limited to 40 ms; off by default.
- A singer's habit of landing early or late could not be kept, because it cannot be measured: in the studio data every written note starts exactly where a sound starts (693 of 693 checked), so there is no beat to be early or late against. Each singer keeps their own consonant lengths and their own way of arriving at a note; the vowel opens on the beat.
- `release` at +6 dB dropped the words heard to 44%.
- NUS singers have 7 to 10 minutes each: with exact matches only, pieces were moved up to 13.5 semitones. Falling back to nearer consonants or the vowel alone brought the largest move to 3.6.
- `size` first added 5.5 to 7 dB of noise by moving the harmonics with the outline; moving only the outline adds 0.9 to 1.7.
- Not done: the side-by-side with the studio's own model on the same lines, the blend of two singers as a listening test, and the take of one singer with three dials moved one at a time. The dials were measured only (bright 2.5 moves the balance of highs by 3.5 dB; breath 1 adds 10 dB of air; size 6 moves the centre from 1,202 to 1,241 Hz; words stayed at 100% on a four-word phrase).

## Choir-like or robotic?

Neither measure nor ear has settled it. The pieces are studio singers of art song and pop ballads, sung slowly and carefully; a hook assembled from them inherits that manner, which is the "too choir-like" he said of route 1. The fixes above push the other way, toward evenness. Words, notes and timing do not see either fault.

## What would have to be kept on disk

Stated, not decided. The tool sings from the analysed recordings themselves, not from anything learned, so it stops working the moment they are deleted.

| Singer | Spectrograms | Pitch, loudness and labels | Index |
| --- | --- | --- | --- |
| EN-Alto-1 | 273 MB | 304 MB | 5 MB |
| EN-Alto-2 | 386 MB | 430 MB | 7 MB |
| EN-Tenor-1 | 378 MB | 422 MB | 7 MB |
| NUS-VKOW | 20 MB | 2 MB | 0.4 MB |

2.2 GB for these four as stored now; about 2 MB of spectrogram per minute of singing. The index is rebuilt from the rest in under a minute. The three EN singers are from the open dataset; NUS-48E is recorded in `research/voice/DATA.md` as research use only, so a singer from it should not be in anything released. Keeping these files is keeping the singers' recordings in another form: that is the decision to make, and it is the same one as for any other tool that plays real singers.

## What stopped it

The listener's ear on the first take, and his decision to build on what he has already rated 4 and 5. On the measures: the hook now holds together within the real range for one woman and one man, his fast sentence does not come out, and one of three singers tried does not give a usable hook.
