# Accents in sung English, by rule

Stopped on 12-28 at the person's word, before anyone listened: the vocals are as good as they will get for now and the work moved to building tracks. No take went on the
auditions page. What is here is a control that is off unless a line asks for it, and the measurements made before the stop.

## What there is

An accent is, to a first approximation, other sounds for the same words. `tools/phones.py` holds one table per accent in `ACCENT`, beside `LANG`, and nothing about any accent
is anywhere else. A table rewrites the sounds of each English word after the dictionary and before the voice's own names for them. The number of syllables never changes, so
the line keeps its rhythm and its notes.

    ./nightingale sing "hold me close until the morning light" --voice tiger --accent london
    sing NAME voice=tiger accent=london | @0 ...            the same on a `sing` statement; --accent off takes it away
    .venv/bin/python tools/neural.py accent london "my booty shake from the left to the right" tiger     which sound changes in which word, on that voice

| accent | what its table changes |
| --- | --- |
| `british` (southern English) | no r after a vowel unless a vowel follows (car, morning); er as a plain "uh" (never, girl); the broad a in a list of words (dance, last, can't: it is a list, "pass" has it and "mass" has not); the rounded o of hot, body and want, and in from, of, what and was; a y in new and tune |
| `london` (London street), on top of `british` | th as t at a word's start and f elsewhere (thing, nothing); th as d at a word's start and v elsewhere (the, brother); t as a stop in the throat between vowels and at a word's end, where the voice has that sound (booty, right); the long a and the long o as single vowels (shake, home), with the voice's Spanish e and o where it has them. `london-full` adds the long i as a broad a (my, right) and -ing as -in |
| `latin` (Spanish-speaking) | every sound of the word is the voice's own Spanish sound nearest to it, so only a voice with Spanish sounds sings it (tiger, triton, apollo, chiaki, canary; azure and leona refuse in one line). The short i as the i of "si", the a of cat as a, the weak vowel as the written one (the: de), er as a vowel and a tapped r, th as t or d, v as b or the soft b (f at a word's end), z as s, h as the Spanish j, r as one tap, p t k without their puff of air. `latin-full` adds sh as ch and a rolled r at a word's start |

`NAME-light` and `NAME-full` choose less or more of a table (each rule carries a strength). Nothing is marked light yet: the usual strength kept the words, so no lighter one was needed.

His line, "my booty shake from the left to the right":

- `british` changes one sound: the o of "from". Nothing else in that line differs between America and the south of England, so a British take of this line cannot be heard as British.
- `london` on tiger: "the" twice with d; the t of "booty" and "right" stopped in the throat; "shake" with a single long e; the o of "from".
- `latin` on tiger: mai buti sheik from de left tu de rait, in Spanish sounds (tapped r, unaspirated p t k, d for th).

## Measured

Four voices, each way of saying the words, three lines (his line, "hold me close until the morning light", "we came to dance all night and we are never going home") and the
cue sentence of the older accent measure ("i can't park the car over there this water is very hot it is better than last night"), two performances each, sung by
tools/neural.py at 112 BPM on a small figure of notes. Not through a song, not through the gate, not re-recorded as another singer.

(a) The words, read back in English by the speech recogniser (faster-whisper small): share of the written words heard.

| voice | plain | british | london | latin |
| --- | --- | --- | --- | --- |
| tiger | 98% | 98% | 98% | 98% |
| triton | 98% | 98% | 98% | 98% |
| apollo | 98% | 100% | 100% | 100% |
| azure | 100% | 100% | 100% | refuses (no Spanish sounds) |

No accent cost words on the three lines. The limit showed on the cue sentence, which packs many changed sounds together: azure with `london` kept 44% of it (plain 94%),
triton with `london` 89% (plain 100%). Six stops in the throat in one sentence is more than azure's stop carries. One line on one note with `london-full` on tiger kept 71%,
with `latin-full` 89%: the full tables do cost words.

(b) Is the accent there. The measure that said "not British by measure" about described speech voices (research/voice/notes/chant.md, `chant.py accent`) was run unchanged
on the sung cue sentence: the studio's aligner places the American sounds and the cues are read there. One cue was added for the stopped t: how far the hiss of the t of
"water" and "better" stands over the vowels.

| voice | said | a of can't (Hz; American 1000 and over, southern England 500) | o of hot (Hz; American 450 to 600, England 300 to 400) | r after a vowel (American 0.65 to 0.8, none 0.9 and over) | hiss of the t (dB) | start of th (dB in 10 ms; soft under 6, a d over 10) | short i against ee (English 0.8 to 0.9, Spanish near 1) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tiger | plain | 1067 | 624 | 0.86 | 11 | 9 | 0.89 |
| tiger | british | 637 | 450 | 0.93 | 13 | 8 | 0.90 |
| tiger | london | 627 | 427 | 0.91 | 2 | 24 | 0.91 |
| tiger | latin | 763 | 461 | 0.96 | 7 | 23 | 1.03 |
| triton | plain | 1075 | 664 | 0.96 | 6 | 6 | 0.88 |
| triton | british | 725 | 493 | 0.92 | 7 | 5 | 0.89 |
| triton | london | 715 | 533 | 0.97 | -1 | 12 | 0.90 |
| triton | latin | 878 | 542 | 0.97 | 4 | 12 | 0.99 |
| apollo | plain | 935 | 456 | 0.89 | 15 | 7 | 0.95 |
| apollo | british | 597 | 844 | 0.93 | 15 | 7 | 0.94 |
| apollo | london | 624 | 1164 | 0.89 | 10 | 8 | 0.94 |
| apollo | latin | 785 | 1339 | 0.97 | 4 | 8 | 0.95 |
| azure | plain | 1264 | 719 | 0.81 | 1 | 17 | 0.89 |
| azure | british | 739 | 479 | 0.86 | 6 | 17 | 0.89 |
| azure | london | 712 | 501 | 0.83 | -1 | 21 | 0.92 |

What moved:

- The a of "can't" and "last" moved most of the way to the southern English value on all four voices.
- The o of "hot" moved toward the rounded o on tiger, triton and azure. On apollo it went the other way: that rule is not confirmed on apollo.
- The t stopped in the throat: its hiss is gone on tiger (11 to 2 dB) and triton (6 to -1), partly on apollo (15 to 10). azure's plain t has no hiss at those places, so the cue says nothing there.
- th as d: clear on tiger (9 to 24) and triton (6 to 12). Not on apollo (7 to 8). azure's plain th already starts suddenly (17).
- latin: the short i became the ee on tiger (0.89 to 1.03) and triton (0.88 to 0.99); apollo's plain is already 0.95.

What the measure could not show:

- The r after a vowel. The plain sung lines already read as nearly r-less by this cue (0.81 to 0.96, where spoken American is 0.65 to 0.8), so it cannot tell a dropped r in these voices.
- A classifier trained on speech (wav2vec2, five English accents, fetched without an account, kept outside the repository) is right on speech: it called a spoken voice
  measured British "England" on 4 of 4 clips and a spoken American one North American on 4 of 4. On plain sung lines it is unsure: England 0.16 to 0.41 of its belief, and it called
  azure's plain lines England on 5 of 8. So it is a weak ruler for singing. With that said: its share for England rose with `british` on tiger (0.27 to 0.45, 6 of 8 clips
  called England) and azure (0.41 to 0.52), hardly on triton (0.35 to 0.38) and not on apollo (0.16 to 0.19); with `london`, tiger 0.49 (7 of 8) and azure 0.54 (8 of 8), triton 0.26, apollo 0.22.
- It has no Spanish label. It called every `latin` clip Indian (8 of 8 on each of the three voices), the one accent of non-native speakers it knows. That says the lines stopped
  sounding American or English to it. It does not say they sound Spanish, and nothing here can say that. The recogniser's own guess of the language stayed English (Spanish 0.04 to 0.15 with `latin`, 0.00 plain).
- On his line alone the classifier's England share with `british` did not move on tiger (0.38 to 0.38, two clips): one changed sound is not an accent. With `london` it was 0.60.
- Nobody has listened. Whether a person hears London, the south of England or a Spanish speaker in any of this is not known.

## What was not done

- No take on the auditions page and no rating. The gate adds a `note` to a line with an accent until a take that names the voice and the accent has a rating.
- A longer run of his line (six performances per accent on three voices) was stopped part way and is not in the tables.
- The woman's route (tiger with `latin`, re-recorded as f1 or f3) was not sung or measured: a re-recording copies the performance's pronunciation, so it should carry the accent, and that is not checked.
- bin/sing does not sing accents: it hands a line with `accent=` back to tools/neural.py (status 3), as it does a line in another language. A line without an accent is sung by both programs exactly as before.
- Italian, Portuguese and French were not started.
- The house rule stands for anyone who takes this up: never title a take with an accent the listener cannot hear. By these numbers only `london` on tiger has both the cues and the classifier on its side.
