# Steering sung vocals (`tools/steer.py`)

Running notes. A fresh agent can continue from this file alone. Last update: 2026-12-28 01:50.

## Ask in words, get a sung line (`steer.py say`)

    nice -n 10 .venv/bin/python tools/steer.py say "my booty shake from the left to the right" --who "a latina woman" --bpm 128 --key "A minor" --sing
    steer.py say "WORDS" [--who "a low husky man"] [--song SONG [--bar N] | --bpm N --key "A minor"] [--bars 2] [--feel chant|sung] [--seed N] [--takes 3] [--once] [--sing] [--out NAME]
    steer.py cast "a woman belting, bright"      only the casting
    steer.py study                               learn the listener's records' habits from TEMPORARY/steer/labels/library.jsonl (numbers only)

What it does, in order:

1. **Casting.** It asks the own model, as a command, which singers the checkpoint in use has learned, with each one's sex, range and usual pitch (remembered in `models/steer/cast.json` until the checkpoints change). Words of the description are turned into a singer and settings: woman or man picks among the real singers of that sex; low or high picks the lowest or highest of them and writes the notes low or high; soft, breathy, belting, husky, bright, warm, falsetto, vibrato, straight, lively, calm, young become `breath`, `tension`, `energy`, `tech`, `vibrato`, `life`, `size`; Spanish or Latina (and Italian, German, French ...) picks a real singer of that language when the checkpoint has one; London, American, Caribbean ... ask for an accent. It prints three lists: honoured, approximated (and by what), and `! cannot yet`. Nothing is swapped silently: with today's checkpoint (step 17,000: two English altos and one English tenor with known ranges) "latina" prints `! cannot yet ... Nothing Spanish is in this voice`, and every accent prints that accents come with version 3. When a checkpoint that knows the Spanish soprano is in use, the same words pick her and say that her English has no Spanish accent yet.
2. **The line writer.** Words become syllables with stress (`tools/phones.py` and the dictionary's stress marks; words like the, to, my count as weak). 700 rhythms are drawn on the 16th grid by rule (weak syllables one or two 16ths apart, stressed ones longer, up to two beats of pick-up before the bar, the last syllable held, two 16ths left to breathe), every one that would make a syllable shorter than its sounds can be sung is thrown out (consonant lengths and the late CH come from `steer.py prove`), and the rest are ranked by a stated score out of 100: 35% stress (stressed syllables on a beat, or pushed a 16th or 8th ahead of one and held across it; weak ones between the beats and short), 25% singable (every syllable long enough for its own end sounds and the next one's start), 15% shape (held end, breath, first stress on the bar, words kept together), 25% tune. A chant sits on one note and lifts stressed syllables a third or more; a sung line moves by step and leans on the home chord; with `--song` long notes are pulled to the chord the song plays there. The line sits in the middle of the singer's range, on the key note or, when that sits badly, the fifth. The answer is the same line with its ending brought home (and its peak moved, for a sung line). `--feel` is chosen from how many syllables a bar holds when not given.
3. **The score** goes to `songs/NAME.txt` (not committed; `--out` names another place) with a `voice who ...` line and one sound per candidate (`line`, `line2`, `line3`). With `--song` the song's swing and groove are applied.
4. **`--sing`** has the own model sing every candidate, runs `check` (vowel starts against the beat, notes in cents, words heard), prints one `result` line per take and ends with `could not honour: ...`.

Once `steer.py study` has run on the labels, 15% of the score is how close the rhythm is to the records' own habits (where in the bar syllables start, how far apart). Only counts are kept; no line of a record is ever stored or written into a score.

### Proof without ears (28 Dec, 01:30 to 01:46; own model at acoustic step 17,000)

Ten new house lines by three descriptions, one take each, each sung twice (line and answer): 160 syllables. The same numbers are in `research/voice/LOG.md`.

| description | singer chosen | words heard per line | notes (cents off, middle case) | vowel starts | sung at |
| --- | --- | --- | --- | --- | --- |
| a latina woman, soft and breathy (4 lines, 128 BPM A minor) | first English alto | 78, 67, 80, 67% | 13 to 24; 50 of 70 within 30 | mean miss 9 to 11 ms; 63 of 70 timed | 331 to 389 Hz |
| a low husky man (3 lines, 126 BPM F minor) | English tenor | 77, 100, 100% | 9 to 21; 30 of 44 within 30 | mean miss 4 to 9 ms; 35 of 44 timed | 295 to 309 Hz, under his usual 328 |
| a woman belting, bright (3 lines, on the house starter, 130 BPM, swing 53) | first English alto | 67, 100, 100% | 8 to 12; 36 of 46 within 30 | mean miss 8 to 21 ms; 40 of 46 timed | 336 to 362 Hz |

All together: words 83% on average (5 of 10 lines at 80% or more), 116 of 160 notes within 30 cents, vowels -1 ms from the beat on average with a mean miss of 10 ms, 138 of 160 timed, every line written inside its singer's range, sex as asked every time. The person's own sentence with a plain voice ("a latina woman", 128 BPM, A minor): words 100%, vowels 0 ms on average, mean miss 9 ms, 20 of 20 timed, 15 of 20 notes within 30 cents.

What the proof does and does not show: that the chosen singer is the sex asked for comes from that real singer's own recordings (their card), and the take's pitch only shows the line was written where that singer sings. Nobody has heard these takes.

Found on the way, and now built in: with `tension` over 1.5 no word is understood (0, 0 and 31% on three lines, against 67, 100, 100% at 1.5), so tension and energy are held at 1.5 and the output says so. The model's built-in `belt` voice (second English alto, same settings) gave 0% on the one line tried: for the own-model agent. Soft and breathy cost words (67 to 80% against 100% plain).

### Not done, or weak

- Latina, Spanish and every accent cannot be honoured with the checkpoint in use: it has no Spanish singer and no accents. The output says so in a `! cannot yet` line. "Low" for a man is only the notes written low (one man with a known range).
- Nothing is learned from the listener's records yet: `TEMPORARY/steer/labels/library.jsonl` was still empty at 01:46. `steer.py study` was tried on made-up lines only (then removed). When real labels exist: run it, append a `[steering]` line to the log with its counts, and re-run a few lines. Today only where syllables start and how far apart they are feed the score; the distance from the grid, scale steps, leaps and repeats are counted and printed but not yet used by the writer or by `lock --feel`.
- The ranking is by rule and nobody has listened: the three candidates differ mostly in rhythm (pushed against square), and the score cannot tell which a person prefers.
- Tunes are simple on purpose (a chant on one note with a lift; a sung line by step). No melisma, no rests inside a line, one answer shape.
- Words the dictionary does not know (Spanish words, slang) stop the command with a request to spell their sounds in braces, one syllable per pair.
- Short weak syllables (a 16th at 128 BPM is 117 ms) are often off pitch (up to 359 cents on "to") though the words are understood.
- Scores go to `songs/`, not `scores/`, because `scores/` is committed to the public repo and a person's sentence should not be; `--out scores/NAME.txt` puts one there.

## What this is for

The person asked for vocals that are steerable and sit in a track: on the song's tempo, key, swing and groove, with the voice placed where a producer would place it. `tools/steer.py` works on score text, rendered audio and song files, so it serves every engine. The target is the studio's own model (`tools/own.py`); the neural singer is only a stand-in to test the measuring. It never edits `tools/own.py`, `tools/neural.py` or `tools/vocal.py`.

## Limits on this computer (set by the person)

- One compute process at a time, at most 2 CPU threads, `nice -n 10`, under 3 GB of memory. Before launching anything: `memory_pressure | tail -1`, wait if free memory is under 30% (`steer.py` does this itself before it sings or renders).
- Short renders only (a 4-bar hook, not whole songs). Speech-to-text only when a check needs it (`check` without `--fast`), never in a loop.
- Every learning action is one appended line in `research/voice/LOG.md` (`printf '%s\n' '- MM-DD HH:MM [steering] ...' >> research/voice/LOG.md`). Caches derived from recordings go under `TEMPORARY/steer/`; small learned tables stay in `models/steer/`.
- No listening files from the neural singer. "steer test - ..." files only from the own model, and only once they measure well.

## Commands (run from the repo root, all with `nice -n 10 .venv/bin/python tools/steer.py ...`)

    fit SCORE SONG [--out NEW] [--half] [--straight] [--snap] [--range A3-E5]   score on the song's tempo, key, swing, groove
    fit SCORE --bpm N --key "X minor" [--swing N]
    from AUDIO [--dry]                         tempo, beats, bar lines, key, loud parts of any track -> songs/NAME.track.json + songs/NAME_vocal.txt
    check SCORE [SET] [SOUND] [--song SONG] [--tol 20] [--fast] [--each]        vowel starts vs beat (ms), notes (cents), words heard
    lock SCORE [--engine own|neural] [--tol 10] [--feel late=12|early=8|human=15] [--sound S] [--voice V] [--rounds 4]
    harmony SCORE SOUND third|fifth|octave|low [--song SONG] [--bar N]
    double SCORE SOUND [--wide]
    adlibs SCORE [SOUND] [--write]
    place SCORE SONG [--bar N] [--write NAME] [--short] [--level -11] [--back A,B]
    click SCORE SET SOUND OUT.wav [--song SONG]
    prove [own|neural] [--voice V] [--bpm 128,140] [--lines 12] [--takes 2]     which sounds make a vowel early or late
    learn [--hold SINGER] [--dry]              teach and test the timing ruler (needs the hand-marked singers in TEMPORARY)

Derived scores and songs are written to `songs/` (stays on this computer). Set names use letters, numbers and `_` only, because song files and `./nightingale hear` need that.

## The timing ruler (the "ear"), and how far to trust it

Both engines put the vowel on the written beat in what they feed their model, so what is measured is the model's own drift plus the ruler's error. The ruler therefore had to be proven first.

- What it is: a small network (numpy only at run time) that names each 5 ms of sound as one of 8 kinds (pause, vowel, nasal, glide, buzz, hiss, stop, plosive), then a search for the vowel starts that best fit the score, within 150 ms of where each is written. It knows from the score which sounds stand before each vowel. Weights: `models/steer/ear.npz` (not committed; `steer.py learn` rebuilds them in about a minute).
- Learned from the hand-marked English singing set in `TEMPORARY/own/data` (3 real singers, 2,700 clips, about 7.3 hours). It is never taught on engine output, so it stays an independent reference.
- On songs it never saw (3,642 vowel starts): half within 6.5 ms, 82% within 20 ms, mean miss 15.8 ms. After p t k b d g, m n, z v: 90% within 10 to 13 ms. After l r w y h ("gradual starts"): half within 10 to 12 ms, with rare misses over 100 ms; these are marked `(gradual start)`, get a wider tolerance (30 ms) and move less in `lock`. A start the ruler is unsure of is printed with `?` and left out of the averages.
- Against the neural singer's own fed boundaries (167 vowel starts, 3 voices, 128 and 140 BPM): -4 ms mean, half within 7 ms; nasals +1 ± 10, stops -3 ± 7, plosives -1 ± 6, glides -6 ± 30, h -16 ± 19.
- Consequence: a mean miss under about 10 ms is at the ruler's floor. `lock` cannot honestly claim better than that.

## For the own model (timing measured at acoustic step about 6,000, 23:15)

`steer.py prove own --takes 2`: 12 test lines, 2 takes each, at 128 and 140 BPM, 576 vowel starts; the vowel start heard by the ruler against the boundary `own.timeline` fed (= the written beat). + is late.

| | 128 BPM | 140 BPM |
| --- | --- | --- |
| all vowels | +3 ms, spread 23, mean miss 13 (265 timed, 23 unclear) | -0 ms, spread 20, mean miss 11 (259 timed, 29 unclear) |
| sharp starts (p t k b d g s f m n ...) | +3 ms, spread 16, mean miss 10 | +0 ms, spread 18, mean miss 9 |
| gradual starts (l r w y h) | +4 ms, spread 38, mean miss 24 | -2 ms, spread 26, mean miss 18 |

- The model sings on the beat to within what the ruler can tell. There is no overall early or late lean to fix.
- One sound is consistently late: the vowel after CH opens +17 ms (128 BPM, 10 cases) and +28 ms (140 BPM, 9 cases) after the fed boundary. CH is fed 126 to 130 ms long; shortening it by about 20 ms, or starting it earlier, would centre it.
- Loose but not leaning: after R (+20 ± 44 at 128, 0 ± 25 at 140), L (-4 ± 38, -9 ± 35), Y (0 ± 58 at 128), and at 140 BPM after D (-11 ± 30) and DH (-7 ± 36). Part of this is the ruler (gradual starts), part is the model blurring a short consonant into the vowel. DH is fed only 47 ms long.
- Everything else is within ±8 ms on average at both tempos (S, F, K, T, B, G, M, N, V, Z, SH, W, HH).
- About 9% of vowel starts were too unclear to time (8% at 128, 10% at 140): where the consonant before the vowel is not audible as a separate sound. Worth comparing with the word-ending numbers in `judge.py`.
- An older render (`sounds/grid-own/hook`, early checkpoint) measured -6 ms, spread 31, with 2 of 11 unclear; the new checkpoint is tighter.

## What works, with numbers

Own model numbers below are from its acoustic checkpoint at about step 7,000 to 7,500 (27 Dec, 23:10 to 23:25). They move a few ms with every new checkpoint.

- `fit`: grid.txt 128 -> 130 BPM house (key unchanged, starts move 0 to 2 ms with the groove); -> techno 136 BPM F minor (every note 4 semitones down, range C3 to C5); `--bpm 174 --key "C major"` keeps the notes (relative key) and warns on short syllables; fitting back to 128 A minor gives the original score exactly. A line with words on the off 16ths, fitted to the house starter (swing 53): 7 of 12 starts move by up to +12.9 ms.
- Swing and groove are the renderer's own: `place` compares every hit the renderer reports with this tool's step times. Techno section: 297 hits, -0.01 ms. House section (swing 53): 173 hits, -0.01 ms, half within 0.4 ms. In the sound itself the kick strikes -0.7 ms from its step (spread 0.4 ms), so file time and step time line up.
- `check`: neural stand-in's hook: +0 ms mean, spread 7, mean miss 5, 11 of 11 timed. Pitch is read inside each vowel only (consonants are often already on the next note). A locked score is timed against the score it was locked from (named in its first line).
- `lock --engine own`, hook of grid.txt at 128 BPM: mean miss 20 ms -> 10 ms in one round (spread 25 -> 14). Asked to go under 5 ms it reached 8 ms and stopped: moving a start makes the model answer 10 to 15 ms differently each time, so it does not converge further. Each syllable keeps its best start so far; the best round is kept.
- `lock --feel late=15`: the voice then sits +12 ms behind the beat on average (spread 15 ms).
- `from` on three rendered songs whose truth is in their song files: tempo 130.00, 140.00, 144.00 BPM (all exact); key right on 2 of 3 (the third was heard as E minor instead of A minor, the neighbouring key, 6 of 7 notes shared); bar line right on 2 of 3 (the half-time one was 2 beats off). Tempo can be trusted; key and bar line need a listen. About 2 seconds and 0.6 GB per track.
- `prove`: see "For the own model".

## The whole chain, proven once (own model)

    steer.py fit scores/grid.txt starters/techno.song --out songs/steer_demo.txt      # 128 -> 136 BPM, A minor -> F minor, 20 of 55 starts moved up to 2 ms by the groove
    steer.py harmony songs/steer_demo.txt hook third --song starters/techno.song     # hookthird: a third above in F minor; 2 long notes moved onto chord notes of bar 41
    steer.py double songs/steer_demo.txt hook                                         # hookdouble: seed 2, 10 ms behind, starts 10 ms loose, pan 0.35, -6 dB
    steer.py adlibs songs/steer_demo.txt hook                                         # 2 gaps: 2 beats and 1.5 beats
    steer.py lock songs/steer_demo.txt --engine own --sound hook,hookthird,hookdouble # sings, measures, corrects -> songs/steer_demo_lock.txt, sounds/steer_demo_lock/
    steer.py check songs/steer_demo_lock.txt steer_demo_lock hook --song starters/techno.song
    steer.py place songs/steer_demo_lock.txt starters/techno.song --write steer_demo --short   # songs/steer_demo.song, build/steer_demo/
    steer.py click songs/steer_demo_lock.txt steer_demo_lock hook OUT.wav --song starters/techno.song

| | before lock | after lock (1 round) |
| --- | --- | --- |
| lead, harmony and double together (33 syllables) | mean miss 12 ms, spread 23, worst +115 | mean miss 7 ms, spread 14, worst +67; 30 of 33 timed |
| lead alone | | -2 ms mean, spread 10, mean miss 6, worst -29 ('close'); 11 of 11 timed |
| harmony alone | | +10 ms mean, spread 19, mean miss 10; 'don't' still 67 ms late |
| double alone | | -3 ms mean, spread 5, mean miss 5; 9 of 11 timed |
| lead inside the rendered song (its stem) | | -3 ms mean, spread 10, mean miss 7; 10 of 11 timed |

Lead after locking: 90% of the words understood, notes 12 cents off typically, 10 of 11 within 30 cents; 'hold' (first note, F4) is sung about 107 cents sharp (reported, not fixed: pitch belongs to the model). In the song the lead sits 4.4 dB under everything else while it sings (`lead=1 level=-11`), backing voices at -17, and the render prints no `!` line once the backing track also has `lead=1` (without it the master called the mids 3 dB too loud).

The same on the swung house starter with a two-bar line on off 16ths: mean miss 14 -> 5 ms, but only 9 of 12 starts were clear enough to time (six syllables under 150 ms, which `fit` warned about).

Listening files saved to Downloads (own model only): "steer test - own model hook with harmony and double in the techno drop (136 BPM F minor).wav" and "steer test - own model hook alone with a click on every beat (136 BPM).wav". Not rated yet. Kept on this computer as proof: `songs/steer_demo*.txt`, `songs/steer_demo.song`, `sounds/steer_demo_lock/`, `build/steer_demo/`.

## What does not work, or is not proven

- `lock` does not get under about 6 to 10 ms mean miss: that is the ruler's floor plus the model answering differently every time a start moves. Single outliers stay (a harmony syllable 67 ms late).
- About 9% of vowel starts cannot be timed (soft consonants). Starts after l r w y h are only good to 10 to 15 ms.
- `from`: key and bar line are right 2 times of 3 on the three songs tried; untested on music not made here. Its `!` close-call lines did not fire on the two misses, so they are not a safeguard yet.
- In a song, only the lead is timed (backing voices share one stem). The voice is measured on its stem, not in the full mix.
- `harmony` follows the key and the chords it reads from the song's patterns; whether a harmony sounds right has not been heard by anyone.
- `bin/tt` uses one thread per track for the second or so it renders; `steer.py` cannot cap that. Short sections only.
- The feel table from real acapellas is not built (no labels yet).
- `models/steer/ear.npz` is not committed; a fresh checkout needs `steer.py learn` (one minute, needs the singing set in `TEMPORARY/`).

## Next steps

1. When the labelled house acapellas arrive: build `models/steer/feel-house.json` (below) and `lock --feel learned`.
2. Re-run `steer.py prove own --takes 2` at each new own-model checkpoint and update "For the own model".
3. `from`: fix the bar line on half-time tracks (use the kick and snare pattern, not only chord changes) and test on tracks from outside.
4. Let `lock` re-sing a single stubborn syllable with another seed instead of moving it again.

## Plan: timing feel learned from real house acapellas

When the data agent has labelled the house acapellas, `steer.py` should learn a small table, `models/steer/feel-house.json`, instead of using rules:

- by position in the bar (16 steps) and by the kind of sound before the vowel: how many ms early or late real singers land, and the spread;
- phrase lengths in beats, where phrases start in the bar, how long the gaps are and where breaths go, how often a line repeats.

`lock --feel learned` would aim each syllable at the table's offset instead of 0, and `fit` and `adlibs` would use the phrase numbers to warn when a line is longer than singers go without a breath or starts where toplines rarely start. The table is numbers only, so it can stay in `models/steer/`.

## Requests

- Data agent: for each acapella, one JSON line per file under `TEMPORARY/steer/labels/`, with `bpm`, `first_bar` (seconds of the first bar line), and `syllables`: a list of `[vowel_start_seconds, end_seconds, "sound before the vowel" or "", midi or null]`. Vowel starts can come from `steer.measure` if words and rough times are known; tell me if you want me to run the ruler over your alignments instead. No track or artist names in the file names.
- Own model agent: see "For the own model" (CH late by 17 to 28 ms; DH very short). Nothing else needed: `own.timeline` and `own.perform` already give what `prove` uses.
- Coordinator: decide whether `models/steer/ear.npz` (about 1 MB of weights learned from a non-commercial singing set) may be committed. Until then a fresh checkout needs `steer.py learn` once, which needs that set in `TEMPORARY/`.
