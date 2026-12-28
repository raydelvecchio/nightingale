# Steering sung vocals (`tools/steer.py`)

Running notes. A fresh agent can continue from this file alone. Last update: 2026-12-28 05:31.

## Ask in words, get a sung line (`steer.py say`)

    nice -n 10 .venv/bin/python tools/steer.py say "my booty shake from the left to the right" --who "a latina woman" --bpm 128 --key "A minor" --sing
    steer.py say "WORDS" [--who "a low husky man"] [--song SONG [--bar N] | --bpm N --key "A minor"] [--bars 2] [--feel chant|sung] [--seed N] [--takes 3] [--once] [--rules] [--sing] [--out NAME]
    steer.py cast "a woman belting, bright"      only the casting ("a latina woman, no accent" leaves the accent by rule out)
    steer.py study                               count the habits of the listener's records again (numbers only); `say` does this by itself when the labels have grown

What it does, in order:

1. **Casting.** It asks the own model, as a command, which singers the checkpoint in use has learned, with each one's card: sex, range, usual pitch (remembered in `models/steer/cast.json` until the checkpoints change, so a newly pinned checkpoint is picked up by itself). Only singers recorded in a studio for research are cast (names like `EN-Alto-1`, `ES-Soprano-1`, `NUS-...`, `VS-...`). A voice heard on the listener's records (`H-...`, `WET-...`) is its singer's own and is never chosen by a description; invented voices (`~`, `T-`) are not chosen either. Words of the description are turned into a singer and settings:
   - woman or man picks among the singers of that sex;
   - Spanish or Latina (and Italian, German, French, Korean ...) picks a singer of that language when the checkpoint has one. For Spanish, where the model in use can make the accent by rule (the training agent's `accent=spanish:0.6`: the English words said through the sounds of the Spanish singers' own singing, five vowels, a tapped r, th as t), it is switched on and the line says `a Spanish accent made by rule ... not learned from Spanish speakers singing English`; `no accent` in the description leaves it out and prints `no Spanish accent (asked): this is a Spanish singer's voice singing English`. Other languages have no rule and print `no Italian accent yet: this is an Italian singer's voice singing English`. `english` asks for a singer recorded singing English;
   - low, deep, high, soprano, bass ... go by the cards over every language: the lowest or highest usual pitch, and among the singers within three semitones of that edge one who was recorded singing English words. For a low voice the notes are also written under where that singer usually sings (measured: words 100, 89, 100%). For a high voice the notes are written where she usually sings and not higher, and `bright` is held at tension 0.5: written higher, or pressed, the words were lost (see "High voices" below). When the singer chosen is not an English-language one, a line says whose voice it is;
   - with nothing said about language or height, the studio singers recorded in English come first;
   - soft, breathy, belting, husky, bright, warm, falsetto, vibrato, straight, lively, calm, young become `breath`, `tension`, `energy`, `tech`, `vibrato`, `life`, `size` (tension and energy are held at 1.5: past that the words are lost);
   - London, American, Caribbean ... ask for an accent. No accent is learned from people yet: the output says so. If the model has begun to hear an accent in its lessons, the output says that nobody has measured it.

   It prints three lists: honoured, approximated (and by what), and `! cannot yet`. Nothing is swapped silently. With the checkpoint in use until the morning of 28 Dec (step 17,000: two English altos and one English tenor) "latina" printed `! cannot yet ... Nothing Spanish is in this voice` and "a deep man" was the one tenor written low. On a save that knows the 52 studio singers (26 women, 26 men): "a latina woman" gives the Spanish soprano, "a deep man" a man who usually sings around 168 Hz (the lowest who was recorded singing English), "a high, bright woman" a woman who usually sings around 369 Hz (the very highest, a Korean soprano at 422 Hz, was not recorded singing English).
2. **The line writer.** Words become syllables with stress (`tools/phones.py` and the dictionary's stress marks; words like the, to, my count as weak). 700 rhythms are drawn on the 16th grid (up to two beats of pick-up before the bar, the last syllable held, two 16ths left to breathe). Three rules protect the words and are never traded:
   - a rhythm is thrown out when a syllable would be shorter than its sounds can be sung (consonant lengths and the late CH come from `steer.py prove`);
   - a 16th goes only to a light syllable: weak, ending on its vowel, and not running into two consonants (at 128 BPM a 16th is 117 ms; the training agent measured 23% of words on dense sixteenths and 46% on light ones). A stressed syllable gets an 8th or more;
   - a weak syllable that is only a 16th long repeats the note before it.

   The rest are ranked by a stated score out of 100: 35% stress (stressed syllables on a beat, or pushed ahead of one and held across it; weak ones between the beats and short), 25% singable (every syllable long enough for its own end sounds and the next one's start), 15% shape (held end, breath, first stress on the bar, words kept together), 25% tune.

   Tunes come in five shapes. The candidates `line`, `line2`, `line3` each have a different one, and a different rhythm when one scores within 6 points of the best:
   - **chant**: one note, stressed syllables lifted a third or more;
   - **step**: moves by step and leans on the home chord;
   - **fall**: starts high and comes down under the home note; its answer comes home;
   - **arch**: rises to a peak past the middle and comes back;
   - **walk** (only once the records are studied): every move from one note to the next is drawn from the records' own counts of how far their singers move, and stressed syllables are pulled to the scale steps the records use most. Counts only: no line of any record is in it.

   A tune that is meant to move and stays within two semitones is thrown out. With `--song`, long notes are pulled to the chord the song plays there. The line sits in the middle of the singer's range, on the key note or, when that sits badly, the fifth. No note is written above A4 (440 Hz) for a singer who has five semitones of room under it: above it this model loses the words. The answer is the same line with its ending brought home. `--feel` is chosen from how many syllables a bar holds when not given.

   **What the listener's records change** (when `models/steer/lines.json` exists; `--rules` switches it off): half of the stress part becomes how often the singers on those records start a stressed or a weak syllable on that part of the beat; spacings of an 8th or more are drawn the way they space syllables; tunes are also rated on the scale steps and the moves between notes they use; and the walk shape exists. What the records may not do: shorten a syllable (their 16th spacings are not taken, and no rhythm less singable than the best one by rule is kept) or break the three rules above.
3. **The score** goes to `songs/NAME.txt` (not committed; `--out` names another place) with a `voice who ...` line and one sound per candidate (`line`, `line2`, `line3`). With `--song` the song's swing and groove are applied.
4. **`--sing`** has the own model sing every candidate, runs `check` (vowel starts against the beat, notes in cents, words heard), prints one `result` line per take and ends with `could not honour: ...`. Words heard is the share of the written words that speech-to-text gives back in order; when it reads under 80% each line of the take is heard by itself before the number is believed (see "The words number" below). A vowel more than 20 ms off or a note more than 30 cents off gets a `!` line; `steer.py lock songs/NAME.txt` then moves the late syllables. A `best` line names the take to play: takes under 70% of the words are left out, the others are ranked by words 50%, notes within 30 cents 30%, timing 20%; when none keeps 70% of the words it says so in a `!` line.

### What the listener's records taught the writer (`steer.py study`)

`study` reads the data agent's labels of the sung parts of the listener's own tracks (`TEMPORARY/steer/labels/library.jsonl`), from the first line every time, so it is safe to run again as the file grows. It prints what it counted and how many clips each count rests on, writes the counts to `models/steer/lines.json` (numbers only: no word, no line and no melody of a record leaves `TEMPORARY/`) and appends one `[steering]` line to the log. `say` reads the table at every call and runs the study again by itself once the label file has grown by a tenth (or 20 clips), so the newest table is always in use: at 03:08 it did so in the middle of a `say`, going from 241 to 344 clips. If the study cannot read a changed file, `say` prints a `!` line and uses the last table.

How sure a clip is decides what it may shape:

- `match` under 2 (the data agent's number for "these sounds belong to these words", on every line since 03:33): the clip is not studied. At 05:16 that left out 57 of 805.
- `sure` (how sure the aligner was of this clip): the clip counts half to double, against the middle clip of the file.
- `key_sure`: a clip's notes against its key count by it (0 to 1).
- `labels_ok` false (the aligner had not passed its own test): the clip counts half. Tonight that is every clip, so it changes nothing yet; clips labelled again by an aligner that passed will count double by themselves.
- `tempo_sure` low: nothing that needs the grid.
- Where in the beat syllables start also needs the clip's own syllables to sit clearly on a 16th grid (so clearly that chance would do it 1 time in 20), and each such clip's own lean is taken out before its syllables are put on the grid. This test is the study's own. By the labels only about a quarter of the clips with a sure tempo pass it; in the others the starts are spread almost evenly between the 16ths, which would only pull the counts toward chance (with every sure-tempo clip counted, 33% of syllables fell on the 16ths; with the clear ones, 20%).
- `bar_sure` low: nothing on where in the bar.

The run of 02:33 (241 clips, about 27 minutes of singing). The label file grows all night and every run prints its own numbers:

| what is counted | which clips | rests on | what it says | used by the writer |
| --- | --- | --- | --- | --- |
| where in the beat a syllable starts | sure tempo and clearly on a grid | 49 clips, 1,125 syllables | on the beat 42%, on the 8th between 38%, on the 16ths 20% (chance: 25, 25, 50); stressed syllables on the beat 51%, weak ones 31% | yes: half of the stress score |
| where in the bar | those, with a sure bar line | 45 clips, 1,054 syllables | beats 1 to 4 take 22, 24, 29, 26%: no beat is favoured | no: there is nothing to take |
| where in the bar a phrase starts | the same | 81 phrases | printed from 100 phrases on | no |
| spacing from one syllable to the next | sure tempo | 182 clips, 2,791 pairs | an 8th 35%, a 16th 28%, three 16ths 14%, a beat 13%; a 16th follows stressed and weak syllables alike (28%) | from an 8th up: half of how spacings are drawn. Their 16ths are not taken |
| how long a syllable sounds | all | 241 clips | 71% of the space to the next one, in the middle case | no: the own model holds a syllable until the next |
| moves from note to note | all | 3,639 moves | same note 30%, a semitone or a tone 47%, a third 15%, wider 8% | yes: tune rating and the walk shape |
| scale steps against each track's key | all, with the key the data agent found | 4,221 notes | minor keys, semitones above the key note: +0 17%, +3 14%, +5 12%, +10 12%, +7 11%; major keys: +0 13%, +2 13%, +4 12%, +7 12%, +5 11% | yes: tune rating, and where the walk shape puts stressed syllables |
| phrases | all | 420 phrases | 7 syllables over 5 beats in the middle case; they end lower than they start 36%, higher 32%, level 32% | no: it agrees with offering several shapes, none is the rule |
| repeats and answers | all | 28 repeated lines | the next phrase has the same words 4%, half of them 11%, new words 85%; a repeated line keeps its notes 21% of the time | from 30 repeated lines on: whether the answer repeats the notes exactly or varies them. Each track gives one stretch so far, so a hook coming back later cannot be seen |
| how far from the grid vowels open | clearly on a grid | 49 clips | 12 ms behind the 16th in the middle clip; 1 to 23 ms behind in the middle half of the clips | no: see below |

The run of 03:15 (344 clips, about 39 minutes) says the same with more behind it: 62 clips sit clearly on a grid (1,445 syllables): on the beat 42%, the 8th 35%, the 16ths 23%; stressed syllables on the beat 48%, weak ones 33%. Two counts crossed their thresholds:

- Where in the bar a phrase starts (101 phrases with a sure bar line): on beat 1 35%, on beat 2, 3 or 4 35%, on an 8th between 25%, on a 16th 6% (chance: 6, 19, 25, 50). That agrees with the writer's rule that a line starts on the bar or on a beat. It is printed, not wired in yet.
- Repeats (50 repeated lines): a repeated line keeps its notes 18% of the time. The writer reads this count: the answer stays a varied repeat, and would become an exact repeat if the records kept their notes more than half of the time.

The lean from the grid was 6 ms behind in the middle clip, from 10 ms ahead to 20 ms behind in the middle half: still no one feel.

The run of 05:16 (805 lines in the file, 733 clips studied, about 84 minutes; the first with the three weights above). Tempo sure in 520 clips (8,441 pairs for spacing); 139 clearly on a grid (3,415 syllables); bar line also sure in 117 (2,855 syllables); 13,366 notes, 11,563 moves; labels that passed the aligner's test: 0. With surer clips counting more the pattern is clearer: stressed syllables on the beat 55% (49% unweighed at 04:41), weak ones 26% (30%); on the beat 43%, the 8th 35%, the 16ths 22%. Of 215 phrases with a sure bar line 34% start on beat 1, 20% on beat 2, 3 or 4, 35% on an 8th, 11% on a 16th. New, from the data agent's `repeats` (the earlier clip of the same track with the same words): a line that comes back later in its track comes back on the same notes 41% of the time (69 such lines); a line repeated at once keeps its notes 27% of the time (70 lines). Both are printed; the writer reads only the second, and its answer stays a varied repeat. The three lines written for the listener's sentence are note for note the same with this table as with the one before.

The run of 04:41 (652 clips, about 74 minutes; the table the morning's examples were written with): 462 with a sure tempo, 111 clearly on a grid (2,628 syllables), bar line also sure in 101; on the beat 41%, the 8th 35%, the 16ths 24%; stressed on the beat 49%, weak ones 30%.

The run of 04:08 (560 clips, about 64 minutes; it ran by itself inside a `say`). Tempo sure in 403 clips (6,332 pairs of syllables for spacing); 106 sit clearly on a grid (2,524 syllables); bar line also sure in 96 (2,298 syllables); 10,113 notes and 8,727 moves; labels that passed the aligner's test: still 0 clips. The counts hold: on the beat 41%, the 8th 35%, the 16ths 24%; stressed syllables on the beat 49%, weak ones 29%; beats 1 to 4 take 23, 26, 27, 24%; moves same note 28%, a step 48%, a third 15%, wider 9%; minor keys +0 17%, +3 15%, +5 12%, +7 10%, +10 10%. Of 174 phrases with a sure bar line 29% start on beat 1, 26% on beat 2, 3 or 4, 36% on an 8th between, 9% on a 16th (chance: 6, 19, 25, 50): the 8th has grown from 25% with more clips, so "a line starts on the bar or on a beat" is the records' habit only a little over half of the time. 77 repeated lines keep their notes 16% of the time. Lean 7 ms behind in the middle clip, 7 ms ahead to 23 ms behind in the middle half: still no one feel.

Two checks on the labels themselves (numbers only, nothing kept):

- The timing ruler of this file, which passed its test on hand-marked singers, was run over 29 clips with a sure tempo (343 of 559 syllables clear enough to time). It hears a vowel 9 ms before the label on average, with a spread of 27 ms; 64% within 20 ms. Against the 16th grid ruler and labels agree: vowels lean 8 ms (ruler) or 11 ms (labels) late with a spread of about 30 ms, where knowing nothing would give 34 ms.
- So no timing feel is taken from the records. The lean is smaller than the labels' own error, the clips do not agree on it, and it is no bigger than the own model's mean miss of 10 ms. `lock --feel learned` refuses and says why; `lock --feel late=10` remains for a feel chosen by hand. It switches on by itself when most labels have passed the aligner's test and the middle half of the clips agree within 20 ms.

A caveat on the beat table: even in the clear clips the labels blur some starts onto the neighbouring 16th, so the true share of syllables on the 16ths is probably under the 20% counted. The writer uses the table as an order of preference (the beat, then the 8th, then the 16ths; stressed syllables on the beat more than weak ones), not as a mix to reproduce.

### The morning's examples (28 Dec, 04:41 to 05:13; the pin of 04:22: acoustic step 30,000, performance step 30,000, depth 1, guidance 2)

Made with `say ... --takes 3 --sing` after `study` was run again (652 clips). Each is the best of three written lines, each sung once, by the stated rule (under 70% of the words left out; then words 50%, notes within 30 cents 30%, timing 20%). No take fell under 70%. Every file is the line and its answer, 4 bars, starting one bar before the line. Nobody has listened: these are measurements, not a judgement of how they sound.

| file in `sounds/` | who sings | asked | tempo, key | measured |
| --- | --- | --- | --- | --- |
| `say_latina/line2-v1-1.wav` | the Spanish soprano (a studio singer recorded in Spanish), with the Spanish accent made by rule at 0.6 | "a latina woman": my booty shake from the left to the right | 128 BPM, A minor | words 94% ("body" heard for "booty" the second time), 18 of 20 notes within 30 cents, vowels 3 ms ahead of the beat on average, mean miss 9 ms, 17 of 20 timed. The other two: 100% and 14 of 20; 83% and 9 of 20 |
| `say_latina_no_accent/line2-v1-1.wav` | the same singer and the same written line, no accent | "a latina woman, no accent": the same sentence | 128 BPM, A minor | words 100%, 18 of 20 notes, vowels 3 ms behind, mean miss 8 ms, 20 of 20 timed |
| `say_deep_man/line2-v1-1.wav` | the lowest man recorded singing English (usually 168 Hz), written under his usual pitch, sung around 150 Hz | "a deep man": the same sentence | 128 BPM, A minor | words 100%, 14 of 20 notes, vowels 1 ms ahead, mean miss 6 ms, 20 of 20 timed. All three takes kept 100% of the words |
| `say_high_woman/line-v1-1.wav` | the highest woman recorded singing English (usually 369 Hz), at her usual pitch, brightness held at 0.5 | "a high, bright woman": turn it up and let the night take over | 124 BPM, F minor | words 100%, 17 of 20 notes (one, "night", a tone flat), vowels on the beat on average, mean miss 7 ms, 17 of 20 timed |
| `say_low_woman/line2-v1-1.wav` | the second English alto (usually 281 Hz; the lowest woman recorded singing English), written under her usual pitch, sung around 232 Hz, with more air and a softer press | "a low, husky woman": we don't stop till the morning light | 122 BPM, D minor | words 100%, 13 of 16 notes, vowels 4 ms behind, mean miss 7 ms, 16 of 16 timed. Husky is approximated: the model has no rasp |
| `say_soft_man/line-v1-1.wav` (the weakest: an extra) | the English tenor, soft and breathy | "a soft, breathy man": we don't stop till the morning light | 122 BPM, D minor | words 93%, 9 of 16 notes (the weak one: "till" a minor third flat the second time), vowels 2 ms ahead, mean miss 7 ms, 14 of 16 timed |

| `say_latino_man_lock/line-v1-1.wav` (an extra, at another tempo, pulled onto the grid with `lock`) | the Spanish bass, with the Spanish accent made by rule at 0.6 | "a latino man": give me love give me fire | 100 BPM, E minor | as first sung (`say_latino_man/line-v1-1.wav`): words 100%, 13 of 14 notes, but vowels 16 ms late on average, mean miss 30 ms (one syllable 133 ms late). After `steer.py lock songs/say_latino_man.txt --sound line --rounds 3`: words 96%, 13 of 14 notes, vowels 1 ms behind, mean miss 11 ms, worst 34 ms, 11 of 14 timed |

`sounds/say_click/` holds each of these with a click on every beat, to hear where the grid is. The scores are `songs/say_*.txt`.

`lock` on the new pin, from that last row: mean miss 30, 12, 25, 11 ms over rounds 0 to 3. The even rounds fall back because the same syllable ("me") comes out 120 to 130 ms late on some renders and on time on others: the model's own take-to-take variation, which moving a start cannot cure. `lock` keeps the best round.

What the seven show: the description changes the singer (six different real singers), the height of the line (150 Hz to 370 Hz) and the tone; the tempo and key are the ones asked for; the vowels miss the grid by 6 to 9 ms on average. What they do not show: an accent learned from people (the Spanish one is made by rule), and steady pitch on the soft tenor (9, 6 and 9 of 16 notes on his three takes; holding notes dead centre with `tune=1` did not change it: 9 of 16).

### High voices, and the words number (28 Dec, 03:24 to 03:50)

Dry runs on a newer save named for the run only (acoustic step 25,000 with pitch step 30,000; the pinned pair was not touched; one take per written line, each line sung with its answer).

| asked | singer | notes written | words | notes within 30 cents | mean miss |
| --- | --- | --- | --- | --- | --- |
| a latina woman, 128 BPM, A minor | Spanish soprano, no accent | D4 to G4 | 100, 100, 100% | 16, 18, 12 of 20 | 8, 10, 11 ms |
| a latina woman, same line | Spanish soprano, accent by rule at 0.6 | B3 to G4 | 100, 89, 89% ("shakes" for "shake") | 14, 19, 12 of 20 | 20, 10, 13 ms |
| a deep man, same line | lowest man recorded in English, at his usual pitch | D3 to G3 | 100, 89, 100% | 15, 14, 10 of 20 | 10, 7, 10 ms |
| a deep man, same line | the same, under his usual pitch | B2 to E3 | 100, 89, 100% | 13, 13, 10 of 20 | 8, 7, 11 ms |
| a high, bright woman, 124 BPM, F minor | Korean soprano (422 Hz), tension 1, over her usual pitch | G#4 to C#5 | 0, 71, 0% | 13, 10, 10 of 20 | 14, 21, 21 ms |
| a high woman, same line | the same, no brightness | G#4 to C#5 | 89, 67% | 14, 10 of 20 | 14, 28 ms |
| a high, bright woman | highest woman recorded in English (369 Hz), tension 1, over her usual pitch | G4 to A#4 | 57, 89, 30% | 16, 15, 11 of 20 | 23, 22, 22 ms |
| a high, bright woman | the same, at her usual pitch, tension 0.5, one tune reaching A#4 | D#4 to A#4 | 100, 100, 0% | 15, 16, 13 of 20 | 22, 6, 6 ms |
| a high, bright woman | the same, nothing written over A4 | D#4 to G#4 | 100, 89, 100% | 16, 14, 15 of 20 | 22, 14, 10 ms |
| a soft, breathy man, 122 BPM, D minor | English tenor | A3 to G4 | 93, 83, 100% | 8, 8, 10 of 16 | 7, 18, 14 ms |

What was taken from it: a deep voice can be written under its usual pitch; a high voice is written at its usual pitch, with nothing over A4 and brightness held at 0.5. Of 9 takes that held notes above A4, 7 kept under 72% of their words; the 5 takes kept at G#4 or under kept 89 to 100%. One line and two singers: enough to set a guard, not a law.

**The words number.** Two faults in the count were found and mended here. (1) Speech-to-text often leaves out a line that repeats the one before, so a take whose two halves are each understood read 67%: now, when the first pass reads under 80%, each line is heard by itself. (2) The quick matcher paired a good line with the wrong copy when one of two repeats had a wrong word, and counted half: the share is now twice the longest run of words in common, in order, over the words of both. The soft, breathy man above read 67, 67, 67% before and 93, 83, 100% after. **The words numbers of the two comparisons below were made with the old count**: both sides were counted the same way, but a take that read 50 or 67% there may have been understood, so the gap (80% against 91%) is less sure than it looked. Notes and timing are not touched by this.

### Rules against learned, repeated with the mended words count (28 Dec, 04:08 to 04:41)

The same ten lines and three descriptions, two take seeds a side, 320 syllables a side; records table from 560 clips. The pin moved in the middle of the run (04:22): lines 1 to 6 were sung by the old pair (step 17,000), lines 7 to 10 by the new pin (step 30,000, depth 1); both sides of every line by the same model.

| | by rule (`--rules`) | with the records |
| --- | --- | --- |
| words heard | 94% (18 of 20 takes at 80% or more) | 96% (18 of 20) |
| notes within 30 cents | 231 of 320 (72%) | 236 of 320 (74%) |
| vowels against the grid | +0.4 ms on average, mean miss 10.4 ms, 279 timed | +3.1 ms, mean miss 13.6 ms, 274 timed |
| closeness to the records' habits | 0.71 | 0.85 |
| syllables on a beat or 8th; stressed ones on a beat | 61%; 66% | 99%; 95% |
| old pair, lines 1 to 6 | words 96%, 138 of 200 notes | words 99%, 141 of 200 |
| new pin, lines 7 to 10 | words 92%, 93 of 120 notes | words 90%, 95 of 120 |

**What this changes.** The gap in words reported at 03:12 (80% against 91%) was mostly the faulty count. With the count mended the records' wiring neither gains nor loses words or notes (the differences are inside the noise between two takes of one score), and its vowels miss by 3 ms more in this run (1 ms less in the run before). What it does change is where the rhythm sits: on the places the records' singers use for stressed and weak syllables. It stays the default on that ground only; nobody has heard whether that sounds more like a record.

### Rules against learned, the earlier run with the old words count (28 Dec, 02:36 to 03:08; own model at acoustic step 17,000)

The same ten lines and three descriptions as the first proof. Each side writes its best line; the line and its answer are sung twice, with two take seeds: 320 syllables a side. Records table from 241 clips. The same numbers are in `research/voice/LOG.md`.

| | by rule (`--rules`) | with the records | the records themselves |
| --- | --- | --- | --- |
| words heard | 80% (11 of 20 takes at 80% or more) | 91% (16 of 20) | |
| notes within 30 cents | 235 of 320 (73%) | 246 of 320 (77%) | |
| vowel starts | +1 ms from the beat, mean miss 11 ms, 279 of 320 timed | +2 ms, mean miss 10 ms, 283 of 320 timed | |
| syllables on a beat or the 8th between | 59% | 100% | 80% |
| stressed syllables on a beat | 66% | 95% | 51% |
| syllables a 16th long | none | none | 28% of spacings |
| tune of the first candidate | chant 3, step 7 | chant 3, walk 4, step 2, arch 1 | |

By description, words per line and notes within 30 cents. Soft breathy woman (4 lines): by rule 75, 58, 83, 83% and 105 of 140; with the records 100, 100, 100, 83% and 104 of 140. Low husky man (3 lines): 88, 100, 94% and 57 of 88; 62, 100, 100% and 61 of 88. Belting bright woman (3 lines, on the house starter): 67, 50, 100% and 73 of 92; 63, 100, 100% and 81 of 92. By tune shape on the records' side: walk 93 of 116 notes within 30 cents, chant 93 of 120, step 41 of 56, arch 19 of 28.

How far to trust it: two takes of the same score differ by 2 notes within 30 cents on average (up to 6 of 14) and by 12 to 25% of the words (one take lost every word). Line by line the records' side has more notes within 30 cents on 6 lines and fewer on 1, more words on 5 and fewer on 2. So nothing got worse, the gain in words is likely, and the gain in notes is not proven. What is certain is the rhythm: every syllable of the first candidate now starts on a beat or the 8th between.

The person's own sentence through the command as the morning's examples will run it (`--who "a latina woman" --bpm 128 --key "A minor" --takes 4 --sing`, records table of 344 clips), four tunes on one rhythm (my 1&, BOO 2, ty 2&, SHAKE 3, from 4, the 4&, LEFT 1, to 2, the 2&, RIGHT 3): chant words 100%, 18 of 20 notes within 30 cents, vowels 0 ms with a mean miss of 8 ms; fall 89% ("pretty" for "booty"), 18 of 20, mean miss 7 ms; walk 100%, 14 of 20, mean miss 9 ms; arch 100%, 15 of 20, mean miss 7 ms. In all four the second "boo" opens 23 to 27 ms late: `steer.py lock` is for that.

How it got here. The first wiring failed the test, and what survived was kept:

- First wiring (02:23; table of 171 clips with every sure-tempo clip counted; the records as 15% of the score and their spacing mixed in with its 16ths; one take a side): words 80% against 87% by rule, 105 against 122 of 160 notes within 30 cents, 2 syllables a 16th long, 3 tunes flat on one note. One take a side cannot tell two sides apart (the same score sung four times gave 7 to 13 of 14 notes within 30 cents), but the shorter syllables and the flat tunes were real.
- Kept from the rules: the three rules above, the floor on singable, no 16th spacings.
- Taken from the records: where stressed and weak syllables start in the beat. The rules had made a weak syllable on a beat almost forbidden and counted a stressed one pushed a 16th ahead of the beat nearly as good as on it; the records put weak syllables on a beat 31% of the time and stressed ones on a 16th only 15% of the time. Also taken: spacing from an 8th up, and scale steps and moves for the tunes.
- What a note's accuracy depends on, per syllable over all 960 notes of both comparisons: not on length between an 8th and a beat (71, 69, 72% within 30 cents; 87% from a beat and a half up); not on moving (a repeated note 73%, a step 80%, a third or fourth 76%); not on where in the beat it starts (70 to 78%). The weakest is the first note after a silence (62%, 22 cents off in the middle case): one for the own-model agent. Only 4 syllables a 16th long were sung (2 within 30 cents), so "a weak 16th on a repeated note lands" is not proven: the writer simply no longer writes 16ths unless nothing else fits.

### First proof (28 Dec, 01:30 to 01:46; the first writer, by rule, with 16ths; own model at acoustic step 17,000)

Ten new house lines by three descriptions, one take each, each sung twice (line and answer): 160 syllables.

| description | singer chosen | words heard per line | notes (cents off, middle case) | vowel starts | sung at |
| --- | --- | --- | --- | --- | --- |
| a latina woman, soft and breathy (4 lines, 128 BPM A minor) | first English alto | 78, 67, 80, 67% | 13 to 24; 50 of 70 within 30 | mean miss 9 to 11 ms; 63 of 70 timed | 331 to 389 Hz |
| a low husky man (3 lines, 126 BPM F minor) | English tenor | 77, 100, 100% | 9 to 21; 30 of 44 within 30 | mean miss 4 to 9 ms; 35 of 44 timed | 295 to 309 Hz, under his usual 328 |
| a woman belting, bright (3 lines, on the house starter, 130 BPM, swing 53) | first English alto | 67, 100, 100% | 8 to 12; 36 of 46 within 30 | mean miss 8 to 21 ms; 40 of 46 timed | 336 to 362 Hz |

All together: words 83% on average (5 of 10 lines at 80% or more), 116 of 160 notes within 30 cents, vowels -1 ms from the beat on average with a mean miss of 10 ms, 138 of 160 timed, every line written inside its singer's range, sex as asked every time.

What the proofs do and do not show: that the chosen singer is the sex asked for comes from that real singer's own recordings (their card), and the take's pitch only shows the line was written where that singer sings. Nobody has heard these takes.

Found on the way, and built in: with `tension` over 1.5 no word is understood (0, 0 and 31% on three lines, against 67, 100, 100% at 1.5), so tension and energy are held at 1.5 and the output says so. The model's built-in `belt` voice (second English alto, same settings) gave 0% on the one line tried: for the own-model agent. Soft and breathy cost words.

### Not done, or weak

- No accent is learned from people. "Latina" gives a Spanish singer's voice and, where the model in use can, a Spanish accent made by rule (said as such in the output); with a checkpoint that does not know her the output says `! cannot yet`. Whether the rule sounds like a Latina singer to a person is not known: nobody has listened. Whether a singer recorded in another language, or on vowels only, says English words well on this model is measured only by the `words` number of each take.
- What is learned rests on little: 49 clips for where in the beat (241 in the file at the time), and every label comes from an aligner that had not passed its own test. Read the `rests on` line of each `study` run before trusting a table.
- The first candidate is squarer than the records: it takes the most usual place for every syllable (100% on a beat or 8th, against their 80%). The second and third candidates differ; nothing aims at the records' own mix yet.
- Not learned: timing feel (see above), rests inside a line. Counted but not wired in: where in the bar a phrase starts, how much of its space a syllable fills, and whether a line that comes back later in a track keeps its notes (41% of 69 lines).
- The ranking is a stated score and nobody has listened: it cannot tell which candidate a person prefers.
- Tunes have no melisma (one note per syllable) and one answer shape.
- Words the dictionary does not know (Spanish words, slang) stop the command with a request to spell their sounds in braces, one syllable per pair. The rhythm line prints a long word in pieces that do not always match its syllables ("E ve ry body"); the singing uses the dictionary's sounds, not that spelling.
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
    lock SCORE [--engine own|neural] [--tol 10] [--feel late=12|early=8|human=15|learned] [--sound S] [--voice V] [--rounds 4]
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
- No timing feel is taken from the listener's records, and `lock --feel learned` refuses: see "What the listener's records taught the writer" at the top.
- `models/steer/ear.npz` is not committed; a fresh checkout needs `steer.py learn` (one minute, needs the singing set in `TEMPORARY/`).

## Next steps

1. Each time a better aligner has labelled the clips again: run `steer.py study` (or let `say` do it) and read its `rests on` and `feel` lines. When 200 clips or more sit clearly on a grid, sing the ten-line comparison again (`--rules` against the default, two take seeds each) and log it.
2. Re-run `steer.py prove own --takes 2` at each new own-model checkpoint and update "For the own model".
3. Wire in where phrases start in the bar (`start16` in the table; 215 phrases at 05:16: an 8th between beats is as usual a start as beat 1) as part of the shape score, then sing the comparison again. And aim the first candidate at the records' mix of places instead of the most usual place for every syllable.
4. `from`: fix the bar line on half-time tracks (use the kick and snare pattern, not only chord changes) and test on tracks from outside.
5. Let `lock` re-sing a single stubborn syllable with another seed instead of moving it again.

## Timing feel from the listener's records: measured, not used

The plan was a table of how many ms early or late real singers land, by place in the bar and by the sound before the vowel, for `lock --feel learned`. Measured on 28 Dec (see the top of this file): by labels and by the timing ruler alike, vowels lean about 10 ms late with a spread of 30 ms, each clip leans its own way, and the labels are themselves 27 ms loose against the ruler. That is too little to copy. `study` keeps counting it (`feel` in `models/steer/lines.json`) and `lock --feel learned` uses it as soon as most labels have passed the aligner's test and the clips agree within 20 ms.

## Requests

- Data agent: everything asked for has arrived and is in use (thank you): `sure`, `match` and `key_sure` on every label line since 03:33 (the study weighs by them from 05:16) and `repeats` since 04:26 (counted, see the 05:16 run). Nothing open.
- Own model agent: see "For the own model" (CH late by 17 to 28 ms; DH very short). New on 28 Dec, over 960 sung notes: the first note after a silence is the least accurate (62% within 30 cents, against 73 to 80% for the others), and the same score sung with another take seed moves by 2 notes in 14 on average and up to 6; the built-in `belt` voice gave 0% words on one line. Nothing else needed: `own.timeline` and `own.perform` already give what `prove` uses.
- Coordinator: decide whether `models/steer/ear.npz` (about 1 MB of weights learned from a non-commercial singing set) may be committed. Until then a fresh checkout needs `steer.py learn` once, which needs that set in `TEMPORARY/`.
