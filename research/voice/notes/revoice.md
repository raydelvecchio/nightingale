# Route A: a steered performance, re-recorded in another voice

Running notes of the [revoice] / [bind] agent, 28 December. Log lines with the same tags are in `../LOG.md`.

The idea, in the listener's words: one model steers pitch, tone, intonation and cadence; a second one, already vetted, re-records that take in any voice. Stage one is a singing engine performing a score on the grid. Stage two is `tools/skin.py`: Seed-VC re-records the take in the voice of a short reference recording.

Where it ended: the chain is bound into the song format as a guide vocal. `./nightingale sing "WORDS"` writes a line into the current song, the neural singer (DiffSinger voices, rated 4) sings it, and `as=SINGER` on the line re-records it as one of four real trained singers (rated 4 and 5 on one evening). Every claim below is a measure unless it says he rated it.

## 1. The recipe he rated 5, exactly

    models/skin/.venv/bin/python tools/skin.py render sounds/grid/hook-v1-1.wav OUT.wav --voice singers/f1.wav --method seed-big

- The guide is `scores/grid.txt` sung by the neural singer (`tools/neural.py write scores/grid.txt`).
- `--method seed-big` is Seed-VC through its own sound stage (BigVGAN-v2), 30 steps, guidance 0.7, seed 0, the first 12 s of the reference. Nothing after it: no silencing of rests, no filter.
- The reference is a real singer's SUNG clip (VocalSet, `singers/f1.wav`).
- The method name moved overnight. What the reskinned group called "seed" on 27 December is today's `seed-big`. Today's default `seed` is the pitch-driven sound stage, which he rated 3. Always pass `--method seed-big`.

Rated on 27 December: hook as f1, 5; man as m1, 5; hook as f3, 4 ("pretty good, staticy though"); man as m3, 4.

## 2. Step A: why six takes of the same chain got 2 and 3 the next morning

His ratings of my first six (28 December, morning): British man 2 "eh"; British man with our own model performing 2 "a british robot"; Madrid woman 2 "robotic, choppy"; gospel woman 3 "sounds like a child"; hook as a woman singer 2 "choppy robot"; hook as a Puerto Rican man 2 "sounds like a robot and not puerto rican at all".

What was checked:

| Check | Result |
| --- | --- |
| Today's render of the hook as f1 with `seed-big` against the shelved file he rated 5 | bit-identical (largest sample difference 0) |
| The same with today's default `seed` | another signal altogether (correlation -0.04): the 5 was not that path |
| Today's hook as f3, before my silencing, against the shelved file he rated 4 | bit-identical |
| The page take "The hook - woman singer" (rated 2) against that 4-rated file | same level, correlation 0.999999, the difference is 65 dB under the voice inside the sung span |
| Frames my silencing turned down that held sound within 45 dB of the singing level | 0 on the f3 hook and on the Madrid line; one 10 ms frame at the very end of the British line |
| The men's shelved takes (m1 rated 5, m3 rated 4) against today's renders | the same renders moved by 2 and 10 ms (a timing correction added to `skin.py render` since); picture 0.7 and 2.9 dB apart, same voice 1.00 |

So the silencing cut no note tail, breath or consonant (it only removed rumble under 70 Hz before and after the phrase), no setting differs, and the take he gave 2 in the morning is the audio he gave 4 the evening before. The cause of "choppy" is not in anything I changed. The silencing is removed anyway, so every take is the rated recipe untouched. The two takes he rated 5 are back on the page, unchanged, as a yardstick for the day.

What I can measure in the 4-rated take and in the 5-rated one alike: the breath before the phrase is lost (372 ms, 16 dB down) and consonants come out about 10 dB under the guide's.

What the other five takes had that the rated ones did not: a speech reference or an invented voice as the target (not a sung recording of a real singer), and for one of them our own model as the performer. Those are the two things to avoid.

## 3. First round (the six takes that failed): numbers

50 takes rendered and checked: his sentence and the grid hook, performed by our own model and by the neural singer, into eight targets (invented voices from `tools/cast.py`, a real British reader, real singers f3 and others), by both sound stages.

- Words heard (speech-to-text): neural singer's sentence 100% in 8 of 8 with the default stage, mostly 100% with `seed-big` (89% into two targets: "booty" heard as "body"; 82% into one invented voice). Own model's sentence into women 83 to 89% ("right" heard as "light"). Own model's hook 70 to 80%.
- Likeness to the target (speaker model, 1 = same voice): 0.41 to 0.86. Real British reader 0.86, f3 0.78 to 0.83, one invented voice 0.45 to 0.56.
- Static, located:
  - The pitch-driven stage (`seed`) leaves valleys between harmonics 5 to 14 dB deeper than the guide above 5 kHz (a buzz), and holes (dips of 9 dB or more inside loud frames) in 8 to 20% of frames with three targets, against 0 to 3% for `seed-big`.
  - Invented voices (speech model, 24 kHz) carry hiss: -24 to -30 dB above 8 kHz where real voices have -41 to -49. The take copies it (7 to 25 dB more than the guide). A -14 dB high shelf on the reference brought it to +0.5 dB and raised likeness 0.49 to 0.53.
  - Hoarse or breathy targets add 6 to 13 dB of noise between harmonics up to 5 kHz.
  - 60 steps, guidance 0 or 1, temperature 0.8: no gain. Guidance 0 and temperature 0.8 lower likeness (0.85 to 0.81 and 0.77).
  - Denoising the British reference cut the noise in gaps from +10.4 to +2.9 dB over the guide.
- A control with real singers as the guide (two VocalSet singers on a round) through `seed-big`: holes 0.0 to 1.2%, consonants within 1.3 dB (5.9 dB down into m3), no breaks, likeness 0.89 and 0.91. On men, 6 to 10 dB more noise between harmonics at 2 to 8 kHz with every target.
- My first measure of noise in rests was wrong: it was dominated by rumble and DC under 60 Hz from the sound stage. The measures now high-pass at 70 Hz. I silenced rests on the strength of the wrong measure; see step A.

## 4. Step B: his sentence into real singers' sung recordings

His sentence, performed by the neural singer (azure for the woman's line, tiger for the man's), re-recorded with the rated recipe into eight real singers. Work files only; none is on the page.

Choosing singers who sound unlike each other, by the speaker model (CAM++), against the two proven ones:

- Women least like f1: the Korean soprano 0.30, the Japanese soprano 0.31, the Chinese alto 0.34, the Spanish soprano 0.36 (all GTSinger). Other VocalSet women sit at 0.50 to 0.64.
- Men least like m1: the Chinese tenor 0.25, the Japanese tenor 0.28, the German tenor 0.35, the English tenor 0.40, the Spanish bass 0.42. Other VocalSet men 0.54 to 0.82.

| Guide | Target | Words | Vowels, mean miss | Holes | Consonants against guide | Above 8 kHz against guide | Likeness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| woman | f1 (VocalSet) | 89% ("booty" as "body") | 14 ms | 5.1% | -2.9 dB | -0.7 dB | 0.84 |
| woman | Spanish soprano | not read | 16 ms | 0.6% | +5.8 | +13.6 | 0.78 |
| woman | Korean soprano | 100% | 12 ms | 0.2% | +4.5 | +9.7 | 0.76 |
| woman | English alto 2 | 100% | 12 ms | 0.2% | +6.5 | +15.5 | 0.68 |
| man | m1 (VocalSet) | 100% | 14 ms | 0.9% | +1.2 | -0.1 | 0.77 |
| man | Spanish bass | 100% | 14 ms | 0.0% | +4.6 | +2.2 | 0.78 |
| man | Chinese tenor | 100% | 15 ms | 0.0% | +1.0 | +2.3 | 0.70 |
| man | English tenor | 100% | 14 ms | 0.6% | +1.3 | -0.7 | 0.80 |

The three GTSinger women come out 10 to 15 dB brighter above 8 kHz than the guide: their clips are close and airy, and the take copies that. The men are within 2.3 dB.

Clips that would have to be kept if he likes one of the GTSinger singers: the references are 12 to 14 s of plain-sung phrases joined from each singer's control group (the first song folder under `TEMPORARY/own/data/gts/LANGUAGE/SINGER/Breathy/.../Control_Group/`), written to `sounds/revoice/refs/SINGER.wav` on this computer. `TEMPORARY/` is deleted when training ends, so those reference files (or the control-group clips they were joined from) are what to keep. GTSinger's licence is CC BY-NC-SA 4.0: not for a release.

The four singers the binding offers (`as=f1|f3|m1|m3`) are the VocalSet ones (CC BY 4.0), because their clips are in `singers/` on every computer after setup and they are the ones he rated.

## 5. A second re-voicing engine: YingMusic-SVC

Installed under `models/ying-svc/` (weights 731,683,240 bytes, checksum verified, from the model's public page without an account; code cloned beside it). It is Seed-VC's design trained for singing. It runs through an adapter with the environment of `models/skin/` (no environment of its own was made, which is a departure from the rule for new models; it needs nothing that environment lacks).

Measures only, nothing rated: British reader line likeness 0.83, words 100%, noise in gaps 5.4 dB under Seed-VC's; one invented voice came out cleaner between harmonics (-1.4 and -3.7 dB against the guide where Seed-VC has -6.5 and -8.2), words 100%; the hook as f3: holes 7.8% (Seed-VC 11.5%), consonants -6.0 dB (Seed-VC -10.4), likeness 0.75, words 100%. It loses on words with one target (82%). The pair against Seed-VC on the 5-rated hook was dropped when the binding became the whole job.

## 6. The binding: a sung line in a song

Asked for on 28 December: "expose this new process as a tool we can use in the actual music composition functionality", and "everything that you build should be fast, snappy, and easy to iterate on".

### Shape

    sing hook voice=tiger as=m1 | @0.5 my:E3:0.5 boo/ty:E3/G3:0.5/0.5 shake:G3:1 ... @8.5 my:E3:0.5 ...
    track hook vox lead=1 level=-9
    pattern hook_drop1 hook hook .*255
    section drop1 16 ... hook_drop1

- `sing` is a new statement, not `voice NAME sing=`: `voice` means a recording of a person to `tools/voice.py` and `tools/listen.py`, which refuse or flag a voice without `take=`.
- The text after the `|` is the score format every singing engine reads. Beat 0 is the step where the pattern puts the line. Beats are plain musical beats; the song's swing and groove are applied when the line is sung, so the text stays readable and a change of swing sings the line again by itself.
- It is played by a `vox` track, as a recording is. So level, lead, rev, dly, hp, duck, changes in a section, mute and solo, stems and the MIDI export are the ones a track already has. The renderer needed one word (`sing` loads `build/SONG/vox/NAME.wav` as `voice` does).
- The sung file starts one bar before beat 0, for the breath and the opening consonants; `NAME.lead` tells the renderer to play that bar early.

### What runs

1. `./nightingale sing "WORDS" [--who ..] [--as ..] [--at SECTION | --bar N] [--name NAME] [--level -9]` calls `tools/steer.py line`, which writes the statement, the track and the pattern into the current song (0.3 to 0.5 s), then renders and starts the page at that bar.
2. Every render: the command file compares, without starting Python, each `sing` statement plus the song's tempo, swing and groove with the text kept beside its sung file (`build/SONG/vox/NAME.txt`). Nothing changed, or no `sing` statement: nothing runs.
3. Otherwise `tools/steer.py lines SONG.song build/SONG/vox` writes the changed lines into one hidden score and calls `tools/neural.py write` once (sung once, `tight=0`). The singer's own cache and loading belong to the [fast] agent and are not duplicated here.
4. `as=SINGER`: `tools/skin.py render ... --method seed-big` on the sung file. The result is kept in `build/revoiced/` under a name made from the sung sound, the singer and the settings, so an unchanged line is never re-recorded twice, and a line changed and changed back is found again. From `./nightingale sing`, the line plays in the singer's own voice first and the song is rendered again when the re-recording is ready.

### Timing: one pass or three

His sentence, the neural singer's default (three passes, `tight=1`) against one pass, by the timing ruler of `tools/steer.py` (itself right to 6.5 ms on real singers):

| | woman (azure) | man (tiger) |
| --- | --- | --- |
| three passes | mean miss 13 ms, worst 30 early | mean miss 13 ms, worst 46 late |
| one pass | mean miss 15 ms, worst 60 early ("from") | mean miss 9 ms, worst 43 early |

No gain for three times the wait, so one pass is the default and `tight=1` stays a setting on the line.

### Proof on the house starter (128 bars, 3:56, 130 BPM, swing 53)

Machine load 10 to 23 from other jobs throughout; the render of this song with nothing to sing took 9 to 12 s at that load.

| Step | Woman (azure) | Man (tiger) |
| --- | --- | --- |
| line written into the song | 0.4 s | 0.3 s |
| sung (10 s of singing, singer loaded once) | 13.0 s | 9.8 s |
| render of the whole song | 13.4 s | 10.7 s |
| request to heard | 27.0 s | 21.1 s |
| vowels inside the rendered song | -4 ms on average, mean miss 7 ms, worst 20 early, 20 of 20 timed | -7 ms, mean miss 10 ms, worst 32 early, 19 of 20 |
| words heard | 100% | 100% |

- One word changed in the song text ("right" to "night" in the first phrase), with a second sung line in the song: the changed line was sung again in 12.2 s, the other was played from what was already sung, 19.6 s in all.
- `as=m1` added to the man's line: heard as sung after 14.1 s (nothing was sung again), re-recorded in 33.5 s (9.7 s of singing; the models load each time), heard again 54 s after the first. Inside the song: vowels -7 ms, mean miss 12 ms, worst 57 early (the pickup syllable), 18 of 20 timed, words 100%. A render after that costs nothing extra.
- Tested: track settings (`rev`, `dly`, `hp`, `duck`, `pan`), a sweep in a section (`hook_drop1[rev=0.1>0.5,gain=-3,to=4]`), mute and solo, stems, the mix check, the MIDI export, moving a line to another section, a second line in the same song, the error messages. `./nightingale doctor`: all good.
- Not tested by running: `export` and `snapshot` as whole commands (they write into the music library); their parts were run on their own, and `snapshot` now copies each sung line's file into `voices/`.

### After the fast singer landed (same morning)

The [fast] agent's loaded singer and its cache per phrase reached this path without a change here, because the binding only calls `tools/neural.py write` on one hidden score.

- A line sung afresh: 5.1 to 7.5 s for 10 s of singing (was 9.8 to 13.0 s).
- One word changed in the man's line ("left" to "back"), no `as=`: sung in 6.6 s, 16.5 s with the render.
- The same song rendered with nothing changed: 10.4 s. Python is not started.
- Comparing two versions of a song (`./nightingale ab`): a phrase sung before comes back from the singer's cache (0.9 s for a line), and a re-recording made before from `build/revoiced/` (0 s).

So the render is now the largest part of every wait. Profile of the renderer on this song (236 s of sound, 12 tracks, load 13 on 12 cores): about 9 s for the starter alone and 11 s with a lead vocal, on one thread, nearly all of it in the mastering stage (`tanhf` 46% of samples, then `glue`, `lufs`, `limit`, `truepeak`, `powf`). With `tone=` set it masters up to three times, each time searching the loudness with up to four passes of the limiter; a track with `lead=1` adds one more pass of `glue` and `limit` per round, to measure the band without the voice. Nothing was changed there: it is the sound of every track.

### What it cannot do yet

- The neural voices have few controls: azure takes air, press and throat size; the three others only a little throat size. `--who` says what it honoured and what it could not.
- No accent. A description such as "latina" is reported as not understood.
- A line whose one phrase changes is sung again whole (both phrases). The [fast] agent's cache per phrase will end that.
- The re-recording loads its models for every line (about 10 of the 33 s). A process that stays loaded would cut that.
- A sung line cannot start more than about two beats before its bar.
- `tools/sing.py fetch` (run by `setup.sh`) is what brings `singers/NAME.wav`; `as=` depends on it. The command for it was removed with the old `sing`.

## 7. Commands used

    # stage one, by hand
    NEURAL_THREADS=2 nice -n 10 .venv/bin/python tools/neural.py write songs/revoice_line.txt [tight=0]
    .venv/bin/python tools/steer.py check songs/revoice_line.txt --fast

    # stage two, by hand (the rated recipe)
    models/skin/.venv/bin/python tools/skin.py render GUIDE.wav OUT.wav --voice singers/f1.wav --method seed-big
    models/skin/.venv/bin/python tools/skin.py check GUIDE.wav OUT.wav --voice singers/f1.wav --words "..."

    # the binding
    ./nightingale sing "my booty shake from the left to the right" --who "a woman" --name hook
    ./nightingale sing "my booty shake from the left to the right" --name hook --as m1
    ./nightingale render "one word changed"
    .venv/bin/python tools/steer.py line songs/NAME.song "WORDS" --who "a deep man" --at drop2
    .venv/bin/python tools/steer.py lines songs/NAME.song build/NAME/vox [--draft]
    .venv/bin/python tools/steer.py say "WORDS" --bpm 128 --key "A minor" --sing     (the neural singer is now the default; --engine own for our model)

The measuring scripts (valley depth between harmonics, holes, bursts, consonant level, rest noise above 70 Hz, likeness, bit comparison of two files, vowel timing of a line inside a rendered song) were scratch files and are not in the repository; the measures they made are described above.

## 8. Round 3 (28 Dec, 11:00): "the key is horribly mismatched", "much lower quality than the background track", "cracking"

His ratings: the two yardsticks 5 and 5 again; the first four lines made with the one command, in the house drop, 2 each.

### The key

Two causes, both found by measuring the rated-2 lines, and both now rules of `tools/steer.py`.

1. **The written notes clashed with the track.** The writer chose notes from the key's scale without looking at what the song plays at that bar. The woman's line held 'shake' on F4 over a bass A and 'the' on F4 over a bass E (a semitone above it); the man's held B3 and F3 the same way. `steer.py check` on those lines finds 5 and 7 faults.
2. **Vowels were sung off their notes.** 5 of 20 and 4 of 20 stressed vowels sat more than 50 cents from the written note.

The rules (functions `chords`, `under`, `implied`, `stressof`, `laid`, `sour`, `agree`, `settle`, `clashes`, `keycheck`): the tool reads the bass and chord notes the song plays at every beat of the bars where the line is placed; a stressed or held syllable takes a note of the chord the bass implies; every note is one of the key's five main notes or a note sounding there; no note sits a semitone or a tritone from a sounding bass or chord note. The same rules run as a check on every line at every render that changes a line or the patterns under it, and as a command others call: `.venv/bin/python tools/steer.py check songs/NAME.song [--line NAME] [--fix]` (one `!` for each fault, exit 1 when any, reads only text). A line the tool wrote is rewritten by itself; a hand-edited line gets the `!` and the note that would agree.

He said nothing more about the key after this, so these rules are kept exactly as they are.

### The voice against the band

Measured on 24 released mixes that come with their true stems: the lead voice sits -1.6 dB against the band while it sings (range -6.7 to +0.1), -2.1 dB at 2-8 kHz (-5.4 to +3.2) and -1.6 dB above 8 kHz (-10.8 to +4.3). The neural singer's own top is -31 dB of its level above 8 kHz; released leads measure -17 to -19.

| Take in the house drop | whole | 2-8 kHz | above 8 kHz |
| --- | --- | --- | --- |
| woman, rated 2 | +0.8 | +7.0 | -10.3 |
| man, rated 2 | +2.0 | +5.2 | -10.4 |
| the chanted hook he rated 4 | +0.9 | -0.6 | -12.2 |
| woman after the fix | +1.4 | +3.1 | -9.8 |
| man after the fix | +1.2 | +2.8 | -10.7 |

So the rated-2 voices poked out by 5 to 7 dB where the ear is most sensitive and had no top. What changed: every sung line goes through the booth's `lead` chain with 8 dB of air above 10 kHz and a presence fit (`CHAIN`, `PRES` in steer.py; air 6, 8, 10, 12 measured -26.5, -25, -24.2, -23.1 dB of the voice above 8 kHz), kept per line in `build/chained/`, and the file the song plays is stereo. The renderer prints a `front` line on every render with a voice in front and a `!` beyond four limits (`LEADLOW -4`, `LEADPRES -5.5`, `LEADHARSH 4.5`, `LEADTOP -13.5` in `engine/tt.c`, with the rated takes that set them in a comment). His next ratings said nothing about the mix; they did not say it was fixed either.

### "Cracking"

The man's line re-recorded as m1: no octave jumps, but a tenth of its vowel frames had turned to noise between the harmonics (0.0 dB of valley depth against -5 to -8 elsewhere). The line ran a tone above the top note m1 sings in his clip (C3 to C4). Rule (`asrange`, `asfits`): `as=` is refused when the line goes more than a semitone outside the singer's clip range, the line plays in the singer's own voice and a `!` says so. The ranges are kept in `build/revoiced/ranges.json`, which the gate reads too.

## 9. Round 4 (28 Dec, 12:30): "wtf super robotic", "sounds autotuned", "super super autotuned"

His ratings of the four "in key" takes: 2, 3, 2, 3. Nothing about the key. The cause was two things I had added in round 3 to pull the vowels onto their notes: a default of `expr=0.3` (the singer's own pitch style mostly removed), and lines that sat on one repeated note.

Pitch movement, measured from the sound (standard deviation of pitch inside held notes in cents / share of a note's time within 10 cents of its centre / distance from tempered pitch in cents / middle slide time in ms):

| Take | SD | within 10 cents | off pitch | slide |
| --- | --- | --- | --- | --- |
| autotuned woman (2) | 18.4 | 70% | 0.8 | 10 |
| autotuned woman as f1 (2) | 15.7 | 61% | 7.6 | 8 |
| autotuned man (3) | 12.8 | 79% | 0.7 | 5 |
| the hook as f1 (5) | 31.1 | 35% | 12.3 | 38 |
| the hook as m1 (5) | 42.8 | 24% | 8.4 | 35 |
| triton, his line (4) | 40.7 | 47% | 8.8 | 30 |
| apollo (4) | 39.4 | 31% | 9.5 | 5 |
| azure hook (4) | 39.7 | 54% | 11.2 | 20 |
| tiger hook (4) | 32.3 | 33% | 18.8 | 20 |
| real singer f1 | 40.8 | 33% | 14.7 | 15 |
| real singer m1 | 19.2 | 42% | 20.6 | 45 |
| new woman's line | 43.8 | 36% | 4.1 | 18 |
| new man's line | 27.7 | 30% | 7.4 | 28 |

The share of a note held within 10 cents separates them (61 to 79% for the three he called autotuned, 24 to 54% for everything rated 4 or 5 and for real singers); the SD alone does not (real m1 is 19.2). These numbers went to the gate's owner.

What changed:

1. **The singer's own pitch style is the default again** (expr 1). The flat one is an effect with a name, `feel=robot` / `--feel robot`, never a default.
2. **A hook's contour** (`contour`, `hook` in steer.py): at least three of the key's five main notes, no note more than twice in a row, at most 40% repeated moves, a span of at least 5 semitones, no leap wider than 7, a rise or a fall onto a stressed word, and an answering phrase that ends on another note. The moves are drawn with the shares his own records show (of 20,409 moves between sung notes: 27% repeat, 49% step, 16% third, 9% wider). `feel=chant` says one note is meant.
3. **The vowels, without flattening anything.** The neural singer's `tune` control at 1 centres each written note including the unvoiced end of the syllable, which throws the vowel 2 to 3 semitones sharp in places. On the new woman's line, the singer's own curve per vowel: at tune 1, 8 of 20 vowels beyond 50 cents (worst +289); at 0, 4 beyond 50 (worst -81); at 0.5, 4 beyond 50; at 0.2, all 20 within 30. The hook he rated 5 was sung at tune 1 and has 2 of 11 vowels beyond 50 cents. So the default is `TUNE = 0.2`; after singing, each stressed and held vowel is measured from the sound (the middle of the vowel: 10 to 60% of the syllable's span), and when one is more than 50 cents off the line is sung with none and with all of the tuning, an amount is chosen from the two, and the best of the versions is kept; what stays off is printed with `!`. Singing again with another seed does not cure an off vowel (four performances: the same vowel 194 to 276 cents sharp), so that was removed.

A mistake on the way: my first vowel ruler read 25 to 90% of the syllable's span, which takes in the next syllable's opening consonant and read vowels 120 to 370 cents flat. It produced false warnings and a wrong tuning search until it was moved to 10 to 60%, which matches the singer's own vowel medians within about 30 cents.

The two new takes (woman, man; unrated when this was written): every strong vowel within 35 and 34 cents; `front` +1.2 / +3.1 / -9.6 and +1.2 / +3.3 / -10.2. The woman's line re-recorded as f1 came out choppy by the gate's measure (level drops of 17 dB inside a word, 1.7 a second against 1.15 at most on his 4s and 5s), and the tool fell back to her own voice by itself: there is no f1 take of the new line.

## 10. The gate, and what the tool does with it

`tools/ear.py gate` (another agent's) is called after the singing, after a re-recording and after the vocal chain (`gate`, `passes`, `again`, `new` in steer.py). A failed check that is proven on his rated takes gets a remedy, twice at most: another performance (a new seed), the singer's own voice in place of a re-recording that fails a check its source passed, the chain without its room. A warning is printed and blocks nothing; "who sings" is printed and never retried; a key clash is printed once (mine, not the gate's copy). A line that still fails prints `held NAME`, and `./nightingale sing` then prints `! not played` and does not start playback.

Timing is not in the gate. The singer's own measure (where each vowel opens against the beat) is read after every singing and a `!` is printed beyond 30 ms on average or 35 ms of spread (`LATE_MS`, `SPREAD_MS`). Lines sung so far: -18 to 0 ms and 11 to 21 ms. He has not called a sung line off the beat, so it is a warning, not a proven limit.

`./nightingale audition line GROUP "Title" [NAME]` cuts a line of the current song from the last render, names the voice and the `as=` singer in the take's line, and copies the voice alone and the song as it was into `build/gate/` with a line in `build/gate/evidence.json`, so a rating of a take inside a track can teach the checks. Each line's `NAME.how` (beside its sound) records the voice, the singer, the dry file and the chain used.

## 11. The chanted line (`chant`)

The one spoken recipe he rated 4 ("very well timed, cool voice"), bound as a second kind of line: `chant NAME [who="description"] [repeat=4] [seed=3] [dry=1] [chain=NAME] | the words`, written by `./nightingale sing "WORDS" --spoken`. steer.py calls `research/voice/tools/chant.py` (and its speech model under `models/cast`) and says so in one line when they are missing: `read NAME WHO WORDS styles=bored n=3 rep=3 seed=3`, then `make NAME WORDS --song SONG --notes "A E" --dial 0.9 --repeat 4`. The two notes are the key's first note and fifth unless one sits a semitone or a tritone from the bass under the line; then the next of the key's five main notes that agrees. Readings are kept under `cast/_chant/` by the words and the description, so the speech model reads new words once.

First run on the house starter: made in 13.0 s from kept readings (17.4 s of sound, four statements of two bars), chain `lead` 0.7 s, `front` +1.4 / -0.2 / -12.0 (the rated take: +0.9 / -0.6 / -12.2), 19 s in all, 3.0 s for a render with nothing changed. Against the kept file of the rated take: the same reading, the same length, correlation 0.998, difference -44.5 dB: not identical to the bit, cause not found. The gate, on the very recipe he rated 4, notes "static 9.5 dB" and "skipping 1.2 holes a second" (both unproven, so they print and block nothing).

Any other description, seed or number of repeats is unrated and prints a `!`.

## 12. What failed or is still open after round 4

- The two natural-pitch takes are not rated. Every measure above is a measure.
- A baritone line in the melodic starter at 144 BPM (apollo): the tuning search left one vowel 83 cents flat, and the gate failed the take as "spoken, not sung" (32% of the voice holds a note; 40% at least on his 4s and 5s) on three performances. The tool held the line and did not play it; it took 45 s to say so. A man's line (tiger) with the same words in the house starter at 130 BPM passed every check in 15.8 s.
- The tuning search costs two more singings when it runs. The singer's `tune` control should centre the vowel, not the whole note; when it does, 0.2 and the search go.
- The re-recording as a real singer worked on the hook (5, 5) and failed on both new lines for different reasons (range; choppy). It is not something to rely on for a new line.

## 13. Commands of rounds 3 and 4

    ./nightingale sing "my booty shake from the left to the right" --who "a woman" --name hook
    ./nightingale sing "WORDS" --who "a man" --feel robot            the flat effect, on request
    ./nightingale sing "WORDS" --spoken --name hook                  the chanted line
    .venv/bin/python tools/steer.py check songs/NAME.song [--line NAME] [--fix]
    .venv/bin/python tools/ear.py gate build/SONG/vox/NAME.sung.wav --song songs/SONG.song --line NAME --json
    ./nightingale audition line GROUP "Title" [NAME] --line "what changed"
    ffmpeg -ss 57.231 -t 16.6 -i build/SONG/mix.wav -af afade=...   (how the takes of rounds 3 and 4 were cut: bars 33 to 40)

## 14. Round 5 (28 Dec, 12:30 to 13:00): `as=` on new lines

The re-recording as a real singer is the only recipe rated 5, and it failed on both new lines: the woman's as f1 came out choppy by the gate (1.7 drops of 6 dB or more a second, limit 1.2, a 17 dB drop inside 'booty'), the man's ran above what m1 sings.

### Why the level drops

Checked on the woman's new line (9.7 s, one chunk of the changer, notes C4 to G4 inside f1's B3 to C5):

| Suspect | Found |
| --- | --- |
| The changer's pitch reader loses the voice on short syllables | no: it reads a pitch in 17 of 17 frames around every dip, in the performance and in the re-recording |
| A chunk edge | no: the changer works in chunks of about 18 s; the line is one |
| The line against the reference's range | no: inside it |
| The first 12 s of the reference, the seed, the singer | no: f1's other clip 1.72 drops a second, seed 1 1.71, f3 1.52, f3's other clip 1.69 (as rated: 1.72) |

What is there: at 'from', 'the', 'to', 'the' the performance sits 4 to 8 dB under its loud level and the re-recording 13 to 19 dB under its own. The voice changer sings the voiced consonants between short syllables (m, th, l, r) 8 to 14 dB quieter than the performance it copies. The hook rated 5 has long notes and few of those places (0.58 drops a second; its performance 0.20). The same drops are in every earlier re-recording of his sentence (1.35 to 1.88), which he rated 2 for other named reasons. Real singers singing words measure 0.44 to 1.40 in their own clips.

The remedy (`ride` in steer.py): both level outlines are read against their own loud level in 5 ms steps; where the re-recording lies more than 4 dB under the performance it is lifted by the rest, 12 dB at most, only while the performance sounds; nothing is turned down. On the woman's line: 1.72 -> 0.68 drops a second, 34% of its time lifted. With 5, 6, 7, 8 dB of slack: 0.85, 1.03, 1.03, 1.71. It runs only after the gate has failed the rated recipe as choppy, so a line that passes (the hook) keeps the rated sound untouched.

### The loop

As rated first (`RV`); then, each once and the first that passes kept: the level ride; the singer's other clip (`singers/NAMEv.wav`); another seed; the other singer of that sex if the line fits them (`NEXTTO`). A line that fails a proven check as sung is not re-recorded at all (a re-recording copies the performance). Each kept under build/revoiced/ by the performance, the clip and the settings; the rated recipe keeps the key it always had.

### The register

`./nightingale sing ... --as SINGER`: the writer's range becomes what the real singer sings in the clip (5th to 95th percentile of its pitch, kept in build/revoiced/ranges.json), half a semitone past it at most (`ASIN`: the hook rated 5 as m1 touched 0.24 over, the cracking line 2.2). When that range and the performer's steady register (`steady`: from 5 semitones under its usual pitch to a semitone under the top of its range) share 7 semitones or more, the line is written inside both and sung as written: the rated recipe, untouched. Otherwise (`guidekey`) the performer sings the line once more, moved by whole semitones to where it is steady (NAME.guide.wav), and `skin.py render --shift` brings it back to the written notes; that re-recording alone is then read by the gate and against the written notes.

### Proof (all on try 1 of 4)

| Line | Where | As | What it took | Re-recording |
| --- | --- | --- | --- | --- |
| his sentence, woman (azure) | house drop, 130 BPM | f1 | rated recipe choppy 1.7; passes after the level ride | 27.8 s |
| his sentence, man (tiger) | house drop | m1 | rewritten E3 to C4 (it ran G3 to D4); passes as rated | 31.9 s; own voice heard after 18.0 s |
| "hold me close until the morning light", woman | house drop | f3 | choppy 1.4; passes after the ride | 25.8 s; own voice after 13.6 s |
| "stay with me tonight", a low man | techno starter, F minor, 136 BPM | m3 | written C3 to F3, tiger sings it 4 semitones higher, shifted back; choppy 1.4; passes after the ride | 25.9 s and 5.4 s for the second singing |

In the drop: woman as f1 +1.2 dB against the band, +4.4 at 2-8 kHz (limit 4.5), -10.2 above 8 kHz; man as m1 +1.2, +2.3, -11.0. The presence fit of the chain now repeats until the voice is under its limit (one cut fell short on the brighter re-recorded voice: +4.8 with a `!`).

The files rated 5: the hook as f1 rendered today is bit-identical to the rated file (largest sample difference 0); the man's as m1 is identical after the 97-sample slide noted in section 2. `tools/skin.py` did not change.

### What failed, what is open

- At 144 BPM (melodic starter) "hold me close until the morning light" fails as sung, for azure as it did for apollo: "spoken, not sung" (25% of the voice holds a note, limit 40%) and choppy 1.2. Before the rule that skips such a line, four re-recordings were tried in 121.7 s and none passed. The writer gives nine syllables in two bars a chant's short notes; at that tempo they are too short to hold. Not fixed.
- The fourth line prints two `!`: the voice pokes out 5.1 dB over the band at 2-8 kHz in that dark track (the chain fits the voice to itself, not to the band: the renderer knows the band and the chain does not), and 'stay' reads 57 cents flat by the vowel ruler, which is being replaced by a reading of where a note arrives.
- The renderer's 2-8 kHz number and the tool's own differ by song and voice (same share of the voice, 1.3 dB apart in the mix). Not explained.
- Nobody has heard the level ride. It lifts consonants by up to 12 dB.

### The gate's answers are kept

`gate()` in steer.py keeps each answer beside the sound (NAME.asked.json) under the file's checksum, the line's text and what plays under it, the gate's own file, the ratings and the singers' ranges. A line made again from sound that did not change costs no gate at all (it was 1.9 to 2.7 s of Python starting).

### Side step: no pitch correction

Asked by the coordinator after the singer's owner measured that tune 0.2 leaves the settled part of 'shake' and 'left' 60 to 97 cents sharp, and that my vowel ruler (10 to 60% of the note) counts the scoop into a note as an error: the two lines again with `tune=0` and no search, on the page under the two natural-pitch takes. Gate on the voice alone: both pass every proven check; notes "wrong key" 36% (woman; 42% at 0.2) and 30% (man; 29%), cracking warning 55 semitones a second (man; 57). The default is unchanged until the arrival reading exists and he has rated the four.

### Commands

    ./nightingale sing "my booty shake from the left to the right" --name hook --as m1
    ./nightingale sing "stay with me tonight" --who "a man, low" --as m3 --name stay
    models/skin/.venv/bin/python tools/skin.py render sounds/grid/hook-v1-1.wav OUT.wav --voice singers/f1.wav --method seed-big --steps 30 --cfg 0.7 --seed 0      (the bit comparison)
    ./nightingale audition line try-1-revoice-singer "Your line in the drop - woman, as a real singer" hook --line "..."
