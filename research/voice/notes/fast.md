# Making the singer fast (`tools/neural.py`, `engine/sing.c`)

Read this first if you pick the work up. Paths are repo-relative. Every timing has the machine's load beside it: the computer was shared the whole day (load 3 to 20 on 12 cores: 2 fast, 4 middle, 6 slow).

The rule that held the work: the sound the listener rated 4 must not change. Proof is by numbers against an untouched copy of the singer as it was at 09:33 on 12-28 (kept outside the repo), never by listening.

## What was measured before anything changed (12-28, 09:35 to 09:50)

The hook of `scores/grid.txt` (voice azure, 9.9 s file, 7.9 s computed: 680 frames), untouched singer, 2 threads:

| | seconds | load |
| --- | --- | --- |
| default then (`tight=1`: sung three times) | 19.0 to 21.3 | 3.8 to 6.7 |
| sung once (`tight=0`) | 7.4 to 15.3 | 4 to 7 |
| of which: pitch model 0.9 to 1.4, breath and tension model 0.5 to 0.8, voice model (20 steps) 2.6 to 8.1, sound stage 2.5 to 4.3, start-up 0.5, other Python 0.4 to 0.6 | | |

Facts found on the way, each one checked:

- **The silent bar is not computed.** A file starts one bar before the singing, but the models only compute from 0.6 s before the first vowel (the breath) to 0.5 s after the last note: 7.9 s of a 9.9 s file. The bar is zeros added when the file is written. There was nothing to cut there.
- **Two renders with the same seed are the same file, bit for bit**, as long as the phrase is the first one sung with that seed in the process. The models draw their own noise; `onnxruntime.set_seed` seeds it when a model is loaded. A model that stays loaded carries its noise generator on, so the second phrase sung with the same seed (the second and third pass of `tight=1`, or the `alt` sound of grid.txt after `hook`: every sound there has seed 1) got other noise than a fresh start would give. So "the rated path" is exact only for a first phrase; what follows it was always one more draw of the same dice.
- **What another seed changes** (the yardstick for "statistically the same"): spectrum 2.6 to 2.8 dB apart (log-mel, sounding frames), pitch 7 cents apart in the middle, vowel starts 8 to 10 ms apart, and the voice model's own output 2.7 dB apart with band shifts up to 1 dB.
- **Thread count**: 2 and 4 threads give the same samples to the last bit. 6 and 8 do not (float rounding differs). 8 is no faster than 6.

| threads | pitch | breath/tension | voice model | sound stage | sum | load |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.98 | 0.66 | 3.36 | 3.47 | 8.5 | 12 (72% idle) |
| 4 | 0.61 | 0.34 | 1.87 | 1.54 | 4.4 | 12 |
| 6 | 0.49 | 0.30 | 1.59 | 1.23 | 3.6 | 11 |
| 8 | 0.60 | 0.50 | 1.69 | 1.02 | 3.8 | 11 |

- **Fewer diffusion steps** (same seed, against 20 steps; "detail" is how much the spectrum moves from one frequency band to the next):

| voice model steps | apart from 20 steps | largest band shift | detail | time |
| --- | --- | --- | --- | --- |
| another seed, 20 steps | 2.70 dB | 0.8 to 1.0 dB | x1.005 to 1.008 | |
| 16 | 0.10 dB | 0.02 dB | x0.991 | 80% |
| 12 | 0.26 dB | 0.06 dB | x0.976 | 60% |
| 10 | 0.36 dB | 0.08 dB | x0.968 | 50% |
| 8 | 0.52 dB | 0.13 dB | x0.956 | 40% |
| 6 | 0.72 dB | 0.19 dB | x0.942 | 30% |
| 4 | 1.03 dB | 0.31 dB | x0.926 | 20% |

  Fewer steps is not "another draw of the same thing": it is the same take with steadily less fine detail (3% less at 10 steps, 6% at 6), where seeds differ by under 1%. So the default stays at 20 and nothing rated changes; `draft=1` uses 6. The pitch model at 6 steps moves the curve 4 cents in the middle (another seed: 10); the breath and tension model 0.25 dB (another seed: 1.0 to 1.8).
  A shallower repaint (`depth` 0.5 instead of 0.6) is 0.15 dB apart and no faster, because the step count is what costs: not used.
- **The graphics chip (CoreML)**. Sound stage of azure (pc-nsf-hifigan): works with changing lengths. 0.22 s for the hook once it has seen that length, 0.35 to 0.5 s when the length changes, against 1.5 s on 4 threads; setting it up costs 1 to 1.4 s plus 0.4 to 0.8 s for the first phrase, once per process, and a cache folder for the compiled model does not shorten that. The samples differ from the processor's by 0.0005 at most, 63.5 dB under the voice (the chip computes in half precision). Padding every phrase to one fixed length made it ten times slower (3 to 4 s), so lengths are left as they come. Voice model: does not run there (CoreML cannot compile its diffusion loop: "Operations are expected to be topologically sorted", and without the loop it fails on an empty tensor). So only the sound stage goes to the chip, and only in a singer that stays loaded, where the set-up is paid once.

## Stage 1: what changed in `tools/neural.py`

Each part was measured alone. "Identical" means every sample of the written file equals the untouched singer's.

| change | what it gives | proof against the untouched singer |
| --- | --- | --- |
| one pass by default (`tight=0`; `tight=1` still works) | 19 s to 8 s | `tight=0` file identical to the untouched singer run with `tight=0`; `tight=1` file identical to its `tight=1` file |
| 4 threads for each model instead of 2 (`NEURAL_THREADS=n` overrides) | 8 s to 4.5 s (load 4) | the hook: identical. A 3-line score (azure and tiger): 121 dB under the voice, which is float rounding (with `NEURAL_THREADS=2` it is identical) |
| a kept copy of every sung phrase (`.cache/sung`, newest 200, 1.4 MB each) | an unchanged sound: 0.0 s. One line of two changed: only that line is sung (3.9 s instead of 6.6 s) | a phrase taken from the copy gives the identical file; `--again` (or `NEURAL_KEEP=0`) sings everything again and also gives the identical file |
| a singer that stays loaded (`neural.py serve`; `write` finds it by itself) | no start-up (0.65 s) and no loading (0.25 to 0.8 s) per call | identical |
| sound stage on the graphics chip, only in the loaded singer (`NEURAL_GPU=0` turns it off, `=1` forces it everywhere) | sound stage 1.5 s to 0.3 s: the hook in 2.9 s at load 3.4 | not identical: 60.6 dB under the voice. Spectrum 0.00 dB apart, pitch 0.0 cents apart, vowel starts 0.0 ms apart (another seed: 2.6 dB, 7 cents, 10 ms) |
| `draft=1` (6 steps instead of 20) | 7.0 to 7.8 s becomes 3.7 to 5.1 s at load 12 (about half) | a different, plainer render on purpose: spectrum 0.93 dB apart, pitch 3.4 cents apart, vowel starts 3.9 ms apart; its own timing -4 ms, spread 19 ms. Not the default |

How the kept copy decides (`stamp` in neural.py): a hash of the voice name and colour, the seed, every syllable's sounds, start, length, notes and loudness mark, every control after defaults are filled in, and the size and date of every model, table and settings file of that voice and its sound stage. If any of those differ the phrase is sung. It does not look at the caller's own bookkeeping, so it is safe both ways with the binding's stamp per line: when the binding says "changed" but nothing that decides the sound did, the copy is used; when the binding says "same" it does not call at all. A voice from a recording (SoulX) and a pitch drawn by other code are never kept. The copy holds the samples exactly as the models gave them (before level and mixing), so `gain`, `pan`, `late` and where the line sits can change without singing again. A second, tiny file beside each written wav (`NAME-v1-1.sung`) lets a sound whose every phrase and mix setting is unchanged be skipped whole; the binding deletes its hidden set after copying, so there the per-phrase copy does the work.

Making repeats exact needed one fix: every phrase now starts from freshly seeded noise generators (`fresh`), where before a phrase that had the same seed as an earlier one in the same process carried the generator on. For a first phrase nothing changes (proved identical above). For such a later phrase the result is now what it would have been as a first phrase.

The loaded singer: `neural.py serve [MINUTES]` listens on 127.0.0.1 only (a port the system picks, written to `.cache/singer` with the dates of the files it was started from). `neural.py write ...` looks there first, hands the whole command over and prints what the singer prints; if none is up, or it was started from older code (it is then told to stop), `write` sings in its own process as before. Callers change nothing. `NEURAL_LOADED=0` forces the own process. It ends by itself after 20 minutes without a job (or the minutes given).

What was tried and not kept:
- Padding with silence less: nothing to gain (see above).
- 6 threads: 15% faster than 4, but the samples are no longer the same to the last bit and the studio page and renderer share the processor. 4 it is.
- Fewer steps or shallower repaint as the default: a steady loss of detail, see the table. Only behind `draft=1`.
- Voice model on the graphics chip: does not compile.
- A compiled-model cache for the graphics chip: no faster to start.

Timings after stage 1, the hook (9.9 s of file), all with the Python singer:

| | seconds | load |
| --- | --- | --- |
| one call, nothing loaded | 5.2 in all (4.5 singing) | 4.1 |
| loaded singer, sound stage on the processor | 5.3 to 6.0 | 6 to 8 |
| loaded singer, sound stage on the graphics chip | 2.9 (the first call after it starts: 4.1) | 3.4 |
| the same | 4.9 to 6.1 | 9 to 11 |
| unchanged since last time | 0.0 (0.7 with Python's own start when no singer is loaded) | 4 |
| `draft=1`, one call | 3.7 to 5.1 singing | 12 |

`./nightingale doctor`: all good (10:08).

## Stage 2: the singer in C (`engine/sing.c`, built into `bin/sing`)

One C file in the style of `engine/tt.c`, about 1,140 lines. It reads the same score, plans each phrase with the same arithmetic, runs the same model files through the C interface of ONNX Runtime 1.32 (`models/ort/`, fetched by `setup.sh`: headers, the library and its licence files, 36 MB), and writes the same files as `tools/neural.py write`. Python is not started at all when it is called directly.

Build (in `setup.sh`, and `tools/neural.py` does it by itself when `engine/sing.c` is newer than `bin/sing`):

    cc -O3 -ffast-math -mcpu=native -pthread -ffp-contract=off engine/sing.c -o bin/sing -lm -Imodels/ort/include models/ort/lib/libonnxruntime.1.32.0.dylib -Wl,-rpath,@executable_path/../models/ort/lib

`-ffp-contract=off` is not optional: without it the compiler joins a multiply and an add into one step wherever it likes, the last digit of the planning arithmetic changes, and the files stop being the same as Python's.

Run: `bin/sing write SCORE.txt [--again] [key=value ...]` (the same arguments as `neural.py write`), `bin/sing serve [MINUTES]` (stays loaded; `neural.py write` finds it through `.cache/singer`). It ends with 0 when it sang, 1 for a mistake in the score (the same `!` message as Python), 3 for "this needs tools/neural.py".

How `tools/neural.py write` uses it: it asks a loaded singer first, then `bin/sing`; on 0 or 1 it is done, on anything else Python sings as before. The line it prints says who sang (`sung by bin/sing`, `the loaded singer (bin/sing)`, or neither when Python did). `NEURAL_C=0` keeps everything in Python. A build that fails leaves `bin/sing.failed`, and Python sings until the source changes.

What still goes to Python (exit 3): `tight` above 0 (a phrase sung three times), `--align`, the reference-clip voices (SoulX), a voice whose flat settings file is missing or older than its own files (Python sings once and writes it again), a voice that is not installed (Python fetches it), a word of more than 48 sounds or 24 syllables.

What the C program reads: `models/svs/voices/NAME/sing.txt` (the voice's settings, sound tables and model paths as plain lines) and `models/svs/words.txt` (the dictionary), both written by `neural.py flat` (run by `setup.sh`, after a fetch, and after any Python `write` that finds one stale). So it needs no YAML or JSON reader.

How the same numbers were reached, part by part:
- The models: the same files, the same runtime version, the same number of threads. A model that draws random numbers gets the phrase's seed written into its file in memory before it is loaded (Python: `set_seed` before a new session), so every phrase is repeatable in both programs. apollo's length model draws random numbers too, which made apollo differ from run to run before; now it does not.
- numpy and scipy steps rewritten to give the same last digit: sums in numpy's pairwise order, `interp`, `percentile`, `median`, the smoothing filter (`gaussian_filter1d` of scipy 1.18.1, including the order in which it adds its pairs), the biquad filters, the random generator (numpy's default: seed scrambler, PCG64, ziggurat normals), single-precision steps where numpy works in single precision, and the 24-bit rounding of the sound-file library.
- The word-to-sounds dictionary and syllable splitter.

Proof (all at equal thread counts, C against Python with `NEURAL_C=0`):
- 21 planning steps, 80 random rounds each: identical to numpy, scipy and `neural.alive`.
- 124,926 dictionary words: the same sounds, syllables and stresses.
- 43 of 43 random scores (all nine voices, colours, blends, takes, harmonies, most controls): every file byte for byte the same.
- The hook and a two-singer score: byte for byte the files the rated path wrote at 09:33, before any of this work, from C and from today's Python.
- 13 scores with mistakes in them: the same message. Kept copies: an unchanged score costs 0.0 s and touches no file; a deleted file is rebuilt; one changed line is the only one sung; a level or pan change is remixed from kept phrases; all equal to Python.
- Not identical, and known: a different number of threads can change the last step of a 24-bit file (the two-singer score at 4 threads against 2: 121 dB under the voice; the hook: identical). The graphics-chip sound stage of the loaded singer: 60.6 dB under the voice, as in stage 1.

Fetching voices: `neural.py fetch NAME` (and `write`, when a known voice is missing) downloads the voice from its public source with one plain line saying what and how big, checks size and SHA-256, unpacks it, writes its measured range and its flat file. All ten addresses answered without an account on 12-28; apollo (Google Drive) and the shared vocoder (GitHub) were downloaded whole, and all nine voices were unpacked from their archives in a scratch folder with every file matching the installed one.

Timings so far, the four-bar hook (9.9 s of file), busy machine (load 13 to 30 on 12 cores from other jobs), 4 threads:

| | seconds | load |
| --- | --- | --- |
| loaded C singer | 3.5 to 3.7 at best, 4.3 to 7.0 at load peaks | 13 to 30 |
| one call of `bin/sing`, nothing loaded | 5.7 | 15 |
| `neural.py write` handing over to `bin/sing` | 6.2 to 8.7 | 15 to 25 |
| Python alone (`NEURAL_C=0`) | 6.3 to 13.5 | 15 to 25 |
| one changed two-bar line through the loaded singer | 2.2 | 13 |
| nothing changed | 0.00 (`bin/sing`), 0.02 to 0.03 (through `neural.py`), 0.10 (through steer.py's start-up wrapper) | |

## Notes on their pitch: `tune=vowel`, `near`, and the one reading of "is this note on pitch"

### The fault

The listener rated lines sung into a track 2: "the key is horribly mismatched". Part was the written notes (fixed in `tools/steer.py`), part is the singer's `tune` step. `tune=1` takes the middle value of the pitch between 25 and 90% of each NOTE and moves the note until that sits on the score. A note runs on to the next vowel, so it holds the syllable's closing consonants and the next syllable's opening ones, and during those the pitch curve is already on its way to the next note. On 'shake' and 'left' in his sentence the vowel is 22 of the note's 40 frames; the other 18 are consonants 400 to 570 cents down. The middle value lands among them, and the vowel is pushed 280 to 390 cents sharp. The hooks he rated 5 have it too, on short unstressed syllables ('me' +258, 'let' +248 in the woman's hook), where he did not mind it.

With `tune=0` the singer's own intonation is left alone, and it settles on the written note by itself: on all eight test cases below no note arrives more than 24 cents off.

### One definition: where a note ARRIVES

A scoop is delivery; the arrival is the pitch. The evidence is a rating: the man's hook exactly as the take he rated 5 (twice) was sung starts 'hold' with about 80 ms more than a semitone under the note and then holds within 33 cents through the 'l'. A reading that counts the slide calls that held note 89 cents flat; the reading below calls it 16 cents off.

`arrives(p, m, hop)` in `tools/neural.py` (and the same function, step for step, in `engine/sing.c`) is the definition: p is the pitch over the note's sung part in note numbers, one value each `hop` seconds; m is the written note; it returns semitones off. In words:

1. The sung part of a note. In the singer, which knows the sounds: the frames of the syllable's vowel that lie inside the note, plus the frames of any l, m, n, ng, r, w or y that follow the vowel without a break, up to the end of the note (those carry the pitch as a vowel does: 'hold' arrives on its l). A note with fewer than 3 such frames is not read. One frame is 512 samples at 44.1 kHz, 11.6 ms.
2. A long sung part, 0.55 s or more (47 frames): the reading is the middle value (median) of the pitch from 25% to 90% of it. On a long note a slide in, a fall away and vibrato do not move that.
3. A shorter one: slide a window of 58 ms (5 frames) along the sung part, one frame at a time. A window is calm when its highest and lowest pitch are less than 30 cents apart: the singer has settled. Of the calm windows take the one whose median lies nearest the written note; when no window is calm, the one with the smallest spread (the first one on a tie, in both cases). The reading is that window's median. Nearest, because a slow slide in can rest on a shelf of its own on the way up.
4. The result is the reading minus the written pitch.

On a recorded sound, for a check that has no list of sounds (`heard` in the measuring script did exactly this, and the table below has its numbers under "on the sound"):

1. Track the pitch every 5 ms. The numbers below used pyworld's `harvest` then `stonemask` on the sound brought to 16 kHz, 60 to 1200 Hz.
2. For a written note that starts at a seconds and lasts d: look at the frames from a - 0.03 to a + d. The sung part is the LONGEST run of frames in which every frame has a pitch and lies less than 100 cents from the frame before it. Do not trust the tracker's voiced flag alone: it gives pitches to f, t, k and s as well, but those jump by hundreds of cents from frame to frame, and the 100-cent rule cuts them off. A run of less than 30 ms (6 frames) is not read.
3. Apply steps 2 to 4 above to that run with 5 ms frames: long is 110 frames or more, the window is 12 frames.
4. If the take sits one or more octaves from the score, take whole octaves off first (the middle value of all the notes' results, rounded to 1200 cents).

Two things were tried and withdrawn on the way, both the same hour: the calmest HALF of the vowel (it landed on the slide's shelf and moved 'hold' up 151 to 179 cents), and telling a long note by its vowel alone (0.35 s), which cannot be told on a recorded sound, where a short vowel and the voiced consonants after it look like one long note.

What the reading does not do: on a long note it is the true centre. On a shorter note with wide vibrato a calm stretch is a peak or a trough, so the reading can be up to the vibrato's depth nearer the written note than the centre is. It forgives; it never accuses a note that settles on its pitch.

Limits in use: 35 cents is where `tune=vowel` moves a note; 50 cents is the studio's check.

### The settings

- `tune=N`, 0 to 1: the whole-note step as before (1 is `tools/neural.py`'s default and the way every take rated so far was sung; nothing changes unless asked).
- `near=CENTS` (0: off): after `tune`, every note is read where it arrives; one that arrives further off than this is moved whole by the difference, with the same 30 ms smooth join the tune step uses. A shift, never a flattening: slide, drift, vibrato and release keep their shape and size. Looked at three times at most, because a large move reaches a little into the notes beside it.
- `tune=vowel`: short for `tune=0 near=35` (or the `near` that is given). The singer's own intonation, with a guard on every note.
- `near` is meant for `tune=vowel`. After a whole-note `tune=1` that threw a vowel 300 cents off, the nearest calm stretch can be the slide's shelf, and the note is only half cured.
- A voice that borrows another voice's pitch (apollo) is checked once, on the finished curve; the lender is not.

### What was measured (12-28, 12:35 to 13:00, load 9 to 14)

His sentence with the new notes of `songs/sung_woman.song` and `songs/sung_man.song` (two lines, 20 notes) and the hook of `scores/grid.txt` (11 notes), by azure, tiger, triton and apollo, at the default pitch style (expr=1), one performance each. Every line was sung in full by `tools/neural.py` and read four ways: the studio's check as it stood (steer.py `pitches` on the sound: the middle value of 10 to 60% of each note's time; notes beyond 50 cents, worst); where each note arrives on the pitch curve the singer asked for (beyond 35 / beyond 50, worst); the same rule on the sound with a pitch tracker; and the gate's number for "autotuned" (`still` in tools/ear.py, limit 47.5%).

| | tuning | check as it stood | arrives, asked curve | arrives, on the sound | still |
| --- | --- | --- | --- | --- | --- |
| sentence, azure | tune=1 | 6, worst 336 | 9 / 6, worst 306 | 9 / 6, worst 313 | 5% |
| | tune=0.2 | 0, worst 37 | 4 / 4, worst 71 | 4 / 4, worst 73 | 6% |
| | tune=0 | 1, worst 52 | 0 / 0, worst 21 | 0 / 0, worst 22 | 6% |
| hook, azure | tune=1 | 2, worst 244 | 2 / 2, worst 258 | 2 / 2, worst 261 | 24% |
| | tune=0.2 | 0, worst 46 | 2 / 2, worst 61 | 2 / 2, worst 59 | 26% |
| | tune=0 | 0, worst 9 | 0 / 0, worst 11 | 0 / 0, worst 11 | 25% |
| sentence, tiger | tune=1 | 5, worst 228 | 5 / 5, worst 220 | 5 / 5, worst 220 | 2% |
| | tune=0.2 | 0, worst 34 | 0 / 0, worst 30 | 0 / 0, worst 31 | 7% |
| | tune=0 | 0, worst 41 | 0 / 0, worst 24 | 0 / 0, worst 29 | 4% |
| hook, tiger | tune=1 | 2, worst 89 | 2 / 2, worst 80 | 2 / 2, worst 81 | 9% |
| | tune=0.2 | 1, worst 118 | 0 / 0, worst 28 | 0 / 0, worst 28 | 9% |
| | tune=0 | 1, worst 125 | 0 / 0, worst 16 | 0 / 0, worst 16 | 10% |
| sentence, triton | tune=1 | 4, worst 220 | 6 / 5, worst 315 | 6 / 5, worst 315 | 14% |
| | tune=0.2 | 0, worst 29 | 2 / 2, worst 60 | 2 / 2, worst 77 | 19% |
| | tune=0 | 2, worst 84 | 0 / 0, worst 15 | 0 / 0, worst 18 | 18% |
| hook, triton | tune=1 | 2, worst 82 | 3 / 2, worst 77 | 3 / 3, worst 77 | 22% |
| | tune=0.2 | 2, worst 152 | 0 / 0, worst 20 | 0 / 0, worst 26 | 21% |
| | tune=0 | 2, worst 168 | 0 / 0, worst 14 | 0 / 0, worst 28 | 21% |
| sentence, apollo | tune=1 | 5, worst 222 | 5 / 5, worst 220 | 5 / 5, worst 222 | 3% |
| | tune=0.2 | 0, worst 30 | 0 / 0, worst 30 | 0 / 0, worst 34 | 6% |
| | tune=0 | 0, worst 41 | 0 / 0, worst 24 | 0 / 0, worst 31 | 4% |
| hook, apollo | tune=1 | 2, worst 86 | 2 / 2, worst 80 | 2 / 2, worst 78 | 20% |
| | tune=0.2 | 1, worst 117 | 0 / 0, worst 28 | 0 / 0, worst 24 | 21% |
| | tune=0 | 1, worst 121 | 0 / 0, worst 16 | 0 / 0, worst 14 | 21% |

`tune=vowel` gave the tune=0 row in all eight: it moved no note. `tune=1 expr=0.3`, the takes he called autotuned: still 48 to 62%.

What it says:
- At tune=0 none of the 124 notes arrives more than 24 cents off. At 0.2 eight arrive more than 50 off (azure 'shake' and 'left' in both lines 64 to 71, azure's hook 'me' +61 and 'let' +57, triton 'shake' +60 and +56). At tune=1, 32.
- The check as it stood disagrees with the arrival exactly where a note is scooped: it passes tune=0.2 on azure's sentence, where four notes settle 64 to 71 off, and it fails 'hold' on all three men's hooks at 0 and 0.2 (118 to 168), where 'hold' arrives within 28.
- The hooks as his 5s were sung (tune=1): the man's 'hold' arrives +16. The two notes beyond 50 in each are 'me' and 'let', half-beat unstressed syllables (+80 and +74 in the man's, +258 and +248 in the woman's). A check on stressed and held notes passes both; a check on every note would fail them.
- The reading on the sound gives the same counts as the reading on the asked curve in 23 of 24 cells, and the worst note within 17 cents. So the rule can be reimplemented on a recording.
- Pitch movement does not change with the tuning: `still` stays within 5 points across tune=1, 0.2 and 0 in every case.

How often the guard acts: the five rated voices (azure, leona, tiger, triton, apollo), his sentence and the hook, four performances each, read on the asked curve. Of 620 notes at tune=0, 10 arrive beyond 35 cents, none beyond 50, worst 48, typical 2. `tune=vowel` moved those 10 by 38 to 48 cents: tiger and apollo 'shake' about 45 flat on three of four performances, one 'night' each on tiger, triton and apollo, one triton 'shake'. azure and leona: nothing in any performance.

Equal in both programs: seven scores chosen so the step moves many notes (`near=35` after tune=1 on azure and on apollo, `tune=vowel near=5` on tiger, `tune=0.5 near=20` on triton, apollo with borrowed pitch and `tune=vowel near=30` on its voice line, single lines mixing `tune=vowel`, `tune=0.5 near=20 expr=0.8` and `near=0`, `tune=vowel near=4` on azure): every file byte for byte the same from `bin/sing` and from `tools/neural.py`. With `near` at 0, the default, both still write the files of the rated path.

Not verified: which tuning he hears as in key below about 100 cents. The only evidence is the 5 on the man's hook. No sound was judged here.

### Doc lines for the coordinator to place (state at 14:55)

Placed already: the `tune` clause of GUIDE.md's **sing** paragraph (`vowel`, the default, and `near`). Done here: the bullet about `pitch=curve` and the bridge in `tools/vocal.py` is out of `research/voice/tools/README.md`, since both are gone.

Still to place, in files that are not this work's:

1. AGENTS.md, "Where things are", a row under `engine/tt.c`:

    | `engine/sing.c` | the neural singer as one C program, built to `bin/sing` by `setup.sh`. `tools/neural.py write` hands every call to it and prints who sang; the two write the same files byte for byte, and `tools/neural.py` stays the reference and the fallback |

2. GUIDE.md, the **sing** paragraph, where the wait is described. "(three times that when the tuning has to be searched)" is no longer true: a line is sung once. In its place:

    The singing itself is done by `bin/sing` (`engine/sing.c`): 4 to 6 seconds for a changed four-bar line by one call, about 3 (2 for a two-bar line) when a singer is loaded, nothing for a line that did not change. `tools/neural.py` sings by itself only for `tight=1`, a voice that is not installed yet (it fetches it first) or when `bin/sing` is not built; it says which of the two sang.

   Open: nothing in the studio starts a loaded singer. `tools/steer.py`, the `nightingale` command and `server.ts` never run `serve`, so every render pays the one-call time, and the 3 second figure is only reached after somebody has run `.venv/bin/python tools/neural.py serve 30` (it leaves by itself after 30 minutes without a job; `tools/neural.py write` finds it without the caller changing). The place for it is `./nightingale open`, or the first sung line of a session, started detached. Those files are not this work's.

3. Wherever build and settings are kept (vocals.md or GUIDE.md):

    Build: `cc -O3 -ffast-math -mcpu=native -pthread -ffp-contract=off engine/sing.c -o bin/sing -lm -Imodels/ort/include models/ort/lib/libonnxruntime.1.32.0.dylib -Wl,-rpath,@executable_path/../models/ort/lib` (`setup.sh` runs it after fetching the runtime into `models/ort`; `tools/neural.py` builds it again when the source is newer). `-ffp-contract=off` is what keeps its arithmetic rounding as numpy's does: without it the files differ from Python's in the last bit.
    Run: `bin/sing write SCORE [--again] [key=value ...]`, `bin/sing serve [MINUTES]` (a singer that stays loaded; `tools/neural.py write` finds it by itself). Exit status 0 sung, 1 the score is wrong, 3 the job needs `tools/neural.py`.
    Settings read from the environment: `NEURAL_THREADS` (4), `NEURAL_GPU` (the sound stage on the graphics chip: on in the loaded singer, `0` off, `1` everywhere), `NEURAL_KEEP=0` (do not use or store kept phrases), `NEURAL_LOADED=0` (do not use a loaded singer), `NEURAL_C=0` (everything in Python). Commands of `tools/neural.py`: `write SCORE [--again] [key=value ...]`, `serve [MINUTES]`, `flat [VOICE ...]`, `fetch VOICE`, `voices`.

## Timings at the end, and what stops them going lower

The four-bar hook (9.9 s of file, 7.9 s computed), 4 threads unless said, 12-28 12:27 to 12:33. The machine never went quiet: load 6.7 to 8.7 on 12 cores from other jobs was the lowest of the day, and the same call measured 4.2 to 4.7 s a minute later when a burst came.

| | before (09:40, Python, load 4 to 7) | now | load now |
| --- | --- | --- | --- |
| the studio's default then: sung three times (`tight=1`) | 19.0 to 21.3 | not the default any more (`tight=0`) | |
| sung once, one call, nothing loaded | 7.4 to 15.3 | 5.5 (`bin/sing`), 4.7 (through `neural.py`); 4.3 at 6 threads; Python alone 5.3 to 5.9 | 7 to 9 |
| sung once, singer loaded | no such thing | 3.0 to 3.2 (the first call after it starts: 4.8 to 5.4) | 7 to 8 |
| one changed two-bar line in a score of three lines, singer loaded | the whole score again | 1.9 to 2.1 | 7 to 8 |
| nothing changed | the whole score again | 0.00 (`bin/sing`), 0.02 (through `neural.py`), 0.10 (through steer.py's start-up wrapper) | |

Against the targets: a four-bar hook in 3 s or less on a quiet machine with the models loaded: 3.0 to 3.2 s at load 7 to 8, so reached only at its best and not proven on a quiet machine. An edit to one line heard in 2 s or less: 1.9 to 2.1 s at the same load.

Where the 3 seconds go, loaded singer, load about 5: lengths 0.03, pitch model 0.5, breath and tension model 0.3, voice model 1.7 (20 steps), sound stage 0.3 on the graphics chip (1.4 to 1.5 on the processor), listening for the vowel starts 0.01. What stops it going lower, in order of size:
- The voice model's 20 steps are more than half of it. Fewer steps is a measured loss of fine detail (stage 1 table), so it stays behind `draft=1`.
- More threads: 6 is about 15% faster than 4, but the samples are no longer the same to the last bit, and the studio page and the renderer share the processor.
- The three models that draw random numbers are loaded anew for every phrase so that a phrase is repeatable (0.2 to 0.3 s a phrase).
- The lines of one job are sung one after another. Singing two lines at once would roughly halve a two-line job on a quiet machine. Not built.
- What C saved over Python is the start (0.65 s of imports) and the planning arithmetic, not the models: both run the same model files on the same runtime.

A correction to stage 1: "2 and 4 threads give the same samples to the last bit" holds for the hook, not in general. The two-singer score at 4 threads against 2 differs in the last step of the 24-bit file in places (121 dB under the voice). Equal thread counts give equal files; the references of the rated path were made at 2.

## Closing checks (12-28, 13:01 to 14:20, load 25 to 65: other jobs)

- 14 random scores with `tune=0`, `tune=0.5`, `tune=vowel` and `near=5|15|35` among the settings drawn (nine voices, colours, mixes, borrowed pitch, two-singer scores), 4 threads: 14 of 14, the file `bin/sing` wrote is byte for byte the file `tools/neural.py` wrote. With the 43 before the tuning work: 57 of 57.
- The final `bin/sing` (12:46) and the final `tools/neural.py`, 2 threads, against the files kept from the rated path (the singer as it stood at 09:33): the hook, both sounds of the two-singer score and both `words.json`, byte for byte, from each program.
- The studio's own call (`tools/neural.py write SCORE tune=vowel near=4`): prints "sung by bin/sing", and the file is byte for byte the one Python alone writes at those settings; the same call again: "nothing changed", 0.0 s.
- At load 47 that hook took 59.7 s. The speed above is the machine's when it has cores to give; nothing in the singer waits on anything else.
- `tools/steer.py` now reads `arrives` out of `tools/neural.py`'s own text (it does not load the singer for it). So `arrives` there has to stay a top-level function that needs nothing but numpy as `np`.
- `tools/neural.py`'s own default is still `tune=1`, so that a bare `neural.py write` gives the rated files; the studio passes `tune=vowel` from `tools/steer.py`.
- Removed: every test folder under `sounds/` made for this work, the trial binary, the scratch copy of the fetched voices. No loaded singer was left running.

## The quiet machine (12-28 18:08, load 1.6 to 2.4, 4 threads)

The first quiet minutes of the day. Nothing was started or stopped for it: the loaded singer is the one the studio now starts itself.

| | seconds |
| --- | --- |
| the hook, one call, nothing loaded: `bin/sing` | 3.8 to 4.1 |
| the same through `tools/neural.py` | 3.8 |
| the same, Python alone | 5.0 (4.1 of it singing) |
| the hook, singer loaded | 2.6 to 2.9 (four calls: 2.87, 2.63, 2.67, 2.73) |
| one changed two-bar line in a score of three lines, singer loaded | 1.55 to 1.78 |
| nothing changed | 0.02 |

Both targets are met on a quiet machine: a four-bar hook in under 3 s with the models loaded, an edited line in under 2 s. The loaded singer's file is 60.6 dB under the voice away from the processor's, as before (its sound stage runs on the graphics chip).
