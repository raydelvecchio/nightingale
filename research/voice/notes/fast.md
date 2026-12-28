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

(filled in below as each part was measured)
