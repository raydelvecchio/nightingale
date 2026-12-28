# Neural singing: state of the work (tools/neural.py)

Read this first if you are picking the work up. Everything here is repo-relative. Models live in `models/svs/` (gitignored).

## What works now

`tools/neural.py` sings the same scores as `tools/vocal.py` (same file names, 44.1 kHz stereo 24-bit, same start convention), with two engines:

1. **DiffSinger voicebanks** (OpenUtau format, run directly with onnxruntime from the repo `.venv`; no OpenUtau). Each bank has a duration model, a pitch model, sometimes a variance model (breath, tension, voicing), an acoustic model and a vocoder. About 3 to 6 s to sing a 6 s phrase on CPU.
2. **SoulX-Singer** (zero-shot: sings in the voice of any short dry recording). Its own environment is `models/svs/soulx/.venv`; `models/svs/soulx/render.py --serve` is a worker neural.py starts on first use (12 to 25 s to load, then about 4 s at 8 steps, 9 s at 16, 16 s at 32 for a 5 s phrase on MPS). Output is 24 kHz, resampled.

    .venv/bin/python tools/neural.py voices
    .venv/bin/python tools/neural.py write scores/first.txt                 # bodies mapped to voices automatically
    .venv/bin/python tools/neural.py write scores/first.txt --voice tiger   # one voice for every take
    .venv/bin/python tools/neural.py write scores/grid.txt --voice f1 --pitch curve steps=16   # SoulX-Singer, voice of singers/f1.wav, vocal.py's pitch curve
    .venv/bin/python tools/neural.py try "hold me close" azure/GLOW A4 breath=3
    .venv/bin/python tools/neural.py judge first                             # speech-to-text on what was written (set HF_HUB_OFFLINE=1)

A voice is: a bank name (`tiger`), a bank colour (`tiger/disco`, `azure/GLOW`), a blend (`azure/AURA:0.6+BELT:0.4`), or a recording for SoulX-Singer: a singer in `singers/` (`f1`, `m3`), a cast voice (`cast/NAME/ref.wav` or `cast/NAME.wav`, by NAME), or any `.wav` path.

In a score, a comment line chooses the voice and controls per body (vocal.py ignores it): `# neural ana = azure/GLOW breath=2`, `# neural * = tiger` for every body.

Controls (command line `key=value`, or on the `# neural` line): gender, breath, tension, energy, voicing, speed, expr, tune, vib, air, steps, depth, key, cfg (SoulX), pitch=model|curve|notes|BANK. `pitch=curve` takes the f0 that vocal.py's performer draws (its `sing` is swapped out, so no formant audio is made); `pitch=tiger` lets another bank's pitch model draw the curve (works for SoulX voices too, in its melody mode).

## Installed (models/svs/voices/NAME, archives kept in models/svs/dl)

| voice | from | notes | measured on scores/first.txt (words heard / ear.py score / pitch error) |
| --- | --- | --- | --- |
| tiger | github spicytigermeat/tiger_diffsinger v106 | English man, 7 colours (fresh disco electric vinyl glam mystic royal), no variance model | low line 100% / 92 / 0-10 cents; "hold me close" at E4-A4 100% / 98, an octave down 100% / 100 |
| canary | github spicytigermeat/canary_diffsinger v106 | English man, 3 colours (arc spark voltage) | low 100% / 87; high 100% / 85 |
| azure | github agentasteriski/azurecobaltsynth DS_v0.4.28 | woman, alto, 7 colours (CORE BELT GLOW DUSK OPEN AURA MASK), breath/voicing/tension; needs models/svs/vocoders/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02 (installed) | 100% / 91; gender=0.6 97; BELT 74 (scratchy); breath=6 86 |
| leona | github lottev1991/LotteV-Voicebank-Update-Repo v0.0.1b-leona | English woman, 3 colours (Core CatNip CatNap) | 100% / 93 |
| chiaki | github chiakich/OpenUtau-chiaki v1.4.0 (cli tarball, Singers/Chiaki) | multilingual girl voice, range C3-G5 | 100% / 91 high; fails on the low male line (person rated it 1/5 there, 3/5 on the high line) |
| SoulX-Singer | modelscope Soul-AILab/SoulX-Singer model.pt (2.8 GB) in models/svs/soulx/weights | any reference recording | f1, 16 steps: 100% / 84, pitch 20 cents sharp median |

huggingface.co is blocked on this network; github.com and modelscope.cn work. Downloads were done with many range connections (single connections get almost nothing).

## Status (latest first)

- SoulX-Singer is dropped (rated 2 of 5 twice, "very robotic"). The code path stays in neural.py (`--voice f1`) but nothing starts it unless a recording is named as the voice; its worker is not running. chiaki is dropped from automatic choice (accent); it sings only when a score names it.
- Limits on this machine: one compute process at a time, 2 threads (neural.py sets them itself; `NEURAL_THREADS=n` overrides), `nice -n 10`, check `memory_pressure | tail -1` first.
- Automatic body-to-voice: women -> azure (then leona), men -> tiger (then canary).

## For other agents: alignment and timing (both exist)

**(a) Exact alignment of a render.** `.venv/bin/python tools/neural.py write scores/NAME.txt --align` writes `sounds/NAME/SOUND-v1-1.align.json` beside each wav:
`{score, sound, wav, sr, bpm, key, seconds, takes: [{take, line, at, text, voice, seed, gain, pan, controls, onset_ms, phonemes: [{ph, token, start, end, note, syllable, word, vowel}], notes: [{start, end, midi}], pitch: {start, hop, midi: [...]}, variance: {breathiness: [...], ...}}]}`.
Times are seconds in the written wav. `ph` is ARPAbet (plus SP silence, AP breath, AX the weak "uh"); `note` is the written MIDI note under the phoneme; `pitch.midi` is the curve fed to the voice (semitones, one value every `hop` s from `start`); `onset_ms` is what the timing check heard for each syllable. From Python: `import neural; x, lead, err = neural.timed(syl, "tiger", seed); a = neural.aligned(neural.perform.last, t0)`.

**(b) Vowel onsets of ANY wav against a score.** `.venv/bin/python tools/neural.py timing FILE.wav scores/NAME.txt [SOUND] [shift=SECONDS] [--json]` prints each word with the ms its vowel starts after (+) or before (-) the written beat, then `vowels start +3 ms from the beat, spread 12 ms (10 of 11 measured)`. The wav must begin at the score's beat 0 (as vocal.py, neural.py and own.py write them); `shift=` if it begins later. From Python: `neural.timing(path_or_array, score, sound=None, shift=0.)` -> `{rows: [(word, written_s, ms or None)], mean, spread, measured, of}`; `neural.starts(x, [(time, length, onset_consonants)])` is the detector (level between 500 and 4000 Hz coming within 6 dB of the vowel's own level, 3 dB after l r w y h). Against DiffSinger's known phoneme boundaries it reads mean 0 to 2 ms, spread 10 to 16 ms on native voices; syllables with no dip before the vowel are reported as not measurable.

## Timing controls (done)

`write` prints the measured timing per sound. `tight=1` (default) sings a phrase, measures every vowel, and sings it again with the differences removed (kept only if closer): scores/grid.txt went from spread 23/18/11 ms to 8/12/6 ms. `tight=0` sings once. `push=MS` moves every vowel late or early; a take's `late=` moves the whole take. Controls can follow a `#` at the end of an `@` line for that phrase only (`@4 hold:A4:1 ... # push=-10 tight=0`).

## Held notes (done, on by default: `life=1`, `rate=5.4`)

Measured on 30 held notes of the dry singers in `singers/` against DiffSinger renders: the pitch models give vibrato (but uneven: one note 100 cents each way, the next 8 cents and dead; at 5.9 Hz where singers are at 4.8 to 5.9), loudness moves 2.5 dB inside a held note where singers move 5, it beats 0.4 dB with the vibrato (singers 0.7 to 1.0), brightness moves 1.3 dB (singers 4.7).
`life` works on notes over half a second: vibrato slowed to `rate`, faint vibrato brought up to about 25 cents and wobble over 52 calmed, small at the start of the note and deepening; the note's own loudness shape made larger plus a swell, a slow waver and a beat with the vibrato; brightness follows loudness and vibrato and wanders (done on the mel spectrum before the vocoder); on azure also breath at the note's edges and tension with loudness. `life=0` is the model untouched; up to 2.

## Fast tempo

Consonant lengths barely change between 90 and 160 BPM (the duration model keeps them); what shrank was short vowels: at 140 BPM an eighth note is 214 ms and "the" before "light" kept a 58 ms vowel next to a 151 ms L. Now the vowel keeps half of a short note (up to 130 ms) and the consonants give way. The transposed key (C minor, +3) pushes women's voices high, which is the other half of "sounds sped up": listening files in both keys are in ~/Downloads.

## Ranges

`voices` prints each voice's comfortable range and `write` prints a `!` line when a take leaves it. Measured (`neural.py range VOICE`, 25 renders, heavy: do not run while others compute): tiger A#2 to F4, azure D3 to B5. canary (A2 to F4) and leona (F3 to G5) are estimates until measured.

## What the person said

DiffSinger chiaki 3/5 on the high line, 1/5 on the low man's line (out of its range). "Better, but can we get steerable results, aligned with BPM?" So timing and steering are the point now.

## Next steps (in order)

1. Teacher clips for the studio's own model: `tools/teach.py` (being written): varied English lines by azure, leona, tiger, canary into `models/own/data/extra/T-VOICE/` in the data contract of research/voice/notes/own.md, resumable, slow in the background.
2. Measure leona and canary ranges when the machine is free (`neural.py range leona canary`).
3. Held notes: the person has to hear the before/after pairs in ~/Downloads ("neural test - DiffSinger_tiger_held_notes_BEFORE / AFTER").
