# Neural singing (tools/neural.py): final state

Read this first if you pick the work up. Paths are repo-relative. Models live in `models/svs/` (gitignored).

**Decision (12-27):** the neural singer is frozen. The listener rated every DiffSinger take 4 of 5 and said it is as good as it will get; all effort goes to the studio's own model (`tools/own.py`). The neural singer stays as the bar to beat and as the **teacher**: `tools/teach.py` makes sung clips with exact timings for the own model to learn from. No more features or listening files here.

## What it is

`tools/neural.py` sings the scores of `tools/vocal.py` (same score format, same file names, 44.1 kHz stereo 24-bit, a file starts at beat 0 of its score) with **DiffSinger voicebanks** in OpenUtau format, run directly with onnxruntime from the repo `.venv` (no OpenUtau). Each bank has a duration model, a pitch model, sometimes a variance model (breath, tension, voicing), an acoustic model and a vocoder. The score decides the words, notes and beats; the models decide how a singer would move between them.

    .venv/bin/python tools/neural.py voices                                  # voices, languages, comfortable range, colours, controls
    .venv/bin/python tools/neural.py write scores/first.txt                  # every sound of a score -> sounds/first/SOUND-v1-1.wav
    .venv/bin/python tools/neural.py write scores/first.txt --voice tiger    # one voice for every take
    .venv/bin/python tools/neural.py write scores/first.txt --align          # also SOUND-v1-1.align.json (see below)
    .venv/bin/python tools/neural.py timing FILE.wav scores/NAME.txt [SOUND] # vowel starts of any rendering against the written beat
    .venv/bin/python tools/neural.py try "hold me close" azure/GLOW A4 breath=3
    HF_HUB_OFFLINE=1 .venv/bin/python tools/neural.py judge first            # speech-to-text on what was written

A voice is a bank (`tiger`), a colour of it (`tiger/disco`, `azure/GLOW`) or a blend (`azure/AURA:0.6+CORE:0.4`). Bodies of a score are mapped to voices automatically: women to azure, men to tiger. A comment line in the score chooses otherwise (vocal.py ignores it): `# neural ana = azure/GLOW breath=2`, `# neural * = tiger` for every body. Controls after a `#` at the end of an `@` line hold for that phrase only.

Controls (`key=value` on the command line, the `# neural` line or the phrase): `push` (ms, every vowel later or earlier), `tight` (0 to 1, how hard measured timing is corrected), `gender` (throat size), `breath`, `tension`, `voicing` (azure only: it is the only bank with a variance model), `speed` (how fast consonants are), `tune`, `vib`, `air` (breaths in rests), `life` and `rate` (held notes), `steps`, `depth`, `pitch=model|curve|notes|BANK` (who draws the pitch: the bank, vocal.py's performer, the bare notes, or another bank's pitch model). Takes keep their own `seed pan gain late harm oct`.

It uses 2 processor threads unless `NEURAL_THREADS=n` says otherwise. About 7 to 10 s to sing an 8 s phrase at 2 threads; 3 to 6 s at full speed.

## Voices (models/svs/voices/NAME; archives in models/svs/dl)

| voice | from | what | comfortable range | measured on scores/first.txt (words heard / ear.py score) |
| --- | --- | --- | --- | --- |
| azure | github agentasteriski/azurecobaltsynth DS_v0.4.28 | woman; colours CORE BELT GLOW DUSK OPEN AURA MASK; breath, voicing, tension; takes all of `gender`. Needs `models/svs/vocoders/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02` (installed) | D3 to B5 measured, but words are only understood up to about E5 | 100% / 91 (93 with `life`); BELT 74 (scratchy) |
| leona | github lottev1991/LotteV-Voicebank-Update-Repo v0.0.1b-leona | English woman; colours Core CatNip CatNap | F#3 to B4 measured | 100% / 93 |
| tiger | github spicytigermeat/tiger_diffsinger v106 | English man; colours fresh disco electric vinyl glam mystic royal (royal 77, electric loses words) | A#2 to F4 measured | low line 100% / 92; "hold me close" an octave down 100% / 100 |
| canary | github spicytigermeat/canary_diffsinger v106 | English man; colours arc spark voltage | about A2 to F4 (not measured) | 100% / 87 |
| chiaki | github chiakich/OpenUtau-chiaki v1.4.0 | multilingual; **not chosen automatically**: the listener heard its accent in English | not measured | 100% / 91 high, fails low |

On the grid hook (`scores/grid.txt`, 128 BPM, A4 to C5): azure words 100%, ear.py 85, vowels -4 ms from the beat (spread 19); leona words 84% ("hold me" misheard, the line sits at the top of her range), ear.py 94, +2 ms (spread 5). So: **azure for that hook** (words, range, and the only one with breath and tension), leona where the line stays under B4 and a steadier tone is wanted.

`voices` prints the range and `write` prints a `!` line when a take leaves it. `neural.py range VOICE` measures one (25 renders: heavy, only on a free machine).

## For other agents: alignment and timing

**Exact alignment of a render.** `.venv/bin/python tools/neural.py write scores/NAME.txt --align` writes `sounds/NAME/SOUND-v1-1.align.json` beside each wav:
`{score, sound, wav, sr, bpm, key, seconds, takes: [{take, line, at, text, voice, seed, gain, pan, controls, onset_ms, phonemes: [{ph, token, start, end, note, syllable, word, vowel}], notes: [{start, end, midi}], pitch: {start, hop, midi: [...]}, variance: {breathiness: [...], ...}}]}`.
Times are seconds in the written wav. `ph` is ARPAbet (plus `SP` silence, `AP` breath, `AX` the weak "uh"); `note` is the written MIDI note under the phoneme; `pitch.midi` is the curve that was fed to the voice (semitones, one value every `hop` seconds from `start`); `onset_ms` is what the timing check heard for each syllable against the written beat. With `tight` above 0 the phonemes are where they were sung after correction, so a vowel may be written a few ms off its beat on purpose. From Python: `import neural; x, lead, err = neural.timed(syl, "tiger", seed); a = neural.aligned(neural.perform.last, t0)`.

**Vowel onsets of any wav against a score.** `.venv/bin/python tools/neural.py timing FILE.wav scores/NAME.txt [SOUND] [shift=SECONDS] [--json]` prints each word with the ms its vowel starts after (+) or before (-) the written beat, then `vowels start -2 ms from the beat, spread 26 ms (10 of 11 measured)`. Whatever engine made the wav; it must begin at the score's beat 0 (as vocal.py, neural.py and own.py write them), or give `shift=`. SOUND defaults to the one the file is named after. From Python: `neural.timing(path_or_array, score, sound=None, shift=0.)` returns `{rows: [(word, written_s, ms or None)], mean, spread, measured, of}`; `neural.starts(x, [(time, length, onset_consonants)])` is the detector (level between 500 and 4000 Hz coming within 6 dB of the vowel's own level, 3 dB after l r w y h). Against known phoneme boundaries it reads within 2 ms on average, spread 10 to 18 ms; single syllables after l or h can read 40 to 70 ms off, and a vowel with no dip before it is reported as not measurable (`?`). `timing` drops readings over 150 ms; `write`'s own report drops those over 70 ms, so the two can differ on the same file.

Importing `neural` has no side effects beyond setting thread counts.

## What was built and measured

- **Timing.** `write` prints the measured timing of every sound. `tight=1` (default) sings a phrase, measures every vowel, and sings it again with the differences removed (kept only if closer): on `scores/grid.txt` the spread went from 23/19/18/11/18 ms to 8/21/12/6/12 ms, mean within 7 ms. `push=MS` moves every vowel; a take's `late=` moves the whole take.
- **Held notes** (`life=1` by default, `rate=5.4`; `life=0` is the model untouched). Against 30 held notes of the dry singers in `singers/`, the models' held notes moved too little: loudness 2.5 dB (singers 5), beat with the vibrato 0.4 dB (singers 0.7 to 1), brightness 1.3 dB (singers 4.7), vibrato uneven from note to note. `life` reshapes notes over half a second: vibrato slowed to `rate`, faint vibrato raised to about 25 cents and wobble over 52 calmed, small at first and deepening; loudness swell, waver and beat; brightness following. Measured after: tiger vibrato 17 to 37 cents, brightness movement 2.0 to 3.8 dB, beat 0.5 to 0.8 dB; azure loudness 2.4 to 3.7 dB, brightness 1.0 to 1.5 dB; timing and words unchanged. **The listener heard no difference** (before 4, after 4 with one 3).
- **Fast tempo.** The duration models keep consonant lengths between 90 and 160 BPM; what shrank was short vowels (at 140 BPM "the" kept 58 ms of vowel beside a 151 ms L). Now a vowel keeps half of a short note (up to 130 ms) and consonants give way. Azure and tiger at 140 BPM in A minor were rated 4: the earlier "sounds sped up" was the chiaki voice and the key change to C minor.
- **Pitch.** Median error 0 to 10 cents on every voice measured.

## What the listener rated (1 a robot, 5 a person)

Every DiffSinger take with azure, leona, tiger or canary: 4, including the grid hook, the two-voice stack and 140 BPM. Earlier 3s: tiger and canary on "life is but a dream" (the end hold "too monotone and slightly robotic") and chiaki at 140 BPM. chiaki on a man's low line: 1 (out of its range). SoulX-Singer: 2, twice ("very robotic").

## Limits as it stands

- `gender` only works fully on azure. tiger turns to noise from about 0.35 and canary and leona were never proven, so neural.py holds every voice but azure to 0.15. (Until 12-27 the control was also five times too strong; values in old notes are not comparable.)
- Azure sings up to B5 but words are lost above about E5. No bank has an `energy` control.
- Brightness inside azure's held notes still moves less than a singer's (1.5 dB against 4.7).
- English only through cmudict (`tools/phones.py`); an unknown word must be spelled in sounds, as in vocal.py.
- **Dropped:** SoulX-Singer (zero-shot, sings in the voice of any recording; `models/svs/soulx/`). Its code path remains (`--voice` with a singer in `singers/` or a `.wav`) but nothing starts it otherwise and `voices` no longer lists it. huggingface.co was blocked while this was built; everything came from github.com and modelscope.cn.

## Teacher clips for the own model (tools/teach.py)

    .venv/bin/python tools/teach.py make 3000     # write every clip from 0 to 2999 that is not there yet (stop and start at will)
    .venv/bin/python tools/teach.py check 20      # a sample: lengths, sounds, words, vowel starts in the audio against the sidecar
    .venv/bin/python tools/teach.py count         # clips, hours and words understood per voice and colour
    .venv/bin/python tools/teach.py plan 123      # what clip 123 is, without singing it
    .venv/bin/python tools/teach.py again         # sing the clips of data-record/teacher.jsonl again, after the data was deleted

**Where.** Clips go to the folder `tools/own.py` reads extra clips from (teach.py reads that path out of own.py's source; now `TEMPORARY/own/data/extra/`, also reachable as `models/own/data/extra/`), as `T-azure/`, `T-leona/`, `T-tiger/`, `T-canary/`, each clip `tNNNNN.wav` (mono 44.1 kHz 16-bit, 4 to 10 s, 0.5 s before the first beat) with `tNNNNN.json` beside it. `TEACH_OUT=folder` writes elsewhere for trials.

**Sidecar** (the data contract of `research/voice/notes/own.md`): `ph` (the 39 ARPAbet sounds, `SP`, `AP`; a vowel over two notes is written once per note), `ph_durs` (seconds, adding up to the clip), `notes` (written MIDI note under each sound, 0 for rests), `words` (word number of each sound), `source: "teacher"`, `tier: "dry"`, `bpm`, `beat0` (the first vowel is on a beat), `key`, `lang: "en"`, `text`, sometimes `tech: ["breathy"]`, and `teacher: {model, voice, controls, line (the score line), kind, n, pitch_hop, pitch_midi (the curve fed to the voice), words_heard (0 to 1, by speech-to-text), heard}`. Filter on `teacher.words_heard` if only well-understood clips are wanted.

**What varies** (clip N is decided by its number alone): tempo 80 to 150 BPM (most between 100 and 150, a third on 120 124 126 128 130 140); any key, 70% minor; a melody that walks the scale anywhere in the voice's comfortable range (azure capped at E5); four kinds of line: `hook` (one of about 120 short house phrases, often repeated whole or by its tail), `fast` (sixteenths and eighths: syllables down to 0.1 s), `hold` (endings held 2 to 4 beats), `ends` (words picked by their last sound, each of the 23 final consonants in turn, each phrase ending into a rest); rests of half a beat to two beats; some syllables over two notes; accents; the bank's colours; consonant speed; on azure also throat size, breath and tension. Voices alternate every 5 clips.

**Checked on the first 20** (5 per voice, 81 to 150 BPM): all 20 pass own.py's prep step (`_prep_one`, the function `own.py prep` runs) with no skip, stored as source `teacher` under singers `T-...`; sounds, lengths, notes and word numbers agree; durations add up to the audio within 1 ms; vowels heard in the audio start -2 ms from the sidecar, spread 18 ms (222 vowels: the detector's own noise); speech-to-text understood 80% of the words, 3 clips under 60%, all of them lines of unrelated words ("my down one flame wrong your strong" heard as "might someone flame wrong, you're strong"). Two faults were found and fixed first: throat-size changes turned tiger and canary to noise (only azure gets them now), and azure above E5 was not understood (capped).

**The job running now** (started 12-27 23:05): one process, 2 threads, low priority, about 2 GB, pauses while under 30% of memory is free, restarts itself if it passes 2.5 GB. Target 3,000 clips: about 7 hours of audio, about 8 hours to make at 350 to 400 clips an hour.

- progress: `TEMPORARY/own/data/teacher/progress.json` (target, written, hours, clips per voice, words understood, clips per hour, last clip, `running`), log beside it in `make.log`
- stop: `pkill -f "teach.py make"` (safe at any moment)
- resume, or raise the target: `nohup nice -n 10 .venv/bin/python tools/teach.py make 3000 >> TEMPORARY/own/data/teacher/make.log 2>&1 &`
- record: `data-record/teacher.jsonl`, one line per clip (voice, score line, tempo, key, seed, settings, seconds, date): enough for `teach.py again` to sing the same set after the data is deleted (tried on one clip: same sounds, durations and notes, audio within -42 dB of the first)
- when a run ends it adds its own line to `research/voice/LOG.md` (clips, hours, voices, words understood)
- run `python tools/own.py prep` (or its loop) to analyse new clips; teach.py does not start it
