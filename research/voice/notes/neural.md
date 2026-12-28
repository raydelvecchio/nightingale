# Neural singing (tools/neural.py): final state

Read this first if you pick the work up. Paths are repo-relative. Models live in `models/svs/` (gitignored).

**Decision (12-27):** the neural singer is frozen. The listener rated every DiffSinger take 4 of 5 and said it is as good as it will get; all effort goes to the studio's own model (`tools/own.py`). The neural singer stays as the bar to beat and as the **teacher**: `tools/teach.py` makes sung clips with exact timings for the own model to learn from. No more features or listening files here. One change since, for the teacher only (12-28): the control `keep`, whose default leaves every rated take as it was.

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

Controls (`key=value` on the command line, the `# neural` line or the phrase): `push` (ms, every vowel later or earlier), `tight` (0 to 1, how hard measured timing is corrected), `gender` (throat size), `breath`, `tension`, `voicing` (azure only: it is the only bank with a variance model), `speed` (how fast consonants are), `keep` (the share of a short note its vowel keeps; 0.5 as the listener rated it, a third only in the teacher's run clips: see the last section), `tune`, `vib`, `air` (breaths in rests), `life` and `rate` (held notes), `steps`, `depth`, `pitch=model|curve|notes|BANK` (who draws the pitch: the bank, vocal.py's performer, the bare notes, or another bank's pitch model). Takes keep their own `seed pan gain late harm oct`.

It uses 2 processor threads unless `NEURAL_THREADS=n` says otherwise. About 7 to 10 s to sing an 8 s phrase at 2 threads; 3 to 6 s at full speed.

## Voices (models/svs/voices/NAME; archives in models/svs/dl)

| voice | from | what | comfortable range | measured on scores/first.txt (words heard / ear.py score) |
| --- | --- | --- | --- | --- |
| azure | github agentasteriski/azurecobaltsynth DS_v0.4.28 | woman; colours CORE BELT GLOW DUSK OPEN AURA MASK; breath, voicing, tension; takes all of `gender`. Needs `models/svs/vocoders/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02` (installed) | D3 to B5 measured, but words are only understood up to about E5 | 100% / 91 (93 with `life`); BELT 74 (scratchy) |
| leona | github lottev1991/LotteV-Voicebank-Update-Repo v0.0.1b-leona | English woman; colours Core CatNip CatNap | F#3 to B4 measured | 100% / 93 |
| tiger | github spicytigermeat/tiger_diffsinger v106 | English man; colours fresh disco electric vinyl glam mystic royal (royal 77, electric loses words) | A#2 to F4 measured | low line 100% / 92; "hold me close" an octave down 100% / 100 |
| canary | github spicytigermeat/canary_diffsinger v106 | English man; colours arc spark voltage | about A2 to F4 (not measured) | 100% / 87 |
| chiaki | github chiakich/OpenUtau-chiaki v1.4.0 | multilingual; **not chosen automatically**: the listener heard its accent in English | not measured | 100% / 91 high, fails low |
| triton | github spicytigermeat/triton_diffsinger v106 (added 12-28 by `[scout]`) | English man, by the maker of tiger and canary; colours gale deluge tempest flurry (tempest is the dependable one: gale and flurry lost a word on the grid hook, deluge had unclear vowel starts). **Not chosen automatically** until the listener has rated it | A#2 to G4 measured | grid hook in the man's octave, tempest: 100% / 100; the listener's sentence: 100% / 94 |
| apollo | sites.google.com/view/cabaretike/downloads/apollo-diffsinger, Apollo DS 1.0 (TENSION) (added 12-28 by `[scout]`) | Brazilian baritone, Portuguese first: English with an accent; colours Apollo legacy soft hard bass whisper; breath, voicing, tension. **Ships no pitch model**: with plain notes it measured as machine pitch, so neural.py lends it tiger's pitch movement (`LEND`; `pitch=canary` picks another lender). **Not chosen automatically** | A#2 to D#4 measured | grid hook, hard: 100% / 93; the listener's sentence, hard: 100% / 100 |
| nishiren | github Gardanana/Nishiren-AI-Diffsinger v2.1 Legacy (added 12-28 by `[scout]`) | contralto, recorded in English and Japanese; colours Standard Sweet Soft Power Emotional Screamo 2P; breath, voicing, tension. Its terms forbid using it as the input of a voice changer: never the performer of a re-recorded take. **Not chosen automatically** | G#2 to G4 | grid hook, Power: 100% / 86; the listener's sentence: 89 to 100% / 67 to 68 (loudness lurches) |
| liee | github julieraptor/DIFFSINGER-LIEE-Immortal-Idol MM2.8 (added 12-28 by `[scout]`) | Filipino singer, husky alto, about 97 hours recorded in English, Tagalog, Spanish and more; one colour; tension. Its phoneme set renames English sounds (v is w, w is L, t is t0, d is d0, r is r0, l is ll, y is j): neural.py reads the `replacements` of the voice's own `dsdict-en.yaml` when the plain names fail. **Not chosen automatically** | not measured | grid hook: 100% / 71 high, 85 an octave down; the listener's sentence: 100% / 72 to 73 |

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

The frozen singer's remaining job: sing lines whose labels are exact (every sound, its length, its note), dry, for `tools/own.py` to learn from. Three kinds of clip, named apart so each can grow:

| Kind | Files | What it is | State on 12-28, 04:00 |
| --- | --- | --- | --- |
| `house` | `hCLIP`, second pass `hCLIP-2` | a labelled house line sung again: the words, syllable starts, lengths and notes of one clip of `TEMPORARY/steer/labels/library.jsonl`, moved into the teacher's range | in volume: the one job running (46 clips at 04:15) |
| `runs` | `rNNNNN` | made-up club lines whose light syllables run on sixteenths, rhythm and moves drawn from the records' counts in `models/steer/lines.json` | 41 kept; filler only, when no house line waits |
| general | `tNNNNN` | made-up house-style lines: `hook`, `fast`, `hold`, `ends` | 712 clips, 1.6 h, 80% of words understood; resting |

    .venv/bin/python tools/teach.py mix house:100000:60 runs:600:0    # the job: each kind in turn, KIND:TARGET:STEP (STEP 0: filler, only when the kinds before it have nothing to write)
    .venv/bin/python tools/teach.py make 3000                        # one kind alone: general clips 0 to 2999 that are not there yet (also --kind runs, --kind house)
    .venv/bin/python tools/teach.py check 20 [--kind runs|house]     # a sample: lengths, sounds, words, vowel starts in the audio against the sidecar
    .venv/bin/python tools/teach.py count                            # clips, hours and words understood per voice, colour and kind
    .venv/bin/python tools/teach.py plan 123 [--kind runs|house]     # what clip 123 is, without singing it
    .venv/bin/python tools/teach.py again                            # sing the clips of data-record/teacher.jsonl again, after the data was deleted

**Where.** Clips go to the folder `tools/own.py` reads extra clips from (teach.py reads that path out of own.py's source; now `TEMPORARY/own/data/extra/`), as `T-azure/`, `T-leona/`, `T-tiger/`, `T-canary/`, each clip a `.wav` (mono 44.1 kHz 16-bit, 3 to 11 s, 0.5 s before the first vowel) with a `.json` of the same name. `TEACH_OUT=folder` writes elsewhere for trials (with `TEACH_FLOOR=0` to keep every clip).

**Sidecar** (the data contract of `research/voice/notes/own.md`): `ph` (the 39 ARPAbet sounds, `SP`, `AP`; a vowel over two notes is written once per note), `ph_durs` (seconds, adding up to the clip), `notes` (written MIDI note under each sound, 0 for rests), `words` (word number of each sound), `source: "teacher"`, `tier: "dry"`, `bpm`, `beat0`, `key`, `lang: "en"`, `text`, sometimes `tech: ["breathy"]`, and `teacher: {model, voice, controls, line (the score line), kind, id, keep (which vowel rule the clip was sung with: 0.5 the vowel keeps half of a short note, 0.3334 a third and the consonants take up to real singers' lengths), pitch_hop, pitch_midi (the curve fed to the voice), vowel_starts, words_heard (0 to 1, by speech-to-text), heard}`. Run clips add `runs`, `cap`, `sounds_per_second`, `on_sixteenths`; house clips add `from` (the clip the line came from), `pass` (1 or 2), `shift` (semitones moved), `given_time`, `dropped`, `source_starts`, `use`. own.py's prep step takes all three kinds (tried on 20 general, 2 house and 2 run clips: analysed, no skip).

**A sample of what is in the folder** (`check`, 12-28 03:56): 10 house clips, no fault, words 92%, vowels heard in the audio -5 ms from the sidecar (spread 19 ms, the detector's own noise); 8 run clips, no fault, words 78%, -3 ms (spread 19).

**Every clip is listened to once** (speech-to-text) and the share of words understood is written in the sidecar. A house or run clip under 0.70 is not written (`TEACH_FLOOR`); its name goes to `left-out.jsonl` beside the progress file so it is not sung again. General clips have no floor (16% of them are under 0.60): filter on `teacher.words_heard`.

### House lines sung again (`--kind house`)

Each line of the labels library carries the words, the tempo and, per syllable, where its vowel starts and ends, the sounds before it and its note. teach.py turns that into a score in memory (never a file): every syllable on its own start and length, notes rounded to the semitone, the whole line moved by octaves (or as few semitones as it takes) into the voice's range, rests where the singer rested, lines over 10.5 s cut in two at a rest. A word the dictionary does not know, or labelled with another number of syllables, is left out of the line; a line is left out when under 4 syllables remain, when most notes are missing, or when the tempo is not known. Where a syllable has less time than its sounds need at two sounds a sixteenth, it is given that time and what follows moves later until a rest takes the delay back (a word is dropped instead when the line would fall a quarter second behind). A man's line goes to tiger or canary and a woman's to azure or leona where the clip says which; otherwise the four take turns. When no line waits, every line is sung a second time by a voice of the other sex in its own octave. The library is read again every round, so lines labelled meanwhile are picked up.

**These are lessons only.** They live in `TEMPORARY/` and are never written as a score, never used for a listening file, never played to anyone. What a record says is deleted with the training data: `data-record/teacher.jsonl` keeps, for a house line, only where the lesson came from and how it was sung (clip of origin, kind, pass, voice, tempo, key, seed, settings, semitones moved, seconds, date, share of words heard), never a word or a note of it. The line as sung is kept beside the clips in `TEMPORARY/own/data/teacher/house-lines.jsonl`; `teach.py again` uses it while it exists and says plainly that house lines cannot be sung again once it is gone.

Checked on the first 30 (9 azure, 7 leona, 5 tiger, 9 canary), before volume:

- words understood 87% (middle 93%, 3 clips under 60%; azure 90, canary 90, tiger 89, leona 76), against 84% for general clips of the same voices; with the floor of 0.70, 87% of clips are kept and average 92%
- spacing from one vowel start to the next, in sixteenths of the clip's tempo: the clips p10 0.61, p25 1.33, middle 2.05, p75 2.82; sung again p10 0.88, p25 1.33, middle 2.03, p75 2.77; 76% of spacings within a quarter of a sixteenth of the clip
- the difference is the rule of two sounds a sixteenth: 16% of labelled spacings are under three quarters of a sixteenth, 2% after; 90 of 540 syllables (17%) were given more time, none dropped; 1 line of 29 left out (too short)
- sung with the half rule (a vowel keeps half of a short note), consonants are shorter than real singers' at speed: beside vowels under 90 ms 46 ms in every class (real: unvoiced stop 81, voiced stop 58, fricative 104, nasal 93, liquid or glide 93); beside vowels of 90 to 150 ms 70/81/58/58/58; beside 150 to 400 ms 81/81/81/81/70

**The vowel rule at a third, since 12-28 04:15.** 15 lines were sung both ways (same lines, voices and seeds): words understood 87.5% with the half rule and 86.9% with a third (-0.7 points, standard error 3.7; better in 5 lines, the same in 4, worse in 6; azure 93 and 91, canary 91 and 93, leona 81 and 83, tiger 86 and 82). Consonants beside vowels under 90 ms went from 52/46/46/58/46 to 70/58/70/70/58 ms, beside vowels of 90 to 150 ms from 75/81/64/58/46 to 81/-/104/75/93; one consonant between two short vowels from 46 to 70 ms, the vowel before it from 58 to 35. So house lines are now sung with the rule at a third on notes under 260 ms (`teacher.keep` 0.3334 in the sidecar); the 46 clips written before keep the half rule (`teacher.keep` 0.5). Still short of real singers for fricatives and nasals (70 against 104 and 93): the training agent's fast lines cut from real clips remain the reference for consonants at speed.

### Run clips (`--kind runs`)

Tempo mostly 120 to 132, some 100 to 140. Phrases of club words are built from light chunks that carry runs ("let me see you", "up in the", "you and me on the") landing on a stressed word; three or more light syllables in a row (two sounds each at most, unstressed in the dictionary) become a run of 3 to 8; stressed syllables get an eighth or longer, drawn from the records' spacing counts and placed where the records put stressed syllables; phrase ends are held 1 to 4 beats; the tune uses the records' moves and the notes they favour in the key. Final words take every English consonant in turn. No line of any record is used. Measured on 400 plans before singing: stressed syllables land on the beat 48%, the "and" 34% (records 51 and 33); about 3 runs a clip.

Checked before volume, on scratch clips beside ordinary ones (all in `research/voice/LOG.md`, 12-28 03:20 to 03:54):

- **Words.** Runs with two sounds on every sixteenth (16 sounds a second): 68% understood (30 clips) against 84% for ordinary clips of the same voices. Capping the runs (some run syllables given an eighth) at 14 sounds a second: 73% (15 clips); at 12: 69% (15). So no density reaches 80%, and density is not what loses the words: inside the run clips, words on a sixteenth are heard 70% of the time, on an eighth 72%, longer 74% (only canary loses them on sixteenths: 59 against 76). Lines of club words with no sentence in them are followed less well than ordinary lines at every speed. That is why the house kind above took over, and why run clips have a floor of 0.70 (55% of them pass, averaging 79%).
- **Consonant lengths.** Beside vowels under 90 ms the teacher gave 35 to 58 ms (unvoiced stop 35, voiced 58, fricative 35, nasal 35, liquid or glide 46) where real singers keep 81/58/104/93/93: neural.py lets a vowel keep half of a short note, and consonants share the other half. The `speed` control cannot change that.
- **The rule at a third** (`keep=0.3334`, a control of neural.py used for run clips only; 0.5 everywhere else, so nothing the listener rated changes): on notes under 260 ms each consonant takes up to its real length, the vowel gives way down to a third of the note and never under 40 ms, two consonants share what is left in proportion. On 15 clips: words 70% (71% with the half rule at the same caps; azure fell to 62, leona rose to 74, tiger 74), consonants beside short vowels 81/58/70/75/81, the vowels 46 ms. The voice can sing it and the words hold, so run clips are made this way, capped at 14, 14, 12 sounds a second in turn (uncapped runs fell to 55% with it). House lines followed after their own trial (above).
- Clip N is decided by its number as long as `models/steer/lines.json` does not change (its tables feed the rhythm); the record keeps each line as sung either way.

### General clips

Clip N is decided by its number alone: tempo 80 to 150 BPM (most between 100 and 150, a third on 120 124 126 128 130 140); any key, 70% minor; a melody that walks the scale anywhere in the voice's comfortable range (azure capped at E5); four kinds of line: `hook` (one of about 120 short house phrases plus the club phrases of `models/own/words/house_hooks.txt`, often repeated whole or by its tail), `fast` (sixteenths and eighths: syllables down to 0.1 s), `hold` (endings held 2 to 4 beats), `ends` (words picked by their last sound, each of the 23 final consonants in turn, each phrase ending into a rest); rests of half a beat to two beats; some syllables over two notes; accents; the bank's colours; consonant speed; on azure also throat size, breath and tension. Voices alternate every 5 clips.

Checked on the first 20 (5 per voice, 81 to 150 BPM): all pass own.py's prep step with no skip; sounds, lengths, notes and word numbers agree; durations add up to the audio within 1 ms; vowels heard in the audio start -2 ms from the sidecar, spread 18 ms (222 vowels: the detector's own noise); speech-to-text understood 80% of the words. Two faults were found and fixed first: throat-size changes turned tiger and canary to noise (only azure gets them now), and azure above E5 was not understood (capped). The job that made them ran from 12-27 23:05 to 12-28 03:10 (712 clips) and was stopped for the kinds above; `teach.py make 3000` carries on from clip 712 whenever it is wanted.

### The job running now (started 12-28 03:51)

    nohup nice -n 10 .venv/bin/python tools/teach.py mix house:100000:60 runs:600:0 >> TEMPORARY/own/data/teacher/make.log 2>&1 &

One process, 2 threads, low priority, 1 to 2 GB; it waits while under 30% of memory is free and starts itself again if it passes 2.5 GB. Rounds of 60 house clips (the library read again each round: unsung lines first, then second passes), 20 run clips only in a round where no house line waited; when nothing at all is left it looks again every five minutes and ends after three hours of finding nothing. About 160 clips an hour on the loaded machine of that night.

- progress: `TEMPORARY/own/data/teacher/progress.json` (kind being made, clips and hours per kind and voice, lines read, clips left out under the floor, words understood, clips per hour, last clip, `running`, the resume command); log beside it in `make.log`
- stop: `pkill -f "tools/teach.py"` (safe at any moment); resume with the command above (it only writes what is missing)
- record: `data-record/teacher.jsonl`, one line per clip written. For general and run clips (our own words): voice, score line, tempo, key, seed, settings, kind, seconds, date, enough for `teach.py again` to sing the same set after the data is deleted (tried on one clip: same sounds, durations and notes, audio within -42 dB of the first). For house lines: no words and no notes (see above)
- every action is a `[data]` line in `research/voice/LOG.md`; teach.py adds its own when a kind reaches its first 100 clips and when a job ends
- run `python tools/own.py prep` (or its loop) to analyse new clips; teach.py does not start it
