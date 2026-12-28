# Voice research report

The goal: sung vocals that sound like a person, for men and women and many different voices, steered note by note from a written score and sitting on a track's tempo. This report is kept current as the work goes: what was tried, what a listener said, what was decided and why. Each approach also keeps running notes in `notes/`, written as it goes.

The rule for every entry: a person's ears outrank every score. Takes are lined up on the auditions page (`./nightingale audition`) and rated from 1, a robot, to 5, a person.

## Where things stand (2026-12-27, 41 takes rated)

| What was heard | Rating | In the listener's words |
| --- | --- | --- |
| Studio recordings of real singers (VocalSet) | 5 | |
| The same singers passed through a neural sound generator only (BigVGAN-v2, pc-nsf-hifigan) | 5 | one take "staticy and skipping", not found by measurement |
| DiffSinger community voices singing our score (Azure, Leona, Tiger; a hook, soft, belted, a second melody, a man) | 4 | |
| The DiffSinger hook sung again in a real singer's tone (Seed-VC) | 4 | "pretty good, staticy though" |
| Voices invented from a description (Qwen3-TTS VoiceDesign), speaking | 4 | "didn't sing it, but voice is good" |
| DiffSinger on lines that end in a long held note | 3 | "end note hold is too monotone and SLIGHTLY robotic" |
| DiffSinger at 140 BPM | 3 | "sounds a bit just sped up" |
| DiffSinger inside a house beat | 3 | "some static, volume is too low for the track" |
| The invented voices singing (Seed-VC on a DiffSinger performance) | 2 to 3 | "a little roboticy and skipping sometimes", "sounds like it's generated", and the accent of the performance voice carried over |
| Our own model after 12,000 training steps, two women only in its data | 2 to 3 | "great direction, too soft and doesn't finish the consonants at the end of words", "way muddier" |
| The hand-built voice sung again in a real singer's tone (Seed-VC) | 2 to 3 | "super super roboticy", "super staticy" |
| SoulX-Singer (copies the voice in a short recording) | 2 | "very robotic" |
| ACE-Step song model, raw output | 2 | "there's music in the background, no lyrics were pulled out, lyrics were good" |
| The hand-built voice (a larynx and mouth written as code) | 1, then 2 after five rounds of fixes | "insanely robotic and not human whatsoever" |
| The hand-built voice through a neural sound generator | 1 | |
| DiffSinger on a line below the voice's range | 1 | |

## Decisions

1. **Ratings from a person are the ground truth.** Our own defect checker (`tools/ear.py`) scored the hand-built voice 93 to 100 while the listener called it a robot. Nothing is reported as good from measurements alone.
2. **The hand-built voice is ended.** Five rounds of fixes moved it from 1 to 2. A source and filter set by hand does not sound human, and a neural sound generator on top does not change that (1 of 5). Its score format, score parser and phoneme tables stay: every other engine sings the same scores.
3. **The song model is ended** (`tools/muse.py`, ACE-Step 1.5). It writes its own melody, so it cannot be steered note by note, and it could not sing without a backing. What it did show: asked for 128 BPM it gave 127.2 to 128.3 in 7 of 10 takes, the asked key in 8 of 10, and a whole pass of the lyric in only 3 of 10.
4. **SoulX-Singer is ended.** Rated 2 twice.
5. **The listening model is paused** (`tools/listener.py`). The one model that ran (LFM3-Audio 2B) agreed only weakly with the ratings on 17 takes (rank agreement +0.35 to +0.43), gave 99 of 100 to a take rated 2, and called every hand-built render human. Its A/B answers follow position, not sound.
6. **Our own singing model is the main bet** (`tools/own.py`). After 12,000 steps on five hours of two singers it was already rated 2 to 3 and called "great direction". We own every input, so every control can reach the score. DiffSinger stays as the bar to beat (4 of 5) and becomes its teacher.
7. **Studio singers are the base, house vocals are the flavour, and house is weighted up.** The listener first asked for house acapellas only, then settled it: studio singers are fine as the base that teaches words and notes, and more house should go in so the model takes on that flavour. The plan: a style input the model can be pushed along at render time, house clips sampled at a raised share, and a short house-only fine-tune kept as its own checkpoint, so "neutral" and "house" can be heard side by side. Sources: voices separated from the listener's own music library with an off-the-shelf open-source separator, and openly licensed acapellas. A clip is used only when a checker, validated on mixes where the true voice is known, says it holds the voice and nothing else, and the listener confirms a sample by ear.
8. **Steering is its own layer** (`tools/steer.py`), working on scores, rendered takes and songs, so it serves whichever engine sings: follow a song's tempo, key, swing and groove, measure every syllable against the beat and correct it in a loop, harmonies and doubles, placing the vocal in a song.
9. **Changing the singer of a finished take stays** (`tools/skin.py`, Seed-VC), because it kept a 4 at 4. It is not used until its static is gone.
10. **A voice in front gets `lead=1` in a song.** The master was turning the voice's range down 5.7 dB to make a sparse beat match its balance target. It now measures the band without the lead.
11. **Hard limits on every background job.** The listener's computer nearly locked up (load 26 on 12 cores, 20 GB of swap): the song model's last run held 19 GB. Each agent now runs one job at a time on a few threads and a few GB, checks free memory first, and ended approaches are stopped outright.

## What works

- **Singing a written score with a neural singer.** On a four-bar hook at 128 BPM: notes typically 8 cents from the written pitch, words fully understood by speech-to-text on five of seven takes, and the same score sung soft, belted, to a different melody, by a man, and at another tempo and key on request.
- **Neural sound generators are transparent.** Real singers through BigVGAN-v2 or pc-nsf-hifigan are rated the same as the originals. The sound generator is not the weak part of any chain. The performance fed to it is.
- **A neural performance survives a change of singer.** Seed-VC on a DiffSinger take kept its rating.
- **Describing a voice in words** gives a liked speaking voice.
- **Training our own model on a laptop.** A 6.7 million weight acoustic model with a rectified-flow decoder, a published sound generator driven by our own pitch curve, intelligible from its smooth output within hours.
- **The auditions page.** Loudness-matched playback, a rating and a note per take. Forty-one ratings in one evening steered every decision above.

## What does not work

- **Anything built on the hand-built voice.** A robotic performance stays robotic through every later stage.
- **Predicting the listener with a machine.** The trained judge (`tools/judge.py`) forecast the Seed-VC takes highest, at 4.0 to 4.5, and they were rated 2 to 3. It forecast the DiffSinger takes at 2.1 to 3.3 and they were rated 4. It tells real from hand-built almost perfectly and still cannot rank neural takes. It is being retrained on all the ratings with measures of how a performance moves over seconds, and its forecasts are frozen before each rating so its accuracy stays honest.
- **Timing left to the model.** Syllables start 10 to 34 ms ahead of the beat on average with 31 to 46 ms of spread (by a rough detector). Close, not locked.
- **Long held notes and fast tempos** on the neural singer: holds are too still, and at 140 BPM consonants are squeezed with everything else.
- **A voice outside its range** falls apart. Ranges have to be checked before a take is made.
- **Seed-VC adds static**, noted on every take that went through it. No clicks, dropouts or clipping were found in the files, so it is noise riding on the voice.
- **English from a multilingual voice.** The accent carries into the singing and through a change of singer.

## Every approach

| # | Approach | Tool | State |
| --- | --- | --- | --- |
| 1 | Words cut from recordings of real singers | `tools/sing.py` | works, but only the words and notes those singers sang. "Too choir-like" |
| 2 | Hand-built larynx and mouth | `tools/throat.py`, `tools/vocal.py` | ended (decision 2) |
| 3 | Defect detectors | `tools/ear.py` | catches scratches, clicks and frozen notes. Not a measure of humanness |
| 4 | Vocal chain: de-ess, level, tone, doubles, space, ad-lib effects | `tools/booth.py` | measured, first take in front of the listener |
| 5 | A judge trained to tell real from built | `tools/judge.py` | does not predict the listener yet. Now also the scoreboard for our own model |
| 6 | Mouth shapes measured from real singers | `tools/voicebox.py`, `tools/mimic.py` | ended with the hand-built voice |
| 7 | Neural singer from our score: DiffSinger voices | `tools/neural.py` | the bar at 4 of 5, and the teacher. SoulX-Singer ended |
| 8 | Change the singer of a finished take: Seed-VC | `tools/skin.py` | kept, static to fix |
| 9 | Song model: ACE-Step | `tools/muse.py` | ended (decision 3) |
| 10 | Our own singing model | `tools/own.py` | the main bet, in training |
| 11 | Voices from a description, and an index of real singers | `tools/cast.py` | speaking voices liked. Now indexing the real singers our model learns from |
| 12 | A model that listens and says what is wrong | `tools/listener.py` | paused (decision 5) |
| 13 | Auditions page | `./nightingale audition` | in daily use |
| 14 | House vocals as training data, and an aligner | `tools/corpus.py`, `tools/align.py` | starting |
| 15 | Steering and matching a track | `tools/steer.py` | starting |

## How a test is judged

1. The person listens on the auditions page and rates each take. Their words are recorded as they wrote them.
2. Speech-to-text: are the words understood, and are the last consonants of words there?
3. Pitch against the score, in cents. Syllable starts against the beat, in milliseconds.
4. The trained judge and `tools/ear.py`, as hints only, until they have been shown to predict step 1.

## Open questions

- What makes a held note live: vibrato that starts late and grows, slow drift, loudness and breath that move inside the note. These should be learned from singers, not set by rule.
- How house singers place syllables against the beat. The house vocals are being labelled with each syllable's position on the track's beat grid to answer it.
- How much teacher data (DiffSinger renders with exact alignment) helps our model's words and gives it men's voices before enough real men are in the data.
- Whether separated vocals are clean enough to teach tone, or only pitch, timing and expression.

## Notes

- Hugging Face can be unreachable on some networks. `HF_ENDPOINT=https://hf-mirror.com` and modelscope.cn serve the same files.
- Model weights, datasets and their environments live in `models/`, which is never committed. Neither is any audio.
- Real singers' recordings are used for measurement and training only. Their audio never goes into an output as it is.
