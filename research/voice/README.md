# Voice research report

The goal: sung vocals that sound like a person, for men and women and many different voices, steered note by note from a written score and sitting on a track's tempo. This report is kept current as the work goes: what was tried, what a listener said, what was decided and why. Each approach also keeps running notes in `notes/`, written as it goes.

The rule for every entry: a person's ears outrank every score. Takes are lined up on the auditions page (`./nightingale audition`) and rated from 1, a robot, to 5, a person.

## Where things stand (2026-12-27, 61 takes rated)

| What was heard | Rating | In the listener's words |
| --- | --- | --- |
| Studio recordings of real singers (VocalSet) | 5 | |
| The same singers passed through a neural sound generator only (BigVGAN-v2, pc-nsf-hifigan) | 5 | one take "staticy and skipping", not found by measurement |
| DiffSinger community voices singing our score (Azure, Leona, Tiger; a hook, soft, belted, a second melody, a man) | 4 | |
| The DiffSinger hook sung again in a real singer's tone (Seed-VC) | 4 | "pretty good, staticy though" |
| Voices invented from a description (Qwen3-TTS VoiceDesign), speaking | 4 | "didn't sing it, but voice is good" |
| DiffSinger on lines that end in a long held note | 3 | "end note hold is too monotone and SLIGHTLY robotic" |
| DiffSinger at 140 BPM | 3, then 4 with native-English voices in the same key | "sounds a bit just sped up" was the multilingual voice and a key change, not the tempo |
| DiffSinger inside a house beat | 3, then 4 once the voice was marked as the lead and set louder | "some static, volume is too low for the track" |
| DiffSinger held notes, with and without a hand-tuned "life" stage | 4 both ways | the stage made no audible difference |
| The invented voices singing (Seed-VC on a DiffSinger performance) | 2 to 3 | "a little roboticy and skipping sometimes", "sounds like it's generated", and the accent of the performance voice carried over |
| Our own model, first version, after 12,000 training steps on about 7 hours of two women and the first clips of one man | 2 to 3 | "great direction, too soft and doesn't finish the consonants at the end of words", "way muddier" |
| The hand-built voice sung again in a real singer's tone (Seed-VC) | 2 to 3 | "super super roboticy", "super staticy" |
| SoulX-Singer (copies the voice in a short recording) | 2 | "very robotic" |
| ACE-Step song model, raw output | 2 | "there's music in the background, no lyrics were pulled out, lyrics were good" |
| The same takes with the voice pulled out by Demucs | 1, one take 3 | "isolation of the voice is horrible", "lots of background sound bleed" |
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
12. **The neural singer is frozen.** Every DiffSinger take sits at 4, and hand-tuning it further changed nothing the listener could hear. It stays as the bar and as the teacher: it generates sung lines with exact timings for our model to learn from. All effort goes to our own model, and the aim is to pass 4, not match it.
13. **A separator is chosen on a truth test, not by habit.** Stems made with Demucs were rated 1 for bleed. Before any house vocal is used, separators are compared on mixes where the true voice is known, and the listener confirms six samples by ear.
14. **Invented people.** Each real recording is re-made a few times with a slightly different throat, so the model meets many more singers than were recorded. This is done for studio clips and house clips alike, and proved by ear first. First round: all altered copies rated 5 (still real people), but only one was heard as someone else, and as a child. Second round, with register, throat, brightness and air changed together: 5 and 4 for moves of about 3 semitones, 3 for 4 semitones down ("too deep for a woman"), and none called the same singer. So an invented person stays within 3 semitones of the original register, with the throat moving the same way and less. The listener then found them too alike ("all women that sound kinda like each other"): the next step is more real singers, men first, invented men, and a full change of sex as its own recipe, proved in a third round.
15. **House gets a very high share.** House clips and their altered copies aim at half or more of every training batch as soon as enough verified clips exist. Studio singers stay as the part that keeps words and notes right.
16. **All the music on this computer feeds the model**, and keeps feeding it: new tracks are picked up, separated, checked and added while training runs.
17. **The web, beyond open licences.** Any file a site offers as a download can be used. Streams are not recorded and protection is not broken, so Spotify is not a source. The listener checks licences before anything is released.
18. **Training data is temporary.** It lives only in `TEMPORARY/` and is deleted when training ends. Where it came from is recorded in [DATA.md](DATA.md).
19. **A log of every data and training action** is kept in [LOG.md](LOG.md).
20. **The model learns the plain voice.** Echo, delay repeats, fades and filter sweeps that a producer put on a vocal are taken off or left out before a clip teaches tone, and identical looped phrases are kept once. Effects are added afterwards in the vocal booth, where they can be chosen. The listener: "it's better if it's just straight up the voice, and we can add repeats and effects on it anyway". A first try at removing echo with a de-reverb model took the voice away with it ("thinner, and it's choppy"), so an echo step is only used if it returns a known dry voice unchanged; otherwise only phrases that are already dry teach tone.
21. **Many different people, and accents.** The model had two women and one man with one accent. Real singers outrank altered copies for difference, so men, Spanish singers, UK and Latin vocals and accent-labelled speech are fetched first. The next version takes an accent as an input, so a score can ask for one, and named voices tie a singer and an accent to a genre. An accent is learned from people who sing or speak that way, never made by altering a recording.
22. **House data first, then a retest.** The listener heard the model "converging on the same set of female voices". Every built-in voice so far was one of two studio altos, and until step 17,000 the batches were 94% three studio singers. So all the house material is brought in before more listening: separating the listener's library and the web downloads come before training speed, singers are drawn evenly, the share of everything that is not the three studio singers rises as fast as words allow, and the retest uses a cast of clearly different real singers.
23. **Where this computer's chips go.** The graphics chip is the scarce part: training already ran on it through PyTorch and kept it 98 to 99% busy, while separation and speech-to-text sat on the processor (forecast for the listener's library: 98 hours). Measured: the separator runs 0.7 times real time while training shares the chip and 2.3 times with training stopped, so the two must be scheduled, not left to fight: training was stopped for the first minutes of the library run, then resumed beside it, because the first pass takes only the clearest half minute of each track, leaves the chip idle a third of the time, and (see 24) feeds only phrasing so far. MLX runs the same separator checkpoints about twice as fast again and is used for separation once it passes the truth test, and for speech-to-text. For training, one step of a network shaped like ours takes the same time in MLX as in PyTorch (about 250 to 370 ms under load), so training is not rewritten. The neural engine runs finished models only and is not used yet; the candidate is separation or speech-to-text on it, so that training keeps the graphics chip.
24. **The listener's records must reach the voice itself.** The first tracks of the library gave no dry clip at all: every released house vocal carries echo, a delay or a little leftover band. By the rule that only dry clips teach tone, the library would shape phrasing only. So clips with echo are to teach tone and words under a room input that is zero for studio recordings, with the loss counted only where a sound is sung, and this must be proven by measurement on a copy first: renders at room zero as dry as before, words no worse. Until it is proven, house clips teach pitch, timing and phrasing only. **Result of the proof (02:45):** the room input does keep echo out of dry renders and does carry the room, but singers the model heard only in a room lost their words (44% understood against 87%), so clips with echo do not become full lessons. Three routes remain and are in use or being built: phrasing through the performance model; a house singer's voice by reference, from the speaker embedding of a few of their clips (sings dry, words 84%); and the teacher re-singing each clip's own line dry with exact labels, so the records' words, runs and note shapes reach the voice without their echo and without depending on a perfect transcript.
25. **Why the voices stayed alike, and the dial that separates them.** The listener heard the cast converge on one set of women's voices, and more singers in the lessons had not changed it. Cause, tested on the save at 25,000 with ten cast voices (03:13): every render starts from a smooth picture drawn by a part of the model that answers anything it is unsure of with the average, and the average over singers is one middle voice. Taking more from the second, detailed stage (the render key `depth`) raises likeness at every step: 0.50 like the own singer at depth 0, 0.53 at the old default 0.3, 0.60 at 0.7, 0.62 at 1, where the same singer on two real recordings measures 0.65; taken for the own singer 2 of 10, 3, 6 and 7 of 10. Words no longer fall with depth in version 3 (84%, 81%, 86%, 81%). So renders go deeper by default, and the main run was changed at 27,000 (17.2 million weights) so the detailed stage is told who sings at every layer, practises more of its path, and learns a `likeness` dial that pushes a render away from the no-voice answer. More voices in the lessons only pay off through this.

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
- **Tuning held notes by hand** on the neural singer. A rule-based stage that adds movement to long notes was rated the same as without it. Movement inside a note has to be learned from singers.
- **A voice outside its range** falls apart. Ranges have to be checked before a take is made.
- **Seed-VC adds static**, noted on every take that went through it. No clicks, dropouts or clipping were found in the files, so it is noise riding on the voice.
- **English from a multilingual voice.** The accent carries into the singing and through a change of singer.

## Our own model: what it is and how it is trained

Everything here is in one file, `tools/own.py`. Weights, data and logs are in `models/own/`, never committed. Running notes, the data contract and exact resume commands are in `notes/own.md`. Every data and training action is logged in [LOG.md](LOG.md), and every source of data is recorded in [DATA.md](DATA.md). Figures are as of 2026-12-27, 22:57.

### Size

| Part | Weights | Ours or off the shelf | Job |
| --- | --- | --- | --- |
| Acoustic model | 10.75 million | ours, trained here from zero | turns phonemes, pitch, singer and expression into a picture of the sound (a mel spectrogram) |
| Performance model | 3.02 million | ours, trained here from zero | draws how a singer moves around the written notes: pitch, loudness, breath and tension, together |
| Sound generator | 14.14 million | off the shelf: openvpi pc-nsf-hifigan, 44.1 kHz, used unchanged | turns the picture into audio at exactly the pitch we give it |

Our part is 13.8 million weights, about 55 MB. The whole chain is 27.9 million. It is small on purpose: with pitch handed to the sound generator, the acoustic model only has to learn the shape of the sound, which a laptop can train in hours. The first version was 6.7 million and 2.8 million.

### What goes in, per frame of 11.6 ms

- The phoneme (39 ARPABET sounds, plus silence and an audible breath) and how far through it the frame is.
- The pitch in Hz.
- The singer, as a learned vector. The table has room for 1,024 singers, and a voice can be a mix of several.
- The language (10 slots) and the style: studio, house or teacher. At render time the style is a direction with an amount, so house flavour is a dial.
- Twelve technique flags: mix, falsetto, breathy, pharyngeal, vibrato, glissando, belt, fry, straight, trill and two spare.
- Four expression curves: energy, breathiness, tension and articulation (how firmly each consonant is made). They are stored as "how far from what this singer usually does on this phoneme", so zero always means natural.

Audio is 44.1 kHz. The picture of the sound has 128 bands from 40 Hz to 16 kHz, with a frame every 512 samples.

### Architecture

- **Acoustic model.** Six residual blocks of depthwise convolution (width 256, kernel 9, dilations 1, 2, 4, 1, 2, 4) read the inputs. A linear head predicts a smooth picture, trained with an L1 loss. A rectified-flow decoder (six blocks, width 512, kernel 31) then learns the straight path from noise to the real picture, given the encoder's output and the smooth picture. This is the recipe DiffSinger uses (a rough first guess refined by a shallow flow), written small.
- **Performance model.** Four blocks (width 192) read phonemes, written notes, singer, style and technique. A rectified-flow decoder (six blocks, width 256) draws four curves at once: pitch as semitones away from the written note, plus energy, breath and tension. It is sampled, not averaged, so vibrato and slides survive, and a held note moves as one gesture.
- **Consonant timing.** Not a network. For each consonant, log(length) = a + b × log(syllable length), fitted on the singers. A crowded syllable gives up vowel before consonant, never below half, and a consonant that ends a word before a rest keeps its slow-tempo length. The vowel lands on the written beat and the consonants before it are sung ahead of it.

### Training

| Setting | Value |
| --- | --- |
| Hardware | one Apple laptop, on its graphics chip |
| Optimiser | AdamW, learning rate 4e-4, betas 0.9 and 0.98, weight decay 0.01 |
| Schedule | 500 warm-up steps, then the rate halves every 60,000 steps |
| Batch | 24 windows of 256 frames (3 seconds each) for the acoustic model, 16 for the performance model |
| Stability | gradient norm clipped at 1.0. The weights used for singing are a running average (decay up to 0.999) |
| Length planned | 150,000 steps for the acoustic model, 20,000 for the performance model |
| Speed | 0.14 seconds a step alone, about 0.35 while both train: 6 to 15 hours for the acoustic model |
| Saved | every 1,000 steps, a numbered copy and a test render every 5,000. New recordings join at each save, no restart needed |

What is done to make it learn the right things:

- **Consonants count 2.5 times.** Vowels are long and easy and were dominating the loss, while the words are in the consonants. This answers "doesn't finish the consonants at the end of words".
- **One sample in ten gets no instructions at all.** That lets a render be pushed away from the average afterwards (the `sharp` control), which answers "too soft" and "muddier".
- **Expression is often withheld.** Each curve is dropped 15% of the time and all of them 40% of the time, so a score with no expression marks still sings naturally.
- **Most flow practice goes to the half that is used.** A render starts from the smooth picture half-way along the path, so 70% of training steps are drawn from that half.
- **House is drawn three times as often as its share**, never more than half a batch. Clean house clips teach tone. Effected ones teach only pitch movement and timing.
- **Teacher clips never exceed a third of a batch**, carry their own style tag, and are kept out of the performance model, so a model's habits cannot pass for a person's.

Rendering takes 24 steps of the midpoint rule from the smooth picture.

### Data

| Source | What | Amount now | Used for |
| --- | --- | --- | --- |
| GTSinger, English | studio singers, dry, with phoneme timings, the written note under every phoneme and technique tags | 12.3 hours, 4,525 clips, 3 singers: two altos (3.2 and 4.4 hours) and one tenor (still arriving) | everything: this is the base that teaches words and notes |
| House vocals | voices separated from all the music on this computer and from house tracks and acapellas fetched from the web, each checked to hold only the voice, labelled with words, notes, tempo and each syllable's place on the beat, then multiplied with altered copies | none yet: the separator and the checker are being proven first | flavour at a very high share: tone from clean clips, phrasing and timing from all of them |
| Teacher clips | lines sung by the DiffSinger voices rated 4, with the exact timings fed to them | first clips being generated | words, word-final consonants and men's voices, early |

Each recording is analysed once into the picture of the sound, pitch (Praat autocorrelation, 65 to 1,100 Hz), loudness, noise against harmonics and spectral tilt. Any new clip with a small description beside it joins training at the next save: the layout is under "Data contract" in `notes/own.md`.

### Versions and what a listener said

| Version | Size | Trained | Heard as |
| --- | --- | --- | --- |
| 1 | 6.7 M acoustic, rule-based pitch | 15,000 steps on 3 to 7 hours as recordings arrived | 2 and 3 of 5 at 12,000 steps: "great direction, too soft and doesn't finish the consonants at the end of words", "way muddier" |
| 2 | 10.75 M acoustic, 3.0 M performance | restarted from zero on 10 hours, now 13.4. Performance model finished at 20,000 steps; acoustic model running | not sent yet: at 7,000 steps it measures level with version 1 (table below) |

Measured on version 1 at 12,000 steps on the 128 BPM hook: pitch within 4 to 8 cents of the score by construction. Words understood fell as the flow decoder was given more freedom: 61% from the smooth picture alone, 47% at the default, 37% further out. That trade is what version 2 is built to remove.

### Scoreboard: where it stands against the bar

The 128 BPM hook, default settings, average of three renders (`tools/judge.py sweep`). One render alone is noise: the same checkpoint gave 30% and 60% of the words four minutes apart.

| Take | Words understood | Word endings found | Clear tone (harmonics over the gaps between them) |
| --- | --- | --- | --- |
| Version 2, 7,000 steps | 74% | 2 of 6 | 38 dB |
| Version 2, 6,000 steps | 80% | 2.3 of 6 | 37 dB |
| Version 1, 12,000 steps (rated 2) | 73% | 3 of 6 | 37 dB |
| DiffSinger, same line (rated 4) | 100% | 4 of 6 | 45 dB |

- **The dropped consonant is located.** In all 17 renders measured, the t that ends "tonight" before the rest is missing. The t of "light" is missing in 12 and the t of "don't" in 7. DiffSinger sings all three every time. The fault is the stop that ends a word before a pause, not consonants in general. Next: feed the model a real clip's own timings to learn whether it cannot draw the release or is being fed the wrong length.
- **More decoder freedom still costs words:** 90 to 93% from the smooth picture alone, 74 to 80% at the default, 36 to 43% further out.
- **The consonant-clarity control works backwards so far:** turned up, fewer words are understood.
- **How far to trust it:** a word ending that is found is almost surely there. A missing one proves little for stops, which the detector finds only 4 times in 10 on a real singer, so counts are read against the DiffSinger row. The judge's 1 to 5 estimate is not used on this model: it gave the muddiest renders a 5.
- A take goes to the listener when the three-render average beats version 1 on words, word endings and tone.

### Controls a score can set

Per voice, per take and per word: singer or a mix of singers, style and its amount, energy, breath, tension, clarity of consonants, vibrato amount, how much a held note moves (`life`), sharpness, technique, octave, and timing against the beat. A word can carry its own, as in `word:NOTE:BEATS:energy=2,vibrato=0`.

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
| 14 | House vocals as training data, and an aligner | `tools/corpus.py`, `tools/align.py`, `tools/gather.py` | truth test built (36 mixes with known voices); separators being compared; the web collector is fetching |
| 15 | Steering and matching a track | `tools/steer.py` | working on our own model: a score is re-fitted to a track's tempo, key and swing, gets harmony and a double, and is locked to the beat. Lead vowels land within 6 to 7 ms of the beat on average, measured with a timing ruler that is itself right to 6.5 ms on real singers. Reading a track's key and bar line was right on 2 of 3 songs. Two takes sent, not rated |

## How a test is judged

1. The person listens on the auditions page and rates each take. Their words are recorded as they wrote them.
2. Speech-to-text: are the words understood, and are the last consonants of words there?
3. Pitch against the score, in cents. Syllable starts against the beat, in milliseconds.
4. The trained judge and `tools/ear.py`, as hints only. Retrained on 82 ratings, the judge still cannot rank a new kind of voice: its frozen forecasts were within one star on 19 of 35 takes and on the right side of 4 on 17 of 35, a coin flip.
5. For our own model, the scoreboard above: three-render averages of steps 2 and 3 against version 1 and the DiffSinger bar.

## Open questions

- What makes a held note live: vibrato that starts late and grows, slow drift, loudness and breath that move inside the note. These should be learned from singers, not set by rule.
- How house singers place syllables against the beat. The house vocals are being labelled with each syllable's position on the track's beat grid to answer it.
- How much teacher data (DiffSinger renders with exact alignment) helps our model's words and gives it men's voices before enough real men are in the data.
- Whether separated vocals are clean enough to teach tone, or only pitch, timing and expression.

## Notes

- Hugging Face can be unreachable on some networks. `HF_ENDPOINT=https://hf-mirror.com` and modelscope.cn serve the same files.
- Model weights, datasets and their environments live in `models/`, which is never committed. Neither is any audio.
- Real singers' recordings are used for measurement and training only. Their audio never goes into an output as it is.
