# Voice research report

The goal: sung vocals that sound like a person, for men and women and many different voices, steered note by note from a written score and sitting on a track's tempo. This report is kept current as the work goes: what was tried, what a listener said, what was decided and why. Each approach also keeps running notes in `notes/`, written as it goes.

The rule for every entry: a person's ears outrank every score. Takes are lined up on the auditions page (`./nightingale audition`) and rated from 1, a robot, to 5, a person.

**Where the tools are.** On 2026-12-28 the research tools moved out of `tools/` into `research/voice/tools/` ([one line each](tools/README.md)). So in the older text of this report, in `notes/` and in `LOG.md`, `tools/NAME.py` means `research/voice/tools/NAME.py` for own, corpus, gather, teach, align, cast, chant, sampler, judge, listener, muse, mimic, throat and voicebox. The hand-built singer that was in `tools/vocal.py` is `research/voice/tools/built.py`. The studio's tools stayed in `tools/`: steer, neural, skin, vocal (the score format), phones, ear, booth and sing.

## Where this ended (2026-12-28)

The research stopped here by the listener's decision: vocals in the studio are guide vocals, "something to lay over the track so we can edit the vocals on top of it and see the general vision of the track", made by the one chain he had already rated 4 and 5. Everything else is kept as research (decisions 27 to 29).

**What the studio uses.** `./nightingale sing "WORDS"` writes a line to the current song's tempo, key and swing, has the neural singer perform it (DiffSinger voices: rated 4 on twenty takes, and on seven more that were steered onto a beat), and puts it in the song as a `sing` statement that is edited as text; a render sings again only the lines that changed. `as=` re-records the take in a real singer's sung voice with Seed-VC (rated 5 twice and 4 twice). On the house starter the line's words are all understood and its vowels sit 7 to 10 ms from the beat on average.

**What the last day tried, and what he said.**

| Route | What it was | His rating | How it ended |
| --- | --- | --- | --- |
| Our own model, version 3 | 44 takes lined up overnight: eight singers, pairs, lines from a description, a line in a beat | judged in words, not stars: "converging on the same style", no better the longer it trains | stopped at step 46,000, every save kept (decision 27). Timing was the grid's for every voice and one phrasing model served every singer |
| A. A performance re-recorded in another voice | the neural singer or our model performs, a voice changer re-records it as a British reader, invented voices, a real singer | 2 to 3 on six takes: "robotic, choppy", "a british robot", "not puerto rican at all" | the targets have to be real people singing, and the neural singer has to perform; that version is the one the studio now uses. A voice changer carries who is singing, not the accent |
| B. Spoken and chanted hooks from a described voice | a speech model says the line, each stressed syllable is moved onto the beat | 1 to 3 on five takes: "the ai generated tiktok voice, not sang, just spoken", "seems like key mismatch" | closed. A last round put the pitch on the song's notes and flattened the read-sentence melody; it was not rated. One speech model gives a British accent that can be measured; none gives a Spanish or a London one |
| C. A singer assembled from real singers' recordings | whole sung syllables of one studio singer joined in the spectrogram under one pitch curve | 2: "super choppy / fading in and out" | closed. The fault was fixed by measure (inside the range of 490 real phrases on all seven evenness measures) and not rated; fast house syllables cannot be made from these recordings (67 to 89% of the words) |
| D. Newer open models, and more voices for the neural singer | a 2026 singing model that takes words, a melody guide and a voice recording; three more DiffSinger voices | not rated | the new model understands every word but takes three to four times the length of the take; three voices were added to the singer he rated 4 (a native English man, a Brazilian baritone, a contralto) |

**His last round of ratings (11:00).** The two yardsticks: 5 and 5 again. The first lines made with the one command, in the house drop: 2 each, "the voice is awesome, but the key is horribly mismatched and the singing seems to be much lower quality than the background track itself": the notes our writer chose and the raw, unprocessed line in a mastered track, both being fixed. Three new voices for the neural singer: 4 each (a native English man on two lines, a Brazilian baritone); a contralto 3, "off key and shaky voice". One chanted hook, a described man told to be bored and flat, on the song's first note in the beat: 4, "very well timed, cool voice"; the other two of that round 3 and 2, "roboticy" but "very well timed". The assembled singer after its fix: 1 and 2, "super spiky and jumpy". The newer singing model: 2 and 2, "robot".

**A caution from this day.** One take is the same audio on both days and he rated it 4 one evening and 2 the next morning ("choppy robot"). A rating is true for the session it was given in. The takes he rated 5 go back on the page as a yardstick whenever new takes are judged, and nothing is called good from an old rating alone.

## Where things stood on 2026-12-27 (61 takes rated)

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
24. **The listener's records must reach the voice itself.** The first tracks of the library gave no dry clip at all: every released house vocal carries echo, a delay or a little leftover band. By the rule that only dry clips teach tone, the library would shape phrasing only. So clips with echo are to teach tone and words under a room input that is zero for studio recordings, with the loss counted only where a sound is sung, and this must be proven by measurement on a copy first: renders at room zero as dry as before, words no worse. Until it is proven, house clips teach pitch, timing and phrasing only. **Result of the proof (02:45):** the room input does keep echo out of dry renders and does carry the room, but singers the model heard only in a room lost their words (44% understood against 87%), so clips with echo do not become full lessons. Three routes remain and are in use or being built: phrasing through the performance model; a house singer's voice by reference, from the speaker embedding of a few of their clips (sings dry, words 84%); and the teacher re-singing each clip's own line dry with exact labels, so the records' words, runs and note shapes reach the voice without their echo and without depending on a perfect transcript. First check of that third route (03:45): 30 such clips were understood 87%, against 84% for ordinary teacher lines, with the records' syllable spacing kept; it went to volume.
25. **Why the voices stayed alike, and the dial that separates them.** The listener heard the cast converge on one set of women's voices, and more singers in the lessons had not changed it. Cause, tested on the save at 25,000 with ten cast voices (03:13): every render starts from a smooth picture drawn by a part of the model that answers anything it is unsure of with the average, and the average over singers is one middle voice. Taking more from the second, detailed stage (the render key `depth`) raises likeness at every step: 0.50 like the own singer at depth 0, 0.53 at the old default 0.3, 0.60 at 0.7, 0.62 at 1, where the same singer on two real recordings measures 0.65; taken for the own singer 2 of 10, 3, 6 and 7 of 10. Words no longer fall with depth in version 3 (84%, 81%, 86%, 81%). So renders go deeper by default, and the main run was changed at 27,000 (17.2 million weights) so the detailed stage is told who sings at every layer, practises more of its path, and learns a `likeness` dial that pushes a render away from the no-voice answer. With the push away from the average (`sharp`) added on top, which does little near the smooth picture and a great deal once the detailed stage does the work, depth 1 and sharp 2 measured 0.68 like the own singer, 9 of 10 taken for their own singer and 87% of words (03:24): the candidate default for version 3, at twice the render time, being checked over three seeds and for the shake. At step 30,000 the same setting gave 92% of words on the ten cast voices, and the new `likeness` dial at 1.5, after only 3,000 steps of practice, brought how alike the cast's takes are to each other from 0.53 to 0.47, where the real singers' own averages are 0.44 (04:17). More voices in the lessons only pay off through this.
26. **Word endings are measured before any save is put to use, and the teacher voice no longer teaches them.** The listener's first complaint about our own model was that it "doesn't finish the consonants at the end of words". Counting weak endings on the standard lines over three seeds (06:08 on 12-28) showed two things. The render setting of decision 25 costs something here: on the save in use it gives 2.7 weak endings of 10 where the old setting gave none. The release is there on 97 to 100% of final stops, but its highs sit 2 to 3 dB under a real singer's against the vowel beside it, because the vowels come out stronger. And training made it worse: 5,000 steps later the same setting gave 6.3. The cause was not the speech lessons, as first suspected (read speech releases its endings 4 dB louder than studio singers do), but the teacher voice: its released endings stand 10 dB under the vowel where studio singers' stand level with it. That voice largely taught the first version, which is where the complaint began. So the teacher keeps its share, because it is there for words on notes, fast lines and house phrasing, but the frames of its word-final stops stop counting as lessons, and its worst clips are dropped. No save is put to use unless its word-final stops have a release at least 95% of the time, standing within 1.5 dB of the vowel beside it, with its other consonants and its words no worse than the save it would replace. (The first bar, a count of weak endings, turned out to count mostly the silence before the release, which is deeper in the model than in a real recording and is watched but not a bar.) One remedy was tried and failed: drawing only the endings from the smooth picture inside the new setting read weaker still (5.3), since a soft ending beside a strong vowel is the thing being measured. Two more results the same morning. The count itself had a fault: its reference pooled every consonant of every clip, the teacher's and speech included, and moved whenever the data grew; it is now people singing only, measured once and kept, and against it the save in use reads 4.0 weak endings of 10. And the release is thin in one place: between 2.5 and 5 kHz, where a t or k has its body, it sits 7 dB under a studio singer's, while above 8 kHz it is brighter than theirs. The model's own firmness control made this worse and lost words. A plain lift does what was wanted: the render key `endlift` raises only the release frames of word-final stops between about 2 and 5 kHz, and at 6 dB the release stands 0.5 dB under its vowel (studio singers 0.3 over), nothing is added above 8 kHz, s sounds, words, likeness and joins are unchanged, and the count comes to 2.7. It is part of the settings in use since 06:37, and a pair with and without it is lined up for the listener. The count does not reach zero because the model's closures are quieter than a real recording's, which is left alone.
27. **Our own acoustic model is stopped, and four other routes are explored side by side** (2026-12-28, 07:30). The listener woke, heard version 3 on eight singers and in a beat, and said it "converges on the same style" and does not get better the longer it trains. The measurements had said the opposite about the voices (likeness to the named singer up from 0.53 to 0.70, fifteen of sixteen takes taken for their own singer), which shows what those measurements miss: a speaker model hears who is singing, and he hears how. Every take shared one phrasing model, one sound stage and the delivery of studio singers. Training stopped at step 46,000 with every save kept; the performance model, which sets pitch movement and timing, runs on, because the first new route uses it. The routes: (A) his own idea, a steered performance from our model or the neural singer, re-recorded in any voice by a voice changer; (B) spoken and chanted hooks from voices described in words, placed on the grid, since described speech is rated 4, carries real accents, and a line like his test line is chanted in house more often than sung; (C) his other idea, a coded or spectrogram method: a singer assembled from real singers' recordings with every dial explicit; (D) a survey and trial of open models released since the first survey. Each gets its own notes file, log tag and group at the top of the auditions page, and his ratings choose between them.
28. **Settle on what he has already rated 4 and 5, as a guide vocal over a track** (2026-12-28, 09:20). He rated the first takes of routes A, B and C: twelve takes, one 1, nine 2s, two 3s. His notes: re-voiced takes "robotic, choppy", "a british robot", "not puerto rican at all"; the spoken hook "the ai generated tiktok voice, not sang, just spoken", and in the beat "seems like key mismatch"; the assembled singer "super choppy / fading in and out". Set beside his 88 earlier ratings the pattern is plain. 5: real singers, and the neural singer's performance re-voiced into a real singer's sung recording (twice). 4: the neural singer's own voices (twenty takes), lines steered onto a beat with it (seven takes), and the same re-voicing into two more real singers. 2 to 3: every voice that comes from a speech model once it has to carry a hook, our own model as the performer, and, this morning, one take that is the same audio he rated 4 the night before (the rests we silenced around it changed nothing he could hear, measured afterwards: the two files differ by 65 dB under the voice), so his bar is not fixed from one day to the next and the takes rated 5 go back on the page as a yardstick whenever new takes are judged. A voice changer carries who is singing, not the accent. He then said what the vocals are for: "we just need something to lay over the track so we can edit the vocals on top of it and see the general vision of the track", with "a few more iterations" first, and that the composition and sound tools are the stronger half of the studio. So the vocal chain becomes: a line written to the track's tempo and key (`tools/steer.py`), performed by the neural singer, optionally re-voiced into a real singer's sung recording with the settings of the takes he rated 5, placed in the track. Route A is narrowed to exactly that and to finding what made today's takes choppy; routes B and C get one last round each on the fault he named; route D first looks for more neural-singer voices, since each carries its own singer's way of singing. Accents, where wanted, are tried as pronunciation rules in the performance. Nothing here is called good until he rates it.
29. **The chain is bound into the studio, and everything in it must be fast** (2026-12-28, 09:30). He asked for the settled chain as a tool inside the composition work, the repo cleaned up, the research saved, and the inference written in C: "everything that you build should be fast, snappy, and easy to iterate on". Measured first: one four-bar hook (9.9 s of sound) took about 38 s, because the default sang it three times to correct its timing; sung once it took 11 s, of which the acoustic model (3.8 s) and the sound stage (3.9 s) are the bulk, the pitch and expression models 2 s, and Python's start-up, loading and glue about 2.4 s. The models are already run by compiled code (ONNX Runtime), so a C program removes the start-up and the glue, not the model time; the larger gains are singing once, not computing silence, a cache so that a changed line is the only line sung again, and a singer that stays loaded. Both are being done: a C program (`engine/sing.c`, the runtime's C interface) held to the sound he rated by numbers against the Python path, and the speed-ups in the path that exists. The target is a hook in 3 s and an edit in 2 s. In the studio a sung line becomes one command on the current song and lives in the song as text. "Everything is fast" is now the third strict rule in AGENTS.md. Results go here when measured.

## What works

- **Singing a written score with a neural singer.** On a four-bar hook at 128 BPM: notes typically 8 cents from the written pitch, words fully understood by speech-to-text on five of seven takes, and the same score sung soft, belted, to a different melody, by a man, and at another tempo and key on request.
- **Neural sound generators are transparent.** Real singers through BigVGAN-v2 or pc-nsf-hifigan are rated the same as the originals. The sound generator is not the weak part of any chain. The performance fed to it is.
- **A neural performance survives a change of singer, when the new singer is a real person singing.** Seed-VC on a DiffSinger take, aimed at a real singer's sung recording, was rated 5 twice and 4 twice. Aimed at an invented voice or at someone reading, it was rated 2 to 3.
- **A sung line as text inside a song.** One command writes a line to the song's tempo and key, sings it, and leaves it in the song as words, notes and lengths; changing a word sings that one line again (decisions 28 and 29).
- **Measuring an accent before anyone listens.** Three cues on a test sentence (the r after a vowel, the t of "water", the a of "can't") showed that one speech model answers every described accent with American sounds and another gives a real British one (`research/voice/notes/chant.md`).
- **Describing a voice in words** gives a liked speaking voice.
- **Training our own model on a laptop.** An acoustic model with a rectified-flow decoder (6.7 million weights at first, 17 million now, grown without starting over), a published sound generator driven by our own pitch curve, intelligible from its smooth output within hours.
- **The auditions page.** Loudness-matched playback, a rating and a note per take. Forty-one ratings in one evening steered every decision above.

## What does not work

- **Anything built on the hand-built voice.** A robotic performance stays robotic through every later stage.
- **Predicting the listener with a machine.** The trained judge (`tools/judge.py`) forecast the Seed-VC takes highest, at 4.0 to 4.5, and they were rated 2 to 3. It forecast the DiffSinger takes at 2.1 to 3.3 and they were rated 4. It tells real from hand-built almost perfectly and still cannot rank neural takes. It is being retrained on all the ratings with measures of how a performance moves over seconds, and its forecasts are frozen before each rating so its accuracy stays honest.
- **Timing left to the model.** Syllables start 10 to 34 ms ahead of the beat on average with 31 to 46 ms of spread (by a rough detector). Close, not locked.
- **Tuning held notes by hand** on the neural singer. A rule-based stage that adds movement to long notes was rated the same as without it. Movement inside a note has to be learned from singers.
- **A voice outside its range** falls apart. Ranges have to be checked before a take is made.
- **Seed-VC adds static**, noted on every take that went through it. No clicks, dropouts or clipping were found in the files, so it is noise riding on the voice.
- **A voice from a speech model carrying a hook.** Invented voices singing, readers used as the target of a voice changer, and spoken lines placed on a beat were all rated 1 to 3: "sounds like it's generated", "the ai generated tiktok voice".
- **An accent through a voice changer.** It changes who is singing and keeps the pronunciation of the performance: "not puerto rican at all".
- **One delivery for every singer.** Our own model gave each voice the grid's timing and one phrasing model's pitch movement, and he heard it as one style whoever sang (decision 27).
- **Fast syllables from a studio singer's recordings.** The assembled singer holds a slow hook together and loses a third of the words of a fast line.
- **Reading one evening's rating as fixed.** The same file went from 4 to 2 overnight.
- **English from a multilingual voice.** The accent carries into the singing and through a change of singer.

## Our own model: what it is and how it is trained

Everything here is in one file, `tools/own.py`. Weights and logs are in `models/own/`, training data only in `TEMPORARY/own/data/`; neither is committed. Running notes, the data contract and exact resume commands are in `notes/own.md`. Every data and training action is logged in [LOG.md](LOG.md), and every source of data is recorded in [DATA.md](DATA.md). Figures are as of 2026-12-28, 03:20 on the computer's clock.

### Size

| Part | Weights | Ours or off the shelf | Job |
| --- | --- | --- | --- |
| Acoustic model | 17.25 million | ours, trained here from zero | turns phonemes, pitch, singer and expression into a picture of the sound (a mel spectrogram) |
| Performance model | 3.11 million | ours, trained here from zero | draws how a singer moves around the written notes: pitch, loudness, breath and tension, together |
| Sound generator | 14.14 million | off the shelf: openvpi pc-nsf-hifigan, 44.1 kHz, used unchanged | turns the picture into audio at exactly the pitch we give it |
| Speaker model | not counted | off the shelf: CAM++, used unchanged | turns any recording of a voice into 192 numbers that say whose voice it is |

Our part is 20.4 million weights, about 80 MB. The singing chain is 34.5 million. It is small on purpose: with pitch handed to the sound generator, the acoustic model only has to learn the shape of the sound, which a laptop can train in hours. It has been grown three times without starting over: 6.7 million (version 1), 10.75 million (version 2), 14.9 million at step 17,000 and 17.25 million at step 27,000 (version 3). Every new part starts silent, so a grown model sings exactly as before on its first step and nothing learned is lost.

### What goes in, per frame of 11.6 ms

- The phoneme (128 slots: the 39 English sounds, silence, an audible breath, and the sounds of other languages as their own tokens), how long it is, how far through it the frame is, and whether a stop is being released.
- The pitch in Hz.
- Who is singing, in two ways at once: a learned vector per singer (room for 1,024, and a voice can be a mix of several), and the speaker model's 192 numbers for the clip, so a voice can also be given by a recording the model never trained on.
- The language, the style (studio, house, teacher, song, spoken; at render time a direction with an amount, so house flavour is a dial) and an accent slot. The accent input exists and has no accent data behind it yet.
- Twelve technique flags: mix, falsetto, breathy, pharyngeal, vibrato, glissando, belt, fry, straight, trill and two spare.
- Four expression curves: energy, breathiness, tension and articulation (how firmly each consonant is made). They are stored as "how far from what this singer usually does on this phoneme", so zero always means natural.
- How far the clip's key and speed were moved, for the second analysis described under Training.
- The room: four numbers (whether it is known, the ring after a phrase, echo, music left behind the voice). A studio clip is "no room", and a render asks for no room.

Audio is 44.1 kHz. The picture of the sound has 128 bands from 40 Hz to 16 kHz, with a frame every 512 samples.

### Architecture

- **Acoustic model.** Six residual blocks of depthwise convolution (width 256, kernel 9, dilations 1, 2, 4, 1, 2, 4) read the inputs. A linear head predicts a smooth picture, trained with an L1 loss. A rectified-flow decoder (nine blocks, width 512, kernel 31) then learns the straight path from noise to the real picture, given the encoder's output and the smooth picture. Since step 27,000 every block of the decoder is also told who is singing (a scale and a shift from the voice vector). This is the recipe DiffSinger uses (a rough first guess refined by a shallow flow), written small.
- **Performance model.** Four blocks (width 192) read phonemes, written notes, singer, style and technique. A rectified-flow decoder (six blocks, width 256) draws four curves at once: pitch as semitones away from the written note, plus energy, breath and tension. It is sampled, not averaged, so vibrato and slides survive, and a held note moves as one gesture.
- **Consonant timing.** Not a network. For each consonant, log(length) = a + b × log(syllable length), fitted on the singers. A crowded syllable gives up vowel before consonant, never below half, and a stop that ends a phrase is fed 1.6 times its usual length. The vowel lands on the written beat and the consonants before it are sung ahead of it.
- **Short notes.** A note under a fifth of a second is centred on the pitch of its vowel alone, which brought sixteenths from 14 cents off the written note to 5.

### Training

| Setting | Value |
| --- | --- |
| Hardware | one Apple laptop, on its graphics chip through PyTorch. A training step measured the same speed in MLX, so it was not rewritten (decision 23) |
| Optimiser | AdamW, learning rate 4e-4, betas 0.9 and 0.98, weight decay 0.01 |
| Schedule | 500 warm-up steps, then the rate halves every 60,000 steps |
| Batch | 24 windows of 256 frames (3 seconds each) for the acoustic model, 16 for the performance model |
| Stability | gradient norm clipped at 1.0. The weights used for singing are a running average (decay up to 0.999) |
| Length | acoustic model at step 27,400 of a planned 167,000; performance model at 38,000, paused so the acoustic run has the chip |
| Speed | 0.3 seconds a step alone, 0.5 with the performance model beside it, 0.7 to 1.6 on a night when the chip is shared with voice separation and tests: 25,000 to 40,000 steps a night |
| Saved | every 1,000 steps, with a measured snapshot on standard lines, lines of sixteenths included. New recordings join at each save, no restart needed |

What is done to make it learn the right things:

- **Consonants count 2.5 times.** Vowels are long and easy and were dominating the loss, while the words are in the consonants. This answers "doesn't finish the consonants at the end of words".
- **One line in ten gets no instructions at all.** That lets a render be pushed away from the average afterwards (the `sharp` control), which answers "too soft" and "muddier".
- **On 12% of lines the voice alone is left out** (since step 27,000), so a render can be pushed from the no-voice answer toward the named singer (the `likeness` control, still being learned).
- **Expression is often withheld.** Each curve is dropped 15% of the time and all of them 40% of the time, so a score with no expression marks still sings naturally.
- **Singers are drawn first.** A singer's chance of being in a batch is the square root of their hours, so seventeen singers with one to three hours each are all heard every few batches and the three with thirteen hours do not drown them.
- **Every clip has a second analysis at another key or speed** (1.5 to 5 semitones, 0.78 to 1.27 times), used on 30% of lines with the amount told to the model. It is analysed again, not stretched as a picture, so nothing is blurred.
- **Fast lines, 12%.** A clip's held vowels are cut two to five times shorter while its consonants keep the length real singers give them beside short vowels. This is the stopgap for runs of sixteenths, which the studio singers almost never sing.
- **Artificial rooms on 12% of dry lines.** They teach the room input, so that asking for no room stays dry.
- **Invented people, 5 to 10% of lines:** altered copies of real singers as new voices (see DATA.md).
- **Teacher clips never exceed 15% of a batch**, carry their own style tag, and are kept out of the performance model, so a model's habits cannot pass for a person's.
- **Clips with echo never teach the acoustic model** (decision 24). They teach phrasing through the performance model.
- **Flow practice follows where renders start.** 70% of steps were drawn from the half of the path nearest the finished picture; from step 28,000 that falls to 40% because renders now start further back (decision 25).

Rendering takes 24 steps of the midpoint rule. `depth` says how far back from the smooth picture a render starts: 0 is the smooth picture alone, 1 is everything from the flow.

### Data

53.9 hours of recordings and 4.7 hours of invented-person copies, 209 voices. The 52 trained singers with studio recordings are 26 women and 26 men.

| Shelf | What | Amount | Share of a batch |
| --- | --- | --- | --- |
| Studio, English | GTSinger's two altos and tenor, dry, with phoneme timings, the written note under every phoneme and technique tags (13.1 hours); NUS-48E's six women and six men, phoneme timings by hand, no notes (1.75 hours) | 14.8 hours, 15 singers | acoustic 33%, performance 11 to 20% |
| Studio, other languages | GTSinger's singers in German, Spanish, French, Italian, Japanese, Korean, Russian and Mandarin, labelled the same way: nine women, eight men, from basses to sopranos | 28.9 hours, 17 singers | acoustic 40%, performance 25 to 46% |
| Vowels | VocalSet: nine women and eleven men on scales, arpeggios and long tones in belt, breathy, fry, straight, vibrato and trill. They teach twenty more throats, not words | 7.25 hours, 20 singers | acoustic 12%, never the performance model |
| Teacher | lines sung by the four DiffSinger voices rated 4, with the exact timings fed to them | 1.6 hours, 712 clips | acoustic 15%, never the performance model |
| The listener's house records | voices separated from the music on this computer, each checked to hold only the voice, labelled with words, notes, tempo and each syllable's place on the beat. All of them carry the record's echo | 0.8 hours, 346 clips, 112 voices, growing all night | performance 20 to 50%; none in the acoustic model |
| Other house vocals | acapellas and separated voices from the web | 0.5 hours, 214 clips, 47 voices; 25 clips are dry | performance 15%; the dry clips wait for trusted labels |

Each recording is analysed once into the picture of the sound, pitch (Praat autocorrelation, 65 to 1,100 Hz), loudness, noise against harmonics, spectral tilt and the speaker model's numbers. Any new clip with a small description beside it joins training at the next save: the layout is under "Data contract" in `notes/own.md`.

### Versions and what a listener said

| Version | Size | Trained | Heard as |
| --- | --- | --- | --- |
| 1 | 6.7 M acoustic, rule-based pitch | 15,000 steps on 3 to 7 hours as recordings arrived | 2 and 3 of 5 at 12,000 steps: "great direction, too soft and doesn't finish the consonants at the end of words", "way muddier" |
| 2 | 10.75 M acoustic, 3.0 M performance | restarted from zero; stopped at 17,000 acoustic steps with the performance model at 20,000, on 13 hours of three singers | "woah our own model is crazy"; then "voices are getting a bit shakier" and "converging on the same set of female voices" |
| 3 | 14.9 M, then 17.25 M acoustic, 3.11 M performance | grown from version 2 at step 17,000; at 32,600 on 56 hours of 286 voices | not heard yet. In use for every render since 04:22 on 12-28: the save at 30,000 with the performance save at 30,000, rendered at depth 1 and sharp 2. The retest for the listener is rendered with it |

### Scoreboard: where it stands against the bar

Words understood by a speech recogniser, on the hook alone or on five lines at 128 BPM in five voices (`scores/grid.txt`). One render alone is noise: the same score sung twice differs by 12 to 25% of the words.

| Save | Sung | Words understood | Notes within half a semitone |
| --- | --- | --- | --- |
| Version 2 at 15,000 | the hook, three renders | 84% | |
| Version 3 at 18,000 | five lines | 82% | |
| Version 3 at 20,000 | five lines | 63% | |
| Version 3 at 25,000 | five lines | 76% | 98% |
| Acoustic 17,000 with the performance model that has heard house (35,000) | five lines | 87% | 98% |
| Version 3 at 30,000 | five lines | 81% | 98% |
| Version 3 at 30,000, depth 1 and sharp 2 (the pair in use) | two lines by the three singers version 2 knows, three renders | 92% (version 2: 93%) | |
| The same | two lines by ten cast voices | 94% | |
| DiffSinger (rated 4) | the hook | 100% | |

- **Likeness, ten cast voices at step 25,000:** each take is 0.50 like its own singer at depth 0, 0.53 at 0.3, 0.60 at 0.7 and 0.62 at 1, where the same singer on two real recordings is 0.65. First taken for its own singer: 2, 3, 6 and 7 of 10. Words 84%, 81%, 86%, 81% (decision 25).
- **Runs of sixteenths at 128 BPM were the weakest point and are moving:** version 2 understood 26% of words on dense lines and 54% on lines of open syllables; the pair in use, 3,000 steps after fast lines joined the lessons, 63% and 63%. In 24,385 stretches of studio singing, 0.02% reach eight syllables a second. Fast lines and teacher lines of runs are the answer being trained.
- **House singers by reference:** eight singers from the listener's records, given only by the speaker model's numbers for a few of their clips, sing dry with 90% of words understood and are 0.31 to 0.40 like themselves: a clean voice of the right kind, not yet that singer.
- **The dropped consonant** of version 1 and 2 was the stop that ends a word before a pause (the t of "tonight"). Version 3 feeds that stop 1.6 times its length and has a release input.
- **How far to trust it:** these are a recogniser's and a speaker model's readings. The listener's ratings on the auditions page outrank every number here, and the 1 to 5 estimate of `tools/judge.py` is not used on this model: it gave the muddiest renders a 5.

### Controls a score can set

Per voice, per take and per word: singer, a mix of singers or a voice by reference (`ref=` with a recording), style and its amount, energy, breath, tension, clarity of consonants, vibrato amount, how much a held note moves (`life`), sharpness, depth, technique, octave, and timing against the beat. Word endings have their own dial, `endlift` (0 to 9 dB on the release of a word-final stop, 6 in use), and held notes have `even` (0 to 1, turns down slow wander of loudness, off by default). A word can carry its own, as in `word:NOTE:BEATS:energy=2,vibrato=0`. Tension is safe to 1.5, energy and breath to 2; beyond that words are lost. `python tools/own.py voices` lists every singer the model in use knows, with sex, range and usual pitch.

A whole line can also be written for a song instead of by hand: `python tools/steer.py say "WORDS" --who "DESCRIPTION" --bpm 128 --key "A minor"` writes the rhythm and tune from rules and from counts taken on the listener's records (where in the beat syllables start, how far apart, which notes of the key), then sings it and keeps the best of several takes. With the records' counts in, the same ten lines are understood as well as by rule alone (96% against 94%, inside the noise between takes) and their rhythm sits closer to the records' habits (0.85 against 0.71 on the line writer's own measure). An earlier figure of 91% against 80% came from a faulty words count on lines sung twice.

## Every approach

| # | Approach | Tool | State |
| --- | --- | --- | --- |
| 1 | Words cut from recordings of real singers | `tools/sing.py` | works, but only the words and notes those singers sang. "Too choir-like" |
| 2 | Hand-built larynx and mouth | `research/voice/tools/throat.py`, `research/voice/tools/built.py` | ended (decision 2) |
| 3 | Defect detectors | `tools/ear.py` | catches scratches, clicks and frozen notes. Not a measure of humanness |
| 4 | Vocal chain: de-ess, level, tone, doubles, space, ad-lib effects | `tools/booth.py` | measured, first take in front of the listener |
| 5 | A judge trained to tell real from built | `research/voice/tools/judge.py` | does not predict the listener yet. Now also the scoreboard for our own model |
| 6 | Mouth shapes measured from real singers | `research/voice/tools/voicebox.py`, `research/voice/tools/mimic.py` | ended with the hand-built voice |
| 7 | Neural singer from our score: DiffSinger voices | `tools/neural.py` | the bar at 4 of 5, and the teacher. SoulX-Singer ended |
| 8 | Change the singer of a finished take: Seed-VC | `tools/skin.py` | in use as `as=SINGER` on a sung line of a song. Re-recorded into a real singer's sung clip with `--method seed-big` it was rated 5, 5, 4 and 4 on 27 Dec; one of those same files got 2 the next morning. Into speech or invented voices: 2 to 3. Notes: [notes/revoice.md](notes/revoice.md) |
| 9 | Song model: ACE-Step | `research/voice/tools/muse.py` | ended (decision 3) |
| 10 | Our own singing model | `research/voice/tools/own.py` | stopped at step 46,000 on 12-28 (decision 27): "converges on the same style". Saves kept; its performance part feeds route A |
| 11 | Voices from a description, and an index of real singers | `research/voice/tools/cast.py` | speaking voices liked. Now indexing the real singers our model learns from |
| 12 | A model that listens and says what is wrong | `research/voice/tools/listener.py` | paused (decision 5) |
| 13 | Auditions page | `./nightingale audition` | in daily use |
| 14 | House vocals as training data, and an aligner | `research/voice/tools/corpus.py`, `research/voice/tools/align.py`, `research/voice/tools/gather.py` | truth test built (36 mixes with known voices); separators being compared; the web collector is fetching |
| 15 | Steering and matching a track | `tools/steer.py` | working on our own model: a score is re-fitted to a track's tempo, key and swing, gets harmony and a double, and is locked to the beat. Lead vowels land within 6 to 7 ms of the beat on average, measured with a timing ruler that is itself right to 6.5 ms on real singers. Reading a track's key and bar line was right on 2 of 3 songs. Two takes sent, not rated. Since 28 Dec the neural singer is its default performer and it binds sung lines into songs: `./nightingale sing "WORDS"` and the `sing` statement, sung again only when their text changes ([notes/revoice.md](notes/revoice.md)) |
| 16 | Spoken and chanted hooks from a described voice, on the beat and on the song's notes | `research/voice/tools/chant.py` | rated 1 to 3 by the listener ("the ai generated tiktok voice, not sang, just spoken"; pitch as spoken was a "key mismatch"): a guide vocal only, never a finished one. One command (`chant.py hook`) takes words, a described voice and a song to a hook placed in the drop: a speech model says the line, the reading most like a chant is put on the 16ths (pauses moved only at silences, vowels stretched at most 1.3 times, consonants untouched) and on the key's first note and fifth (77 to 84% of voiced moments within 30 cents of the key). Also measures whether a speech model's accent is real: Qwen3-TTS VoiceDesign's is not, OmniVoice's British is. Notes: `notes/chant.md` |
| 17 | A singer assembled from pieces of real singers' recordings, every control a number | `research/voice/tools/sampler.py` | research, not in use. First take rated 2 ("super choppy / fading in and out"); two fixed takes on the page, not rated. A measure of whether a line holds together now puts the hook inside the range of real phrases for one woman and one man; the listener's fast sentence does not come out (67% of words). Needs the singers' analysed recordings kept on disk. Notes: [sampler.md](notes/sampler.md) |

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
