# Research log: the studio's own singing model

Every action on data and training, in order, oldest first. One line each: date, time, area, what was done, why, and the numbers. Add lines at the end and never rewrite earlier ones. No names of tracks or artists from the listener's own library, and no personal paths. The summary is in [README.md](README.md), the record of data sources in [DATA.md](DATA.md), and the detail per approach in `notes/`.

- 12-27 earlier [training] Version 1 of the acoustic model (6.72 million weights, decoder width 384) trained to 15,000 steps while recordings arrived: 3 hours at the start, 7.3 hours at the end (two altos, first clips of one tenor). Pitch came from a rule, not a model.
- 12-27 earlier [listening] Version 1 at 12,000 steps rated 3 (soft line) and 2 (hook): "great direction, too soft and doesn't finish the consonants at the end of words frequently, way muddier than the other one".
- 12-27 earlier [measure] Version 1 at 12,000 steps on the 128 BPM hook: pitch within 4 to 8 cents; words understood 61% from the smooth picture alone, 47% at the default depth, 37% deeper.
- 12-27 22:05 [setup] Network back: huggingface.co, its mirror, github and modelscope all reachable.
- 12-27 22:20 [decision] The own model is the main bet. Studio singers are the base, house vocals are the flavour and are weighted up.
- 12-27 22:34 [training] Version 2 started from step 0. Acoustic model 10.75 million weights (decoder width 512), batch 24 windows of 256 frames, 150,000 steps planned. Performance model 3.02 million weights, 20,000 steps planned. Changes against version 1: consonant frames count 2.5 times, 10% of samples unconditioned (guidance), a fourth expression curve for articulation, style and language inputs, singer table of 1,024.
- 12-27 22:34 [data] Training set at the start: 10.10 hours, 3,719 clips, 3 singers (GTSinger English: two altos, one tenor still downloading). New clips join at every save.
- 12-27 22:35 [setup] Hard limits for every background job after the computer ran out of memory: one job at a time, 2 to 4 processor threads, 3 to 4 GB, low priority.
- 12-27 22:40 [data] Separation environment installed apart from the studio's own. The listener's main music folder counted: 388 files, 11 GB.
- 12-27 22:41 [data] Training set 11.24 hours, 4,134 clips.
- 12-27 22:44 [decision] The neural singer (DiffSinger) is frozen at 4 of 5. It stays as the bar and as the teacher. All effort goes to the own model.
- 12-27 22:46 [data] Teacher-clip generator started on its first clips (DiffSinger voices, exact timings).
- 12-27 22:50 [data] Training set 12.29 hours, 4,525 clips.
- 12-27 22:52 [training] Acoustic model at step 2,900: smooth-picture loss 0.246, flow loss 0.309, 0.35 to 0.38 seconds a step with both models training.
- 12-27 22:53 [decision] From the listener: make altered copies of recordings that sound like different people, for studio and house clips; give house a very high share of training; use all music on this computer, continuously; fetch more from the web, not limited to open licences.
- 12-27 22:55 [data] Counted what exists. ccMixter: 6,016 acapellas (1,653 spoken word), 46 tagged house, 106 dance, 363 electronic, 676 at 120 to 130 BPM. MTG-Jamendo: 2,169 house tracks, 427 deep house, 2,827 dance, 1,604 tagged as having a voice.
- 12-27 22:55 [decision] Training data is temporary: it lives only in `TEMPORARY/` and is deleted when training ends. The record of sources is DATA.md plus one list per source kept on the computer.
- 12-27 22:55 [decision] From the web, only files a site offers as a download are taken. Streams are not recorded and protection is not broken, so Spotify is not a source.
- 12-27 22:58 [data] Separation models being fetched for the comparison (Demucs fine-tuned, BS-RoFormer, two Mel-Band RoFormers, MDX23C, de-reverb, lead-voice). The network gives 0.1 to 0.6 MB a second, so the 5.6 GB arrive over a few hours, most promising first.
- 12-27 22:56 [data] Web collector started (tools/gather.py). Order: ccMixter acapellas, song sets with the true voice as its own file, house tracks from open archives, SoundCloud files offered as downloads. Limits: downloads only, 4 connections, 120 GB.
- 12-27 22:57 [setup] Every agent told: training data only in TEMPORARY/, one record line per source file in data-record/, one line in this log per data or training action.
- 12-27 23:01 [data] Own-model training data (11 GB: GTSinger recordings, analysed features, download parts) moved from models/own/data to TEMPORARY/own/data, with a link left at the old path so running jobs carry on; tools/own.py now reads and writes TEMPORARY/own/data. Both training runs kept going (data is held in memory; next scans checked below).
- 12-27 23:00 [listening] Four files put in front of the listener as "Invented people": one untouched studio recording and three altered copies of it (the third altered further). To prove: altered copies still sound like real people, and like different ones. Not rated yet.
- 12-27 23:02 [data] teacher clips: a run of `tools/teach.py make 20` ended with 20 new clips (0 failed); the set is now 20 clips, 0.05 hours (T-azure 5, T-canary 5, T-leona 5, T-tiger 5), words understood by speech-to-text 80%. Each clip is recorded in `data-record/teacher.jsonl`.
