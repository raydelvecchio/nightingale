# House vocals for the own model (`tools/corpus.py`, `tools/align.py`)

Status file of the data agent. A fresh agent can continue from this file alone. Last update: 2026-12-27 22:40.

## What this is for

The own model (`tools/own.py`, notes in `own.md`) learns from studio singers. This work adds the flavour layer: real house vocals, pulled out of full tracks or taken from openly licensed acapellas, cut into phrases and labelled with words, phonemes, notes and, the part nobody else has, where every syllable sits against the track's beat grid.

The person's rule (their words, relayed): the collecting must "VERIFY it actually ONLY gets the acapella", because the last stems they heard still had music behind the voice. So separation quality is proved first, on a truth test, before any volume. Nothing past the pilot runs until they have listened to six samples and said yes.

## Hard limits on this machine (from the coordinator, 22:35)

One compute process at a time, at most 3 CPU threads, `nice -n 10`, under 4 GB of memory, at most 4 download connections. Check `memory_pressure | tail -1` before a separation run and wait if free memory is under 30%. The own model's training has the GPU first: if `models/own/logs/train-acoustic.log` shows s/step up by more than 30%, separation moves to CPU or pauses.

## State

- 22:40 environment `models/corpus/.venv` being installed (audio-separator, demucs, torch, faster-whisper). Nothing was added to the shared repo `.venv`.
- Next: truth test (known voice + known band), separator comparison, bleed checker, then the pilot.

## Sources (counts only, no titles)

- Library `~/Music/Music`: 388 audio files (194 mp3, 190 aiff, 3 wav, 1 m4a), 11 GB. Read only. (The brief said about 900; other folders next to it hold DJ backups and this studio's own renders and are not used.)
- ccMixter: not fetched yet.
- Drop folder `acapellas/`: empty so far.
