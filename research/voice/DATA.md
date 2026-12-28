# Where the training data comes from

The record of every source of audio the studio's own singing model learns from. Counts and methods are here. One list per source, with every file, where it was fetched from and what was made of it, is kept on the computer in `data-record/` and never committed. What was done and when is in [LOG.md](LOG.md).

## Rules

1. **Training data is temporary.** All of it (downloads, separated voices, clips, altered copies, analysed features) lives in `TEMPORARY/` and nowhere else. A full track fetched from the web is deleted as soon as its voice has been taken out. Everything else in the folder is deleted when training ends. The trained model and this record stay.
2. **The listener's own music is read where it lives**, never moved, changed or named here. Only counts appear.
3. **Only the voice.** A clip separated from a full track enters training only after the separator was proved on mixes where the true voice is known, the clip passed the automatic check for leftover music, and the listener confirmed samples by ear.
4. **Every clip remembers its source**, so one source can be taken out of training again.
5. **What is fetched from the web:** files a site offers as a download, whatever their licence (the listener checks licences before anything is released). Not done: recording a stream, breaking protection, anything behind a login. Spotify is not a source, because its audio is encrypted.

## Sources

Status on 2026-12-27, 22:57.

| Source | What it is | How much exists | How it is taken | Status |
| --- | --- | --- | --- | --- |
| GTSinger, English | studio singers, dry, labelled with phonemes, notes and techniques | 3 singers (two altos, one tenor), 4,827 recordings, complete | open dataset, from huggingface.co; one line per recording in `data-record/gtsinger.jsonl` | in training: 13.1 hours, 4,827 clips |
| GTSinger, other languages | the same, about 17 more singers (Italian, German, Spanish, French, Korean, Japanese, Chinese, Russian) | about 70 hours in the set; up to 500 clips per singer are fetched (Italian 1,050 of 1,345 so far) | open dataset, from huggingface.co, 4 connections; `data-record/gtsinger.jsonl` | arriving; analysed with their non-English sounds as tokens of their own; join version 3 only |
| Altered copies | (a) second analysis: every clip analysed once more at another key (1.5 to 5 semitones) and/or speed (0.78 to 1.27), same singer, amount given to the model; (b) invented people: the line moved to another register with the throat reshaped, re-sung by the sound generator, as a new singer | (a) one per clip: 5,918 so far; (b) none in training | made here; one line per copy with its source clip and settings in `data-record/altered.jsonl` | (a) made for every clip, used by version 3; (b) on hold: round 1 was rated 5 of 5 for quality but heard as the same singer or as a child, round 2 is with the listener |
| Teacher clips | lines sung by the DiffSinger voices rated 4, with exact timings | as many as wanted | made here | generator running its first clips |
| The listener's own library | released house and melodic techno, voice separated out | 388 files, 11 GB in the main folder; other folders being counted | separated here | waiting for the separator proof |
| ccMixter | acapellas uploaded for remixing | 6,016 (1,653 are spoken word and are left out). Tagged: 363 electronic, 106 dance, 76 techno, 46 house, 27 trance; 676 at 120 to 130 BPM; 1,683 women, 2,733 men | its public query service | to fetch |
| MTG-Jamendo | full tracks with style tags | 2,169 house, 427 deep house, 2,827 dance, 1,528 trance, 180 electro house; 1,604 tracks tagged as having a voice | per track, then separated | to fetch |
| Free Music Archive | full tracks, house is a style under electronic | to be counted | per track, then separated | to check |
| Internet Archive net labels | house and deep house releases given away by small labels | to be counted | per file, then separated | to check |
| SoundCloud | house acapellas and vocal house the uploader offers as a download | to be counted | the offered file only | to check |
| MUSDB18-HQ, MoisesDB, Cambridge-MT | songs with the true voice as its own file | 150, 240 and several hundred songs | open sets | truth test for the separator first, clean voices after |
