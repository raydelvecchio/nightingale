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
| ccMixter | acapellas uploaded for remixing, voice alone as delivered | 6,016 uploads; 1,653 spoken word left out, 4,363 sung. 1,137 in the house, dance, electronic and 120 to 130 BPM tiers go first, 488 rap last | its public query service, then each file from its own page; licence, tags, the uploader's notes (often words, tempo, key) and the site's checksum kept | fetching since 12-27 23:42, slowly: the site answers at 10 to 20 KB a second. Live count: `python3 tools/gather.py status` |
| MTG-Jamendo | full tracks with style tags | 70 house-family tracks with a voice tag (5 hours), 1,534 more with a voice tag in other styles (96 hours), 3,588 house-family tracks with no instrument tags (289 hours), 2,461 tagged with instruments but no voice (175 hours, last) | per track from the site's own download address (MP3, 192 kbit/s, licence read from each file), then separated | fetching since 12-27 23:32, voice-tagged first, about 250 KB a second |
| Free Music Archive | full tracks, house is a style under electronic | to be counted | per track, then separated | to check |
| Internet Archive net labels | house and deep house releases given away by small labels | to be counted | per file, then separated | to check |
| SoundCloud | house acapellas and vocal house the uploader offers as a download | to be counted | the offered file only | to check |
| MUSDB18-HQ, MoisesDB, Cambridge-MT | songs with the true voice as its own file | 150, 240 and several hundred songs | MUSDB18-HQ: voice and mix files read one by one out of the archive by byte range (a copy on Hugging Face, each file checked against the archive's checksum): 50 test songs as voice plus mix, 100 train songs as voice only, 5.5 GB. MoisesDB needs an account. Cambridge-MT being checked | MUSDB18-HQ fetching since 12-27 23:42, test half first, for the separator truth test |
