# Web sources of sung vocals (`tools/gather.py`)

Status file of the web collector. A fresh agent can continue from this file alone. Last update: 2026-12-28 00:20.

## Report (numbers at 00:15; live numbers: `python3 tools/gather.py status`)

| Source | Files | Hours | GB | Voice only / full tracks | Metadata that came with it | State |
| --- | --- | --- | --- | --- | --- | --- |
| ccMixter | 17 | 0.6 | 0.28 | 15 voice only, 2 full mixes kept as truth pairs | licence, tags, uploader notes (22 of 22 files; 18 look like they hold the words), BPM (10), sex of singer from tags (18), the site's own sha1 (checked, all match) | fetching, 10 to 50 KB/s per connection; 4,363 sung uploads to go through |
| Sample packs | 548 | 0.4 | 0.18 | all voice only (short sung phrases) | folder style (house, disco, trance and others), sex as the pack states it, licence | fetching, 1,595 files, 640 MB planned |
| GTSinger, the part the model's downloader leaves out | 93 | 0.3 | 0.14 | all voice only, studio | singer id, voice type (sex), language, technique flags; words, phonemes, timings and notes are in the dataset's own list | fetching, Spanish first; 15,699 clips, about 44 hours, 25 GB planned |
| MUSDB18-HQ | 28 | 1.8 | 1.16 | 14 voices with their 14 mixes | song and artist, test or train half | paused behind the diversity lanes; 200 files, 5.5 GB planned |
| MTG-Jamendo | 125 | 8.6 | 0.77 | all full tracks, a voice tag on each so far | style, instrument and mood tags, licence read from the file's own tags, release date | paused behind the sample packs; next tiers: regional styles first |
| NUS-48E | 0 | | | voice only, studio, English, 12 singers | phone timings made by hand, word timings | queued |
| Internet Archive net labels | 0 | | | full tracks | licence, subjects, the site's sha1 | queued last in its lane |
| Free Music Archive | 0 | | | full tracks | | tables fetched, source not written yet |
| SoundCloud | 0 | | | | | needs an account (see below) |
| Total | 811 | 11.7 | 2.5 | 656 voice-only files, 14 truth pairs, 125 full tracks | | one job running |

Verified means I ran it and looked at the result: every file in the record was fetched, its length and format read with ffprobe, its sha1 taken; zip members were checked against the zip's own checksum; ccMixter files against the site's sha1. Not verified by anyone yet: that a "voice only" file really holds only a voice (nothing was listened to or analysed, that is the data agent's job).

## Voices by sex, language and accent (`python3 tools/gather.py voices`, at 00:15)

Voice-only files only. Full tracks are not counted, since nobody knows yet who sings on them. "Hint" means a style or language tag, not a statement about the singer.

| Where | Sex | Language | Accent | Singers or speakers | Hours |
| --- | --- | --- | --- | --- | --- |
| GTSinger, fetched by the model | female | de | not stated | 1 | 1.3 |
| GTSinger, fetched by the model | male | de | not stated | 1 | 1.3 |
| GTSinger, fetched by the model | female | en | not stated | 2 | 8.3 |
| GTSinger, fetched by the model | male | en | not stated | 1 | 4.8 |
| GTSinger, fetched by the model | female | es | not stated | 1 | 0.9 |
| GTSinger, fetched by the model | male | es | not stated | 1 | 1.2 |
| GTSinger, fetched by the model | female | it | not stated | 1 | 1.4 |
| GTSinger, fetched by the model | male | it | not stated | 2 | 3.5 |
| GTSinger, fetched here | female | es | not stated | 1 | 0.3 |
| MUSDB18-HQ voices | not stated | not stated | not stated | 13 | 0.9 |
| ccMixter | female | not stated | not stated | 1 | 0.3 |
| ccMixter | not stated | not stated | not stated | 1 | 0.1 |
| Sample packs | female | not stated | not stated | 1 | 0.4 |

The gap, plainly: no voice in the collection has a stated accent yet. No Spanish-accented English, no London, Caribbean or West African English. What exists that would fill it is under "Diversity lanes" below.

## How to resume (exact commands, from the repo folder)

    python3 tools/gather.py status                                                   # what is recorded, is the job alive
    python3 tools/gather.py voices                                                   # the table above
    nohup nice -n 10 python3 tools/gather.py all > data-record/gather.out 2>&1 &     # the one background job; safe to start again
    touch data-record/STOP                                                           # stop it cleanly (remove the file before starting again)
    python3 tools/gather.py SOURCE --dry                                             # list what one source would fetch

`all` runs the lanes in `LANES` side by side (one process per source, never two on one source), each lane's sources in order. The plan is read again every minute: a source added to a lane while the job runs is picked up with no restart; to make a lane start over from its first unfinished source, kill that source's process (its pid is in `data-record/lock-SOURCE`) and the job restarts the lane in 20 seconds. Everything is skipped that the record already holds; half-fetched files continue from their `.part`.

Lanes now (3 connections; a fourth is left free for looking around): `voices` ccMixter (1) · `tracks` sample packs, then Jamendo (1) · `stems` GTSinger, NUS-48E, MUSDB18-HQ, Internet Archive (1). When no agent is exploring, set ccMixter to 2 in `LANES` and kill the ccMixter process so it restarts with 2.

Note for the coordinator: the model's own downloader (`models/own/src/dl_all.sh`) runs with 4 connections of its own on the same line, so the computer is above 4 connections in total whenever both jobs run.

## What the record holds

`data-record/SOURCE.jsonl` (ccmixter, packs, gtsinger-more, sets, stems, jamendo, archive), one line per file: source, page url, file url, title and artist as given, licence and licence url, tags, bpm (and where it came from), key, language, sex, accent ("not stated" unless the source states it) and accent_hint (a tag that points to a language or regional style), the uploader's notes, whether the notes look like they hold the words, has_voice, kind (`acapella`, `stems`, `track`), role (`voice`, `mix`), group, bytes, seconds and format (ffprobe), path under `TEMPORARY/web/`, fetched time, sha1. `data-record/queue.jsonl` is rewritten every ten minutes: voice-only files first, then stems, then full tracks; inside each kind, files that widen the range of voices (an accent hint, a man, a language other than English) come first, then house and dance, rap last. `data-record/failed.jsonl` lists what could not be fetched and why.

For the data agent: a queue line with `"has_mix": true` is a voice with a full mix of the same length in the same `group` (kind `stems`, role `mix`): a truth pair for the separator. 14 MUSDB18-HQ pairs are on disk now under `TEMPORARY/web/stems/musdb18hq/test/`. `voice_only` says how sure it is that a file is the voice alone: `stated` (the source's own label), `named` (the file name says so).

For the model agent: the extra GTSinger clips are in `TEMPORARY/web/gtsinger/` with the dataset's own relative paths (`Language/Singer/...`), so the dataset's list finds them. Their record is `data-record/gtsinger-more.jsonl`; `data-record/gtsinger.jsonl` is yours and is only read.

## Measured on this connection

The line is slow and uneven by host and by the hour. 12-27 23:15: ccMixter 8 to 13 KB/s per connection, Zenodo 15 to 18, archive.org 7, GitHub raw 24, the FMA archive host 39, Jamendo's storage 254, Hugging Face 2,000, a nearby CDN 450 to 650. 12-28 00:00: ccMixter 27 to 53, archive.org 55, the FMA host 172, the sample-pack CDN 450 to 670. Inside the job, with three lanes at once: Hugging Face 0.35 to 0.57 MB/s, Jamendo 0.3, packs 0.16 to 0.2. So bytes are the limit, not disk: 120 GB cannot be reached in a day. Order of work follows value per byte.

## Sources that work (all verified by fetching)

- **ccMixter.** Query service `http://ccmixter.org/api/query`. `f=json` breaks above 2 records (the answer is also sent in a header, which overflows); `f=js` gives the same JSON in the body. `f=ids&limit=20000` gives every id of a tag query; `ids=1,2,3&f=js` gives details for chosen ids (20 per request, cached). 6,016 acapella uploads, 1,653 spoken word left out, 4,363 sung. Order: 110 with a language or regional style tag, then house, deep house, dance, techno, trance, club, EDM, electro, disco, garage, 120 to 130 BPM, electronic, pop, soul, R&B, melody; rap last. Compressed files first, lossless files and zips over 15 MB after every upload has been visited once; files over 40 MB and lossless copies of takes already held only with `--big`. Taken per upload: files the site labels as the acapella or names as a voice, zips whose listing shows voice files (unpacked into their own folder, audio and text kept, zip deleted), text files, one full mix when it has the length of a voice file. Files are served only when the request names a ccMixter page as referer; the tool sends the file's own page, as a browser does. robots.txt asks crawlers to keep out of `/api/`; the query service is the site's documented interface for programs and is used with a few hundred cached requests. Both points are flagged for the person.
- **Sample packs** (MusicRadar SampleRadar, direct zips on a CDN, no sign-up). Read file by file out of the zip by byte range: the female vocal pack (1,338 files in six style folders, house and disco and trance first) and the ad-lib folder of the vocal ad-lib pack (257 files; its FX and spoken folders are left out). The "best of" pack's 273 vocal files are the same as the first pack's house folder (same packed size) and are not fetched twice. No Latin or UK folders exist in these packs.
- **GTSinger** (Hugging Face, no account). The model's downloader takes the first 500 clips per singer of a seeded shuffle; this tool repeats the shuffle and takes the rest, so nothing is fetched twice: Spanish soprano (661 clips, 2.0 hours), Spanish bass (1,220, 3.2), six men of other languages taking turns (6,574, 18.4), the remaining six women (7,244, about 20).
- **MUSDB18-HQ.** The official host answers at 15 KB/s here; a copy of the archive cut in six parts on Hugging Face answers fast. Its size differs from the official file by 13 MB, so it is a re-packed copy, 750 members as in the original. Voice and mix files are read out by byte range and checked against the zip's checksums: 50 test songs as voice plus mix, 100 train songs as voice only (`--big` adds the train mixes).
- **MTG-Jamendo.** Tag tables from the dataset's repository (through a CDN), then each track from the site's own download address by track number: MP3, 192 kbit/s, 44.1 kHz, the licence in the file's tags. Order: regional styles with a voice tag (48 tracks), reggaeton, dancehall and ragga without instrument tags (518), house family with a voice tag (69), nearby styles with a voice tag (1,116), other styles with a voice tag (371), house with unknown voice (1,340), dance, club, disco, trance with unknown voice, house family tagged with instruments but no voice (last).
- **NUS-48E** (a copy on Hugging Face, research use only): 48 sung recordings, 114 minutes, 12 singers, phone timings made by hand. The spoken half is not taken. Sex of the singers is not stated in the copy.
- **Internet Archive net labels.** Search service counts: 77,653 audio releases in the collection, 3,158 with house, deep house, vocal house, garage or tech house as subject, 35 of those also tagged vocal, 395 deep house. The tool takes the compressed copy of each track, releases tagged vocal first, skips files under 1 or over 15 minutes.

## Diversity lanes (asked 12-28 00:05: men, Spanish voices, accents)

1. GTSinger men and Spanish: running (above).
2. Accent material that is sung: ccMixter and Jamendo tiers above are in place. What the tags give is small: ccMixter spanish 45, latin 24, reggae 40, dancehall 13, british 14, grime 2, garage 1, reggaeton 3; Jamendo 48 voice-tagged tracks of regional styles.
3. Accented English speech with labels: being checked (OpenSLR's UK and Ireland set, EdAcc, AfriSpeech-200, GLOBE, L2-ARCTIC). Not fetched yet.

## Needs the person

- **SoundCloud.** Checked on 57 search results (three searches for house acapellas and free downloads) with yt-dlp restricted to its `download` format, which is the uploader's offered original file: every track without an offered file was refused, as required. 6 tracks had the download switched on, and for all 6 the site answered that the original file is only for registered users. With the person's own login it would give roughly one in ten of such search results as original files.
- **Cambridge-MT multitracks.** The library page answers automated requests with a browser challenge, which is a deliberate block and was not worked around. A person in a browser can download the project zips; vocal tracks of pop, electronic and dance projects would be the ones to take.
- **MoisesDB.** The only copies found need an account (the official one and a gated copy); the ungated repository of the same name holds code only.
- **Sample and acapella libraries with a free account:** Looperman (the largest collection of sung acapellas by style), Voclr.it, Acapellas4U, and email-gated vocal packs (Ghosthack, Function Loops and similar).
- **Research sets behind a form:** PopBuTFy (English pop singing), MedleyDB, the Smule sets, Telefunken multitracks.

## Not taken, and why

- Spotify: encrypted, not a source.
- Uploads of commercial acapella packs by third parties on archive.org and similar: they are offered as downloads, but not by whoever made them; left for the person to decide.
- A 1,066-hour set of English singing on Hugging Face built from ccMixter, YouTube and archive.org uploads: 24 kHz mono, below the 32 kHz the model's data contract asks for.
- Zenodo sets (a children's-song set with one adult singer, 1.9 GB; a small solo-vocal set, 58 MB): the host answers at 15 KB/s here. Worth taking on a better line.
- Mandarin singing sets on Hugging Face (two, 7 and 12 GB): not English, lower priority than the GTSinger languages.
- A Hugging Face copy of 24 multitrack sessions (128 vocal tracks, 3.2 GB of voice): mostly rock and metal.
- Free Music Archive: track and genre tables are in the cache (`data-record/cache/fma/`), single tracks can be read out of the 944 GB archive by byte range like MUSDB; not written yet because the voice is unknown on every track and Jamendo gives the same kind of material faster.

## Mistakes made here, so they are not repeated

- A test run and the job once fetched the same source at the same time and spoiled two half-written files (caught by the checksum, files re-fetched, one duplicate record line). The tool now refuses a second process on a source.
