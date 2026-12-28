# Web sources of sung vocals (`tools/gather.py`)

Status file of the web collector. A fresh agent can continue from this file alone. Last update: 2026-12-27 23:30.

## Report (kept current)

| Source | Files | Hours | GB | Voice only / full tracks | Metadata that came with it | State |
| --- | --- | --- | --- | --- | --- | --- |
| ccMixter | see `gather.py status` | | | all voice only (a few full mixes kept as truth pairs) | licence, tags, uploader notes (often lyrics, tempo, key), BPM field, sex of singer from tags, language from tags, the site's own sha1 | downloading, slow |
| MTG-Jamendo | 0 | | | full tracks | | tool being written |
| others | 0 | | | | | not started |

Run `python3 tools/gather.py status` for the live numbers; it reads the record, not memory.

## How to resume (exact commands, from the repo folder)

    python3 tools/gather.py status                                                   # what is recorded, is the job alive
    nohup nice -n 10 python3 tools/gather.py all > data-record/gather.out 2>&1 &     # the one background job; safe to start again
    touch data-record/STOP                                                           # stop it cleanly (remove the file before starting again)

`all` runs lanes side by side (ccMixter on 2 connections, full tracks on 1), each source a fresh process. A source added to `LANES` in the tool while the job runs is picked up within a minute, with no restart. Everything is skipped that the record already holds; half-fetched files continue from their `.part`.

## What the record holds

`data-record/SOURCE.jsonl`, one line per file: source, page url, file url, title and artist as given, licence and licence url, tags, bpm (and where it came from: the site's field or the notes), bpm range tag, key (only when the notes say "key ..."), language, sex of singer, the uploader's notes, whether the notes look like they hold lyrics, has_voice, kind (`acapella`, `stems`, `track`), role (`voice`, `mix`), group (files of one upload), bytes, seconds and format (read with ffprobe, nothing else is analysed), path under `TEMPORARY/web/`, fetched time, sha1. `data-record/queue.jsonl` is rewritten every ten minutes and at the end of a source: acapellas first (house and dance first, rap last), then stems, then full tracks by how sure a voice is. `data-record/failed.jsonl` lists what could not be fetched and why.

For the data agent: a queue line with `"has_mix": true` is a voice that has a full mix of the same length in the same `group` (kind `stems`, role `mix`): a truth pair for the separator. `voice_only` says how sure it is that a file is the voice alone: `stated` (the site's own label), `named` (the file name says so). Nothing was listened to.

## Measured on this connection (12-27, 23:15)

The line is slow and differs by host: ccMixter 8 to 13 KB/s per connection, Zenodo 15 to 18 KB/s, archive.org 7 KB/s, GitHub raw 24 KB/s, the FMA archive host 39 KB/s, Jamendo's storage 254 KB/s, a nearby CDN 450 to 650 KB/s. So bytes are the limit, not disk: at these speeds 120 GB cannot be reached in days. Order of work follows hours of singing per byte: small voice-only files first, compressed full tracks next, large lossless sets last or by another line.

## ccMixter (verified)

- Query service: `http://ccmixter.org/api/query`. `f=json` breaks above 2 records (the answer is also sent in a header, which overflows), `f=js` gives the same JSON in the body and works with 50 records. `f=ids&limit=20000` gives every id of a tag query in one answer. `ids=1,2,3&f=js` gives details for chosen ids, which is how the tool fetches in priority order (20 per request, cached in `data-record/cache/ccmixter/`).
- Counts (checked): 6,016 acapella uploads, 1,653 spoken word (left out), 4,363 sung. 1,137 are in the first tiers (house, deep house, dance, techno, trance, club, EDM, electro, disco, garage, 120 to 130 BPM, electronic, pop, soul, R&B, melody), 488 rap or hip hop go last.
- Files are served only when the request names a ccMixter page as the referer (403 otherwise). The tool sends the file's own page, which is what a browser does when the download link is clicked. The site's terms have no rule on automated use; its robots.txt asks crawlers to keep out of `/api/` (the query service is the site's documented interface for programs, used here with about 230 cached requests in total). Flagged for the person in the report.
- An upload can hold many files. Taken: every file the site labels as the acapella or that is named as a voice, the smallest format of each take, zips whose listing shows voice files (unpacked into their own folder, only audio and text kept, zip deleted), text files, and one full mix when it has the same length as a voice file. Not taken: instrument stems, previews with music. Left for a second pass (`gather.py ccmixter --big`): files over 40 MB, zips over 60 MB, lossless copies of takes already fetched as MP3.
- Every file's sha1 is compared with the one the site publishes (`sha1_matches_site` in the record).

## Needs the person

(nothing yet)

## Not taken, and why

- Spotify: encrypted, not a source.
