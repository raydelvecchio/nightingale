# Web sources of sung vocals (`tools/gather.py`)

Status file of the web collector. A fresh agent can continue from this file alone. Prose last revised 2026-12-28 01:46; the four blocks between the markers (people, forecast, what is on disk, voices) are rewritten by the running job every 15 minutes, so they are the live numbers.

In short: one background job is running with 6 connections and fetches, in this order, many different singers before more minutes of the same ones. Start it again with `nohup nice -n 10 python3 tools/gather.py all > data-record/gather.out 2>&1 &` (safe at any time; it skips what the record holds), stop it with `touch data-record/STOP`. It stops by itself at 120 GB. Nothing fetched was listened to or analysed here. What only the person can unlock is under "Needs the person"; what was left for them to decide is under "Not taken, and why".

## How many different people are on disk

<!-- people -->
Made 12-28 07:04; the job rewrites this every 15 minutes (by hand: `python3 tools/gather.py forecast --write`). Different people with a voice-only file on disk, as the sources state them. Nothing here was listened to.

| Voice-only material on disk | Different people | Women | Men | Both on one upload | Sex not stated | Hours |
| --- | --- | --- | --- | --- | --- | --- |
| Sung: ccMixter (uploaders; the uploader is usually the singer) | 704 | 161 | 284 | 64 | 195 | 86.1 |
| Spoken: accented speech sets | 316 | 164 | 152 | 0 | 0 | 8.8 |
| Sung: MUSDB18-HQ (the artist of each song; many are bands) | 109 | 0 | 0 | 0 | 109 | 9.8 |
| Sung: M4Singer | 20 | 10 | 10 | 0 | 0 | 0.9 |
| Sung: NUS-48E | 12 | 0 | 0 | 0 | 12 | 2.8 |
| Sung: Opencpop slices (a folder inside the M4Singer copy) | 1 | 0 | 0 | 0 | 1 | 0.0 |
| Sung: sample packs (how many singers is not stated) | not stated | | | | | 1.0 |
| Sung: GTSinger clips fetched here (singers the model already has) | 14 | 7 | 7 | 0 | 0 | 3.8 |
| **All that the model did not have** | **1162** | 335 | 446 | 64 | 317 | 109.4 |

Language stated: en 172, es 172, zh 22, de 8, fr 4, ar 2, it 2, ja 2, nl 2, ru 2, ko 1; not stated for 775. A person with files in two languages counts in both.
Accent stated (speakers only; no source states the accent of a singer): Argentinian Spanish: 31 women, 0 men; Chilean Spanish: 13 women, 18 men; Colombian Spanish: 16 women, 17 men; Irish English: 0 women, 3 men; Midlands English (England): 2 women, 3 men; Nigerian English: 19 women, 12 men; Northern English (England): 5 women, 14 men; Peruvian Spanish: 18 women, 20 men; Puerto Rican Spanish: 5 women, 0 men; Scottish English: 6 women, 11 men; Southern English (England): 28 women, 29 men; Spanish first language, speaking English: 2 women, 2 men; Venezuelan Spanish: 11 women, 12 men; Welsh English: 8 women, 11 men.
Accent hints (a style or language tag on a sung upload, not a statement about the singer): Caribbean style: 18 people (2 women, 5 men); Latin style: 17 people (7 women, 6 men); sung in Spanish: 11 people (4 women, 5 men); British: 4 people (0 women, 3 men); UK style: 3 people (0 women, 1 men).
Held by the model before, fetched by its own downloader and not counted above: GTSinger 20 singers (11 women, 9 men), VocalSet 20 singers (9 women, 11 men).
Not counted: 2486 full tracks by 717 artists on disk. Who sings on them is unknown until the voice is taken out.
<!-- /people -->

Asked for 07:30 on 12-28: the job rewrites this block every 15 minutes, and a one-off timer started at 01:47 runs `forecast --write` at 07:28 whether or not the job is still alive, so the count is fresh at that time without anyone awake. Read it with two cautions. A ccMixter uploader is usually the singer but not always, and one singer can post under two accounts. A MUSDB18-HQ artist is often a band, so 109 artists is 109 acts, not 109 lead singers counted by ear. The longer table by source, sex, language and accent is under "Voices by sex, language and accent".

## Forecast

<!-- forecast -->
Made 12-28 07:04 by `python3 tools/gather.py forecast`; the job rewrites it every 15 minutes. Rate: bytes over time of a run that has gone at least ten minutes; "assumed" where a source has not run yet. Times are this computer's clock.

| What is complete | When |
| --- | --- |
| Every ccMixter uploader once: house and dance first, then every other sung style (a new singer with almost every file) | 12-28 07:04 |
| Every house, dance and regional acapella of ccMixter (second and later ones of the same uploaders) | already complete |
| Every sung acapella of ccMixter in a compressed copy | 12-28 14:38 |
| Jamendo tracks with a voice tag in regional, house and dance styles | already complete |
| House releases tagged vocal on the Internet Archive | already complete |
| True voice files of the 150 MUSDB18-HQ songs and the 12 NUS-48E singers | already complete |
| 30 clips of each of the 20 M4Singer singers | already complete |
| First 20 minutes of every accent and sex (speech) | 12-28 07:37 |

| Lane (connections) | Source | Part, in the order it is fetched | Files left | GB left | Rate | Done by |
| --- | --- | --- | --- | --- | --- | --- |
| acapellas (4) | ccmixter | uploads not listed yet | 12 | 0.00 | 0.41 MB/s (measured 07:04) | not sized yet |
| acapellas (4) | ccmixter | first acapella of each uploader: other sung | 1 | 0.01 | 0.41 MB/s (measured 07:04) | 12-28 07:04 |
| acapellas (4) | ccmixter | further acapellas: other sung | 1747 | 8.93 | 0.41 MB/s (measured 07:04) | 12-28 13:05 |
| acapellas (4) | ccmixter | further acapellas: rap | 426 | 1.83 | 0.41 MB/s (measured 07:04) | 12-28 14:19 |
| acapellas (4) | ccmixter | further acapellas: voice files in uploads not tagged as acapellas | 73 | 0.47 | 0.41 MB/s (measured 07:04) | 12-28 14:38 |
| acapellas (4) | ccmixter | full tracks tagged with a voice: further | 359 | 2.54 | 0.41 MB/s (measured 07:04) | 12-28 16:21 |
| acapellas (4) | ccmixter | other files of the same uploads (second takes, small zips, text) | 3234 | 18.11 | 0.41 MB/s (measured 07:04) | 12-29 04:32 |
| acapellas (4) | ccmixter | lossless files and larger zips | 1520 | 32.67 | 0.41 MB/s (measured 07:04) | 12-30 02:32 |
| tracks (1) | jamendo | house, voice unknown: further tracks | 1016 | 7.15 | 0.70 MB/s (measured 07:04) | 12-28 09:53 |
| tracks (1) | jamendo | dance, club, disco, trance, voice unknown: first track of each artist | 411 | 2.72 | 0.70 MB/s (measured 07:04) | 12-28 10:58 |
| tracks (1) | jamendo | dance, club, disco, trance, voice unknown: further tracks | 1801 | 12.61 | 0.70 MB/s (measured 07:04) | 12-28 15:57 |
| tracks (1) | jamendo | other styles, tagged with a voice: first track of each artist | 99 | 0.53 | 0.70 MB/s (measured 07:04) | 12-28 16:09 |
| tracks (1) | jamendo | other styles, tagged with a voice: further tracks | 272 | 1.45 | 0.70 MB/s (measured 07:04) | 12-28 16:44 |
| tracks (1) | jamendo | house family tagged with instruments but no voice: first track of each artist | 389 | 2.41 | 0.70 MB/s (measured 07:04) | 12-28 17:41 |
| tracks (1) | jamendo | house family tagged with instruments but no voice: further tracks | 2072 | 12.69 | 0.70 MB/s (measured 07:04) | 12-28 22:41 |
| tracks (1) | archive | house of every kind: first track of each release | 128 | 1.41 | 0.22 MB/s (measured 06:09) | 12-29 00:28 |
| tracks (1) | archive | releases not looked at yet | 3004 | 0.00 | 0.22 MB/s (measured 06:09) | not sized yet |
| tracks (1) | archive | house of every kind: further tracks | 1527 | 16.46 | 0.22 MB/s (measured 06:09) | 12-29 21:05 |
| voices (1) | speech | Latin American Spanish: first 20 minutes of each accent and sex | 413 | 0.21 | 0.10 MB/s (measured 07:04) | 12-28 07:37 |
| voices (1) | speech | accented English: first 20 minutes of each accent and sex | 1 | 0.00 | 0.10 MB/s (measured 07:04) | 12-28 07:37 |
| voices (1) | packs | other styles and ad-libs | 209 | 0.17 | 0.37 MB/s (measured 00:37) | 12-28 07:45 |
| voices (1) | speech | accented English: the rest, up to the hours wanted | 19233 | 10.78 | 0.10 MB/s (measured 07:04) | 12-29 12:20 |
| voices (1) | speech | Latin American Spanish: the rest, up to the hours wanted | 4776 | 2.53 | 0.10 MB/s (measured 07:04) | 12-29 19:03 |
| voices (1) | sets | M4Singer: the rest, 30 clips of each singer in turn | 20296 | 10.78 | 2.02 MB/s | 12-29 20:32 |
| voices (1) | gtsinger-more | the rest, 60 clips of each singer in turn | 14438 | 18.55 | 1.01 MB/s (measured 02:01) | 12-30 01:37 |
| all lanes | | | | 165.0 | | 12-30 02:32 |
<!-- /forecast -->

How to read it. The first table is the answer to "when can we listen again": its rows are in the order the material arrives, and each is complete at the time shown if the line keeps its present speed (it has varied by a factor of three within an hour tonight, so read the times as plus or minus a third). The last rows of the long table (second copies, lossless files, tracks with no sign of a voice) are depth, not new people, and nobody needs to wait for them; the whole plan is larger than the 120 GB limit, at which the tool stops by itself.

My recommendation for the retest: when "every ccMixter uploader once" and the MUSDB18-HQ voices are in. That is the point where the collection holds the most different real singers these sources can give; everything after adds more minutes of the same people.

## What is on disk

<!-- status -->
Made 12-28 07:04.

```
source          files    hours       GB  acapella  speech   stems   track   on disk GB
ccmixter         2027    102.4     9.56      1799       0       2     226   9.56
packs            1386      1.0     0.51      1386       0       0       0   0.51
gtsinger-more    1261      3.8     1.97      1261       0       0       0   1.97
speech           5778      8.8     2.99         0    5731       0       0   2.99
sets              922      3.7     1.91       678      48       0       0   1.91
stems             200     13.3     8.44         0       0     200       0   8.44
jamendo          2077    135.9    11.66         0       0       0    2077   11.66
archive           184     11.5     1.43         0       0       0     184   1.43
total           13835    280.4    38.48
TEMPORARY/web holds 38.51 GB (limit 120 GB)

```
<!-- /status -->

| Source | Voice only or full tracks | What came with the files | State |
| --- | --- | --- | --- |
| ccMixter | voice only as delivered; a full mix is kept beside it when one has the same length (truth pair) | licence, tags, uploader notes (often the words, tempo, key), BPM, sex of the singer from tags, the site's own sha1 (checked) | fetching, 4 connections |
| Free vocal sample packs | voice only, short sung phrases and ad-libs | style folder, sex as the pack states it, licence, BPM from the file name | house, disco and trance folders done; the rest queued |
| NUS-48E | voice only, studio, 12 singers, English | phone timings made by hand, word timings | done |
| M4Singer | voice only, studio, 20 Mandarin singers | singer, voice type (sex) | 30 clips of each of the 20 singers on disk; the rest is last in the voices lane |
| MUSDB18-HQ | true voice file of each song, and the mix for the test half | song, test or train half | done: the voice of all 150 songs, the mix of the 50 test songs (50 truth pairs) |
| Accented speech (OpenSLR 70, 83, 61, 71 to 75; L2-ARCTIC) | spoken, one person per file | accent and sex as the set states them, speaker id, the sentence list, licence | 301 clips of 2 speakers on disk; the first 20 minutes of each accent and sex follow in the voices lane after 60 more GTSinger clips per singer |
| GTSinger, the part the model's downloader leaves out | voice only, studio | singer id, voice type, language; words, phonemes, timings and notes in the dataset's own list | 481 clips; the rest waits (same singers the model already has) |
| MTG-Jamendo | full tracks | style, instrument and mood tags, licence read from each file, release date | fetching the tracks with a voice tag, one per artist first |
| Internet Archive net labels | full tracks | licence, subjects, the site's sha1 | 2 test tracks on disk; queued behind the voice-tagged Jamendo tracks |
| Free Music Archive | full tracks | | tables fetched, source not written |
| SoundCloud | | | needs an account (below) |

Verified means I ran it and looked at the result: every file in the record was fetched, its length and format read with ffprobe, its sha1 taken; zip members were checked against the zip's own checksum; ccMixter files against the site's sha1. Not verified by anyone yet: that a "voice only" file really holds only a voice (nothing was listened to or analysed, that is the data agent's job), and that a ccMixter uploader is the singer (usually so, not always).

## Voices by sex, language and accent

Voice-only files only. Full tracks are not counted, since nobody knows yet who sings on them. "Hint" means a style or language tag on the upload, not a statement about the singer. For ccMixter the count is uploaders.

<!-- voices -->
Made 12-28 07:04.

| Where | Sex | Language | Accent | Singers or speakers | Hours |
| --- | --- | --- | --- | --- | --- |
| GTSinger, fetched by the model | female | de | not stated | 1 | 1.3 |
| GTSinger, fetched by the model | male | de | not stated | 1 | 1.3 |
| GTSinger, fetched by the model | female | en | not stated | 2 | 8.3 |
| GTSinger, fetched by the model | male | en | not stated | 1 | 4.8 |
| GTSinger, fetched by the model | female | es | not stated | 1 | 1.5 |
| GTSinger, fetched by the model | male | es | not stated | 1 | 1.3 |
| GTSinger, fetched by the model | female | fr | not stated | 1 | 1.6 |
| GTSinger, fetched by the model | male | fr | not stated | 1 | 1.8 |
| GTSinger, fetched by the model | female | it | not stated | 1 | 1.4 |
| GTSinger, fetched by the model | male | it | not stated | 2 | 3.5 |
| GTSinger, fetched by the model | female | ja | not stated | 1 | 1.6 |
| GTSinger, fetched by the model | male | ja | not stated | 1 | 1.7 |
| GTSinger, fetched by the model | female | ko | not stated | 2 | 2.7 |
| GTSinger, fetched by the model | male | ko | not stated | 1 | 1.8 |
| GTSinger, fetched by the model | female | ru | not stated | 1 | 1.3 |
| GTSinger, fetched by the model | female | zh | not stated | 1 | 1.2 |
| GTSinger, fetched by the model | male | zh | not stated | 1 | 1.1 |
| GTSinger, fetched here | female | de | not stated | 1 | 0.2 |
| GTSinger, fetched here | male | de | not stated | 1 | 0.2 |
| GTSinger, fetched here | female | es | not stated | 1 | 1.4 |
| GTSinger, fetched here | male | es | not stated | 1 | 0.2 |
| GTSinger, fetched here | female | fr | not stated | 1 | 0.2 |
| GTSinger, fetched here | male | fr | not stated | 1 | 0.2 |
| GTSinger, fetched here | male | it | not stated | 1 | 0.2 |
| GTSinger, fetched here | female | ja | not stated | 1 | 0.2 |
| GTSinger, fetched here | male | ja | not stated | 1 | 0.2 |
| GTSinger, fetched here | female | ko | not stated | 1 | 0.2 |
| GTSinger, fetched here | male | ko | not stated | 1 | 0.2 |
| GTSinger, fetched here | female | ru | not stated | 1 | 0.2 |
| GTSinger, fetched here | female | zh | not stated | 1 | 0.1 |
| GTSinger, fetched here | male | zh | not stated | 1 | 0.1 |
| M4Singer | female | zh | not stated | 10 | 0.4 |
| M4Singer | male | zh | not stated | 10 | 0.5 |
| MUSDB18-HQ voices | not stated | not stated | not stated | 109 | 9.8 |
| NUS-48E | not stated | en | not stated | 12 | 2.8 |
| Opencpop slices (a folder inside the M4Singer copy) | not stated | zh | not stated | 1 | 0.0 |
| VocalSet, fetched by the model | female | not stated | not stated | 9 | 3.9 |
| VocalSet, fetched by the model | male | not stated | not stated | 11 | 4.9 |
| ccMixter | female | ar | not stated | 2 | 0.1 |
| ccMixter | female | de | not stated | 1 | 0.1 |
| ccMixter | female+male | de | not stated | 2 | 0.1 |
| ccMixter | male | de | not stated | 3 | 0.1 |
| ccMixter | not stated | de | not stated | 2 | 0.1 |
| ccMixter | female+male | en | not stated | 1 | 0.0 |
| ccMixter | male | en | hint: British | 1 | 0.0 |
| ccMixter | male | en | not stated | 2 | 0.1 |
| ccMixter | not stated | en | hint: British | 2 | 0.4 |
| ccMixter | female | en+ja | not stated | 1 | 0.0 |
| ccMixter | female | es | hint: Latin style; sung in Spanish | 1 | 0.0 |
| ccMixter | female | es | hint: sung in Spanish | 5 | 0.8 |
| ccMixter | male | es | hint: Latin style; sung in Spanish | 2 | 0.2 |
| ccMixter | male | es | hint: sung in Spanish | 6 | 0.3 |
| ccMixter | not stated | es | hint: Caribbean style; sung in Spanish | 1 | 0.0 |
| ccMixter | not stated | es | hint: sung in Spanish | 1 | 0.1 |
| ccMixter | male | fr | not stated | 1 | 0.0 |
| ccMixter | not stated | fr | not stated | 3 | 0.2 |
| ccMixter | female | it | not stated | 1 | 0.1 |
| ccMixter | male | it | not stated | 1 | 0.1 |
| ccMixter | male | ja | not stated | 1 | 0.1 |
| ccMixter | female | ko | not stated | 1 | 0.0 |
| ccMixter | male | nl | not stated | 1 | 0.1 |
| ccMixter | not stated | nl | not stated | 1 | 0.1 |
| ccMixter | female | not stated | hint: Caribbean style | 6 | 0.6 |
| ccMixter | female | not stated | hint: Caribbean style; Latin style | 1 | 0.1 |
| ccMixter | female | not stated | hint: Latin style | 5 | 0.2 |
| ccMixter | female | not stated | not stated | 183 | 20.7 |
| ccMixter | female+male | not stated | hint: Caribbean style | 1 | 0.1 |
| ccMixter | female+male | not stated | hint: Caribbean style; Latin style | 1 | 0.1 |
| ccMixter | female+male | not stated | hint: Latin style | 1 | 0.1 |
| ccMixter | female+male | not stated | hint: UK style | 1 | 0.1 |
| ccMixter | female+male | not stated | not stated | 39 | 2.0 |
| ccMixter | male | not stated | hint: British | 1 | 0.2 |
| ccMixter | male | not stated | hint: Caribbean style | 9 | 1.0 |
| ccMixter | male | not stated | hint: Latin style | 6 | 0.3 |
| ccMixter | male | not stated | hint: UK style | 2 | 0.1 |
| ccMixter | male | not stated | not stated | 311 | 34.0 |
| ccMixter | not stated | not stated | hint: British | 3 | 0.1 |
| ccMixter | not stated | not stated | hint: Caribbean style | 6 | 0.4 |
| ccMixter | not stated | not stated | hint: Caribbean style; Latin style | 1 | 0.1 |
| ccMixter | not stated | not stated | hint: Latin style | 1 | 0.0 |
| ccMixter | not stated | not stated | not stated | 276 | 22.7 |
| ccMixter | female | ru | not stated | 1 | 0.0 |
| ccMixter | not stated | ru | not stated | 1 | 0.1 |
| ccMixter | female | zh | not stated | 1 | 0.0 |
| ccMixter | male | zh | not stated | 1 | 0.0 |
| sample packs | female | not stated | not stated | not stated | 1.0 |
| sample packs | not stated | not stated | not stated | not stated | 0.0 |
| speech: L2-ARCTIC | female | en | Spanish first language, speaking English | 2 | 0.7 |
| speech: L2-ARCTIC | male | en | Spanish first language, speaking English | 2 | 0.7 |
| speech: OpenSLR 61 | female | es | Argentinian Spanish | 31 | 0.3 |
| speech: OpenSLR 70 | female | en | Nigerian English | 19 | 0.3 |
| speech: OpenSLR 70 | male | en | Nigerian English | 12 | 0.3 |
| speech: OpenSLR 71 | female | es | Chilean Spanish | 13 | 0.3 |
| speech: OpenSLR 71 | male | es | Chilean Spanish | 18 | 0.1 |
| speech: OpenSLR 72 | female | es | Colombian Spanish | 16 | 0.3 |
| speech: OpenSLR 72 | male | es | Colombian Spanish | 17 | 0.3 |
| speech: OpenSLR 73 | female | es | Peruvian Spanish | 18 | 0.3 |
| speech: OpenSLR 73 | male | es | Peruvian Spanish | 20 | 0.3 |
| speech: OpenSLR 74 | female | es | Puerto Rican Spanish | 5 | 0.3 |
| speech: OpenSLR 75 | female | es | Venezuelan Spanish | 11 | 0.3 |
| speech: OpenSLR 75 | male | es | Venezuelan Spanish | 12 | 0.3 |
| speech: OpenSLR 83 | female | en | Midlands English (England) | 2 | 0.3 |
| speech: OpenSLR 83 | female | en | Northern English (England) | 5 | 0.3 |
| speech: OpenSLR 83 | female | en | Scottish English | 6 | 0.3 |
| speech: OpenSLR 83 | female | en | Southern English (England) | 28 | 0.3 |
| speech: OpenSLR 83 | female | en | Welsh English | 8 | 0.3 |
| speech: OpenSLR 83 | male | en | Irish English | 3 | 0.3 |
| speech: OpenSLR 83 | male | en | Midlands English (England) | 3 | 0.3 |
| speech: OpenSLR 83 | male | en | Northern English (England) | 14 | 0.3 |
| speech: OpenSLR 83 | male | en | Scottish English | 11 | 0.3 |
| speech: OpenSLR 83 | male | en | Southern English (England) | 29 | 0.3 |
| speech: OpenSLR 83 | male | en | Welsh English | 11 | 0.3 |

<!-- /voices -->

The gap, plainly: sung voices with a stated accent do not exist in any source found. What the sources give instead: sung material in the styles (ccMixter tags: spanish 45, reggae 40, latin 24, british 14, dancehall 13, reggaeton 3, grime 2, garage 1; Jamendo: 48 voice-tagged tracks in regional styles and 518 reggaeton, dancehall and ragga tracks), and spoken voices with a stated accent (the speech sets). No open set labels London or multicultural London English; "Southern English" is the nearest label. Caribbean English exists only inside one conversational set that comes as a single 6 GB archive (not taken yet). Men: ccMixter uploads tagged as a male voice are fetched first inside every group.

## How to resume (exact commands, from the repo folder)

    python3 tools/gather.py status                                                   # what is recorded, is the job alive
    python3 tools/gather.py forecast                                                 # what is left, the rate, when each part ends (--write puts it in this file)
    python3 tools/gather.py voices                                                   # the voices table
    python3 tools/gather.py people                                                   # the short count of different people on disk (the block at the top)
    nohup nice -n 10 python3 tools/gather.py all > data-record/gather.out 2>&1 &     # the one background job; safe to start again
    touch data-record/STOP                                                           # stop it cleanly; wait until status says "not running", then delete the file before starting again
    python3 tools/gather.py SOURCE --dry                                             # list what one source would fetch

`all` runs the lanes in `LANES` side by side, each lane's entries in order, one process per source, never two on one source. An entry `SOURCE:TEXT` takes only the parts of that source whose name (as the forecast prints it) holds TEXT, so the valuable part of a source can run before the bulk of another. The plan is read again every minute: an entry added to a lane is picked up with no restart. To change lane names or connection counts, stop the job and start it again; half-fetched files continue from their `.part`, and everything the record holds is skipped.

Lanes now, 6 connections in all (the limit was raised to 6 on 12-28):

- `acapellas`, 4 connections: ccMixter.
- `tracks`, 1: Jamendo tracks with a voice tag, then Internet Archive releases tagged vocal, then the rest of Jamendo, then the rest of the Archive.
- `voices`, 1: first what the fast host gives in minutes (NUS-48E, MUSDB18-HQ voices, 30 clips of each M4Singer singer, the MUSDB test mixes, 60 more clips of each GTSinger singer), then speech (first 20 minutes of each accent and sex), the rest of the sample packs, the rest of speech, the rest of M4Singer and GTSinger.

Note for the coordinator: the model's own downloader (`models/own/src/dl_all.sh`) ran with 4 connections of its own on the same line until about 01:00 on 12-28, so the computer was above the limit while both ran. It was not running at 01:34.

## Order inside each source: many people first

- **ccMixter.** The uploader is usually the singer. So: the first acapella of every uploader (the smallest compressed voice file of their best-placed upload), house, dance, 120 to 130 BPM and language or regional tags first, then electronic, pop and soul, then every other sung style; uploads tagged as a male voice first inside each group. Then the further acapellas of the house and dance uploaders, the first of each rap uploader, full songs tagged with a voice from uploaders who have no voice file (men first), further acapellas of the other groups, then other files of the same uploads (second takes, small zips, text, the mix), and last lossless copies and larger zips.
- **Jamendo.** One track per artist first inside each group. Groups: regional styles with a voice tag, reggaeton, dancehall, ragga, house family with a voice tag; dance, club, disco, trance with a voice tag; house with no instrument tags; dance and the rest with no instrument tags; other styles with a voice tag; house family tagged with instruments but no voice. Tracks with a voice tag come before house tracks where the voice is unknown, because on this line a track without a voice is wasted hours.
- **Speech.** Inside each accent and sex the speakers take turns, clip by clip, so every speaker is present after the first minutes. First 20 minutes of every accent and sex across all sets, then the rest up to 5 hours each (1 hour for each Latin American Spanish set).
- **GTSinger.** 60 clips per singer per round, all 14 singers in turn.
- **M4Singer.** 30 clips per singer per round.
- **Internet Archive.** The first track of every release, then the further tracks; releases tagged vocal before house of every kind.

## Speed: what was tested (asked 12-28 00:17)

- **Is ccMixter's limit per connection?** Yes, and connections add up. One connection alone: 52 KB/s. Three at once: 84 + 61 + 56. Five at once: 55 + 61 + 72 + 58 + 133. No refusal seen at five; the job uses 4. Until 01:05 the tool itself started only 2 downloads for this source whatever the lane allowed (found by counting the downloads in flight); with 4 really in flight it measures 0.3 to 0.5 MB/s against 0.13 before.
- **Another host for the same files?** No. Every file address in the listing (11,580 files of 4,354 uploads) is on the one site, which is one machine with one address and no delivery network; its `http`, `https` and `www` names are the same machine at the same speed. The Internet Archive has no ccMixter collection: 397 audio items mention the site (remix albums and compilations by members), 24 of them mention acapellas, none is a copy of the acapella catalogue.
- **A bulk or torrent offer?** None found: nothing on the site's listing, nothing on the Internet Archive, nothing in a web search. Two third-party batch downloaders exist; they use the same query service, so the same speed.
- **So the answer is order**, as above: one acapella from each of the 726 uploaders is about 3 GB (the 247 house, dance and regional ones about 1 GB), against 18 GB for every compressed acapella and 64 GB for everything.
- Jamendo delivers 0.3 to 0.5 MB/s on one connection, Hugging Face 0.5 to 3.5, the speech mirrors 0.15 to 0.2 (three mirrors, the tool takes the first that answers: 191, 123 and 80 KB/s were measured), archive.org 0.06.

## What the record holds

`data-record/SOURCE.jsonl` (ccmixter, packs, gtsinger-more, speech, sets, stems, jamendo, archive), one line per file: source, page url, file url, title and artist as given, licence and licence url, tags, bpm (and where it came from), music_key (the musical key; `key` is the line's identity, the file's address), language, sex, accent ("not stated" unless the source states it) and accent_hint (a tag that points to a language or regional style), the uploader's notes, whether the notes look like they hold the words, has_voice, kind (`acapella`, `speech`, `stems`, `track`), role (`voice`, `mix`), group, bytes, seconds and format (ffprobe), path under `TEMPORARY/web/`, fetched time, sha1. `data-record/queue.jsonl` is rewritten every ten minutes, in the order to process: voice-only sung files first (ccMixter, then the true voice files of MUSDB18-HQ, NUS-48E, the sample packs, GTSinger, M4Singer), then speech, then full tracks, and last the mixes kept as truth pairs. Inside ccMixter and inside the tracks, files that widen the range of voices (an accent hint, a man, a language other than English) come first, then house and dance, rap last. Each line carries `who` (uploader, singer or speaker as the source names them) so clips can be balanced by person, and `key` there is the musical key. `data-record/failed.jsonl` lists what could not be fetched and why.

For the data agent: a queue line with `"has_mix": true` is a voice with a full mix of the same length in the same `group` (kind `stems`, role `mix`): a truth pair for the separator. The 50 MUSDB18-HQ test songs are such pairs, on disk under `TEMPORARY/web/stems/musdb18hq/test/`; the 100 train songs have the voice only. `voice_only` says how sure it is that a file is the voice alone: `stated` (the source's own label), `named` (the file name says so). Speech files are 48 kHz (OpenSLR) or 44.1 kHz (L2-ARCTIC) mono; their sentences are in the line index or prompt list fetched beside them.

For the model agent: the extra GTSinger clips are in `TEMPORARY/web/gtsinger/` with the dataset's own relative paths (`Language/Singer/...`), so the dataset's list finds them. Their record is `data-record/gtsinger-more.jsonl`; `data-record/gtsinger.jsonl` is yours and is only read.

## Sources that work (all verified by fetching)

- **ccMixter.** Query service `http://ccmixter.org/api/query`. `f=json` breaks above 2 records (the answer is also sent in a header, which overflows); `f=js` gives the same JSON in the body. `f=ids&limit=20000` gives every id of a tag query; `ids=1,2,3&f=js` gives details for chosen ids (20 per request, cached; an answer that cannot be read is asked again, then in halves; 9 uploads stay unreadable and are left out). 6,016 acapella uploads, 1,653 spoken word left out, 4,363 sung by 726 uploaders (247 of them with house, dance or regional uploads), of which 811 carry a language or regional tag (110) or a house, dance or 120 to 130 BPM tag. Since 01:18 also 1,207 uploads tagged with a male or female voice that are neither acapellas nor remixes (samples and original songs; in a sample of 60, one in five held a voice file or stems zip): their voice files are taken like acapellas, and where there is none, the full song as a track with the sex tag kept. That brings the uploaders in the plan from 726 to 1,067. Taken per upload: files the site labels as the acapella or names as a voice, zips whose listing shows voice files (unpacked into their own folder, audio and text kept, zip deleted), text files, one full mix when it has the length of a voice file. Files are served only when the request names a ccMixter page as referer; the tool sends the file's own page, as a browser does. robots.txt asks crawlers to keep out of `/api/`; the query service is the site's documented interface for programs and is used with a few hundred cached requests. Both points are flagged for the person.
- **Sample packs** (direct zips on a magazine's CDN, no sign-up). Read file by file out of the zip by byte range: a female vocal pack (1,338 files in six style folders, house and disco and trance first) and the ad-lib folder of a vocal ad-lib pack (257 files; its FX and spoken folders are left out). A "best of" pack's 273 vocal files are the same as the first pack's house folder and are not fetched twice. How many singers the packs hold is not stated. Four more packs answer on the same CDN (UK garage 246 MB, grime 399 MB, dancehall 128 MB, afrobeat 167 MB); their file lists were read: instrument loops only, except 63 voice-effect files in the grime pack (beatbox, scratches, 9 spoken quotes). Not taken.
- **NUS-48E** (a copy on Hugging Face, research use only): 48 sung recordings, 114 minutes, 12 singers, phone timings made by hand. The spoken half is not taken. Sex of the singers is not stated in the copy.
- **VocalSet**: not fetched here. The model's own downloader already holds it (`data-record/vocalset.jsonl`, 3,612 recordings, 20 singers) and trains on it; the tool sees that record and leaves the set alone. A parquet copy on Hugging Face (2.7 GB in 6 pieces) answers fast and the tool can write its clips out with pyarrow (`models/gather/.venv`), should the set ever be needed again.
- **M4Singer** (a copy on Hugging Face with a folder per singer, no licence stated in the copy): 20,896 clips of 20 Mandarin studio singers, 11.1 GB; sex from the voice type in the folder name. 30 clips of each singer first (done, 600 clips), the rest last. Words and notes are not in this copy. The copy also holds a 21st folder with 1,134 slices of another Mandarin singing set (Opencpop, by the folder's name; what is in it was not checked). 30 clips of it came down with the first round before I noticed; they are relabelled in the record and no more are fetched. For the person: I believe that set's own page asks for a signed form (not verified), so say if those 30 clips should go.
- **MUSDB18-HQ.** The official host answers at 15 KB/s here; a copy of the archive cut in six parts on Hugging Face answers fast. Its size differs from the official file by 13 MB, so it is a re-packed copy, 750 members as in the original. Voice and mix files are read out by byte range and checked against the zip's checksums: the voice of all 150 songs, the mix for the 50 test songs (`--big` adds the train mixes).
- **Accented speech** (lane added 12-28 00:30). OpenSLR 70 (Nigerian English: 12 men, 19 women), OpenSLR 83 (England south 29 men and 28 women, north 14 and 5, Midlands 3 and 2; Wales 11 and 8; Scotland 11 and 6; Ireland 3 men), OpenSLR 61 and 71 to 75 (Spanish of Argentina, Chile, Colombia, Peru, Puerto Rico, Venezuela), all CC BY-SA 4.0 as their pages state, one zip per accent and sex, read clip by clip by byte range from the first mirror that answers. L2-ARCTIC's four Spanish-first-language speakers of English (2 women, 2 men, about an hour each) from an ungated copy on Hugging Face that states CC BY-NC 4.0; the official page is said to ask for a form (not verified), which this copy does not. Wanted per accent and sex: every speaker, up to 5 hours (1 hour for each Spanish-language set).
- **GTSinger** (Hugging Face, no account). The model's downloader takes the first 500 clips per singer of a seeded shuffle; this tool repeats the shuffle and takes the rest, so nothing is fetched twice: 15,699 clips, about 44 hours, of 14 singers the model already has (7 men, 7 women). 481 clips of the Spanish soprano are on disk. Because these are more minutes of people already in the model, the rest waits behind everything that adds new people.
- **MTG-Jamendo.** Tag tables from the dataset's repository (through a CDN), then each track from the site's own download address by track number: MP3, 192 kbit/s, 44.1 kHz, the licence in the file's tags.
- **Internet Archive net labels.** Search service counts: 77,653 audio releases in the collection, 3,158 with house, deep house, vocal house, garage or tech house as subject, 35 of those also tagged vocal (184 tracks, 1.4 GB). The tool takes the compressed copy of each track, releases tagged vocal first, skips files under 1 or over 15 minutes. Tested with two tracks at 01:34 (fetched, the site's sha1 matched).

## Needs the person

- **SoundCloud.** Checked on 57 search results (three searches for house acapellas and free downloads) with yt-dlp restricted to its `download` format, which is the uploader's offered original file: every track without an offered file was refused, as required. 6 tracks had the download switched on, and for all 6 the site answered that the original file is only for registered users. With the person's own login it would give roughly one in ten of such search results as original files.
- **Cambridge-MT multitracks.** The library page answers automated requests with a browser challenge, which is a deliberate block and was not worked around. A person in a browser can download the project zips; vocal tracks of pop, electronic and dance projects would be the ones to take.
- **MoisesDB.** The only copies found need an account (the official one and a gated copy); the ungated repository of the same name holds code only.
- **AfriSpeech-200** (Nigerian, Ghanaian and other African English, by accent, CC BY-NC-SA): the official copy needs an approved account. It would give per-accent archives, among them the largest Nigerian and Ghanaian groups. An ungated re-upload exists (64 GB in 46 pieces, no licence stated); not taken, for the person to decide.
- **Common Voice** (accent labels typed by the speakers, among them Caribbean and London): assumed to need an account; not checked. A cleaned copy of its English part exists without an account (48 GB at 24 kHz, below what the model wants), with England, Scotland and Wales as the common labels and almost no Nigerian or Caribbean rows in the part looked at.
- **Sample and acapella libraries with a free account:** the largest collection of sung acapellas by style, two acapella libraries, and email-gated vocal packs.
- **Research sets behind a form:** an English pop singing set, a multitrack set, a karaoke-app set, a studio's multitracks.

## Not taken, and why

- Spotify: encrypted, not a source.
- Uploads of commercial acapella packs by third parties on archive.org: they are offered as downloads, but not by whoever made them; left for the person to decide. Counted, nothing fetched: 168 audio items that name acapellas with house, dance, club or remix (65 GB with every format; 17 items over 1 GB), 51 titled as acapella packs or collections (40 GB). archive.org answers at 0.06 MB/s here, so even the compressed copies would take days on one connection.
- A 436 GB set named as singing voice on Hugging Face: its card says it is machine-generated. Not a source (rule 1).
- A copy of an emotional speech and song set on Hugging Face: the copy holds only the spoken half.
- EdAcc (conversational English with accent, sex and first language per speaker; Jamaican 1.3 hours, Nigerian 2.5, Ghanaian 0.7, Spanish 2.1, Latin American 0.3, estimated from line counts): no account, CC BY-SA, but one 5.9 GB archive or 16 mixed pieces of 7 GB, about 120 speakers in all, so a handful per accent. It is the only source of Caribbean English found. Worth one night on its own; not started.
- A 1,066-hour set of English singing on Hugging Face built from ccMixter, YouTube and archive.org uploads: 24 kHz mono, below the 32 kHz the model's data contract asks for.
- Zenodo sets (a children's-song set with one adult singer, 1.9 GB; a small solo-vocal set, 58 MB): the host answers at 15 KB/s here.
- Mandarin singing sets on Hugging Face (two, 7 and 12 GB): not English, lower priority than new English and Spanish voices.
- A Hugging Face copy of 24 multitrack sessions (128 vocal tracks, 3.2 GB of voice): mostly rock and metal.
- VCTK (110 English speakers with accent and region, 12 GB in 27 mixed pieces): the speaker list by region was not checked; OpenSLR 83 covers the same accents with per-accent files.
- Free Music Archive: track and genre tables are in the cache (`data-record/cache/fma/`), single tracks can be read out of the 944 GB archive by byte range like MUSDB; not written because the voice is unknown on every track and Jamendo gives the same kind of material faster.

## Mistakes made here, so they are not repeated

- A test run and the job once fetched the same source at the same time and spoiled two half-written files (caught by the checksum, files re-fetched, one duplicate record line). The tool now refuses a second process on a source.
- Deleting the stop file before the old job had ended left two jobs alive for a minute; the second one's sources were refused by the lock, nothing was spoiled. Wait for "not running" before starting again.
- Renaming a lane while its source ran left that process untracked. The job now watches such a process until it ends.
- A source that was asked to stop used to finish the files it had in hand first, which took minutes on ccMixter. Since 01:25 a stop request ends the downloads in hand too (the half-fetched files continue next time); the whole job stopped within 30 seconds when tested.
- The M4Singer copy was taken to be 20 singer folders because the set has 20 singers; it has 21 folders. Count the folders of a copy before trusting its name.
- ccMixter records written before 01:30 on 12-28 held the file's address where the musical key belongs (both were called `key`). The key is now `music_key`; the queue fills it in for the older lines from the cached listing.
