# Scout: what exists now that we have not tried

Running notes of the `[scout]` route, started 2026-12-28 07:35. The question: which open models or tools, released or updated in 2025 and 2026, could give a described voice singing or chanting given words on a beat, and sound like a person. Everything below was read on project pages, model cards and the hub's own file listings on 12-28. Scores quoted from a model's own paper or card are marked as theirs: none of them is a rating by our listener.

## Shortlist

| # | Model | What it does | What can be steered | Size to download | Runs on this computer | Evidence it sounds like a person | Licence | State here |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **YingMusic-Singer-Plus** (ASLP-lab, 2026-03, updated 04) | Sings given words on the melody of a guide recording, in the voice of a short recording. No phoneme timings or note labels needed | Words (English, Mandarin); notes and rhythm through the guide, which can be a tone made from our score or any sung take; voice by a 5 to 12 s recording with its words; seed, steps, guidance | 2.9 GB (inference weights only; the repo holds 13 GB with training files and a separator we do not need) | Being tried: PyTorch, 727 M weights, 44.1 kHz stereo out | Authors' paper only: better melody and lyric scores than Vevo2. No independent listening found | CC-BY-4.0 (its sound decoder is Stability's, community licence) | **installed and tried**, see Results |
| 2 | **Vevo2** (Amphion, 2025-09, weights updated 2026-03) | One model for speech and singing: words to singing on a melody taken from humming, an instrument or a sung take; changing words inside a sung take; changing the singer; changing singing style | Words; melody by any audio (a piano or tone render of our score); the voice by one recording and the singing style by another; trained on 7,000 hours of singing and 101,000 of speech | 4.2 GB of its 11 GB (the rest is training state), plus a 1.4 GB speech recogniser it uses for features | Being tried: PyTorch; 24 kHz out | Authors' demo page. No independent listening found | CC-BY-NC-ND | half downloaded, then stopped: see Results |
| 3 | **ACE-Step 1.5 XL MIDI Singing V3.2** (LAION, 2026-12-26) | A dry solo vocal from MIDI notes, words and a written description of the voice, optionally copying a 3 to 15 s singer. Fine-tuned from the song model we ended, on 37,000 clean studio vocals | Notes (MIDI), words, voice by description or by recording, six languages | 10.8 GB plus the 4 B base model's other parts | Not sensibly: a 4.2 B network that wants 16 GB in ordinary precision; made on and for NVIDIA cards | The card's own numbers are frank: words wrong 46% of the time by a recogniser, 60% of pitch within half a semitone, 7.9 of 10 by its own blind listening. That is below DiffSinger on words and notes | Apache-2.0 | not installed. Worth an hour on a rented NVIDIA machine, because it is the only open model that takes notes, words and a voice description together |
| 4 | **OmniVoice** (Xiaomi / k2-fsa, 2026-03, updated 11) and its fine-tune **omnivoice-singing** | Speech in a voice written as a few attributes, or copied from 3 to 10 s. The fine-tune adds `[singing]` and emotion tags (no melody control) | Voice by description including accent ("female, low pitch, british accent"); exact length in seconds, which is what a chant on a beat needs; speed; English sounds can be written as phonemes | 3.3 GB each | Yes, the project documents Apple chips | Widely used (1,850 likes on the hub). Singing fine-tune: 8 hours of data, its author's ear only | code Apache-2.0, weights CC-BY-NC | handed to `[chant]`; the singing fine-tune was not fetched (no further large downloads after 09:30) |
| 5 | **YingMusic-SVC** (2025-11) and **SoulX-Singer-SVC** (2026-03) | Keep a sung performance, change the singer. The first is Seed-VC trained further for singing; the second needs no words or notes | Voice by a short recording; pitch shift | 0.73 GB; 2.8 GB | Likely: both sit on code we already run | Authors' papers only. YingMusic-SVC names high-frequency detail as its target, which is where our static is | MIT code with CC-BY-NC weights; Apache-2.0 | handed to `[revoice]` |
| 6 | **MOSS-TTS family** (2026-02 to 06) and **IndexTTS-2.5** (2026-08) | Speech with a set length. MOSS-VoiceGenerator makes a voice from a description; MOSS-TTS takes an exact token count and pauses in seconds; IndexTTS-2.5 copies a voice and sets emotion apart from it | Length, pauses, emotion, pronunciation by phonemes; voice by description (MOSS) or by recording | 4.2 GB and 6.1 GB; 4.5 GB | Yes: both have Apple (MLX) builds | Popular, no singing | Apache-2.0; bilibili licence (non-commercial without permission) | handed to `[chant]` |

## Looked at and set aside

| Model | Why not now |
| --- | --- |
| Higgs TTS 3 (Boson, 2026-06, 9.3 GB) | Has a singing style tag and 21 emotion tags, but is served only through NVIDIA server software. Research licence. A candidate for a rented machine |
| Fish Audio S2 Pro (2026-03, 11 GB) | Free-form inline tags including `[singing]` and `[with strong accent]`. Too large beside our other jobs; research licence; only community Apple builds |
| Neume Singer Flash (2026-12-14, 6.2 GB) | Notes, words and an 8 to 12 s voice recording in; 44.1 kHz out. Its own card says words can blur, consonants can be missed and octaves can shift, and its voice model is at an early training step. Non-commercial. Next to try if the first two fail |
| mame-singer (2026-10, 50 MB) | Japanese only |
| YuE2 (2026-09) and LeVo 2 / SongGeneration v2 (2026-03) | Whole songs. YuE2 writes and accepts a score but outputs a full mix and needs a 24 GB NVIDIA card. LeVo 2 can give the vocal as its own track but takes no notes and needs 22 to 28 GB |
| Mureka-Synth (paper 2026-12-01), VocalRender (paper 2026-07), R2Sing (paper 2026-12-07) | Mureka-Synth reports the best listening scores of any singing model (4.1 against SoulX-Singer's 3.5, by its authors) and takes notes or a pitch curve plus a voice recording: no weights released, demos only. VocalRender: paper only. R2Sing (a speaking voice made to sing, through a song model): code only |
| RIFT-SVC V4 (2026-09, 1.5 GB) | A singer changer that must be trained on each target voice first |
| Synthesizer V Studio 2 Pro (Dreamtonics) | The commercial standard for note-by-note singing, with English voices including a rap voice. Paid, and voices are tied to an account: **held for the listener** |
| LAION Humaneness-Singing-Voice 0.1 (2026-11, 8.3 GB) | Not a singer: a model that scores how human a sung voice sounds. A possible replacement for our own judge, which could not rank neural takes. Not tried |

## Results

Everything here was made on 12-28 between 09:15 and 10:15. Measures are measures: the listener's rating is the only verdict, and at the time of writing he has not rated this group.

### What changed during the morning

At 09:30 the listener's ratings of the other three routes came in (nothing new passed; every voice that comes from a speech model was heard as generated), and he said he would rather settle on what already works, the DiffSinger voices and their re-recording into real singers. So this route did two things: first **more singers for DiffSinger**, then **one anchor test** of the new singing model that was already downloaded, in the voices of the two real singers whose re-recorded takes he rated 5. No further large model was fetched.

### More DiffSinger voices that sing English

Found through the public code host's search, the fan wiki's lists and the makers' own pages. All are free downloads with no account. Sizes are the download.

| Voice | Who sings | Range (maker's, unless measured) | Languages | Where | Size | Terms, in short | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **TRITON** DS v106 | a native English man, about an hour of singing; by the maker of tiger and canary. Colours gale, deluge, tempest, flurry | A#2 to G4 measured here (best D3 to D#4) | English first; others by transfer | github.com/spicytigermeat/triton_diffsinger (v106) | 543 MB | as tiger: free to use, a paid licence for commercial release, nothing harmful | **installed** as `triton` |
| **Apollo** DS 1.0 | a Brazilian baritone (KAISKE, Team BRAPA). Colours normal, legacy, soft, hard, bass, whisper | A2 to F4; A#2 to D#4 measured here (best C3 to A3) | Portuguese first, Japanese and English recorded; five more by transfer | sites.google.com/view/cabaretike/downloads/apollo-diffsinger (public Drive files) | 287 MB with breath, voicing and tension; 216 MB without | commercial use needs the maker's permission; no AI training; explicit lyrics allowed; no political or religious content | **installed** as `apollo` (the 287 MB one) |
| **Nishiren Gard** v2.1 Legacy | a contralto who recorded in English and Japanese. Colours Standard, Sweet, Soft, Power, Emotional, Screamo, 2P | G3 to D5; G#2 to G4 measured here (best A#3 to D#4, so the grid hook sits at its top) | English, Japanese; eleven more by transfer | github.com/Gardanana/Nishiren-AI-Diffsinger (v2.1, the Legacy zip: the main one needs a newer duration model) | 596 MB | name the voice when publishing; commercial use by approval; permission needed for sexual or violent content; **must not be used as the input of a voice changer** | **installed** as `nishiren` |
| LIEE Immortal Idol MM2.8 | a Filipino singer, husky alto with a masculine low end, about 97 hours recorded | C3 to G5 | English, Tagalog, Spanish, Japanese, Korean, Chinese and more | github.com/julieraptor/DIFFSINGER-LIEE-Immortal-Idol | 581 MB | own terms document, a PDF beside the voice; not read in full | **installed** as `liee` (643 MB) after the list was logged. Its English sounds have other names (v is written w, t is t0), which `tools/neural.py` now reads from the voice's own dictionary |
| SPORE v0.1.1 | androgynous, mellow alto | F#3 to G4 | English only | github.com/knoxstation/SPORE | 300 MB | non-commercial, no derivatives | not fetched |
| Hoshino Hanami LoveSong AI beta 2 | pop soprano, 2 hours of English; colours normal, power, soft; by the maker of leona | soprano | English, Japanese | github.com/lottev1991/LotteV-Voicebank-Update-Repo (v0.0.2b) | 511 MB | maker's multi-licence | not fetched |
| KYANN, JoNah, Felix | French singers (KYANN is a man, 7 colours) | not stated | French first; English by transfer | utaufrance.com/voicebank-diffsinger | not stated | no commercial use without permission, no AI training | not fetched: English would carry a French accent |

Not found: any free voice recorded by a British singer, or by a native Spanish speaker singing English (a Spanish phoneme project exists at github.com/nJokisLabs, with no voice yet), and none presented as soul or R&B. RUBY, a well-regarded English woman, is private. Much of this scene shares voices through Discord, which needs an account: held for the listener.

What the three installed voices measured, on the grid hook (`scores/grid.txt`, a man's octave for the men) and on the listener's sentence at 128 BPM. `steer.py check` for words, timing and notes; `ear.py check` for the 0 to 100 score. For comparison, on the same measures the hooks he rated 4 score 87 (azure) and 100 (tiger).

| Voice and colour | Line | Words heard | Vowels against the beat | Notes off, typically | ear.py | On the page |
| --- | --- | --- | --- | --- | --- | --- |
| triton/tempest | hook | 100% | +4 ms, spread 12 | 13 cents | 100 | yes |
| triton/tempest | sentence (B2 to E3) | 100% | +1 ms, spread 11 | 13 cents | 94 (hard note starts, slightly buzzy) | yes |
| triton/tempest | sentence (D3 to G3) | 100% | +2 ms, spread 16 | 9 cents | 93 (loudness lurches inside held notes) | no |
| triton/gale, deluge, flurry | hook | 90%, 100%, 90% | gale early and loose (spread 49); deluge and flurry: under 8 of 11 vowel starts clear | 32, 12, 19 cents | deluge 95 | no: use tempest |
| apollo/hard, pitch lent by tiger | sentence (B2 to E3) | 100% | +1 ms, spread 15 | 8 cents | 100 | yes |
| apollo/hard, pitch lent by tiger | hook | 100% | -11 ms, spread 31 | 11 cents | 93 (colour flag near 5.7 kHz) | no |
| apollo/bass, pitch lent by canary | hook, sentence | 100%, 100% | -1 ms spread 26; +18 ms spread 31 | 7, 13 cents | 93, 97 | no |
| apollo, plain notes (no pitch model) | hook, sentence | 100%, 100% | +5 ms, +25 ms | 2 cents | 86, 89: **machine pitch** (steadier than any real voice), vibrato too slow | no |
| nishiren/Power | hook | 100% | -7 ms, spread 15 | 6 cents | 86 (same flags as azure's hook) | yes |
| nishiren/Power | sentence | 89% ("pretty" for "booty") | -3 ms, spread 11 | 28 cents | 68: loudness lurches, crackle | no |
| nishiren/Standard | hook, sentence | 100%, 100% | -6 ms, -2 ms | 6, 10 cents | 75, 67: hard edges, lurching | no |
| liee | hook in the man's octave, in the woman's | 100%, 100% | +1 ms spread 10; -7 ms spread 19 | 11, 15 cents | 85, 71 (dull, no ring; fizzy up high) | no: the page holds six |
| liee | sentence low (B2 to E3), high (E4 to G4) | 100%, 100% | -7 ms spread 10; -8 ms spread 15 | 6, 21 cents | 73, 72 (dull, hard note starts) | no |

Notes for whoever uses them:

- **Apollo ships no pitch model.** With plain notes it measured as machine pitch, the fault the listener calls robotic. `tools/neural.py` now lends such a voice the pitch movement of another (`LEND`, tiger for apollo; `pitch=canary` on the command line picks another lender). So apollo is a new tone with a borrowed way of moving, not a new way of singing.
- **Triton has its own pitch and duration models**, so its phrasing is its own. Colour tempest is the dependable one.
- **Nishiren** is steady on held, sung lines and choppy on the fast sentence. Its terms rule it out as the performer of the re-recording chain.
- **Liee** understands every word and keeps time, but measures dull (little energy around 3 kHz) in both octaves; it measured best low, where the maker calls the voice husky. Not yet heard by the listener.
- None of the three is chosen automatically (`PREFER` in neural.py is unchanged): they sing when a score or a command names them, until the listener has rated them.
- A 10 s line takes about 5 s to sing with any of them.

### YingMusic-Singer-Plus: installed and tried

- **Where:** `models/ying/` (4.1 GB: weights 2.7 GB in `ckpt/`, environment 1.1 GB in `venv/`, the project's code in `src/`). Our runner and guide maker are in `models/scout/` (`ying_run.py`, `guide.py`, job lists, takes in `out/ying/`). Remove both folders to remove it.
- **What it needs:** the words as text, a guide recording that carries the melody and rhythm, and 8 to 12 s of the target voice with its words. No note labels, no phoneme timings.
- **Speed:** on the processor, 25 to 45 s for a 10 s take (4 threads). On the graphics chip, 13 s for the same take after 13 s of loading, and it measured the same (words 100%, +2 ms spread 20, 29 cents, ear.py 98). Kept loaded it would sing a four-bar line in about its own length.
- **Steering, as tested:**
  - Words: 100% heard on every take checked (12 takes, two sentences).
  - Rhythm: each phrase is given a start time; inside the phrase it follows the guide. Guided by a sung take, vowels open +5 to +11 ms from the beat (spread 20 to 25). Guided by a plain hum of the written notes, +24 to +29 ms late (spread 10 to 25): a steady lateness that could be taken out by moving the take.
  - Notes: 24 to 37 cents off typically. In the real woman's voice it sat about a third of a semitone sharp on nearly every note, with either guide and both seeds; in the man's voice the errors went both ways. Short passing notes (half a beat) are often merged into their neighbour.
  - **The guide matters.** Its melody reader heard my first guide tone (bright and buzzy) an octave or a fourth off, and the take followed the wrong notes. A hummed "oo" with a little vibrato and breath, a sine, or any sung take is read steadily. `guide.py` now makes the "oo" by default.
  - Voice: follows the reference recording. Real singers' sung recordings were used for the takes on the page (the same `cast/vs-f1` and `cast/vs-m1` clips as the takes he rated 5).
- **Anchor test, on the page:** the grid hook in the voices of f1 and m1, guided by the DiffSinger performance.

| Take | Words | Vowels against the beat | Notes off, typically | ear.py |
| --- | --- | --- | --- | --- |
| Ying as m1 (page) | 100% | +8 ms, spread 20 | 26 cents | 100 |
| His 5: DiffSinger re-recorded as m1 | 100% | -7 ms, spread 28 | 16 cents | 95 |
| Ying as f1 (page) | 100% | +7 ms, spread 25 | 37 cents, sharp | 96 |
| His 5: DiffSinger re-recorded as f1 | 100% | +1 ms, spread 14 | 8 cents | 94 |
| Ying as m1, his sentence, from a hum of the written notes | 100% | +29 ms, spread 25 | 28 cents | not run |
| Ying as f1, his sentence, from a hum of the written notes | 100% | +24 ms, spread 13 | 29 cents | not run |

- **Earlier takes with invented voices** (the readers made by the speech model) were not put up, after his ratings showed every such voice is heard as generated.
- **What it is good for, if he rates it 4 or more:** it sings straight from words, a hum of the notes and a real singer's clip, with no DiffSinger and no voice changer in the chain, so the static of the changer and the single performer both drop out. What it does worse than the chain by measure: tuning.

### Vevo2: stopped half way

`models/vevo2/` (3.2 GB: 2.2 GB of weights, 1.0 GB environment). Present: both tokenisers, two of three vocoder files and the acoustic model (1.45 GB). Missing: the language model that turns words into singing (about 2 GB), one vocoder file and the 1.4 GB speech recogniser. The line fell to 40 kB/s for an hour, and the download was stopped at 09:30 when the brief changed. The runner is written (`models/scout/vevo_run.py`) and the code imports; nothing was sung. Remove the folder to remove it, or finish the download with `models/scout/fetch.sh` (about 4 GB more).

### What is installed where

| What | Folder | Size | Remove by |
| --- | --- | --- | --- |
| YingMusic-Singer-Plus | `models/ying/` | 4.1 GB | deleting the folder |
| Vevo2, incomplete | `models/vevo2/` | 3.2 GB | deleting the folder |
| Runners, guides, reference clips, takes | `models/scout/` | 0.1 GB | deleting the folder |
| DiffSinger voices triton, apollo, nishiren, liee | `models/svs/voices/NAME/` | 567, 315, 678, 643 MB | deleting the voice's folder (and its entry in `ACCENT` and `LEND` in tools/neural.py) |
| Their archives | `models/svs/dl/triton.zip`, `apollo-tension.zip`, `nishiren.zip`, `liee.zip` | 543, 287, 596, 581 MB | deleting the files |

Total fetched by this route: about 10 GB, under the 12 GB allowed.

### Worth a rented machine

1. **LAION's MIDI-singing fine-tune of ACE-Step 1.5 XL** (row 3 above): the only open model that takes notes, words and a written voice description together. Its own card admits wrong words nearly half the time, so expect to throw takes away.
2. **Higgs TTS 3** and **Fish Audio S2 Pro** only if spoken hooks come back into play: after today's ratings of speech-model voices they are not the priority.
