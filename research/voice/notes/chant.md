# Chant: a spoken hook on the beat and on the key, from a described voice

Route B of 2026-12-28. Tool: `tools/chant.py`. State: **a guide vocal only.** The listener rated its takes 1 to 3 of 5; nothing here may stay in a finished track.

## What it does

Words, a described voice and a song go in; a spoken hook comes out, placed in the song's first drop as the lead.

    python3 tools/chant.py hook NAME "male, low pitch, british accent" "my booty shake from the left to the right" --song house

1. **Readings.** A speech model says the line several ways. The line is said three times in one breath and the middle statement is kept (`rep=3`): it has no sentence start and no falling end. Readings are kept in `cast/_chant/NAME/`, so every later run takes seconds (19 s from kept readings to a mix; 2 to 4 minutes the first time, most of it the aligner finding the middle statement).
2. **Choice.** Each reading is scored on how little handling it needs (vowel stretch, pauses) and how chant-like it is: pitch range across its vowels, whether the last syllable falls, how much louder the stressed vowels are.
3. **On the beat.** The aligner (`tools/align.py`) finds every sound. Stressed syllables are pinned to 16ths of the song's own grid (swing and groove included); weak syllables keep the reading's spacing between them. Pauses are cut or opened only where the recording is at least 30 dB under its neighbours, vowels stretch at most 1.3 times, consonants are not touched.
4. **On the key.** Each syllable goes to the nearest of the key's first note and fifth (A and E in A minor: at most about 3.5 semitones), and the dial (0.9) keeps a third of the speech movement around the note.
5. **In the song.** `tools/booth.py` chain `lead`, then `tools/steer.py place ... --short --level -9`.

## What the listener said (his ears outrank everything below)

| Take | Rating | His words |
| --- | --- | --- |
| First take, every syllable pinned, no music | 2 | "hella choppy wtf" |
| UK man alone, stressed syllables pinned, pitch as spoken | 3 | "sounds like the ai generated tiktok voice, not sang, just spoken" |
| UK man in the house beat, pitch as spoken | 2 | "seems like key mismatch" |
| Latina woman in the house beat, pitch as spoken | 2 | "seems like key mismatch" |
| Gang chant, three described voices | 1 | "wtf am i listenign to this sounds like ass" |

Three takes of the last round (on key, flatter delivery, a second speech model) were on the page unrated when this was written.

## Measures (measures, not verdicts)

**Key.** Share of voiced moments within 30 cents of a note of A minor; chance is 35%.

| Dial | Share | Middle distance from the hook's notes | Movement inside a syllable |
| --- | --- | --- | --- |
| 0 (as spoken) | 28% | 161 cents | 1.8 semitones |
| 0.7 | 57% | 25 | 1.1 |
| 0.85 | 72% | 15 | 0.7 |
| 0.9 (three final takes) | 77%, 81%, 84% | 10 to 12 | 0.4 to 0.6 |
| 1 | 93% | 4 | 0.2 |

**Delivery.** The reading he called a TikTok voice spanned 17.4 semitones and its last syllable sat 8.6 under the line: a read sentence. The first model's single-statement readings spanned 9.7 to 17.4 semitones with ends down to -8.6. With three statements in one breath and a direction (`bored`, `shout`, `chant`), its eight usable readings span 3.8 to 12.3 semitones (the middle one about 6) and end between -2.2 and +4.1. The three final takes: range 3.0, 5.3, 3.9; end +0.0, -0.6, -2.2; stressed vowels +5.5, +1.4, +1.9 dB over weak ones. These numbers say the melody of a read sentence is gone. They do not say it sounds like a person performing; only he can.

**Accent** (`chant.py accent`, a test sentence, 4 takes per voice, cues measured in the sound: how far the third resonance dips for an r after a vowel, the silence inside the t of "water", the vowel of "can't" and "last").

| Voice asked for | r after vowels (American 0.65 to 0.8, none 0.9+) | t of water (ms) | a of can't (Hz; American 1000+, southern England 500) |
| --- | --- | --- | --- |
| Qwen3-TTS VoiceDesign, American | 0.71 | 0 | 1056 |
| same, standard southern British | 0.83 | 4 | 972 |
| same, South London, Multicultural London English | 0.79 | 21 ± 36 | 769 ± 227 |
| same, Colombian woman, strong Spanish accent | 0.72 | 0 | 1187 |
| same, Lagos man, strong Nigerian accent | 0.75 | 0 | 1196 |
| OmniVoice, american accent | 0.73 | 0 | 1093 |
| OmniVoice, british accent | 0.91 | 80 | 434 |
| OmniVoice, indian accent | 0.91 | 19 | 528 |
| OmniVoice, portuguese accent (woman) | 0.77 | 0 | 1057 |

So the first model answers every accent with American sounds (a London description moves it part of the way on some takes), and the "UK man" he heard was not one by these cues. OmniVoice's `british accent` moves all three cues on 4 of 4 takes. OmniVoice has a fixed list: american, british, australian, canadian, indian, chinese, korean, japanese, portuguese, russian. No Spanish, no Nigerian, no London. Its Portuguese-accent woman says "ee" for the i of "this, is, it" (1.09 against 0.9), the one Romance-language cue that showed. Cues that did not separate anything and are not to be trusted: the sudden-start cue for d-for-th, and the voicing of z. A recogniser's phone odds were useless for this (the same -9 to -10 for every accent).

**Timing.** Stressed vowels after a stop or a hiss, by a loudness ruler (250 to 2500 Hz band within 6 dB of the syllable's peak; against the aligner on 180 spoken syllables it sits +2 ms, spread 10 to 20): 8 of 8 within 15 ms on two final takes, 0 of 8 on the British man (mean miss 22 ms, worst 35) where the aligner run again says 13 of 16. The rulers disagree on his deep voice (about 80 to 90 Hz) and nothing here settles which is right. After l and r the loudness ruler is not usable (it hears the l or r).

**Words.** Speech-to-text hears every word of every statement on all final takes.

**The dial's cost** (against the clip as spoken; a real spoken recording through the same path as control): overlap-add leaves consonants as they were and lowers jitter as the dial rises (3.0% to 1.3%); at 0.5 and above its "click" figure rises 4 to 6 dB, traced to a run of pulses 11 ms apart at a phrase end, 33 to 51 dB down: most likely creak made regular (not confirmed by ear). The sound generator (pc-nsf-hifigan) has no such rise but softens consonant starts by 5 to 11 dB on the described voices. On the real recording (a British man reading, 12 s) overlap-add stayed within 2.6 dB of the original on every measure at every setting; the sound generator kept consonant starts within 1 dB there but lowered the click figure by 10 dB (22.5 to 12.8), the same softening of sharp sounds. All words were heard on both. Whether either "sounds processed" was never rated: the dial take was not rated before the page was cleared.

## What failed, and why

- **The route's premise.** A speech model's voice, however well placed, is heard as a narrator the moment it carries a hook. Every speech-model voice he has rated on any route got 1 to 3; real singers and the re-voiced neural singer get 4 and 5.
- **Pitch as spoken in a track**: "key mismatch". Speech has pitch; off the song's notes it clashes with the bass.
- **Pinning every syllable**: vowels needed 1.5 to 2 times stretch; rated "hella choppy". Only stresses are pinned now.
- **Gang chant**: three unrelated speech voices in unison, rated 1. Ended.
- **Accents from a description** with the first model: not there by measure (above).
- **`tools/steer.py check` on speech**: its ruler read vowels up to 134 ms late where the loudness outline showed them on the grid. `chant.py check` uses its own ruler; `hook` leaves steer's timing lines out.
- **`tools/ear.py check` on speech**: refuses ("no singing found"), so defects are read against the untouched clip instead.
- **A pause opened inside an f** left a tick (a 33 dB spike): pauses now move only at true silences.
- **OmniVoice's exact length**: 7.0 s asked gave 6.3 to 7.2 s. It has no free-text style, so the only handles on delivery are the text, repetition and its attributes; exclamation marks and line breaks in the text broke one batch (wrong voice, words lost).
- **A two-note rule that followed the middle of the voice** moved some syllables 6 semitones; replaced by nearest-note per syllable.

## What it is good for

- A **guide vocal** for a chanted line: in time, on the song's notes, every word understood, in seconds. It shows where a hook sits before a singer replaces it.
- A **source of described voices with a measured British (or Indian) accent**, by OmniVoice, as a recording for the re-voicing route to turn a sung take into. Not tried here.
- `chant.py accent`: a way to test whether any speech model's accent claim is real before anyone listens.

It is not a singing voice and not a finished vocal.

## Exact commands of the final takes

    python3 tools/chant.py omni omni_uk "male, moderate pitch, young adult, british accent" "my booty shake from the left to the right" n=3 rep=3 seed=2
    python3 tools/chant.py hook omni_uk "male, low pitch, british accent" "my booty shake from the left to the right" --song house          # reading omni-201x3, notes E2 A2
    python3 tools/chant.py read ukman "A Black British man in his late twenties from South London with a deep chesty voice and a strong Multicultural London English accent, like a grime MC" "my booty shake from the left to the right" styles=bored,shout,chant n=3 rep=3 seed=3
    python3 tools/chant.py make ukman "my booty shake from the left to the right" --song house --reading bored-301x3 --notes key --dial 0.9 --repeat 4 --chain lead --out chant_uk_flat
    python3 tools/chant.py omni omni_pt "female, young adult, portuguese accent" "my booty shake from the left to the right" n=5 rep=3 seed=1
    python3 tools/chant.py make omni_pt "my booty shake from the left to the right" --song house --notes key --dial 0.9 --repeat 4 --chain lead --out chant_omni_pt     # reading omni-100x3, notes A3 E3
    .venv/bin/python tools/steer.py place songs/chant_uk_flat.txt starters/house.song --write chant_uk_flat_house --short --level -9
    python3 tools/chant.py check chant_omni_uk ; python3 tools/chant.py accent acc_us acc_uk acc_mle acc_es acc_ng acc_o_us acc_o_uk acc_o_in acc_o_pt

OmniVoice lives in `models/omnivoice/` (its own environment, `uv pip install omnivoice`; weights 3.1 GB from huggingface.co/k2-fsa/OmniVoice into `models/omnivoice/weights`, no account; code Apache-2.0, weights CC-BY-NC, so not for a released record without checking that licence). It loads in 1 s and speaks 7 s in 2 to 3 s on this machine.
