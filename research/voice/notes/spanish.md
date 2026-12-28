# Sung lines in Spanish (`tools/phones.py`, `tools/neural.py`, `tools/steer.py`, `tools/ear.py`)

Written 12-28. Paths are repo-relative. Nobody has listened to any of this yet: every claim below is a measurement, and the three takes on the auditions page (group "C. In Spanish") are unrated.

## What there is now

    ./nightingale sing "no puedo dormir sin ti" --lang es --who "a man"

- The line in the song carries its language: `sing NAME voice=tiger lang=es | @0 no:A3:1 pue/do:C4/A3:0.5/1 ...`. English when `lang` is absent, and nothing of English changed (checked below).
- **Words to sounds by rule** (`tools/phones.py`, `LANG["es"]`): Spanish spelling is regular, so there is no word list. The rules give the sounds, the syllables and the stressed syllable: a written accent; else the syllable before last when the word ends in a vowel, n or s; else the last. Two strong vowels (a e o) are two syllables (po-e-ta), a weak one (i u) beside another vowel glides (pue-do, bai-lan-do) unless it has a written accent (pa-ís, dí-a). The small words that carry no stress in a phrase (de, la, sin, hasta ...) get none.
- **Sound names** are the ones the voicebanks' own Spanish dictionaries expect: a e i o u; y w (a glide before the vowel) and I U (after it); p t k b d g; B D G (the soft b, d, g between vowels); ch f s x (the j of "jamás") z (c before e or i, and z) Y (ya, yo) ll; m n gn (ñ); l r (one tap) rr (rolled). `{p w e}` in a score spells one syllable directly in these names.
- **Each voice sings with its own Spanish sounds.** A voicebank that has Spanish ships `dsdict-es.yaml`, a list that renames the usual Spanish sound names onto its own (tiger: `r` -> `rs`, a tap that exists only for Spanish; `B` -> `bv`; `t` -> `tx`, a t without the English puff of air; apollo and chiaki: `es/a`, `es/rr` ... and a language number, sent with every sound). `Bank.sounds(model, lang)` in `tools/neural.py` reads that list for each of the voice's models. A voice without the list refuses in one line and names the voices that have one. A voice never sings Spanish words with English sounds.
- **One thing a model lacks.** The pitch models of tiger, triton and canary have no tapped r (`rs`); their voice and timing models have it. The pitch model only decides how the pitch moves, not how the sound is said. It gets the nearest sound it has, the flap of "butter" (`dx`), and not the English r, which is what the plain name `r` means in those voices. The rule (in `Bank.sounds`): the dictionary's name; the name with the language in front (`es/r`); the plain name only if the dictionary does not rename it; then the language's other names for the sound (`alt` in `LANG`); the plain name last. Checked on every voice: this order changed that one sound in those three pitch models and nothing else.
- **The writer** (`tools/steer.py line ... --lang es`) takes syllables and stress from those rules, prints them (`NO PUE-do dor-MIR sin TI`), and writes the word in the song cut into its syllables with the accents kept (`co/ra/zón`), because the singer reads the stress from them. What the writer knows about a sound (how long a consonant lasts, whether a syllable is closed) was measured on English; a Spanish sound borrows the numbers of the nearest English one (`like` in `LANG`). That is an estimate of room, not a pronunciation.
- **Who sings** (`ncast` in `tools/steer.py`): only voices with Spanish sounds. Nobody named, or "a man": tiger. "A deep man": apollo. "A woman": tiger, re-recorded as f1 (the table `VIA`), and the command says why. `--voice chiaki` takes the one woman's voice that has Spanish sounds. azure and leona refuse.
- **The gate** (`tools/ear.py gate ... --words`) reads a Spanish line's words back in Spanish, and adds one note, never a stop: nobody has rated this voice in Spanish yet. The note goes when a rated take names the voice and "Spanish" in its title or line.
- **The C singer** (`bin/sing`) does not sing Spanish. It knows the word `lang`: English is sung as before, any other language is handed back whole (exit status 3), on a line or on the command, and `tools/neural.py` sings it. So a Spanish line costs the Python singer's start: 4.2 to 5.3 s to sing a two-bar line and its answer (10 s of sound) on a loaded machine, where a loaded C singer takes about 2.7 s for an English hook. What a port needs is at the end.

## The proof: what a speech recogniser hears back

Neither the agent nor the coordinator can hear, so the measure is: sing the line, have a speech recogniser (faster-whisper "small") write down what it hears in the line's language, and count the share of the written words that come back (accents not counted). A recogniser leans on what a sentence is likely to say, so a familiar phrase comes back more easily than a strange one; the comparison within a row is fair, because all three columns pass through the same recogniser.

Three Spanish lines ("no puedo dormir sin ti", "bailando sin dormir hasta el amanecer", "la luna brilla sobre la ciudad"), each sung twice (two performances), 112 BPM, notes in the middle of each voice's range, `tune=vowel`. Columns: the voice's own Spanish sounds; the same words forced through its English sounds (what the studio would have done by spelling them out); and, as the yardstick, two English lines sung twice and read back in English.

| voice | own Spanish sounds | same words, English sounds | English line, in English |
| --- | --- | --- | --- |
| tiger | 97% | 81% | 97% |
| triton (triton_tempest) | 100% | 83% | 100% |
| apollo (apollo-hard) | 100% | 97% | 94% |
| canary | 89% | 86% | 100% |
| nishiren | 97% | 78% | 100% |
| liee | 100% | 73% | 100% |
| chiaki, from E4 to B4, where its 4 sat | 59% | 42% | 83% |
| chiaki, around F3 (below where it is used) | 94% | 78% | 86% |

34 Spanish words in each cell, so one word is 3 points. The own sounds beat the English ones on every voice; on apollo and canary by one word. "no puedo dormir sin ti" and "bailando sin dormir hasta el amanecer" came back whole from every voice but chiaki, every time. The words lost with own sounds were all in the third line: "brilla" (tiger once: "veía"; canary twice) and "ciudad" once on canary.

Through the whole command, in the house starter at 130 BPM (the files the page takes were cut from), read by the gate with `--words`:

| asked for | sung by | no puedo dormir sin ti | bailando sin dormir hasta el amanecer |
| --- | --- | --- | --- |
| a man | tiger | gate passes, 100% | gate passes, 100% |
| a deep man | apollo | gate passes, 100% | passes in half time, 100% |
| a woman | tiger, re-recorded as f1 | gate passes, 100% after the re-recording | passes in half time, 100% after the re-recording |
| --voice chiaki | chiaki | passes with a warning (the pitch breaks), 40%: "No puedo, no me sentí" | passes in half time, 100% |

The longer line was first heard as "spoken, not sung" at 130 BPM on apollo, chiaki and tiger-for-f1 (too many short notes), and the command wrote it again in half time by itself, as it does for English.

**A woman in Spanish.** Two routes were measured. chiaki in its own voice lost words in the register where the person rated it 4 (59% on the three lines, 40% on the house line, and a warning for a breaking pitch); tiger re-recorded as f1 kept every word on both lines and passed the gate with no warning. So `--who "a woman" --lang es` is tiger re-recorded as f1: about 35 s more the first time. A re-recording copies the performance's pronunciation, which is why the words were read back after it.

chiaki has no measured range on file. The same five notes sung at every height (`tools/neural.py range chiaki`, English words) were understood from D4 to A4 and from G#4 to F5 and not below; the longest unbroken stretch is G#4 to F5. Its rated-4 hook ran E4 to C5 and a man's low line on it was rated 1, so the writer keeps it from E4 to C5 (`NVOICES` in `tools/steer.py`). The measured file was not kept beside the voice, because it made the singer warn about the very notes of the rated hook.

## "brilla": the rules or the voices?

The rules send `b r i | ll a`: the b, one tap, i; then `ll`, which tiger, triton and canary sing as their `y` because their dictionary says so (for `ll` and for `Y` alike). "brisa" is `b r i | s a` and "calle" `k a | ll e`: nothing special happens to `ll` after a cluster. Five short lines, twice each, with the tap in the pitch model already corrected:

| word (how often it came back) | tiger | triton | canary |
| --- | --- | --- | --- |
| brisa, own sounds | 2 of 2 | 1 of 2 ("visa") | 0 of 2 ("pisa", "avisa") |
| brisa, English sounds | 2 of 2 | 2 of 2 | 2 of 2 |
| brilla, own sounds | 5 of 6 | 3 of 6 | 2 of 6 |
| brilla, English sounds | 3 of 6 | 2 of 6 | 4 of 6 |
| calle in "camino por la calle", own | 2 of 2 | 1 of 2 | 1 of 2 |
| calle in "la calle brilla", own or English | 0 of 2 | 0 of 2 | 0 of 2 |

Reading: (1) the tap after a b is short. tiger keeps it; canary loses it (the recogniser hears "pisa" where the English r gives "brisa"), triton half the time. That is the voices' Spanish tap in a cluster, not the rule: a tap is what Spanish has there. (2) `ll` as a glide between two vowels is faint ("caia", "cae", "vía"), and the recogniser writes "calle" when the sentence makes it likely and not when it does not, with English sounds just the same. So it is partly the voices and partly the recogniser. For a hook, plain words read back better; check a line with `--words`.

## English did not change

- The 16 house lines of the coordinator's proof (4 voices, 4 texts) and 6 lines asked for by description: the song files written by the line writer before the language change and after it are identical, and the 16 are identical to the morning's writer. The printed text differs only in seconds.
- The files of the takes rated 4 and 5 (hook, both sounds of the two-singer score, both word lists) come out byte for byte from `bin/sing` and from `tools/neural.py`, as before.
- `tools/ear.py prove` exits 0 and `uncovered` lists nothing.

## Which voices have which languages

From the dictionaries each voicebank ships (`dsdict-LANG.yaml`). Only Spanish has rules in `tools/phones.py` today.

| voice | Spanish | Portuguese | French | Italian | also |
| --- | --- | --- | --- | --- | --- |
| tiger, triton, canary | yes | yes | yes | yes | Japanese, Mandarin |
| apollo | yes | yes (and Brazilian) | yes | yes | Japanese, Korean, Russian, Mandarin |
| chiaki | yes | yes | yes | yes | about 30 more (German, Korean, Japanese, Russian, Arabic ...) |
| liee | yes | yes (and European) | yes | yes | German, Polish, Russian, Tagalog, Vietnamese, Korean, Japanese, Mandarin, Cantonese |
| nishiren | yes | yes (and Brazilian) | one maker's French only | yes | German, Indonesian, Thai, Russian, Korean, Japanese, Mandarin |
| azure | no | no | no | no | Japanese, Korean, Mandarin |
| leona | no | no | no | no | Japanese |

nishiren (rated 3) and liee (unrated) sing Spanish when a line names them, with the same `!` they carry in English.

## Adding a language

One entry in `LANG` of `tools/phones.py`: the sounds in the names that language's dictionaries use, `read` (word -> sounds, the stressed vowel, the letter each sound starts at), `split` (how many consonants between two vowels start the next syllable), `alt` (other names for a sound), `light` (words without stress), `carry`, `soft`, `kind` (what the singer needs to time consonants), `like` (the nearest English sound, for the writer). Nothing else names Spanish: the singer, the writer, the casting and the gate read the entry. Portuguese, French and Italian need rules that are less regular than Spanish (French most of all), and a read-back like the one above before anyone hears them.

## Limits, and what is not verified

- Nobody has listened. A recogniser getting the words back says they are intelligible, not that the accent is good or that the voice sounds human in Spanish.
- The rules read every word as Spanish spells it: "México" comes out with ks, a foreign word like "whisky" is read letter by letter. Spell such a word by its sound ("Méjico") or in braces.
- One accent: s for c and z on the voices whose dictionary says so (tiger, triton, canary, apollo), ll and y alike. b at the start of a word is always the hard b, also after a vowel in the word before.
- The consonant lengths the writer allows for are English ones.
- **The C singer.** To sing Spanish itself, `engine/sing.c` needs: a table of the language's sounds and what kind each is (it has the English sounds built in as numbers); for each voice and each of its models the list sound -> the model's own name and language number, written by `tools/neural.py flat`; the readings of the words, written by Python beside the score (the rules stay in one place, `tools/phones.py`); the language in the name a sung phrase is kept under; and then the proof on random Spanish scores that both programs write the same bytes. More than an hour, so it was left as the hand-back above.
