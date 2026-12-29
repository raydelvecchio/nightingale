# Mixing and playback

## Order of work

1. Kick and sub alone, until they feel like one instrument.
2. Voice first: `vox` should read a couple of dB above the piano or lead in the track levels. Then add the hook, meaning the voice or signature sound. Everything else fits around it.
3. Drums, then colour. If it is hard to place, it may not be needed.
4. `./nightingale check REFERENCE` and close the gaps, largest first.

## Against released records

`./nightingale check` ends with the drop next to released records of the song's kind: the song, the records' middle, where four fifths of them lie, and a `!` for each measure outside that with what to change. Fix those before the person hears a track called finished, largest first. What the first tracks taught, all three of them (a house track, the house starter, a dubstep track):

- **The low end was a wall.** On records the kick is the loudest thing under 150 Hz and the bass sits 4 to 6 dB under it in the steps between; ours had the bass level with the kick, and the master then pressed both against the same ceiling. Three things together fix it: `punch=1` on the master, a kick that is over before the next 16th (`decay=0.15` on the long `deep` kick once a hook plays over it), and the sub well under the kick (the bass line is heard through its harmonics at 90 to 300 Hz, not through sub level). Lowering the bass alone does not: without `punch` the master levels it back.
- **Hats were soft against a constant top.** Records put the top on the off-beat 8th with a sharp attack and a short tail, faint ghosts on the 16ths between, and near silence up there between hits. A shaker on every 16th at hat level and a washy open hat are a hiss.
- **The drop barely rose.** Records rise about 7 dB into the drop, clear the half bar before it (12 dB under), and hold the low end back in the 8 bars before (18 dB under the drop's).
- **A drop needs something at 500 to 2000 Hz**: a stab, a chop, a voice. Kick, bass and hats alone leave a hole there.

`.venv/bin/python tools/yardstick.py song NAME --steps` shows the bar's 16 steps for each band, the song over the records: where the low end, the mids and the top hit and how much of each sounds in each step. It is the fastest way to see a groove that is not the genre's.

## Reading check

- `vs NAME` is our busiest section minus theirs. Within 3 dB per band is a normal difference in taste; more needs a reason.
- `alive` lines: `same_*` near 1.0 is a photocopy. `deep`, `body`, `growl` describe the bass between kicks.
- `speakers` shows level kept on each system. Phone much lower than the reference means the bass has no upper harmonics and the hook is buried. `mono_loss` below -1.5 means wide sounds vanish on club systems.
- `true peak` is held by the master at -1.3 dB, or at `ceil=` when the master line has one (the house and dubstep starters: -0.3, as released club records, which use all of full scale). Mono bass below 120 Hz is the master's too.

## Keep it steady

Hats and mids that fade in and out are nearly always our own doing: pushing the master too hard (above about `loud=-9.5` with a heavy sub), `duck` on hats, `vary` over 0.2, or `swap` and `?` on the main hat. Put variation in the bass, voice and percussion, and keep the main hat even.

## Heavy bass music

Measured on current releases: about -3 dB of the energy below 60 Hz, a dip of 10 dB at 120-500 Hz, then -7 to -9 dB at 2-8 kHz. So keep mud out of the basses (`hp=150` in the recipe, `bite` up) and let a separate sine carry the weight. `loud=-5.5 drive=2 punch=1 ceil=-0.3` is right for this and wrong for house: the low end has to breathe by arrangement first (every bass note ends in a rest and the sub rests with it, the kick is short), or this loudness is a wall. The starter's drops then measure -5.1 to -4.2 LUFS with the low end falling back 22 to 23 dB between hits, where the same loudness without rests, `punch` and `ceil` fell back 5 to 11. Leave the bar before a drop truly empty: a riser or reverb that runs through it costs more impact than any plugin adds.

## Fixes

| Problem | Do |
| --- | --- |
| muddy | `hp` on stabs, pads and voice; cut 150-500 Hz parts, do not boost others |
| harsh | lower hats before you filter them; add `vary`; `lp=12000` |
| thin | more `growl`, a room, one long low sound; not more tracks |
| bass vanishes on a phone | `drive` on the growl, or double the hook an octave up, quietly |
| boomy in a car | shorten sub notes, less 60-90 Hz, check `body` |
| flat | contrast: pull breaks down 4 dB, mute more, `gap` before drops |
| the kick does not punch, the low end is a wall | `punch=1` on the master, `decay` on the kick, the sub about 10 dB under the kick, rests in the bass line |
| the low end is wide and weak | `width=0.1` on the bass: detuned voices left and right under 120 Hz |
| hats hiss | the 16ths 10 dB under the off-beat hat, a shorter open hat |
| loud but small | lower `master loud` to -10 and `drive` to 1.1; let the kick breathe |

- Loudness depends on the family. Released drops measure -6.7 LUFS in tech and bass house, -7.4 in house, -7.5 in melodic house, -8.0 in Afro and -8.6 in deep house (the middle record of each; composition.md has the table). A melodic or Afro track pushed to tech-house loudness loses the space it is made of: name the family in the song (`# Kind: afro house`) and `check` compares with the right records.
- `loud=-9` suits club music, and `ceil=-0.3` on the master gives a decibel more room under the same peak: the first thing to add when the comparison with records says the drop is quiet. After that `loud` is the one dial between loudness and punch, and no other step of the master is worth fighting (five test builds, each with one step removed, measured the same or worse). In the house starter every decibel of `loud` from -10 to -8 costs about 0.4 dB of how far claps and stabs stand out and 0.1 to 0.2 dB of the kick's: `loud=-8` plays a drop at the records' loudness (-7 LUFS) with its punch at the low edge of their range, `loud=-9` has the records' peak over loudness and plays 1 dB quieter. When the person says a track is loud but flat, lower `loud` one step before touching anything else. Streaming services turn loud tracks down, so -10 to -11 costs nothing there.
- On the page, "Hear it on" imitates a phone, laptop, car or mono club. Ask them to try it, and to play the AIFF on their real speakers before anything is called finished.

## Handing over

- Every render writes a tagged 24-bit AIFF to `~/Music/Nightingale`, ready for rekordbox or Serato.
- `./nightingale export` builds a package in `~/Music/Nightingale/TITLE project`; `export zip` also makes one file to send. Inside: `START HERE.txt` with the steps for Ableton and FL Studio, `stems` (AIFF, with effects), `midi` (a file per track, `keys.txt`, and `_arrangement.mid` with tempo and section markers), `sounds` (every set the song uses), `settings.txt` and `settings.json` (volume, filters, sidechain, delay, reverb and feel for each track), and the song file.
- `./nightingale sound pack` collects our own drums in `~/Music/Nightingale/Sounds`: one folder per set, plain WAVs plus an SFZ instrument that keeps loudness layers and alternate takes.
- Neither program can open the other's project format, and we do not write `.als` or `.flp` files. The package rebuilds the session from parts both can import.
- Stems are the tracks before mastering, 6 dB down. Together they will not match the master's loudness.

## Speed

Rendering uses every core and one worker per core, so it scales down to small machines. The engine is plain C with no dependencies: `cc -O3 -ffast-math -pthread engine/tt.c -o bin/tt -lm` builds it on any Mac or Linux box. The casting voices need Apple silicon; everything else does not.

## Exact levels and tone

- Write `level=` on every track and `tone=` on the master. The engine measures the result and corrects it, so a new sound or filter never throws the balance off.
- `tone` targets are medians from released records, in dB of the whole, for 20-60, 60-120, 120-500, 500-2000, 2000-8000 and 8000-16000 Hz. They are at the top of `engine/tt.c`. The `house` one is the middle of 69 records (`tools/records.json`, the `w` rows): it has 3 dB less at 500-2000 Hz and about 1 dB less top than the first target, which came from a handful.
- The correction is limited to 7 dB per band. When a band needs more, a render says so: change the sounds, for example add `drive` to a sine sub for body.
- A song with a quiet half and a heavy half takes the tone of its melodic side; the heavy side should then win by rhythm and weight, not brightness.
- Keep verses 5 dB under the drop. A sub left at full level in a verse is the usual reason a drop feels small.
