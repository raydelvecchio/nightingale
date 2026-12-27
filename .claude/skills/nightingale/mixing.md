# Mixing and playback

## Order of work

1. Kick and sub alone, until they feel like one instrument.
2. Voice first: `vox` should read a couple of dB above the piano or lead in the track levels. Then add the hook, meaning the voice or signature sound. Everything else fits around it.
3. Drums, then colour. If it is hard to place, it may not be needed.
4. `./nightingale check REFERENCE` and close the gaps, largest first.

## Reading check

- `vs NAME` is our busiest section minus theirs. Within 3 dB per band is a normal difference in taste; more needs a reason.
- `alive` lines: `same_*` near 1.0 is a photocopy. `deep`, `body`, `growl` describe the bass between kicks.
- `speakers` shows level kept on each system. Phone much lower than the reference means the bass has no upper harmonics and the hook is buried. `mono_loss` below -1.5 means wide sounds vanish on club systems.
- `true peak` should be -1.0 dB or lower. The master handles this, along with mono bass below 120 Hz.

## Keep it steady

Hats and mids that fade in and out are nearly always our own doing: pushing the master too hard (above about `loud=-9.5` with a heavy sub), `duck` on hats, `vary` over 0.2, or `swap` and `?` on the main hat. Put variation in the bass, voice and percussion, and keep the main hat even.

## Heavy bass music

Measured on current releases: about -3 dB of the energy below 60 Hz, a dip of 10 dB at 120-500 Hz, then -7 to -9 dB at 2-8 kHz. So keep mud out of the basses (`hp=150` in the recipe, `bite` up) and let a separate sine carry the weight. `loud=-5.5 drive=2` is right for this and wrong for house. Leave the bar before a drop truly empty: a riser or reverb that runs through it costs more impact than any plugin adds.

## Fixes

| Problem | Do |
| --- | --- |
| muddy | `hp` on stabs, pads and voice; cut 150-500 Hz parts, do not boost others |
| harsh | lower hats before you filter them; add `vary`; `lp=12000` |
| thin | more `growl`, a room, one long low sound; not more tracks |
| bass vanishes on a phone | `drive` on the growl, or double the hook an octave up, quietly |
| boomy in a car | shorten sub notes, less 60-90 Hz, check `body` |
| flat | contrast: pull breaks down 4 dB, mute more, `gap` before drops |
| loud but small | lower `master loud` to -10 and `drive` to 1.1; let the kick breathe |

- `loud=-9` suits club music. Streaming services turn loud tracks down, so -10 to -11 costs nothing there.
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
- `tone` targets are medians from released drops, in dB of the whole, for 20-60, 60-120, 120-500, 500-2000, 2000-8000 and 8000-16000 Hz. They are at the top of `engine/tt.c`.
- The correction is limited to 7 dB per band. When a band needs more, a render says so: change the sounds, for example add `drive` to a sine sub for body.
- A song with a quiet half and a heavy half takes the tone of its melodic side; the heavy side should then win by rhythm and weight, not brightness.
- Keep verses 5 dB under the drop. A sub left at full level in a verse is the usual reason a drop feels small.
