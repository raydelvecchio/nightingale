# Sound design

We make our own sounds. A drum is a short text recipe in `recipes/SET/NAME.txt`; the lab turns it into several takes at several loudness levels, so repeats never match exactly.

## The bench

    ./nightingale sound make nkick/deep         build, measure and play it
    ./nightingale sound vary nkick/deep 8 0.4   deal 8 altered versions as pads, numbered; 0 is the current one
    ./nightingale sound keep nkick/deep 3       "number 3" becomes the recipe
    ./nightingale sound info nkick/deep kicks/haus   compare two by the numbers
    ./nightingale sound all                     rebuild every recipe
    ./nightingale hear nhat                     play a whole set as pads
    ./nightingale sound add FILE SET NAME       use a recording; run it again for more takes
    ./nightingale sound chop FILE SET [N]       cut a recording at its hits (or into N parts): s1, s2, ...
    ./nightingale sound resample TRACK SET 41 43 [N]   bounce bars of our own track and chop them
    ./nightingale sound list | fetch [SET]            what there is; download the free library
    ./nightingale sound pack [SET ...]          WAVs and an SFZ instrument for a DAW

How a session goes: ask what it should feel like or remind them of. Write a recipe, `make`, then `vary` straight away and let them pick by number. Two or three rounds is normal. Then try it in the track: a sound that is dull alone is often right in the mix. Name our own sets with a leading `n` (nkick, nhat) and commit the recipe.

## Recipe layers

One layer per line, then an optional `out` line. Every layer takes `gain` dB, `at` ms, `attack`, `hold`, `decay` seconds, `curve`, `hp`, `lp`, `drive`, `pan`, `vary` (how much takes differ).

- `tone`: a swept wave. `f`, `to`, `sweep` Hz falling over `drop` seconds, `click` with `clickdrop`, `wave` sine|tri|square|saw, `fm` `ratio` `fmdecay`, `phase`. Kicks, toms, drips.
- `noise`: `band=2000-9000`, `bursts` and `spread` (hands in a clap), `color` for more low end, `width`.
- `metal`: clashing squares for hats and bells. `f`, `partials`, `spread`, `ring`, `width`.
- `body`: a struck object. `f`, `shape` skin|wood|bar|bell|glass|can, `bright`, `damp`, `bend`.
- `pluck`: a string. `f`, `bright`, `damp`.
- `rec`: a real recording. `src=SET/SOUND`, `pitch`, `start`, `back`.
- `out`: `drive`, `clip`, `crush` (old sampler rate in Hz), `room` with `size`, `punch` and `body` (attack and sustain), `hp`, `lp`, `width`, `len`, `fade`, `gain`, `takes`, `levels`, `human` (difference between takes).

Blend synthetic and real: a designed layer gives weight and identity, a quiet recorded layer gives the ear something it believes. Three layers are plenty, each with its own job and its own range.

## By ear and by number

| They say | Try |
| --- | --- |
| deeper kick | lower `f` (43-48), longer `decay`, `sweep` down; keep the click so it still reads |
| punchier | shorter `drop`, more `click`, `punch=0.5`, less `decay` |
| knock, wood | `body shape=wood` 200-300 Hz, or `wave=tri` |
| softer, warmer | `lp`, `attack` up, `drive` instead of level |
| crisper hats | `band` and `hp` up, `decay` down, a touch of `drive` |
| hats hurt | less 7-10 kHz: lower `ring`, `lp=12000`, more `human` |
| cheap or plastic | add a `rec` layer, `room=0.3`, more `human`, fewer partials |
| bigger clap | more `bursts`, wider `spread`, `room`; do not just raise the gain |

## Bass

- Two tracks: `sub` (sine, no effects, mono) and a `growl` or mid bass with `hp=90` and up. The sub is felt, the growl tells small speakers which note it is.
- Deep means real energy between 40 and 55 Hz: E1 41, F1 44, G1 49, A1 55. Write the bass there instead of turning it up. Longer sub notes sound deeper than louder ones.
- Tune the kick to the key or keep it clear of the sub notes. `duck=0.9 rel=0.12` on the sub leaves the kick room.
- `check` shows `deep` (25-52 Hz), `body` (52-90) and `growl` (90-180) between the kicks, next to the reference.

## The bass engines

Wubs and growls are recipes too, in `recipes/wub/`, and `recipes/riddim/` has a darker set in E at 144 BPM. Eight engines share one chain (oscillator, fold, comb, vowels, filter, dirt, squash, wet), and one wobble moves all of it at once, which is what makes a bass seem to talk.

| Engine | Sounds like |
| --- | --- |
| `wub` | the classic: round, deep, opening and closing |
| `growl` | FM snarl with a mouth |
| `talk` | "yoi", "wow": a saw pushed through vowels |
| `screech` | a high metallic scream |
| `reese` | wide, slow, dark, detuned |
| `wet` | flanged and watery, with a small splash around it |
| `zap` | lasers and machine guns: the pitch falls on every wobble |
| `tear` | torn, stepped, random, crushed |

    growl note=F1 steps=4 rate=3 fm=8 ratio=0.5 say=u-a-i hp=95
    out takes=1 levels=1

- **Timing**: `steps` long at `bpm` (match the song, or the wobble drifts), `rate` wobbles per beat, or a list such as `rate=1,2,4,8` that speeds up inside the note. `phase` shifts it. `shape` is wub (stays closed longer), sine, down, up, square, step (random) or hold.
- **Source**: `note`, `osc` saw|square|sine|fm|sync, `uni` voices with `det` cents, `fm` with `ratio`, `sync`, `low` (sine underneath), `bend` semitones falling over `bendtime`, `each=1` to bend on every wobble.
- **Mouth**: `say` is vowels such as `o-a-e`, `talk` is how much of them.
- **Filter**: `lo` and `hi` Hz are closed and open, `res`.
- **Dirt**: `fold`, `comb`, `dirt`, `squash`, `crunch`, `bite` (less mud, more growl around 1 kHz), `top` (a hard ceiling in Hz, 6500 unless set: nothing above it, so distortion never turns to hiss), `gate` (volume follows the wobble).
- **Dry or wet**: `wet` 0-1, `spread` for width.

**Low and mean, not high and fizzy.** Released riddim keeps the growl around 1 to 1.4 kHz, plenty at 60-120 Hz, and almost nothing above 8 kHz. An early version of these engines cut the body and boosted everything over 2 kHz; it measured loud and sounded small. Keep notes at E1 to A1, screeches no higher than F2, `bite` under 0.8 and `top` under 9000.

Playing them: one `kit set=wub` track with `hum=0 vary=0`, one bass at a time, each held to its length (`wub2 _*7 yoi _*3 growl2 _*3`), and a `synth wave=sine` sub in the same rhythm. Let one bass ask and another answer. Make a new recipe for a new note, such as `growlup`. Give both `kick` and `snare` tracks `trigger=1` so the bass gets out of their way. If they say "more wub", raise `gate` or lower `lo`; "more teeth", raise `bite`; "too harsh", lower `hi`; "wetter", `wet` and `comb`; "more like a voice", `talk` and a wider `say`.

## Synths

The `synth` track is one flexible voice (see GUIDE.md). To keep it from sounding like a preset: `vary=0.5` changes the filter on every hit, `drift=0.6` lets it wander, `wow=1` is a worn tape, `crush=14000` an old sampler, `loose=6` a hand. Detune little (`det=9`); wide supersaws date a track at once.

## Real instruments

    track piano keys set=piano hp=170 r=0.12 drive=0.25 duck=0.55
    pattern p1 piano A3+C4+E4+G4! _ . A3+C4+E4+G4 _ .

`keys` plays recorded instruments by note: `piano` (an old upright, soft and hard touch) `sax` (a tenor saxophone, for riffs and horn stabs) and `vibes` (bowed vibraphone, for slow glowing chords). `r` is how long a note rings after the finger lifts, `strum` how many milliseconds the fingers land apart. Short stabs with a little `drive` are classic piano house; long notes with `rev` carry a break. Use this for anything meant to move people, and synths for weight and grit.

To add one, name each note's recording after its MIDI number (`./nightingale sound add FILE SET n60`).

## Resampling

The surest way to a sound nobody else has. Bounce two bars of stabs, chop, reverse some, pitch down 5 (`pitch=-5`), play them as a new kit, bounce again. Works on vocals, on room noise, and on mistakes.

## Free recordings on hand

Conga, bongo, darbuka, claps, hats, shaker, cabasa, tamb, cowbell, claves, guiro and agogo have several takes. Also kicks, snares, ehats, tabla, odd (doors, glitches, a crow), texture (hiss, rooms, drones), loops and tonal. All are public domain. The person's own recordings beat all of them: ask for a key ring, a car door, their kitchen.

Any recording is fair game for a prototype. Note the source in the song so it can be checked before a release.
