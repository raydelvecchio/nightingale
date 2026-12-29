# Composition

## Start from the groove

Get two bars that make a head nod with only kick, bass and one percussion part. If those do not work, nothing on top will save them.

- **Bass answers the kick.** Put notes in the gaps and leave at least one gap empty. The hole is the hook.
- **Anticipate.** A bass note a 16th before the beat pulls the body forward. Latin grooves live there: try hits on steps 4, 7, 12 and 15.
- **Three against four.** Repeat something every 3, 5 or 6 steps over the 4/4. It lines up differently each bar.
- **One late thing.** Clap or conga late with `push=4`, hats early with `push=-2`. The gap between them is the feel.

### The house roll (what 69 released records do, and the house starter)

- **Kick on the four beats, short.** Its low tail is gone before the next 16th (`decay=0.15` on the long `deep` kick). A kick that rings into the bass is the first reason a groove sounds like a wall.
- **The bass rolls in the three 16ths between the kicks** and rests on the beat: `. A1? A1! A1? . . A1! C2 ...`. The off-beat 8th is the loud one, the 16ths either side are soft, and the low end sits 4 to 6 dB under the kick in those steps. Three pitches are enough for a hook (the root, the note below it, a third or fifth above). A small turn at the end of bars 2, 4 and 8 and a different last bar make eight bars out of one.
- **The sub follows the roll with fewer, shorter notes** (`gate=0.8`) and stops before each kick. The bass line is heard through the bass's harmonics at 90 to 300 Hz, so the sub can sit 10 dB lower than feels natural.
- **Bass in the middle.** Detuned voices spread left and right are what makes a low end wide and weak on a club system: `width=0.1` on the bass.
- **The hat leads from the off-beat 8th**: a sharp, short hit (`nhat/snip`), a tick on the beats, and the 16ths between 10 dB or more under (`sand!??`). No shaker on every 16th at hat level. The shuffle comes from percussion (a conga with `swap`), not from hiss.
- **A short clap** (`decay=0.12`, little room): a long clap tail fills the mids and nothing stands out of them.
- **A stab for the hook**: a short chord at 500 to 2000 Hz, three a bar, the second bar answering. Kick, bass and hats alone leave a hole there.
- **Into the drop:** the kick leaves halfway through the build, the riser ends a bar early, the last bar is two beats of nothing and a quiet pickup. One part is held back for the second drop.
- **Check the roll with `tools/yardstick.py song NAME --steps`:** the low end, the mids and the top on each of the bar's 16 steps, the song over the records.

## A house track from the first bar to the last (what 390 released records do)

Read by `tools/crate.py` from a collection of released house: every track with a kick on all four beats of its drop at 116 to 134 BPM. Each number is the middle record, with where four fifths of them lie in brackets. `./nightingale check` prints the same measures for a song, and a `!` when a song looks copied and pasted next to them.

- **Tempo 126** (122 to 130). Two in three are minor. In two of three the bass's main note is the first note of the key; in one of ten it is the fourth above.
- **Length.** A single is 3.2 to 4 minutes, about 108 bars. An extended mix is 5 to 5.7 minutes, 160 to 180 bars.
- **The forms that occur most**, as bars of kick and bars of break (a break is 4 bars or more without the kick; a bar of fill counts toward the break, so 17 is 16 and a fill):
  - a single with two breaks (the commonest of all): kick 16, break 10, kick 24, break 16, kick 28.
  - a single with one break: 12 bars before the kick, kick 32, break 24, kick 31.
  - long with two breaks: kick 32, break 17, kick 31, break 24, kick 48.
  - long with three: kick 24, break 9, kick 24, break 9, kick 25, break 22, kick 42.
- **Half have two breaks**, a quarter three, a sixth one, a tenth four or more, 2 in 100 none. The kick is away for a quarter of the track (12 to 36%) and the longest break is 24 bars (8 to 36). Kick and bass play together for 56% of it (41 to 72). No more than 40 bars of kick pass without a break (28 to 68).
- **The kick is there in bar 1** in 58%, within 8 bars in 79%. The bass is in within 8 bars in 61%, within 16 in 82%.
- **Sections are 8, 16, 24 or 32 bars.** Stretches of kick: 16 bars 22%, 24 bars 23%, 32 bars 28%, 48 bars 14%. Breaks: 8 bars 28%, 16 bars 21%, 24 bars 15%, 32 bars 12%, a short 4 bars 16%.
- **Bar 8 is where a phrase turns.** Of 1,729 single bars where a groove loses its kick, 70% are the eighth bar of a phrase and 10% the fourth. In the middle record half the phrases end with something, where an ordinary bar does in one of eight: the kick leaves for part of the last bar in a third of them (for the whole bar in one of eight), the low end drops 3 dB in a fifth, the top moves in a sixth. A drum fill is the rare one. It happens more at bar 16 (40%) than at the bar 8 between (29%). One record in seven never does it. In a song: `gap=8/4` or `gap=16/8` on the kick or the bass, a hit with `on=8/8`, a different last bar in an eight-bar pattern.
- **Something enters or leaves at every other phrase line.** At 54% of phrase starts a band moves by 2 dB or more: 62% at a 16-bar line, 50% at the 8 between. The longest stretch where nothing moves is 24 bars (16 to 48).
- **A house build takes away. It does not climb.** The 8 bars before the biggest drop sit 6 dB under it, level for six bars, then fall: the last bar is 9 dB under. The kick has been gone for 8 bars or more and the low end is 20 dB down. The top rises by 3 dB in one record of six and the mids hit faster in one of fourteen: the riser and the doubling snare belong to a fifth of these records, not to the genre.
- **The last drop is as loud as the first** (within 1 dB in four fifths) and in the middle record no brighter. It is bigger by what plays, not by level.
- **The voice sings in the break and hands over to the groove.** A voice was found in 93% of the tracks searched, for a third of their length: in 62% of the bars of a break, 44% of the 8 bars before the drop, 6% of the drop's first 16 bars. Phrase by phrase, where the kick is most absent the voice is most present (a correlation of -0.8 to -0.9). In a quarter of the records the voice carries on through half the drop or more: a choice, not the habit.
- **The bass line** uses 3 notes (1 to 4), keeps 59% of the beats on its main note, and spans 7 semitones. The main note lies near 50 Hz (G1; 37 to 73). It comes round within one bar in 28% of records, within 2 or 4 bars in 24%, and takes 8 bars or more in the other half. Inside the beat the low end is 2.5 dB under the kick's own step on the 16th after it and 5 dB under on the two that follow.
- **The harmony comes round after 4 or 8 bars**, not after 1 or 2, and never exactly: a bar is 0.4 to 0.5 like the bar four or eight before it, where a rendered loop here reads 0.9. A loop that returns note for note is a tell. On the second pass change the top note, the voicing or the filter.

### By family (the middle record of each)

| | tech | house | melodic | afro | deep | bass |
| --- | --- | --- | --- | --- | --- | --- |
| records | 43 | 17 | 54 | 16 | 7 | 11 |
| tempo | 128 | 126 | 124 | 122 | 123 | 125 |
| drop loudness (LUFS) | -6.7 | -7.4 | -7.5 | -8.0 | -8.6 | -6.7 |
| swing of the 16ths | 54.6 | 54.6 | 50.5 | 50.8 | 54.4 | 56.5 |
| share of the top on the off-beats | 0.65 | 0.52 | 0.40 | 0.32 | 0.50 | 0.58 |
| steps of the bar where the top hits | 8 | 9 | 12 | 12 | 10 | 8 |
| width of the mids (dB, higher is wider) | -7.1 | -8.0 | -5.3 | -4.8 | -5.9 | -9.0 |
| bars before the bass comes in | 11 | 16 | 3 | 3 | 8 | 15 |
| longest break (bars) | 19 | 17 | 33 | 28 | 16 | 31 |
| bars without the kick before the biggest drop | 14 | 11 | 8 | 16 | 8 | 27 |
| the bass's main note (Hz) | 48 | 43 | 49 | 65 | 65 | 49 |
| share of beats on that note | 0.66 | 0.43 | 0.85 | 0.70 | 0.38 | 0.56 |
| share of the track with a voice | 0.21 | 0.30 | 0.25 | 0.31 | 0.29 | 0.38 |
| voice in the drop's first 16 bars | 0.00 | 0.04 | 0.05 | 0.07 | 0.33 | 0.12 |

- **Tech house** is the loudest and fastest. Its hat is the off-beat 8th, the bass waits 12 bars, the breaks are short and the voice stays out of the drop.
- **Melodic house** and **Afro house** are quieter, straight (no swing), wide, and play the top on twelve steps of the bar. The bass is in from the start and the breaks are the longest. A melodic bass line sits on one note; an Afro one sits higher, near C2.
- **House** moves its bass most (four notes, under half the beats on the main one) and keeps it lowest, near F1.
- **Bass house** swings most, has the loudest bass between the kicks, the narrowest mids and the longest wait before its drop. Deep and bass rest on 7 and 11 records: a rough guide.

Write the family at the top of a song (`# Kind: tech house`) and `check` holds its drop to that family's records.

## Make four bars, not one

    pattern g growl . . A1! . . . A1 . | . . A1! . . A2?/2 . C2 | ...

- Bars 1 and 3 may match. Bar 2 answers. Bar 4 breaks something.
- `%60` hits sometimes; `/2` hits every second time round; `:3` rolls. Use them on small sounds, not on the hook.
- `swap=0.25` on a hat or conga in a section drops, softens or lifts hits at random. Raise it as the track goes on, so the last drop is looser than the first.
- `seed` picks which dice were rolled. If one spot is awkward, change the seed.
- Aim for `same_mid` and `same_top` under 0.7 in `check`. The kick and sub should stay steady: people dance to them.

## Tension

- Take things away before a drop, not only add. `gap=8/4` cuts the last beat of every 8 bars. A silent half bar hits harder than a riser.
- Change one thing every 8 bars and one big thing every 16 or 32. Decide what the listener is waiting for, and make them wait.
- The second drop must not be the first drop again: new bass rhythm, new drum, or the hook where they do not expect it.
- Let breaks be small. One voice, one instrument, the room. Loudness only means something next to quiet.
- Skip the riser half the time. Use a voice, a drum fill, a tape stop, or nothing.

## Harmony without cliché

- One or two chords are enough for house and techno. Move the top note, keep the bass still, or the reverse.
- Avoid the four-chord loop. Try a chord that hangs on (`A3+C4+E4` over an F in the bass), a semitone lean (F to E), or no chord at all.
- Play a chord as a rhythm: short, uneven, filtered differently each time (`vary`, `drift`).

## Shapes that work

For a DJ: 16 bars of drums at each end, first bass by bar 17, first drop by 1:15, 3:30 to 5:00 in all. (Measured on 390 house records: the kick is in bar 1 of 58% of them and the bass within 16 bars in 82%.)

- House: kick 16, break 8, kick 24, break 16, kick 32 for a single; kick 32, break 16, kick 32, break 24, kick 48 for an extended mix (the forms measured above). Swing 54-56 for tech, classic and bass house, none for melodic and Afro.
- Techno 130-145: longer arcs, 24-32 bars, slow filter moves, few events, breaks that stay dark. Swing 50-52.
- Dubstep 140: snare on beat 3, half-time space, call and answer between two basses, `lfo` changing every bar or section. Every bass note ends in a rest and the sub rests with it: the silence between the hits is where the weight comes from, and a sub held through the bar is a wall whatever the master does. Write the bassline over eight bars and turn bar 7 round (the answer first, then the question), with the kick and sub following; turning more bars than that stops being a riff. One hat: even closed 8ths, a short open hat that moves from bar to bar. A small room on the basses (`rev=0.1 size=0.3`) keeps the rests from sounding cut out.
- Others follow from tempo and kick: UK garage 130-134 with a skipping kick and swing 58-62; drum and bass 172-176 with the snare on 2 and 4; Afro house 118-123 with hand drums leading.

Break the shape once per track, on purpose, and be able to say why.

## Second drafts

After the first full version: mute each track in turn. If nobody would miss it, delete it. Then find the most ordinary eight bars and give them a reason to exist.
