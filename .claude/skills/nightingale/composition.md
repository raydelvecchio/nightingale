# Composition

## Start from the groove

Get two bars that make a head nod with only kick, bass and one percussion part. If those do not work, nothing on top will save them.

- **Bass answers the kick.** Put notes in the gaps and leave at least one gap empty. The hole is the hook.
- **Anticipate.** A bass note a 16th before the beat pulls the body forward. Latin grooves live there: try hits on steps 4, 7, 12 and 15.
- **Three against four.** Repeat something every 3, 5 or 6 steps over the 4/4. It lines up differently each bar.
- **One late thing.** Clap or conga late with `push=4`, hats early with `push=-2`. The gap between them is the feel.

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

For a DJ: 16 bars of drums at each end, first bass by bar 17, first drop by 1:15, 3:30 to 5:00 in all.

- House: intro 16, groove 16, break 8-12, drop 24, break 8-16, drop 24, outro 16. Swing 52-56.
- Techno 130-145: longer arcs, 24-32 bars, slow filter moves, few events, breaks that stay dark. Swing 50-52.
- Dubstep 140: snare on beat 3, half-time space, call and answer between two basses, `lfo` changing every bar or section.
- Others follow from tempo and kick: UK garage 130-134 with a skipping kick and swing 58-62; drum and bass 172-176 with the snare on 2 and 4; Afro house 118-123 with hand drums leading.

Break the shape once per track, on purpose, and be able to say why.

## Second drafts

After the first full version: mute each track in turn. If nobody would miss it, delete it. Then find the most ordinary eight bars and give them a reason to exist.
