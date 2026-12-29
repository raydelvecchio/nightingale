# Mix research: released records as the yardstick

What was measured, what was found and what was decided when the studio's tracks were first put next to released records. The tool is `tools/yardstick.py`, its table `tools/records.json`, and how to use both is in [GUIDE.md](../../GUIDE.md) and [mixing.md](../../.claude/skills/nightingale/mixing.md). A dated log is at the end.

## Why

On 2026-12-28 the listener ended the vocal research ("as good as it's ever going to get") and moved the work to building tracks, dubstep and house first. Asked what to do first, they picked two things: the mix against released records, and house groove and basslines.

## Method

- **Records.** The listener's own music library, read only. 69 records tagged tech house, house, bass house, minimal and funky house make the `house` kind; 5 tagged dubstep make `heavy`; 5 tagged techno make `techno`. Nearly everything untagged in the library is house too (131 more by tempo and an off-beat hat), and only one more record looks like dubstep, so `heavy` and `techno` are rough guides until more records of those kinds are measured.
- **What is kept.** Numbers only. No name of a record is written anywhere: each record's numbers sit under a number in `refs/records/` on the listener's computer, and the committed table holds, for each kind, how many records and the 10th, 50th and 90th of each measure.
- **Where it measures.** The loudest 16 bars. The tempo comes from how the rises in level repeat one, two, four and eight bars later (a tempo written in the file narrows the search), the 16ths from the rises themselves, the beat from where the low end rises most, and the drop is the loud 16 bars with the largest jump over what comes before. Checked on all 69 house records: the tempo found equals the tempo written in the file in 67 (the other two differ by 1 BPM), the low end is strongest on a beat in 66, the top hits hardest on the off-beat 8th in 66, and a rise into the drop was found in 66. The middle and the four-fifths range do not move with three stray records.
- **One trap.** Under 150 Hz a level read over 5 ms follows the wave itself, not the hits, and the first version read a sine as a row of hits. The low band is read over 30 ms.

## What 69 house records measure (middle, and where four fifths lie)

| Measure | Middle | Four fifths |
| --- | --- | --- |
| loudness of the drop | -7.0 LUFS | -8.6 to -5.9 |
| loudness of the whole record | -8.1 LUFS | -9.8 to -7.0 |
| peak over loudness | 7.8 dB | 6.5 to 9.0 |
| kick stands above the low bed | 4.6 dB | 3.5 to 6.0 |
| low end falls back between hits | 16.2 dB | 9.1 to 33.4 |
| low end between the beats, of all low end | -2.9 dB | -4.1 to -2.0 |
| hits stand above the top bed | 8.6 dB | 7.5 to 10.6 |
| top falls back between hits | 34.6 dB | 21.8 to 40 |
| share of the top's hits on the off-beat 8ths | 0.60 | 0.46 to 0.75 |
| width of the mids, of the top (side against middle) | -7.6, -6.7 dB | -12.1 to -2.7, -12.8 to -2.2 |
| the drop over the 8 bars before it | 7.1 dB | 2.4 to 10.6 |
| the half bar before the drop | -11.8 dB | -19.4 to -7.1 |
| low end in the 8 bars before the drop | -18.2 dB | -39.8 to -4.2 |
| balance of the whole record, six bands from 20 Hz | -3.3 -5.2 -8.0 -14.4 -15.5 -19.3 dB | |

The bar's 16 steps, per beat: the low end sounds at 0, -4.3, -5.6, -5.8 dB (the kick, then the bass 4 to 6 dB under it); the top hits at 0.32, 0.10, 0.92, 0.09 (the off-beat 8th carries it, the 16ths between are ghosts) and sounds 10 to 11 dB under the off-beat step everywhere else.

## What ours measured

The listener's house track, the house starter and their dubstep track shared the same gaps:

- **The low end was a wall.** Kick above the low bed 2.1 to 2.7 dB (records 3.5 to 6.0); the low end fell back 5 to 6 dB between hits (records 9 to 33); the bass was level with the kick in the steps between.
- **Hats were soft against a constant top.** Hits above the top bed 5.4 to 5.6 dB (records 7.5 to 10.6).
- **The drop barely rose** and the half bar before it was not cleared (the house track: 2.5 dB of rise, 5.8 dB of gap).
- **The house target of `tone=`** had 3 dB more at 500 to 2000 Hz and about 1 dB more top than the middle of 69 records: it had come from a handful.

## Where the wall came from (each step measured on the house starter's first drop)

| Change | Kick above the low bed | Low end falls back |
| --- | --- | --- |
| as it was | 2.7 | 8.1 |
| sub and bass 6 dB down | 3.1 | 9.8 |
| sub and bass 9 dB down | 3.2 | 10.6 |
| the tracks summed, before the master | 4.4 | 12.6 |
| the kick alone, before the master | 4.3 | 14.5 |
| the kick alone, through the master | 3.4 | 12.4 |
| master with its low compressor off | 2.7 | 8.4 |
| master with the low ceiling at 0.9 in place of 0.42 | 3.1 | 9.8 |
| `punch=1`, kick `decay=0.4`, sub 9 dB down, bass 3 dB down | 4.2 | 13.0 |
| records' middle | 4.6 | 16.2 |

So: lowering the bass alone does almost nothing, because the master rounds off everything under 320 Hz at 0.42 of full scale and at house loudness both the kick and the bass press against that ceiling. The kick sound was also too long: alone, its low tail was only 2.5 dB down in the next 16th, where the records' whole low end is 4.3 dB down. It takes all three: the ceiling lifted, a kick that is over in time, and the sub well under the kick.

## The house starter (against 69 records)

A helper rebuilt it measure by measure. Both drops and the peak now lie inside where four fifths of the records lie on every measure, except the peak's rise, which follows a drop and cannot rise into itself.

| Measure, drop 1 and drop 2 | Before | After | Records |
| --- | --- | --- | --- |
| loudness of the drop, LUFS | -9.3, -8.4 | -7.1, -7.1 | -7.0 (-8.6 to -5.9) |
| peak over loudness | 8.0, 7.1 | 6.8, 6.8 | 7.8 (6.5 to 9.0) |
| kick stands above the low bed | 2.5, 2.4 | 4.0, 4.0 | 4.6 (3.5 to 6.0) |
| low end falls back between hits | 7.5, 6.2 | 10.2, 11.2 | 16.2 (9.1 to 33.4) |
| low end between the beats | -1.6, -1.7 | -3.1, -3.1 | -2.9 (-4.1 to -2.0) |
| hits stand above the top bed | 5.4, 6.6 | 8.5, 8.6 | 8.6 (7.5 to 10.6) |
| top falls back between hits | 23.3, 27.2 | 33.1, 32.9 | 34.6 (21.8 to 40) |
| share of the top on the off-beats | 0.53, 0.50 | 0.65, 0.64 | 0.60 (0.46 to 0.75) |
| width under 120 Hz | -23.3, -22.6 | -35.0, -34.1 | -36.7 (-53.3 to -22.3) |
| 500 to 2000 Hz | -17.0, -12.1 | -14.8, -13.9 | -14.4 (-18.7 to -11.6) |
| the drop over the 8 bars before | 4.3, 5.3 | 5.6, 6.2 | 7.1 (2.4 to 10.6) |

What did it: a kick cut to `decay=0.15` (the `decay=0.4` of the first experiment gave way once a hook played over it); the sub 10 dB lower and stopping before each kick; a bass line rewritten as a roll in the three 16ths between the kicks, kept in the middle (two detuned voices spread left and right were the whole reason the low end was not mono); a new sharp off-beat hat (`nhat/snip`) with the 16ths far under it and the shaker gone; a short clap; a stab for the hole at 500 to 2000 Hz; a conga for the shuffle; builds that end in two beats of nothing. `loud=-8 ceil=-0.3` is the last setting where the kick's lift and the peak over loudness both hold, and it puts the drops at the records' middle loudness. After the rebuild the tone correction has under 1 dB to do in every band: the sounds reach the balance by themselves. The groove notes are in the skill's composition.md.

Where the rest of the punch goes: the helper measured more lift in the tracks summed than in the finished drop, and suspected the master. Five test builds of the master, each with one step taken out (the saturation of its glue stage, its upper leveller, both, the soft clip before the limiter, all three), measured on the first drop:

| | Drop, LUFS | Peak over loudness | Kick lift | Mid lift | Top lift |
| --- | --- | --- | --- | --- | --- |
| asked for -13, master as it is | -11.8 | 11.0 | 4.4 | 7.0 | 9.1 |
| asked for -13, none of the three steps | -11.7 | 11.4 | 4.5 | 7.4 | 9.3 |
| asked for -8, master as it is | -7.1 | 6.8 | 4.0 | 5.6 | 8.5 |
| asked for -8, glue without saturation or leveller | -7.0 | 6.7 | 4.0 | 5.6 | 8.5 |
| asked for -8, no soft clip before the limiter | -8.3 | 8.0 | 4.2 | 5.5 | 8.1 |
| records' middle | -7.0 | 7.8 | 4.6 | 7.0 | 8.6 |

No step of the master is at fault. With `punch=1` the glue stage costs nothing that can be measured, and taking the soft clip away makes the limiter pump the top and miss the loudness. The lift is what loudness costs: the same drop has the records' mid lift at -11.8 LUFS and gives up 1.4 dB of it to play at -7.1. Records keep both because their peaks, read the same way, stand 1.1 dB higher than our ceiling allows. So the renderer stays as it is, and `loud` is the one dial: -8 puts a house drop at the records' loudness with its punch at the low edge of their range, -9 gives the records' peak over loudness with the drop 1 dB quieter than their middle.

## The dubstep starter (against 5 records, a rough guide)

Each drop, before and after, with the records' middle and where four fifths lie:

| Measure | drop 1 | second bassline | drop 2 | double | Records |
| --- | --- | --- | --- | --- | --- |
| low end falls back between hits | 5.2 to 22.1 | 10.8 to 22.9 | 10.4 to 23.5 | 10.7 to 22.5 | 24.3 (14.0 to 34.7) |
| kick stands above the low bed | 2.4 to 5.4 | 3.1 to 4.8 | 3.1 to 5.3 | 3.2 to 4.2 | 3.5 (3.0 to 6.5) |
| top falls back between hits | 30.3 to 31.4 | 19.1 to 29.0 | 19.2 to 29.3 | 18.3 to 26.5 | 31.3 (25.5 to 34.7) |
| mids repeat (1 is a photocopy) | 0.58 to 0.46 | 0.63 to 0.40 | 0.64 to 0.40 | 0.63 to 0.37 | 0.33 (0.13 to 0.47) |
| loudness of the drop, LUFS | -5.1 to -5.1 | -4.6 to -4.5 | -4.6 to -4.6 | -4.3 to -4.2 | -3.6 (-4.1 to -1.2) |
| peak over loudness | 3.8 to 4.8 | 3.3 to 4.2 | 3.4 to 4.3 | 3.3 to 3.9 | 6.2 (3.7 to 8.0) |

What did it, in order of weight:

- **Rests.** Every bass note ends in a rest and the sub rests with it. With no change to the master at all the low end already fell back 17 to 18 dB: in dubstep the wall is first an arrangement fault. A sub that holds through the bar is a wall whatever the master does.
- **`punch=1`** adds about 4 dB more, and a kick cut short (`decay=0.2`) 2 more in the busier bassline.
- **A small room on the basses.** With dry rests the mids fell back 34 dB between hits, emptier than any record; with `rev=0.1 size=0.3` they sit at 19 to 22.
- **Eight-bar basslines whose seventh bar turns the phrase round** (the answer first, then the question), with kick, sub and stabs following. Turning a second bar as well took the repetition measure to 0.03, which is noise, not a riff: it was pulled back.
- **One hat track**: even closed 8ths, a short open hat that moves from bar to bar, ghost 16ths from bar 9. The washy open hat on every off-beat was the hiss in three of four drops.
- **Seven parts at most** (the double had eight).

Left outside the range on purpose: the drops that follow a drop cannot rise into themselves; the top still repeats (0.74 to 0.80), because the basses end at 6.5 kHz by design and more top would be the fizz the listener dislikes.

## The ceiling

The renderer held peaks at -1.3 dB under full scale, counted between the samples. Read with the same tool, released records peak at +0.8 dB (house) and +2.6 dB (dubstep): they use all of full scale and their lossy copies overshoot it. So every track gave away about a decibel of loudness for nothing, which showed as "quieter than released drops" on every drop measured. `ceil` on the master sets the ceiling; -0.3 is what the starters now carry.

| Dubstep starter, new arrangement (four drops) | Drop loudness, LUFS | Peak over loudness | Low end falls back | Top falls back |
| --- | --- | --- | --- | --- |
| `loud=-6`, ceiling -1.3 | -5.9, -5.4, -5.4, -5.1 | 4.6, 4.1, 4.1, 3.8 | 22.0, 22.4, 23.0, 22.0 | 31.0, 28.5, 28.8, 26.0 |
| `loud=-6 ceil=-0.3` | -5.3, -4.8, -4.8, -4.5 | 5.0, 4.5, 4.5, 4.2 | 22.3, 23.4, 24.0, 22.8 | 32.1, 29.6, 30.1, 27.2 |
| `loud=-5.5 ceil=-0.3` (chosen) | -5.1, -4.5, -4.6, -4.2 | 4.8, 4.2, 4.3, 3.9 | 22.1, 22.9, 23.5, 22.5 | 31.4, 29.0, 29.3, 26.5 |
| `loud=-5 ceil=-0.3` | -4.9, -4.4, -4.4, -4.1 | 4.6, 4.1, 4.1, 3.8 | 21.9, 22.5, 23.0, 22.0 | 30.6, 28.1, 28.4, 25.7 |
| the old starter, for comparison | -5.1, -4.6, -4.6, -4.3 | 3.8, 3.3, 3.4, 3.3 | 5.2, 10.8, 10.4, 10.7 | 30.3, 19.1, 19.2, 18.3 |

The chosen setting is as loud as the old starter to within 0.1 dB, with a decibel more between peak and body, twice the movement in the low end, and the top no worse than at the quieter setting without `ceil`. That also makes the old and the new a fair pair to listen to: neither wins by being louder.

## Decisions

1. **`punch` on the master** (0 to 1). At 0, the default, nothing changes: seven renders (the listener's three tracks and the four starters) were bit for bit the same before and after the change. At 1 the low end is neither levelled nor rounded off by itself. New tracks get it from the starters; finished tracks keep their sound until someone adds it.
2. **The house tone target is the middle of 69 records.**
3. **`./nightingale check` ends with the yardstick**, so every track is put next to records before it is called finished, with a `!` and what to change for each measure outside where four fifths of the records lie.
4. **`ceil` on the master** (-3 to 0 dB, -1.3 unless given). Seven renders without it identical to before. The house and dubstep starters carry `ceil=-0.3`.
5. **The starters are held to the records for good.** The doctor fails when a starter that asks for `punch` has a drop whose kick does not stand above the low bed or whose low end does not fall back between hits, and for house also when the hats do not stand above the top, the drop is squashed or the low end is wide. Tried on the old starters: two faults named in each; on the new: none.
6. **Ears first.** A measure in range is not a better track until the listener says so: the first change went in front of them as an A and B of the house starter, the same in everything but the low end.

## Open

- The listener's verdict on the A and B.
- `heavy` rests on 5 records. More dubstep records in the library would make it a yardstick.
- The listener's verdict on the old and the new house starter.
- A sung guide line in the new house starter passes every check (the proof tool: 6 of 6), but reads 5.4 to 7.0 dB over the band at 2 to 8 kHz, where the note for "pokes out" starts at 4.5. The voice did not change: the band has less there now that the shaker's hiss is gone. Whether that is heard as a voice in front or as a voice that pokes out is for the listener; nothing in the vocal chain was changed.
- The listener's verdict on the old and the new dubstep starter.
- The `heavy` target of `tone=` asks for 2.5 dB more at 2 to 8 kHz than the middle of the 5 records, and the starter's sounds need a 6 dB lift there to reach it. Two of the 5 records are as bright as the target, so it stays until more records are measured.
- Loudness: records' drops are 2 dB louder than the starter's. Raised only as far as the kick's lift holds.

## Log

- 12-28 20:10 The tool written and tried on six records; the low band's hit reading fixed (30 ms), the beat found from the low end.
- 12-28 20:16 69 house, 5 dubstep records measured, about 1.5 s each. The listener's house and dubstep tracks and the house starter put next to them: the three shared gaps above.
- 12-28 20:25 The wall traced through twelve renders and six test builds of the renderer to the low ceiling, the long kick and the sub's level.
- 12-28 20:27 `punch` added to the renderer; seven renders without it identical to before. House tone target replaced.
- 12-28 20:31 A and B of the house starter on the studio page for the listener: the low end only.
- 12-28 20:35 The comparison put at the end of `./nightingale check`; 5 techno records measured; docs; the vocal path proven after the renderer change (6 of 6).
- 12-28 20:40 One pass on the vocals' last note closed with no number found; the vocal path proven after the renderer change (6 of 6).
- 12-28 20:45 The low-end change put on the studio page on a copy of a house track the listener knows, old against new.
- 12-28 21:10 The dubstep starter rebuilt by a helper against the 5 records: rests in the bass, `punch=1`, one hat, basslines that turn in bar 7. Its drops came out 0.8 dB quieter than before.
- 12-28 21:17 `ceil` added to the master.
- 12-28 21:20 A mistake of mine found and fixed: the edit that added `ceil` put a comment in the middle of the line that reads the master's settings, so `tone` and `drive` were ignored for seven minutes, in one pushed commit. It was found because the balance of a render read 5 dB off with no correction applied. The first comparison had shown it (six of seven songs differed) and I read that as chance, because the next comparison passed: the studio had rebuilt the renderer from the edited source in between, so I was comparing the mistake with itself. From here a change to the renderer is compared with a build of the commit before, made apart from the studio's own. Every number in this section was measured again after the fix.
- 12-28 21:30 The check that would have caught it, added to the doctor: every setting of a master line must come back from the renderer as written. Tried on the broken build: it names `drive`, `tone` and `ceil`.
- 12-28 21:25 With `loud=-5.5 ceil=-0.3` the new dubstep starter is as loud as the old one. An old-against-new copy made for the listener.
- 12-28 21:35 The house starter rebuilt by a helper, inside the records' range on every measure of both drops. Old against new staged for the listener at the same loudness, with the louder shipping version beside it.
- 12-28 21:30 The vocal path proven on the new starters and renderer: 6 of 6 lines pass. The three house lines carry the note above.
- 12-28 21:50 The master tested for lost punch with five builds, each with one step removed: none is at fault, the lift is the price of loudness. No change.
- 12-28 21:45 The starters held to the records by the doctor, proven on the old starters (two faults each) and the new (none).
