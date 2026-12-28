# Steering sung vocals (`tools/steer.py`)

Running notes. A fresh agent can continue from this file alone. Last update: 2026-12-27 22:40.

## What this is for

The person asked for vocals that are steerable and sit in a track: on the song's tempo, key, swing and groove, with the voice placed where a producer would place it. `tools/steer.py` works on score text, rendered audio and song files, so it serves every engine (`tools/neural.py`, `tools/own.py`). It never edits those files.

## Limits on this computer (set by the person, 22:36)

- One compute process at a time, at most 2 CPU threads, `nice -n 10`, under 3 GB of memory.
- Short renders only (a 4-bar hook, not whole songs). Before launching anything: `memory_pressure | tail -1`, wait if free memory is under 30%.
- Speech-to-text only when a check needs it, never in a loop.
- The hand-built formant voice (`./nightingale vocal`) and the song model are ended: the engines are neural (the bar) and own (the main bet).

`steer.py` caps its own threads at 2 and runs the engines capped as well.

## State

Being built. Sections below are filled in as each command is proven.

## Requests

(none yet)
