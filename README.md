# Nightingale

**A music studio you run by talking to your coding assistant.** Say "deeper bass in the second drop, and let me hear it". The assistant edits the song, renders it in a couple of seconds and plays that spot back to you.

![The studio page showing the arrangement of a house track](docs/studio.png)

## Why it exists

Music software is built around the mouse. Getting an idea out of your head means knowing which of a thousand knobs to turn, and by the time you find it the idea has often gone.

The best producers often work the other way round: they listen, say what they feel, and someone else turns the knobs. Nightingale gives you that second person. You bring the taste. A coding assistant that already reads files, runs commands and holds a conversation does the engineering.

A mockingbird copies songs. A nightingale sings its own, all night.

## What's cool about it

- **The song is a text file.** Drums, bass lines, vocals, arrangement and mix live in one readable `.song` file. An assistant can change any detail precisely, and git gives a track a history like code.
- **We build our own sounds.** Every kick, clap and hat is a short text recipe. Ask for "a kick like a door closing in a big house", hear eight versions, say "number 3, but drier".
- **It's made to not sound machine-made.** Hits switch between several takes, players push and drag, patterns change as they loop. A check measures how much the track repeats and compares it with a record you love.
- **The voices are real people.** Record yourself and keep the breath and grain, or search public-domain readings by word and drop in a line, timed so the right syllable lands on the beat.
- **Tracks are made for a moment in the set.** Warm-up, the middle of a hype set, peak or closing decides the energy and the breaks. A check complains when there are too many parts or a drop doesn't jump.
- **It knows where you are listening.** "Make this part darker" needs no further explanation.
- **It's fast.** A small C engine renders and masters a four-minute track in about a second on a recent Mac.
- **It travels.** The master keeps the bass mono and the peaks safe, and you can preview a phone, laptop, car or mono club.
- **It leaves whenever you want.** Every render is a tagged AIFF. One command packs stems, MIDI, sounds and settings for Ableton, FL Studio or any other DAW.
- **It stays on your machine.** Rendering, voices and speech recognition run locally. Your messages go to whichever assistant you use.

## How it works with Claude Code and other coding tools

There is no plugin, API key or chat window to set up. Nightingale is a folder with a guide, a command line and a page, and any assistant that can read files and run shell commands can operate it.

    you talk ──> coding assistant ──> edits songs/my-track.song
                       │                        │
                       │ ./nightingale now      │ ./nightingale render
                       │ (what are you hearing) ▼
                       └────────────── studio page plays it back ──> you listen

1. **It learns the studio by itself.** Claude Code loads `CLAUDE.md` when it starts in this folder. Tools that follow the `AGENTS.md` convention read that instead. Both lead to the skill in [.claude/skills/nightingale](.claude/skills/nightingale/SKILL.md), which teaches an agent how to produce: composing, sound design, vocals, mixing, honest critique, and a running log of your taste. [GUIDE.md](GUIDE.md) has every command and the song format. For any other tool, say "read AGENTS.md first".
2. **It acts through one command.** `./nightingale` renders, plays, loops, solos, builds sounds, casts voices, compares versions, undoes, measures and exports.
3. **It answers with sound.** Each change plays on the page, followed by a question or two versions to choose from.

Dictation works well for the talking part: any speech-to-text app that types into your terminal will do.

Things to say (many more in [prompts.md](.claude/skills/nightingale/prompts.md)):

- "Start a techno track called night bus."
- "This part drags. Take the pad out and bring the hats in earlier."
- "I just recorded something. Auto-tune it and put it in the breakdown."
- "Give me two versions of that bass line."
- "Make me a hi-hat from scratch. Sandy, not metallic. Give me six."
- "Tell me what's generic about this, worst first, then fix the worst one."
- "Pack the drums up for Ableton."

## Setup (macOS)

You need [Bun](https://bun.sh), [uv](https://docs.astral.sh/uv/) and ffmpeg. Setup downloads about 350 MB, including a free library of drum recordings. Speech recognition and the performing voices download on first use; the voices add about 5 GB and need Apple silicon.

    ./setup.sh
    ./nightingale open

Then start your assistant in this folder and tell it what you want to hear.

The C code builds with [FTLC](https://github.com/rysana-os/ftlc) if it is installed, and with the system compiler if not.

## What each part does

| Path | What it does |
| --- | --- |
| `nightingale` | The command line. Each studio action is one command. |
| `.claude/skills/nightingale/` | The skill: how to make good, original music here, and what you like. |
| `GUIDE.md` | The reference: commands and song format. |
| `CLAUDE.md`, `AGENTS.md` | Point coding tools to the skill and guide. |
| `songs/` | Your tracks, one text file each. |
| `starters/` | House, techno and dubstep tracks to begin from. |
| `recipes/` | Our own drums and one-shots, as text. |
| `engine/tt.c` | The engine: synths, drums, recordings, feel, effects, mixing and mastering. |
| `forge.py` | The sound lab: builds, varies and measures recipes. |
| `sounds.py` | The library: fetches free recordings, adds yours, chops audio into kits. |
| `voice.py` | Vocals: trims, tunes and times recordings, reads words and melodies from them. |
| `people.py`, `people/` | Real readers: finds public-domain recordings, writes down every word, and searches them. |
| `act.py`, `cast/` | Synthetic sketch voices. |
| `listen.py` | The ears: measures references, repetition, bass depth and speaker playback. |
| `pack.py` | Export: sounds, instruments, MIDI and settings for other software. |
| `server.ts`, `web/index.html` | The studio page: arrangement, playback, auditions and recording. Only reachable from your own machine. |
| `doctor.py` | Fails if a tool or setting is missing from the docs. |
| `refs/` | Measurements of reference tracks. Numbers only. |

`build/` (renders and saved versions), `takes/` (recordings), `sounds/` and `models/` stay out of git, except performances a song needs.

## A song file

    title First Light
    key A minor
    bpm 126

    track kick kick  gain=-3 tune=52
    track hat  hat   gain=-6
    track bass synth gain=-6 wave=square sub=1 cut=200 duck=0.9
    track conga kit  set=conga gain=-9 loose=10

    pattern k kick x...x...x...x...
    pattern h hat  ..o...o...o...o.
    pattern b bass . . A1 . . A1 . A1 . . C2 . . G1 A1 .
    pattern c conga . . low? . highm . high . . low . highm%60 . high . high?/2

    section intro 8 k h[gain=-12>0]
    section drop 16 k h b[lp=300>6000] c[swap=0.2]

Sixteen steps make a bar. Square brackets sweep a setting across a section: here the hats fade in and the bass opens up. The congas are real recordings, played up to 10 ms loose, with one hit that lands 60% of the time and another every second bar. The full format is in [GUIDE.md](GUIDE.md).

## Good to know

- The assistant can measure a track but cannot hear it. You are the ears.
- There is a sketch voice for trying out words. It sounds synthetic and is not meant for finished tracks.
- The free readers speak; they do not sing. Your own voice is always the better starting point.
- `./nightingale export` makes a package of parts, not a native Ableton or FL Studio project file. `START HERE.txt` inside has the steps.

## Built with

[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) through [mlx-audio](https://github.com/Blaizzy/mlx-audio), [Kokoro](https://github.com/thewh1teagle/kokoro-onnx), [Praat](https://github.com/YannickJadoul/Parselmouth) for pitch and timing, the [WORLD](https://github.com/mmorise/World) vocoder, [librosa](https://librosa.org) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
Readings from [LibriVox](https://librivox.org), public domain. *Sin Dormir* uses the [Song of Songs](https://archive.org/details/elcantardeloscantares_rva_1807_librivox), read by Joyfull. Recordings from the [Versilian Community Sample Library](https://github.com/sgossner/VCSL) and [Sonic Pi](https://github.com/sonic-pi-net/sonic-pi), both public domain.
