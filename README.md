# Nightingale

**A music studio you run by talking to your coding assistant.** Say "deeper bass in the second drop, and let me hear it". The assistant edits the song, renders it in a couple of seconds and plays that spot back to you.

![The studio page showing the arrangement of a house track](docs/studio.png)

## Why it exists

Music software is built around the mouse. Getting an idea out of your head means knowing which of a thousand knobs to turn, and by the time you find it the idea has often gone.

The best producers often work the other way round: they listen, say what they feel, and someone else turns the knobs. Nightingale gives you that second person. You bring the taste. A coding assistant that already reads files, runs commands and holds a conversation does the engineering.

A mockingbird copies songs. A nightingale sings its own, all night.

## What's cool about it

- **The song is a text file.** Drums, bass lines, vocals, arrangement and mix all live in one readable `.song` file. An assistant can change any detail precisely, and git gives you the history of a track like the history of code.
- **It's fast.** A small C program plays every drum and synth and masters the result. A four-minute track renders in a couple of seconds, so you can try things mid-conversation.
- **It knows where you are listening.** The studio page reports the bar, section, loop and markers. "Make this part darker" needs no further explanation.
- **Your voice is an instrument.** Record an idea over the track, then have it tuned, sung by another voice with your melody and timing, or turned from a hum into a synth line.
- **It has measuring ears.** It can measure a track you admire (tempo, energy, tonal balance) and show how far your mix is from it. It saves numbers only, never the audio.
- **It stays on your machine.** Rendering, voices and speech recognition all run locally. Your recordings are never put in git. Your messages go to whichever assistant you use.

## How it works with Claude Code and other coding tools

There is no plugin, API key or chat window to set up. Nightingale is a folder with a guide, a command line and a page, and any assistant that can read files and run shell commands can operate it.

    you talk ──> coding assistant ──> edits songs/my-track.song
                       │                        │
                       │ ./nightingale now      │ ./nightingale render
                       │ (what are you hearing) ▼
                       └────────────── studio page plays it back ──> you listen

1. **It learns the studio by itself.** Claude Code loads `CLAUDE.md` when it starts in this folder. Tools that follow the `AGENTS.md` convention read that instead. Both lead to [GUIDE.md](GUIDE.md), which has the working loop, every command and the song format. For any other tool, say "read GUIDE.md first".
2. **It acts through one command.** `./nightingale` renders, plays, loops, solos, compares versions, undoes, measures and exports.
3. **It answers with sound.** Each change plays on the page, followed by a question or two versions to choose from.

Dictation works well for the talking part: any speech-to-text app that types into your terminal will do.

Things to say:

- "Start a techno track called night bus."
- "This part drags. Take the pad out and bring the hats in earlier."
- "I just recorded something. Auto-tune it and put it in the breakdown."
- "Give me two versions of that bass line."
- "How does the low end compare to the reference?"

## Setup (macOS)

You need [Bun](https://bun.sh), [uv](https://docs.astral.sh/uv/) and ffmpeg. The first setup downloads about 350 MB of voice models. The first recording you analyse downloads a speech recognition model too.

    ./setup.sh
    ./nightingale open

Then start your assistant in this folder and tell it what you want to hear.

The C code builds with [FTLC](https://github.com/rysana-os/ftlc) if it is installed, and with the system compiler if not.

## What each part does

| Path | What it does |
| --- | --- |
| `nightingale` | The command line. Each studio action is one command. |
| `GUIDE.md` | The manual for the assistant: how to work with you, commands, song format, genre notes. |
| `CLAUDE.md`, `AGENTS.md` | Point coding tools to the guide. |
| `songs/` | Your tracks, one text file each. |
| `starters/` | House, techno and dubstep tracks to begin from. |
| `engine/tt.c` | The sound: drum and synth voices, filters, echo, reverb, ducking, mixing and mastering. |
| `voice.py` | The vocals: speaks and sings lines, tunes recordings, moves a performance to another voice, reads melodies from humming. |
| `listen.py` | The ears: measures reference tracks and checks a mix. |
| `server.ts` | Connects the command line to the studio page. Only reachable from your own machine. |
| `web/index.html` | The studio page: arrangement, playback, muting, A/B switching and recording. |
| `refs/` | Measurements of reference tracks. |

`build/` (renders and saved versions), `takes/` (your recordings) and `models/` stay out of git.

## A song file

    title First Light
    key A minor
    bpm 126

    voice hook by=em_alex beats=2 notes=A2,C3 | sin dormir

    track kick kick  gain=-3 tune=52
    track hat  hat   gain=-6
    track bass synth gain=-6 wave=square sub=1 cut=200 duck=0.9
    track vox  vox   gain=-3 dly=0.2

    pattern k kick x...x...x...x...
    pattern h hat  ..o...o...o...o.
    pattern b bass . . A1 . . A1 . A1 . . C2 . . G1 A1 .
    pattern v vox  hook .*15 | .*16

    section intro 8 k h[gain=-12>0]
    section drop 16 k h b[lp=300>6000] v

Sixteen steps make a bar. Square brackets sweep a setting across a section: here the hats fade in and the bass opens up. The full format is in [GUIDE.md](GUIDE.md).

## Good to know

- The assistant can measure a track but cannot hear it. You are the ears.
- The built-in voices are synthetic. They suit spoken and chopped club vocals better than a big sung lead.
- To finish a track elsewhere, `./nightingale export` writes the mix and separate stems for Ableton, FL Studio or any other DAW.

## Built with

[Kokoro](https://github.com/thewh1teagle/kokoro-onnx) voices, the [WORLD](https://github.com/mmorise/World) vocoder, [librosa](https://librosa.org) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
