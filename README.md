# Nightingale

A music studio you talk to. Say what you want to hear, and an assistant writes the track, renders it and plays it back.

- Songs are plain text files, from house to techno to dubstep.
- A small C renderer plays every synth and drum and masters the mix, about two seconds for a four-minute track.
- Record a vocal idea and get it back tuned, re-sung by another voice, or turned into a synth line.

## Setup (macOS)

    ./setup.sh
    ./nightingale open

Needs [Bun](https://bun.sh), [uv](https://docs.astral.sh/uv/) and ffmpeg. The C code builds with [FTLC](https://github.com/rysana-os/ftlc) if it is installed, or the system compiler.

Everything works from the command line. [GUIDE.md](GUIDE.md) has the commands and the song format.

Built with [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) voices, the [WORLD](https://github.com/mmorise/World) vocoder, [librosa](https://librosa.org) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Recordings, renders and models stay on your machine and out of git.
