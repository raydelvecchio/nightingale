# Nightingale

**A toolkit that lets a coding agent produce EDM on your computer, with you in the loop.** You say what you want to hear. The agent writes the drums, designs the basses, arranges, mixes and plays it back. You react.

![The studio page showing the arrangement of a dubstep track](docs/studio.png)

> **This is for agents to use, not people.** There are no knobs, menus or tutorials for you to learn. Clone it, open it with a coding agent such as [Claude Code](https://claude.com/claude-code), and talk. The agent reads all the instructions itself.

## Use it

You need a Mac with [Bun](https://bun.sh), [uv](https://docs.astral.sh/uv/) and ffmpeg, and a coding agent that can run commands.

    git clone https://github.com/raydelvecchio/nightingale
    cd nightingale
    claude

Then say something like:

> Set this up, then make me a dubstep track for the peak of my set.

That's all you need to know. The agent installs what it needs (about 100 MB), opens a page that plays the track, and asks what you think.

## What to say

Say what you feel, the way you would to a producer sitting next to you. Dictation works well.

- "Deeper bass in the second drop, and let me hear it."
- "This is for the middle of a hype set. Don't let the energy drop."
- "Make me a growl that sounds like it's chewing. Give me six."
- "Too much going on. Take half of it out."
- "I just recorded something on the page. Use it before the drop."
- "What's the most generic thing about this? Fix that."
- "Put the finished file in my Downloads."
- "Pack everything up for Ableton."

You are the ears: the agent can measure a track but cannot hear it. If something is off, just say so.

## What it can do

- **House, techno, dubstep and melodic bass** from complete starter tracks, or anything else from an empty file.
- **Wubs, growls, talking basses, screeches, lasers** from its own bass engines.
- **Drums from scratch.** Ask for a kick like a door closing in a big house, hear eight, pick one.
- **Real instruments and real voices**: piano, tenor sax, percussion, your own recordings and public-domain readers.
- **A guide vocal from one command.** Give it words. It writes them as a line in the track's tempo and key, a singing model performs it, and the line stays in the song as text you can change. It is a guide to judge an idea by, not a finished vocal.
- **Learns from your record collection.** Point it at a folder of released tracks and it measures what they do, from the loudness of a drop to how an 8-bar phrase ends and where the voice sings. It keeps numbers only, and holds every new track against them.
- **Instant mute and solo**: click a part on the page and it changes as you click.
- **Honest checks** for repetition, muddy mixes, weak drops, and how it holds up on a phone, laptop, car or club system.
- **Fast.** A four-minute track renders and masters in about a second or two on a recent Mac.
- **Yours to take.** Every render is an AIFF ready for DJ software. One request packs stems, MIDI, sounds and settings for Ableton, FL Studio and others.
- **Local.** Rendering, recording and speech recognition run on your machine, and your songs and recordings stay out of git. Your messages go to whichever agent you use.

It makes prototypes. Check the rights to any sample or voice before you release a track; the agent notes where each one came from.

## For agents

Read [AGENTS.md](AGENTS.md). It is the map of this repository: setup, which file to read for which job, and where everything is.

## Built with

[FTLC](https://github.com/rysana-os/ftlc) as the fallback compiler when installed, [WORLD](https://github.com/mmorise/World), [librosa](https://librosa.org) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Recordings from the [Versilian Community Sample Library](https://github.com/sgossner/VCSL) and [Sonic Pi](https://github.com/sonic-pi-net/sonic-pi), both public domain. Interface font: [Inter](https://rsms.me/inter/), under the [Open Font License](web/inter-license.txt). Recordings of trained singers come from [VocalSet](https://zenodo.org/records/10200775) (CC BY 4.0).
