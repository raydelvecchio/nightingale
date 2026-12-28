# Muse: generated sung vocals (tools/muse.py)

Working notes, newest state first. A fresh agent can continue from this file alone.

## What runs (2026-12-27)

- **ACE-Step 1.5 turbo** (2B DiT, 8 steps) runs locally on Apple Silicon: DiT on MLX, VAE/text encoder on MPS. 32 GB machine, no problems.
  About 11 s per 20 s take once warm (batch of 2); first call adds about 30 s of MLX compile; model load about 20-40 s.
- Everything lives in `models/muse/` (gitignored): `.venv` (Python 3.12, 1.6 GB), `ACE-Step-1.5/` (git clone, installed editable),
  `checkpoints/` (weights), `torch/` (Demucs htdemucs, 80 MB), `out/` (scratch output).
- `tools/muse.py` re-executes itself under `models/muse/.venv/bin/python`, so `python tools/muse.py ...` works from any Python.
- Separator: Demucs `htdemucs` on MPS, about 10 s for 20 s of audio including load.
- Words: faster-whisper `small` (already in the Hugging Face cache; run offline), same settings as `heard()` in tools/vocal.py, plus word times.
  It hears quiet audio badly, so muse normalises before transcribing.
- Stretch/shift: `python-stretch` (Signalsmith). Tempo/key: librosa (beat tracking fitted to a line; Krumhansl key; pYIN notes against the scale).

## Network (plane wifi)

huggingface.co times out and hf-mirror.com redirects file downloads to it, so weights come from **modelscope.cn** (same repo ids), tools from pypi/github.
ModelScope is slow per connection; a ranged parallel downloader was used (scratch `pdl.py`: 12 MB parts, 30-40 connections, then sha256 against the
ModelScope file list at `https://www.modelscope.cn/api/v1/models/ORG/NAME/repo/files?Recursive=true`). Never run two downloaders on one file: it corrupts parts.

Weights in `models/muse/checkpoints/`:
- done, sha256 verified: `vae/`, `Qwen3-Embedding-0.6B/`, `acestep-v15-turbo/` (from ModelScope `ACE-Step/Ace-Step1.5`)
- done, sha256 verified: `acestep-v15-base/` (4.79 GB, ModelScope `ACE-Step/acestep-v15-base`). Needed for lego/extract/complete (single-track vocals).
- not downloaded: `acestep-5Hz-lm-1.7B/model.safetensors` (3.7 GB, the "thinking" LM; small files are there). Without it muse runs the DiT alone (`thinking=False`).

## Commands

    python tools/muse.py make NAME "line one / line two" --style "melodic house" --voice "breathy female pop vocal" --bpm 128 --key "A minor" [--bars 4] [--n 4] [--seconds 20] [--mode acap|song|both]
    python tools/muse.py adlib NAME "yeah|oh|let's go" --voice "gritty male hype ad-libs" --bpm 128 --key "A minor" [--n 4]
    python tools/muse.py sing GUIDE.wav|SCORE.txt ["lyrics"] --voice "..." --style "..." [--strength 1.0] [--n 4] [--name SET]
    python tools/muse.py split FILE [OUT]        voice stem of any audio
    python tools/muse.py check FILE ["words"] --bpm 128 --key "A minor"

`make` writes `sounds/NAME/hook-v1-K.wav` (best first), `lineN-v1-1.wav`, `words.json`, `timing.json`.

## Measurements so far (turbo, no LM, 20 s takes, lyric "hold me close tonight / don't let go", asked 128 BPM A minor)

- Tempo: 10 takes, measured 127.2-128.3 BPM wherever the beat tracker was sure (7 of 10); the other 3 had no clear pulse. Requested BPM is respected.
- Key: 8 of 10 takes heard as A minor (others D major, G major = closely related).
- Words: only 3 of 10 takes contain a whole pass of the lyric; many takes hum or sing other syllables. So takes must be generated in numbers and ranked.
- A cappella by prompt does NOT work with turbo: every take had a full backing (the non-voice part within 0-4 dB of the mix) whatever the caption said.
  The voice has to be pulled out with the separator (second-pass bleed about -45 dB on a clean stem), or made with the base model's vocals-only tasks.

## Guide-driven cover (turbo, `task_type="cover"`, source `sounds/grid/hook-v1-1.wav` padded to 6 bars, 2 seeds each)

Experiment scripts and outputs are in `models/muse/exp/` (`exp2.py`, logs, `out/g-*-voc.wav`), because the scratchpad was wiped once.

MLX decoder, `audio_cover_strength` sweep (melody = share of the guide's sung time within half a semitone of it, any octave):

| strength | melody | median pitch error | timing lag | words | non-voice in output |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 15%, 34% | 550, 190 cents | -40 ms | 80%, 80% | -21, -11 dB |
| 0.7 | 14%, 17% | 530, 330 cents | -50, -40 ms | 100%, 47% | -15 dB |
| 0.4 | 8%, 1% | 580, 660 cents | -180, -290 ms | 19%, 70% | -10, -36 dB |

Reading: the cover keeps **timing and phrasing** (voice sings during 90-97% of the guide's sung time, within about 40 ms) and mostly the words,
and the output is **almost a cappella** (a solo-vocal source gives a solo-vocal result), but it does **not keep the notes**: the 5 Hz semantic codes carry rhythm, not exact pitch.
`cover_noise_strength` (start the diffusion from the guide's own latents, which is what should keep pitch) is ignored by the MLX decoder;
it only exists in the PyTorch decoder, so `muse.py` loads PyTorch/MPS (`use_mlx_dit=False`) when `--noise` > 0. That sweep is running next.
`models/muse/checkpoints/acestep-v15-base/model.safetensors` is complete and sha256-verified (base model: lego / extract / complete).

## Next steps

1. Guide-driven cover test (`muse.py sing`): source = exact guide vocal (`sounds/grid/hook-v1-1.wav`, 128 BPM A minor, first word on beat 4), sweep `audio_cover_strength`
   and `cover_noise_strength`; measure melody agreement (pYIN), words, timing lag. Save "muse test - guided ....wav" to the Downloads folder.
2. When the base model is in: lego/extract "vocals" (single-track voice, no separation) and a vocal over an existing instrumental (`build/SONG/mix.wav`).
3. Download the LM and compare word accuracy with `thinking=True`.
4. Run the proof: `make` a 4-bar hook + `adlib`, report words / tempo / key / bleed.
