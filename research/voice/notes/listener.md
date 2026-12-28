# Listener: ears that can talk (`tools/listener.py`)

Goal: an open audio-language model (audio + a question in, words out) that says whether a vocal sounds like a real person singing and what is off. It must be checked against the person's ratings before anyone leans on it.

## State (update this block at every save)

- `tools/listener.py` is written and parses; **no model has run yet** (weights still downloading).
- Environment: `models/listener/.venv` (Python 3.12, `mlx-audio==0.6.13`, mlx 0.33). Built with `uv venv models/listener/.venv --python 3.12` and `uv pip install --python models/listener/.venv/bin/python mlx-audio==0.6.13 soundfile numpy scipy`. `python tools/listener.py setup [moss|lfm3|qwen2]` does the same and fetches weights.
- Weights go to `models/listener/w/NAME/`. Downloads resumed 22:10 with `LISTENER_THREADS=12 python3 tools/listener.py setup lfm3` and `... setup moss` (each resumes from the `FILE.parts/` pieces already on disk; rerun the same command after any drop). A model is complete when its folder has `config.json` and no `.parts` folders:
  - `LiquidAI/LFM3-Audio-2B-MLX-8bit` (2.5 GB), key `lfm3`
  - `mlx-community/MOSS-Music-8B-Thinking-4bit` (6.0 GB), key `moss`, the main candidate: trained on music, answers questions about a clip, has time markers
  - not started: `mlx-community/Qwen2-Audio-7B-Instruct-4bit` (6.6 GB), key `qwen2`; its `logits()` in listener.py is a stub to finish if it is ever fetched

## Which models were considered

All through `mlx-audio` on Apple silicon (the only route that needs no torch and fits in memory next to other work):

| Model | Size | Why / why not |
| --- | --- | --- |
| MOSS-Music 8B Thinking, 4-bit | 6.0 GB | music-specialised question answering and lyrics; accepts several clips in one prompt; first choice |
| LFM3-Audio 2B, 8-bit | 2.5 GB | small, quick to fetch, takes several clips; speech-first, so expected weaker on timbre |
| Qwen2-Audio 7B Instruct, 4-bit | 6.6 GB | the older general baseline; 30 s limit |
| Ming-3.0 audio tiny 4-bit | 8.8 GB | too big for this line |
| Audio Flamingo 3, MiDashengLM | not on ModelScope under the names tried | skipped |
| Gemma 3n / 4 audio | speech encoder (USM), not expected to describe timbre | skipped |

## Downloading (Hugging Face is blocked here; hf-mirror.com now redirects to it, so it is no use either)

ModelScope works: file list at `https://www.modelscope.cn/api/v1/models/REPO/repo/files?Revision=master&Recursive=true`, bytes at `https://www.modelscope.cn/models/REPO/resolve/master/PATH` with `Range` headers. `listener.py setup KEY` has a resumable ranged downloader built in (8 MB pieces in `FILE.parts/`, joined at the end; safe to kill and rerun).

## How the verdict is made (so a bad model cannot look good by accident)

- **open**: nine ways of asking "person or machine" (both word orders, yes/no in both polarities, A/B letters swapped, a 1-5 rating). Not sampled text: the model's own probability for each answer word is read from its next-token logits, so every question gives a number from 0 to 1 and a bias toward "yes" or "first" cancels.
- **a/b**: the file and a real singer from `singers/` (never the same singer), each cut to the same length and loudness, joined with a beep, in both orders, asked "which is the real one" and "which is the fake one". A real singer should come out near 0.5, a robot near 0.
- **complaint**: one generated sentence.
- `calibrate` runs all of that over known real and known built files, prints separation (AUC) for each part, and only then are thresholds set.

## Test material

- real: `singers/*.wav` (38), `auditions/reference/*.wav`
- built formant voice: `sounds/first/{solo,low,stack}-v1-1.wav`, `~/Downloads/voice checkpoint*.wav`, `auditions/built-voice/*.wav`
- controls made for this test, in `models/listener/controls/` (not committed; remake with macOS `say -o FILE --data-format=LEI16@22050` in voices Samantha, Fred, Daniel, "Good News", and a 6 s sawtooth at 220 Hz plus one stepping through three notes)
- neural and others: `auditions/*/*.wav`
- the person's ratings: `auditions/ratings.json` (1 robot to 5 person). So far: real singers 5, 5; formant voice 1, 2; DiffSinger chiaki 3, 3, 1; real singer through a vocoder 1.

## Results

None yet.

## Next steps, in order

1. When `models/listener/w/LFM3-Audio-2B-MLX-8bit/config.json` exists with no `.parts` folders left: `python tools/listener.py hear singers/f1.wav --model lfm3`, then the same on `sounds/first/solo-v1-1.wav`. Fix whatever breaks in the `Lfm3` class.
2. Same for `moss` when it lands. Check that the answer really starts where `Moss.pre` says (a thinking model may open with `<think>`).
3. `python tools/listener.py calibrate --model KEY --out FILE.json` in the background over real, built, controls, neural. Read the separation numbers. If open and a/b are both near 0.50, say so here and move to the next model.
4. `verdict` on every `auditions/*/*.wav`, table here next to the person's stars.
5. Put measured ranges in `BUILT_IN` in listener.py so `verdict` gives calibrated numbers without a calibration file.
