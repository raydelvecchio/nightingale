# Listener: ears that can talk (`tools/listener.py`)

Goal: an open audio-language model (audio + a question in, words out) that says whether a vocal sounds like a real person singing and what is off. It must be checked against the person's ratings before anyone leans on it.

## State (update this block at every save)

- `tools/listener.py` runs end to end with **LFM3-Audio 2B** (`--model lfm3`, weights complete and checksum-verified in `models/listener/w/LFM3-Audio-2B-MLX-8bit/`): `hear`, `verdict`, `compare`, `agree`, `calibrate` all work. 4 s to load, about 5 s a file with `--ab 1`, 12 s with the default 3 rounds.
- **MOSS-Music 8B** (`--model moss`, default) is still downloading: rerun `LISTENER_THREADS=12 python3 tools/listener.py setup moss` after any drop; complete when `models/listener/w/MOSS-Music-8B-Thinking-4bit/` has no `.parts` folder. Then check `shasum -a 256 model.safetensors` = `17560d5e601103ec84981673692f69602ed78ffeea07b522d731649cc9711a44`. It has not run yet; the `Moss` class is untested.
- Environment: `models/listener/.venv` (Python 3.12, `mlx-audio==0.6.13`, mlx 0.33). `python3 tools/listener.py setup [moss|lfm3|qwen2]` builds it and fetches weights from ModelScope in resumable ranged pieces.
- Run outputs are kept in `models/listener/runs/` (not committed): `calib-MODEL.json/.log`, `auditions-MODEL.json/.log`.
- First findings on LFM3 (three files only, full calibration running):
  - The forced choice a/b is **useless on LFM3**: it answers "first" to "which is real" and "second" to "which is fake" whatever it hears, with a beep-joined clip and with two separate clips, so with both orders balanced every file lands on exactly 0.50.
  - Asked alone it called a sawtooth and macOS `say` synthetic, but called the formant voice human on 8 of 9 phrasings. Only the 1-5 rating separated it (real 5, formant voice 1).
  - Its sentences are generic ("The vocal is monotone and lacks emotional expression").
- Not started: `mlx-community/Qwen2-Audio-7B-Instruct-4bit` (6.6 GB), key `qwen2`; its `logits()` in listener.py is a stub.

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

1. Read `models/listener/runs/calib-lfm3.log` (bottom: separation per part) and put the table under Results. If it is not there, rerun: `python3 tools/listener.py calibrate --model lfm3 --ab 1 --out models/listener/runs/calib-lfm3.json > models/listener/runs/calib-lfm3.log`.
2. `python3 tools/listener.py agree --model lfm3 --ab 1 --out models/listener/runs/auditions-lfm3.json > models/listener/runs/auditions-lfm3.log`: verdict on every `auditions/*/*.wav` and rank agreement with `auditions/ratings.json`. Table under Results.
3. When MOSS is complete: `python3 tools/listener.py hear singers/f1.wav` and on `sounds/first/solo-v1-1.wav`; fix the `Moss` class if needed (check the answer starts where `Moss.pre` says: a thinking model may open with `<think>`). Then steps 1 and 2 with `--model moss` and the default 3 rounds.
4. Whichever parts separate real from built and agree with the stars: write their ranges into `BUILT_IN` in listener.py (format `{part: [built, real, weight]}`) so `verdict` is calibrated. If nothing separates, say so plainly here and in the docstring.
5. Compare the written complaints with the person's notes ("roboticy", "staticy", "end note hold is too monotone", "sounds sped up").
