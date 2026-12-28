# Listener: ears that can talk (`tools/listener.py`)

Goal: an open audio-language model (audio + a question in, words out) that says whether a vocal sounds like a real person singing and what is off, checked against the person's ratings before anyone leans on it.

**Paused here** (the machine's compute went to training the studio's own singing model). One model ran, and it is not good enough to steer by. The model most likely to be good was never run.

## Agreement with the person (the number that matters)

LFM3-Audio 2B, the only model that ran. The run over the auditions page was stopped at 17 of the takes (alphabetical: `built-voice`, `neural-singer`, `own-model`, one `reference`), all 17 rated. Spearman rank agreement with the stars, 1.00 = same order:

| Part | Agreement | Mean at 1 star | 2 | 3 | 4 | 5 (one take) |
| --- | --- | --- | --- | --- | --- | --- |
| "sounds human" number | +0.35 | 66 | 82 | 81 | 85 | 82 |
| open questions | +0.43 | 0.67 | 0.79 | 0.90 | 1.00 | 0.85 |
| 1-5 rating question | +0.36 | 0.00 | 0.48 | 0.33 | 0.41 | 0.44 |
| a/b against a real singer | none | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |

That is weak, on a partial set with a single 5-star take. It heard SoulX-Singer f1 ("very robotic", 2 stars) as 99 of 100 and the one real singer as 82. Its sentences did not match the person's notes once: where they wrote "end note hold is too monotone and SLIGHTLY robotic" it wrote "delivered in a slow, drawn-out, and melodic manner"; for "very robotic" it wrote "delivered in a slow, drawn-out manner". It never used the words robotic, static or sped up on a take the person described that way. The other 20-odd takes (`reskinned`, `song-model`, `steering`, `voices`, rest of `reference`) were not heard.

## Real singers against built voices (LFM3)

38 real studio singers (`singers/*.wav`), 5 renders of the formant voice (`sounds/first/{solo,low,stack}-v1-1.wav`, `auditions/built-voice/*.wav`), 6 controls (macOS `say` in four voices, two sawtooth tones). Chance that a real singer outscores a file of the group, 0.50 = coin toss:

| Group | open | rating | a/b beep-joined | a/b two clips |
| --- | --- | --- | --- | --- |
| formant voice (n=5) | 0.59 | 0.84 | 0.50 | 0.66 |
| speech and sawtooth (n=6) | 0.99 | 0.89 | 0.50 | 0.39 |

Labels with the ranges now in `BUILT_IN` (set from these same files, so this is the flattering case, not a held-out test):

| Truth | HUMAN | UNSURE | SYNTHETIC |
| --- | --- | --- | --- |
| real singers (38) | 30 | 8 | 0 |
| formant voice (5) | 1 | 2 | 2 |
| speech and sawtooth (6) | 1 | 0 | 5 |

- It knows singing from text-to-speech and from a bare oscillator. It does not reliably know a real singer from the formant voice the person called "insanely robotic": on the plain question "real human or synthetic?" it said human to all five renders.
- **The a/b forced choice is not more reliable than the open question; on this model it is worthless.** It answers "first" to "which is real" and "second" to "which is fake" whatever it hears, so with both orders balanced every file is exactly 0.50. Handing it two separate clips instead of one joined by a beep made no difference.
- The 1-5 rating separated the formant voice best (0.84), but 9 of 38 real singers also got under half, and n=5.
- Complaints are generic and often about the words, not the sound: 16 distinct sentences over 38 real singers, most of them "The repetition of 'merrily' is unnatural and weak"; for the formant voice "The vocal is strained and unsteady".
- Speed and memory: 4 s to load, about 5 s a file with `--ab 1`, 12 s with the default 3 a/b rounds, about 2.5 GB.

## What is on disk (`models/listener/`, never committed)

| Path | State |
| --- | --- |
| `.venv` | Python 3.12, `mlx-audio==0.6.13`, mlx 0.33. Complete (0.5 GB) |
| `w/LFM3-Audio-2B-MLX-8bit/` | complete, 2.3 GB, `model.safetensors` sha256 checked against the hub (`eb5933d8…c363d`). Key `lfm3` |
| `w/MOSS-Music-8B-Thinking-4bit/` | **incomplete**: 3.7 of 6.0 GB, as 8 MB pieces inside `FILE.parts/` folders, nothing joined yet. Key `moss` |
| Qwen2-Audio 7B 4-bit (6.6 GB, key `qwen2`) | not downloaded |
| `controls/*.wav` | the speech and sawtooth controls |
| `runs/calib-lfm3.json`, `.log` | full calibration, every answer to every phrasing |
| `runs/auditions-lfm3.json`, `.log` | the 17 audition takes heard |

Nothing of mine is running: downloads and runs were stopped.

## What ran and what did not

- Ran with LFM3: `hear`, `verdict`, `calibrate` (49 files), `agree` (17 files, stopped), `setup` (resume and join verified by checksum).
- Not run with a real model after its last edit: `compare` (never), `hear` (ran before a small refactor). Both were walked end to end with a stand-in model that returns random odds, so they do not crash, but nobody has read a real `compare`.
- `Moss` class: written from the mlx-audio source, never executed. `Qwen2` class: same, never executed.
- Not done from the original brief: verdicts on `~/Downloads/voice checkpoint*.wav` and on the takes in `reskinned`, `song-model`, `steering`, `voices`; a second and third model; any held-out check of thresholds.

## To pick it up again

Finish the MOSS-Music download, which resumes from the pieces on disk: `LISTENER_THREADS=12 python3 tools/listener.py setup moss` (about 2.3 GB to go; safe to kill and rerun; done when `models/listener/w/MOSS-Music-8B-Thinking-4bit/` has `config.json` and no `.parts` folder; `shasum -a 256 model.safetensors` must be `17560d5e601103ec84981673692f69602ed78ffeea07b522d731649cc9711a44`). Then `python3 tools/listener.py hear singers/f1.wav --model moss` and the same on `sounds/first/solo-v1-1.wav`, and fix the `Moss` class if it breaks: it is a thinking model, so check that an answer really starts after `Moss.pre` (`<think>\n\n</think>\n\n`) and not with another `<think>`. Then the two runs that decide whether it is worth anything, in the background: `python3 tools/listener.py agree --model moss --out models/listener/runs/auditions-moss.json` (all audition takes against the stars; it prints rank agreement per part) and `python3 tools/listener.py calibrate --model moss --out models/listener/runs/calib-moss.json`. To finish the LFM3 table without redoing the 17: `python3 tools/listener.py agree --model lfm3 --ab 1 --reuse models/listener/runs/auditions-lfm3.json --out models/listener/runs/auditions-lfm3.json`. If MOSS's agreement is under about +0.6 or its a/b sits at 0.50, say so here and try `qwen2`; do not reword questions until a model looks useful. Whatever earns trust: put its ranges in `BUILT_IN` and rewrite its line in `TRUST` in `tools/listener.py`, then document the command in GUIDE.md and `vocals.md` and wire it into `./nightingale` (not done: the tool has not earned it).

## How the verdict is made

- **open**: eight ways of asking "person or machine" (both word orders, yes/no in both polarities, lettered choices swapped). No sampled text: the model's probability for each answer word is read from its next-token logits, so every phrasing gives a number from 0 to 1 and a taste for "yes" or "A" shows up once on each side.
- **rate**: "rate how natural, 1 to 5", as the expected value of the digit.
- **ab**, **ab2**: the file and a real singer from `singers/` (never the same singer), cut to the same length and loudness, once joined with a beep and once as two clips, in both orders, asked "which is the real one" and "which is the fake one". A real singer should land near 0.5, a robot near 0.
- **complaint**: one generated sentence.
- The 0-100 number places each trusted part between where built voices and real singers landed (`BUILT_IN`, or `models/listener/calib-MODEL.json`); HUMAN from 65, SYNTHETIC to 35.
- Every command prints the model's line from `TRUST` first, so a verdict always arrives with what the calibration showed.

## Models considered

All through `mlx-audio` on Apple silicon (no torch, fits in memory beside other work):

| Model | Size | Why / why not |
| --- | --- | --- |
| MOSS-Music 8B Thinking, 4-bit | 6.0 GB | trained on music, answers questions about a clip, takes several clips, marks time. First choice; not yet run |
| LFM3-Audio 2B, 8-bit | 2.5 GB | small and quick; speech-first. Ran: see above |
| Qwen2-Audio 7B Instruct, 4-bit | 6.6 GB | the older general baseline; 30 s limit. Not fetched |
| Ming-3.0 audio tiny 4-bit | 8.8 GB | too big for the line that day |
| Audio Flamingo 3, MiDashengLM | not on ModelScope under the names tried | not pursued |
| Gemma 3n / 4 audio | speech encoder, not expected to describe timbre | not pursued |

## Downloading

Hugging Face was blocked for most of the session and hf-mirror.com redirected to it. ModelScope carries the same MLX repositories under the same names: file list at `https://www.modelscope.cn/api/v1/models/REPO/repo/files?Revision=master&Recursive=true`, bytes at `https://www.modelscope.cn/models/REPO/resolve/master/PATH` with `Range` headers. `listener.py setup KEY` does this in 8 MB pieces and joins them at the end; `LISTENER_HUB=hf` uses the hub instead. Speed is per connection on a shared line, so `LISTENER_THREADS` matters (24 gave about 3 MB/s).
