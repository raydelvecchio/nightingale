# The cast: reference voices for the singing engines (tools/cast.py)

Working notes, newest state first. A fresh agent can continue from this file alone. Paths are repo-relative.

## What this is

Every zero-shot singing route (`tools/skin.py` Seed-VC, `tools/neural.py` SoulX-Singer, `tools/own.py`) needs a reference voice: a few clean, dry seconds that say who is singing.
`tools/cast.py` makes and manages them. A voice is a folder `cast/NAME/` (gitignored): `ref.wav` (44.1 kHz mono), `ref.native.wav` (the rate it was made at), `embed.npy` (CAM++ speaker embedding), `voice.json` (description, how it was made, measurements).

## State (2026-12-27, 22:40)

All commands exist in `tools/cast.py` (`python tools/cast.py ...`; it re-executes itself under `models/cast/.venv/bin/python`). Tested so far: measure, design, list, ref, fetch vocalset. Written but not yet run end to end: fetch ears, fetch gtsinger (running in the background now), blend, invent, pick, show, compare, norms, remeasure, add, setup.

- `measure FILE`: pitch (librosa pyin: median, 5th to 95th percentile, movement), brightness (spectral tilt 2-8 kHz against 80 Hz-2 kHz, centroid, air), breathiness (harmonics-to-noise by autocorrelation, H1-H2), nasality proxy, loudness (BS.1770), and a clean-enough-to-clone verdict (noise floor, clipping, how long sound hangs after the voice stops). Checked on synthetic cases: added noise is read back within 2 dB; a dry voice falls 25 dB in 40-60 ms, with reverb (RT60 0.4 s and up) 240 ms and more, refused above 180 ms; noise floor refused under 30 dB.
- `design NAME "description" [n=6] [lang=english] [seed=0]`: Qwen3-TTS VoiceDesign (MLX, 8-bit, from the Hugging Face cache, offline) speaks a sung-friendly line; each take is tidied, measured, transcribed by Whisper (garbled takes refused), checked for one steady speaker (embedding of first half against second half), scored against what the description asks for (register, bright, breathy, rough, power), and the best clean take is kept. Stops early once two clean takes answer the description.
- `audition "description" [n=4]` then `keep SLUG NUMBER NAME`: several different options for one description (clean takes furthest apart as speakers), in `cast/_auditions/SLUG/`.
- `fetch [vocalset|ears|gtsinger] [per=N]`: real voices; `add NAME FILE "description"`: any recording. Both cut the best 6 to 13 s and refuse noisy or reverberant material.
- `blend NEW A:0.6 B:0.4`, `invent NAME [female|male]`: mix speaker embeddings of the cloning model and speak the line again.
- `list [WORDS]`, `show NAME`, `pick "description"`, `compare [NAMES]`, `norms`, `remeasure`, `ref NAME`, `remove NAME`, `setup`.
- Speaker embedding: CAM++ (`models/cast/spk/campplus.onnx`, the same model Seed-VC uses for timbre), features computed in numpy. Same singer in two takes: cosine 0.75; different people: 0.1 to 0.5.

## The cast so far

Designed (Qwen3-TTS VoiceDesign, best of 5 takes each; "lively" delivery, so register is judged against centres between talking and singing):

| name | asked for | median (5-95%) | tilt dB | HNR dB | H1-H2 dB | notes |
| --- | --- | --- | --- | --- | --- | --- |
| poppy | bright pop soprano, early twenties, American | G#4 (A#3-D5) | -7.4 | 12.5 | 3.0 | soprano, very bright |
| hazel | husky alto, late twenties, London, a little rasp | G#3 (D#3-D4) | -17.0 | 13.7 | 9.1 | low and warm; the rasp did not come out (measures soft, not rough) |
| wren | soft breathy indie voice, young woman | D#4 (B3-G#4) | -20.1 | 17.7 | 15.1 | darkest tilt and highest H1-H2 of the cast: breathy |
| gloria | powerful gospel-style belter, woman in her forties | G4 (A3-C5) | -7.8 | 13.4 | 0.7 | bright and pressed |
| marcus | smooth R&B tenor, about thirty | C4 (F#3-E4) | -15.5 | 15.9 | 5.0 | sits higher than a tenor talks; to be redone with the stricter register scoring |
| rex | gritty rock baritone, forties | F#3 (B2-D4) | -11.6 | 14.3 | -1.1 | pitch is tenor territory and grit not measured; to be redone |
| bruno | deep bass, sixties | G#2 (E2-A#2) | -14.9 | 12.2 | 0.8 | bass |
| pixie | youthful hyper-pop, teenage girl | A4 (D#4-G#5) | -4.5 | 11.9 | 4.7 | highest and brightest |

Real singers from VocalSet (`fetch vocalset`): 15 of 20 kept (vs-f1..f5, f7, f8, f9, vs-m1..m5, m7, m9); refused: m6, m8, m10, m11 (noise floor 23 to 29 dB under the voice) and f6 (reverberant). All sing the same round around E4 (women) and E3 (men), so their register label says where the clip sits, not the singer's full range. Tilt ranges from -18 dB (m7) to -3.6 dB (m2).

In `~/Downloads`: `cast - wren (soft breathy indie voice).wav`, `cast - bruno (deep bass, older man).wav`, `cast - gloria (powerful gospel belter).wav` (also on the auditions page, group "voices").

## Proof that the references work as singing timbres (tools/skin.py, Seed-VC)

`python tools/skin.py render sounds/grid/hook-v1-1.wav OUT.wav --voice cast/gloria/ref.wav` (same for wren; bruno on `sounds/grid-fast/man-v1-1.wav`). About 45 s each. Results are in `~/Downloads` as `cast - NAME singing the hook.wav`.

| output | like its reference (CAM++) | guide like the reference | nearest other cast voice | words heard (match) | pitch within 50 cents | tilt: guide -> output (reference) |
| --- | --- | --- | --- | --- | --- | --- |
| gloria on the hook | 0.76 | 0.44 | poppy 0.62 | "Hold me close tonight don't flicker till the light" (0.84) | 69% | -15.0 -> -6.4 (-7.8) |
| bruno on the man line | 0.67 | 0.17 | marcus 0.63 | all words (1.0) | 88% | -12.3 -> -12.3 (-14.9) |
| wren on the hook | 0.63 | 0.30 | pixie/poppy 0.53 | "...don't play cold till the light" (0.80) | 94% | -15.0 -> -14.6 (-20.1) |

Every output is closer to its own reference than to any other cast voice, and far closer than the guide was: the spoken references do carry over as singing timbres. Brightness follows the reference too (gloria's output is 9 dB brighter than the guide). The same person in two takes measures about 0.75, so 0.63 to 0.76 is "the same voice" by this model.
Limits seen: the output keeps the guide's notes, so bruno (a bass who talks around G#2) singing the guide's B3 is his colour in a tenor range (a render with `--shift -12` is in the scratch folder, not yet judged). Words lost a little with gloria and wren (one word each). Not yet heard by the person.

## Setup that exists on this machine

- `models/cast/.venv` (Python 3.12): `uv venv models/cast/.venv --python 3.12` then `uv pip install --python models/cast/.venv/bin/python mlx-audio==0.6.13 numpy==2.5.5 soundfile==0.14.0 librosa==1.0.1 scipy==1.18.1 kokoro-onnx==0.7.0 onnxruntime==1.32.0 pyworld==0.3.5 faster-whisper==1.2.1`
- `models/cast/spk/campplus.onnx` (28 MB) from `https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`
- Models already in `~/.cache/huggingface/hub`: `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit` (design), `...-Base-8bit` (cloning; a reference with no transcript uses the speaker embedding only, which is what blending will mix), `Systran/faster-whisper-small`. `HF_HUB_OFFLINE=1` is set by the tool.
- Speed: a take is 4 s to make when the machine is idle, 20 s when other agents are rendering. Run designs in the background.

## What the first 40 takes showed (8 descriptions, 5 takes each)

- The model follows the description loosely; pitch varies a lot between takes of one description (a "husky alto" came out with medians from D3 to C4, a "smooth tenor" from A#2 to C4). Choosing among measured takes is what makes the result match the words.
- The half-sung, energetic delivery raises pitch well above normal talking: the women sit at E4 to B4, so register words are judged against centres between talking and singing.
- Tone words do land on average: "soft, breathy" gave tilt -17 to -20 dB and H1-H2 9 to 15 dB; "powerful belter" tilt -6 to -10 dB and H1-H2 1 to 4 dB; "very bright hyper-pop" up to -4.5 dB tilt; "deep bass" down to G#2.
- All 40 takes were clean (noise floor 38 to 84 dB under the voice, endings fall in 10 to 60 ms), and Whisper heard every word in 37 of 40.

## Where real voices can be reached from this network

- huggingface.co is blocked; hf-mirror.com currently redirects to it (useless). ModelScope, GitHub and Zenodo work, slowly (shared 2 MB/s).
- EARS (107 speakers, anechoic 48 kHz, with age, sex, ethnicity, native language): `https://www.modelscope.cn/api/v1/datasets/pengzhendong/ears/repo?Revision=master&FilePath=pNNN.zip` (one 600 MB zip per speaker: read single files with byte ranges; a suffix range `bytes=-N` gives HTTP 400 there, so ask the size first). Speaker table: `https://raw.githubusercontent.com/facebookresearch/ears_dataset/main/speaker_statistics.json`.
- GTSinger (per-file tree, singers named by voice part, e.g. `English/EN-Alto-1`): `https://www.modelscope.cn/api/v1/datasets/AI-ModelScope/GTSinger/repo/tree?Revision=master&Root=English&Recursive=True&PageSize=1000&PageNumber=1`.
- Speech Accent Archive: ModelScope `pillerli/speech_accent_archive_saa` (`prompts_wav/`, `manifest_saa_human_l2.json`).
- VocalSet: already local in `singers/*.wav` (20 singers, straight and vibrato takes).
- VCTK: only as 400 MB parquet shards (ModelScope `MTEB/cstr-vctk-accent-mini`); too heavy for now.

## Next steps

1. `fetch ears per=28` and `fetch gtsinger` were started in the background (log in the scratch folder; rerun the same commands, voices already in the cast are skipped). EARS file choice: the smallest `sentences_NN_regular.wav` of each speaker, first 40 s only.
2. Run `python tools/cast.py norms`, paste the table into `NORM` in cast.py, then `python tools/cast.py remeasure` so tone words are judged against real voices.
3. Redo marcus and rex with `design` (register now counts three times as much and each miss costs 1.5); add more designed voices for accents and ages.
4. Test `blend` (first a 100% clone of one voice to see how well the embedding-only mode keeps identity, then 50/50 of a woman and a man, and 70/30), `invent`, `pick`, `compare`, `show`.
5. Final: `compare` over the designed voices for the proof-of-difference table; copy three varied clips to `~/Downloads`.
