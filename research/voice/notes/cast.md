# The cast: reference voices for the singing engines (tools/cast.py)

Working notes, newest state first. A fresh agent can continue from this file alone. Paths are repo-relative.

## What this is

Every zero-shot singing route (`tools/skin.py` Seed-VC, `tools/neural.py` SoulX-Singer, `tools/own.py`) needs a reference voice: a few clean, dry seconds that say who is singing.
`tools/cast.py` makes and manages them. A voice is a folder `cast/NAME/` (gitignored): `ref.wav` (44.1 kHz mono), `ref.native.wav` (the rate it was made at), `embed.npy` (CAM++ speaker embedding), `voice.json` (description, how it was made, measurements).

## State (2026-12-27, 20:35)

Works now (`python tools/cast.py ...`, it re-executes itself under `models/cast/.venv/bin/python`):

- `measure FILE`: pitch (librosa pyin: median, 5th to 95th percentile, movement), brightness (spectral tilt 2-8 kHz against 80 Hz-2 kHz, centroid, air), breathiness (harmonics-to-noise by autocorrelation, H1-H2), nasality proxy, loudness (BS.1770), and a clean-enough-to-clone verdict (noise floor, clipping, how long sound hangs after the voice stops). Checked on synthetic cases: added noise is read back within 2 dB; a dry voice falls 25 dB in 40-60 ms, with reverb (RT60 0.4 s and up) 240 ms and more, refused above 180 ms.
- `design NAME "description" [n=6] [lang=english] [seed=0]`: Qwen3-TTS VoiceDesign (MLX, 8-bit, from the Hugging Face cache, offline) speaks a sung-friendly line; each take is tidied, measured, transcribed by Whisper (garbled takes refused), checked for one steady speaker (embedding of first half against second half), scored against what the description asks for, and the best clean take is kept.
- `audition "description" [n=4]` then `keep SLUG NUMBER NAME`: several different options for one description (clean takes furthest apart as speakers).
- `ref NAME`, `list`.
- Speaker embedding: CAM++ (`models/cast/spk/campplus.onnx`, the same model Seed-VC uses for timbre), features computed in numpy. Same singer in two takes: cosine 0.75; different people: 0.1 to 0.5.

Not written yet: `fetch` (library of real voices), `add`, `blend`, `invent`, `pick`, `show`, `compare`, `setup`. See "Next steps".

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

1. Keep the best take of each of the 8 descriptions as cast voices (takes are saved in the scratch folder; otherwise rerun `design`, same seeds give the same takes).
2. Copy three to `~/Downloads` as `cast - NAME (description).wav`; run one sung line through `tools/skin.py render GUIDE.wav OUT.wav --voice cast/NAME/ref.wav` for two voices and compare the outputs' speaker embeddings with the references.
3. `fetch`: VocalSet (local), EARS, GTSinger, Speech Accent Archive; then set the "what real voices measure" table (`NORM` in cast.py) from them.
4. `blend NEW A:0.6 B:0.4`: mix the speaker embeddings of the cloning model (Qwen3-TTS Base, embedding-only mode), speak the line again, check with CAM++ that the result sits between A and B.
5. `pick`, `show`, `compare`, `add`, `invent`, `setup`.
