# The cast: reference voices for the singing engines (tools/cast.py)

Working notes, newest state first. A fresh agent can continue from this file alone. Paths are repo-relative.

## What this is

Every zero-shot singing route (`tools/skin.py` Seed-VC, `tools/neural.py` SoulX-Singer, `tools/own.py`) needs a reference voice: a few clean, dry seconds that say who is singing.
`tools/cast.py` makes and manages them. A voice is a folder `cast/NAME/` (gitignored): `ref.wav` (44.1 kHz mono), `ref.native.wav` (the rate it was made at), `embed.npy` (CAM++ speaker embedding), `voice.json` (description, how it was made, measurements).

## State (2026-12-27, 23:35)

**Priority now (from the person): everything goes behind the studio's own singing model (`tools/own.py`). No more heavy generation from the cast (no TTS batches, no re-skins) until told otherwise; every job that computes runs under `nice -n 10`.** The cast's job for that model: `cast.py singers` (a measured, describable index of every real singer the studio has audio for, saved as `cast/singers.json`) and `cast.py pick "description"` ranking those singers. See "Next steps".

All commands exist in `tools/cast.py` (`python tools/cast.py ...`; it re-executes itself under `models/cast/.venv/bin/python`). Tested: measure, design, list, ref, fetch vocalset, blend, shift. Written but not yet run end to end: fetch ears / gtsinger (stopped; see below), invent, pick, show, compare, norms, remeasure, add, setup.

- `measure FILE`: pitch (librosa pyin: median, 5th to 95th percentile, movement), brightness (spectral tilt 2-8 kHz against 80 Hz-2 kHz, centroid, air), breathiness (harmonics-to-noise by autocorrelation, H1-H2), nasality proxy, loudness (BS.1770), and a clean-enough-to-clone verdict: noise floor (the quietest 50 ms against the mean voiced level; added white noise at 40/30/25 dB is read back as 40.2/30.1/25.2), clipping, and the room (how long the level takes to fall 25 dB after the voice stops: dry 30-60 ms, RT60 0.4 s about 130-160 ms, RT60 0.8 s 230 ms and more). Refused: floor under 25 dB, fall over 180 ms, clipping over 0.01%.
  The floor limit is 25 dB because EARS, an anechoic corpus, measures 26 to 29 dB by this definition (it was recorded at low gain); a 30 dB limit refused nearly all of it.
- `design NAME "description" [n=6] [lang=english] [seed=0]`: Qwen3-TTS VoiceDesign (MLX, 8-bit, from the Hugging Face cache, offline) speaks a sung-friendly line; each take is tidied, measured, transcribed by Whisper (garbled takes refused), checked for one steady speaker (embedding of first half against second half), scored against what the description asks for (register, bright, breathy, rough, power), and the best clean take is kept. Stops early once two clean takes answer the description.
- `audition "description" [n=4]` then `keep SLUG NUMBER NAME`: several different options for one description (clean takes furthest apart as speakers), in `cast/_auditions/SLUG/`.
- `fetch [vocalset|ears|gtsinger] [per=N]`: real voices; `add NAME FILE "description"`: any recording. Both cut the best 6 to 13 s and refuse noisy or reverberant material.
- `blend NEW A:0.6 B:0.4`, `invent NAME [female|male]`: mix speaker embeddings of the cloning model and speak the line again (tested, see below).
- `shift NAME GUIDE.wav`: semitones to move a guide vocal so it sits where the voice would sing (a talking reference is pitched under the same person's singing: +4 for a designed voice's lively delivery, +7 for plain talking).
- `list [WORDS]`, `show NAME`, `pick "description"`, `compare [NAMES]`, `norms`, `remeasure`, `ref NAME`, `remove NAME`, `setup`.
- Speaker embedding: CAM++ (`models/cast/spk/campplus.onnx`, the same model Seed-VC uses for timbre), features computed in numpy. Same singer in two takes: cosine 0.75; different people: 0.1 to 0.5.

## Blending works (tested)

`blend` mixes the cloning model's own speaker vectors (Qwen3-TTS Base, reference without transcript = embedding-only mode) and speaks the line as the mix; the check uses a different model (CAM++).

| blend | like gloria | like bruno | median pitch |
| --- | --- | --- | --- |
| gloria alone (reference) | 1.00 | 0.32 | G4 |
| 100% gloria, re-spoken from the embedding | 0.84 to 0.90 | | C#4 to F4 |
| 80% gloria + 20% bruno | 0.86 | 0.54 | D4 |
| 50% + 50% | 0.58 | 0.74 | A3 |
| 20% + 80% | 0.43 | 0.92 | A2 |
| bruno alone (reference) | 0.32 | 1.00 | G#2 |

Identity survives the embedding-only clone (0.84 to 0.90, above the 0.75 of one person in two takes), and the mix moves smoothly from one voice to the other in both identity and pitch. The scale is not linear: at 50/50 the result is nearer the man. The test blends are in the cast as `t-gb-08`, `t-gb-05`, `t-gb-02` (remove them with `cast.py remove`). A blend of wren and poppy was cut off when generation was stopped.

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
The person rated these (auditions page): spoken references wren, gloria, bruno 4 of 5 each ("didn't sing it, but voice is good"); singing the hook: wren 3 ("honestly quite good, just a little roboticy and skipping sometimes, peaking every now and then"), gloria 3 ("is she chinese lmao"), bruno 2 ("sounds like it's generated").

What the measurements say about those remarks (each render compared with its guide in 10 ms steps):

- The accent was the guide (chiaki, a multilingual voicebank). With a native-English guide (`tools/neural.py write` on a scratch copy of the hook with `# neural ana = azure`; the files are `sounds/castazure/hook-v1-1.wav`, `sounds/castleona/hook-v1-1.wav`, `sounds/casttiger/man-v1-1.wav`) Whisper hears every word in both re-skins ("Hold me close tonight, don't let go till the light"); with the chiaki guide it heard "don't flicker till the light" (gloria) and "don't play cold till the light" (wren).
- "Skipping": in wren on the chiaki guide the output had no pitch for 410 ms where the guide holds the last note (8.74 to 9.15 s, the word "light" loses its tail), a 60 ms hole at 1.83 s and an 11 dB dip at 1.62 s. Gloria on the same guide had 8 dips of 14 to 43 dB and 11% of the sung time more than a semitone off the guide. On the azure guide: wren has no holes and no dips (level spread against the guide 2.6 dB, was 4.3); gloria has 5 short dips of 11 to 16 dB (30 to 60 ms each, at 2.30, 2.52, 3.17, 3.47, 7.45 s) and 2.8% off pitch.
- "Peaking": no clipping. In gloria on chiaki two short bursts were 19 and 23 dB louder than the guide (5.87 and 6.30 s). Wren on chiaki had none over 7 dB; on azure it has one 30 ms burst 11 dB over the guide at 4.54 s. The outputs' peak over their own sung level is 13 dB, 3 dB more than the azure guide (10.4): the re-skin adds some short peaks.
- Bruno: the man's line sits at E3 to C4 (median G#3) and bruno talks around G#2, so he would sing around C3: `cast.py shift bruno sounds/casttiger/man-v1-1.wav` says -8 semitones. That render (`skin.py render sounds/casttiger/man-v1-1.wav OUT.wav --voice cast/bruno/ref.wav --shift -8`) was not made: generation was stopped first. The earlier bruno render also had a 360 ms hole at 4.46 s.

New listening files in `~/Downloads`: `cast - wren singing the hook (guide sung by azure).wav`, `cast - gloria singing the hook (guide sung by azure).wav` (like their references 0.63 and 0.78; nearest other cast voice 0.53 and 0.66).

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

1. `cast.py singers`: scan `singers/*.wav` (VocalSet excerpts) and `models/own/data/gts/LANGUAGE/SINGER/**.wav` (GTSinger: 3 English singers there now; metadata in `models/own/data/dl/gts_*_meta.json` with emotion, pace, range and technique per clip), measure a spread of clips per singer, save `cast/singers.json` (+ mean speaker embeddings in `cast/singers.npz`), and make `pick` rank those singers and print a voice line in the own model's format (`mix=EN-Alto-1:.6,EN-Alto-2:.4 breath=1 tension=-.5`). Singer names must be the ones `tools/own.py` uses (the GTSinger folder name).
2. When generation is allowed again: `fetch ears per=28` and `fetch gtsinger` (voices already in the cast are skipped), `norms` -> paste into `NORM` -> `remeasure`; redo marcus and rex; the bruno render at -8; more designed voices for accents and ages.
3. Still untested: `invent`, `show`, `compare`, `add`, `setup`.
