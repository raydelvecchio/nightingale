# Re-skinning a guide vocal: state of the work (tools/skin.py)

Read this first if you are picking the work up. Everything is repo-relative. Models and their Python live in `models/skin/` (gitignored); scratch files are not needed to continue.

## What it does

A steerable performance (the formant voice of `tools/vocal.py`, the DiffSinger voice of `tools/neural.py`, or a real recording) goes in; the same words, notes and timing come out in the voice of a reference singer.

    python tools/skin.py render GUIDE.wav OUT.wav --voice f1            # Seed-VC, the default (any python: the tool re-runs itself in models/skin/.venv)
    python tools/skin.py render GUIDE.wav OUT.wav --voice m3 --method seed-nsf --shift 3 --steps 30 --cfg 0.7 --seed 0
    python tools/skin.py voices                                         # singers/*.wav with the notes each one covers
    python tools/skin.py check GUIDE.wav OUT.wav --voice f1 --words "hold me close tonight"    # timing, pitch, words, whose voice, ear.py
    python tools/skin.py picture IN.wav OUT.png                         # sound as an editable 16-bit grey picture (mel spectrogram)
    python tools/skin.py paint IMAGE.png OUT.wav [--pitch GUIDE.wav|HZ] [--seconds S]            # a picture compiled to sound

`--voice` is a name in `singers/` (`f1`..`f9`, `m1`..`m11`) or any wav. Output: stereo 44.1 kHz 24-bit, exactly the guide's length; the render line prints how far it was off the guide in ms (measured on the loudness outline) and corrects it.

## Methods

| method | what | verdict |
| --- | --- | --- |
| `seed` | Seed-VC v1 singing model (whisper-small content, f0-conditioned, 44.1 kHz, BigVGAN-v2 vocoder), zero-shot from about 12 s of the reference | works; the one to use. Pitch is generated, so it wanders (about 25 to 45 cents mean on the built guides) |
| `seed-nsf` | the same mel, sung by openvpi pc-nsf-hifigan on the guide's exact f0 | works; pitch locked to the guide (5 to 8 cents, which is the measuring noise) |
| `match` | every guide frame replaced by the nearest frames of the reference (kNN on cepstra; also tried on whisper features, layers 6 to 12, one singer or 18 pooled) | fails: pitch exact but words are lost (0 % understood). Not worth more time |
| `nsf` | guide straight through pc-nsf-hifigan (with `--voice`: each band moved to that singer's average) | a control. On a real singer it is transparent; on the formant guide it stays robotic (rated 1/5) |
| `bigvgan` | guide straight through BigVGAN-v2 | a control, transparent on real singers |

## Controls (is the vocoder itself the problem? no)

Real singers through the vocoders only (`render singers/f1.wav OUT.wav --method nsf|bigvgan`): ear.py 100/100 for all four (originals 100), timing within 0.2 ms, pitch within 5 to 9 cents (measuring noise), mel error 1.5 to 1.8 dB (BigVGAN) and 3.0 dB (NSF). These are on the auditions page as `control - real singer ... vocoder only`.
The take rated 1/5 named "nsf f1 (control, vocoder only)" was NOT a real singer: its input was the formant guide `sounds/first/solo-v1-1.wav`, passed through the NSF vocoder with f1's average tone. It shows a vocoder alone does not humanise the formant voice, nothing more.

## Measurements so far (formant guides, `scores/first.txt`)

guide heard by speech-to-text: solo 100 %, low 100 %. like_voice = cosine of CAM++ speaker embeddings between result and reference (the reference against itself: 0.84; the guide against it: 0.26).

| guide | method | voice | off guide (ms) | pitch error (cents, mean) | within 50 c | words | like voice | ear |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| solo | seed-nsf | f1 | -1.5 | 7.9 | 98 % | 100 % | 0.62 | 91 (buzz above 5 kHz, colour) |
| solo | seed | f1 | 0.1 | 45.7 | 92 % | 75 % | 0.59 | colour |
| solo | seed | f3 | 0.2 | 43.1 | 93 % | 100 % | 0.68 | 100 |
| low | seed | m1 | 0.9 | 24.2 | 87 % | 44 % | 0.71 | 79 (click, rasp, chatter) |
| low | seed-nsf | m1 | 0.0 | 5.5 | 99 % | 44 % | 0.69 | 90 (click) |

The low line (E3 down to A2) is under every man in `singers/` (they sing B2 to C4), which is why its words suffer: try `--shift` or a lower reference.

## Installed in models/skin/

- `.venv` (uv, python 3.10: torch, torchaudio, librosa, transformers 4.46.3, soundfile, pillow, munch, einops, hydra-core, descript-audio-codec)
- `seed-vc/` (git clone of Plachtaa/seed-vc), `nsf_code/` (openvpi DiffSinger `modules/nsf_hifigan/*.py`, imports made local, lightning import removed)
- `ckpt/seedvc_f0_44k.pth` (820 MB, `DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth`), `ckpt/bigvgan/` (`bigvgan_generator.pt` + `config.json`, nvidia bigvgan_v2_44khz_128band_512x), `ckpt/rmvpe.pt`, `ckpt/nsf/` (openvpi pc-nsf-hifigan 44.1k hop512 128bin 2025.02, from GitHub releases), `ckpt/whisper-small/` (`config.json`, `preprocessor_config.json`, `encoder.safetensors`)
- huggingface.co is blocked on some networks. Everything came from ModelScope (`https://www.modelscope.cn/api/v1/models/OWNER/NAME/repo?Revision=master&FilePath=FILE`): `jaman21/Seed-VC`, `nv-community/bigvgan_v2_44khz_128band_512x`, `jaman21/rmvpe`, `openai-mirror/whisper-small`. `encoder.safetensors` was rebuilt bit-exactly from the faster-whisper-small copy the repo already caches (CTranslate2 `model.bin`), so the 967 MB whisper file is not needed. Nothing is downloading now.

## Next steps

1. Re-skin the DiffSinger guides (`sounds/grid/*.wav`) into several singers, measure, put them on the auditions page.
2. Use RMVPE instead of pyin for the pitch fed to the models (fewer octave slips at note starts).
3. A real recording as the guide (one singer into another) to show the method is transparent.
4. The buzz above 5 kHz in `seed-nsf`: try the highs from BigVGAN and the lows from NSF.
