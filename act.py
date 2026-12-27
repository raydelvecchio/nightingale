"""The cast: designs voices from a description, then has the same voice perform any line.
Runs in .voices (MLX, Apple Silicon). Input: JSON on stdin.
{"do":"cast","text":..,"describe":..,"lang":..,"out":[paths]}  |  {"do":"act","text":..,"ref":wav,"ref_text":..,"lang":..,"out":[paths]}"""
import json, sys
import mlx.core as mx, numpy as np, soundfile as sf
from mlx_audio.tts.utils import load_model

DESIGN, PERFORM = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
j = json.load(sys.stdin); cast = j["do"] == "cast"; m = load_model(DESIGN if cast else PERFORM)
cap = int(12.5 * min(20, 2.5 + len(j["text"]) * .13))  # stop runaway takes
for i, out in enumerate(j["out"]):
    mx.random.seed(j.get("seed", 0) * 100 + i)
    k = dict(instruct=j["describe"]) if cast else dict(ref_audio=j["ref"], ref_text=j["ref_text"])
    a = np.concatenate([np.array(r.audio) for r in m.generate(text=j["text"], lang_code=j["lang"], temperature=j.get("heat", .95), max_tokens=cap, **k)])
    sf.write(out, a, m.sample_rate, subtype="PCM_16")
