"""Kokoro-82M TTS benchmark: time-to-first-audio and real-time factor, male + female US voices.

Run with the rp-speech env:  python bench_tts.py [--device cuda|cpu]
Also writes stt_clip.wav (the ~30 s paragraph) used by bench_stt.py.
"""
import argparse
import json
import time

import numpy as np
import soundfile as sf
import torch

from common import OUT, STT_TEXT, TTS_TEXT, VramSampler

SR = 24000
VOICES = {"male": "am_michael", "female": "af_heart"}


def synth(pipeline, text, voice):
    t0 = time.perf_counter()
    first = None
    chunks = []
    for result in pipeline(text, voice=voice):
        audio = result.audio
        if audio is None:
            continue
        if first is None:
            first = time.perf_counter() - t0
        chunks.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
    total = time.perf_counter() - t0
    wav = np.concatenate(chunks)
    return wav, first, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from kokoro import KPipeline

    results = {"device": args.device}
    with VramSampler() as vs:
        t0 = time.perf_counter()
        pipeline = KPipeline(lang_code="a", device=args.device, repo_id="hexgrad/Kokoro-82M")
        results["load_s"] = round(time.perf_counter() - t0, 2)
        synth(pipeline, "Warm up.", VOICES["female"])  # warm-up (loads voice, CUDA kernels)

        for label, voice in VOICES.items():
            runs = [synth(pipeline, TTS_TEXT, voice) for _ in range(3)]
            wav = runs[-1][0]
            dur = len(wav) / SR
            ttfa = [r[1] for r in runs]
            tot = [r[2] for r in runs]
            path = OUT / f"tts_{label}_{voice}_{args.device}.wav"
            sf.write(path, wav, SR)
            results[label] = {
                "voice": voice,
                "audio_s": round(dur, 2),
                "ttfa_s_median": round(float(np.median(ttfa)), 3),
                "total_s_median": round(float(np.median(tot)), 3),
                "rtf": round(float(np.median(tot)) / dur, 3),
                "wav": str(path.name),
            }
            print(label, results[label], flush=True)

        if args.device == "cuda":
            clip, _, _ = synth(pipeline, STT_TEXT, VOICES["male"])
            sf.write(OUT / "stt_clip.wav", clip, SR)
            results["stt_clip_s"] = round(len(clip) / SR, 2)
            results["torch_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    results["vram_delta_mib"] = vs.delta
    print(json.dumps(results, indent=2))
    (OUT / f"tts_results_{args.device}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
