"""faster-whisper STT benchmark on GPU: RTF, VRAM, WER and technical-term errors, with/without initial_prompt.

Run with the rp-speech env after bench_tts.py has produced out/stt_clip.wav:
    python bench_stt.py
Each model runs in a fresh subprocess so the VRAM numbers do not bleed into each other.
"""
import json
import os
import re
import subprocess
import sys
import time

from common import OUT, STT_TEXT, TERMS, VramSampler

MODELS = ["small", "large-v3-turbo", "large-v3"]
PROMPT = ("Technical interview about gRPC, Kafka, PostgreSQL, Kubernetes, Redis, FastAPI, React, TypeScript, "
          "GraphQL, nginx, OAuth, JWT, Terraform, AWS, Elasticsearch, GitHub Actions, Docker.")


def add_cuda_dlls():
    """ctranslate2 needs cuBLAS/cuDNN 12 DLLs; use the pip nvidia-* wheels."""
    import importlib.util
    for pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"):
        spec = importlib.util.find_spec(pkg)
        if spec and spec.submodule_search_locations:
            d = os.path.join(list(spec.submodule_search_locations)[0], "bin")
            if os.path.isdir(d):
                os.add_dll_directory(d)
                os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


def norm_words(s):
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    return " ".join(s.split())


def squash(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def term_errors(hyp):
    h = squash(hyp)
    missed = [t for t, forms in TERMS.items() if not any(f in h for f in forms)]
    return missed


def run_one(model_name):
    add_cuda_dlls()
    import jiwer
    import soundfile as sf
    from faster_whisper import WhisperModel

    audio = str(OUT / "stt_clip.wav")
    dur = sf.info(audio).duration
    res = {"model": model_name, "audio_s": round(dur, 2)}
    with VramSampler(0.1) as vs:
        t0 = time.perf_counter()
        model = WhisperModel(model_name, device="cuda", compute_type="float16",
                             download_root=str(OUT.parent / "models" / "whisper"))
        res["load_s"] = round(time.perf_counter() - t0, 2)
        list(model.transcribe(audio, beam_size=5)[0])  # warm-up
        for label, prompt in (("no_prompt", None), ("with_prompt", PROMPT)):
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                segs, _ = model.transcribe(audio, beam_size=5, language="en", initial_prompt=prompt)
                text = " ".join(s.text.strip() for s in segs)
                times.append(time.perf_counter() - t0)
            t = sorted(times)[1]
            missed = term_errors(text)
            res[label] = {
                "time_s": round(t, 3),
                "rtf": round(t / dur, 4),
                "wer": round(jiwer.wer(norm_words(STT_TEXT), norm_words(text)), 4),
                "terms_missed": missed,
                "terms_correct": f"{len(TERMS) - len(missed)}/{len(TERMS)}",
                "text": text,
            }
    res["vram_delta_mib"] = vs.delta
    print("RESULT " + json.dumps(res), flush=True)


def main():
    if len(sys.argv) > 1:
        run_one(sys.argv[1])
        return
    all_res = []
    for m in MODELS:
        p = subprocess.run([sys.executable, __file__, m], capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if line is None:
            print(f"{m} FAILED:\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}")
            all_res.append({"model": m, "error": p.stderr[-1500:]})
            continue
        r = json.loads(line[7:])
        all_res.append(r)
        print(m, {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "text"})
                  for k, v in r.items()}, flush=True)
    (OUT / "stt_results.json").write_text(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
