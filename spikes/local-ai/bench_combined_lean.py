"""Combined load test, lean version: Whisper turbo + Kokoro loaded and kept busy, then lean_musetalk.py runs
(batch 4, the 39 s clip as audio) in the rp-musetalk env. Reports card VRAM peak, free system commit, MuseTalk fps.
Run with the rp-speech env:  python bench_combined_lean.py [whisper_model] [batch]
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from bench_stt import add_cuda_dlls
from common import OUT, STT_TEXT, VramSampler, gpu_used_mib

wmodel = sys.argv[1] if len(sys.argv) > 1 else "large-v3-turbo"
bs = sys.argv[2] if len(sys.argv) > 2 else "4"
HERE = Path(__file__).resolve().parent
MENV = Path.home() / "miniconda3" / "envs" / "rp-musetalk"

add_cuda_dlls()
import psutil  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from kokoro import KPipeline  # noqa: E402


def free_commit_gb():
    out = subprocess.check_output(["powershell", "-NoProfile", "-c",
                                   "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"], text=True)
    return round(int(out.strip()) / 2**20, 1)


commit = {"min": free_commit_gb()}
print(f"idle: card {gpu_used_mib()} MiB, free commit {commit['min']} GB", flush=True)
stop = threading.Event()


def commit_sampler():
    while not stop.is_set():
        commit["min"] = min(commit["min"], free_commit_gb())
        time.sleep(1)


threading.Thread(target=commit_sampler, daemon=True).start()
with VramSampler(0.1) as vs:
    w = WhisperModel(wmodel, device="cuda", compute_type="float16", download_root=str(OUT.parent / "models" / "whisper"))
    k = KPipeline(lang_code="a", device="cuda", repo_id="hexgrad/Kokoro-82M")
    list(w.transcribe(str(OUT / "stt_clip.wav"))[0])
    list(k("Warm up.", voice="af_heart"))
    print(f"speech loaded: card {gpu_used_mib()} MiB, speech proc private "
          f"{psutil.Process().memory_info().private / 2**30:.2f} GB", flush=True)
    counts = {"stt": 0, "tts": 0, "stt_s": [], "tts_s": []}

    def busy():
        while not stop.is_set():
            t = time.perf_counter(); list(w.transcribe(str(OUT / "stt_clip.wav"), beam_size=5)[0])
            counts["stt_s"].append(time.perf_counter() - t)
            t = time.perf_counter(); list(k(STT_TEXT, voice="af_heart")); counts["tts_s"].append(time.perf_counter() - t)

    th = threading.Thread(target=busy, daemon=True)
    th.start()
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               PATH=os.pathsep.join([str(MENV / "Library" / "bin"), str(MENV), os.environ["PATH"]]))
    p = subprocess.run([str(MENV / "python.exe"), str(HERE / "lean_musetalk.py"), "--batch", bs,
                        "--audio", str(OUT / "stt_clip.wav")], cwd=HERE / "vendor" / "MuseTalk",
                       capture_output=True, text=True, env=env)
    stop.set()
    th.join()

line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
print("musetalk:", line[7:] if line else ("FAILED\n" + p.stderr[-2000:]))
med = lambda xs: round(sorted(xs)[len(xs) // 2], 2) if xs else None
print(f"speech under load: {len(counts['stt_s'])} STT runs, median {med(counts['stt_s'])} s per 39 s clip; "
      f"{len(counts['tts_s'])} TTS runs, median {med(counts['tts_s'])} s per paragraph")
print(f"WHOLE-CARD PEAK {vs.peak} MiB of 12282; lowest free system commit {commit['min']} GB")
