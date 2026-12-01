"""Combined load test: Whisper + Kokoro resident and busy in one process while MuseTalk generates in another.

Run with the rp-speech env:  python bench_combined.py [whisper_model] [musetalk_batch]
Reports whole-card VRAM peak and MuseTalk fps under contention.
"""
import subprocess
import sys
import threading
import time

from bench_stt import add_cuda_dlls
from common import OUT, STT_TEXT, VramSampler, gpu_used_mib

wmodel = sys.argv[1] if len(sys.argv) > 1 else "large-v3-turbo"
bs = sys.argv[2] if len(sys.argv) > 2 else "4"

add_cuda_dlls()
from faster_whisper import WhisperModel  # noqa: E402
from kokoro import KPipeline  # noqa: E402

idle = gpu_used_mib()
# MuseTalk loads first: on this PC, loading its fp32 UNet (3.4 GB) while Whisper+Kokoro are already resident
# exhausted the Windows commit limit (host RAM + pagefile), not VRAM. Use the 39 s clip so the run is long enough.
import os  # noqa: E402
env = dict(os.environ, MT_AUDIO=str(OUT / "stt_clip.wav"))
mlog = OUT / f"musetalk_gen_bs{bs}.log"
mlog.unlink(missing_ok=True)
with VramSampler(0.1) as vs:
    p = subprocess.Popen([sys.executable, "bench_musetalk.py", "gen", bs], stdout=subprocess.PIPE, text=True, env=env)
    while p.poll() is None and not (mlog.exists() and "start inference" in mlog.read_text(encoding="utf-8", errors="ignore")):
        time.sleep(0.2)
    mt_loaded = gpu_used_mib()
    print(f"idle card {idle} MiB -> MuseTalk loaded {mt_loaded} MiB", flush=True)
    w = WhisperModel(wmodel, device="cuda", compute_type="float16", download_root=str(OUT.parent / "models" / "whisper"))
    k = KPipeline(lang_code="a", device="cuda", repo_id="hexgrad/Kokoro-82M")
    list(w.transcribe(str(OUT / "stt_clip.wav"))[0])
    list(k("Warm up.", voice="af_heart"))
    speech_loaded = gpu_used_mib()
    print(f"idle card {idle} MiB + whisper({wmodel})+kokoro loaded & warmed {speech_loaded} MiB", flush=True)

    stop = threading.Event()
    counts = {"stt": 0, "tts": 0}

    def busy():
        while not stop.is_set():
            list(w.transcribe(str(OUT / "stt_clip.wav"), beam_size=5)[0]); counts["stt"] += 1
            list(k(STT_TEXT, voice="af_heart")); counts["tts"] += 1

    th = threading.Thread(target=busy, daemon=True)
    th.start()
    out, _ = p.communicate()
    stop.set()
    th.join()

print(out)
log = (OUT / f"musetalk_gen_bs{bs}.log").read_text(encoding="utf-8")
total = [l for l in log.splitlines() if "Total process time" in l]
print("musetalk under contention:", total[-1] if total else "n/a")
print(f"speech loop iterations during run: {counts}")
print(f"WHOLE-CARD PEAK {vs.peak} MiB of 12282 (idle baseline {idle})")
