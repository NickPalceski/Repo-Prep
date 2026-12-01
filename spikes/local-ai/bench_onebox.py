"""Combined load test, single process: Whisper + Kokoro + lean MuseTalk share one Python process and one torch
CUDA context (only the blend step runs in a helper process). Uses the rp-speech env (torch 2.11), which also
has diffusers/transformers/librosa installed for the MuseTalk runtime.

Run from vendor/MuseTalk:
    python ../../bench_onebox.py [whisper_model] [batch]
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def free_commit_gb():
    out = subprocess.check_output(["powershell", "-NoProfile", "-c",
                                   "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"], text=True)
    return round(int(out.strip()) / 2**20, 1)


def main():
    import psutil
    from bench_stt import add_cuda_dlls
    from common import OUT, STT_TEXT, VramSampler, gpu_used_mib

    wmodel = sys.argv[1] if len(sys.argv) > 1 else "large-v3-turbo"
    bs = sys.argv[2] if len(sys.argv) > 2 else "4"
    add_cuda_dlls()
    from faster_whisper import WhisperModel
    from kokoro import KPipeline

    commit = {"min": free_commit_gb()}
    print(f"idle: card {gpu_used_mib()} MiB, free commit {commit['min']} GB", flush=True)
    stop = threading.Event()

    def commit_sampler():
        while not stop.is_set():
            commit["min"] = min(commit["min"], free_commit_gb())
            time.sleep(1)

    threading.Thread(target=commit_sampler, daemon=True).start()
    with VramSampler(0.1) as vs:
        w = WhisperModel(wmodel, device="cuda", compute_type="float16",
                         download_root=str(OUT.parent / "models" / "whisper"))
        k = KPipeline(lang_code="a", device="cuda", repo_id="hexgrad/Kokoro-82M")
        list(w.transcribe(str(OUT / "stt_clip.wav"))[0])
        list(k("Warm up.", voice="af_heart"))
        print(f"speech loaded: card {gpu_used_mib()} MiB, private "
              f"{psutil.Process().memory_info().private / 2**30:.2f} GB, free commit {free_commit_gb()} GB", flush=True)
        times = {"stt": [], "tts": []}

        def busy():
            while not stop.is_set():
                t = time.perf_counter(); list(w.transcribe(str(OUT / "stt_clip.wav"), beam_size=5)[0])
                times["stt"].append(time.perf_counter() - t)
                t = time.perf_counter(); list(k(STT_TEXT, voice="af_heart"))
                times["tts"].append(time.perf_counter() - t)

        th = threading.Thread(target=busy, daemon=True)
        th.start()
        import lean_musetalk
        sys.argv = ["lean_musetalk.py", "--batch", bs, "--audio", str(OUT / "stt_clip.wav")]
        lean_musetalk.main()  # prints the RESULT line
        stop.set()
        th.join()
        print(f"process private after run {psutil.Process().memory_info().private / 2**30:.2f} GB")

    med = lambda xs: round(sorted(xs)[len(xs) // 2], 2) if xs else None
    print(f"speech under load: {len(times['stt'])} STT runs, median {med(times['stt'])} s per 39 s clip; "
          f"{len(times['tts'])} TTS runs, median {med(times['tts'])} s per paragraph")
    print(f"WHOLE-CARD PEAK {vs.peak} MiB of 12282; lowest free system commit {commit['min']} GB")


if __name__ == "__main__":
    main()
