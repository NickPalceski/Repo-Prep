"""MuseTalk 1.5 realtime-inference benchmark (wraps upstream scripts/realtime_inference.py unchanged).

Run with ANY python (it launches the rp-musetalk env itself):
    python bench_musetalk.py prep        # avatar preparation + render an output video (frames saved)
    python bench_musetalk.py gen [bs]    # reuse prepared avatar, --skip_save_images: pure generation fps
Timestamps each upstream log line and samples whole-card VRAM while it runs.
"""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import OUT, VramSampler

HERE = Path(__file__).resolve().parent
MT = HERE / "vendor" / "MuseTalk"
ENV = Path.home() / "miniconda3" / "envs" / "rp-musetalk"
PY = ENV / "python.exe"
AUDIO = Path(os.environ.get("MT_AUDIO", OUT / "tts_male_am_michael_cuda.wav"))
AVATAR = "bench_yongen"


def write_cfg(preparation):
    cfg = HERE / "out" / "musetalk_bench.yaml"
    cfg.write_text(
        f"{AVATAR}:\n"
        f"  preparation: {preparation}\n"
        f"  bbox_shift: 0\n"
        f"  video_path: \"data/video/yongen.mp4\"\n"
        f"  audio_clips:\n"
        f"    kokoro_male: \"{AUDIO.as_posix()}\"\n"
    )
    return cfg


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "prep"
    bs = sys.argv[2] if len(sys.argv) > 2 else "20"
    avatar_dir = MT / "results" / "v15" / "avatars" / AVATAR
    if mode == "prep" and avatar_dir.exists():
        shutil.rmtree(avatar_dir)  # avoid the upstream interactive "re-create?" prompt
    cfg = write_cfg(mode == "prep")
    cmd = [str(PY), "-u", "-m", "scripts.realtime_inference",
           "--inference_config", str(cfg), "--result_dir", "results/realtime",
           "--unet_model_path", "models/musetalkV15/unet.pth",
           "--unet_config", "models/musetalkV15/musetalk.json",
           "--version", "v15", "--fps", "25", "--batch_size", bs]
    if mode == "gen":
        cmd.append("--skip_save_images")
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(ENV / "Library" / "bin"), str(ENV), str(ENV / "Scripts"), env["PATH"]])
    env["TORCH_HOME"] = str(HERE / "models" / "torch")  # S3FD face-detector download lands here
    env["PYTHONIOENCODING"] = "utf-8"
    log = OUT / f"musetalk_{mode}_bs{bs}.log"
    t0 = time.perf_counter()
    marks = {}
    with VramSampler(0.25) as vs, open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=MT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            t = time.perf_counter() - t0
            lf.write(f"[{t:8.2f}] {line}")
            for key, pat in (("models_loaded", r"^\{|avator_1|bench_yongen"), ("creating", r"creating avator"),
                             ("start_inference", r"start inference"), ("total", r"Total process time"),
                             ("saved", r"result is save to")):
                if key not in marks and re.search(pat, line):
                    marks[key] = (round(t, 2), line.strip())
        p.wait()
    print(f"exit={p.returncode} wall={time.perf_counter() - t0:.1f}s vram_peak_delta={vs.delta}MiB "
          f"(baseline {vs.baseline}, peak {vs.peak})")
    for k, v in marks.items():
        print(k, v)
    print("log:", log)
    out_vid = avatar_dir / "vid_output" / "kokoro_male.mp4"
    if out_vid.exists():
        dst = OUT / "musetalk_yongen_kokoro_male.mp4"
        shutil.copy(out_vid, dst)
        print("video:", dst)


if __name__ == "__main__":
    main()
