"""[Historical record: MuseTalk and its weights were removed from disk 2026-12-01; see RESULTS.md.]

Lean MuseTalk 1.5 realtime runner: the changes the app would make to the upstream realtime script.

- No TensorFlow import (transformers would otherwise load it) and no DWPose / face detector / face parser
  at runtime: the avatar is prepared once beforehand (`bench_musetalk.py prep`).
- UNet weights converted once to fp16 and built directly on the GPU (no fp32 copy in system RAM).
- Two processes: this one does audio features + UNet + VAE decode on the GPU and sends 256x256 face crops;
  a blend process holds the avatar frames and pastes the faces back. No shared GIL, no frame deep copies.
- Only the unique half of the mirrored avatar loop is kept in RAM.

Run with the rp-musetalk env, cwd = vendor/MuseTalk:
    python ../../lean_musetalk.py [--batch 4] [--audio path.wav] [--video out.mp4]
Prints one RESULT json line.
"""
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pickle  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

AV = "results/v15/avatars/bench_yongen"
FP16 = "models/musetalkV15/unet_fp16.pth"


def private_gb():
    try:
        import psutil
        return round(psutil.Process().memory_info().private / 2**30, 2)
    except Exception:
        return -1


def cyc(i, n_unique):
    """Index into the mirrored loop (frames + frames[::-1]) using only the unique frames."""
    j = i % (2 * n_unique)
    return j if j < n_unique else 2 * n_unique - 1 - j


# ---------------------------------------------------------------- blend process
def blend_worker(q, stats, video_path, fps):
    import cv2
    import numpy as np
    sys.path.insert(0, os.getcwd())
    from musetalk.utils.blending import get_image_blending

    key = lambda x: int(os.path.splitext(os.path.basename(x))[0])
    imgs = sorted(glob.glob(f"{AV}/full_imgs/*.png"), key=key)
    masks = sorted(glob.glob(f"{AV}/mask/*.png"), key=key)
    n = len(imgs) // 2
    frames = [cv2.imread(p) for p in imgs[:n]]
    mask_list = [cv2.imread(p) for p in masks[:n]]
    coords = pickle.load(open(f"{AV}/coords.pkl", "rb"))[:n]
    mcoords = pickle.load(open(f"{AV}/mask_coords.pkl", "rb"))[:n]
    h, w = frames[0].shape[:2]
    ff = None
    if video_path:
        ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                               "-pix_fmt", "yuv420p", video_path], stdin=subprocess.PIPE)
    stats["blend_ready"] = time.time()
    stats["blend_private_gb"] = private_gb()
    count = 0
    while True:
        item = q.get()
        if item is None:
            break
        idx, face = item
        j = cyc(idx, n)
        x1, y1, x2, y2 = coords[j]
        face = cv2.resize(face, (x2 - x1, y2 - y1))
        out = get_image_blending(frames[j], face, coords[j], mask_list[j], mcoords[j])  # returns a new array
        if ff:
            ff.stdin.write(np.ascontiguousarray(out).tobytes())
        count += 1
        if count == 1:
            stats["first_frame_out"] = time.time()
    stats["last_frame_out"] = time.time()
    stats["frames_out"] = count
    stats["blend_private_gb_end"] = private_gb()
    if ff:
        ff.stdin.close()
        ff.wait()


def datagen(whisper_chunks, latents, batch_size):
    """Same batching as musetalk.utils.utils.datagen, inlined to avoid importing torchvision via that module."""
    import torch
    wb, lb = [], []
    for i, w in enumerate(whisper_chunks):
        wb.append(w)
        lb.append(latents[i % len(latents)])
        if len(lb) >= batch_size:
            yield torch.stack(wb), torch.cat(lb, dim=0)
            wb, lb = [], []
    if lb:
        yield torch.stack(wb), torch.cat(lb, dim=0)


# ---------------------------------------------------------------- GPU process
def main():
    print("lean_musetalk start", flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--audio", default=os.path.abspath("../../out/tts_male_am_michael_cuda.wav"))
    ap.add_argument("--video", default=None, help="optional mp4 path to encode the result (adds ffmpeg cost)")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()

    t_start = time.time()
    mgr = mp.Manager()
    stats = mgr.dict()
    q = mp.Queue(maxsize=64)
    bp = mp.Process(target=blend_worker, args=(q, stats, args.video, args.fps), daemon=True)
    bp.start()

    import torch
    sys.path.insert(0, os.getcwd())
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import WhisperModel
    from musetalk.models.unet import PositionalEncoding
    from musetalk.utils.audio_processor import AudioProcessor

    dev = torch.device("cuda")
    f16 = torch.float16
    if not os.path.exists(FP16):  # one-time conversion (needs the fp32 copy in RAM once)
        sd = torch.load("models/musetalkV15/unet.pth", map_location="cpu")
        torch.save({k: v.half() for k, v in sd.items()}, FP16)
        del sd

    t0 = time.time()
    cfg = json.load(open("models/musetalkV15/musetalk.json"))
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    sd = torch.load(FP16, map_location=dev)
    try:  # torch >= 2.1: build on the meta device and adopt the fp16 GPU tensors (no extra copy anywhere)
        with torch.device("meta"):
            unet = UNet2DConditionModel(**cfg)
        unet.load_state_dict(sd, assign=True)
    except TypeError:  # torch 2.0: build fp32 on the GPU, then halve (brief 3.4 GB VRAM spike, no system RAM)
        with torch.device(dev):
            unet = UNet2DConditionModel(**cfg)
        unet.load_state_dict(sd)
        unet.half()
    del sd
    unet.eval().requires_grad_(False)
    # load in fp32 then cast: from_pretrained(torch_dtype=...) flips torch's global default dtype while it builds,
    # which breaks other threads (Kokoro) running in the same process
    vae = AutoencoderKL.from_pretrained("models/sd-vae").to(dev, f16).eval().requires_grad_(False)
    scale = vae.config.scaling_factor
    pe = PositionalEncoding(d_model=384).to(dev, f16)
    whisper = WhisperModel.from_pretrained("models/whisper").to(dev, f16).eval().requires_grad_(False)
    audio_proc = AudioProcessor(feature_extractor_path="models/whisper")
    latents = torch.load(f"{AV}/latents.pt", map_location=dev)
    ts = torch.tensor([0], device=dev)
    load_s = time.time() - t0
    print(f"models loaded in {load_s:.1f}s", flush=True)

    # warm-up (cuDNN autotune etc.)
    with torch.no_grad():
        dummy = torch.zeros(args.batch, 50, 384, device=dev, dtype=f16)
        lat = torch.cat([latents[0]] * args.batch).to(dev, f16)
        vae.decode(unet(lat, ts, encoder_hidden_states=pe(dummy)).sample / scale)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    gpu_private_loaded = private_gb()

    while "blend_ready" not in stats:
        if not bp.is_alive():
            raise SystemExit(f"blend process died (exit {bp.exitcode})")
        time.sleep(0.05)

    # ---- one "utterance": audio features, then stream frames
    t_utt = time.time()
    with torch.no_grad():
        feats, length = audio_proc.get_audio_feature(args.audio, weight_dtype=f16)
        chunks = audio_proc.get_whisper_chunk(feats, dev, f16, whisper, length, fps=args.fps,
                                              audio_padding_length_left=2, audio_padding_length_right=2)
        t_feat = time.time()
        idx = 0
        for wb, lb in datagen(chunks, latents, args.batch):
            pred = unet(lb.to(dev, f16), ts, encoder_hidden_states=pe(wb.to(dev))).sample
            img = vae.decode(pred / scale).sample
            img = ((img / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
            img = img.permute(0, 2, 3, 1).flip(-1).contiguous().cpu().numpy()  # RGB->BGR on GPU
            for face in img:
                q.put((idx, face))
                idx += 1
        t_gpu_done = time.time()
    q.put(None)
    bp.join()
    n = len(chunks)
    gen_s = stats["last_frame_out"] - t_feat
    res = {
        "batch": args.batch,
        "frames": n,
        "audio_s": round(n / args.fps, 2),
        "model_load_s": round(load_s, 1),
        "startup_total_s": round(t_feat - t_start - (t_feat - t_utt), 1),
        "audio_features_s": round(t_feat - t_utt, 2),
        "first_frame_latency_s": round(stats["first_frame_out"] - t_feat, 3),
        "first_frame_after_audio_in_s": round(stats["first_frame_out"] - t_utt, 3),
        "gpu_fps": round(n / (t_gpu_done - t_feat), 1),
        "end_to_end_fps": round(n / gen_s, 1),
        "torch_peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
        "gpu_proc_private_gb": gpu_private_loaded,
        "blend_proc_private_gb": stats.get("blend_private_gb_end"),
        "video": args.video,
    }
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
