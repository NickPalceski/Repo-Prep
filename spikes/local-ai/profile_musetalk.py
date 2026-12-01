"""Split MuseTalk realtime cost into GPU (UNet + VAE decode) vs CPU (paste/blend back into the full frame).

Needs the avatar prepared by `bench_musetalk.py prep`. Run with the rp-musetalk env, cwd = vendor/MuseTalk:
    python ../../profile_musetalk.py
"""
import glob
import os
import pickle
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from transformers import WhisperModel  # noqa: E402

from musetalk.utils.audio_processor import AudioProcessor  # noqa: E402
from musetalk.utils.blending import get_image_blending  # noqa: E402
from musetalk.utils.preprocessing import read_imgs  # noqa: E402
from musetalk.utils.utils import datagen, load_all_model  # noqa: E402

AV = "results/v15/avatars/bench_yongen"
AUDIO = os.path.abspath("../../out/tts_male_am_michael_cuda.wav")
dev = torch.device("cuda")

vae, unet, pe = load_all_model(unet_model_path="models/musetalkV15/unet.pth", vae_type="sd-vae",
                               unet_config="models/musetalkV15/musetalk.json", device=dev)
pe, vae.vae, unet.model = pe.half().to(dev), vae.vae.half().to(dev), unet.model.half().to(dev)
ap = AudioProcessor(feature_extractor_path="models/whisper")
whisper = WhisperModel.from_pretrained("models/whisper").to(dev, dtype=torch.float16).eval()
ts = torch.tensor([0], device=dev)

latents = torch.load(f"{AV}/latents.pt")
coords = pickle.load(open(f"{AV}/coords.pkl", "rb"))
mcoords = pickle.load(open(f"{AV}/mask_coords.pkl", "rb"))
key = lambda x: int(os.path.splitext(os.path.basename(x))[0])
frames = read_imgs(sorted(glob.glob(f"{AV}/full_imgs/*.png"), key=key))
masks = read_imgs(sorted(glob.glob(f"{AV}/mask/*.png"), key=key))
print("frame size", frames[0].shape, "cycle", len(frames))

torch.cuda.synchronize()
t0 = time.perf_counter()
feats, length = ap.get_audio_feature(AUDIO, weight_dtype=torch.float16)
chunks = ap.get_whisper_chunk(feats, dev, torch.float16, whisper, length, fps=25,
                              audio_padding_length_left=2, audio_padding_length_right=2)
torch.cuda.synchronize()
n = len(chunks)
print(f"audio features: {time.perf_counter() - t0:.3f}s for {n} frames ({n / 25:.1f}s audio)")

base_alloc = torch.cuda.memory_allocated()
print(f"resident weights etc. before generation: {base_alloc / 2**20:.0f} MiB")
for bs in (4, 8, 20):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    for rep in range(2):  # first pass = warm-up
        outs = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for wb, lb in datagen(chunks, latents, bs):
                a = pe(wb.to(dev))
                pred = unet.model(lb.to(dev, dtype=unet.model.dtype), ts, encoder_hidden_states=a).sample
                outs.extend(vae.decode_latents(pred.to(dtype=vae.vae.dtype)))
        torch.cuda.synchronize()
        g = time.perf_counter() - t0
    print(f"GPU bs={bs}: {n / g:.1f} fps (UNet+VAE decode incl. copy to CPU), first batch latency ~{g / n * bs * 1000:.0f} ms, "
          f"peak alloc {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")

t0 = time.perf_counter()
for i, face in enumerate(outs):
    j = i % len(frames)
    x1, y1, x2, y2 = coords[j]
    face = cv2.resize(face.astype(np.uint8), (x2 - x1, y2 - y1))
    get_image_blending(frames[j].copy(), face, coords[j], masks[j], mcoords[j])
b = time.perf_counter() - t0
print(f"CPU blend (single thread, upstream PIL code): {n / b:.1f} fps")
