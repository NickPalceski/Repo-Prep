# Phase 0 – Spike A: local AI on the dev PC

Run on 2026-11-28. Hardware: Windows 11, i7-13700KF, 32 GB RAM (**no pagefile**: commit limit = 31.8 GB), RTX 4070 12 GB (driver 617.42, WDDM). About 1.0–1.3 GB of VRAM was already in use by the desktop and other apps (Firefox, Steam, Wallpaper Engine…), so the real budget is roughly 11 GB.

> **Cleanup, 2026-12-01.** The owner rejected the MuseTalk face (it looked like an animated cartoon), and the app now uses an audio visualizer instead. Everything face-related was **removed from disk 2026-12-01**: the `rp-musetalk` conda env, `vendor/MuseTalk` (code + prepared avatar), all face weights (`models/musetalk`: UNet fp32 + fp16, sd-vae, whisper-tiny, DWPose, face parser; `models/torch`: S3FD) and the two MuseTalk videos in `out/`. Whisper large-v3 was also removed (the app uses large-v3-turbo). About 16.5 GB was freed. Sections 3–5 and the MuseTalk scripts are kept as a historical record only and won't run without re-downloading. `rp-speech`, Whisper turbo/small and Kokoro are untouched.

## Verdict

| Component | Real-time? | Key number |
|---|---|---|
| STT: faster-whisper large-v3-turbo (GPU, fp16) | **PASS** | 39 s clip transcribed in 0.61 s (RTF 0.016), 2.4 GB VRAM |
| TTS: Kokoro-82M (GPU) | **PASS** | first audio in 0.12–0.18 s, RTF 0.01, ~1.1–1.8 GB VRAM |
| TTS: Kokoro-82M (CPU only) | PASS, slower | first sentence in 2.1 s, RTF 0.19 |
| Lip-sync: MuseTalk 1.5, upstream realtime script | BORDERLINE | 23.9–24.6 fps end to end (target 25) |
| Lip-sync: MuseTalk, lean runner (section 5) | **PASS** | **34 fps** at batch 4, 36–38 fps at batch 8–20; first frame 0.15 s after audio features |
| All three, upstream MuseTalk in its own process | VRAM PASS, system RAM FAIL | card peak ~8.5 GB; MuseTalk crashed for lack of system memory (commit) |
| All three in **one process**, lean MuseTalk (section 5) | **PASS** | no crash; 24–31 fps even with STT and TTS running nonstop beside it; card peak 7.5–8.9 GB |

The GPU can carry the whole stack. The upstream MuseTalk script falls just short (CPU/GIL-bound blending, and 8–10 GB of committed system memory). A lean runner (fp16 weights built straight on the GPU, no TensorFlow, blending in its own process, everything else sharing one process and one CUDA context) fixes both on this PC. It still leaves only 2–3 GB of free system commit, because on Windows every CUDA allocation also counts against system commit and this PC has no pagefile.

## Environments

Two conda envs, because faster-whisper's CTranslate2 4.x needs CUDA 12 while MuseTalk pins torch 2.0.1 / CUDA 11.8:

| Env | Python | Main packages |
|---|---|---|
| `rp-speech` | 3.11 | torch 2.11.0+cu128, faster-whisper 1.2.1 (ctranslate2 4.9.1), kokoro 0.9.4 / misaki 0.9.4, nvidia-cublas-cu12 + nvidia-cudnn-cu12 9 (DLLs added at runtime), ffmpeg 9.1 (conda-forge) |
| `rp-musetalk` | 3.10 | torch 2.0.1+cu118, mmcv 2.0.1 (prebuilt Windows wheel from download.openmmlab.com), mmdet 3.1.0, mmpose 1.1.0, diffusers 0.30.2, transformers 4.39.2, tensorflow 2.12.0 (from upstream requirements.txt), ffmpeg (conda-forge) |

Install snags (all solved without admin rights):
- `chumpy` (pulled in by mmpose) fails to build with pip's build isolation; `pip install --no-build-isolation chumpy` fixes it.
- openmim downgrades `rich`; reinstalled `rich>=13.8` afterwards (only a pip warning from openxlab remains).
- Kokoro/misaki downloads the spaCy `en_core_web_sm` model by pip on first run. No espeak-ng installed, so out-of-vocabulary words fall back to misaki's own G2P (it worked, but see the pronunciation notes below).
- The MuseTalk download script points at `hf-mirror.com`; I used the official Hugging Face endpoint instead (`download_musetalk_weights.py`), and skipped the training-only SyncNet weights and the v1.0 UNet.

## 1. Speech-to-text: faster-whisper (GPU, float16, beam 5)

Test audio: `out/stt_clip.wav`, 39.4 s, Kokoro `am_michael` reading a paragraph with 19 technical terms (see `common.py`). Median of 3 runs after a warm-up. "Terms" = how many of the 19 terms appear correctly spelled in the transcript. `initial_prompt` lists the terms.

| Model | VRAM (card delta) | Load (first time incl. download) | Time / RTF | WER no prompt | WER with prompt | Terms no prompt | Terms with prompt |
|---|---|---|---|---|---|---|---|
| small | 0.86 GB | 17 s | 0.69 s / 0.017 | 12.2 % | 4.4 % | 16/19 | 18/19 |
| large-v3-turbo | 2.40 GB | 52 s | 0.61 s / 0.016 | 6.7 % | 1.1 % | 17/19 | 18/19 |
| large-v3 | 4.25 GB | 263 s (3 GB download) | 1.65 s / 0.042 | 6.7 % | 1.1 % | 17/19 | **19/19** |

Errors without a prompt: small gave "Posker SQL rights service", "RIDIs", "AUS", "Engine X"; turbo gave "Postgre SQLWrite", "RIDI's", "Oz"; large-v3 gave "RIDI's", "OZ". The prompt fixed all of them except AWS for small/turbo.

Caveat: the clip is synthetic. Some "errors" are Kokoro's pronunciation, not Whisper's hearing: Kokoro reads "AWS" as the word "oz" and "Redis" oddly. Real human speech should be re-tested once someone records a clip; the method in `bench_stt.py` just needs a WAV swapped in.

**Recommendation:** large-v3-turbo plus an `initial_prompt` built from the repository's tech stack. It is as fast as `small`, as accurate as large-v3 on this test, and uses about half of large-v3's VRAM.

## 2. Text-to-speech: Kokoro-82M

Text: 2 sentences (`TTS_TEXT` in `common.py`). Median of 3 runs after a warm-up. WAVs saved in `out/`.

| Voice | Device | Audio length | Time to first audio | Total time | RTF |
|---|---|---|---|---|---|
| am_michael (male) | GPU | 17.5 s | 0.18 s (whole text as one chunk) | 0.18 s | 0.010 |
| af_heart (female) | GPU | 15.9 s | 0.16 s | 0.16 s | 0.010 |
| am_michael | GPU, split per sentence | 17.5 s | **0.12 s** | 0.19 s | – |
| am_michael (male) | CPU | 17.5 s | 3.4 s (one chunk) | 3.4 s | 0.20 |
| af_heart (female) | CPU | 15.9 s | 3.0 s | 3.0 s | 0.19 |
| am_michael | CPU, split per sentence | 17.5 s | **2.1 s** | 3.2 s | – |

VRAM: ~1.1 GB allocated by torch, 1.8 GB card delta including the CUDA context. Model load: 1.9 s once cached (33 s on first run incl. download and spaCy install).

Note: KPipeline only splits on newlines by default, so time-to-first-audio equals the whole synthesis. The app should split per sentence (`split_pattern=r"(?<=[.?!])\s+"`, as in `bench_tts_stream.py`) and stream chunks out. On GPU this does not matter much; on CPU it saves over a second.

Files: `out/tts_male_am_michael_cuda.wav`, `out/tts_female_af_heart_cuda.wav` (and `_cpu` versions).

## 3. Lip-sync: MuseTalk 1.5 (realtime mode, fp16) – removed from disk 2026-12-01

Avatar: the bundled sample `data/video/yongen.mp4` (704×1216, 25 fps, 536-frame loop after mirroring). Audio: the 17.5 s Kokoro male WAV (437 frames). The upstream `scripts/realtime_inference.py` was run unchanged via `bench_musetalk.py`; `profile_musetalk.py` splits GPU from CPU cost.

| Measurement | Result |
|---|---|
| Avatar preparation (face detection, DWPose landmarks, VAE encode, face-parsing masks; one-time per avatar) | **61 s** for 268 source frames |
| Model load at startup | ~15 s (30 s on the first run) |
| Audio feature extraction (whisper-tiny) for 17.5 s audio | 1.5–2.0 s (done up front, per utterance) |
| End to end, saving frames to PNG (produces the video) | 437 frames in 17.8 s = **24.6 fps** |
| End to end, `--skip_save_images`, batch 20 / 8 / 4 | 24.0 / 24.3 / 23.8 fps |
| GPU only (UNet + VAE decode), batch 4 / 8 / 20 | **36.0 / 38.3 / 39.6 fps**; first-batch latency ~110 / 210 / 505 ms |
| CPU blend only (paste face back into frame, upstream PIL code, one thread) | 81 fps |
| VRAM, torch: weights resident | 2.3 GB |
| VRAM, torch peak during generation, batch 4 / 8 / 20 | 2.9 / 3.5 / 5.4 GB allocated (3.5 / 4.7 / 7.6 GB reserved) |
| VRAM, whole-card delta for the upstream script | 7.4 GB (includes DWPose + face parser loaded at import, CUDA context, and the caching allocator) |
| Host RAM (private commit) of the MuseTalk process | **8–10 GB** (tensorflow import, fp32 weights loaded on CPU first, all avatar frames and masks held in RAM) |

Why end-to-end stops at ~24 fps when the GPU can do 36–40 and the blend can do 81: the upstream script runs GPU work and blending as two Python threads in one process, so they fight over the GIL and the blend thread also deep-copies each 704×1216 frame. Batch size makes no difference, which points at that CPU/GIL ceiling rather than the GPU. Putting blending in its own process (or doing the paste on the GPU, or only streaming the 256×256 face crop and compositing in the browser) should get comfortably over 25 fps. A smaller avatar video would also help.

Output video: `out/musetalk_yongen_kokoro_male.mp4` (17.5 s, Kokoro audio muxed in). Logs: `out/musetalk_*.log`, `out/musetalk_profile.txt`.

### Helper models MuseTalk downloads, and their licenses

| Model | Used for | Source | License (as published) |
|---|---|---|---|
| MuseTalk 1.5 UNet (`musetalkV15/unet.pth`, 3.4 GB) | lip-sync generator | TMElyralab/MuseTalk (HF) | MIT; NOTICE says it was trained on HDTF plus a private dataset and to ask the HDTF owners about commercial use |
| sd-vae-ft-mse | latent encode/decode | stabilityai/sd-vae-ft-mse (HF) | MIT (per HF card and MuseTalk NOTICE) |
| whisper-tiny | audio features | openai/whisper-tiny (HF) | MIT / Apache-2.0 |
| DWPose `dw-ll_ucoco_384.pth` | face landmarks (prep only) | yzd-v/DWPose (HF) | Apache-2.0 code; trained on COCO-WholeBody |
| S3FD `s3fd-619a316812.pth` | face detection (prep only) | adrianbulat.com via the vendored face-alignment code; cached in `models/torch/` | face-alignment is BSD-3-Clause |
| BiSeNet face parsing `79999_iter.pth` | face mask for blending (prep only) | ManyOtherFunctions/face-parse-bisent (HF), from zllrunning/face-parsing.PyTorch | code MIT; **weights trained on CelebAMask-HQ, whose dataset terms are non-commercial research only** – check before shipping publicly |
| ResNet-18 ImageNet weights | backbone for the face parser | torchvision | BSD-3-Clause (ImageNet-trained) |
| Sample videos/audio in `data/` | test input only | MuseTalk repo | README: collected from the internet, **non-commercial research only** – do not ship them as the app's avatar |

The face-parsing weights and the HDTF training note are the two licensing items to resolve before a public release. The face parser and detectors only run during avatar preparation, so one option is to prepare the avatar(s) once ourselves and ship only the prepared masks and latents, or swap in a permissively licensed face parser.

## 4. Combined: Whisper + Kokoro + MuseTalk at the same time – MuseTalk removed from disk 2026-12-01

`bench_combined.py` loads MuseTalk first (separate process, rp-musetalk env), then loads faster-whisper large-v3-turbo + Kokoro in the rp-speech process and keeps both busy (transcribe the 39 s clip, synthesise the paragraph, repeat) while MuseTalk generates with batch 4.

| Stage | Whole-card VRAM |
|---|---|
| Idle desktop | 1.2 GB |
| + MuseTalk loaded | 4.9 GB |
| + Whisper turbo + Kokoro loaded and warm | 7.6 GB |
| Peak while all three run | **8.5 GB of 12.3 GB** |

Estimate with large-v3 instead of turbo: about +1.9 GB, i.e. ~10.4 GB peak. Tight but likely fits; turbo leaves ~3.5 GB of headroom.

**VRAM is fine. Host memory is the blocker on this machine.** Free commit at idle was only ~14 GB (32 GB RAM, no pagefile, many apps open). MuseTalk commits ~9 GB and the speech process ~4–5 GB, so free commit fell to ~0.1 GB:
- First attempt (speech loaded first): MuseTalk failed loading its UNet: `DefaultCPUAllocator: not enough memory`.
- Second attempt (MuseTalk first): the run froze, then on retry crashed mid-generation with `numpy ArrayMemoryError: Unable to allocate 3.00 MiB`. So I could not get a MuseTalk fps under contention.

Ways out, roughly cheapest first: (a) let Windows manage a pagefile (a system setting, needs the owner); (b) slim MuseTalk's process for the app: don't import tensorflow, load weights straight to GPU in fp16, keep avatar frames compressed or on disk, unload DWPose/S3FD/face parser after preparation; (c) run with fewer other apps open. (b) is needed anyway for other users' PCs. **Update: (b) plus running everything in one process works on this PC; see section 5.**

## 5. Follow-up: lean MuseTalk runner and single-process test – removed from disk 2026-12-01

`lean_musetalk.py` is the realtime path with the changes the app would make. It uses the same prepared avatar, weights and output quality, and changes no upstream file:
- The UNet is converted once to fp16 (`models/musetalk/musetalkV15/unet_fp16.pth`, 1.7 GB) and built directly on the GPU (meta device + `assign=True` on torch ≥ 2.1). No fp32 copy is held in system RAM.
- `USE_TF=0`, so transformers doesn't import TensorFlow. DWPose, S3FD and the face parser aren't loaded at runtime, because they are only needed for avatar preparation.
- The GPU process converts frames to uint8/BGR on the GPU and sends 256×256 face crops to a separate blend process. The blend process holds the avatar frames, keeping only the unique half of the mirrored loop, and pastes the faces back. No shared GIL, no per-frame deep copy.
- It runs on both torch 2.0.1/cu118 (rp-musetalk env) and torch 2.11/cu128 (rp-speech env, after `pip install diffusers opencv-python-headless librosa einops`). So MuseTalk's runtime does **not** need the old torch. Only avatar preparation (mmpose/mmcv) does.

**Alone** (17.5 s Kokoro audio, rp-musetalk env):

| Batch | End-to-end fps | GPU fps | First frame after features | torch VRAM peak (alloc / reserved) | Process private memory |
|---|---|---|---|---|---|
| 4 | **33.7–34.3** | 34 | 0.14–0.15 s | 2.4 / 2.8 GB | 5.4 GB GPU proc + 1.5 GB blend proc |
| 8 | 36.0 | 36 | 0.25 s | 2.9 / 3.8 GB | 6.4 + 1.5 GB |
| 20 | 37.6 | 38 | 0.55 s | 4.5 / 7.1 GB | 9.7 + 1.5 GB |

Startup is ~4 s (model load 1.5 s). Audio features take ~1.4 s per utterance, or 10 s on the very first call in a fresh env while librosa/numba compile. The app should warm this up at launch. Video encoding through an ffmpeg pipe didn't change the fps. Output: `out/musetalk_lean_kokoro_male.mp4`.

The process's private memory rises with VRAM reserved (5.4 → 6.4 → 9.7 GB as reserved goes 2.8 → 3.8 → 7.1 GB). On Windows (WDDM), CUDA allocations count against the system commit limit, which is why the speech process also shows 6.8–8.5 GB private while using only ~3–4.7 GB of VRAM. On a PC without a pagefile, VRAM use effectively comes out of system RAM as well.

**Two separate processes again (lean MuseTalk + speech process):** still ran out of system commit (one hang, one `ArrayMemoryError`). Each Python+CUDA process costs ~2.5–3 GB of commit on top of its VRAM.

**One process** (`bench_onebox.py`, rp-speech env): Whisper + Kokoro + lean MuseTalk share one CUDA context; only blending is a helper process. Whisper transcribed the 39 s clip and Kokoro synthesised the paragraph **nonstop in a background thread** while MuseTalk rendered 39.4 s of video (985 frames). That is a worst case: in the real interview the user isn't speaking while the interviewer talks.

| Whisper | MuseTalk batch | MuseTalk fps under load | STT time per 39 s clip under load (alone: 0.6 / 1.65 s) | TTS per paragraph | Card VRAM peak | Lowest free system commit |
|---|---|---|---|---|---|---|
| large-v3-turbo | 4 | 23.7 | 3.0 s | 0.9 s | 7.5 GB | 2.9 GB |
| large-v3-turbo | 8 | **30.8** | 5.2 s | 1.4 s | 8.6 GB | 1.7 GB |
| large-v3 | 4 | 25.2 | 11.0 s | 0.9 s | 8.9 GB | 1.7 GB |

(`out/onebox_results.txt` also holds two earlier runs where Kokoro crashed with a dtype error. Cause: `from_pretrained(torch_dtype=fp16)` flips torch's global default dtype while another thread is running. The lean runner now loads in fp32 and casts. Those runs are excluded above.)

Takeaways for the app:
- Run the local AI engine as **one Python sidecar process** (plus a light blend/encode worker), not one process per model.
- Use whisper **large-v3-turbo**. Use MuseTalk **batch 8** if the GPU is shared, batch 4 when idle (lower latency, 34 fps).
- Don't transcribe while the interviewer is speaking. The flow already guarantees this, so in practice MuseTalk gets the ~34 fps "alone" figure.
- Load every model once at launch, before any worker threads start.
- Recommend a Windows-managed pagefile in the first-run hardware check. On this PC it's the remaining risk: with the usual apps open, free commit dips to ~2 GB.

## Disk used

As measured on 2026-11-28, before the cleanup. After the cleanup only `rp-speech` (7.9 GB), `models/whisper` (small + large-v3-turbo, 2.0 GB) and `models/hf` (Kokoro, 0.3 GB) remain, about 10 GB in total.


| Item | Size |
|---|---|
| `models/whisper` (small, large-v3-turbo, large-v3) | 4.9 GB |
| `models/musetalk` (v1.5 UNet fp32 + fp16 copy, VAE, whisper-tiny, DWPose, face parser) | 5.7 GB (the fp32 UNet, 3.4 GB, can go now that the fp16 copy exists) |
| `models/hf` (Kokoro-82M + voices) | 0.3 GB |
| `models/torch` (S3FD) | 0.1 GB |
| `vendor/MuseTalk` (code 0.03 GB + prepared avatar in `results/` 0.46 GB) | 0.5 GB |
| conda env `rp-speech` (now also has diffusers etc. for the lean runner) | 7.9 GB |
| conda env `rp-musetalk` (only needed for avatar preparation now) | 7.5 GB |
| **Total** | **~26.9 GB**. Deleting large-v3 saves 3 GB and the fp32 UNet 3.4 GB |

The envs live in `%USERPROFILE%\miniconda3\envs\`; everything else is under `spikes/local-ai/` (models/, vendor/ and out/ are gitignored; `vendor/MuseTalk/models` is a directory junction to `models/musetalk`).

## Files

- `common.py` – test texts, term list, VRAM sampler
- `bench_tts.py`, `bench_tts_stream.py` – Kokoro
- `bench_stt.py` – faster-whisper
- `download_musetalk_weights.py`, `bench_musetalk.py`, `profile_musetalk.py` – MuseTalk
- `bench_combined.py` – everything at once (upstream MuseTalk, separate processes)
- `lean_musetalk.py` – lean realtime runner (section 5)
- `bench_combined_lean.py` – lean MuseTalk + speech in separate processes (ran out of memory)
- `bench_onebox.py` – everything in one process (run from `vendor/MuseTalk` with the rp-speech env)
- `out/` – WAVs, video, JSON results, logs

## How to reproduce

After the 2026-12-01 cleanup, only benchmarks 1, 1b, 1c and 2 (small and large-v3-turbo; large-v3 re-downloads) run as-is. The MuseTalk rows (3a–5c) need the `rp-musetalk` env, the MuseTalk clone and its weights recreated with the setup commands below.


One-time setup (Git Bash, from the repo root; `~/miniconda3` is Miniconda):

```bash
C=~/miniconda3/Scripts/conda.exe
$C create -y -n rp-speech   -c conda-forge --override-channels python=3.11 ffmpeg
$C create -y -n rp-musetalk -c conda-forge --override-channels python=3.10 ffmpeg
S=~/miniconda3/envs/rp-speech/python.exe; M=~/miniconda3/envs/rp-musetalk/python.exe
$S -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
$S -m pip install faster-whisper kokoro soundfile jiwer psutil nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" \
                  diffusers opencv-python-headless librosa einops
git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git spikes/local-ai/vendor/MuseTalk
$M -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
$M -m pip install -r spikes/local-ai/vendor/MuseTalk/requirements.txt psutil openmim
$M -m pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
$M -m pip install --no-build-isolation chumpy && $M -m pip install mmdet==3.1.0 mmpose==1.1.0 "rich>=13.8"
cd spikes/local-ai && $S download_musetalk_weights.py
# PowerShell: New-Item -ItemType Junction -Path vendor\MuseTalk\models -Target models\musetalk
```

Set `HF_HOME` to `spikes/local-ai/models/hf` and `PYTHONIOENCODING=utf-8` for every run. Then run in this order:

| # | Benchmark | Env | Working dir | Command | Output |
|---|---|---|---|---|---|
| 1 | Kokoro TTS (GPU, also writes the STT clip) | rp-speech | `spikes/local-ai` | `$S bench_tts.py --device cuda` | `out/tts_*_cuda.wav`, `out/stt_clip.wav`, `out/tts_results_cuda.json` |
| 1b | Kokoro TTS (CPU) | rp-speech | `spikes/local-ai` | `$S bench_tts.py --device cpu` | `out/tts_*_cpu.wav`, `out/tts_results_cpu.json` |
| 1c | Kokoro per-sentence streaming | rp-speech | `spikes/local-ai` | `$S bench_tts_stream.py cuda` (or `cpu`) | console |
| 2 | faster-whisper small / large-v3-turbo / large-v3 | rp-speech | `spikes/local-ai` | `$S bench_stt.py` | `out/stt_results.json` |
| 3a | MuseTalk avatar prep + upstream render | any (launches rp-musetalk) | `spikes/local-ai` | `$S bench_musetalk.py prep` | `out/musetalk_yongen_kokoro_male.mp4`, `out/musetalk_prep_bs20.log` |
| 3b | MuseTalk upstream generation fps | any (launches rp-musetalk) | `spikes/local-ai` | `$S bench_musetalk.py gen 4` (also 8, 20) | `out/musetalk_gen_bs*.log` |
| 3c | MuseTalk GPU vs CPU-blend split | rp-musetalk | `spikes/local-ai/vendor/MuseTalk` | `$M ../../profile_musetalk.py` | console (`out/musetalk_profile.txt`) |
| 4a | All three, upstream MuseTalk, separate processes | rp-speech | `spikes/local-ai` | `$S bench_combined.py large-v3-turbo 4` | console (ran out of memory) |
| 5a | Lean MuseTalk runner | rp-musetalk or rp-speech (ffmpeg on PATH) | `spikes/local-ai/vendor/MuseTalk` | `$M ../../lean_musetalk.py --batch 4` (add `--video out.mp4` to encode) | `RESULT` JSON line |
| 5b | All three, lean MuseTalk, separate processes | rp-speech | `spikes/local-ai` | `$S bench_combined_lean.py large-v3-turbo 4` | console (ran out of memory) |
| 5c | All three in one process | rp-speech | `spikes/local-ai/vendor/MuseTalk` | `$S ../../bench_onebox.py large-v3-turbo 8` (also `... 4`, `large-v3 4`) | `out/onebox_results.txt` |

3a must run before 3b, 3c and 5. 1 must run before 2 and 3. Close other GPU-heavy apps for comparable numbers; all VRAM figures are whole-card deltas from `nvidia-smi`.
