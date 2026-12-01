"""Fetch MuseTalk inference weights into spikes/local-ai/models/musetalk (official Hugging Face, not the hf-mirror the upstream script uses).
SyncNet (training-only) is skipped. Run with the rp-speech env (newer huggingface_hub)."""
from huggingface_hub import snapshot_download
from common import MODELS
d = MODELS / "musetalk"
snapshot_download("TMElyralab/MuseTalk", local_dir=d, allow_patterns=["musetalkV15/*", "musetalk/*"])
snapshot_download("stabilityai/sd-vae-ft-mse", local_dir=d / "sd-vae", allow_patterns=["config.json", "diffusion_pytorch_model.bin"])
snapshot_download("openai/whisper-tiny", local_dir=d / "whisper", allow_patterns=["config.json", "pytorch_model.bin", "preprocessor_config.json"])
snapshot_download("yzd-v/DWPose", local_dir=d / "dwpose", allow_patterns=["dw-ll_ucoco_384.pth"])
snapshot_download("ManyOtherFunctions/face-parse-bisent", local_dir=d / "face-parse-bisent", allow_patterns=["79999_iter.pth", "resnet18-5c106cde.pth"])
print("done")
