"""Shared helpers for the Phase 0 local-AI spike benchmarks."""
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
MODELS = HERE / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# 2-3 sentences for the TTS benchmark (also used as MuseTalk audio).
TTS_TEXT = (
    "We used gRPC between the Kafka consumer and the PostgreSQL write service, "
    "deployed on Kubernetes with Redis caching and a FastAPI gateway. "
    "Can you walk me through why you chose that design, and what you would change at ten times the load?"
)

# ~30 s paragraph for the speech-to-text benchmark.
STT_TEXT = (
    "We used gRPC between the Kafka consumer and the PostgreSQL write service, "
    "deployed on Kubernetes with Redis caching and a FastAPI gateway. "
    "The frontend was a React app written in TypeScript, talking to a GraphQL layer behind an nginx reverse proxy. "
    "Authentication used OAuth with short lived JWT tokens. "
    "We provisioned everything with Terraform on AWS, pushed logs into Elasticsearch, "
    "and ran the CI pipeline in GitHub Actions with Docker images. "
    "When the queue backed up, we added idempotent retries and a dead letter topic so no event was lost."
)

# Technical terms we score separately. Each maps to accepted spellings (normalised: lowercase, no spaces/dots/hyphens).
TERMS = {
    "gRPC": ["grpc"],
    "Kafka": ["kafka"],
    "PostgreSQL": ["postgresql", "postgres"],
    "Kubernetes": ["kubernetes"],
    "Redis": ["redis"],
    "FastAPI": ["fastapi"],
    "React": ["react"],
    "TypeScript": ["typescript"],
    "GraphQL": ["graphql"],
    "nginx": ["nginx", "enginex"],
    "OAuth": ["oauth"],
    "JWT": ["jwt"],
    "Terraform": ["terraform"],
    "AWS": ["aws"],
    "Elasticsearch": ["elasticsearch"],
    "GitHub Actions": ["githubactions"],
    "Docker": ["docker"],
    "idempotent": ["idempotent"],
    "dead letter": ["deadletter"],
}


def gpu_used_mib():
    """Total GPU memory in use (MiB) as reported by nvidia-smi (whole card, all processes)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


class VramSampler:
    """Samples whole-card VRAM in a background thread; reports peak minus the baseline at start."""

    def __init__(self, interval=0.2):
        self.interval = interval
        self.baseline = gpu_used_mib()
        self.peak = self.baseline
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            v = gpu_used_mib()
            if v > self.peak:
                self.peak = v
            time.sleep(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    @property
    def delta(self):
        return self.peak - self.baseline
