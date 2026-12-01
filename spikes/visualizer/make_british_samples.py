"""Generate the British-English Kokoro samples (built-in voices only, no cloning) plus word timings.

Run with the rp-speech env from the repo root:
    set HF_HOME=spikes/local-ai/models/hf
    python spikes/visualizer/make_british_samples.py
Writes spikes/visualizer/samples/british/<voice>_<speed>.wav and samples/british/manifest.json.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline

HERE = Path(__file__).resolve().parent
OUT = HERE / "samples" / "british"
OUT.mkdir(parents=True, exist_ok=True)
SR = 24000

QUESTION = (
    "We used gRPC between the Kafka consumer and the PostgreSQL write service, deployed on Kubernetes "
    "with Redis caching and a FastAPI gateway. Can you walk me through why you chose that design, and "
    "what you would change at ten times the load?"
)
# Kokoro's built-in British English voices (lang code 'b'). Grades are from the model card's VOICES.md.
VOICES = {
    "bf_emma": ("female", "B-"), "bf_isabella": ("female", "C"), "bf_alice": ("female", "D"), "bf_lily": ("female", "D"),
    "bm_george": ("male", "C"), "bm_fable": ("male", "C"), "bm_lewis": ("male", "D+"), "bm_daniel": ("male", "D"),
}
SPEEDS = [1.0, 0.92]
DEFAULTS = {"male": "bm_daniel", "female": "bf_emma", "speed": 0.92}


def words_from_tokens(tokens, offset):
    """Kokoro tokens -> display words with absolute start/end seconds; punctuation joins the previous word."""
    words = []
    for t in tokens:
        text = t.text
        if not text:
            continue
        start = t.start_ts if t.start_ts is not None else None
        end = t.end_ts if t.end_ts is not None else None
        if re.fullmatch(r"[^\w]+", text) and words:
            words[-1]["text"] += text
            if end is not None:
                words[-1]["end"] = round(offset + end, 3)
            continue
        words.append({
            "text": text,
            "start": round(offset + start, 3) if start is not None else None,
            "end": round(offset + end, 3) if end is not None else None,
        })
    return words


def main():
    pipe = KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M")
    manifest = {"question": QUESTION, "defaults": DEFAULTS, "samples": []}
    for voice, (gender, grade) in VOICES.items():
        for speed in SPEEDS:
            t0 = time.perf_counter()
            chunks, words, offset = [], [], 0.0
            for r in pipe(QUESTION, voice=voice, speed=speed, split_pattern=r"(?<=[.?!])\s+"):
                audio = r.audio.detach().cpu().numpy()
                words += words_from_tokens(r.tokens or [], offset)
                chunks.append(audio)
                offset += len(audio) / SR
            wav = np.concatenate(chunks)
            name = f"{voice}_{speed:.2f}.wav"
            sf.write(OUT / name, wav, SR)
            # Fill any missing timestamps by interpolating between neighbours.
            for i, w in enumerate(words):
                if w["start"] is None:
                    prev_end = words[i - 1]["end"] if i else 0.0
                    w["start"] = prev_end or 0.0
                if w["end"] is None:
                    w["end"] = w["start"]
            manifest["samples"].append({
                "voice": voice, "gender": gender, "grade": grade, "speed": speed,
                "file": f"samples/british/{name}", "duration": round(len(wav) / SR, 3), "words": words,
            })
            print(f"{name}: {len(wav) / SR:.1f}s audio, {len(words)} words, {time.perf_counter() - t0:.2f}s")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("manifest written")


if __name__ == "__main__":
    main()
