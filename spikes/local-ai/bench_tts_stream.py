"""Kokoro time-to-first-audio when the text is split per sentence (how the app would stream)."""
import sys, time
from kokoro import KPipeline
from common import TTS_TEXT
dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
p = KPipeline(lang_code="a", device=dev, repo_id="hexgrad/Kokoro-82M")
list(p("Warm up.", voice="am_michael"))
for _ in range(2):
    t0 = time.perf_counter(); first = None; n = 0
    for r in p(TTS_TEXT, voice="am_michael", split_pattern=r"(?<=[.?!])\s+"):
        if first is None: first = time.perf_counter() - t0
        n += 1
    print(f"{dev}: chunks={n} ttfa={first:.3f}s total={time.perf_counter()-t0:.3f}s")
