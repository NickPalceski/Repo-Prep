# Interviewer visualizer prototype

A standalone prototype of the Repo Prep interviewer visual: a circle in the centre ringed by radial bars that move with the interviewer's voice. It has no build step and no external dependencies.

## Open it

Serve this folder with any static server, then open the page:

```powershell
cd spikes/visualizer
python -m http.server 8000
```

Then open http://localhost:8000. Opening `index.html` straight from disk (`file://`) usually blocks loading the audio samples, so use a server.

## What to try

- **Male voice / Female voice** play the default British voices: Kokoro-82M `bm_daniel` and `bf_emma` at 0.92× speed (the owner's picks). The bars follow the real audio, and the question text appears in the circle. Each word lights up at the moment Kokoro says it, using Kokoro's own timestamps.
- **Audition a British voice** lists all 8 built-in British voices (`bm_george`, `bm_fable`, `bm_lewis`, `bm_daniel`, `bf_emma`, `bf_isabella`, `bf_alice`, `bf_lily`) at 1.00× and 0.92×. Picking one plays it; **Play** replays it. Only built-in voices are used, with no cloning or imitation of real people.
- **Mic** drives the bars from your microphone in a calmer green, and shows a placeholder live caption in the circle. The caption is simulated: it types a canned answer only while you're talking. There's no real speech-to-text here.
- When nothing is playing, the ring breathes slowly.
- With the OS "reduce motion" setting on, the bars become a single ring whose thickness follows the level, and there's no breathing.

## Files

- `index.html` – page markup
- `styles.css` – dark theme and layout
- `visualizer.js` – the `Visualizer` class (canvas drawing, reads an `AnalyserNode`) plus this page's demo wiring
- `samples/british/` – 16 WAVs (8 voices × 2 speeds) and `manifest.json` (defaults plus per-word timings)
- `make_british_samples.py` – regenerates `samples/british/` (built-in voices only). From the repo root, with `HF_HOME` set to `spikes/local-ai/models/hf`: `%USERPROFILE%\miniconda3\envs\rp-speech\python.exe spikes/visualizer/make_british_samples.py`. Change the defaults in its `DEFAULTS` dict

`Visualizer` owns no audio. You `attach(analyser, "voice" | "mic")` and `detach()` it, so it can drop into the React app as the first implementation of the planned `InterviewerVisual` Strategy (see docs/PLAN.md).
