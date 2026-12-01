# Repo Prep

Select a repo, paste a job description, and choose the experience level. Then have a spoken mock interview with an AI interviewer, and get constructive feedback at the end.

> **Status:** Phase 0 complete (local AI and prompt-quality spikes passed); Phase 1, the core interview loop, is next. The app is not usable yet. See [docs/PLAN.md](docs/PLAN.md).

## What it does

- **Interviews you about your own project.** Repo Prep reads the repository you pick (docs, APIs, tech stack, services) and writes questions a real interviewer would ask about it. Your job description and level (entry, mid, senior) shape the questions.
- **Talks to you out loud.** The interviewer speaks each question in a calm British male or female voice, shown as an animated audio visualizer that moves with the voice. The question appears in the centre, and you answer out loud.
- **Lets you think first.** Click **Speak** when you're ready, and click it again when you're done. A live caption shows what it hears. You can re-record an answer or fix a misheard word in the transcript before clicking **Next question**.
- **Pushes back like a real interviewer.** If an answer is on the right track but thin, the interviewer asks you to elaborate right away.
- **Gives full feedback at the end.** After the last question, it goes through every question in order. You get what you got right, what was wrong or missing, a model answer for your level, and points to focus on. All of it is saved as a study list.
- **Optional behavioral questions** (STAR format), tied to your project where possible.

## Privacy and cost

The interviewer's voice and the transcription of your answers run **locally on your PC**. Only Claude calls leave your machine. They go straight to Anthropic using **your own API key**, which you can get from [Claude Console](https://platform.claude.com/). Expect roughly $0.60 for the first interview on a repo, and $0.25 to $0.40 after that, on Claude Sonnet (measured in Phase 0). A Claude Pro or Max subscription can't be used, because Anthropic only allows third-party apps to use API keys.

Only transcripts are saved, never audio. They're stored in a local database on your computer.

## Recommended PC specs

A GPU is optional; it just makes transcription faster.

| Tier | Hardware | RAM | Free disk | Experience |
| --- | --- | --- | --- | --- |
| Recommended | Any NVIDIA GPU with 4 GB+ VRAM | 16 GB | 10 GB | Answer transcripts ready in about a second, instant voice |
| Supported | Apple Silicon Mac, or a recent 8-core CPU | 16 GB | 10 GB | A few seconds' wait for transcripts |
| Minimum | Older 4-core CPU | 8 GB | 10 GB | Smaller speech model; slower transcripts and follow-ups |

Requires Windows 10/11 64-bit (macOS 13+ planned), a microphone, and an internet connection for Claude. CPU-only speeds are still being measured.

## Install (planned)

1. Download the latest Windows installer from the [Releases](../../releases) page.
2. Install it. Because the installer isn't code-signed yet, Windows SmartScreen may warn you. Choose **More info**, then **Run anyway**.
3. On first launch, Repo Prep downloads its local AI models (a few GB) and checks your hardware.
4. Paste your Anthropic API key, pick a repo, and start an interview.

## Build from source (planned)

1. Install Node.js (LTS), Python 3.11, and git. On NVIDIA PCs, install the latest driver.
2. Clone this repo and open it in a terminal.
3. Run the setup script. It installs the app's packages, creates a Python environment for the local AI engine, and installs PyTorch (the GPU build if an NVIDIA GPU is found).
4. Run the start command. The first launch downloads the models.

Exact commands will be added once the app exists.

## Tech stack

- **Desktop app:** Electron + React + TypeScript (Vite, Tailwind), with local SQLite (Drizzle ORM). The interviewer visualizer uses Canvas and the Web Audio API
- **Local AI engine:** a single Python sidecar process running faster-whisper large-v3-turbo (speech-to-text) and Kokoro-82M (British voices), on the GPU when available and the CPU otherwise
- **AI:** Anthropic Claude API (Sonnet / Opus for questions and grading, Haiku for quick checks), with structured outputs and prompt caching

## Disclaimer

Repo Prep runs its interviewer voice and transcription on your computer, so performance depends on your hardware. Your code and answers are sent only to Anthropic, using your own API key, to generate questions and feedback. Feedback is AI-generated practice guidance and may contain mistakes. The interviewer voices are Kokoro's built-in synthetic British voices. They aren't cloned from, or meant to imitate, any real person.
