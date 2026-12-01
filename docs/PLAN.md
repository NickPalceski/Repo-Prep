# Repo Prep: Product & Technical Plan

Last updated 2026-12-01. Phase 0 is complete: the local AI spike (Spike A) and the prompt-quality spike (Spike B) both passed, the interviewer visual changed from a face to an audio visualizer, and the voices are British. Phase 1 (core loop MVP) is next. The prompt-quality spike (Spike B) is next.

## Summary

Repo Prep is a desktop app (Electron + React + TypeScript). It takes a chosen repo, a job description and a level, and turns them into a spoken mock interview. The interviewer is a voice with an animated audio visualizer: a circle with radial bars that move with the voice. A sequential debrief at the end is saved as a study list.

1. **Claude subscriptions can't power this app.** Anthropic's terms say third-party apps must use API keys. They may not offer Claude.ai login or route requests through Free, Pro or Max plans. Every user, the owner included, pastes their own Anthropic API key.
2. **Everything except Claude runs free on the PC.** The voice (Kokoro) and transcription (Whisper) run locally, on the GPU when there is one and on the CPU otherwise. The only bill is Claude: measured in Phase 0 at about $0.63 for the first interview on a new repo, and $0.25 to $0.40 for later interviews on the same repo. Cloud voice and transcription vendors are optional, using each user's own keys.
3. **The interview is mostly scripted.** Questions are generated before the interview starts, and scored feedback waits until the end. The one live moment is a quick check after each answer. If the answer is thin, the interviewer asks for elaboration right then.

## Platform

- Desktop first. Windows comes first, since the build PC is an i7-13700KF with 32 GB RAM and an RTX 4070 (12 GB). macOS follows.
- The UI is React, so a browser version and a mobile companion (study list first) can reuse it later.

## Stack and architecture

| Layer | Choice |
| --- | --- |
| UI | React + TypeScript + Vite, Tailwind |
| App shell | Electron (bundled Chromium, so Web Audio and the mic behave the same on every OS) |
| Local AI engine | One Python sidecar process over localhost running faster-whisper (speech-to-text) and Kokoro (voice). It uses the GPU when available and the CPU otherwise. Running everything in one process avoids loading the CUDA runtime twice |
| Interviewer visual | Rendered in the UI (Canvas + Web Audio), no AI model. See "Interviewer visual" |
| AI | Anthropic Claude API via the official TypeScript SDK |
| Storage | SQLite (better-sqlite3 + Drizzle ORM) |
| Secrets | OS keychain (Electron safeStorage) |
| Packaging | electron-builder; GitHub Actions builds installers on tagged releases |

Everything runs on the PC. Only Claude calls leave the machine, using the user's own API key. Tauri 2 was considered as an alternative. Electron won because the media layer is more reliable and the whole app can be written in one language.

### Design patterns

Use these where they fit. All spike and app code follows them. For example, the spike's Whisper and Kokoro wrappers get a shared provider interface when they move into the app.

| Pattern | Where it's used |
| --- | --- |
| Strategy + Adapter | Voice, transcription and LLM providers. Local and cloud options swap behind one interface per job (e.g. Kokoro or ElevenLabs behind `VoiceProvider`). The interviewer visual is also a Strategy (`InterviewerVisual`): the audio visualizer now, a realistic face as a possible later mode |
| Factory | Picks the providers and the visual mode at startup, based on the first-run hardware check and the keys the user has saved |
| State machine | The interview session: setup → preparing → asking → listening → reviewing answer → follow-up → grading → debrief → complete. Buttons (Speak, Next, Re-record) can't fire out of order |
| Pipeline | Repo ingestion: scan → detect stack → pick files → summarize → user correction → cache |
| Facade | The app's single client for the local AI sidecar. The UI never talks to the separate models directly |
| Observer / event bus | Sidecar progress, live captions, model downloads, and audio levels for the visualizer |
| Repository | All SQLite data access |

## Interviewer visual: audio visualizer

The interviewer has no face. The centre of the interview screen is a circle ringed by radial bars, like a music visualizer, that grow and shrink with the interviewer's voice.

- **Driven by the real audio.** Kokoro's output plays through a Web Audio `AnalyserNode`. Each frame reads `getByteFrequencyData` and maps the speech band onto 64 to 96 bars around the circle. Bars are smoothed (analyser smoothing plus a fast-attack, slow-release envelope), so they move fluidly instead of flickering.
- **Idle breathing.** When nothing is playing, the bars and circle pulse slowly and gently, so the screen never looks frozen.
- **User's turn.** While the user answers, the bars follow the microphone level in a calmer second colour. That shows the mic is picking them up.
- **Text in the circle.** The circle is not a button. It shows the current question while the interviewer speaks, and the live speech-to-text caption while the user answers. The Speak, Re-record and Next controls stay below it.
- **Accessibility.** With `prefers-reduced-motion`, the bars are replaced by a simple level ring and there is no breathing animation. Text stays readable at all times.
- **Voices.** The user picks a male or female British voice (see "Voice"). There is no avatar.

A standalone prototype is in [spikes/visualizer/](../spikes/visualizer/). It plays the British Kokoro samples with word-timed highlighting, has a dropdown to audition every voice, and has a mic mode. Its `Visualizer` class is meant to drop into the React app.

### Deferred: realistic face

A photoreal face is deferred. It may come back as an optional visual mode behind the same `InterviewerVisual` Strategy.

Phase 0 tried MuseTalk 1.5, which redraws a 256 × 256 mouth region over a base video of a person. It was fast enough: on the RTX 4070 it reached 34 fps alone and 24 to 31 fps with Whisper and Kokoro also busy. The owner rejected the demo because it looked like an animated cartoon rather than a real person: a low-resolution mouth redraw over a base video doesn't look natural.

If the face is revisited, these items from Phase 0 still apply:
- It needs a single sidecar process and a pagefile on Windows, because GPU memory counts against system memory.
- MuseTalk's face-parsing weights (trained on CelebAMask-HQ) and its sample videos are non-commercial only.
- MuseTalk's NOTICE asks commercial users to check with the HDTF dataset owners.

All MuseTalk files were removed from disk on 2026-12-01, freeing about 16.5 GB along with Whisper large-v3: its conda env, code, weights, helper models and output videos. The numbers and the lean runner script are kept as a record in [spikes/local-ai/RESULTS.md](../spikes/local-ai/RESULTS.md).

## Voice

| Job | Local default | Optional cloud (user's key) |
| --- | --- | --- |
| Speech-to-text | faster-whisper **large-v3-turbo** on the GPU. It transcribes a 39 s answer in 0.6 s using 2.4 GB VRAM, and word error rate drops from 6.7% to 1.1% when given a prompt of the repo's terms. On CPU-only PCs, a smaller model (`small` or `base`); CPU speeds are still to be measured | AssemblyAI or Deepgram |
| Interviewer voice | Kokoro-82M (Apache-2.0) with its **built-in British English voices** (lang code `b`), for a calm, composed, refined assistant feel. Defaults: **`bm_daniel`** (male) and **`bf_emma`** (female) at **0.92× speed**. The other built-in British voices (`bm_george`, `bm_fable`, `bm_lewis`, `bf_isabella`, `bf_alice`, `bf_lily`) can be chosen in settings. It streams sentence by sentence, with first audio under 0.2 s on the GPU and about 2 s on CPU only | ElevenLabs |

The owner picked the defaults by listening in the prototype: `bm_daniel` (male) and `bf_emma` (female). The slightly slower speed sounds more measured. **No voice cloning:** only Kokoro's built-in voices are used, and the app never imitates a real actor's or character's voice. Kokoro returns per-word timestamps, which the UI can use to highlight the question text as it's spoken.

Give Whisper the repo's own terms as a prompt. Transcribe in chunks while the user speaks, so the final text is ready within 1 to 2 seconds. Synthesize each question during "Preparing your interview", so playback starts instantly even on CPU.

## Repository ingestion

The repo can come from a local folder (v1), a public GitHub URL, or a private GitHub repo via Connect GitHub (later).

1. **Scan (no AI):** honor .gitignore and skip binaries, lockfiles, vendored and generated code, and oversized files.
2. **Detect the stack (no AI):** read manifests, Dockerfiles, compose, Kubernetes/Terraform and CI files.
3. **Find important files (no AI):** READMEs and docs, OpenAPI/GraphQL schemas, routes, DB schemas and migrations, entry points, tests.
4. **Summarize (Claude):** send about 100K to 150K tokens of selected files and get back a structured repo profile. It covers purpose, stack, services, APIs, data stores, design decisions and trade-offs, weak spots, and a glossary.
5. **User corrects it:** "What did you personally build?" and "Anything wrong here?"
6. **Cache it:** store it in SQLite and reuse it with prompt caching.

## Claude integration

- Users connect by pasting their own Anthropic API key from Claude Console. It's stored in the OS keychain, and calls go directly to Anthropic.
- Using subscription OAuth or Claude.ai login in third-party apps isn't permitted (see Anthropic's legal and compliance page for Claude Code: https://code.claude.com/docs/en/legal-and-compliance).
- Bedrock, Vertex AI and Foundry credentials can be added later for enterprise users.

| Task | Model | Price per 1M tokens (in / out) | Est. per interview |
| --- | --- | --- | --- |
| Repo profile, questions, grading | Claude Sonnet 5.5 (`claude-sonnet-5-5`), effort medium | $2 / $10 | measured: ≈ $0.63 on a new repo (profile $0.23 + 12 questions $0.25 + grading $0.15), ≈ $0.25–0.40 on a repo already profiled |
| Same, highest quality | Claude Opus 5.5 (`claude-opus-5-5`) | $4 / $20 | about $0.60 to $1.00 |
| Live elaboration check, small steps | Claude Haiku 5.5 (`claude-haiku-5-5`), effort low | $0.10 / $0.50 | measured: ≈ $0.0002 per check, p50 1.4 s |

Use structured outputs (`output_config.format` with Zod schemas) for the profile, questions, live check and feedback, and set `output_config.effort` explicitly on every call. These models reject forced `tool_choice` and `temperature`. Handle `stop_reason: "refusal"` and use the server-side refusal fallback on Sonnet.

Prompt caching: the repo context is the first system block with `cache_control`. Phase 0 found that changing the structured-output schema between calls breaks the cache (see Phase 0 results), so the profile is generated once per repo and saved in SQLite. The question call uses the saved profile plus a small set of key files rather than relying on a cross-call cache. The prompts are versioned files in [spikes/prompts/prompts/](../spikes/prompts/prompts/) and move into the app as-is.

## Interview flow

**Setup:** pick a repo, paste the job description, and choose:

- the level (entry, mid or senior)
- the length (8, 12 or 15 questions)
- the interviewer voice (male or female)
- whether to include behavioral questions

**Each question carries:**

- the question text
- a category: project deep-dive, architecture and trade-offs, debugging and incidents, scaling, JD skill bridge, ownership, or behavioral (STAR)
- why an interviewer would ask it
- a reference answer for the chosen level
- a rubric of must-mention and nice-to-have points
- a likely follow-up

**During the interview:**

- The interviewer asks the question. The visualizer moves with the voice, and the question text shows in the circle.
- The user thinks with no timer by default.
- **Speak** starts recording, and the circle shows a live caption. Clicking **Speak** again ends the answer.
- The transcript appears. The user can click **Re-record** to replace the answer, or edit the text to fix a misheard word.
- **Next question** submits the final answer.

**Live elaboration check:**

1. After the answer is submitted, a fast Claude call (Haiku 5.5, or Sonnet 5.5 at low effort) compares it with the rubric. This takes about 1 to 2 seconds.
2. If the answer is on track but thin, the interviewer asks one neutral follow-up aimed at the biggest missing point.
3. The default is at most one follow-up per question; a setting allows up to two. Wrong answers aren't probed, and nothing reveals whether an answer was right. The user can skip the follow-up.

**End debrief:** the interviewer narrates the debrief in question order while the written report fills in beside it.

| Outcome | Debrief |
| --- | --- |
| Right but thin | Shows the original answer plus the elaboration, what was right, and what's still missing |
| Partly right | What was right, corrections, missing points |
| Wrong | The correct answer and focus points |
| Strong | Confirms it and explains why it was strong |
| Skipped | The reference answer and focus points |

**Study list item:** question, transcript, follow-up and its answer, outcome, score (1 to 5), what was right, what was wrong or missing, reference answer, focus points. The list can be filtered, items can be marked as reviewed, and weak questions can be re-practiced.

## Data model (SQLite)

| Table | Key fields |
| --- | --- |
| ProviderConnection | provider, keychain_ref, model_pref, status |
| Repository | id, name, source, path_or_url, last_commit, scanned_at |
| RepoProfile | repository_id, version, profile_json, user_notes, token_count |
| JobTarget | id, title, company, description_text, level |
| InterviewSession | id, repository_id, job_target_id, level, model, voice, include_behavioral, status, started_at, ended_at, cost_estimate |
| Question | id, session_id, order, category, text, why_asked, reference_answer, rubric_json, follow_up |
| Answer | question_id, transcript, follow_up_text, follow_up_transcript, duration_sec, attempts, edited, skipped (no audio stored) |
| Feedback | question_id, outcome, score, got_right, got_wrong, focus_points, reviewed |

## PC requirements

The GPU is optional. It only speeds up transcription and voice.

| Tier | Hardware | Experience |
| --- | --- | --- |
| Recommended | Any NVIDIA GPU with 4 GB+ VRAM, 16 GB RAM | Whisper large-v3-turbo; answer transcripts ready in about a second; instant voice |
| Supported | Apple Silicon Mac, or a recent 8-core CPU, 16 GB RAM | Runs on CPU (or Apple GPU); a few seconds' wait for transcripts; questions pre-synthesized |
| Minimum | Older 4-core CPU, 8 GB RAM | Smaller Whisper model; slower transcripts and follow-ups |

Plan for about 10 GB of free disk for the app and models. No pagefile changes are needed. CPU-only speeds are still to be measured.

## Roadmap

| Phase | Scope | Gate to move on |
| --- | --- | --- |
| 0. Spikes | Spike A (done): Whisper accuracy on tech terms, Kokoro voices, face test (rejected), audio-visualizer prototype. Spike B (done): repo-profile, question and grading prompts tested on 3 real repos against a sample-answer set | Local voice and transcription run acceptably (met); prompts grade sample answers correctly (met: 36/36) |
| 1. Core loop MVP | Local repo, JD, level, questions (incl. behavioral); Speak / Re-record / edit / Next; live elaboration check; end grading, debrief, study list; Kokoro voice with the audio visualizer | Owner finishes 5 real practice interviews and finds the feedback useful |
| 2. Polish | Visualizer and voice polish, narrated debrief, CPU-only tuning, optional cloud voice/transcription vendors; optionally revisit a realistic face as a separate visual mode | The interview feels natural and Claude cost per session has been measured |
| 3. Public release | Connect Claude onboarding, Connect GitHub, model download manager; Windows installer on GitHub Releases, README clone steps, first-run hardware check | 10 outside testers complete sessions without help |
| 4. Web and mobile | Browser version, mobile study-list companion, optional sync | n/a |

## Phase 0 results

**Spike A: local AI on the RTX 4070 PC: passed** (2026-11-28). Full numbers and reproduction steps are in [spikes/local-ai/RESULTS.md](../spikes/local-ai/RESULTS.md).

| Component | Result | Verdict |
| --- | --- | --- |
| Whisper (faster-whisper large-v3-turbo) | 0.6 s for a 39 s answer, 2.4 GB VRAM, WER 6.7% → 1.1% with a repo-terms prompt | Pass |
| Kokoro-82M | First audio 0.12 to 0.18 s on GPU (2.1 s CPU only), about 100× faster than real-time on GPU, ~1.5 GB VRAM | Pass |
| MuseTalk 1.5 face (lean script) | 34 fps alone, 24 to 31 fps with Whisper and Kokoro busy | Fast enough, but **rejected** (2026-12-01): looked like an animated cartoon, not a real person |
| Interviewer visual | Switched to a radial audio visualizer; prototype in [spikes/visualizer/](../spikes/visualizer/) | Adopted |
| Interviewer voices | Kokoro built-in British voices; defaults `bm_daniel` / `bf_emma` at 0.92× (male default chosen by the owner); all 8 British voices × 2 speeds generated for audition (2026-12-01) | Adopted |

Plan changes from Spike A:
- The interviewer is a voice plus an audio visualizer. A realistic face is deferred (see "Deferred: realistic face").
- The local AI engine is a single Python sidecar process running only Whisper and Kokoro, on the GPU when available and the CPU otherwise.
- Load both models once at app launch, before any worker threads start.
- Use Whisper large-v3-turbo with a repo-terms prompt on GPU, and a smaller model on CPU-only PCs.
- Split Kokoro output by sentence and stream it.
- Use Kokoro's British voices (`bm_daniel` / `bf_emma` at 0.92×), with no voice cloning.
- The face files were deleted from disk to free space (2026-12-01).

**Spike B: prompt quality on 3 real repos (Repo A / B / C, the owner's private projects: a Java plugin, a Python data-analysis app, a TypeScript web app): passed** (2026-12-01). Spend $2.70. Outputs generated from those repos (profiles, questions, answers, grades, usage logs) are kept locally in the gitignored `spikes/prompts/private/` folder and are excluded from git. Aggregate metrics are in [spikes/prompts/RESULTS.md](../spikes/prompts/RESULTS.md).

| Check | Result | Verdict |
| --- | --- | --- |
| Question grounding | 72/72 questions cite real repo files; 0 invented paths; 2 STAR questions per set | Pass |
| Live elaboration check (Haiku 5.5, low) | 36/36 probe decisions correct; p50 1.44 s, p95 3.29 s | Pass |
| Final grading (Sonnet 5.5, medium) | 36/36 outcomes correct (strong/thin/partial/wrong); no prompt revision needed | Pass |
| Cost per 12-question interview | ≈ $0.63 new repo, ≈ $0.25–0.40 after | A bit over the $0.50 estimate on first use |

**Phase 0 gate: passed.** Both gate conditions are met, so Phase 1 can start. The grading result has a caveat: the 36 test answers are synthetic and cleanly separated, so 100% is an upper bound.

Plan changes from Spike B:
- Profile once per repo (about 45 s) and save it; show staged progress during "Preparing your interview" (about 1.5 minutes on a new repo).
- Generate one level at a time and pass in recently asked questions, so levels and repeat sessions don't overlap.
- Live check v2: never quote the candidate's claim back and never use "actually", so follow-ups can't hint at correctness. Start the check as soon as the transcript is final.
- Phase 1 adds a human-labeled regression set: 10–20 of the owner's real spoken answers, rerun on every prompt change.

## Distribution

The main path is a Windows installer on GitHub Releases, built by GitHub Actions on tagged releases. Developers can clone and build instead. Models aren't bundled; they download on first run. The installer is unsigned at first, so Windows shows a SmartScreen warning; code signing can be added later. macOS builds need Apple notarization.

## Risks

- **Grading quality comes first.** Keep the sample-answer test set (strong, thin, partial, wrong) from Spike B, add real labeled answers, and rerun both on every prompt change.
- **Preparation time.** About 1.5 minutes on a new repo. Cache the profile and show progress.
- **CPU-only PCs.** Transcription speed without a GPU is unmeasured. Measure it, use a smaller Whisper model on CPU, and pre-synthesize questions.
- **Model download size.** Show a progress bar and offer quality levels.
- **Anthropic policy changes.** Stay on API keys only.
- **Large repos.** Use size caps and a user-editable profile.
