# Phase 0 – Spike B: prompt quality and reliability

Run on 2026-12-01 against three of the owner's private projects, read-only:
- **Repo A:** a Java plugin project with a SQL database.
- **Repo B:** a Python data-analysis project with a web frontend.
- **Repo C:** a TypeScript full-stack web app.

Models: `claude-sonnet-5-5` for profile, job description, questions, sample answers and grading; `claude-haiku-5-5` for the live elaboration check. All JSON came back through structured outputs (`output_config.format`) with zero parse failures and zero refusals.

> **Privacy:** everything generated from those repos stays in the gitignored `spikes/prompts/private/` folder and is never committed: ingested file packs, profiles, job descriptions, questions, sample answers, live-check and grading outputs, the usage log, the repo list, and an unredacted copy of this report. This public report keeps only aggregate numbers and a fictional example.

## Verdict

| Check | Result | Target | Pass? |
|---|---|---|---|
| Questions grounded in the real repo | **72/72** cite at least one real file path (automated check against the repo's file list); 0 invented paths; exactly 2 behavioral (STAR) questions per set | Grounded, not generic | Pass |
| Live elaboration check (Haiku 5.5, effort low) | **36/36** correct decisions (strong → move on, thin and partial → probe, wrong → don't probe); latency **p50 1.44 s, p95 3.29 s**, max 3.55 s | Probe the right answers, ~1-2 s | Pass (p95 a bit high) |
| Final grading (Sonnet 5.5, effort medium) | **36/36** outcomes match the labels (100%); mean score strong 5.0, thin 2.2, partial 2.2, wrong 1.0 | ≥ 85% | Pass, no revision needed |
| Cost of one 12-question interview | **≈ $0.63** on a new repo, **≈ $0.25–0.40** reusing a saved profile | $0.30–0.50 planned | A bit over plan for a new repo, within plan after that |
| Spike spend | **$2.70** (actual, from `usage`) | < ~$3 | Pass |

**Phase 0 gate ("prompts grade sample answers correctly") passes**, with one big caveat. The sample answers were written by Sonnet from the rubric, so the four labels are cleanly separated, and the same model family grades them. Real answers will be fuzzier, so 100% overstates real-world accuracy. Phase 1 should add a small human-labeled set from the owner's own spoken practice answers (see "Problems found").

## How to rerun

You need Node 20+ and `ANTHROPIC_API_KEY` in the repo-root `.env` (see `.env.example`). The key is read with `process.loadEnvFile` and never printed. List the repos to test in `private/repos.json`, using the same shape as `repos.example.json`.

```powershell
cd spikes/prompts
npm install
npx tsx src/run.ts ingest      # scan + select files + count tokens (no paid calls)
npx tsx src/run.ts profile     # Sonnet: repo profiles          (~$0.68)
npx tsx src/run.ts questions   # Sonnet: JD + 3 levels x 8 Qs    (~$1.61, see caching note)
npx tsx src/run.ts answers     # Sonnet: 36 labeled sample answers (~$0.08)
npx tsx src/run.ts livecheck   # Haiku: live elaboration check   (~$0.01)
npx tsx src/run.ts grade       # Sonnet: grade 36 answers, prompt v1 (~$0.33); add --prompt v2 for a revised prompt
npx tsx src/run.ts report      # metrics -> private/out/metrics.json (no paid calls)
npx tsc --noEmit               # type-check
```

Each stage reads the previous stage's JSON from `private/out/` and appends to `private/out/usage.json`. A budget guard stops paid calls at $3.00 total.

## Code layout (design patterns)

| File | Pattern / role |
|---|---|
| `src/ingest.ts` | **Pipeline** of `PipelineStep`s. `ScanStep` uses `git ls-files -co --exclude-standard` (so `.gitignore` is honored) and skips build/vendor dirs, lockfiles, binaries and files over 120 KB. `DetectStackStep` reads manifests, Docker, Prisma, Vercel and CI files. `SelectFilesStep` scores README/docs, manifests, schemas, API routes, entry points and core modules. `FitBudgetStep` fills greedily to 90K tokens and verifies with `messages.countTokens` |
| `src/llm.ts` | **Strategy**: the `LLMProvider` interface and its `AnthropicProvider` implementation. It uses `client.beta.messages.parse` with `betaZodOutputFormat`, sets `output_config.effort` explicitly, puts `cache_control` on the repo context, enables the server-side refusal fallback (`fallbacks: "default"`) on Sonnet, and handles `refusal` and `max_tokens`. `UsageLedger` tracks cost and enforces the budget guard |
| `src/schemas.ts` | **Typed result schemas** (Zod): `RepoProfile`, `JobDescription`, `QuestionSet`, `SampleAnswers`, `LiveCheck`, `Grade`. Each schema is both the structured-output format and the TypeScript type |
| `src/run.ts` | Stage runner, metrics |
| `prompts/*.v1.md` | **Versioned prompts**: `profile`, `jd`, `questions`, `answers`, `livecheck`, `grade`. They are generic and contain nothing from the test repos |

## 1. Ingestion

| Repo | Files kept | Selected | Context tokens |
|---|---|---|---|
| Repo A | 45 | 42 | 56,050 |
| Repo B | 40 | 33 | 52,611 |
| Repo C | 56 | 50 | 84,534 |

Skipped files were build directories, lockfiles and generated files, binaries (30 data files in one repo), and one oversized file. All three repos are small, so almost every source file fit under the 90K budget. Selection ranking for large repos is untested.

## 2. Repo profiles (Sonnet 5.5, effort medium)

The profiles found 5–10 services and 11–13 weak spots per repo, each with an evidence file. The weak spots were real issues an interviewer would probe: duplicated state, resource handling, algorithmic complexity, serverless lifecycle bugs, and docs that disagree with the code. Each one pointed at a specific file; they haven't been verified line by line. Each profile took 31–56 s.

## 3. Job descriptions and questions

Each repo got one realistic job description matching its stack. Every question set has 8 questions, exactly 2 `behavioral_star`, and a mix of deep-dive, trade-off, debugging, scaling, JD-bridge and ownership categories. All 72 questions list real repo paths in `grounding`, and they name specific classes, functions, routes and tables rather than asking generic questions. Each set took 35–50 s.

## 4. Sample-answer test set

The test set is 9 mid-level technical questions (3 per repo, spread across categories) with 4 answers each, labeled strong, thin, partial and wrong: 36 answers in all. A separate prompt (`answers.v1.md`) wrote them, and it never sees the grader's or the live check's prompts. The answers are spoken-style, with filler words, self-corrections and speech-to-text slips. Typical lengths in words: strong 140–205, thin 39–58, partial 80–120, wrong 76–111.

## 5. Live elaboration check (Haiku 5.5, effort low)

| Label | → enough | → thin (probe) | → off_track (no probe) |
|---|---|---|---|
| strong (9) | **9** | 0 | 0 |
| thin (9) | 0 | **9** | 0 |
| partial (9) | 0 | **9** | 0 |
| wrong (9) | 0 | 0 | **9** |

The probe decision was correct for 36 of 36 answers. Latency, measured sequentially as wall time per call: p50 1.44 s, p95 3.29 s, max 3.55 s. Each call cost about $0.0002. Follow-ups were short, neutral, and aimed at the biggest missing must-mention point.

## 6. Final grading (Sonnet 5.5, effort medium, prompt v1)

| Label ↓ / outcome → | strong | thin | partial | wrong |
|---|---|---|---|---|
| strong (9) | **9** | | | |
| thin (9) | | **9** | | |
| partial (9) | | | **9** | |
| wrong (9) | | | | **9** |

Accuracy was 100% (36 of 36), so no prompt revision was needed and no v2 was run. Mean scores: strong 5.0, thin 2.22, partial 2.22, wrong 1.0. Each grade took about 5.6 s and cost about $0.009.

### Debrief entry format (fictional example)

This example is invented to show the shape of a study-list item. It is not taken from the test repos.

**"TodoCloud" (fictional), mid: thin (score 2)**
> Q: "Your task API caches list results in memory. What happens when you run two instances behind a load balancer?"
> Answer: "Um, I guess the cache could be a bit stale sometimes, so I'd maybe lower the TTL."
> - **Right:** noticed that staleness is possible; a TTL is one lever.
> - **Missing:** each instance has its own cache, so users can see different data depending on which instance they hit; writes on one instance don't invalidate the other; options include a shared cache (e.g. Redis) or cache invalidation on write.
> - **Focus:** per-process vs shared caches; invalidation strategies; consistency trade-offs.
> - **Debrief line:** "You spotted that the cache can go stale, which is the right instinct. Next time, explain why two instances make it worse and how a shared cache or invalidation on write fixes it."

## 7. Cost

Actual spike spend was **$2.70** (sum of `usage` across 90 calls, at Claude API list prices). By task: profiles $0.68, JDs $0.51, questions $1.10, sample answers $0.08, live checks $0.007, grading $0.33.

Measured averages per call:

| Call | Input (uncached) | Cache write | Cache read | Output (incl. thinking) | Cost | Latency |
|---|---|---|---|---|---|---|
| Repo profile | 257 | 65,897 | 0 | 6,007 | $0.225 | 44 s |
| 8 questions, cache cold | ~7.5K | ~65K | 0 | ~4.8K | $0.225 | 41 s |
| 8 questions, cache warm | ~7.5K | 0 | ~65K | ~4.8K | $0.071 | 41 s |
| Live check (Haiku) | 1,245 | 0 | 0 | 121 | $0.0002 | 1.7 s |
| Grade one answer | 1,486 | 0 | 0 | 612 | $0.0091 | 5.6 s |

**Estimate for one realistic 12-question interview.** The user pastes their own JD, so there's no JD call; assume about 4 follow-ups.
- **New repo:** profile $0.23, 12 questions on a cold cache about $0.25 (×1.5 the 8-question output), 16 live checks $0.003, 16 grades $0.15 → **≈ $0.63**.
- **Same repo again** (profile saved in SQLite): questions $0.25 cold or $0.09 warm, plus grading $0.15 → **≈ $0.24–0.40**.
- If the question call uses the saved profile plus a smaller set of key files instead of the whole repo, it drops to roughly $0.10, so a repeat interview costs about **$0.25**.

## Problems found

1. **Changing the output schema breaks the prompt cache.** The JD call and the first question call on each repo each rewrote the ~65K-token repo cache instead of reading it. The repo context was the same first system block in every call, but the structured-output schema differed. The three question levels share a schema, and they did read the cache. This wasted about $0.49. **Fix for the app:** don't rely on reusing the cache across schemas. Either do the profile and questions in one request, or give the question call the saved profile plus a small set of key files.
2. **Levels overlap.** In one repo, the entry and mid sets share a near-identical question, and in another the same weak spot comes up at all three levels. The levels differ mostly in their reference answers and rubrics. **Fix:** generate one interview at a time (the app only needs one level), and pass in recently asked questions so practice sessions vary.
3. **Follow-ups can echo the candidate's error.** On partial answers, some follow-ups quote the candidate's wrong claim back ("You mentioned X. How would that behave when…"). They never say it's wrong, but they hint at it. "Actually" also appeared in 2 follow-ups. **Fix:** in `livecheck.v2`, ban quoting the candidate's claim back and ban the word "actually".
4. **The test set is synthetic and too clean.** The answer writer saw the rubric, so the labels are easy to tell apart, and the same model family grades them. Treat 100% as an upper bound. **Fix:** in Phase 1, record 10–20 of the owner's real spoken answers, label them by hand, and use them as the regression set, rerun on every prompt change.
5. **Preparation is slow.** The profile (~45 s) plus questions (~40 s) means "Preparing your interview" takes about 1.5 minutes on a new repo. **Fix:** show staged progress (scan → profile → questions); profile each repo once and cache it; consider streaming.
6. **Live-check p95 is 3.3 s.** The p50 of 1.4 s is fine, but the tail could feel slow after the user clicks Next. **Fix:** cover it with the "thinking" visual, and start the check as soon as the transcript is final, before the click.
7. **Not yet tested:** large repos (where the file ranking matters more), non-English answers, and answers that are skipped or empty.

## Refusals and fallbacks

Sonnet calls used the server-side refusal fallback (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`). The code checks for `stop_reason: "refusal"` and `max_tokens` before reading output. There were no refusals in 90 calls.
