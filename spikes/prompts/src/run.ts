// Spike B runner. Each stage reads the previous stage's JSON from out/ and writes its own,
// so stages can be rerun independently:  npx tsx src/run.ts <stage> [options]
//   stages: ingest | profile | questions | answers | livecheck | grade [--prompt v2] | report | all
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { AnthropicProvider, UsageLedger, type UsageRecord } from "./llm.js";
import { ingestPipeline, newIngestContext } from "./ingest.js";
import {
  Grade, JobDescription, LEVELS, LiveCheck, QuestionSet, RepoProfile, SampleAnswers,
  type AnswerLabel, type Level, type Question,
} from "./schemas.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
// Outputs contain code from the repos under test, so they live in the gitignored private/ folder.
const PRIVATE = path.join(ROOT, "private");
const OUT = path.join(PRIVATE, "out");
const PROMPTS = path.join(ROOT, "prompts");
fs.mkdirSync(OUT, { recursive: true });

// Key comes from the repo-root .env; it is never printed.
process.loadEnvFile(path.resolve(ROOT, "..", "..", ".env"));

const SONNET = "claude-sonnet-5-5";
const HAIKU = "claude-haiku-5-5";
const CONTEXT_BUDGET = 90_000;
const SPEND_LIMIT_USD = 3.0;

// Repos under test: private/repos.json (gitignored), same shape as repos.example.json.
const reposFile = path.join(PRIVATE, "repos.json");
if (!fs.existsSync(reposFile)) {
  console.error("Create private/repos.json (copy repos.example.json) listing the repos to test.");
  process.exit(1);
}
const REPOS = JSON.parse(fs.readFileSync(reposFile, "utf8")) as { id: string; name: string; root: string }[];

const LEVEL_GUIDE: Record<Level, string> = {
  entry: "Entry level: focus on what they built, how it works, basic design choices and debugging. Reference answers explain clearly but need not cover scaling or org-level trade-offs.",
  mid: "Mid level: expect ownership of features end to end, trade-off reasoning, testing and debugging depth, and some scaling awareness.",
  senior: "Senior level: expect system-level trade-offs, failure modes, scaling and operability, alternatives considered, and how they would evolve or lead the design.",
};

// ---------------------------------------------------------------- helpers

const usagePath = path.join(OUT, "usage.json");
const ledger = new UsageLedger(SPEND_LIMIT_USD, fs.existsSync(usagePath) ? (JSON.parse(fs.readFileSync(usagePath, "utf8")) as UsageRecord[]) : []);
const llm = new AnthropicProvider(ledger);
const saveUsage = () => fs.writeFileSync(usagePath, JSON.stringify(ledger.records, null, 1));

const outFile = (...p: string[]) => path.join(OUT, ...p);
const readJson = <T>(...p: string[]): T => JSON.parse(fs.readFileSync(outFile(...p), "utf8")) as T;
const writeJson = (data: unknown, ...p: string[]) => {
  fs.mkdirSync(path.dirname(outFile(...p)), { recursive: true });
  fs.writeFileSync(outFile(...p), JSON.stringify(data, null, 1));
};
const prompt = (name: string, vars: Record<string, string> = {}) =>
  fs.readFileSync(path.join(PROMPTS, name), "utf8").replace(/\{\{(\w+)\}\}/g, (_, k: string) => {
    if (!(k in vars)) throw new Error(`missing var ${k} in ${name}`);
    return vars[k];
  });
const context = (repoId: string) => fs.readFileSync(outFile(repoId, "context.txt"), "utf8");
const log = (m: string) => console.log(m);
const money = () => `$${ledger.total.toFixed(3)}`;

async function pool<T, R>(items: T[], n: number, fn: (t: T, i: number) => Promise<R>): Promise<R[]> {
  const res: R[] = new Array(items.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: Math.min(n, items.length) }, async () => {
      while (next < items.length) {
        const i = next++;
        res[i] = await fn(items[i], i);
      }
    }),
  );
  return res;
}

// ---------------------------------------------------------------- stages

async function ingest() {
  for (const r of REPOS) {
    log(`ingest ${r.name}`);
    const ctx = await ingestPipeline(llm, SONNET, CONTEXT_BUDGET).run(newIngestContext(r.name, r.root));
    fs.mkdirSync(outFile(r.id), { recursive: true });
    fs.writeFileSync(outFile(r.id, "context.txt"), ctx.contextText);
    writeJson(
      {
        repo: r.name, filesScanned: ctx.files.length, skipped: ctx.skipped, stack: ctx.stack,
        selected: ctx.selected.map((f) => ({ path: f.path, reason: f.reason, bytes: f.bytes })),
        contextTokens: ctx.contextTokens, allFiles: ctx.files.map((f) => f.path),
      },
      r.id, "ingest.json",
    );
    log(`  ${ctx.files.length} files kept, ${ctx.selected.length} selected, ${ctx.contextTokens} tokens; skipped ${JSON.stringify(ctx.skipped)}`);
    log(`  stack: ${ctx.stack.join(", ")}`);
  }
}

async function profile() {
  for (const r of REPOS) {
    const res = await llm.generate({
      task: `profile:${r.id}`, model: SONNET, effort: "medium", maxTokens: 16000,
      cachedContext: context(r.id), system: prompt("profile.v1.md"),
      user: `Build the profile for ${r.name}.`, schema: RepoProfile,
    });
    writeJson(res.data, r.id, "profile.json");
    saveUsage();
    log(`profile ${r.name}: ${res.data.services.length} services, ${res.data.weak_spots.length} weak spots (${(res.latencyMs / 1000).toFixed(1)} s, cache write ${res.usage.cacheWrite}, total ${money()})`);
  }
}

async function questions() {
  for (const r of REPOS) {
    const prof = readJson<RepoProfile>(r.id, "profile.json");
    const jd = await llm.generate({
      task: `jd:${r.id}`, model: SONNET, effort: "medium", maxTokens: 8000,
      cachedContext: context(r.id), system: prompt("jd.v1.md"), user: "Write the job description.", schema: JobDescription,
    });
    writeJson(jd.data, r.id, "jd.json");
    saveUsage();
    log(`jd ${r.name}: "${jd.data.title}" (cache read ${jd.usage.cacheRead}, total ${money()})`);
    for (const level of LEVELS) {
      const res = await llm.generate({
        task: `questions:${r.id}:${level}`, model: SONNET, effort: "medium", maxTokens: 16000,
        cachedContext: context(r.id),
        system: prompt("questions.v1.md", {
          profile: JSON.stringify(prof), jd: JSON.stringify(jd.data), level, level_guide: LEVEL_GUIDE[level],
        }),
        user: `Write the ${level}-level question set.`, schema: QuestionSet,
      });
      writeJson(res.data, r.id, `questions-${level}.json`);
      saveUsage();
      log(`questions ${r.name} ${level}: ${res.data.questions.length} (${(res.latencyMs / 1000).toFixed(1)} s, cache read ${res.usage.cacheRead}, total ${money()})`);
    }
  }
}

/** Three mid-level technical questions per repo, spread across categories. */
function testQuestions(repoId: string): Question[] {
  const qs = readJson<QuestionSet>(repoId, "questions-mid.json").questions.filter((q) => q.category !== "behavioral_star");
  const picked: Question[] = [];
  for (const q of qs) if (picked.length < 3 && !picked.some((p) => p.category === q.category)) picked.push(q);
  for (const q of qs) if (picked.length < 3 && !picked.includes(q)) picked.push(q);
  return picked;
}

async function answers() {
  for (const r of REPOS) {
    const qs = testQuestions(r.id);
    const res = await llm.generate({
      task: `answers:${r.id}`, model: SONNET, effort: "medium", maxTokens: 16000,
      system: prompt("answers.v1.md", {
        questions: JSON.stringify(qs.map((q) => ({ id: q.id, text: q.text, reference_answer: q.reference_answer, rubric: q.rubric }))),
      }),
      user: "Write the 4 answers for each question.", schema: SampleAnswers,
    });
    writeJson({ questions: qs, answers: res.data.answers }, r.id, "answers.json");
    saveUsage();
    log(`answers ${r.name}: ${res.data.answers.length} (total ${money()})`);
  }
}

interface TestItem { repoId: string; question: Question; label: AnswerLabel; transcript: string }
function testSet(): TestItem[] {
  return REPOS.flatMap((r) => {
    const { questions: qs, answers: as } = readJson<{ questions: Question[]; answers: SampleAnswers["answers"] }>(r.id, "answers.json");
    return as.map((a) => ({ repoId: r.id, question: qs.find((q) => q.id === a.question_id)!, label: a.label, transcript: a.transcript }));
  });
}

async function livecheck() {
  const items = testSet();
  const results = [];
  for (const it of items) {
    // Sequential on purpose: latency is measured per call, as in the live interview.
    const res = await llm.generate({
      task: `livecheck:${it.repoId}`, model: HAIKU, effort: "low", maxTokens: 2000,
      system: "You are a concise, neutral technical interviewer.",
      user: prompt("livecheck.v1.md", { question: it.question.text, must_mention: JSON.stringify(it.question.rubric.must_mention), answer: it.transcript }),
      schema: LiveCheck,
    });
    results.push({ repoId: it.repoId, questionId: it.question.id, label: it.label, ...res.data, latencyMs: Math.round(res.latencyMs) });
    log(`livecheck ${it.repoId} ${it.question.id} ${it.label.padEnd(7)} -> ${res.data.assessment.padEnd(9)} ${Math.round(res.latencyMs)} ms ${res.data.follow_up ?? ""}`);
  }
  saveUsage();
  writeJson(results, "livecheck.json");
}

async function grade(version: string) {
  const items = testSet();
  const results = await pool(items, 4, async (it) => {
    const res = await llm.generate({
      task: `grade-${version}:${it.repoId}`, model: SONNET, effort: "medium", maxTokens: 8000,
      system: "You are a fair, specific technical interview grader.",
      user: prompt(`grade.${version}.md`, {
        level: "mid", question: it.question.text, reference_answer: it.question.reference_answer,
        must_mention: JSON.stringify(it.question.rubric.must_mention), nice_to_have: JSON.stringify(it.question.rubric.nice_to_have),
        answer: it.transcript,
      }),
      schema: Grade,
    });
    log(`grade ${version} ${it.repoId} ${it.question.id} ${it.label.padEnd(7)} -> ${res.data.outcome} (${res.data.score})`);
    return { repoId: it.repoId, questionId: it.question.id, label: it.label, transcript: it.transcript, ...res.data, latencyMs: Math.round(res.latencyMs) };
  });
  saveUsage();
  writeJson(results, `grades-${version}.json`);
}

// ---------------------------------------------------------------- report (metrics only; RESULTS.md is written from these)

function pct(xs: number[], p: number) {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.ceil((p / 100) * s.length) - 1)];
}

function report() {
  const metrics: Record<string, unknown> = {};

  // Grounding: how many questions cite at least one real file path / known component.
  const grounding: Record<string, unknown> = {};
  for (const r of REPOS) {
    const files = new Set(readJson<{ allFiles: string[] }>(r.id, "ingest.json").allFiles);
    const prof = readJson<RepoProfile>(r.id, "profile.json");
    const names = new Set([...prof.services.map((s) => s.name.toLowerCase()), ...prof.glossary.map((g) => g.term.toLowerCase())]);
    for (const level of LEVELS) {
      const qs = readJson<QuestionSet>(r.id, `questions-${level}.json`).questions;
      const perQ = qs.map((q) => {
        const realFiles = q.grounding.filter((g) => files.has(g.replace(/\\/g, "/").replace(/^\.\//, "")));
        const anyFileInText = [...files].some((f) => q.text.includes(path.posix.basename(f).replace(/\.\w+$/, "")) && path.posix.basename(f).length > 5);
        const known = q.grounding.some((g) => names.has(g.toLowerCase()));
        return { id: q.id, category: q.category, realFileCitations: realFiles.length, grounded: realFiles.length > 0 || known || anyFileInText, claimed: q.grounding };
      });
      grounding[`${r.id}:${level}`] = {
        questions: qs.length,
        behavioral: qs.filter((q) => q.category === "behavioral_star").length,
        grounded: perQ.filter((q) => q.grounded).length,
        withRealFilePath: perQ.filter((q) => q.realFileCitations > 0).length,
        invalidPaths: qs.flatMap((q) => q.grounding.filter((g) => /[/.]\w+$/.test(g) && /\.\w{1,5}$/.test(g) && !files.has(g))),
      };
    }
  }
  metrics.grounding = grounding;

  // Live check.
  if (fs.existsSync(outFile("livecheck.json"))) {
    const lc = readJson<Array<{ label: AnswerLabel; assessment: string; follow_up: string | null; latencyMs: number }>>("livecheck.json");
    const expectProbe = (l: AnswerLabel) => l === "thin" || l === "partial";
    const probeCorrect = lc.filter((x) => (x.assessment === "thin") === expectProbe(x.label)).length;
    const table: Record<string, Record<string, number>> = {};
    for (const x of lc) {
      table[x.label] ??= {};
      table[x.label][x.assessment] = (table[x.label][x.assessment] ?? 0) + 1;
    }
    const leaks = lc.filter((x) => x.follow_up && /\b(correct|right|wrong|exactly|great|good|nice|not quite|actually|incorrect|mistake)\b/i.test(x.follow_up));
    metrics.livecheck = {
      n: lc.length,
      probeDecisionAccuracy: probeCorrect / lc.length,
      byLabel: table,
      latencyMs: { p50: pct(lc.map((x) => x.latencyMs), 50), p95: pct(lc.map((x) => x.latencyMs), 95), max: Math.max(...lc.map((x) => x.latencyMs)) },
      possibleCorrectnessLeaks: leaks.map((x) => x.follow_up),
    };
  }

  // Grading.
  for (const v of ["v1", "v2"]) {
    if (!fs.existsSync(outFile(`grades-${v}.json`))) continue;
    const g = readJson<Array<{ label: AnswerLabel; outcome: string; score: number }>>(`grades-${v}.json`);
    const conf: Record<string, Record<string, number>> = {};
    for (const x of g) {
      conf[x.label] ??= {};
      conf[x.label][x.outcome] = (conf[x.label][x.outcome] ?? 0) + 1;
    }
    const avg = (l: string) => {
      const s = g.filter((x) => x.label === l).map((x) => x.score);
      return s.reduce((a, b) => a + b, 0) / s.length;
    };
    metrics[`grading_${v}`] = {
      n: g.length,
      accuracy: g.filter((x) => x.label === x.outcome).length / g.length,
      confusion: conf,
      meanScoreByLabel: Object.fromEntries(["strong", "thin", "partial", "wrong"].map((l) => [l, Number(avg(l).toFixed(2))])),
    };
  }

  // Usage / cost by task family.
  const byTask: Record<string, { calls: number; input: number; output: number; cacheWrite: number; cacheRead: number; cost: number }> = {};
  for (const u of ledger.records) {
    const fam = u.task.split(":")[0];
    byTask[fam] ??= { calls: 0, input: 0, output: 0, cacheWrite: 0, cacheRead: 0, cost: 0 };
    const b = byTask[fam];
    b.calls++; b.input += u.input; b.output += u.output; b.cacheWrite += u.cacheWrite; b.cacheRead += u.cacheRead; b.cost += u.costUsd;
  }
  metrics.usage = { totalUsd: ledger.total, byTask, refusals: ledger.records.filter((u) => u.stopReason === "refusal").length };
  writeJson(metrics, "metrics.json");
  console.log(JSON.stringify(metrics, null, 1));
}

// ---------------------------------------------------------------- main

const stage = process.argv[2];
const version = process.argv.includes("--prompt") ? process.argv[process.argv.indexOf("--prompt") + 1] : "v1";
const stages: Record<string, () => Promise<void> | void> = {
  ingest, profile, questions, answers, livecheck, grade: () => grade(version), report,
  all: async () => {
    await ingest(); await profile(); await questions(); await answers(); await livecheck(); await grade("v1"); report();
  },
};
if (!stages[stage]) {
  console.error(`usage: tsx src/run.ts <${Object.keys(stages).join("|")}> [--prompt v2]`);
  process.exit(1);
}
try {
  await stages[stage]();
} finally {
  saveUsage();
  console.log(`spend so far: ${money()}`);
}
