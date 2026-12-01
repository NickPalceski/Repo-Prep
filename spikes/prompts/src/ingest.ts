// Repository ingestion as a Pipeline of small steps (no AI except token counting).
// scan -> detect stack -> select files -> fit budget. Repos are only ever read.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import type { LLMProvider } from "./llm.js";

export interface RepoFile {
  path: string;      // repo-relative, forward slashes
  bytes: number;
  score?: number;
  reason?: string;
}

export interface IngestContext {
  name: string;
  root: string;
  files: RepoFile[];
  skipped: Record<string, number>;
  stack: string[];
  selected: RepoFile[];
  contextText: string;
  contextTokens: number;
}

export interface PipelineStep<C> {
  name: string;
  run(ctx: C): Promise<void> | void;
}

export class Pipeline<C> {
  constructor(private steps: PipelineStep<C>[]) {}
  async run(ctx: C, log = (m: string) => console.log(m)): Promise<C> {
    for (const s of this.steps) {
      const t0 = performance.now();
      await s.run(ctx);
      log(`  [${s.name}] ${(performance.now() - t0).toFixed(0)} ms`);
    }
    return ctx;
  }
}

// ---------------------------------------------------------------- step 1: scan

const SKIP_DIRS = /(^|\/)(node_modules|\.git|target|build|dist|out|\.next|coverage|vendor|__pycache__|\.venv|venv|\.idea|\.vscode|\.mvn|public\/static)(\/|$)/;
const LOCKFILES = /(^|\/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|Pipfile\.lock|Cargo\.lock|composer\.lock|gradle\.lockfile|dependency-reduced-pom\.xml|tsconfig\.tsbuildinfo|next-env\.d\.ts)$/;
const BINARY_EXT = /\.(png|jpe?g|gif|ico|webp|svg|bmp|tiff?|pdf|zip|gz|tar|7z|jar|class|exe|dll|so|dylib|bin|dat|db|sqlite|mca|nbt|woff2?|ttf|otf|eot|mp3|mp4|wav|ogg|mov|psd|map|min\.js|pyc)$/i;
const MAX_BYTES = 120_000;

export class ScanStep implements PipelineStep<IngestContext> {
  name = "scan";
  run(ctx: IngestContext) {
    let listed: string[];
    try {
      // Honors .gitignore (tracked + untracked-but-not-ignored). Read-only git command.
      listed = execFileSync("git", ["-C", ctx.root, "ls-files", "-co", "--exclude-standard", "-z"], {
        encoding: "utf8",
        maxBuffer: 64 * 1024 * 1024,
      })
        .split("\0")
        .filter(Boolean);
    } catch {
      listed = walk(ctx.root, ctx.root);
    }
    for (const rel of listed) {
      const p = rel.replace(/\\/g, "/");
      const why = SKIP_DIRS.test(p) ? "build/vendor dir" : LOCKFILES.test(p) ? "lockfile/generated" : BINARY_EXT.test(p) ? "binary" : null;
      if (why) {
        ctx.skipped[why] = (ctx.skipped[why] ?? 0) + 1;
        continue;
      }
      let st: fs.Stats;
      try {
        st = fs.statSync(path.join(ctx.root, p));
      } catch {
        continue;
      }
      if (!st.isFile()) continue;
      if (st.size > MAX_BYTES) {
        ctx.skipped["too large"] = (ctx.skipped["too large"] ?? 0) + 1;
        continue;
      }
      if (looksBinary(path.join(ctx.root, p))) {
        ctx.skipped["binary"] = (ctx.skipped["binary"] ?? 0) + 1;
        continue;
      }
      ctx.files.push({ path: p, bytes: st.size });
    }
  }
}

function walk(root: string, dir: string, out: string[] = []): string[] {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, e.name);
    const rel = path.relative(root, full).replace(/\\/g, "/");
    if (SKIP_DIRS.test(rel)) continue;
    if (e.isDirectory()) walk(root, full, out);
    else out.push(rel);
  }
  return out;
}

function looksBinary(file: string) {
  const fd = fs.openSync(file, "r");
  const buf = Buffer.alloc(4096);
  const n = fs.readSync(fd, buf, 0, 4096, 0);
  fs.closeSync(fd);
  return buf.subarray(0, n).includes(0);
}

// ---------------------------------------------------------------- step 2: detect stack

export class DetectStackStep implements PipelineStep<IngestContext> {
  name = "detect-stack";
  run(ctx: IngestContext) {
    const stack = new Set<string>();
    const has = (re: RegExp) => ctx.files.some((f) => re.test(f.path));
    const read = (p: string) => fs.readFileSync(path.join(ctx.root, p), "utf8");
    for (const f of ctx.files) {
      const base = path.posix.basename(f.path);
      if (base === "package.json" && !f.path.includes("node_modules")) {
        const pkg = JSON.parse(read(f.path));
        const deps = { ...pkg.dependencies, ...pkg.devDependencies };
        for (const d of Object.keys(deps)) {
          const known: Record<string, string> = {
            next: "Next.js", react: "React", express: "Express", "discord.js": "discord.js", prisma: "Prisma",
            "@prisma/client": "Prisma", typescript: "TypeScript", tailwindcss: "Tailwind CSS", "@sentry/nextjs": "Sentry",
            vite: "Vite", vue: "Vue", fastify: "Fastify", zod: "Zod", "next-auth": "NextAuth", axios: "axios",
            "chart.js": "Chart.js", recharts: "Recharts", redis: "Redis", ioredis: "Redis", pg: "PostgreSQL", mongoose: "MongoDB",
            jest: "Jest", vitest: "Vitest", "node-cron": "node-cron", "socket.io": "Socket.IO",
          };
          if (known[d]) stack.add(known[d]);
        }
        stack.add("Node.js");
      }
      if (base === "pom.xml") {
        stack.add("Java (Maven)");
        const pom = read(f.path);
        for (const [re, name] of [
          [/spigot|bukkit|paper/i, "Spigot/Paper (Minecraft plugin API)"],
          [/spring-boot/i, "Spring Boot"],
          [/junit/i, "JUnit"],
          [/sqlite|jdbc|mysql|hikari/i, "JDBC/SQL"],
          [/gson|jackson/i, "JSON (Gson/Jackson)"],
        ] as const) if (re.test(pom)) stack.add(name);
      }
      if (/requirements.*\.txt$|pyproject\.toml$/.test(base)) {
        stack.add("Python");
        const txt = read(f.path).toLowerCase();
        for (const [k, name] of [
          ["fastapi", "FastAPI"], ["flask", "Flask"], ["django", "Django"], ["pandas", "pandas"], ["numpy", "NumPy"],
          ["matplotlib", "matplotlib"], ["nbt", "NBT parsing"], ["anvil", "Anvil (region files)"], ["sqlalchemy", "SQLAlchemy"],
          ["uvicorn", "Uvicorn"], ["pydantic", "Pydantic"], ["pytest", "pytest"], ["plotly", "Plotly"], ["streamlit", "Streamlit"],
        ] as const) if (txt.includes(k)) stack.add(name);
      }
      if (/^Dockerfile|docker-compose\.ya?ml$/.test(base)) stack.add("Docker");
      if (base === "schema.prisma") stack.add("Prisma");
      if (base === "vercel.json") stack.add("Vercel");
      if (/\.github\/workflows\//.test(f.path)) stack.add("GitHub Actions");
    }
    if (has(/\.tsx?$/)) stack.add("TypeScript");
    if (has(/\.py$/)) stack.add("Python");
    if (has(/\.java$/)) stack.add("Java");
    ctx.stack = [...stack];
  }
}

// ---------------------------------------------------------------- step 3: select important files

const RULES: [RegExp, number, string][] = [
  [/(^|\/)README(\.\w+)?$/i, 100, "readme"],
  [/(^|\/)docs?\/.*\.(md|txt)$/i, 80, "docs"],
  [/(^|\/)(package\.json|pom\.xml|requirements.*\.txt|pyproject\.toml|build\.gradle(\.kts)?)$/, 90, "manifest"],
  [/(^|\/)(docker-compose\.ya?ml|Dockerfile|vercel\.json|plugin\.yml|next\.config\.\w+|config\.ya?ml|application\.(ya?ml|properties))$/, 70, "config"],
  [/\.prisma$|\.sql$|(^|\/)(schema|models?)\.\w+$|openapi|swagger|\.graphql$/i, 85, "schema"],
  [/(^|\/)(app|pages)\/api\/.*\.(ts|js)$|(^|\/)(routes?|controllers?|api|routers?|endpoints?)\/|Controller\.java$|Command(Executor)?\.java$|Listener\.java$/i, 75, "api/routes"],
  [/(^|\/)(main|index|app|server|bot|cli|__main__)\.(ts|tsx|js|py|java)$|Main\.java$|Plugin\.java$/, 70, "entry point"],
  [/(^|\/)(lib|services?|core|utils?|src)\//, 30, "core module"],
  [/\.(ts|tsx|js|py|java|kt)$/, 20, "source"],
  [/(^|\/)(tests?|__tests__|spec)\/|\.(test|spec)\.\w+$/, -15, "test"],
];

export class SelectFilesStep implements PipelineStep<IngestContext> {
  name = "select-files";
  run(ctx: IngestContext) {
    for (const f of ctx.files) {
      let best = 0;
      let reason = "other";
      for (const [re, score, why] of RULES) {
        if (re.test(f.path) && score > best) {
          best = score;
          reason = why;
        }
      }
      if (/\.(md|txt)$/i.test(f.path) && best < 40) {
        best = 40;
        reason = "doc";
      }
      // Smaller files are cheaper context; break ties toward them, and penalise deep paths slightly.
      f.score = best - Math.min(15, f.bytes / 8000) - f.path.split("/").length * 0.5;
      f.reason = reason;
    }
    ctx.selected = ctx.files.filter((f) => (f.score ?? 0) > 5).sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
  }
}

// ---------------------------------------------------------------- step 4: fit token budget

export class FitBudgetStep implements PipelineStep<IngestContext> {
  name = "fit-budget";
  constructor(private llm: LLMProvider, private model: string, private budgetTokens: number) {}
  async run(ctx: IngestContext) {
    const header = (stack: string[]) =>
      `<repository name="${ctx.name}">\n<detected_stack>${stack.join(", ")}</detected_stack>\n` +
      `<file_list>\n${ctx.files.map((f) => f.path).join("\n")}\n</file_list>\n`;
    const block = (f: RepoFile) =>
      `<file path="${f.path}">\n${fs.readFileSync(path.join(ctx.root, f.path), "utf8")}\n</file>\n`;

    // Greedy fill with a chars/3.3 estimate, then verify with count_tokens and trim if needed.
    const chosen: RepoFile[] = [];
    let est = header(ctx.stack).length / 3.3;
    for (const f of ctx.selected) {
      const add = block(f).length / 3.3;
      if (est + add > this.budgetTokens) continue;
      chosen.push(f);
      est += add;
    }
    const build = () => header(ctx.stack) + chosen.map(block).join("") + "</repository>";
    let text = build();
    let tokens = await this.llm.countTokens(this.model, text);
    while (tokens > this.budgetTokens * 1.05 && chosen.length) {
      chosen.pop();
      text = build();
      tokens = await this.llm.countTokens(this.model, text);
    }
    ctx.selected = chosen;
    ctx.contextText = text;
    ctx.contextTokens = tokens;
  }
}

export function ingestPipeline(llm: LLMProvider, model: string, budgetTokens: number) {
  return new Pipeline<IngestContext>([new ScanStep(), new DetectStackStep(), new SelectFilesStep(), new FitBudgetStep(llm, model, budgetTokens)]);
}

export function newIngestContext(name: string, root: string): IngestContext {
  return { name, root, files: [], skipped: {}, stack: [], selected: [], contextText: "", contextTokens: 0 };
}
