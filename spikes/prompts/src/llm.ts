// LLM provider Strategy: the rest of the spike depends only on `LLMProvider`, so a cloud/other
// implementation (or a recorded-fixture fake for tests) can be swapped in without touching the steps.
import Anthropic from "@anthropic-ai/sdk";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import type { z } from "zod";

export type Effort = "low" | "medium" | "high";

export interface GenerateRequest<S extends z.ZodType> {
  task: string;                 // label for the usage ledger, e.g. "profile"
  model: string;
  effort: Effort;
  maxTokens: number;
  cachedContext?: string;       // large stable prefix (repo files); cached with cache_control
  system: string;               // task instructions (after the cached prefix)
  user: string;
  schema: S;
}

export interface GenerateResult<T> {
  data: T;
  latencyMs: number;
  usage: UsageRecord;
}

export interface LLMProvider {
  generate<S extends z.ZodType>(req: GenerateRequest<S>): Promise<GenerateResult<z.infer<S>>>;
  countTokens(model: string, text: string): Promise<number>;
}

export class RefusalError extends Error {}

// ---------------------------------------------------------------- usage + cost

// $ per 1M tokens (Claude API first-party, from the claude-api skill's model table, cached 2026-11-03).
const PRICES: Record<string, { input: number; output: number; cacheWrite: number; cacheRead: number }> = {
  "claude-sonnet-5-5": { input: 2, output: 10, cacheWrite: 2.5, cacheRead: 0.1 },
  "claude-haiku-5-5": { input: 0.1, output: 0.5, cacheWrite: 0.125, cacheRead: 0.01 },
};

export interface UsageRecord {
  task: string;
  model: string;
  input: number;
  output: number;
  cacheWrite: number;
  cacheRead: number;
  costUsd: number;
  latencyMs: number;
  stopReason: string | null;
}

export function costOf(model: string, u: { input: number; output: number; cacheWrite: number; cacheRead: number }) {
  const p = PRICES[model];
  if (!p) throw new Error(`no price for ${model}`);
  return (u.input * p.input + u.output * p.output + u.cacheWrite * p.cacheWrite + u.cacheRead * p.cacheRead) / 1e6;
}

export class UsageLedger {
  records: UsageRecord[] = [];
  constructor(private budgetUsd: number, initial: UsageRecord[] = []) {
    this.records = initial;
  }
  add(r: UsageRecord) {
    this.records.push(r);
  }
  get total() {
    return this.records.reduce((s, r) => s + r.costUsd, 0);
  }
  assertBudget(next = 0) {
    if (this.total + next > this.budgetUsd) {
      throw new Error(`budget guard: spent $${this.total.toFixed(3)} of $${this.budgetUsd}`);
    }
  }
}

// ---------------------------------------------------------------- Anthropic implementation

export class AnthropicProvider implements LLMProvider {
  private client: Anthropic;
  constructor(private ledger: UsageLedger) {
    this.client = new Anthropic(); // reads ANTHROPIC_API_KEY from the environment; never logged
  }

  async countTokens(model: string, text: string): Promise<number> {
    const r = await this.client.messages.countTokens({ model, messages: [{ role: "user", content: text }] });
    return r.input_tokens;
  }

  async generate<S extends z.ZodType>(req: GenerateRequest<S>): Promise<GenerateResult<z.infer<S>>> {
    this.ledger.assertBudget();
    const system: Anthropic.Beta.BetaTextBlockParam[] = [];
    if (req.cachedContext) {
      // Stable prefix first so every task on the same repo reuses the cache.
      system.push({ type: "text", text: req.cachedContext, cache_control: { type: "ephemeral" } });
    }
    system.push({ type: "text", text: req.system });

    const isSonnet = req.model.startsWith("claude-sonnet");
    const t0 = performance.now();
    const res = await this.client.beta.messages.parse({
      model: req.model,
      max_tokens: req.maxTokens,
      system,
      messages: [{ role: "user", content: req.user }],
      output_config: { effort: req.effort, format: betaZodOutputFormat(req.schema) },
      // Server-side refusal fallback (Sonnet 5.5 only; Haiku has none).
      ...(isSonnet ? { betas: ["server-side-fallback-2026-07-01"], fallbacks: "default" as const } : {}),
    });
    const latencyMs = performance.now() - t0;

    const u = res.usage;
    const usage: UsageRecord = {
      task: req.task,
      model: req.model,
      input: u.input_tokens,
      output: u.output_tokens,
      cacheWrite: u.cache_creation_input_tokens ?? 0,
      cacheRead: u.cache_read_input_tokens ?? 0,
      costUsd: 0,
      latencyMs: Math.round(latencyMs),
      stopReason: res.stop_reason,
    };
    usage.costUsd = costOf(req.model, usage);
    this.ledger.add(usage);

    if (res.stop_reason === "refusal") {
      throw new RefusalError(`${req.task}: refused (${res.stop_details?.category ?? "no category"})`);
    }
    if (res.stop_reason === "max_tokens") throw new Error(`${req.task}: hit max_tokens (${req.maxTokens})`);
    if (res.parsed_output == null) throw new Error(`${req.task}: no parsed output (stop_reason ${res.stop_reason})`);
    return { data: res.parsed_output as z.infer<S>, latencyMs, usage };
  }
}
