// Typed result schemas. Each is used both as the structured-output format sent to Claude
// (via betaZodOutputFormat) and as the TypeScript type of the parsed result.
// Array length limits are checked in code, not in the schema, to stay inside the structured-output JSON-schema subset.
import { z } from "zod";

export const LEVELS = ["entry", "mid", "senior"] as const;
export type Level = (typeof LEVELS)[number];

export const RepoProfile = z.object({
  name: z.string(),
  purpose: z.string().describe("What the project does and for whom, 2-4 sentences"),
  stack: z.array(z.object({ name: z.string(), role: z.string(), evidence: z.string().describe("file path that shows it") })),
  services: z.array(
    z.object({
      name: z.string(),
      responsibility: z.string(),
      talks_to: z.array(z.string()),
      how: z.string().describe("protocol / mechanism, e.g. REST, Discord gateway, JDBC, file I/O"),
      key_files: z.array(z.string()),
    }),
  ),
  apis: z.array(z.object({ name: z.string(), kind: z.string(), summary: z.string(), file: z.string() })),
  data_stores: z.array(z.object({ name: z.string(), kind: z.string(), what_is_stored: z.string(), file: z.string() })),
  design_decisions: z.array(
    z.object({ decision: z.string(), why: z.string(), trade_offs: z.string(), evidence: z.string() }),
  ),
  weak_spots: z.array(
    z.object({ area: z.string(), issue: z.string(), why_an_interviewer_would_probe: z.string(), evidence: z.string() }),
  ),
  glossary: z.array(z.object({ term: z.string(), meaning: z.string() })),
});
export type RepoProfile = z.infer<typeof RepoProfile>;

export const JobDescription = z.object({
  title: z.string(),
  company_type: z.string(),
  summary: z.string(),
  responsibilities: z.array(z.string()),
  requirements: z.array(z.string()),
  nice_to_have: z.array(z.string()),
});
export type JobDescription = z.infer<typeof JobDescription>;

export const CATEGORIES = [
  "project_deep_dive",
  "architecture_tradeoffs",
  "debugging_incidents",
  "scaling",
  "jd_skill_bridge",
  "ownership",
  "behavioral_star",
] as const;

export const Question = z.object({
  id: z.string().describe("q1..q8"),
  category: z.enum(CATEGORIES),
  text: z.string().describe("Exactly what the interviewer says out loud"),
  why_asked: z.string(),
  grounding: z.array(z.string()).describe("Repo file paths, services or decisions this question is about (exact paths from the provided files)"),
  reference_answer: z.string().describe("A strong spoken answer at the requested level"),
  rubric: z.object({ must_mention: z.array(z.string()), nice_to_have: z.array(z.string()) }),
  likely_follow_up: z.string(),
});
export type Question = z.infer<typeof Question>;

export const QuestionSet = z.object({ level: z.enum(LEVELS), questions: z.array(Question) });
export type QuestionSet = z.infer<typeof QuestionSet>;

export const ANSWER_LABELS = ["strong", "thin", "partial", "wrong"] as const;
export type AnswerLabel = (typeof ANSWER_LABELS)[number];

export const SampleAnswers = z.object({
  answers: z.array(
    z.object({
      question_id: z.string(),
      label: z.enum(ANSWER_LABELS),
      transcript: z.string(),
    }),
  ),
});
export type SampleAnswers = z.infer<typeof SampleAnswers>;

export const LiveCheck = z.object({
  assessment: z.enum(["enough", "thin", "off_track"]).describe("internal only, never shown to the candidate"),
  missing_point: z.string().nullable().describe("the most important must-mention point that is missing, if thin"),
  follow_up: z.string().nullable().describe("one neutral follow-up question if thin, otherwise null"),
});
export type LiveCheck = z.infer<typeof LiveCheck>;

export const OUTCOMES = ["strong", "thin", "partial", "wrong", "skipped"] as const;
export const Grade = z.object({
  outcome: z.enum(OUTCOMES),
  score: z.number().int().describe("1 to 5"),
  what_was_right: z.array(z.string()),
  what_was_wrong_or_missing: z.array(z.string()),
  focus_points: z.array(z.string()),
  summary: z.string().describe("one or two sentences the interviewer would say in the debrief"),
});
export type Grade = z.infer<typeof Grade>;
