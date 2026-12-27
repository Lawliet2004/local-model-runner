import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

export type PersistentMode = "assist" | "yolo" | "off";
export type TaskStatus = "idle" | "in_progress" | "done" | "blocked";

export interface TaskLedger {
  version: 1;
  cwd: string;
  goal: string;
  status: TaskStatus;
  verifierCommand: string | null;
  done: string[];
  failed: string[];
  remaining: string[];
  evidence: string[];
  filesTouched: string[];
  blocker: string | null;
  question: string | null;
  options: string[];
  nextAction: string | null;
  compactionCount: number;
  updatedAt: string;
}

export interface CheckpointInput {
  goal?: string;
  status?: TaskStatus;
  verifierCommand?: string | null;
  done?: string[];
  failed?: string[];
  remaining?: string[];
  evidence?: string;
  filesTouched?: string[];
  blocker?: string | null;
  question?: string | null;
  options?: string[];
  nextAction?: string | null;
}

const MAX_LIST_ITEMS = 25;
const MAX_EVIDENCE_ITEMS = 8;

export function createEmptyLedger(goal = "", cwd = ""): TaskLedger {
  return {
    version: 1,
    cwd,
    goal: goal.trim(),
    status: goal.trim() ? "in_progress" : "idle",
    verifierCommand: null,
    done: [],
    failed: [],
    remaining: [],
    evidence: [],
    filesTouched: [],
    blocker: null,
    question: null,
    options: [],
    nextAction: null,
    compactionCount: 0,
    updatedAt: new Date().toISOString(),
  };
}

function normKey(s: string): string {
  return s.trim().toLowerCase().replace(/\s+/g, " ");
}

function dedupeAppend(existing: string[], incoming: string[] | undefined, maxItems = MAX_LIST_ITEMS): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of [...existing, ...(incoming ?? [])]) {
    const clean = item.trim();
    if (!clean) continue;
    const key = normKey(clean);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
  }
  return out.length > maxItems ? out.slice(out.length - maxItems) : out;
}

export function mergeCheckpoint(ledger: TaskLedger, patch: CheckpointInput): TaskLedger {
  const nextGoal = patch.goal !== undefined && patch.goal.trim() ? patch.goal.trim() : ledger.goal;
  const nextStatus: TaskStatus = patch.status ?? (nextGoal && ledger.status === "idle" ? "in_progress" : ledger.status);
  const nextDone = dedupeAppend(ledger.done, patch.done, MAX_LIST_ITEMS);
  const doneKeys = new Set(nextDone.map(normKey));

  // Failed dead ends are ALWAYS preserved across checkpoints/compactions so the model never repeats them.
  const nextFailed = dedupeAppend(ledger.failed, patch.failed, MAX_LIST_ITEMS);

  let nextRemaining: string[];
  if (patch.remaining !== undefined) {
    nextRemaining = dedupeAppend([], patch.remaining, MAX_LIST_ITEMS).filter((item) => !doneKeys.has(normKey(item)));
  } else {
    nextRemaining = ledger.remaining.filter((item) => !doneKeys.has(normKey(item)));
  }

  const nextEvidence = patch.evidence?.trim()
    ? dedupeAppend(ledger.evidence, [patch.evidence.trim()], MAX_EVIDENCE_ITEMS)
    : ledger.evidence.slice();

  const nextFiles = dedupeAppend(ledger.filesTouched, patch.filesTouched, MAX_LIST_ITEMS);

  const isDone = nextStatus === "done";
  return {
    ...ledger,
    goal: nextGoal,
    status: nextStatus,
    verifierCommand: patch.verifierCommand !== undefined ? patch.verifierCommand : ledger.verifierCommand,
    done: nextDone,
    failed: nextFailed,
    remaining: isDone ? [] : nextRemaining,
    evidence: nextEvidence,
    filesTouched: nextFiles,
    blocker: isDone ? null : (patch.blocker !== undefined ? patch.blocker : ledger.blocker),
    question: isDone ? null : (patch.question !== undefined ? patch.question : ledger.question),
    options: isDone ? [] : (patch.options !== undefined ? dedupeAppend([], patch.options, 6) : ledger.options),
    nextAction: isDone ? null : (patch.nextAction !== undefined ? patch.nextAction : ledger.nextAction),
    updatedAt: new Date().toISOString(),
  };
}

export function defaultStateDir(): string {
  return process.env.PI_PERSISTENT_STATE_DIR || path.join(os.homedir(), ".pi", "agent", "persistent-state");
}

export function statePathsForCwd(cwd: string, stateDir?: string): { dir: string; jsonPath: string; mdPath: string } {
  const dir = stateDir || defaultStateDir();
  const normalized = path.resolve(cwd || process.cwd());
  const hash = crypto.createHash("sha256").update(normalized).digest("hex").slice(0, 16);
  return {
    dir,
    jsonPath: path.join(dir, `${hash}.json`),
    mdPath: path.join(dir, `${hash}.md`),
  };
}

export function loadLedger(cwd: string, stateDir?: string): TaskLedger | null {
  const { jsonPath } = statePathsForCwd(cwd, stateDir);
  try {
    if (!fs.existsSync(jsonPath)) return null;
    const raw = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
    if (!raw || typeof raw !== "object" || raw.version !== 1) return null;
    return {
      ...createEmptyLedger(String(raw.goal || ""), cwd),
      ...raw,
      done: Array.isArray(raw.done) ? raw.done.map(String) : [],
      failed: Array.isArray(raw.failed) ? raw.failed.map(String) : [],
      remaining: Array.isArray(raw.remaining) ? raw.remaining.map(String) : [],
      evidence: Array.isArray(raw.evidence) ? raw.evidence.map(String) : [],
      filesTouched: Array.isArray(raw.filesTouched) ? raw.filesTouched.map(String) : [],
      options: Array.isArray(raw.options) ? raw.options.map(String) : [],
    };
  } catch {
    return null;
  }
}

export function saveLedger(cwd: string, ledger: TaskLedger, stateDir?: string): { jsonPath: string; mdPath: string } {
  const paths = statePathsForCwd(cwd, stateDir);
  fs.mkdirSync(paths.dir, { recursive: true });
  const toSave: TaskLedger = { ...ledger, cwd: path.resolve(cwd || process.cwd()), updatedAt: new Date().toISOString() };
  fs.writeFileSync(paths.jsonPath, JSON.stringify(toSave, null, 2) + "\n", "utf8");
  fs.writeFileSync(paths.mdPath, formatLedgerMarkdown(toSave), "utf8");
  return { jsonPath: paths.jsonPath, mdPath: paths.mdPath };
}

export function clearLedger(cwd: string, stateDir?: string): void {
  const { jsonPath, mdPath } = statePathsForCwd(cwd, stateDir);
  try { if (fs.existsSync(jsonPath)) fs.unlinkSync(jsonPath); } catch {}
  try { if (fs.existsSync(mdPath)) fs.unlinkSync(mdPath); } catch {}
}

function bullets(items: string[], emptyText: string): string {
  if (!items.length) return `- ${emptyText}`;
  return items.map((x) => `- ${x}`).join("\n");
}

export function formatLedgerMarkdown(ledger: TaskLedger): string {
  const lines: string[] = [
    "# Persistent Task Ledger",
    "",
    `- Status: ${ledger.status}`,
    `- Goal: ${ledger.goal || "(not set)"}`,
    ...(ledger.verifierCommand ? [`- Verifier: \`${ledger.verifierCommand}\``] : []),
    `- Compactions: ${ledger.compactionCount}`,
    `- Updated: ${ledger.updatedAt}`,
    "",
    "## Verified Completed",
    bullets(ledger.done, "None recorded yet"),
    "",
    "## Failed Approaches (Do Not Repeat)",
    bullets(ledger.failed, "None"),
    "",
    "## Remaining",
    bullets(ledger.remaining, "None listed"),
  ];

  if (ledger.filesTouched.length) {
    lines.push("", "## Files Modified", bullets(ledger.filesTouched, "None"));
  }
  if (ledger.evidence.length) {
    lines.push("", "## Recent Evidence", bullets(ledger.evidence, "None"));
  }
  if (ledger.blocker) {
    lines.push("", "## Blocker", `- ${ledger.blocker}`);
  }
  if (ledger.question) {
    lines.push("", "## Question For User", `- ${ledger.question}`);
    if (ledger.options.length) {
      lines.push(...ledger.options.map((o, i) => `  ${i + 1}. ${o}`));
    }
  } else if (ledger.nextAction) {
    lines.push("", "## Next Action", `- ${ledger.nextAction}`);
  }
  return lines.join("\n") + "\n";
}

export function formatCompactionSummary(
  ledger: TaskLedger,
  recentToolNotes: string[],
  tokensBefore: number
): string {
  const parts: string[] = [
    `[ZERO-LOSS PERSISTENT LEDGER CHECKPOINT #${ledger.compactionCount + 1} — compacted from ~${tokensBefore} tokens to stay inside the sharp 48K–64K recall sweet spot]`,
    "",
    `Goal: ${ledger.goal || "Continue the user's current task."}`,
    `Status: ${ledger.status}`,
    ...(ledger.verifierCommand ? [`Required Verifier Command: ${ledger.verifierCommand}`] : []),
    "",
    "Verified Completed (already done — do NOT redo):",
    bullets(ledger.done, "None yet"),
    "",
    "Failed Approaches (DO NOT REPEAT these dead ends):",
    bullets(ledger.failed, "None recorded"),
    "",
    "Remaining Work:",
    bullets(ledger.remaining, "Inspect current workspace state and complete the user's goal"),
  ];

  if (ledger.filesTouched.length) {
    parts.push("", "Files Modified:", bullets(ledger.filesTouched, "None"));
  }
  if (ledger.evidence.length) {
    parts.push("", "Key Verification Evidence:", bullets(ledger.evidence, "None"));
  }
  if (recentToolNotes.length) {
    parts.push("", "Most Recent Tool Outcomes:", bullets(recentToolNotes.slice(-6), "None"));
  }
  if (ledger.nextAction) {
    parts.push("", `Immediate Next Step: ${ledger.nextAction}`);
  }
  parts.push(
    "",
    "Instructions: Resume cleanly from this exact state. Do not repeat failed approaches. Verify your final result, then call task_checkpoint(status='done') and stop—or call ask_user if genuinely blocked."
  );
  return parts.join("\n");
}

export function formatBlockedHandoff(
  ledger: TaskLedger,
  reason: string,
  recentErrors: string[]
): string {
  const failedList = dedupeAppend(ledger.failed, recentErrors.slice(-3), 10);
  const lines: string[] = [
    "Persistent mode paused because progress is blocked and needs your input.",
    "",
    ...(ledger.goal ? [`Goal: ${ledger.goal}`] : []),
    `Stop reason: ${reason}`,
    "",
    "What I found & completed:",
    bullets(ledger.done, "No verified deliverables recorded yet (check recent tool outputs above)"),
    "",
    "What failed / dead ends tried:",
    bullets(failedList, "No failing commands logged"),
    "",
    "What is remaining:",
    bullets(ledger.remaining, "Finish verifying or resolving the blocker below"),
    "",
    `Blocker: ${ledger.blocker || reason}`,
    "",
    "What to do next:",
  ];

  if (ledger.question) {
    lines.push(ledger.question);
  } else {
    lines.push("How would you like to proceed? Reply with a hint, credentials/sudo action you ran, or an alternative approach and I will resume from this saved checkpoint.");
  }

  if (ledger.options.length) {
    lines.push(...ledger.options.map((opt, idx) => `${idx + 1}. ${opt}`));
  }

  return lines.join("\n");
}
