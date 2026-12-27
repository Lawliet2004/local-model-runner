import {
  type PersistentMode,
  type TaskLedger,
  formatBlockedHandoff,
} from "./ledger.ts";

export const DEFAULT_BASH_TIMEOUT_S = 90;
export const MAX_BASH_TIMEOUT_S = 300;
export const DEFAULT_COMPACT_THRESHOLD_TOKENS = 48_000;
export const DEFAULT_TRIM_MAX_LINES = 100;
export const DEFAULT_TRIM_MAX_CHARS = 6_000;
export const DEFAULT_READ_MAX_LINES = 400;
export const DEFAULT_READ_MAX_CHARS = 16_000;

export interface BashGuardResult {
  action: "allow" | "patch" | "block";
  patchedTimeout?: number;
  reason?: string;
}

const NON_BLOCKING_PREFIXES =
  /^(?:which|command\s+-v|type|man|dpkg|rpm|pkill|pgrep|kill|killall|ps|ls|cat|head|grep|rg|find|stat|file|readlink|chmod|chown|rm|mv|cp|tar|unzip|curl|wget|echo|printf|git|ldd|strings|realpath|sha256sum|md5sum|wc|sort|uniq|sed|awk|diff)\b/i;

const FOREGROUND_GUI_RE =
  /^(?:\/[\w./-]*\/)?(antigravity|code|cursor|chromium|chromium-browser|google-chrome|firefox|xdg-open|gnome-open|electron|nautilus|gedit|vlc|gimp|libreoffice|blender)\b/i;

const FOREGROUND_DAEMON_RE =
  /(?:^|[;&|]\s*)(?:tail\s+(?:-[a-zA-Z]*f|--follow)\b|journalctl\s+(?:-[a-zA-Z]*f|--follow)\b|watch\s+|npm\s+(?:run\s+dev|start)\b|(?:yarn|pnpm)\s+dev\b|npx\s+vite\b|vite(?:\s|$)(?!.*build)|python3?\s+-m\s+http\.server\b|flask\s+run\b|uvicorn\b|(?:^|[;&|]\s*)(?:top|htop|vim|nvim|nano|less|more)\b)/i;

const SAFE_QUERY_FLAGS_RE = /(?:^|\s)(?:--version|-v|-V|--help|-h|--list-extensions|--status|--dump-dom|--headless|--background|-b)(?:\s|$)/;

const DETACHED_BG_RE = /(?:(?:nohup|setsid)\b[\s\S]*&\s*$|>\s*\/dev\/null[\s\S]*2>&1\s*&\s*$|&\s*disown\b)/;

const BOUNDED_TIMEOUT_RE = /^(?:env\s+(?:\w+=\S+\s+)*)?timeout\s+(?:-[^\s]+\s+)*\d+/;

function stripLeadingEnvAssignments(cmd: string): string {
  return cmd.trim().replace(/^(?:[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|'[^']*'|[^\s]+)\s+)+/, "");
}

export function evaluateBashGuard(command: string, timeout?: number): BashGuardResult {
  const raw = (command || "").trim();
  if (!raw) {
    return timeout === undefined ? { action: "patch", patchedTimeout: DEFAULT_BASH_TIMEOUT_S } : { action: "allow" };
  }

  const stripped = stripLeadingEnvAssignments(raw);

  // 1. Interactive sudo without non-interactive flags hangs waiting for password.
  const segments = stripped.split(/(?:&&|\|\||;|\|)/).map((s) => stripLeadingEnvAssignments(s));
  for (const seg of segments) {
    if (/^sudo\b/.test(seg)) {
      const hasSafeSudo = /(?:^|\s)(?:-n|--non-interactive|-S|--stdin|-h|--help|-V|--version)(?:\s|$)/.test(seg);
      if (!hasSafeSudo) {
        return {
          action: "block",
          reason:
            "BLOCKED: Bare `sudo` waits interactively for a password and will hang. Use `sudo -n ...` to test passwordless sudo, or call `ask_user` if the user must run a sudo command.",
        };
      }
    }

    // 2. Interactive apt install/upgrade/remove without -y hangs on [Y/n] prompt.
    if (/(?:^|\s)apt(?:-get)?\s+(?:install|upgrade|dist-upgrade|full-upgrade|remove|purge|autoremove)\b/.test(seg)) {
      const hasYes = /(?:^|\s)(?:-y|--yes|--assume-yes|-s|--simulate|--dry-run)(?:\s|$)/.test(seg);
      if (!hasYes) {
        return {
          action: "block",
          reason:
            "BLOCKED: `apt` / `apt-get` without `-y` waits for interactive confirmation and will hang. Add `-y` (and `DEBIAN_FRONTEND=noninteractive`) or call `ask_user` if permission is needed.",
        };
      }
    }
  }

  // 3. Foreground GUI app or blocking server/watcher guard (check every chained command segment).
  const isBoundedOrDetached = BOUNDED_TIMEOUT_RE.test(stripped) || DETACHED_BG_RE.test(raw);
  if (!isBoundedOrDetached) {
    for (const seg of segments) {
      if (!seg || BOUNDED_TIMEOUT_RE.test(seg) || NON_BLOCKING_PREFIXES.test(seg)) continue;
      const guiMatch = seg.match(FOREGROUND_GUI_RE);
      if (guiMatch && !SAFE_QUERY_FLAGS_RE.test(seg)) {
        const app = guiMatch[1];
        return {
          action: "block",
          reason:
            `BLOCKED: Launching GUI app \`${app}\` in the foreground hangs the shell tool until killed. Verify installation with \`which ${app}\` or \`${app} --version\`, or detach cleanly with \`nohup ${app} </dev/null >/tmp/${app}.log 2>&1 &\`.`,
        };
      }
      if (FOREGROUND_DAEMON_RE.test(seg)) {
        return {
          action: "block",
          reason:
            "BLOCKED: Foreground watcher/server/TUI command will hang forever. Wrap with `timeout <sec> ...`, use a non-streaming alternative (e.g. `tail -n 50`), or detach with `nohup ... </dev/null >/tmp/service.log 2>&1 &`.",
        };
      }
    }
  }

  // 4. Enforce finite default & max timeout.
  if (timeout === undefined) {
    return { action: "patch", patchedTimeout: DEFAULT_BASH_TIMEOUT_S };
  }
  if (!Number.isFinite(timeout) || timeout <= 0) {
    return { action: "patch", patchedTimeout: DEFAULT_BASH_TIMEOUT_S };
  }
  if (timeout > MAX_BASH_TIMEOUT_S) {
    return { action: "patch", patchedTimeout: MAX_BASH_TIMEOUT_S };
  }

  return { action: "allow" };
}

export interface TrimOptions {
  maxLines?: number;
  maxChars?: number;
  overflowPath?: string;
}

export interface TrimResult {
  text: string;
  trimmed: boolean;
  originalLines: number;
  originalChars: number;
}

export function trimToolOutput(text: string, opts: TrimOptions = {}): TrimResult {
  const maxLines = opts.maxLines ?? DEFAULT_TRIM_MAX_LINES;
  const maxChars = opts.maxChars ?? DEFAULT_TRIM_MAX_CHARS;
  const lines = text.split("\n");
  const originalLines = lines.length;
  const originalChars = text.length;

  if (originalLines <= maxLines && originalChars <= maxChars) {
    return { text, trimmed: false, originalLines, originalChars };
  }

  const headCount = Math.min(25, Math.floor(maxLines * 0.3));
  const tailCount = Math.max(20, maxLines - headCount);

  let headText: string;
  let tailText: string;
  if (originalLines > maxLines) {
    headText = lines.slice(0, headCount).join("\n");
    tailText = lines.slice(originalLines - tailCount).join("\n");
  } else {
    const headChars = Math.floor(maxChars * 0.3);
    const tailChars = Math.floor(maxChars * 0.65);
    headText = text.slice(0, headChars);
    tailText = text.slice(originalChars - tailChars);
  }

  // Also enforce total char budget after line trimming.
  const budgetHead = Math.floor(maxChars * 0.3);
  const budgetTail = Math.floor(maxChars * 0.65);
  if (headText.length > budgetHead) headText = headText.slice(0, budgetHead);
  if (tailText.length > budgetTail) tailText = tailText.slice(tailText.length - budgetTail);

  const omittedLines = Math.max(0, originalLines - headCount - tailCount);
  const pathNote = opts.overflowPath ? ` Full output saved to: ${opts.overflowPath}` : "";
  const marker = `\n\n[... trimmed ${omittedLines > 0 ? `${omittedLines} lines / ` : ""}${originalChars} chars total to protect 48K–64K recall sweet spot.${pathNote} ...]\n\n`;

  return {
    text: headText + marker + tailText,
    trimmed: true,
    originalLines,
    originalChars,
  };
}

/**
 * Head-preserving trimmer for source-file `read` outputs: never chops out the middle
 * of code. Keeps up to 400 lines / 16K chars from the top and tells the model the exact
 * next line offset to continue reading cleanly.
 */
export function trimReadOutput(text: string, opts: TrimOptions & { startOffset?: number } = {}): TrimResult {
  const maxLines = opts.maxLines ?? DEFAULT_READ_MAX_LINES;
  const maxChars = opts.maxChars ?? DEFAULT_READ_MAX_CHARS;
  const startOffset = Math.max(1, Number(opts.startOffset) || 1);
  const lines = text.split("\n");
  const originalLines = lines.length;
  const originalChars = text.length;

  if (originalLines <= maxLines && originalChars <= maxChars) {
    return { text, trimmed: false, originalLines, originalChars };
  }

  let keptLines = lines.slice(0, maxLines);
  let headText = keptLines.join("\n");
  if (headText.length > maxChars) {
    headText = headText.slice(0, maxChars);
    const lastNl = headText.lastIndexOf("\n");
    if (lastNl > 0) headText = headText.slice(0, lastNl);
    keptLines = headText.split("\n");
  }

  const nextOffset = startOffset + keptLines.length;
  const remainingLines = Math.max(0, originalLines - keptLines.length);
  const pathNote = opts.overflowPath ? ` Full copy: ${opts.overflowPath}.` : "";
  const marker = `\n\n[... truncated ${remainingLines} remaining lines (${originalChars} chars total). Continue with read(..., offset=${nextOffset}).${pathNote} ...]\n`;

  return {
    text: headText + marker,
    trimmed: true,
    originalLines,
    originalChars,
  };
}

export function normalizeToolCall(toolName: string, input: Record<string, unknown> | undefined): string {
  const safe = input && typeof input === "object" ? input : {};
  if (toolName === "bash") {
    const cmd = String(safe.command ?? "").trim().replace(/\s+/g, " ");
    return `bash:${cmd}`;
  }
  if (toolName === "read" || toolName === "write" || toolName === "edit") {
    const p = String(safe.path ?? safe.file_path ?? "");
    const extra = toolName === "read"
      ? `${safe.offset ?? ""}:${safe.limit ?? ""}`
      : toolName === "edit"
        ? String(safe.oldText ?? "").slice(0, 80)
        : String(safe.content ?? "").slice(0, 80);
    return `${toolName}:${p}:${extra}`;
  }
  return `${toolName}:${JSON.stringify(safe).slice(0, 200)}`;
}

export function normalizeError(text: string): string {
  const cleaned = text
    .replace(/\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b/g, "<ts>")
    .replace(/\bpid[=:\s]+\d+\b/gi, "pid=<n>")
    .replace(/\b0x[0-9a-f]+\b/gi, "<hex>")
    .replace(/\s+/g, " ")
    .trim();
  // Prefer the last meaningful error line if multi-line
  const errLine = text
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => /error|fail|exception|denied|not found|command not found|timed out|killed|segfault/i.test(l))
    .pop();
  return (errLine || cleaned).slice(0, 180).toLowerCase();
}

const READ_ONLY_TOOLS = new Set(["read", "grep", "find", "ls"]);
const VERIFY_CMD_RE =
  /\b(pytest|unittest|jest|vitest|mocha|cargo\s+test|go\s+test|npm\s+test|pnpm\s+test|yarn\s+test|node\s+--test|node\s+--check|python3?\s+-m\s+(?:unittest|pytest|py_compile)|tsc\b|eslint|ruff|flake8|mypy|make\s+test|ctest|which\s+|command\s+-v|--version|curl\b|stat\b|test\s+-[efdx]|git\s+status|git\s+diff)\b/i;

export interface ToolRecord {
  fingerprint: string;
  toolName: string;
  isError: boolean;
  errorSig: string;
  timestamp: number;
}

export interface BeforeToolCheck {
  status: "ok" | "block_loop" | "budget_exhausted";
  reason?: string;
}

export class LoopTracker {
  recentCalls: ToolRecord[] = [];
  recentErrors: string[] = [];
  recentToolNotes: string[] = [];
  filesTouched = new Set<string>();
  consecutiveErrors = 0;
  repeatedErrorCount = 0;
  loopBlocksInRun = 0;
  stalledTurns = 0;
  totalToolCalls = 0;
  lastToolFailed = false;
  hadCodeOrSystemChanges = false;
  verifiedAfterLastChange = false;
  private lastErrorSig = "";
  private turnHadProgress = false;
  private turnHadTools = false;

  resetForNewRun(): void {
    this.recentCalls = [];
    this.recentErrors = [];
    this.recentToolNotes = [];
    this.consecutiveErrors = 0;
    this.repeatedErrorCount = 0;
    this.loopBlocksInRun = 0;
    this.stalledTurns = 0;
    this.totalToolCalls = 0;
    this.lastToolFailed = false;
    this.hadCodeOrSystemChanges = false;
    this.verifiedAfterLastChange = false;
    this.lastErrorSig = "";
    this.turnHadProgress = false;
    this.turnHadTools = false;
  }

  resetAfterPivot(): void {
    this.consecutiveErrors = 0;
    this.repeatedErrorCount = 0;
    this.stalledTurns = 0;
    this.loopBlocksInRun = 0;
    this.lastErrorSig = "";
  }

  beginTurn(): void {
    this.turnHadProgress = false;
    this.turnHadTools = false;
  }

  endTurn(): void {
    if (this.turnHadTools) {
      if (this.turnHadProgress) {
        this.stalledTurns = 0;
      } else {
        this.stalledTurns += 1;
      }
    }
  }

  checkBeforeToolCall(
    toolName: string,
    input: Record<string, unknown> | undefined,
    mode: PersistentMode
  ): BeforeToolCheck {
    // Never block our own checkpoint/handoff tools
    if (toolName === "task_checkpoint" || toolName === "ask_user") {
      return { status: "ok" };
    }

    const maxTools = mode === "yolo" ? 70 : 35;
    if (this.totalToolCalls >= maxTools) {
      return {
        status: "budget_exhausted",
        reason: `Tool budget reached (${maxTools} calls in this run). Stop calling tools and present your completed work or a structured handoff to the user.`,
      };
    }

    const fp = normalizeToolCall(toolName, input);
    const tail = this.recentCalls.slice(-4);

    // 1. Immediate repeat of a failing call (or same failing call >= 2 times recently)
    const prev = tail[tail.length - 1];
    if (prev && prev.fingerprint === fp && prev.isError) {
      this.loopBlocksInRun += 1;
      return {
        status: "block_loop",
        reason:
          "LOOP BLOCKED: You just ran this exact failing tool call. Do NOT repeat the same command. Record this failed approach in `task_checkpoint`, inspect the root cause, try a genuinely different strategy, or call `ask_user` if you are blocked.",
      };
    }

    const sameFailingRecent = tail.filter((c) => c.fingerprint === fp && c.isError).length;
    if (sameFailingRecent >= 2) {
      this.loopBlocksInRun += 1;
      return {
        status: "block_loop",
        reason:
          "LOOP BLOCKED: This tool call has already failed twice recently. Change strategy completely or call `ask_user` with what you found and what is blocking you.",
      };
    }

    // 2. Same read-only tool repeated >= 3 times in last 5 calls without an edit in between
    if (READ_ONLY_TOOLS.has(toolName)) {
      const lastFive = this.recentCalls.slice(-5);
      const hasMutationBetween = lastFive.some((c) => c.toolName === "edit" || c.toolName === "write" || c.toolName === "bash");
      const sameReads = lastFive.filter((c) => c.fingerprint === fp).length;
      if (!hasMutationBetween && sameReads >= 3) {
        this.loopBlocksInRun += 1;
        return {
          status: "block_loop",
          reason:
            "LOOP BLOCKED: You already read/searched this exact target 3 times without making changes. Use the information you already have to take the next concrete action, or call `ask_user` if stuck.",
        };
      }
    }

    return { status: "ok" };
  }

  recordToolResult(
    toolName: string,
    input: Record<string, unknown> | undefined,
    outputText: string,
    isError: boolean
  ): { consecutiveErrors: number; repeatedErrorCount: number } {
    // Meta-tools do not count as real workspace actions or progress (prevents stalling via checkpoint spam).
    if (toolName === "task_checkpoint" || toolName === "ask_user") {
      return {
        consecutiveErrors: this.consecutiveErrors,
        repeatedErrorCount: this.repeatedErrorCount,
      };
    }

    this.totalToolCalls += 1;
    this.turnHadTools = true;
    const fp = normalizeToolCall(toolName, input);
    const errorSig = isError ? normalizeError(outputText) : "";

    this.recentCalls.push({
      fingerprint: fp,
      toolName,
      isError,
      errorSig,
      timestamp: Date.now(),
    });
    if (this.recentCalls.length > 20) this.recentCalls.shift();

    const shortNote = `${toolName}${isError ? " [ERR]" : " [OK]"}: ${fp.slice(0, 90)}`;
    this.recentToolNotes.push(shortNote);
    if (this.recentToolNotes.length > 12) this.recentToolNotes.shift();

    this.lastToolFailed = isError;

    if (isError) {
      this.consecutiveErrors += 1;
      if (errorSig && errorSig === this.lastErrorSig) {
        this.repeatedErrorCount += 1;
      } else {
        this.lastErrorSig = errorSig;
        this.repeatedErrorCount = 1;
      }
      const errSnippet = outputText.trim().split("\n").slice(-3).join(" | ").slice(0, 180);
      if (errSnippet) {
        this.recentErrors.push(`${toolName}: ${errSnippet}`);
        if (this.recentErrors.length > 8) this.recentErrors.shift();
      }
      if (toolName === "bash") {
        this.verifiedAfterLastChange = false;
      }
    } else {
      this.consecutiveErrors = 0;
      this.repeatedErrorCount = 0;
      this.lastErrorSig = "";
      this.turnHadProgress = true;

      if (toolName === "write" || toolName === "edit") {
        const p = String(input?.path ?? input?.file_path ?? "").trim();
        if (p) this.filesTouched.add(p);
        this.hadCodeOrSystemChanges = true;
        this.verifiedAfterLastChange = false;
      } else if (toolName === "bash") {
        const cmd = String(input?.command ?? "");
        const writesFile = /(?:^|\s)(?:>>?)\s*(?!\/dev\/null\b)(?!&[12]\b)\S+/.test(cmd);
        if (VERIFY_CMD_RE.test(cmd) && !writesFile) {
          this.verifiedAfterLastChange = true;
        } else if (writesFile || /\b(install|dpkg|apt|pip|npm\s+i|mkdir|cp|mv|rm|tee|sed\s+-i|chmod|tar|unzip|curl\s+.*-o|wget)\b/i.test(cmd)) {
          this.hadCodeOrSystemChanges = true;
          this.verifiedAfterLastChange = false;
        }
      }
    }

    return {
      consecutiveErrors: this.consecutiveErrors,
      repeatedErrorCount: this.repeatedErrorCount,
    };
  }
}

export function shouldTriggerCompaction(
  tokens: number | null | undefined,
  estimatedChars: number,
  thresholdTokens = DEFAULT_COMPACT_THRESHOLD_TOKENS
): { shouldCompact: boolean; currentTokens: number } {
  const currentTokens =
    typeof tokens === "number" && Number.isFinite(tokens) && tokens > 0
      ? Math.round(tokens)
      : Math.ceil(Math.max(0, estimatedChars) / 3.6);
  return {
    shouldCompact: currentTokens >= thresholdTokens,
    currentTokens,
  };
}

export function looksLikeUnfinishedWork(assistantText: string): boolean {
  const t = (assistantText || "").trim();
  if (!t) return true;
  const tail = t.slice(-240);
  return /(?:^|\n|\.\s+)(?:now\s+(?:let me|i will|i'll)|next(?:,)?\s+(?:i will|i'll|let me|let's)|let me\s+(?:check|inspect|verify|run|test|fix|read|search|look)|i(?:'ll| will)\s+(?:now\s+)?(?:check|inspect|verify|run|test|fix|install|download|try))[^.!?\n]{0,120}[:.]?\s*$/i.test(
    tail
  );
}

export function looksLikeActionableTask(prompt: string): boolean {
  const p = (prompt || "").trim();
  if (!p || p.length < 6) return false;
  if (/^(?:what|why|how does|explain|define|compare|summarize|hi|hello|hey|thanks)\b/i.test(p) && !/\b(fix|build|create|write|edit|implement|install|download|debug|refactor|run|test|deploy|setup|configure|solve|find the bug)\b/i.test(p)) {
    return false;
  }
  return /\b(fix|build|create|write|edit|implement|install|download|debug|refactor|run|test|deploy|setup|configure|solve|update|add|remove|migrate|upgrade|patch|check the repo|make it work)\b/i.test(
    p
  );
}

export interface SettlementInput {
  mode: PersistentMode;
  outcome: "completed" | "aborted" | "error";
  hasUI: boolean;
  userPrompt: string;
  assistantText: string;
  ledger: TaskLedger;
  toolCallsInRun: number;
  lastToolFailed: boolean;
  consecutiveErrors: number;
  repeatedErrorCount: number;
  loopBlocksInRun: number;
  stalledTurns: number;
  continuationCount: number;
  autonomousPivotsUsed: number;
  verifierResult: { passed: boolean; output: string } | null;
  hadExplicitAskUserStop: boolean;
  hadCodeOrSystemChanges: boolean;
  verifiedAfterLastChange: boolean;
  recentErrors: string[];
}

export type SettlementDecision =
  | { action: "stop_passthrough"; reason: string }
  | { action: "stop_done"; reason: string }
  | { action: "stop_blocked"; reason: string; handoffText: string }
  | { action: "continue_verify"; message: string }
  | { action: "continue_work"; message: string }
  | { action: "continue_pivot"; message: string; shouldCompact: boolean };

export type BackendEngine = "avalon" | "strata" | "other";

export interface ReasoningBudgetInput {
  engine: BackendEngine;
  finalHandoffRequested: boolean;
  toolCallsInRun: number;
  lastToolFailed: boolean;
  consecutiveErrors: number;
  autonomousPivotsUsed: number;
  continuationCount: number;
  hadCodeOrSystemChanges?: boolean;
  verifiedAfterLastChange?: boolean;
}

/**
 * Selects sampler-side `reasoning_budget_tokens` per turn without mutating prompt text
 * (preserves 100% KV prefix cache). On Strata, `0` disables the cap completely, so
 * final handoffs send `1` on Strata and `0` on Avalon.
 *
 * Phase-aware budget allocation (aligned with Qwen4 low effort):
 * - Final handoff or post-verification summary -> 1 (Strata) / 0 (Avalon)
 * - Error recovery / strategy pivot -> 2048
 * - Post-read synthesis / editing / continuation -> 1536
 * - Initial discovery / Turn 1 (calls ls/bash/read first) -> 512
 * - Routine verified/post-edit follow-ups -> 768
 */
export function selectReasoningBudget(input: ReasoningBudgetInput): number {
  if (input.finalHandoffRequested) {
    return input.engine === "strata" ? 1 : 0;
  }
  if (input.lastToolFailed || input.consecutiveErrors > 0 || input.autonomousPivotsUsed > 0) {
    return 2048;
  }
  if (input.hadCodeOrSystemChanges && input.verifiedAfterLastChange && input.continuationCount === 0) {
    return input.engine === "strata" ? 1 : 0;
  }
  if (input.toolCallsInRun === 0) {
    return 512;
  }
  if (input.continuationCount > 0 || !input.hadCodeOrSystemChanges) {
    return 1536;
  }
  return 768;
}

export type GearPolicy = "auto" | "exact" | "ssd-fast" | "fast" | "turbo";

export interface RoutingGear {
  tailSkip: number;
  tailSkipSsd?: boolean;
  label: "EXACT" | "SSD-FAST" | "FAST" | "TURBO";
  reason: string;
}

export interface GearSelectionInput {
  mode: PersistentMode;
  policy: GearPolicy;
  lastToolFailed: boolean;
  consecutiveErrors: number;
  autonomousPivotsUsed: number;
  hadCodeOrSystemChanges: boolean;
  verifiedAfterLastChange: boolean;
  continuationCount: number;
  engine?: BackendEngine;
  /** Tool calls so far in this run. 0 means the planning turn. */
  toolCallsInRun?: number;
}

/**
 * Selects the optimal per-request MoE tail-skip gear (zero reload, zero KV wipe) for
 * both patched Avalon and patched Strata.
 * - exact:    tailSkip=0 -> 100% lossless routing (errors, pivots, edits, verification, continuations)
 * - ssd-fast: tailSkip=3, ssd=true -> Strata only (keeps VRAM+RAM exact, skips cold SSD tail misses)
 * - fast:     tailSkip=7 (Avalon) / 4 (Strata) -> conservative tail-skip
 * - turbo:    tailSkip=6 (Avalon) / 3 (Strata) -> max-speed tail-skip
 */
export function selectRoutingGear(input: GearSelectionInput): RoutingGear {
  const isStrata = input.engine === "strata";
  if (input.policy === "exact") {
    return { tailSkip: 0, tailSkipSsd: false, label: "EXACT", reason: "Pinned exact policy" };
  }
  if (input.policy === "ssd-fast") {
    return {
      tailSkip: isStrata ? 3 : 7,
      tailSkipSsd: isStrata,
      label: isStrata ? "SSD-FAST" : "FAST",
      reason: isStrata ? "Pinned SSD-only tail-skip (VRAM+RAM exact)" : "Pinned fast policy (KL 0.0126)",
    };
  }
  if (input.policy === "fast") {
    return {
      tailSkip: isStrata ? 4 : 7,
      tailSkipSsd: false,
      label: "FAST",
      reason: isStrata ? "Pinned Strata fast policy (tail_skip=4)" : "Pinned fast policy (KL 0.0126)",
    };
  }
  if (input.policy === "turbo") {
    return {
      tailSkip: isStrata ? 3 : 6,
      tailSkipSsd: false,
      label: "TURBO",
      reason: isStrata ? "Pinned Strata turbo policy (tail_skip=3)" : "Pinned turbo policy",
    };
  }

  // Auto dynamic gear shifting: exact when accuracy matters, ssd-fast/fast/turbo on clean exploration!
  if (input.lastToolFailed || input.consecutiveErrors > 0 || input.autonomousPivotsUsed > 0) {
    return { tailSkip: 0, tailSkipSsd: false, label: "EXACT", reason: "Error recovery / pivot turn (lossless)" };
  }
  if (input.hadCodeOrSystemChanges && !input.verifiedAfterLastChange) {
    return { tailSkip: 0, tailSkipSsd: false, label: "EXACT", reason: "Post-edit verification turn (lossless)" };
  }
  if (input.continuationCount > 0) {
    return { tailSkip: 0, tailSkipSsd: false, label: "EXACT", reason: "Persistent continuation turn (lossless)" };
  }
  if (input.toolCallsInRun === 0) {
    return { tailSkip: 0, tailSkipSsd: false, label: "EXACT", reason: "Planning turn (lossless)" };
  }
  if (isStrata) {
    return { tailSkip: 3, tailSkipSsd: true, label: "SSD-FAST", reason: "Strata clean exploration (SSD-only skip=3)" };
  }
  if (input.mode === "yolo") {
    return { tailSkip: 6, tailSkipSsd: false, label: "TURBO", reason: "YOLO clean exploration (tail_skip=6)" };
  }
  return { tailSkip: 7, tailSkipSsd: false, label: "FAST", reason: "Clean exploration (tail_skip=7, KL 0.0126)" };
}

export function decideSettlement(input: SettlementInput): SettlementDecision {
  if (input.mode === "off" || input.outcome !== "completed") {
    return { action: "stop_passthrough", reason: `mode=${input.mode}, outcome=${input.outcome}` };
  }

  // Respect explicit blocked status or ask_user stop immediately
  if (input.hadExplicitAskUserStop || input.ledger.status === "blocked") {
    const reason = input.ledger.blocker || "Agent requested user guidance before continuing.";
    return {
      action: "stop_blocked",
      reason,
      handoffText: formatBlockedHandoff(input.ledger, reason, input.recentErrors),
    };
  }

  const limits =
    input.mode === "yolo"
      ? { maxContinuations: 20, maxPivots: 2, maxConsecutiveErrors: 4, maxLoopBlocks: 3, maxStalledTurns: 4 }
      : { maxContinuations: 6, maxPivots: 1, maxConsecutiveErrors: 3, maxLoopBlocks: 2, maxStalledTurns: 3 };

  // External verifier command is authoritative when configured!
  if (input.verifierResult !== null) {
    if (input.verifierResult.passed && input.ledger.remaining.length === 0) {
      return { action: "stop_done", reason: "External verifier command passed with exit code 0." };
    }
    if (!input.verifierResult.passed) {
      const stuck =
        input.continuationCount >= limits.maxContinuations ||
        (input.consecutiveErrors >= limits.maxConsecutiveErrors && input.autonomousPivotsUsed >= limits.maxPivots);
      if (stuck) {
        const reason = `External verifier still failing: ${input.verifierResult.output.slice(0, 240)}`;
        return {
          action: "stop_blocked",
          reason,
          handoffText: formatBlockedHandoff(input.ledger, reason, [...input.recentErrors, input.verifierResult.output]),
        };
      }
      return {
        action: "continue_verify",
        message:
          `[PERSISTENT VERIFIER FAILED] Command \`${input.ledger.verifierCommand || "verifier"}\` failed:\n${input.verifierResult.output.slice(0, 1800)}\n\nFix the root cause, re-verify, and update \`task_checkpoint\`. If you cannot resolve this without user help, call \`ask_user\`.`,
      };
    }
  }

  // Stuck / loop / stall detection BEFORE continuation pushes (guarantees zero infinite loops!)
  const isStuck =
    input.consecutiveErrors >= limits.maxConsecutiveErrors ||
    input.repeatedErrorCount >= 3 ||
    input.loopBlocksInRun >= limits.maxLoopBlocks ||
    input.stalledTurns >= limits.maxStalledTurns;

  if (isStuck) {
    if (input.autonomousPivotsUsed < limits.maxPivots && input.continuationCount < limits.maxContinuations) {
      const shouldCompact = input.autonomousPivotsUsed >= 1;
      const failedHint = input.recentErrors.length
        ? `Recent errors:\n- ${input.recentErrors.slice(-3).join("\n- ")}`
        : "Multiple attempts stalled without forward progress.";
      return {
        action: "continue_pivot",
        shouldCompact,
        message:
          `[PERSISTENT STRATEGY PIVOT ${input.autonomousPivotsUsed + 1}/${limits.maxPivots}] Your current approach is looping or stalling.\n${failedHint}\n\nDo NOT repeat the previous tactic. Either:\n1. Record what failed in \`task_checkpoint\` and try a genuinely different root-cause approach, OR\n2. If this requires missing credentials, sudo, an external choice, or cannot be solved locally, call \`ask_user\` right now with what you found, what failed, what remains, and what to do next.`,
      };
    }

    const reason =
      input.loopBlocksInRun >= limits.maxLoopBlocks
        ? "Repeated identical tool/command loops without new progress."
        : input.consecutiveErrors >= limits.maxConsecutiveErrors
          ? `${input.consecutiveErrors} consecutive tool failures without resolution.`
          : "Multiple turns stalled with no forward progress.";
    return {
      action: "stop_blocked",
      reason,
      handoffText: formatBlockedHandoff(input.ledger, reason, input.recentErrors),
    };
  }

  // Hard continuation ceiling
  if (input.continuationCount >= limits.maxContinuations) {
    const reason = `Reached persistent continuation limit (${limits.maxContinuations} autonomous rounds).`;
    return {
      action: "stop_blocked",
      reason,
      handoffText: formatBlockedHandoff(input.ledger, reason, input.recentErrors),
    };
  }

  // Pure conversational Q&A passthrough (no tools, no active goal/verifier, not YOLO)
  if (
    input.toolCallsInRun === 0 &&
    !input.ledger.goal &&
    !input.ledger.verifierCommand &&
    input.ledger.remaining.length === 0 &&
    input.mode !== "yolo" &&
    !looksLikeActionableTask(input.userPrompt) &&
    !looksLikeUnfinishedWork(input.assistantText)
  ) {
    return { action: "stop_passthrough", reason: "Simple non-actionable Q&A." };
  }

  // Explicit DONE from task_checkpoint
  if (input.ledger.status === "done") {
    if (input.lastToolFailed) {
      return {
        action: "continue_verify",
        message:
          "[PERSISTENT CHECK] You marked the task done, but your last tool call failed. Verify whether the failure matters, fix or confirm it cleanly, then finalize.",
      };
    }
    if (input.hadCodeOrSystemChanges && !input.verifiedAfterLastChange && input.continuationCount < 2) {
      return {
        action: "continue_verify",
        message:
          "[PERSISTENT VERIFY] You modified files or system state after your last check. Run one quick concrete verification check to prove it works, then finish.",
      };
    }
    return { action: "stop_done", reason: "Task checkpoint marked done with clean verification." };
  }

  // Unresolved last error
  if (input.lastToolFailed) {
    return {
      action: "continue_work",
      message:
        "[PERSISTENT CONTINUE] The last tool call failed and has not been resolved. Diagnose the root cause, fix it, and verify—or call `ask_user` if you are genuinely blocked.",
    };
  }

  // Explicit remaining items in ledger
  if (input.ledger.remaining.length > 0) {
    return {
      action: "continue_work",
      message:
        `[PERSISTENT CONTINUE] Remaining items in task ledger:\n- ${input.ledger.remaining.join("\n- ")}\n\nWork through the next remaining item, verify the result, and call \`task_checkpoint(status="done")\` once complete (or \`ask_user\` if blocked).`,
    };
  }

  // Assistant text ended with "Now let me..." without calling a tool
  if (looksLikeUnfinishedWork(input.assistantText)) {
    return {
      action: "continue_work",
      message:
        "[PERSISTENT CONTINUE] You stopped mid-plan without executing the next step. Execute the step now, verify the outcome, and stop cleanly once done (or call `ask_user` if stuck).",
    };
  }

  // Modified files / installed software without verifying it actually works
  if (input.hadCodeOrSystemChanges && !input.verifiedAfterLastChange) {
    return {
      action: "continue_verify",
      message:
        "[PERSISTENT VERIFY] You made file or system changes without running a verification check afterward. Run one concrete verification command (tests, syntax check, or binary version/status check) to prove your result works, then call `task_checkpoint(status=\"done\")` and present your final answer.",
    };
  }

  // In YOLO mode, do not accept a pure talk-only response on an actionable prompt
  if (input.mode === "yolo" && input.toolCallsInRun === 0 && looksLikeActionableTask(input.userPrompt) && input.continuationCount === 0) {
    return {
      action: "continue_work",
      message:
        "[PERSISTENT YOLO] Do not stop at a plan or explanation. Inspect the environment, execute the task directly, verify the result, and call `task_checkpoint(status=\"done\")` when finished (or `ask_user` if blocked).",
    };
  }

  // Everything clean, verified, and complete -> STOP IMMEDIATELY!
  return { action: "stop_done", reason: "Deliverable complete with no unresolved errors or remaining items." };
}
