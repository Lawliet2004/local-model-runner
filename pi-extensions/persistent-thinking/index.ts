import type {
  ExtensionAPI,
  ExtensionContext,
  SessionBoundaryDraft,
} from "@earendil-works/pi-coding-agent";
import { isToolCallEventType } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as http from "node:http";
import * as os from "node:os";
import * as path from "node:path";

import {
  type PersistentMode,
  type TaskLedger,
  createEmptyLedger,
  mergeCheckpoint,
  loadLedger,
  saveLedger,
  clearLedger,
  formatLedgerMarkdown,
  formatCompactionSummary,
  statePathsForCwd,
} from "./ledger.ts";
import {
  type BackendEngine,
  type GearPolicy,
  type RoutingGear,
  DEFAULT_COMPACT_THRESHOLD_TOKENS,
  LoopTracker,
  evaluateBashGuard,
  trimToolOutput,
  trimReadOutput,
  shouldTriggerCompaction,
  decideSettlement,
  selectRoutingGear,
  selectReasoningBudget,
} from "./core.ts";

const MODE_FILE = path.join(os.tmpdir(), "pi-persist-mode.txt");
const OVERFLOW_LOG_DIR = path.join(os.tmpdir(), "pi-persistent-logs");
const TRIM_ELIGIBLE_TOOLS = new Set(["bash", "grep", "find", "ls"]);

export function computePrefixSlotFilename(
  engine: BackendEngine,
  modelId: string,
  systemFingerprint: string,
  tools: readonly string[]
): string {
  const key = JSON.stringify({
    engine,
    modelId: modelId || "qwen4-35b-a3b",
    systemFingerprint,
    tools: [...tools].sort(),
  });
  const hash = crypto.createHash("sha256").update(key).digest("hex").slice(0, 16);
  return `pi-${engine}-prefix-${hash}.bin`;
}

/**
 * Static system-prompt guidance injected once per session in `before_agent_start`.
 * Kept completely static (no turn numbers or timestamps) so Strata's KV prefix cache
 * stays 100% hot (~1.3s warm TTFT) across long multi-round runs.
 */
const PERSISTENT_SYSTEM_GUIDANCE = [
  "You are operating inside Persistent Thinking Mode with a disk-backed task ledger and automatic safety guardrails.",
  "",
  "Follow this 3-way decision gate on every task:",
  "1. DONE — STOP CLEANLY: Once the user's core goal is actually verified working (via tests, syntax/build checks, or direct command/file verification), give a concise final answer and stop. Never keep tweaking unrelated things or chasing harmless warnings forever.",
  "2. NOT DONE — WORK HARDER: Never stop at a plan, partial edit, or unverified guess. Execute the work, run a concrete check to prove it works, inspect the actual output, and fix any failures until the result is genuinely solid.",
  "3. STUCK — ESCALATE HONESTLY: Never repeat the exact same failing command. If an approach fails twice, record it in `task_checkpoint(failed=...)` and switch to a genuinely different strategy. If you hit a real blocker (missing info, credentials/sudo, broken external dependency, ambiguous user preference, or two failed strategies), stop wasting time and call `ask_user` with: what you found/completed, what failed, what remains, and a clear question with concrete options for what to do next.",
  "",
  "Execution discipline:",
  "- Skip `task_checkpoint` on short tasks that complete in <=3 tool calls. For longer tasks (4+ tool calls, failures/pivots, or nearing 48K compaction), piggyback `task_checkpoint` in the same turn alongside real tool calls so progress survives compaction.",
  "- Never launch blocking GUI apps or foreground servers directly in `bash`. Verify installs with `which` / `--version`, or detach background processes cleanly with `nohup ... </dev/null >/tmp/app.log 2>&1 &`.",
].join("\n");

function parseMode(raw: unknown): PersistentMode | null {
  const s = String(raw ?? "").trim().toLowerCase();
  if (s === "assist" || s === "on" || s === "auto") return "assist";
  if (s === "yolo" || s === "max" || s === "forever") return "yolo";
  if (s === "off" || s === "none" || s === "false" || s === "0") return "off";
  return null;
}

function parseGearPolicy(raw: unknown): GearPolicy | null {
  const s = String(raw ?? "").trim().toLowerCase();
  if (s === "auto" || s === "exact" || s === "ssd-fast" || s === "fast" || s === "turbo") return s;
  return null;
}

function resolveAvalonOrigin(ctx: ExtensionContext): string {
  const raw = String((ctx.model as any)?.baseUrl || "http://127.0.0.1:8081/v1");
  try {
    const u = new URL(raw);
    return `${u.protocol}//${u.host}`;
  } catch {
    return "http://127.0.0.1:8081";
  }
}

function slotSaveDirFor(engine: BackendEngine): string {
  if (process.env.SLOT_SAVE_PATH) return process.env.SLOT_SAVE_PATH;
  const sub = engine === "strata" ? "strata-slots" : "avalon-slots";
  return path.join(os.homedir(), ".pi", "agent", sub);
}

function httpJsonRequest(
  origin: string,
  reqPath: string,
  method: "GET" | "POST",
  bodyObj?: Record<string, unknown>,
  timeoutMs = 1500
): Promise<{ ok: boolean; status: number; data: any }> {
  return new Promise((resolve) => {
    try {
      const url = new URL(reqPath, origin);
      const payload = bodyObj ? JSON.stringify(bodyObj) : undefined;
      const req = http.request(
        {
          hostname: url.hostname,
          port: url.port || 80,
          path: url.pathname + url.search,
          method,
          timeout: timeoutMs,
          headers: payload
            ? { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) }
            : undefined,
        },
        (res) => {
          let buf = "";
          res.setEncoding("utf8");
          res.on("data", (chunk) => {
            buf += chunk;
          });
          res.on("end", () => {
            let parsed: any = null;
            try {
              parsed = buf ? JSON.parse(buf) : null;
            } catch {}
            const status = res.statusCode ?? 0;
            resolve({ ok: status >= 200 && status < 300, status, data: parsed });
          });
        }
      );
      req.on("error", () => resolve({ ok: false, status: 0, data: null }));
      req.on("timeout", () => {
        req.destroy();
        resolve({ ok: false, status: 0, data: null });
      });
      if (payload) req.write(payload);
      req.end();
    } catch {
      resolve({ ok: false, status: 0, data: null });
    }
  });
}

function readSavedMode(): PersistentMode {
  try {
    const saved = parseMode(fs.readFileSync(MODE_FILE, "utf8"));
    if (saved) return saved;
  } catch {}
  return "assist";
}

function saveMode(mode: PersistentMode): void {
  try {
    fs.writeFileSync(MODE_FILE, mode + "\n", "utf8");
  } catch {}
}

function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block: any) => (block && block.type === "text" && typeof block.text === "string" ? block.text : ""))
    .filter(Boolean)
    .join("\n");
}

function extractLastAssistantText(messages: readonly any[]): string {
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i];
    if (msg && msg.role === "assistant") {
      return extractText(msg.content);
    }
  }
  return "";
}

function estimateContextChars(messages: readonly any[]): number {
  let total = 0;
  for (const m of messages) {
    if (!m) continue;
    if (typeof m.content === "string") {
      total += m.content.length;
    } else if (Array.isArray(m.content)) {
      for (const b of m.content) {
        if (b?.type === "text" && typeof b.text === "string") total += b.text.length;
        else if (b?.type === "thinking" && typeof b.thinking === "string") total += b.thinking.length;
        else if (b?.type === "toolCall") total += JSON.stringify(b.arguments ?? {}).length + 40;
      }
    }
  }
  return total;
}

function writeOverflowLog(toolCallId: string, rawText: string): string | undefined {
  try {
    fs.mkdirSync(OVERFLOW_LOG_DIR, { recursive: true });
    const safeId = toolCallId.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64) || String(Date.now());
    const outPath = path.join(OVERFLOW_LOG_DIR, `${safeId}.log`);
    fs.writeFileSync(outPath, rawText, "utf8");
    return outPath;
  } catch {
    return undefined;
  }
}

export default function persistentThinkingExtension(pi: ExtensionAPI) {
  let mode: PersistentMode = "assist";
  // Default to pinned exact routing (Terminal-Bench showed exact beats turbo in wall time via fewer rounds).
  let gearPolicy: GearPolicy = "exact";
  let lastGear: RoutingGear | null = null;
  let backendEngine: BackendEngine = "other";
  let dynamicGearEnabled = false;
  let slotSaveEnabled = false;
  let backendOrigin = "http://127.0.0.1:8081";
  let currentSlotFile: string | null = null;
  let slotRestoredForKey: string | null = null;
  let slotSavedForKey: string | null = null;

  let ledger: TaskLedger = createEmptyLedger();
  const tracker = new LoopTracker();

  let currentUserPrompt = "";
  let continuationCount = 0;
  let autonomousPivotsUsed = 0;
  let hadExplicitAskUserStop = false;
  let finalHandoffRequested = false;
  let yoloAskPushbacks = 0;
  let explicitGoalPinned = false;
  let activeSessionCwd = process.cwd();

  const compactThreshold = Number(process.env.PI_PERSIST_COMPACT_TOKENS) || DEFAULT_COMPACT_THRESHOLD_TOKENS;

  pi.registerFlag("persist", {
    description: "Persistent thinking mode: assist (default) | yolo | off",
    type: "string",
  });
  pi.registerFlag("verify", {
    description: "External shell verification command required before persistent mode marks work done",
    type: "string",
  });
  pi.registerFlag("gear", {
    description: "Dynamic MoE routing gear policy (Avalon & Strata): exact (default) | auto | ssd-fast | fast | turbo",
    type: "string",
  });

  function formatStatusBadge(ctx: ExtensionContext): string {
    if (mode === "off") return "Persist:off";
    const usage = ctx.getContextUsage();
    const tokStr =
      usage && typeof usage.tokens === "number"
        ? ` · ${Math.round(usage.tokens / 1000)}K/${Math.round(compactThreshold / 1000)}K`
        : "";
    const progress =
      ledger.done.length || ledger.remaining.length
        ? ` · ${ledger.done.length}✓ ${ledger.remaining.length}→`
        : "";
    const gearTag = dynamicGearEnabled && lastGear ? ` · ${lastGear.label}(${lastGear.tailSkip})` : "";
    const statusTag = ledger.status === "blocked" ? " · BLOCKED" : ledger.status === "done" ? " · DONE" : "";
    return `Persist[${mode}]${gearTag}${progress}${statusTag}${tokStr}`;
  }

  async function probeBackend(ctx: ExtensionContext): Promise<void> {
    backendEngine = "other";
    dynamicGearEnabled = false;
    slotSaveEnabled = false;
    if (ctx.model?.provider !== "local-qwen4") return;
    backendOrigin = resolveAvalonOrigin(ctx);

    const gearProbe = await httpJsonRequest(backendOrigin, "/moe/gear", "GET", undefined, 1000);
    if (gearProbe.ok && gearProbe.data?.engine === "avalon") {
      backendEngine = "avalon";
      dynamicGearEnabled = true;
      slotSaveEnabled = Boolean(gearProbe.data?.slot_save_enabled);
      return;
    }
    if (gearProbe.ok && gearProbe.data?.engine === "strata") {
      backendEngine = "strata";
      dynamicGearEnabled = Boolean(gearProbe.data?.dynamic_gear);
      slotSaveEnabled = Boolean(gearProbe.data?.slot_save_enabled);
      return;
    }

    // Legacy Strata without /moe/gear exposes GET /slots.
    const slotsProbe = await httpJsonRequest(backendOrigin, "/slots", "GET", undefined, 1000);
    if (slotsProbe.ok) {
      backendEngine = "strata";
      slotSaveEnabled = true;
    }
  }

  async function maybeRestorePrefixSlot(ctx: ExtensionContext, slotFile: string): Promise<void> {
    if (!slotSaveEnabled || process.env.PI_AVALON_AUTO_SLOT === "0" || process.env.PI_AUTO_SLOT === "0") return;
    if (slotRestoredForKey === slotFile) return;
    const slotPath = path.join(slotSaveDirFor(backendEngine), slotFile);
    if (!fs.existsSync(slotPath)) return;
    const res = await httpJsonRequest(
      backendOrigin,
      "/slots/0?action=restore",
      "POST",
      { filename: slotFile },
      15_000
    );
    if (res.ok && res.data) {
      slotRestoredForKey = slotFile;
      slotSavedForKey = slotFile;
      const ms = Math.round(Number(res.data.timings?.restore_ms ?? res.data.t_ms ?? 0));
      const ntok = Number(res.data.n_restored ?? res.data.n_tokens ?? 0);
      ctx.ui.notify(`${backendEngine} warm prefix restored (${ntok} tokens in ${ms}ms)`, "info");
    }
  }

  function refreshStatus(ctx: ExtensionContext): void {
    ctx.ui.setStatus("persistent-thinking", formatStatusBadge(ctx));
  }

  function syncLedgerFilesFromTracker(): void {
    if (tracker.filesTouched.size > 0) {
      ledger = mergeCheckpoint(ledger, { filesTouched: Array.from(tracker.filesTouched) });
    }
  }

  function persistLedger(cwd: string): void {
    syncLedgerFilesFromTracker();
    if (ledger.goal || ledger.done.length || ledger.failed.length || ledger.remaining.length || ledger.verifierCommand) {
      saveLedger(cwd, ledger);
    }
  }

  // --------------------------------------------------------------------------
  // Model-Callable Tool 1: task_checkpoint
  // --------------------------------------------------------------------------
  pi.registerTool({
    name: "task_checkpoint",
    label: "Task Checkpoint",
    description:
      "Save or update the disk-backed task ledger (goal, verified done items, failed dead ends, remaining items, status) so progress survives context compaction with zero loss and tells persistent mode when work is verified done or blocked.",
    promptSnippet: "Record verified progress, failed dead ends, remaining steps, and done/blocked status on disk",
    parameters: Type.Object({
      goal: Type.Optional(Type.String({ description: "Concise statement of the user's goal" })),
      status: Type.Optional(
        Type.Union([Type.Literal("in_progress"), Type.Literal("done"), Type.Literal("blocked")], {
          description: "Current task status: in_progress, done (verified!), or blocked",
        })
      ),
      done: Type.Optional(Type.Array(Type.String(), { description: "Newly verified completed items" })),
      failed: Type.Optional(Type.Array(Type.String(), { description: "Approaches that failed (preserved across compactions so you never repeat them)" })),
      remaining: Type.Optional(Type.Array(Type.String(), { description: "Concrete items still remaining (empty array if done)" })),
      evidence: Type.Optional(Type.String({ description: "Exact test/command output or file path proving progress or completion" })),
      next_action: Type.Optional(Type.String({ description: "Immediate next step if in_progress" })),
      blocker: Type.Optional(Type.String({ description: "Exact blocker if status is blocked" })),
    }),
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      ledger = mergeCheckpoint(ledger, {
        goal: params.goal,
        status: params.status,
        done: params.done,
        failed: params.failed,
        remaining: params.remaining,
        evidence: params.evidence,
        nextAction: params.next_action,
        blocker: params.blocker,
      });
      persistLedger(ctx.cwd);
      refreshStatus(ctx);

      const { mdPath } = statePathsForCwd(ctx.cwd);
      return {
        content: [
          {
            type: "text",
            text: `Checkpoint saved (${ledger.status}): ${ledger.done.length} done, ${ledger.failed.length} failed recorded, ${ledger.remaining.length} remaining. Ledger: ${mdPath}`,
          },
        ],
        details: { status: ledger.status, done: ledger.done.length, remaining: ledger.remaining.length },
      };
    },
  });

  // --------------------------------------------------------------------------
  // Model-Callable Tool 2: ask_user
  // --------------------------------------------------------------------------
  pi.registerTool({
    name: "ask_user",
    label: "Ask User (Stuck / Decision)",
    description:
      "Call when genuinely stuck, blocked by missing credentials/sudo/info, or needing a user decision. Presents what you found/completed, what failed, what remains, and asks what to do next instead of looping.",
    promptSnippet: "Pause and ask the user what to do next with Found/Failed/Remaining summary when genuinely blocked",
    parameters: Type.Object({
      found: Type.Array(Type.String(), { description: "What you already found, installed, or completed" }),
      tried_and_failed: Type.Array(Type.String(), { description: "Approaches or fixes that failed" }),
      remaining: Type.Array(Type.String(), { description: "What is still remaining" }),
      blocker: Type.String({ description: "The exact blocker preventing autonomous completion" }),
      question: Type.String({ description: "One clear question for the user about what to do next" }),
      options: Type.Optional(Type.Array(Type.String(), { description: "2 to 4 concrete next-step choices" })),
    }),
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      const options = Array.isArray(params.options) ? params.options.filter((s) => s.trim()) : [];
      const needsHumanKeywords =
        /sudo|password|credential|token|api[\s_-]?key|login|sign[\s-]?in|permission|confirm|delete|prefer|choose|which option/i.test(
          `${params.blocker} ${params.question}`
        );

      // In YOLO mode, push back once if the model gives up before trying a single tool on a non-credential issue.
      if (mode === "yolo" && tracker.totalToolCalls === 0 && !needsHumanKeywords && yoloAskPushbacks < 1) {
        yoloAskPushbacks += 1;
        return {
          content: [
            {
              type: "text",
              text: "YOLO mode: You have not inspected the workspace or run any diagnostic commands yet. Investigate locally first and try to solve it before escalating to the user.",
            },
          ],
          details: { pushedBack: true },
        };
      }

      ledger = mergeCheckpoint(ledger, {
        status: "blocked",
        done: params.found,
        failed: params.tried_and_failed,
        remaining: params.remaining,
        blocker: params.blocker,
        question: params.question,
        options,
      });
      persistLedger(ctx.cwd);
      refreshStatus(ctx);

      // Interactive TUI assist mode: let user steer inline without breaking flow!
      if (mode === "assist" && ctx.hasUI) {
        const summaryNote = `Stuck: ${params.blocker} (${params.found.length} done, ${params.remaining.length} left)`;
        ctx.ui.notify(summaryNote, "warning");

        const CUSTOM_OPT = "Type custom guidance...";
        const STOP_OPT = "Stop here (pause & review full report)";
        const choices = [...options, CUSTOM_OPT, STOP_OPT];
        const picked = await ctx.ui.select(params.question, choices);

        let userReply: string | undefined;
        if (picked === CUSTOM_OPT) {
          userReply = await ctx.ui.input(params.question, "Tell the agent how to proceed...");
        } else if (picked && picked !== STOP_OPT) {
          userReply = picked;
        }

        if (userReply && userReply.trim()) {
          tracker.resetAfterPivot();
          hadExplicitAskUserStop = false;
          ledger = mergeCheckpoint(ledger, {
            status: "in_progress",
            blocker: null,
            question: null,
            options: [],
            nextAction: `Follow user guidance: ${userReply.trim()}`,
          });
          persistLedger(ctx.cwd);
          refreshStatus(ctx);
          return {
            content: [
              {
                type: "text",
                text: `User guidance received: "${userReply.trim()}". Proceed directly with this direction, verify the outcome, and call task_checkpoint(status="done") once complete.`,
              },
            ],
            details: { resolvedInline: true, userReply: userReply.trim() },
          };
        }
      }

      // YOLO / headless / print mode or user chose to pause: stop cleanly with structured handoff!
      hadExplicitAskUserStop = true;
      return {
        content: [
          {
            type: "text",
            text:
              "Blocked handoff saved to disk. Do NOT call any more tools. Reply immediately to the user with a clear summary covering: (1) what you found/completed, (2) what failed, (3) what is remaining, and (4) your question/options for what to do next.",
          },
        ],
        details: { pausedForUser: true },
      };
    },
  });

  // --------------------------------------------------------------------------
  // Lifecycle Hooks
  // --------------------------------------------------------------------------
  pi.on("session_start", async (_event, ctx) => {
    activeSessionCwd = ctx.cwd;
    const flagMode = parseMode(pi.getFlag("persist"));
    const envMode = parseMode(process.env.PI_PERSIST_MODE);
    mode = flagMode ?? envMode ?? readSavedMode();

    const flagGear = parseGearPolicy(pi.getFlag("gear"));
    const envGear = parseGearPolicy(process.env.PI_PERSIST_GEAR);
    gearPolicy = flagGear ?? envGear ?? "exact";
    lastGear = null;
    currentSlotFile = null;
    slotRestoredForKey = null;
    slotSavedForKey = null;

    ledger = createEmptyLedger("", ctx.cwd);
    const verifyFlag = String(pi.getFlag("verify") ?? process.env.PI_PERSIST_VERIFY ?? "").trim();
    if (verifyFlag) {
      ledger.verifierCommand = verifyFlag;
      explicitGoalPinned = true;
    }

    tracker.resetForNewRun();
    continuationCount = 0;
    autonomousPivotsUsed = 0;
    hadExplicitAskUserStop = false;
    finalHandoffRequested = false;
    yoloAskPushbacks = 0;

    await probeBackend(ctx);
    // Do NOT pre-hash ctx.getSystemPrompt() in session_start: before_agent_start computes the exact
    // canonical promptSig (sections + append + skills + tools), so restoring there guarantees 100% key match.
    currentSlotFile = null;
    refreshStatus(ctx);
  });

  pi.on("model_select", async (_event, ctx) => {
    slotRestoredForKey = null;
    slotSavedForKey = null;
    await probeBackend(ctx);
    currentSlotFile = null;
    refreshStatus(ctx);
  });

  // Per-request sampler-side reasoning budget (0 KV prefix wipe!) + optional Avalon MoE gear.
  pi.on("before_provider_request", (event, ctx) => {
    if (mode === "off" || ctx.model?.provider !== "local-qwen4") return;
    const body = event.payload as Record<string, unknown>;
    if (!body || typeof body !== "object") return;

    const patch: Record<string, unknown> = { ...body };
    if (backendEngine === "avalon" || backendEngine === "strata") {
      patch.reasoning_budget_tokens = selectReasoningBudget({
        engine: backendEngine,
        finalHandoffRequested,
        toolCallsInRun: tracker.totalToolCalls,
        lastToolFailed: tracker.lastToolFailed,
        consecutiveErrors: tracker.consecutiveErrors,
        autonomousPivotsUsed,
        continuationCount,
        hadCodeOrSystemChanges: tracker.hadCodeOrSystemChanges,
        verifiedAfterLastChange: tracker.verifiedAfterLastChange,
      });
    }

    if (dynamicGearEnabled) {
      const gear = selectRoutingGear({
        mode,
        policy: gearPolicy,
        lastToolFailed: tracker.lastToolFailed,
        consecutiveErrors: tracker.consecutiveErrors,
        autonomousPivotsUsed,
        hadCodeOrSystemChanges: tracker.hadCodeOrSystemChanges,
        verifiedAfterLastChange: tracker.verifiedAfterLastChange,
        continuationCount,
        engine: backendEngine,
        toolCallsInRun: tracker.totalToolCalls,
      });
      lastGear = gear;
      patch.moe_tail_skip = gear.tailSkip;
      if (backendEngine === "strata") {
        patch.moe_tail_skip_ssd = Boolean(gear.tailSkipSsd);
      }
    }

    refreshStatus(ctx);
    return patch;
  });

  // Save warm prefix slot keyed on exact hash(engine + model + systemPrompt + tools).
  // Automatically invalidates whenever skills, tools, or system prompt change.
  pi.on("agent_settled", async (event, ctx) => {
    if (event.aborted || !slotSaveEnabled || process.env.PI_AVALON_AUTO_SLOT === "0" || process.env.PI_AUTO_SLOT === "0") return;
    const slotFile = currentSlotFile ?? computePrefixSlotFilename(
      backendEngine,
      String(ctx.model?.id || "qwen4-35b-a3b"),
      ctx.getSystemPrompt() || "",
      pi.getActiveTools()
    );
    if (slotSavedForKey === slotFile) return;
    const slotPath = path.join(slotSaveDirFor(backendEngine), slotFile);
    if (fs.existsSync(slotPath)) {
      slotSavedForKey = slotFile;
      return;
    }
    const res = await httpJsonRequest(
      backendOrigin,
      "/slots/0?action=save",
      "POST",
      { filename: slotFile },
      15_000
    );
    if (res.ok) {
      slotSavedForKey = slotFile;
    }
  });

  pi.on("before_agent_start", async (event, ctx) => {
    activeSessionCwd = ctx.cwd;
    if (mode === "off") {
      delete event.systemPromptOptions.sections["persistent_thinking"];
      return;
    }

    // Static section keeps KV prompt-cache prefix hot across turns!
    event.systemPromptOptions.sections["persistent_thinking"] = PERSISTENT_SYSTEM_GUIDANCE;

    // Recompute hashed prefix slot key using actual system prompt options & tools so any
    // change to skills, guidance, or tool list invalidates stale slot files automatically.
    const promptSig = JSON.stringify({
      sections: event.systemPromptOptions.sections,
      append: event.systemPromptOptions.appendSystemPrompt,
      skills: (event.systemPromptOptions.skills ?? []).map((s: any) => s?.name ?? String(s)),
      tools: event.systemPromptOptions.selectedTools ?? pi.getActiveTools(),
    });
    const nextSlot = computePrefixSlotFilename(
      backendEngine,
      String(ctx.model?.id || "qwen4-35b-a3b"),
      promptSig,
      event.systemPromptOptions.selectedTools ?? pi.getActiveTools()
    );
    currentSlotFile = nextSlot;
    await maybeRestorePrefixSlot(ctx, nextSlot);

    if (event.messageType === "user") {
      currentUserPrompt = event.prompt;
      continuationCount = 0;
      autonomousPivotsUsed = 0;
      hadExplicitAskUserStop = false;
      finalHandoffRequested = false;
      yoloAskPushbacks = 0;
      tracker.resetForNewRun();

      // Resume seamlessly if previous turn in this session paused in "blocked" state or has a pinned goal/verifier.
      if (ledger.status === "blocked" || explicitGoalPinned) {
        ledger = mergeCheckpoint(ledger, {
          status: "in_progress",
          blocker: null,
          question: null,
          options: [],
          goal: ledger.goal || event.prompt.slice(0, 220),
        });
      } else {
        // Fresh user prompt after completed/idle task starts a clean ledger (never haunted by previous tasks).
        const keepVerifier = ledger.verifierCommand;
        ledger = createEmptyLedger(event.prompt.slice(0, 220), ctx.cwd);
        ledger.verifierCommand = keepVerifier;
      }
      persistLedger(ctx.cwd);
      refreshStatus(ctx);
    }
  });

  pi.on("turn_start", async () => {
    tracker.beginTurn();
  });

  pi.on("tool_call", async (event) => {
    if (mode === "off") return;

    // During final handoff generation or after ask_user paused the run, block other tools
    // WITHOUT terminate=true so the assistant still writes its visible final handoff message.
    if (finalHandoffRequested) {
      return {
        block: true,
        reason: "No tools allowed during final handoff. Reply directly to the user with the Found/Failed/Remaining summary and ask what to do next.",
      };
    }
    if (hadExplicitAskUserStop && event.toolName !== "task_checkpoint" && event.toolName !== "ask_user") {
      return {
        block: true,
        reason: "Task is paused waiting for user input. Do not run more tools—reply directly to the user with what you found, what failed, what remains, and what to do next.",
      };
    }

    // 1. Bash safety guard (auto-timeout, block foreground GUI/server hangs & interactive sudo/apt)
    if (isToolCallEventType("bash", event)) {
      const guard = evaluateBashGuard(event.input.command, event.input.timeout);
      if (guard.action === "block") {
        tracker.loopBlocksInRun += 1;
        return { block: true, reason: guard.reason };
      }
      if (guard.action === "patch" && guard.patchedTimeout !== undefined) {
        event.input.timeout = guard.patchedTimeout;
      }
    }

    // 2. Duplicate / failing loop detector & hard tool budget breaker
    const check = tracker.checkBeforeToolCall(event.toolName, event.input as Record<string, unknown>, mode);
    if (check.status === "block_loop") {
      return { block: true, reason: check.reason };
    }
    if (check.status === "budget_exhausted") {
      ledger = mergeCheckpoint(ledger, { status: "blocked", blocker: check.reason });
      persistLedger(activeSessionCwd);
      hadExplicitAskUserStop = true;
      return { block: true, reason: check.reason, terminate: true };
    }
  });

  pi.on("tool_result", async (event, ctx) => {
    const rawText = extractText(event.content);
    tracker.recordToolResult(event.toolName, event.input, rawText, event.isError);
    syncLedgerFilesFromTracker();

    if (mode === "off") return;

    // Head-preserving trim for `read` (400 lines / 16K chars, never chops middle of code).
    if (event.toolName === "read" && rawText.length > 0) {
      const startOffset = Number((event.input as any)?.offset) || 1;
      const preCheck = trimReadOutput(rawText, { startOffset });
      if (preCheck.trimmed) {
        const savedPath = writeOverflowLog(event.toolCallId, rawText);
        const trimmed = trimReadOutput(rawText, { startOffset, overflowPath: savedPath });
        const nonTextBlocks = event.content.filter((b: any) => b?.type !== "text");
        return {
          content: [{ type: "text", text: trimmed.text }, ...nonTextBlocks],
        };
      }
    }

    // Head+tail trim for oversized command/search logs to protect the 48K–64K recall sweet spot.
    if (TRIM_ELIGIBLE_TOOLS.has(event.toolName) && rawText.length > 0) {
      const preCheck = trimToolOutput(rawText);
      if (preCheck.trimmed) {
        const savedPath = writeOverflowLog(event.toolCallId, rawText);
        const trimmed = trimToolOutput(rawText, { overflowPath: savedPath });
        const nonTextBlocks = event.content.filter((b: any) => b?.type !== "text");
        return {
          content: [{ type: "text", text: trimmed.text }, ...nonTextBlocks],
        };
      }
    }
    refreshStatus(ctx);
  });

  pi.on("turn_end", async (event, ctx) => {
    tracker.endTurn();
    refreshStatus(ctx);

    if (mode === "off" || event.outcome !== "completed") return;

    // Zero-loss sweet-spot compaction at 48K active tokens!
    // Keeps the current turn's tool call & tool results intact via firstKeptEntryId = event.messageEntryId
    // while replacing everything older with the deterministic disk-ledger checkpoint (0ms, zero distortion).
    const usage = ctx.getContextUsage();
    const estChars = estimateContextChars(event.context.llmMessages);
    const { shouldCompact, currentTokens } = shouldTriggerCompaction(usage?.tokens, estChars, compactThreshold);

    if (shouldCompact && event.messageEntryId) {
      persistLedger(ctx.cwd);
      const summary = formatCompactionSummary(ledger, tracker.recentToolNotes, currentTokens);
      ledger.compactionCount += 1;
      persistLedger(ctx.cwd);
      ctx.ui.notify(
        `Persistent auto-compact #${ledger.compactionCount} at ~${Math.round(currentTokens / 1000)}K tokens (zero-loss ledger preserved)`,
        "info"
      );
      return {
        entries: [
          {
            type: "compaction",
            summary,
            firstKeptEntryId: event.messageEntryId,
            details: { source: "persistent-thinking", compactionNumber: ledger.compactionCount },
          },
        ],
      };
    }
  });

  pi.on("session_before_compact", async (event, ctx) => {
    if (mode === "off") return;
    if (!ledger.goal && !ledger.done.length && !ledger.failed.length && !ledger.remaining.length) return;
    // Use deterministic zero-loss ledger compaction whenever persistent state is active.
    const summary = formatCompactionSummary(ledger, tracker.recentToolNotes, event.preparation.tokensBefore);
    ledger.compactionCount += 1;
    persistLedger(ctx.cwd);
    return {
      compaction: {
        summary,
        firstKeptEntryId: event.preparation.firstKeptEntryId,
        tokensBefore: event.preparation.tokensBefore,
        details: { source: "persistent-thinking-manual" },
      },
    };
  });

  pi.on("agent_before_settle", async (event, ctx) => {
    if (mode === "off") return;

    const assistantText = extractLastAssistantText(event.context.contextMessages);

    // Run external verifier command if configured and work was performed
    let verifierResult: { passed: boolean; output: string } | null = null;
    if (
      event.outcome === "completed" &&
      ledger.verifierCommand &&
      !hadExplicitAskUserStop &&
      ledger.status !== "blocked" &&
      (tracker.totalToolCalls > 0 || ledger.status === "done")
    ) {
      try {
        const res = await pi.exec("bash", ["-lc", ledger.verifierCommand], { timeout: 60_000 });
        const combined = [res.stdout, res.stderr].filter(Boolean).join("\n").trim();
        const trimmedOut = trimToolOutput(combined, { maxLines: 40, maxChars: 2000 }).text;
        verifierResult = { passed: res.code === 0, output: trimmedOut || `exit code ${res.code}` };
        if (verifierResult.passed) {
          ledger = mergeCheckpoint(ledger, {
            evidence: `Verifier passed: \`${ledger.verifierCommand}\``,
          });
        } else {
          ledger = mergeCheckpoint(ledger, {
            failed: [`Verifier failed (${ledger.verifierCommand}): ${trimmedOut.slice(0, 140)}`],
          });
        }
      } catch (err: any) {
        verifierResult = { passed: false, output: String(err?.message || err) };
      }
    }

    const decision = decideSettlement({
      mode,
      outcome: event.outcome,
      hasUI: ctx.hasUI,
      userPrompt: currentUserPrompt,
      assistantText,
      ledger,
      toolCallsInRun: tracker.totalToolCalls,
      lastToolFailed: tracker.lastToolFailed,
      consecutiveErrors: tracker.consecutiveErrors,
      repeatedErrorCount: tracker.repeatedErrorCount,
      loopBlocksInRun: tracker.loopBlocksInRun,
      stalledTurns: tracker.stalledTurns,
      continuationCount,
      autonomousPivotsUsed,
      verifierResult,
      hadExplicitAskUserStop,
      hadCodeOrSystemChanges: tracker.hadCodeOrSystemChanges,
      verifiedAfterLastChange: tracker.verifiedAfterLastChange,
      recentErrors: tracker.recentErrors,
    });

    if (decision.action === "stop_passthrough") {
      refreshStatus(ctx);
      return;
    }

    if (decision.action === "stop_done") {
      if (tracker.totalToolCalls > 0 || explicitGoalPinned) {
        ledger = mergeCheckpoint(ledger, { status: "done" });
        explicitGoalPinned = false;
        persistLedger(ctx.cwd);
        ctx.ui.notify(`Persistent mode: ${decision.reason}`, "info");
      }
      refreshStatus(ctx);
      return;
    }

    if (decision.action === "stop_blocked") {
      ledger = mergeCheckpoint(ledger, { status: "blocked", blocker: ledger.blocker || decision.reason });
      persistLedger(ctx.cwd);
      refreshStatus(ctx);
      ctx.ui.notify(`Persistent mode paused (blocked): ${decision.reason}`, "warning");

      // If the assistant already wrote a clear final handoff response, settle directly so
      // lastMessage.role stays "assistant" (prints cleanly in both interactive TUI and `pi -p`).
      const hasVisibleAssistantHandoff =
        assistantText.trim().length >= 40 &&
        /found|completed|failed|blocked|remaining|next|permission|cannot|unable|sudo/i.test(assistantText);

      if (hasVisibleAssistantHandoff) {
        return { continue: false };
      }

      // If circuit breaker stopped mid-tool-loop with no assistant summary yet, allow ONE final
      // tool-free turn so the assistant writes the visible handoff cleanly (works in TUI & `pi -p`).
      if (!finalHandoffRequested) {
        finalHandoffRequested = true;
        hadExplicitAskUserStop = true;
        return {
          entries: [
            {
              type: "custom_message",
              customType: "persistent-handoff-request",
              content:
                `Do NOT call any tools. Reply directly to the user with a concise, clear handoff based on this exact state:\n\n${decision.handoffText}`,
              display: false,
              details: { reason: decision.reason },
            },
          ],
          continue: true,
        };
      }

      // Fallback guarantee: never loop past the single handoff turn.
      if (ctx.hasUI) {
        return {
          entries: [
            {
              type: "custom_message",
              customType: "persistent-blocked-handoff",
              content: decision.handoffText,
              display: true,
              details: { reason: decision.reason },
            },
          ],
          continue: false,
        };
      }
      return { continue: false };
    }

    // Continuations: work harder, verify, or autonomous strategy pivot!
    continuationCount += 1;
    const entries: SessionBoundaryDraft[] = [];

    if (decision.action === "continue_pivot") {
      autonomousPivotsUsed += 1;
      tracker.resetAfterPivot();
      if (decision.shouldCompact) {
        const usage = ctx.getContextUsage();
        const estChars = estimateContextChars(event.context.llmMessages);
        const tokensBefore = usage?.tokens ?? Math.ceil(estChars / 3.6);
        const summary = formatCompactionSummary(ledger, tracker.recentToolNotes, tokensBefore);
        ledger.compactionCount += 1;
        entries.push({
          type: "compaction",
          summary,
          firstKeptEntryId: null,
          details: { source: "persistent-pivot-compact", pivot: autonomousPivotsUsed },
        });
      }
      ctx.ui.notify(`Persistent pivot #${autonomousPivotsUsed}: changing strategy instead of looping`, "warning");
    }

    entries.push({
      type: "custom_message",
      customType: `persistent-${decision.action}`,
      content: decision.message,
      display: true,
      details: { continuationCount, action: decision.action },
    });

    persistLedger(ctx.cwd);
    refreshStatus(ctx);
    return { entries, continue: true };
  });

  // --------------------------------------------------------------------------
  // Slash Commands: /persist & /ledger
  // --------------------------------------------------------------------------
  pi.registerCommand("persist", {
    description: "Control Persistent Thinking mode: /persist [assist|yolo|off|status|goal <text>|verify <cmd>|resume|reset]",
    handler: async (args, ctx) => {
      const trimmed = (args || "").trim();
      const [sub, ...restParts] = trimmed.split(/\s+/);
      const subLower = (sub || "").toLowerCase();
      const rest = restParts.join(" ").trim();

      if (!trimmed) {
        const chosen = await ctx.ui.select(`Persistent Mode (current: ${mode})`, [
          "assist — Smart persistent loop (verifies work, stops when done, asks you inline when stuck)",
          "yolo — Deep autonomous loop (auto-pivots & 48K compacts; stops with structured handoff if truly blocked)",
          "off — Disable persistent continuations and guards",
          "status — Show current persistent status & ledger summary",
          "resume — Reload saved disk ledger for this folder",
          "reset — Clear saved task ledger for this folder",
        ]);
        if (!chosen) return;
        const pick = chosen.split(" ")[0];
        if (pick === "assist" || pick === "yolo" || pick === "off") {
          mode = pick;
          saveMode(mode);
          refreshStatus(ctx);
          ctx.ui.notify(`Persistent thinking mode set to: ${mode}`, "info");
          return;
        }
        if (pick === "status") {
          ctx.ui.notify(formatLedgerMarkdown(ledger), "info");
          return;
        }
        if (pick === "resume") {
          const saved = loadLedger(ctx.cwd);
          if (!saved) {
            ctx.ui.notify("No saved persistent ledger found for this directory.", "warning");
            return;
          }
          ledger = mergeCheckpoint(saved, { status: "in_progress", blocker: null });
          explicitGoalPinned = true;
          refreshStatus(ctx);
          ctx.ui.notify(`Resumed ledger: "${ledger.goal}" (${ledger.done.length} done, ${ledger.remaining.length} left)`, "info");
          return;
        }
        if (pick === "reset") {
          clearLedger(ctx.cwd);
          ledger = createEmptyLedger("", ctx.cwd);
          explicitGoalPinned = false;
          tracker.resetForNewRun();
          refreshStatus(ctx);
          ctx.ui.notify("Persistent task ledger cleared.", "info");
          return;
        }
        return;
      }

      const parsedMode = parseMode(subLower);
      if (parsedMode && !rest) {
        mode = parsedMode;
        saveMode(mode);
        refreshStatus(ctx);
        ctx.ui.notify(`Persistent thinking mode set to: ${mode}`, "info");
        return;
      }

      if (subLower === "status") {
        ctx.ui.notify(`Mode: ${mode}\n${formatLedgerMarkdown(ledger)}`, "info");
        return;
      }

      if (subLower === "goal") {
        if (!rest) {
          ctx.ui.notify("Usage: /persist goal <objective>", "warning");
          return;
        }
        ledger = mergeCheckpoint(createEmptyLedger(rest, ctx.cwd), {
          verifierCommand: ledger.verifierCommand,
          status: "in_progress",
        });
        explicitGoalPinned = true;
        saveLedger(ctx.cwd, ledger);
        refreshStatus(ctx);
        ctx.ui.notify(`Pinned persistent goal: ${rest}`, "info");
        return;
      }

      if (subLower === "verify") {
        if (!rest || rest === "off" || rest === "clear") {
          ledger.verifierCommand = null;
          persistLedger(ctx.cwd);
          ctx.ui.notify("Cleared external verifier command.", "info");
          return;
        }
        ledger.verifierCommand = rest;
        explicitGoalPinned = true;
        saveLedger(ctx.cwd, ledger);
        ctx.ui.notify(`External verifier set: \`${rest}\` (must exit 0 before stopping)`, "info");
        return;
      }

      if (subLower === "resume") {
        const saved = loadLedger(ctx.cwd);
        if (!saved) {
          ctx.ui.notify("No saved persistent ledger found for this directory.", "warning");
          return;
        }
        ledger = mergeCheckpoint(saved, { status: "in_progress", blocker: null });
        explicitGoalPinned = true;
        refreshStatus(ctx);
        ctx.ui.notify(`Resumed ledger: "${ledger.goal}" (${ledger.done.length} done, ${ledger.remaining.length} left)`, "info");
        return;
      }

      if (subLower === "reset") {
        clearLedger(ctx.cwd);
        ledger = createEmptyLedger("", ctx.cwd);
        explicitGoalPinned = false;
        tracker.resetForNewRun();
        refreshStatus(ctx);
        ctx.ui.notify("Persistent task ledger cleared.", "info");
        return;
      }

      if (subLower === "gear") {
        const parsed = parseGearPolicy(rest);
        if (!parsed) {
          ctx.ui.notify(`Current gear policy: ${gearPolicy}${lastGear ? ` (last: ${lastGear.label} tail_skip=${lastGear.tailSkip})` : ""}. Usage: /persist gear [auto|exact|ssd-fast|fast|turbo]`, "info");
          return;
        }
        gearPolicy = parsed;
        if (dynamicGearEnabled && parsed !== "auto") {
          const isStrata = backendEngine === "strata";
          const payload = isStrata
            ? { mode: parsed }
            : { tail_skip: parsed === "exact" ? 0 : parsed === "turbo" ? 6 : 7 };
          await httpJsonRequest(backendOrigin, "/moe/gear", "POST", payload, 1000);
        }
        refreshStatus(ctx);
        ctx.ui.notify(`Persistent routing gear set to: ${gearPolicy}`, "info");
        return;
      }

      if (subLower === "warmup") {
        if (!slotSaveEnabled) {
          ctx.ui.notify("Warm slot cache is not active on the current backend.", "warning");
          return;
        }
        const slotFile = currentSlotFile ?? computePrefixSlotFilename(
          backendEngine,
          String(ctx.model?.id || "qwen4-35b-a3b"),
          ctx.getSystemPrompt() || "",
          pi.getActiveTools()
        );
        const res = await httpJsonRequest(backendOrigin, "/slots/0?action=save", "POST", { filename: slotFile }, 15_000);
        if (res.ok) {
          slotSavedForKey = slotFile;
          ctx.ui.notify(`Saved ${backendEngine} warm prefix slot (${slotFile}) for instant startup.`, "info");
        } else {
          ctx.ui.notify("Could not save slot 0 right now (ensure at least one turn has completed).", "warning");
        }
        return;
      }

      ctx.ui.notify("Usage: /persist [assist|yolo|off|gear <auto|exact|ssd-fast|fast|turbo>|warmup|status|goal <text>|verify <cmd>|resume|reset]", "warning");
    },
  });

  pi.registerCommand("ledger", {
    description: "Show current disk-backed persistent task ledger and file path",
    handler: async (_args, ctx) => {
      const { mdPath } = statePathsForCwd(ctx.cwd);
      const current = ledger.goal || ledger.done.length ? ledger : (loadLedger(ctx.cwd) ?? ledger);
      ctx.ui.notify(`${formatLedgerMarkdown(current)}\nSaved at: ${mdPath}`, "info");
    },
  });
}
