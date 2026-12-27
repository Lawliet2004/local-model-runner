import test from "node:test";
import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { createJiti } from "/home/papan/.local/lib/node_modules/@earendil-works/pi-coding-agent/node_modules/jiti/lib/jiti.mjs";

const jiti = createJiti(import.meta.url, { interopDefault: true });
const {
  createEmptyLedger,
  mergeCheckpoint,
  formatLedgerMarkdown,
  formatCompactionSummary,
  formatBlockedHandoff,
  loadLedger,
  saveLedger,
  clearLedger,
} = await jiti.import("../pi-extensions/persistent-thinking/ledger.ts");

const {
  evaluateBashGuard,
  trimToolOutput,
  trimReadOutput,
  LoopTracker,
  shouldTriggerCompaction,
  decideSettlement,
  looksLikeUnfinishedWork,
  looksLikeActionableTask,
  selectRoutingGear,
  selectReasoningBudget,
} = await jiti.import("../pi-extensions/persistent-thinking/core.ts");

// ============================================================================
// 1. Bash Safety Guard Tests
// ============================================================================
test("bash guard injects default 90s timeout when missing and clamps >300s", () => {
  const r1 = evaluateBashGuard("pytest tests/");
  assert.equal(r1.action, "patch");
  assert.equal(r1.patchedTimeout, 90);

  const r2 = evaluateBashGuard("pytest tests/", 45);
  assert.equal(r2.action, "allow");

  const r3 = evaluateBashGuard("cmake --build build", 900);
  assert.equal(r3.action, "patch");
  assert.equal(r3.patchedTimeout, 300);
});

test("bash guard blocks foreground GUI launches and hanging servers, allows detached or version checks", () => {
  const blockedGui = evaluateBashGuard("antigravity");
  assert.equal(blockedGui.action, "block");
  assert.match(blockedGui.reason, /foreground|hang|detach/i);

  const blockedServer = evaluateBashGuard("python3 -m http.server 8000");
  assert.equal(blockedServer.action, "block");

  const blockedTail = evaluateBashGuard("tail -f /tmp/app.log");
  assert.equal(blockedTail.action, "block");

  // Non-blocking inspection of GUI binary must be allowed
  const okVersion = evaluateBashGuard("antigravity --version", 15);
  assert.equal(okVersion.action, "allow");

  const okWhich = evaluateBashGuard("which antigravity", 10);
  assert.equal(okWhich.action, "allow");

  // Properly detached background launch must be allowed
  const okDetached = evaluateBashGuard("nohup antigravity </dev/null >/tmp/ag.log 2>&1 &", 10);
  assert.equal(okDetached.action, "allow");

  // Explicitly bounded with timeout command must be allowed
  const okTimeoutCmd = evaluateBashGuard("timeout 5 antigravity --status", 15);
  assert.equal(okTimeoutCmd.action, "allow");

  // Chained commands with foreground GUI or piped bare sudo must also be blocked
  assert.equal(evaluateBashGuard("cd /tmp && antigravity").action, "block");
  assert.equal(evaluateBashGuard("echo test | sudo tee /etc/foo").action, "block");
});

test("bash guard blocks interactive sudo and apt install without -y", () => {
  const blockedSudo = evaluateBashGuard("sudo apt update");
  assert.equal(blockedSudo.action, "block");
  assert.match(blockedSudo.reason, /sudo -n|interactive|ask_user/i);

  const blockedApt = evaluateBashGuard("sudo -n apt install curl");
  assert.equal(blockedApt.action, "block");
  assert.match(blockedApt.reason, /-y/i);

  const okNonInteractive = evaluateBashGuard("sudo -n apt-get install -y curl", 60);
  assert.equal(okNonInteractive.action, "allow");
});

// ============================================================================
// 2. Smart Log Trimmer Tests
// ============================================================================
test("trimToolOutput preserves short output and trims massive logs keeping head + tail + path", () => {
  const shortText = "line 1\nline 2\nPASS";
  const rShort = trimToolOutput(shortText);
  assert.equal(rShort.trimmed, false);
  assert.equal(rShort.text, shortText);

  const lines = Array.from({ length: 240 }, (_, i) => `log line ${i + 1}: payload data here`);
  const rLong = trimToolOutput(lines.join("\n"), {
    maxLines: 90,
    maxChars: 5000,
    overflowPath: "/tmp/full-output.log",
  });
  assert.equal(rLong.trimmed, true);
  assert.match(rLong.text, /log line 1:/);
  assert.match(rLong.text, /log line 240:/);
  assert.match(rLong.text, /\/tmp\/full-output\.log/);
  assert.ok(rLong.text.length < lines.join("\n").length);
});

// ============================================================================
// 3. Zero-Loss Disk Ledger & Compaction Summary Tests
// ============================================================================
test("ledger merges checkpoints without losing failed dead ends and persists outside repo", () => {
  const tmpStateDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-persist-test-"));
  const fakeCwd = "/tmp/fake-project-dir";
  try {
    let ledger = createEmptyLedger("Install and verify Antigravity IDE");
    ledger = mergeCheckpoint(ledger, {
      status: "in_progress",
      done: ["Downloaded .deb installer"],
      failed: ["Running `antigravity` directly hung stdout"],
      remaining: ["Verify binary version", "Check desktop entry"],
      evidence: "sha256 verified",
      nextAction: "Run antigravity --version",
    });
    // Second checkpoint completes one item and adds a second failed attempt; old failed must survive!
    ledger = mergeCheckpoint(ledger, {
      status: "in_progress",
      done: ["Verify binary version"],
      failed: ["GPU sandbox flag failed on headless check"],
      remaining: ["Check desktop entry"],
      evidence: "antigravity 1.2.3",
    });

    assert.deepEqual(ledger.done, ["Downloaded .deb installer", "Verify binary version"]);
    assert.deepEqual(ledger.failed, [
      "Running `antigravity` directly hung stdout",
      "GPU sandbox flag failed on headless check",
    ]);
    assert.deepEqual(ledger.remaining, ["Check desktop entry"]);

    saveLedger(fakeCwd, ledger, tmpStateDir);
    const reloaded = loadLedger(fakeCwd, tmpStateDir);
    assert.ok(reloaded);
    assert.equal(reloaded.goal, "Install and verify Antigravity IDE");
    assert.equal(reloaded.failed.length, 2);

    const md = formatLedgerMarkdown(reloaded);
    assert.match(md, /Install and verify Antigravity IDE/);
    assert.match(md, /GPU sandbox flag failed/);

    const compactSummary = formatCompactionSummary(reloaded, ["bash: antigravity --version -> 1.2.3"], 50200);
    assert.match(compactSummary, /DO NOT REPEAT/);
    assert.match(compactSummary, /Downloaded \.deb installer/);
    assert.match(compactSummary, /Check desktop entry/);

    clearLedger(fakeCwd, tmpStateDir);
    assert.equal(loadLedger(fakeCwd, tmpStateDir), null);
  } finally {
    fs.rmSync(tmpStateDir, { recursive: true, force: true });
  }
});

// ============================================================================
// 4. Loop & Duplicate Call Detector Tests
// ============================================================================
test("LoopTracker blocks repeated identical failing commands and detects consecutive error stalls", () => {
  const tracker = new LoopTracker();

  assert.equal(tracker.checkBeforeToolCall("bash", { command: "npm test" }, "assist").status, "ok");
  tracker.recordToolResult("bash", { command: "npm test" }, "Error: ENOENT package.json", true);

  // Immediately repeating the exact same failing bash call must be blocked!
  const dup = tracker.checkBeforeToolCall("bash", { command: "npm test" }, "assist");
  assert.equal(dup.status, "block_loop");
  assert.match(dup.reason, /repeat|loop|failed/i);

  // Different command is allowed
  assert.equal(tracker.checkBeforeToolCall("bash", { command: "ls -la" }, "assist").status, "ok");
  tracker.recordToolResult("bash", { command: "ls -la" }, "src/\nREADME.md", false);
  assert.equal(tracker.consecutiveErrors, 0);
});

test("LoopTracker detects repeated identical read-only loops", () => {
  const tracker = new LoopTracker();
  for (let i = 0; i < 3; i++) {
    assert.equal(tracker.checkBeforeToolCall("read", { path: "src/app.ts" }, "assist").status, "ok");
    tracker.recordToolResult("read", { path: "src/app.ts" }, "const x = 1;", false);
  }
  const fourth = tracker.checkBeforeToolCall("read", { path: "src/app.ts" }, "assist");
  assert.equal(fourth.status, "block_loop");
});

test("LoopTracker ignores meta-tools so task_checkpoint spam cannot reset consecutive errors", () => {
  const tracker = new LoopTracker();
  tracker.recordToolResult("bash", { command: "false" }, "exit 1", true);
  assert.equal(tracker.consecutiveErrors, 1);
  assert.equal(tracker.totalToolCalls, 1);
  tracker.recordToolResult("task_checkpoint", { status: "in_progress" }, "saved", false);
  assert.equal(tracker.consecutiveErrors, 1);
  assert.equal(tracker.totalToolCalls, 1);
});

// ============================================================================
// 5. Sweet-Spot 48K Compaction Trigger Tests
// ============================================================================
test("shouldTriggerCompaction triggers at 48K sweet spot to avoid 75K-96K q4_0 KV recall cliff", () => {
  assert.equal(shouldTriggerCompaction(32000, 0).shouldCompact, false);
  assert.equal(shouldTriggerCompaction(48000, 0).shouldCompact, true);
  assert.equal(shouldTriggerCompaction(null, 200000).shouldCompact, true); // ~55K estimated
  assert.equal(shouldTriggerCompaction(null, 40000).shouldCompact, false);
});

// ============================================================================
// 6. Settlement State Machine Tests (Done vs Work Harder vs Stuck Handoff)
// ============================================================================
test("settlement passes through simple Q&A without annoying nudges", () => {
  const decision = decideSettlement({
    mode: "assist",
    outcome: "completed",
    hasUI: true,
    userPrompt: "What does KV cache mean?",
    assistantText: "KV cache stores past attention keys and values so decode does not recompute them.",
    ledger: createEmptyLedger(),
    toolCallsInRun: 0,
    lastToolFailed: false,
    consecutiveErrors: 0,
    repeatedErrorCount: 0,
    loopBlocksInRun: 0,
    stalledTurns: 0,
    continuationCount: 0,
    autonomousPivotsUsed: 0,
    verifierResult: null,
    hadExplicitAskUserStop: false,
    hadCodeOrSystemChanges: false,
    verifiedAfterLastChange: false,
    recentErrors: [],
  });
  assert.equal(decision.action, "stop_passthrough");
});

test("settlement forces verification when files were edited without running a check", () => {
  const decision = decideSettlement({
    mode: "assist",
    outcome: "completed",
    hasUI: true,
    userPrompt: "Fix the bug in calc.py",
    assistantText: "I updated calc.py to fix the off-by-one error.",
    ledger: createEmptyLedger("Fix calc.py"),
    toolCallsInRun: 2,
    lastToolFailed: false,
    consecutiveErrors: 0,
    repeatedErrorCount: 0,
    loopBlocksInRun: 0,
    stalledTurns: 0,
    continuationCount: 0,
    autonomousPivotsUsed: 0,
    verifierResult: null,
    hadExplicitAskUserStop: false,
    hadCodeOrSystemChanges: true,
    verifiedAfterLastChange: false,
    recentErrors: [],
  });
  assert.equal(decision.action, "continue_verify");
  assert.match(decision.message, /verify/i);
});

test("settlement stops cleanly immediately when work is verified done", () => {
  const ledger = mergeCheckpoint(createEmptyLedger("Fix calc.py"), {
    status: "done",
    done: ["Fixed off-by-one in calc.py", "pytest passed (4/4)"],
    remaining: [],
    evidence: "4 passed in 0.12s",
  });
  const decision = decideSettlement({
    mode: "assist",
    outcome: "completed",
    hasUI: true,
    userPrompt: "Fix the bug in calc.py",
    assistantText: "Fixed calc.py and verified with pytest (4/4 passed).",
    ledger,
    toolCallsInRun: 3,
    lastToolFailed: false,
    consecutiveErrors: 0,
    repeatedErrorCount: 0,
    loopBlocksInRun: 0,
    stalledTurns: 0,
    continuationCount: 0,
    autonomousPivotsUsed: 0,
    verifierResult: { passed: true, output: "4 passed" },
    hadExplicitAskUserStop: false,
    hadCodeOrSystemChanges: true,
    verifiedAfterLastChange: true,
    recentErrors: [],
  });
  assert.equal(decision.action, "stop_done");
});

test("settlement pushes harder when external verifier fails", () => {
  const decision = decideSettlement({
    mode: "yolo",
    outcome: "completed",
    hasUI: false,
    userPrompt: "Fix calc.py",
    assistantText: "All done!",
    ledger: mergeCheckpoint(createEmptyLedger("Fix calc.py"), { status: "done", done: ["Edited calc.py"] }),
    toolCallsInRun: 2,
    lastToolFailed: false,
    consecutiveErrors: 0,
    repeatedErrorCount: 0,
    loopBlocksInRun: 0,
    stalledTurns: 0,
    continuationCount: 0,
    autonomousPivotsUsed: 0,
    verifierResult: { passed: false, output: "AssertionError: expected 5 got 4" },
    hadExplicitAskUserStop: false,
    hadCodeOrSystemChanges: true,
    verifiedAfterLastChange: true,
    recentErrors: [],
  });
  assert.equal(decision.action, "continue_verify");
  assert.match(decision.message, /AssertionError: expected 5 got 4/);
});

test("YOLO mode tries autonomous strategy pivots first, then stops with structured handoff when truly stuck", () => {
  const ledger = mergeCheckpoint(createEmptyLedger("Fix Antigravity IDE launch crash"), {
    status: "in_progress",
    done: ["Installed Antigravity IDE to /usr/bin/antigravity"],
    failed: ["Direct launch segfaulted with libvulkan missing"],
    remaining: ["Resolve libvulkan crash"],
  });

  // First time stuck in YOLO -> autonomous strategy pivot (tries harder!)
  const pivot1 = decideSettlement({
    mode: "yolo",
    outcome: "completed",
    hasUI: false,
    userPrompt: "Install and fix Antigravity IDE",
    assistantText: "Still seeing the same error.",
    ledger,
    toolCallsInRun: 8,
    lastToolFailed: true,
    consecutiveErrors: 4,
    repeatedErrorCount: 3,
    loopBlocksInRun: 2,
    stalledTurns: 3,
    continuationCount: 2,
    autonomousPivotsUsed: 0,
    verifierResult: null,
    hadExplicitAskUserStop: false,
    hadCodeOrSystemChanges: false,
    verifiedAfterLastChange: false,
    recentErrors: ["error while loading shared libraries: libvulkan.so.1"],
  });
  assert.equal(pivot1.action, "continue_pivot");
  assert.equal(pivot1.shouldCompact, false);

  // Second pivot triggers clean compaction
  const pivot2 = decideSettlement({
    mode: "yolo",
    outcome: "completed",
    hasUI: false,
    userPrompt: "Install and fix Antigravity IDE",
    assistantText: "Still stuck.",
    ledger,
    toolCallsInRun: 14,
    lastToolFailed: true,
    consecutiveErrors: 4,
    repeatedErrorCount: 3,
    loopBlocksInRun: 3,
    stalledTurns: 4,
    continuationCount: 5,
    autonomousPivotsUsed: 1,
    verifierResult: null,
    hadExplicitAskUserStop: false,
    hadCodeOrSystemChanges: false,
    verifiedAfterLastChange: false,
    recentErrors: ["error while loading shared libraries: libvulkan.so.1"],
  });
  assert.equal(pivot2.action, "continue_pivot");
  assert.equal(pivot2.shouldCompact, true);

  // After pivots exhausted -> MUST STOP honestly and ask user what to do next!
  const blocked = decideSettlement({
    mode: "yolo",
    outcome: "completed",
    hasUI: false,
    userPrompt: "Install and fix Antigravity IDE",
    assistantText: "Cannot resolve libvulkan without sudo.",
    ledger,
    toolCallsInRun: 20,
    lastToolFailed: true,
    consecutiveErrors: 4,
    repeatedErrorCount: 3,
    loopBlocksInRun: 3,
    stalledTurns: 4,
    continuationCount: 7,
    autonomousPivotsUsed: 2,
    verifierResult: null,
    hadExplicitAskUserStop: false,
    hadCodeOrSystemChanges: false,
    verifiedAfterLastChange: false,
    recentErrors: ["error while loading shared libraries: libvulkan.so.1"],
  });
  assert.equal(blocked.action, "stop_blocked");
  assert.match(blocked.handoffText, /Installed Antigravity IDE/);
  assert.match(blocked.handoffText, /Resolve libvulkan crash/);
  assert.match(blocked.handoffText, /what.*next|how.*proceed/i);
});

test("looksLikeUnfinishedWork and looksLikeActionableTask classify correctly", () => {
  assert.equal(looksLikeUnfinishedWork("Now let me inspect the config file."), true);
  assert.equal(looksLikeUnfinishedWork("Next I will run the test suite to check:"), true);
  assert.equal(looksLikeUnfinishedWork("I fixed the bug in app.ts and all 12 tests pass."), false);
  assert.equal(looksLikeActionableTask("Download and install Antigravity IDE"), true);
  assert.equal(looksLikeActionableTask("What is the capital of France?"), false);
});

test("formatBlockedHandoff produces clear Found / Failed / Remaining / Next Question sections", () => {
  const ledger = mergeCheckpoint(createEmptyLedger("Install Antigravity"), {
    status: "blocked",
    done: ["Downloaded package"],
    failed: ["dpkg failed: missing dependency libfoo"],
    remaining: ["Install libfoo and finish setup"],
    blocker: "sudo password required to install libfoo",
    question: "Should I skip libfoo or wait while you run sudo apt install libfoo?",
    options: ["Run sudo apt install libfoo yourself, then reply continue", "Use portable tarball instead"],
  });
  const text = formatBlockedHandoff(ledger, "Blocked on sudo", []);
  assert.match(text, /What I found & completed/i);
  assert.match(text, /Downloaded package/);
  assert.match(text, /What failed/i);
  assert.match(text, /missing dependency libfoo/);
  assert.match(text, /What is remaining/i);
  assert.match(text, /What to do next/i);
  assert.match(text, /portable tarball/);
});

// ============================================================================
// 7. Dynamic MoE Gear Shifting Tests
// ============================================================================
test("selectRoutingGear shifts dynamically between FAST/TURBO/SSD-FAST exploration and EXACT verification/recovery", () => {
  // Clean assist exploration -> FAST (tail_skip=7, KL 0.0126) on Avalon
  const gExplore = selectRoutingGear({
    mode: "assist",
    policy: "auto",
    lastToolFailed: false,
    consecutiveErrors: 0,
    autonomousPivotsUsed: 0,
    hadCodeOrSystemChanges: false,
    verifiedAfterLastChange: false,
    continuationCount: 0,
    engine: "avalon",
  });
  assert.equal(gExplore.tailSkip, 7);
  assert.equal(gExplore.label, "FAST");

  // Clean exploration on Strata -> SSD-FAST (tail_skip=3, ssd=true)
  const gStrata = selectRoutingGear({
    mode: "yolo",
    policy: "auto",
    lastToolFailed: false,
    consecutiveErrors: 0,
    autonomousPivotsUsed: 0,
    hadCodeOrSystemChanges: false,
    verifiedAfterLastChange: false,
    continuationCount: 0,
    engine: "strata",
  });
  assert.equal(gStrata.tailSkip, 3);
  assert.equal(gStrata.tailSkipSsd, true);
  assert.equal(gStrata.label, "SSD-FAST");

  // The planning turn, before any tool call -> EXACT
  const gPlan = selectRoutingGear({
    mode: "yolo",
    policy: "auto",
    lastToolFailed: false,
    consecutiveErrors: 0,
    autonomousPivotsUsed: 0,
    hadCodeOrSystemChanges: false,
    verifiedAfterLastChange: false,
    continuationCount: 0,
    engine: "strata",
    toolCallsInRun: 0,
  });
  assert.equal(gPlan.tailSkip, 0);
  assert.equal(gPlan.label, "EXACT");

  // Clean YOLO exploration -> TURBO (tail_skip=6, max speed) on Avalon
  const gYolo = selectRoutingGear({
    mode: "yolo",
    policy: "auto",
    lastToolFailed: false,
    consecutiveErrors: 0,
    autonomousPivotsUsed: 0,
    hadCodeOrSystemChanges: false,
    verifiedAfterLastChange: false,
    continuationCount: 0,
    engine: "avalon",
  });
  assert.equal(gYolo.tailSkip, 6);
  assert.equal(gYolo.label, "TURBO");

  // After a tool error -> EXACT (tail_skip=0, 100% lossless)
  const gError = selectRoutingGear({
    mode: "yolo",
    policy: "auto",
    lastToolFailed: true,
    consecutiveErrors: 1,
    autonomousPivotsUsed: 0,
    hadCodeOrSystemChanges: false,
    verifiedAfterLastChange: false,
    continuationCount: 0,
    engine: "strata",
  });
  assert.equal(gError.tailSkip, 0);
  assert.equal(gError.label, "EXACT");

  // After editing code before verification -> EXACT (tail_skip=0)
  const gVerify = selectRoutingGear({
    mode: "yolo",
    policy: "auto",
    lastToolFailed: false,
    consecutiveErrors: 0,
    autonomousPivotsUsed: 0,
    hadCodeOrSystemChanges: true,
    verifiedAfterLastChange: false,
    continuationCount: 0,
    engine: "strata",
  });
  assert.equal(gVerify.tailSkip, 0);
  assert.equal(gVerify.label, "EXACT");

  // Explicit pinned policy overrides auto
  assert.equal(
    selectRoutingGear({
      mode: "assist",
      policy: "exact",
      lastToolFailed: false,
      consecutiveErrors: 0,
      autonomousPivotsUsed: 0,
      hadCodeOrSystemChanges: false,
      verifiedAfterLastChange: false,
      continuationCount: 0,
    }).tailSkip,
    0
  );
  assert.equal(
    selectRoutingGear({
      mode: "assist",
      policy: "ssd-fast",
      lastToolFailed: true,
      consecutiveErrors: 2,
      autonomousPivotsUsed: 0,
      hadCodeOrSystemChanges: true,
      verifiedAfterLastChange: false,
      continuationCount: 0,
      engine: "strata",
    }).tailSkipSsd,
    true
  );
});

// ============================================================================
// 8. Head-Preserving Read Trimmer & Phase-Aware Engine Reasoning Budgets
// ============================================================================
test("trimReadOutput preserves head up to 400 lines / 16K chars and gives exact next offset", () => {
  const lines = Array.from({ length: 500 }, (_, i) => `const x_${i + 1} = ${i + 1};`);
  const res = trimReadOutput(lines.join("\n"), { startOffset: 101, overflowPath: "/tmp/src.log" });
  assert.equal(res.trimmed, true);
  assert.match(res.text, /const x_1 = 1;/);
  assert.match(res.text, /const x_400 = 400;/);
  assert.doesNotMatch(res.text, /const x_500 = 500;/);
  assert.match(res.text, /offset=501/);
  assert.match(res.text, /\/tmp\/src\.log/);
});

test("selectReasoningBudget is phase- and engine-aware: 512 inspect, 1536 synthesis, 768 post-edit, 2048 recovery, 1/0 handoff", () => {
  // Final handoff or post-verification summary
  assert.equal(
    selectReasoningBudget({
      engine: "strata",
      finalHandoffRequested: true,
      toolCallsInRun: 3,
      lastToolFailed: false,
      consecutiveErrors: 0,
      autonomousPivotsUsed: 0,
      continuationCount: 0,
    }),
    1
  );
  assert.equal(
    selectReasoningBudget({
      engine: "avalon",
      finalHandoffRequested: true,
      toolCallsInRun: 3,
      lastToolFailed: false,
      consecutiveErrors: 0,
      autonomousPivotsUsed: 0,
      continuationCount: 0,
    }),
    0
  );
  assert.equal(
    selectReasoningBudget({
      engine: "strata",
      finalHandoffRequested: false,
      toolCallsInRun: 3,
      lastToolFailed: false,
      consecutiveErrors: 0,
      autonomousPivotsUsed: 0,
      continuationCount: 0,
      hadCodeOrSystemChanges: true,
      verifiedAfterLastChange: true,
    }),
    1
  );
  // Turn 1 initial discovery -> 512
  assert.equal(
    selectReasoningBudget({
      engine: "strata",
      finalHandoffRequested: false,
      toolCallsInRun: 0,
      lastToolFailed: false,
      consecutiveErrors: 0,
      autonomousPivotsUsed: 0,
      continuationCount: 0,
    }),
    512
  );
  // Post-read design / edit synthesis -> 1536
  assert.equal(
    selectReasoningBudget({
      engine: "strata",
      finalHandoffRequested: false,
      toolCallsInRun: 2,
      lastToolFailed: false,
      consecutiveErrors: 0,
      autonomousPivotsUsed: 0,
      continuationCount: 0,
      hadCodeOrSystemChanges: false,
    }),
    1536
  );
  // Post-edit routine turn (not yet verified) -> 768
  assert.equal(
    selectReasoningBudget({
      engine: "strata",
      finalHandoffRequested: false,
      toolCallsInRun: 3,
      lastToolFailed: false,
      consecutiveErrors: 0,
      autonomousPivotsUsed: 0,
      continuationCount: 0,
      hadCodeOrSystemChanges: true,
      verifiedAfterLastChange: false,
    }),
    768
  );
  // Error recovery -> 2048
  assert.equal(
    selectReasoningBudget({
      engine: "strata",
      finalHandoffRequested: false,
      toolCallsInRun: 2,
      lastToolFailed: true,
      consecutiveErrors: 1,
      autonomousPivotsUsed: 0,
      continuationCount: 0,
    }),
    2048
  );
});
