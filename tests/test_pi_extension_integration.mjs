import test from "node:test";
import assert from "node:assert/strict";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as http from "node:http";
import * as os from "node:os";
import * as path from "node:path";

const PI_DIST = "/home/papan/.local/lib/node_modules/@earendil-works/pi-coding-agent/dist";
const { discoverAndLoadExtensions } = await import(`${PI_DIST}/core/extensions/loader.js`);
const { ExtensionRunner } = await import(`${PI_DIST}/core/extensions/runner.js`);
const { SessionManager } = await import(`${PI_DIST}/core/session-manager.js`);

function createHarness(loaded, cwd, opts = {}) {
  const notifications = [];
  const statuses = new Map();
  const selectQueue = [...(opts.selectReplies ?? [])];
  const inputQueue = [...(opts.inputReplies ?? [])];
  let mockTokens = opts.initialTokens ?? 4000;

  const sessionManager = SessionManager.inMemory(cwd);
  const runner = new ExtensionRunner(loaded.extensions, loaded.runtime, cwd, sessionManager, {});
  const errors = [];
  runner.onError((e) => errors.push(e));

  runner.bindCore(
    {
      sendMessage: () => {},
      sendUserMessage: () => {},
      appendEntry: () => {},
      appendUsage: () => {},
      setSessionName: () => {},
      getSessionName: () => undefined,
      setLabel: () => {},
      getActiveTools: () => ["bash", "read", "edit", "write", "task_checkpoint", "ask_user"],
      getAllTools: () => [],
      getSettings: () => ({}),
      setActiveTools: () => {},
      refreshTools: () => {},
      getCommands: () => [],
      setModel: async () => true,
      getThinkingLevel: () => "off",
      setThinkingLevel: () => {},
    },
    {
      getModel: () => ({ id: "qwen4-35b-a3b", provider: "local-qwen4", contextWindow: 131072 }),
      getScopedModels: () => [],
      isIdle: () => true,
      isProjectTrusted: () => true,
      getSignal: () => undefined,
      abort: () => {},
      hasPendingMessages: () => false,
      shutdown: () => {},
      getContextUsage: () => ({
        tokens: mockTokens,
        contextWindow: 131072,
        percent: (mockTokens / 131072) * 100,
      }),
      compact: () => {},
      getSystemPrompt: () => "",
    }
  );

  runner.setUIContext(
    {
      select: async (_title, options) => {
        if (selectQueue.length) return selectQueue.shift();
        return options[options.length - 1];
      },
      confirm: async () => true,
      input: async () => (inputQueue.length ? inputQueue.shift() : undefined),
      notify: (msg, type) => notifications.push({ msg, type }),
      onTerminalInput: () => () => {},
      setStatus: (key, text) => statuses.set(key, text),
      setWorkingMessage: () => {},
      setWorkingVisible: () => {},
      setWorkingIndicator: () => {},
      setHiddenThinkingLabel: () => {},
      setWidget: () => {},
      setFooter: () => {},
      setHeader: () => {},
      setTitle: () => {},
      custom: async () => undefined,
      pasteToEditor: () => {},
      setEditorText: () => {},
      getEditorText: () => "",
      editor: async () => undefined,
      addAutocompleteProvider: () => {},
      setEditorComponent: () => {},
      getEditorComponent: () => undefined,
      theme: {},
      getAllThemes: () => [],
      getTheme: () => undefined,
      setTheme: () => ({ success: true }),
      getToolsExpanded: () => false,
      setToolsExpanded: () => {},
    },
    opts.hasUI ?? true,
    opts.mode ?? "tui"
  );

  return {
    runner,
    sessionManager,
    notifications,
    statuses,
    errors,
    setTokens: (t) => {
      mockTokens = t;
    },
  };
}

test("Pi discovers and loads both qwen4-control and persistent-thinking with zero errors", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-load-"));
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-state-"));
  process.env.PI_PERSISTENT_STATE_DIR = stateDir;
  try {
    const loaded = await discoverAndLoadExtensions([], tmpDir);
    assert.deepEqual(loaded.errors, [], `Extension load errors: ${JSON.stringify(loaded.errors)}`);
    const paths = loaded.extensions.map((e) => e.resolvedPath);
    assert.ok(
      paths.some((p) => p.includes("persistent-thinking")),
      `Expected persistent-thinking in loaded extensions: ${paths.join(", ")}`
    );

    const ext = loaded.extensions.find((e) => e.resolvedPath.includes("persistent-thinking"));
    assert.ok(ext.tools.has("task_checkpoint"), "task_checkpoint tool registered");
    assert.ok(ext.tools.has("ask_user"), "ask_user tool registered");
    assert.ok(ext.commands.has("persist"), "/persist command registered");
    assert.ok(ext.commands.has("ledger"), "/ledger command registered");
  } finally {
    delete process.env.PI_PERSISTENT_STATE_DIR;
    fs.rmSync(tmpDir, { recursive: true, force: true });
    fs.rmSync(stateDir, { recursive: true, force: true });
  }
});

test("End-to-end Pi runner flow: bash guard, log trim, 48K compaction, verify push, and clean done stop", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-flow-"));
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-state-"));
  process.env.PI_PERSISTENT_STATE_DIR = stateDir;
  process.env.PI_PERSIST_MODE = "assist";
  try {
    const loaded = await discoverAndLoadExtensions([], tmpDir);
    const persistOnly = {
      ...loaded,
      extensions: loaded.extensions.filter((e) => e.resolvedPath.includes("persistent-thinking")),
    };
    const h = createHarness(persistOnly, tmpDir, { hasUI: true });

    await h.runner.emit({ type: "session_start", reason: "startup" });
    assert.match(h.statuses.get("persistent-thinking") ?? "", /Persist\[assist\]/);

    // 1. before_agent_start adds static system prompt section
    const startRes = await h.runner.emitBeforeAgentStart(
      { type: "before_agent_start", messageType: "user", prompt: "Fix bug in app.js and verify it" },
      {
        cwd: tmpDir,
        selectedTools: ["bash", "read", "edit", "write"],
        hiddenTools: [],
        toolSnippets: {},
        toolGuidelines: {},
        promptGuidelines: [],
        appendSystemPrompt: "",
        sections: {},
        contextFiles: [],
        skills: [],
      }
    );
    assert.ok(startRes.systemPromptOptions.sections["persistent_thinking"]);
    assert.match(startRes.systemPromptOptions.sections["persistent_thinking"], /DONE — STOP CLEANLY/);

    // 2. tool_call patches missing bash timeout AND blocks foreground GUI launch
    const bashEvent = { type: "tool_call", toolCallId: "tc1", toolName: "bash", input: { command: "echo ok" } };
    const tc1Res = await h.runner.emitToolCall(bashEvent);
    assert.equal(tc1Res?.block, undefined);
    assert.equal(bashEvent.input.timeout, 90);

    const guiEvent = { type: "tool_call", toolCallId: "tc2", toolName: "bash", input: { command: "antigravity" } };
    const tc2Res = await h.runner.emitToolCall(guiEvent);
    assert.equal(tc2Res?.block, true);
    assert.match(tc2Res?.reason ?? "", /hangs the shell tool/i);

    // 3. tool_result trims massive output and saves raw file
    const hugeOut = Array.from({ length: 220 }, (_, i) => `build line ${i + 1}`).join("\n");
    const trRes = await h.runner.emitToolResult({
      type: "tool_result",
      toolCallId: "tc_huge",
      toolName: "bash",
      input: { command: "make" },
      content: [{ type: "text", text: hugeOut }],
      details: undefined,
      isError: false,
    });
    assert.ok(trRes?.content?.[0]?.text.includes("trimmed"));
    assert.ok(trRes?.content?.[0]?.text.includes("build line 220"));

    // 4. Edit file without verifying -> agent_before_settle pushes verification!
    await h.runner.emitToolResult({
      type: "tool_result",
      toolCallId: "tc_edit",
      toolName: "edit",
      input: { path: "app.js", oldText: "a", newText: "b" },
      content: [{ type: "text", text: "Edited app.js" }],
      details: undefined,
      isError: false,
    });

    const settleUnverified = await h.runner.emitBoundary(
      { type: "agent_before_settle", outcome: "completed" },
      () => ({
        contextEntries: [],
        contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Updated app.js." }] }],
        llmMessages: [{ role: "assistant", content: [{ type: "text", text: "Updated app.js." }] }],
        pendingMessages: [],
        canContinue: true,
      })
    );
    assert.equal(settleUnverified.continue, true);
    assert.ok(settleUnverified.entries.some((e) => e.type === "custom_message" && /verify/i.test(String(e.content))));

    // 5. Context reaches 49K -> turn_end emits zero-loss compaction preserving current entry
    h.setTokens(49500);
    const turnBoundary = await h.runner.emitBoundary(
      {
        type: "turn_end",
        turnIndex: 4,
        message: { role: "assistant", content: [] },
        toolResults: [],
        messageEntryId: "entry-42",
        toolResultEntryIds: [],
        outcome: "completed",
      },
      () => ({
        contextEntries: [],
        contextMessages: [],
        llmMessages: [],
        pendingMessages: [],
        canContinue: true,
      })
    );
    assert.ok(
      turnBoundary.entries.some((e) => e.type === "compaction" && e.firstKeptEntryId === "entry-42"),
      "Expected zero-loss compaction entry at 49.5K tokens"
    );

    // 6. Run verification check + task_checkpoint(done) -> agent_before_settle STOPS CLEANLY!
    await h.runner.emitToolResult({
      type: "tool_result",
      toolCallId: "tc_test",
      toolName: "bash",
      input: { command: "node --check app.js" },
      content: [{ type: "text", text: "OK" }],
      details: undefined,
      isError: false,
    });

    const cpTool = persistOnly.extensions[0].tools.get("task_checkpoint").definition;
    await cpTool.execute(
      "tc_cp",
      { status: "done", done: ["Fixed app.js", "node --check app.js passed"], remaining: [], evidence: "exit 0" },
      undefined,
      undefined,
      h.runner.createContext()
    );

    const settleDone = await h.runner.emitBoundary(
      { type: "agent_before_settle", outcome: "completed" },
      () => ({
        contextEntries: [],
        contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Fixed and verified app.js." }] }],
        llmMessages: [],
        pendingMessages: [],
        canContinue: false,
      })
    );
    assert.equal(settleDone.continue, false);
    assert.deepEqual(h.errors, []);
  } finally {
    delete process.env.PI_PERSISTENT_STATE_DIR;
    delete process.env.PI_PERSIST_MODE;
    fs.rmSync(tmpDir, { recursive: true, force: true });
    fs.rmSync(stateDir, { recursive: true, force: true });
  }
});

test("YOLO headless mode ask_user stops cleanly with Found/Failed/Remaining handoff and blocks stray tools", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-yolo-"));
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-state-"));
  process.env.PI_PERSISTENT_STATE_DIR = stateDir;
  process.env.PI_PERSIST_MODE = "yolo";
  try {
    const loaded = await discoverAndLoadExtensions([], tmpDir);
    const persistOnly = {
      ...loaded,
      extensions: loaded.extensions.filter((e) => e.resolvedPath.includes("persistent-thinking")),
    };
    const h = createHarness(persistOnly, tmpDir, { hasUI: false, mode: "print" });

    await h.runner.emit({ type: "session_start", reason: "startup" });
    await h.runner.emitBeforeAgentStart(
      { type: "before_agent_start", messageType: "user", prompt: "Install Antigravity IDE and configure it" },
      {
        cwd: tmpDir,
        selectedTools: ["bash", "ask_user", "task_checkpoint"],
        hiddenTools: [],
        toolSnippets: {},
        toolGuidelines: {},
        promptGuidelines: [],
        appendSystemPrompt: "",
        sections: {},
        contextFiles: [],
        skills: [],
      }
    );

    // Simulate one real diagnostic tool call so YOLO knows it investigated
    await h.runner.emitToolResult({
      type: "tool_result",
      toolCallId: "tc1",
      toolName: "bash",
      input: { command: "sudo -n apt-get install -y libmissing" },
      content: [{ type: "text", text: "sudo: a password is required" }],
      details: undefined,
      isError: true,
    });

    // 1. Calling task_checkpoint(status="blocked") must NOT block a subsequent ask_user call!
    const cpTool = persistOnly.extensions[0].tools.get("task_checkpoint").definition;
    await cpTool.execute(
      "tc_cp_blk",
      { status: "blocked", blocker: "Passwordless sudo disabled", remaining: ["Install libmissing"] },
      undefined,
      undefined,
      h.runner.createContext()
    );
    const askAllowed = await h.runner.emitToolCall({
      type: "tool_call",
      toolCallId: "tc_ask_check",
      toolName: "ask_user",
      input: { question: "What next?" },
    });
    assert.equal(askAllowed?.block, undefined, "ask_user must remain allowed after task_checkpoint(blocked)");

    const askTool = persistOnly.extensions[0].tools.get("ask_user").definition;
    const askRes = await askTool.execute(
      "tc_ask",
      {
        found: ["Downloaded Antigravity .deb package"],
        tried_and_failed: ["sudo -n apt-get install -y libmissing failed (password required)"],
        remaining: ["Install libmissing dependency", "Verify launch"],
        blocker: "Passwordless sudo is disabled",
        question: "Please install libmissing or choose portable mode. What should I do next?",
        options: ["You run sudo apt install libmissing, then resume", "Extract portable AppImage instead"],
      },
      undefined,
      undefined,
      h.runner.createContext()
    );
    assert.match(askRes.content[0].text, /Blocked handoff saved/i);

    // Any extra stray bash call after ask_user pause must be blocked WITHOUT terminate=true
    // so the assistant can still emit its final visible handoff text in print mode (`pi -p`).
    const stray = await h.runner.emitToolCall({
      type: "tool_call",
      toolCallId: "tc_stray",
      toolName: "bash",
      input: { command: "ls" },
    });
    assert.equal(stray?.block, true);
    assert.equal(stray?.terminate, undefined);

    // If assistant hasn't written a visible handoff yet, request ONE tool-free handoff turn
    const settleNeedsText = await h.runner.emitBoundary(
      { type: "agent_before_settle", outcome: "completed" },
      () => ({
        contextEntries: [],
        contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Paused." }] }],
        llmMessages: [],
        pendingMessages: [],
        canContinue: true,
      })
    );
    assert.equal(settleNeedsText.continue, true);
    assert.ok(
      settleNeedsText.entries.some((e) => e.type === "custom_message" && /Downloaded Antigravity/.test(String(e.content))),
      "Expected structured Found/Failed/Remaining handoff request"
    );

    // Once assistant emits its visible handoff text, settle cleanly with continue=false & NO trailing custom message
    const settleFinal = await h.runner.emitBoundary(
      { type: "agent_before_settle", outcome: "completed" },
      () => ({
        contextEntries: [],
        contextMessages: [
          {
            role: "assistant",
            content: [
              {
                type: "text",
                text: "Found: Downloaded Antigravity. Failed: sudo requires password. Remaining: Install libmissing. What should I do next?",
              },
            ],
          },
        ],
        llmMessages: [],
        pendingMessages: [],
        canContinue: false,
      })
    );
    assert.equal(settleFinal.continue, false);
    assert.equal(settleFinal.entries.length, 0);
    assert.deepEqual(h.errors, []);
  } finally {
    delete process.env.PI_PERSISTENT_STATE_DIR;
    delete process.env.PI_PERSIST_MODE;
    fs.rmSync(tmpDir, { recursive: true, force: true });
    fs.rmSync(stateDir, { recursive: true, force: true });
  }
});

test("Interactive assist mode ask_user lets user steer inline and continue seamlessly", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-inline-"));
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-state-"));
  process.env.PI_PERSISTENT_STATE_DIR = stateDir;
  process.env.PI_PERSIST_MODE = "assist";
  try {
    const loaded = await discoverAndLoadExtensions([], tmpDir);
    const persistOnly = {
      ...loaded,
      extensions: loaded.extensions.filter((e) => e.resolvedPath.includes("persistent-thinking")),
    };
    const h = createHarness(persistOnly, tmpDir, {
      hasUI: true,
      selectReplies: ["Use portable tarball instead"],
    });
    await h.runner.emit({ type: "session_start", reason: "startup" });

    const askTool = persistOnly.extensions[0].tools.get("ask_user").definition;
    const res = await askTool.execute(
      "tc_ask_ui",
      {
        found: ["Checked apt cache"],
        tried_and_failed: ["apt install failed"],
        remaining: ["Install tool"],
        blocker: "Need install method choice",
        question: "Which install method should I use?",
        options: ["Use portable tarball instead", "Wait for sudo"],
      },
      undefined,
      undefined,
      h.runner.createContext()
    );
    assert.match(res.content[0].text, /User guidance received: "Use portable tarball instead"/);
    // Tool calls must remain unblocked after user answers inline!
    const nextCall = await h.runner.emitToolCall({
      type: "tool_call",
      toolCallId: "tc_after_steer",
      toolName: "bash",
      input: { command: "echo downloading tarball" },
    });
    assert.equal(nextCall?.block, undefined);
    assert.deepEqual(h.errors, []);
  } finally {
    delete process.env.PI_PERSISTENT_STATE_DIR;
    delete process.env.PI_PERSIST_MODE;
    fs.rmSync(tmpDir, { recursive: true, force: true });
    fs.rmSync(stateDir, { recursive: true, force: true });
  }
});

test("External verifier command forces continuation on failure and stops cleanly once it passes", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-verify-"));
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-state-"));
  const marker = path.join(tmpDir, "verified.ok");
  process.env.PI_PERSISTENT_STATE_DIR = stateDir;
  process.env.PI_PERSIST_MODE = "yolo";
  process.env.PI_PERSIST_VERIFY = `test -f "${marker}"`;
  try {
    const loaded = await discoverAndLoadExtensions([], tmpDir);
    const persistOnly = {
      ...loaded,
      extensions: loaded.extensions.filter((e) => e.resolvedPath.includes("persistent-thinking")),
    };
    const h = createHarness(persistOnly, tmpDir, { hasUI: false, mode: "print" });
    await h.runner.emit({ type: "session_start", reason: "startup" });

    // Simulate a tool call, but marker file does NOT exist yet
    await h.runner.emitToolResult({
      type: "tool_result",
      toolCallId: "tc1",
      toolName: "bash",
      input: { command: "echo working" },
      content: [{ type: "text", text: "working" }],
      details: undefined,
      isError: false,
    });

    const settleFail = await h.runner.emitBoundary(
      { type: "agent_before_settle", outcome: "completed" },
      () => ({
        contextEntries: [],
        contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Done!" }] }],
        llmMessages: [],
        pendingMessages: [],
        canContinue: true,
      })
    );
    assert.equal(settleFail.continue, true);
    assert.ok(settleFail.entries.some((e) => /PERSISTENT VERIFIER FAILED/.test(String(e.content))));

    // Now create the marker file -> verifier exits 0 -> stops cleanly!
    fs.writeFileSync(marker, "ok\n", "utf8");
    const settlePass = await h.runner.emitBoundary(
      { type: "agent_before_settle", outcome: "completed" },
      () => ({
        contextEntries: [],
        contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Verified!" }] }],
        llmMessages: [],
        pendingMessages: [],
        canContinue: false,
      })
    );
    assert.equal(settlePass.continue, false);
    assert.deepEqual(h.errors, []);
  } finally {
    delete process.env.PI_PERSISTENT_STATE_DIR;
    delete process.env.PI_PERSIST_MODE;
    delete process.env.PI_PERSIST_VERIFY;
    fs.rmSync(tmpDir, { recursive: true, force: true });
    fs.rmSync(stateDir, { recursive: true, force: true });
  }
});

test("Avalon & Strata pinned exact default + dynamic gear /moe/gear + canonical promptSig slot restore", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-avalon-"));
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-state-"));
  const slotDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-ext-slots-"));
  const slotActions = [];
  let mockMode = "avalon";

  const mockServer = http.createServer((req, res) => {
    if (req.url === "/moe/gear" && req.method === "GET") {
      if (mockMode === "avalon") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ engine: "avalon", tail_skip: 0, default_tail_skip: 0, mode: "exact", slot_save_enabled: true }));
      } else {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ engine: "strata", dynamic_gear: true, tail_skip: 0, tail_skip_ssd: false, mode: "exact", slot_save_enabled: true }));
      }
      return;
    }
    if (req.url === "/slots" && req.method === "GET") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify([{ id: 0, state: "idle" }]));
      return;
    }
    if (req.url?.startsWith("/slots/0?action=") && req.method === "POST") {
      let body = "";
      req.on("data", (c) => { body += c; });
      req.on("end", () => {
        slotActions.push({ url: req.url, body: JSON.parse(body || "{}") });
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ id_slot: 0, n_restored: 4325, timings: { restore_ms: 420 } }));
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => mockServer.listen(0, "127.0.0.1", resolve));
  const port = mockServer.address().port;

  process.env.PI_PERSISTENT_STATE_DIR = stateDir;
  process.env.PI_PERSIST_MODE = "yolo";
  process.env.SLOT_SAVE_PATH = slotDir;

  const makePromptOpts = () => ({
    cwd: tmpDir,
    selectedTools: ["bash", "task_checkpoint", "ask_user"],
    hiddenTools: [],
    toolSnippets: {},
    toolGuidelines: {},
    promptGuidelines: [],
    appendSystemPrompt: "",
    sections: {},
    contextFiles: [],
    skills: [],
  });

  try {
    const loaded = await discoverAndLoadExtensions([], tmpDir);
    const persistOnly = {
      ...loaded,
      extensions: loaded.extensions.filter((e) => e.resolvedPath.includes("persistent-thinking")),
    };
    const h = createHarness(persistOnly, tmpDir, { hasUI: false, mode: "print" });
    h.runner.bindCore(
      {
        sendMessage: () => {},
        sendUserMessage: () => {},
        appendEntry: () => {},
        appendUsage: () => {},
        setSessionName: () => {},
        getSessionName: () => undefined,
        setLabel: () => {},
        getActiveTools: () => ["bash", "task_checkpoint", "ask_user"],
        getAllTools: () => [],
        getSettings: () => ({}),
        setActiveTools: () => {},
        refreshTools: () => {},
        getCommands: () => [],
        setModel: async () => true,
        getThinkingLevel: () => "off",
        setThinkingLevel: () => {},
      },
      {
        getModel: () => ({ id: "qwen4-35b-a3b", provider: "local-qwen4", baseUrl: `http://127.0.0.1:${port}/v1`, contextWindow: 131072 }),
        getScopedModels: () => [],
        isIdle: () => true,
        isProjectTrusted: () => true,
        getSignal: () => undefined,
        abort: () => {},
        hasPendingMessages: () => false,
        shutdown: () => {},
        getContextUsage: () => ({ tokens: 5000, contextWindow: 131072, percent: 3.8 }),
        compact: () => {},
        getSystemPrompt: () => "stale-raw-prompt-should-not-be-hashed",
      }
    );

    await h.runner.emit({ type: "session_start", reason: "startup" });
    // Pre-create canonical slot file matching before_agent_start's promptSig (after persistent_thinking section is added)
    const startOpts1 = await h.runner.emitBeforeAgentStart(
      { type: "before_agent_start", messageType: "user", prompt: "Inspect repo" },
      makePromptOpts()
    );
    const canonicalSig = JSON.stringify({
      sections: startOpts1.systemPromptOptions.sections,
      append: "",
      skills: [],
      tools: ["bash", "task_checkpoint", "ask_user"],
    });
    const makeSlotName = (eng) => {
      const k = JSON.stringify({
        engine: eng,
        modelId: "qwen4-35b-a3b",
        systemFingerprint: canonicalSig,
        tools: ["ask_user", "bash", "task_checkpoint"],
      });
      return `pi-${eng}-prefix-${crypto.createHash("sha256").update(k).digest("hex").slice(0, 16)}.bin`;
    };
    const avalonSlot = makeSlotName("avalon");
    fs.writeFileSync(path.join(slotDir, avalonSlot), "fake-avalon-slot");

    // Re-trigger before_agent_start -> canonical key hits and restores Avalon slot!
    await h.runner.emitBeforeAgentStart(
      { type: "before_agent_start", messageType: "user", prompt: "Inspect repo" },
      makePromptOpts()
    );
    assert.ok(
      slotActions.some((a) => a.url === "/slots/0?action=restore" && a.body.filename === avalonSlot),
      "Expected canonical promptSig warm slot restore on Avalon"
    );

    // 1. Default policy is pinned EXACT (moe_tail_skip = 0) + Turn 1 initial discovery budget = 512
    const req1 = await h.runner.emitBeforeProviderRequest({ model: "qwen4-35b-a3b", messages: [] });
    assert.equal(req1.moe_tail_skip, 0);
    assert.equal(req1.reasoning_budget_tokens, 512);

    // 2. Switch mock server to Strata -> detects dynamic_gear=true, injects moe_tail_skip + moe_tail_skip_ssd, restores canonical Strata slot
    mockMode = "strata";
    const strataSlot = makeSlotName("strata");
    fs.writeFileSync(path.join(slotDir, strataSlot), "fake-strata-slot");

    await h.runner.emit({ type: "model_select", model: { id: "qwen4-35b-a3b", provider: "local-qwen4" } });
    await h.runner.emitBeforeAgentStart(
      { type: "before_agent_start", messageType: "user", prompt: "Inspect repo" },
      makePromptOpts()
    );
    assert.ok(
      slotActions.some((a) => a.url === "/slots/0?action=restore" && a.body.filename === strataSlot),
      "Expected canonical promptSig Strata /slots/0 restore"
    );

    const reqStrata = await h.runner.emitBeforeProviderRequest({ model: "qwen4-35b-a3b", messages: [] });
    assert.equal(reqStrata.moe_tail_skip, 0);
    assert.equal(reqStrata.moe_tail_skip_ssd, false);
    assert.equal(reqStrata.reasoning_budget_tokens, 512);
    assert.deepEqual(h.errors, []);
  } finally {
    mockServer.close();
    delete process.env.PI_PERSISTENT_STATE_DIR;
    delete process.env.PI_PERSIST_MODE;
    delete process.env.SLOT_SAVE_PATH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
    fs.rmSync(stateDir, { recursive: true, force: true });
    fs.rmSync(slotDir, { recursive: true, force: true });
  }
});
