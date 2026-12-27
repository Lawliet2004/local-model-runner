import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { spawn, execSync } from "node:child_process";
import * as fs from "node:fs";
import * as http from "node:http";
import * as os from "node:os";
import * as path from "node:path";

const REPO_ROOT = "/home/papan/Desktop/Projects/local model runner";
const QWEN4_STRATA_SCRIPT = path.join(REPO_ROOT, "scripts", "launch_strata.sh");
const QWEN4_AVALON_SCRIPT = path.join(REPO_ROOT, "scripts", "launch_avalon.sh");
const LOG_FILE = "/tmp/local-pi-server.log";
const PID_FILE = "/tmp/local-pi-server.pid";
const STATE_FILE = "/tmp/local-pi-state.json";
const MODELS_JSON = path.join(os.homedir(), ".pi", "agent", "models.json");

type Profile = "64k" | "131k" | "131k-recall" | "262k";
type Mode = "exact" | "ssd-fast" | "fast" | "turbo";
type Think = "off" | "on";

interface State {
  engine: "qwen4";
  profile: Profile;
  mode: Mode;
  think: Think;
  port: number;
}

const CTX_MAP: Record<Profile, number> = {
  "64k": 65536,
  "131k": 131072,
  "131k-recall": 131072,
  "262k": 262144,
};

// With turbo routing and q4_0 KV, recall was intact at 77K tokens, 2 of 3 near 97K and 0 of 3 near 120K.
// With exact routing the same KV found 3 of 3 at 129K (bench/recall_check.py), so only warn when not exact.
const APPROX_ROUTING_RECALL_LIMIT_TOKENS = 80_000;

function readState(): State {
  try {
    const raw = JSON.parse(fs.readFileSync(STATE_FILE, "utf8"));
    return {
      engine: "qwen4",
      profile: (raw.profile as Profile) || "131k",
      mode: (raw.mode as Mode) || "exact",
      think: (raw.think as Think) || "on",
      port: Number(raw.port) || 8081,
    };
  } catch {
    return { engine: "qwen4", profile: "131k", mode: "exact", think: "on", port: 8081 };
  }
}

function writeState(s: State) {
  fs.writeFileSync(STATE_FILE, JSON.stringify(s) + "\n", "utf8");
}

function updateModelsContextWindow(profile: Profile) {
  try {
    const cfg = JSON.parse(fs.readFileSync(MODELS_JSON, "utf8"));
    const models = cfg?.providers?.["local-qwen4"]?.models;
    if (Array.isArray(models) && models[0]) {
      models[0].contextWindow = CTX_MAP[profile];
      models[0].name = `Qwen4-35B-A3B (Local ${profile.toUpperCase()})`;
      fs.writeFileSync(MODELS_JSON, JSON.stringify(cfg, null, 2) + "\n", "utf8");
    }
  } catch {}
}

function checkHealth(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const req = http.get(`http://127.0.0.1:${port}/health`, { timeout: 1000 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

function postJson(port: number, reqPath: string, body: Record<string, unknown>): Promise<boolean> {
  return new Promise((resolve) => {
    const payload = JSON.stringify(body);
    const req = http.request(
      {
        hostname: "127.0.0.1",
        port,
        path: reqPath,
        method: "POST",
        timeout: 1200,
        headers: { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) },
      },
      (res) => {
        res.resume();
        resolve((res.statusCode ?? 0) >= 200 && (res.statusCode ?? 0) < 300);
      }
    );
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
    req.write(payload);
    req.end();
  });
}

function readVram(): string {
  try {
    return execSync("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader", { encoding: "utf8" }).trim();
  } catch {
    return "unknown";
  }
}

function killCurrentServer() {
  if (fs.existsSync(PID_FILE)) {
    const pid = Number(fs.readFileSync(PID_FILE, "utf8").trim());
    if (pid > 0) {
      try { process.kill(-pid, "SIGTERM"); } catch { try { process.kill(pid, "SIGTERM"); } catch {} }
    }
  }
  try { execSync("pkill -TERM -x llama-server", { stdio: "ignore" }); } catch {}
  try { execSync('pkill -TERM -f "serve\\.server --engine strata"', { stdio: "ignore" }); } catch {}
  try { execSync('pkill -TERM -f "engine/build-q4lite/strata"', { stdio: "ignore" }); } catch {}
  try { execSync("sleep 0.8", { stdio: "ignore" }); } catch {}
  if (fs.existsSync(PID_FILE)) {
    const pid = Number(fs.readFileSync(PID_FILE, "utf8").trim());
    if (pid > 0) {
      try { process.kill(-pid, "SIGKILL"); } catch { try { process.kill(pid, "SIGKILL"); } catch {} }
    }
  }
  try { execSync("pkill -KILL -x llama-server", { stdio: "ignore" }); } catch {}
  try { execSync('pkill -KILL -f "serve\\.server --engine strata"', { stdio: "ignore" }); } catch {}
  try { execSync('pkill -KILL -f "engine/build-q4lite/strata"', { stdio: "ignore" }); } catch {}
}

async function restartServer(next: State, notify: (msg: string, kind: "info" | "warning" | "error") => void) {
  const t0 = Date.now();
  const resolved: State = { ...next, engine: "qwen4", port: 8081 };
  const launchScript = resolved.profile === "64k" ? QWEN4_AVALON_SCRIPT : QWEN4_STRATA_SCRIPT;
  const backendLabel = resolved.profile === "64k" ? "Avalon 64K" : `Strata ${resolved.profile}`;

  const current = readState();
  if (
    current.profile === resolved.profile &&
    current.port === resolved.port &&
    (await checkHealth(resolved.port))
  ) {
    if (current.mode !== resolved.mode) {
      // Zero-reload runtime gear switch on patched Strata & Avalon (preserves full KV cache!).
      const switched = await postJson(resolved.port, "/moe/gear", { mode: resolved.mode });
      if (switched) {
        writeState(resolved);
        notify(`Switched mode -> ${resolved.mode} (zero reload, KV cache preserved)`, "info");
        return true;
      }
    } else {
      if (current.think !== resolved.think) writeState(resolved);
      return true;
    }
  }

  notify(`Reloading Qwen4-35B-A3B (${backendLabel} | mode=${resolved.mode})...`, "info");
  killCurrentServer();
  await new Promise((r) => setTimeout(r, 1500));

  updateModelsContextWindow(resolved.profile);
  writeState(resolved);

  const outFd = fs.openSync(LOG_FILE, "w");
  const childEnv: NodeJS.ProcessEnv = {
    ...process.env,
    PROFILE: resolved.profile,
    MODE: resolved.mode,
    PORT: String(resolved.port),
  };
  if (resolved.profile === "64k") {
    childEnv.LLAMA_ARG_REASONING = resolved.think;
  }

  const child = spawn("bash", [launchScript], {
    detached: true,
    stdio: ["ignore", outFd, outFd],
    env: childEnv,
  });
  child.unref();
  fs.closeSync(outFd);

  if (child.pid) {
    fs.writeFileSync(PID_FILE, `${child.pid}\n`, "utf8");
  }

  for (let i = 0; i < 180; i++) {
    if (await checkHealth(resolved.port)) {
      const sec = ((Date.now() - t0) / 1000).toFixed(1);
      notify(`Qwen4-35B-A3B ready in ${sec}s (${resolved.profile}, VRAM=${readVram()})`, "info");
      return true;
    }
    await new Promise((r) => setTimeout(r, 500));
  }

  notify(`Timed out reloading Qwen4-35B-A3B — check ${LOG_FILE}`, "error");
  return false;
}

function readLiveStats(): string {
  const s = readState();
  let lastEval = "no turns yet";
  try {
    const lines = fs.readFileSync(LOG_FILE, "utf8").split("\n").reverse();
    if (s.profile === "64k") {
      const hit = lines.find((l) => l.includes("eval time =") && !l.includes("prompt eval"));
      const m = hit?.match(/([\d.]+)\s+tokens per second/);
      if (m) lastEval = `${m[1]} tok/s`;
    } else {
      const hit = lines.find((l) => l.includes("[strata] done:"));
      const m = hit?.match(/\(([\d.]+)\s+tok\/s\)/);
      if (m) lastEval = `${m[1]} tok/s`;
    }
  } catch {}
  return `Qwen4-35B-A3B: ctx=${s.profile} | mode=${s.mode} | think=${s.think} | last=${lastEval} | VRAM=${readVram()}`;
}

function statusBadge(s: State): string {
  const backend = s.profile === "64k" ? "Avalon" : "Strata";
  return `Qwen4 ${backend} ${s.profile} · mode:${s.mode} · think:${s.think}`;
}

export default function (pi: ExtensionAPI) {
  pi.on("before_provider_request", (event, ctx) => {
    if (ctx.model?.provider !== "local-qwen4") return;
    const body = event.payload as { chat_template_kwargs?: Record<string, unknown>; [k: string]: unknown };
    if (!body || typeof body !== "object") return;
    const thinkOn = readState().think === "on";
    const patch: Record<string, unknown> = {
      ...body,
      chat_template_kwargs: {
        enable_thinking: thinkOn,
        reasoning_effort: thinkOn ? "low" : "off",
        ...body.chat_template_kwargs,
      },
    };
    if (!thinkOn) {
      // Align with Qwen4 official non-thinking sampling to prevent repetition loops when thinking is off.
      if (patch.presence_penalty === undefined) patch.presence_penalty = 1.5;
      if (patch.top_k === undefined) patch.top_k = 20;
    }
    return patch;
  });

  pi.on("session_start", async (_event, ctx) => {
    if (ctx.model?.provider !== "local-qwen4") return;
    const s = readState();
    ctx.ui.setStatus("local-llm", statusBadge(s));
    if (!(await checkHealth(s.port))) {
      ctx.ui.setStatus("local-llm", `Loading Qwen4-35B-A3B (${s.profile})...`);
      const ok = await restartServer(s, (m, k) => ctx.ui.notify(m, k));
      if (ok) ctx.ui.setStatus("local-llm", statusBadge(s));
    }
  });

  let recallWarned = false;
  pi.on("agent_settled", async (_event, ctx) => {
    if (ctx.model?.provider !== "local-qwen4") return;
    const tokens = ctx.getContextUsage()?.tokens ?? 0;
    if (tokens <= APPROX_ROUTING_RECALL_LIMIT_TOKENS) {
      recallWarned = false;
    } else if (!recallWarned && readState().mode !== "exact") {
      recallWarned = true;
      ctx.ui.notify(
        `Context is ${Math.round(tokens / 1000)}K tokens. Mode ${readState().mode} can miss details past 80K. ` +
          "Run /exact for accurate recall (no reload), or /compact.",
        "warning"
      );
    }
  });

  const switchMode = async (pick: Mode, ctx: any) => {
    const next: State = { ...readState(), mode: pick };
    ctx.ui.setStatus("local-llm", `Loading Qwen4-35B-A3B (${next.profile} · ${pick})...`);
    const ok = await restartServer(next, (m, k) => ctx.ui.notify(m, k));
    if (ok) ctx.ui.setStatus("local-llm", statusBadge(next));
  };

  pi.registerCommand("mode", {
    description: "Switch speed/quality mode (exact | ssd-fast | fast | turbo) for Qwen4",
    handler: async (args, ctx) => {
      const cur = readState();
      let pick = (args || "").trim().toLowerCase() as Mode;
      if (!["exact", "ssd-fast", "fast", "turbo"].includes(pick)) {
        const chosen = await ctx.ui.select(`Qwen4-35B-A3B Mode (current: ${cur.mode})`, [
          "exact — 100% lossless routing, best default for persistent agent work",
          "ssd-fast — Strata: VRAM+RAM exact, skip only cold SSD tail misses (~2x faster)",
          "fast — Balanced routing",
          "turbo — Fastest routing",
        ]);
        if (!chosen) return;
        pick = chosen.split(" ")[0] as Mode;
      }
      await switchMode(pick, ctx);
    },
  });

  pi.registerCommand("exact", {
    description: "Switch Qwen4 to exact (100% lossless) mode",
    handler: async (_args, ctx) => switchMode("exact", ctx),
  });

  pi.registerCommand("ssd-fast", {
    description: "Switch Qwen4 (Strata) to ssd-fast mode (VRAM+RAM exact, skip cold SSD tail misses)",
    handler: async (_args, ctx) => switchMode("ssd-fast", ctx),
  });

  pi.registerCommand("fast", {
    description: "Switch Qwen4 to fast balanced mode",
    handler: async (_args, ctx) => switchMode("fast", ctx),
  });

  pi.registerCommand("turbo", {
    description: "Switch Qwen4 to turbo (fastest) mode",
    handler: async (_args, ctx) => switchMode("turbo", ctx),
  });

  pi.registerCommand("ctx", {
    description: "Switch Qwen4 context window (64k | 131k | 131k-recall | 262k)",
    handler: async (args, ctx) => {
      const cur = readState();
      let pick = (args || "").trim().toLowerCase() as Profile;
      if (pick === "256k") pick = "262k";
      if (pick === "128k") pick = "131k";
      if ((pick as string) === "recall") pick = "131k-recall";
      if (!["64k", "131k", "131k-recall", "262k"].includes(pick)) {
        const chosen = await ctx.ui.select(`Qwen4-35B-A3B Context Window (current: ${cur.profile})`, [
          "64k — Avalon 64K (best for short/medium persistent sessions)",
          "131k — Strata 131K peak",
          "131k-recall — Strata 131K with higher-precision KV, a little slower",
          "262k — Strata 262K max-feasible",
        ]);
        if (!chosen) return;
        pick = chosen.split(" ")[0] as Profile;
      }
      const next: State = { ...cur, profile: pick };
      const ok = await restartServer(next, (m, k) => ctx.ui.notify(m, k));
      if (ok) ctx.ui.setStatus("local-llm", statusBadge(next));
    },
  });

  pi.registerCommand("think", {
    description: "Toggle thinking mode (on | off)",
    handler: async (args, ctx) => {
      const cur = readState();
      let pick = (args || "").trim().toLowerCase() as Think;
      if (!["on", "off"].includes(pick)) {
        const chosen = await ctx.ui.select(`Qwen4-35B-A3B Thinking (current: ${cur.think})`, [
          "off — Direct answers & faster tool calls",
          "on — Show reasoning/thinking blocks",
        ]);
        if (!chosen) return;
        pick = chosen.split(" ")[0] as Think;
      }
      const next: State = { ...cur, think: pick };
      const ok = await restartServer(next, (m, k) => ctx.ui.notify(m, k));
      if (ok) ctx.ui.setStatus("local-llm", statusBadge(next));
    },
  });

  pi.registerCommand("qwen", {
    description: "Show current Qwen4 ctx, mode, thinking, last tok/s, and VRAM",
    handler: async (_args, ctx) => {
      ctx.ui.notify(readLiveStats(), "info");
    },
  });
}
