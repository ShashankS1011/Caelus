/**
 * Pure parser and formatter for `/swarm` commands and swarm results.
 * Zero React/Tauri imports so it can be unit-tested directly under `node --test`.
 */

export const MAX_SWARM_TASKS = 6;
export const MAX_SWARM_CONCURRENCY = 3;
const MAX_OUTCOME_BULLETS = 12;

export interface SwarmTaskPayload {
  task_id: string;
  companion_id: string;
  role_id: string;
  prompt: string;
}

export type ParsedSwarmInput =
  | { kind: "normal"; text: string }
  | { kind: "empty" }
  | {
      kind: "direct";
      tasks: SwarmTaskPayload[];
      maxConcurrency: number;
      displayPrompt: string;
    }
  | {
      kind: "agent";
      prompt: string;
      displayPrompt: string;
    };

const SWARM_PREFIX_RE = /^\/swarm(?:\s+([\s\S]*))?$/i;

export function isClearCommand(rawInput: string): boolean {
  return /^\/clear(?:\s+.*)?$/i.test((rawInput || "").trim());
}

export function parseSwarmInput(
  rawInput: string,
  swarmModeActive: boolean,
): ParsedSwarmInput {
  const trimmed = String(rawInput ?? "").trim();
  const match = SWARM_PREFIX_RE.exec(trimmed);

  if (!match && !swarmModeActive) {
    return { kind: "normal", text: trimmed };
  }

  const body = match ? (match[1] ?? "").trim() : trimmed;
  if (!body) {
    return { kind: "empty" };
  }

  if (body.includes("|")) {
    const segments = body
      .split("|")
      .map((s) => s.trim())
      .filter(Boolean);

    if (segments.length === 0) {
      return { kind: "empty" };
    }

    if (segments.length >= 2) {
      const capped = segments.slice(0, MAX_SWARM_TASKS);
      const tasks: SwarmTaskPayload[] = capped.map((prompt, idx) => ({
        task_id: `worker-${idx + 1}`,
        companion_id: "caelus",
        role_id: "architect",
        prompt,
      }));
      return {
        kind: "direct",
        tasks,
        maxConcurrency: Math.min(tasks.length, MAX_SWARM_CONCURRENCY),
        displayPrompt: trimmed,
      };
    }

    const singleGoal = segments[0];
    return {
      kind: "agent",
      prompt: `Use the run_swarm tool to break this goal into parallel worker tasks and execute them in parallel:\n\n${singleGoal}`,
      displayPrompt: trimmed,
    };
  }

  return {
    kind: "agent",
    prompt: `Use the run_swarm tool to break this goal into parallel worker tasks and execute them in parallel:\n\n${body}`,
    displayPrompt: trimmed,
  };
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function formatOutcomeBullet(entry: unknown, index: number): string | null {
  if (!isPlainRecord(entry)) return null;
  const taskId = typeof entry.task_id === "string" && entry.task_id.trim()
    ? entry.task_id.trim()
    : `worker-${index + 1}`;
  const companion = typeof entry.companion_id === "string" ? entry.companion_id.trim() : "";
  const role = typeof entry.role_id === "string" ? entry.role_id.trim() : "";
  const meta = companion && role ? `${companion}/${role}` : companion || role;
  const label = meta ? `${taskId} (${meta})` : taskId;
  const status = typeof entry.status === "string" && entry.status.trim()
    ? entry.status.trim().toLowerCase()
    : "unknown";
  const output = typeof entry.output === "string" ? entry.output.trim() : "";
  const error = typeof entry.error === "string" ? entry.error.trim() : "";

  if (status === "completed") {
    return `- **${label}** (completed): ${output || "(no output)"}`;
  }
  return `- **${label}** (${status}): ${error || output || "Worker did not complete."}`;
}

export function formatSwarmResultMarkdown(result: unknown): string {
  if (!isPlainRecord(result)) {
    return "**Swarm completed**\n\nNo swarm result payload returned.";
  }

  const outcomes = Array.isArray(result.outcomes) ? result.outcomes : [];
  let succeeded =
    typeof result.succeeded === "number" && Number.isFinite(result.succeeded) && result.succeeded >= 0
      ? Math.floor(result.succeeded)
      : -1;
  let failed =
    typeof result.failed === "number" && Number.isFinite(result.failed) && result.failed >= 0
      ? Math.floor(result.failed)
      : -1;

  if (succeeded < 0 || failed < 0) {
    let okCount = 0;
    let errCount = 0;
    for (const item of outcomes) {
      if (!isPlainRecord(item)) continue;
      if (typeof item.status === "string" && item.status.trim().toLowerCase() === "completed") {
        okCount += 1;
      } else {
        errCount += 1;
      }
    }
    if (succeeded < 0) succeeded = okCount;
    if (failed < 0) failed = errCount;
  }

  const total = succeeded + failed;
  let header: string;
  if (total > 0) {
    if (failed === 0) {
      header = `**Swarm completed (${succeeded}/${total} workers succeeded)**`;
    } else if (succeeded === 0) {
      header = `**Swarm failed (0/${total} workers succeeded)**`;
    } else {
      header = `**Swarm partially completed (${succeeded}/${total} workers succeeded, ${failed} failed)**`;
    }
  } else {
    header = "**Swarm completed**";
  }

  const merged = typeof result.merged_summary === "string" ? result.merged_summary.trim() : "";
  if (merged) {
    return `${header}\n\n${merged}`;
  }

  const bullets: string[] = [];
  const limit = Math.min(outcomes.length, MAX_OUTCOME_BULLETS);
  for (let i = 0; i < limit; i += 1) {
    const bullet = formatOutcomeBullet(outcomes[i], i);
    if (bullet) bullets.push(bullet);
  }

  if (bullets.length > 0) {
    const overflow =
      outcomes.length > MAX_OUTCOME_BULLETS
        ? `\n- _(${outcomes.length - MAX_OUTCOME_BULLETS} more worker outcomes omitted)_`
        : "";
    return `${header}\n\n${bullets.join("\n")}${overflow}`;
  }

  return `${header}\n\nNo worker output was returned.`;
}
