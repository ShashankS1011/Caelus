import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const modPath = path.resolve(__dirname, "../src/utils/swarmCommand.ts");

function loadSwarmCommand() {
  const source = fs.readFileSync(modPath, "utf8");
  const transpiled = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2020,
    },
    fileName: modPath,
  });
  const mod = { exports: {} };
  const fn = new Function("require", "module", "exports", transpiled.outputText);
  fn(require, mod, mod.exports);
  return mod.exports;
}

const { isClearCommand, parseSwarmInput, formatSwarmResultMarkdown } = loadSwarmCommand();

test("normal text without /swarm and swarmModeActive=false returns normal", () => {
  assert.deepEqual(parseSwarmInput("hello world", false), {
    kind: "normal",
    text: "hello world",
  });
  assert.deepEqual(parseSwarmInput("/swarming is cool", false), {
    kind: "normal",
    text: "/swarming is cool",
  });
});

test("/swarm with empty body returns empty", () => {
  assert.deepEqual(parseSwarmInput("/swarm", false), { kind: "empty" });
  assert.deepEqual(parseSwarmInput("   /SWARM   ", false), { kind: "empty" });
  assert.deepEqual(parseSwarmInput("/swarm |  | ", false), { kind: "empty" });
  assert.deepEqual(parseSwarmInput("   ", true), { kind: "empty" });
});

test("pipe-separated /swarm input returns direct tasks capped at 6", () => {
  const three = parseSwarmInput(
    "/swarm write file A | write file B | write file C",
    false,
  );
  assert.equal(three.kind, "direct");
  assert.equal(three.maxConcurrency, 3);
  assert.equal(three.displayPrompt, "/swarm write file A | write file B | write file C");
  assert.deepEqual(three.tasks, [
    { task_id: "worker-1", companion_id: "caelus", role_id: "architect", prompt: "write file A" },
    { task_id: "worker-2", companion_id: "caelus", role_id: "architect", prompt: "write file B" },
    { task_id: "worker-3", companion_id: "caelus", role_id: "architect", prompt: "write file C" },
  ]);

  const two = parseSwarmInput("task one | task two", true);
  assert.equal(two.kind, "direct");
  assert.equal(two.maxConcurrency, 2);
  assert.equal(two.tasks.length, 2);

  const eight = parseSwarmInput(
    "/swarm a | b | c | d | e | f | g | h",
    false,
  );
  assert.equal(eight.kind, "direct");
  assert.equal(eight.tasks.length, 6);
  assert.equal(eight.maxConcurrency, 3);
  assert.equal(eight.tasks[5].task_id, "worker-6");
  assert.equal(eight.tasks[5].prompt, "f");
});

test("single goal via /swarm or swarmModeActive returns agent prompt referencing run_swarm", () => {
  const slashed = parseSwarmInput("/swarm write three files about mr robot", false);
  assert.equal(slashed.kind, "agent");
  assert.equal(slashed.displayPrompt, "/swarm write three files about mr robot");
  assert.match(slashed.prompt, /run_swarm/);
  assert.match(slashed.prompt, /swarm/i);
  assert.match(slashed.prompt, /write three files about mr robot/);

  const toggled = parseSwarmInput("write three files about mr robot", true);
  assert.equal(toggled.kind, "agent");
  assert.equal(toggled.displayPrompt, "write three files about mr robot");
  assert.match(toggled.prompt, /run_swarm/);
  assert.match(toggled.prompt, /write three files about mr robot/);

  const trailingPipe = parseSwarmInput("/swarm write three files | ", false);
  assert.equal(trailingPipe.kind, "agent");
  assert.match(trailingPipe.prompt, /write three files/);
});

test("formatSwarmResultMarkdown handles merged_summary, fallback outcomes, and malformed payloads", () => {
  const merged = formatSwarmResultMarkdown({
    succeeded: 3,
    failed: 0,
    merged_summary: "[CAELUS / architect]\nAll 3 files created.",
  });
  assert.equal(
    merged,
    "**Swarm completed (3/3 workers succeeded)**\n\n[CAELUS / architect]\nAll 3 files created.",
  );

  const fallback = formatSwarmResultMarkdown({
    outcomes: [
      { task_id: "worker-1", companion_id: "caelus", role_id: "architect", status: "completed", output: "Created a.md" },
      { task_id: "worker-2", companion_id: "caelus", role_id: "architect", status: "failed", error: "Timeout" },
    ],
  });
  assert.match(fallback, /\*\*Swarm partially completed \(1\/2 workers succeeded, 1 failed\)\*\*/);
  assert.match(fallback, /\*\*worker-1 \(caelus\/architect\)\*\* \(completed\): Created a\.md/);
  assert.match(fallback, /\*\*worker-2 \(caelus\/architect\)\*\* \(failed\): Timeout/);

  const empty = formatSwarmResultMarkdown({});
  assert.equal(empty, "**Swarm completed**\n\nNo worker output was returned.");

  const bad = formatSwarmResultMarkdown(null);
  assert.equal(bad, "**Swarm completed**\n\nNo swarm result payload returned.");
});

test("isClearCommand matches /clear commands only", () => {
  assert.equal(isClearCommand("/clear"), true);
  assert.equal(isClearCommand("  /CLEAR  "), true);
  assert.equal(isClearCommand("/clear now"), true);

  assert.equal(isClearCommand("clear the screen"), false);
  assert.equal(isClearCommand("please /clear"), false);
  assert.equal(isClearCommand("/swarm clear"), false);
});
