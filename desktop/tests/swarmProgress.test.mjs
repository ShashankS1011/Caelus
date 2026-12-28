import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const stripPath = path.resolve(__dirname, "../src/components/dashboard/SwarmProgressStrip.tsx");

function loadSwarmReducer() {
  const source = fs.readFileSync(stripPath, "utf8");
  const transpiled = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2020,
      jsx: ts.JsxEmit.ReactJSX,
    },
    fileName: stripPath,
  });
  const mod = { exports: {} };
  const fn = new Function("require", "module", "exports", transpiled.outputText);
  fn(require, mod, mod.exports);
  return mod.exports;
}

const { INITIAL_SWARM_STATE, MAX_TRACKED_WORKERS, applySwarmProgressEvent, dismissSwarmState } = loadSwarmReducer();

test("swarm_started initializes active swarm state and clears prior workers", () => {
  const started = applySwarmProgressEvent(INITIAL_SWARM_STATE, {
    event_type: "swarm_started",
    swarm_id: "swarm-1",
    status: "running",
    detail: "Launching 3 workers",
  });
  assert.equal(started.swarmId, "swarm-1");
  assert.equal(started.active, true);
  assert.equal(started.dismissed, false);
  assert.equal(started.status, "running");
  assert.deepEqual(started.workers, {});
  assert.equal(started.succeeded, 0);
  assert.equal(started.failed, 0);
});

test("parallel worker_started and worker_completed track companions without double-counting", () => {
  let state = applySwarmProgressEvent(INITIAL_SWARM_STATE, {
    event_type: "swarm_started",
    swarm_id: "swarm-2",
  });
  state = applySwarmProgressEvent(state, {
    event_type: "worker_started",
    swarm_id: "swarm-2",
    task_id: "t1",
    companion_id: "satura",
    role_id: "architect",
    detail: "Inspecting code",
  });
  state = applySwarmProgressEvent(state, {
    event_type: "worker_started",
    swarm_id: "swarm-2",
    task_id: "t2",
    companion_id: "thena",
    role_id: "scholar",
    detail: "Reading docs",
  });
  assert.equal(Object.keys(state.workers).length, 2);
  assert.equal(state.workers.t1.status, "running");
  assert.equal(state.workers.t2.status, "running");

  state = applySwarmProgressEvent(state, {
    event_type: "worker_completed",
    swarm_id: "swarm-2",
    task_id: "t1",
    companion_id: "satura",
    role_id: "architect",
    detail: "Done",
  });
  state = applySwarmProgressEvent(state, {
    event_type: "worker_completed",
    swarm_id: "swarm-2",
    task_id: "t1",
    companion_id: "satura",
    role_id: "architect",
    detail: "Done duplicate",
  });
  assert.equal(state.workers.t1.status, "completed");
  assert.equal(state.succeeded, 1);
  assert.equal(state.failed, 0);
});

test("worker_failed, worker_timeout, and swarm_completed compute final partial status", () => {
  let state = applySwarmProgressEvent(INITIAL_SWARM_STATE, {
    event_type: "swarm_started",
    swarm_id: "swarm-3",
  });
  state = applySwarmProgressEvent(state, {
    event_type: "worker_completed",
    swarm_id: "swarm-3",
    task_id: "t1",
    companion_id: "luna",
    role_id: "companion",
  });
  state = applySwarmProgressEvent(state, {
    event_type: "worker_failed",
    swarm_id: "swarm-3",
    task_id: "t2",
    companion_id: "orbita",
    role_id: "advisor",
    detail: "RPC error",
  });
  state = applySwarmProgressEvent(state, {
    event_type: "worker_timeout",
    swarm_id: "swarm-3",
    task_id: "t3",
    companion_id: "satura",
    role_id: "architect",
    detail: "Timed out after 45s",
  });
  state = applySwarmProgressEvent(state, {
    event_type: "swarm_completed",
    swarm_id: "swarm-3",
  });
  assert.equal(state.active, false);
  assert.equal(state.succeeded, 1);
  assert.equal(state.failed, 2);
  assert.equal(state.status, "partial");
  assert.equal(state.workers.t2.status, "failed");
  assert.equal(state.workers.t3.status, "timeout");
});

test("dismissSwarmState resets and hides strip until next swarm_started", () => {
  let state = applySwarmProgressEvent(INITIAL_SWARM_STATE, {
    event_type: "swarm_started",
    swarm_id: "swarm-4",
  });
  state = dismissSwarmState();
  assert.equal(state.dismissed, true);
  assert.equal(state.active, false);
  assert.equal(state.swarmId, null);
  assert.deepEqual(state.workers, {});

  state = applySwarmProgressEvent(state, {
    event_type: "swarm_started",
    swarm_id: "swarm-5",
  });
  assert.equal(state.dismissed, false);
  assert.equal(state.active, true);
  assert.equal(state.swarmId, "swarm-5");
});

test("ignores malformed events and stale events from another swarm", () => {
  let state = applySwarmProgressEvent(INITIAL_SWARM_STATE, {
    event_type: "swarm_started",
    swarm_id: "swarm-live",
  });
  assert.equal(applySwarmProgressEvent(state, null), state);
  assert.equal(applySwarmProgressEvent(state, {}), state);
  const stale = applySwarmProgressEvent(state, {
    event_type: "worker_completed",
    swarm_id: "swarm-old",
    task_id: "t99",
    companion_id: "satura",
    role_id: "architect",
  });
  assert.equal(stale, state);
  assert.deepEqual(stale.workers, {});
});

test("ignores prototype keys in event_type and prevents task_id/companion_id prototype corruption or cap bypass", () => {
  let state = applySwarmProgressEvent(INITIAL_SWARM_STATE, {
    event_type: "swarm_started",
    swarm_id: "swarm-proto",
  });
  for (const protoEvent of ["constructor", "toString", "hasOwnProperty", "__proto__"]) {
    assert.equal(
      applySwarmProgressEvent(state, {
        event_type: protoEvent,
        swarm_id: "swarm-proto",
        task_id: `bad_${protoEvent}`,
      }),
      state,
    );
  }

  for (let i = 0; i < MAX_TRACKED_WORKERS; i += 1) {
    state = applySwarmProgressEvent(state, {
      event_type: "worker_started",
      swarm_id: "swarm-proto",
      task_id: `t_${i}`,
      companion_id: "satura",
      role_id: "architect",
    });
  }
  assert.equal(Object.keys(state.workers).length, MAX_TRACKED_WORKERS);

  // Prototype property names must NOT bypass MAX_TRACKED_WORKERS via `in` lookup
  for (const protoTask of ["constructor", "toString", "valueOf"]) {
    state = applySwarmProgressEvent(state, {
      event_type: "worker_started",
      swarm_id: "swarm-proto",
      task_id: protoTask,
      companion_id: "constructor",
      role_id: "toString",
    });
    assert.equal(Object.hasOwn(state.workers, protoTask), false);
  }
  assert.equal(Object.keys(state.workers).length, MAX_TRACKED_WORKERS);

  // When capacity allows, prototype keys as task_id/companion_id stay own plain data objects
  let fresh = applySwarmProgressEvent(INITIAL_SWARM_STATE, {
    event_type: "swarm_started",
    swarm_id: "swarm-proto-2",
  });
  fresh = applySwarmProgressEvent(fresh, {
    event_type: "worker_started",
    swarm_id: "swarm-proto-2",
    task_id: "toString",
    companion_id: "constructor",
    role_id: "advisor",
  });
  assert.equal(Object.hasOwn(fresh.workers, "toString"), true);
  assert.equal(fresh.workers.toString.status, "running");
  assert.equal(fresh.workers.toString.companion_id, "constructor");
  assert.equal(fresh.workers.toString.role_id, "advisor");
});
