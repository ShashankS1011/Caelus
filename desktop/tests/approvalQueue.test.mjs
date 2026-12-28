import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const companionPath = path.resolve(__dirname, "../src/components/companion/CompanionWindow.tsx");

function loadCompanionHelpers() {
  const source = fs.readFileSync(companionPath, "utf8");
  const transpiled = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2020,
      jsx: ts.JsxEmit.ReactJSX,
    },
    fileName: companionPath,
  });
  const mod = { exports: {} };
  const fn = new Function("require", "module", "exports", transpiled.outputText);
  fn(
    (id) => (id === "react" || id === "react/jsx-runtime" ? require(id) : {}),
    mod,
    mod.exports,
  );
  return mod.exports;
}

const {
  APPROVAL_ARM_DELAY_MS,
  extractResolvedApprovalId,
  enqueuePendingApproval,
  removePendingApproval,
} = loadCompanionHelpers();

test("APPROVAL_ARM_DELAY_MS matches SecurityClearanceModal 500ms delay", () => {
  assert.equal(APPROVAL_ARM_DELAY_MS, 500);
});

test("extractResolvedApprovalId handles id and request_id and rejects empty payloads", () => {
  assert.equal(extractResolvedApprovalId({ id: "req-1" }), "req-1");
  assert.equal(extractResolvedApprovalId({ request_id: " req-2 " }), "req-2");
  assert.equal(extractResolvedApprovalId({ id: "req-1", request_id: "req-2" }), "req-1");
  assert.equal(extractResolvedApprovalId({}), "");
  assert.equal(extractResolvedApprovalId(null), "");
  assert.equal(extractResolvedApprovalId(undefined), "");
});

test("enqueuePendingApproval preserves FIFO ordering and deduplicates by id", () => {
  const a = { id: "a", toolName: "read_file", reason: "r1", requiresDoubleConfirm: false };
  const b = { id: "b", toolName: "write_file", reason: "r2", requiresDoubleConfirm: true };
  const aUpdated = { ...a, reason: "r1-updated" };

  const r1 = enqueuePendingApproval([], a);
  assert.deepEqual(r1.queue, [a]);
  assert.equal(r1.replaced, false);
  assert.equal(r1.becameHead, true);

  const r2 = enqueuePendingApproval(r1.queue, b);
  assert.deepEqual(r2.queue, [a, b]);
  assert.equal(r2.replaced, false);
  assert.equal(r2.becameHead, false);

  const r3 = enqueuePendingApproval(r2.queue, aUpdated);
  assert.deepEqual(r3.queue, [aUpdated, b]);
  assert.equal(r3.replaced, true);
  assert.equal(r3.becameHead, false);
});

test("removePendingApproval removes head or queued item without dropping siblings", () => {
  const a = { id: "a", toolName: "t1", reason: "r1", requiresDoubleConfirm: false };
  const b = { id: "b", toolName: "t2", reason: "r2", requiresDoubleConfirm: false };
  const c = { id: "c", toolName: "t3", reason: "r3", requiresDoubleConfirm: true };
  const start = [a, b, c];

  const missing = removePendingApproval(start, "zzz");
  assert.deepEqual(missing.queue, start);
  assert.equal(missing.removed, false);
  assert.equal(missing.removedHead, false);

  const emptyId = removePendingApproval(start, "");
  assert.deepEqual(emptyId.queue, start);
  assert.equal(emptyId.removed, false);
  assert.equal(emptyId.removedHead, false);

  const mid = removePendingApproval(start, "b");
  assert.deepEqual(mid.queue, [a, c]);
  assert.equal(mid.removed, true);
  assert.equal(mid.removedHead, false);

  const head = removePendingApproval(mid.queue, "a");
  assert.deepEqual(head.queue, [c]);
  assert.equal(head.removed, true);
  assert.equal(head.removedHead, true);

  const last = removePendingApproval(head.queue, "c");
  assert.deepEqual(last.queue, []);
  assert.equal(last.removed, true);
  assert.equal(last.removedHead, true);
});
