import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const modPath = path.resolve(__dirname, "../src/utils/cloudProviderUi.ts");

function loadCloudProviderUi() {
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

const {
  classifyCloudTestResult,
  formatProviderTabBadge,
  shouldShowLocalOnlyCloudWarning,
} = loadCloudProviderUi();

test("classifyCloudTestResult classifies online, auth, quota, and network errors verbatim", () => {
  assert.deepEqual(
    classifyCloudTestResult({ status: "online", model_count: 12 }),
    {
      testing: false,
      ok: true,
      kind: "ok",
      msg: "Connected (12 model(s) visible)",
    },
  );

  assert.deepEqual(
    classifyCloudTestResult({
      status: "offline",
      message: "Invalid API key: API key not valid. (INVALID_ARGUMENT)",
    }),
    {
      testing: false,
      ok: false,
      kind: "auth_error",
      msg: "Invalid API key: API key not valid. (INVALID_ARGUMENT)",
    },
  );

  assert.deepEqual(
    classifyCloudTestResult({
      status: "offline",
      message: "Rate limited / quota exceeded (HTTP 429): Quota exceeded",
    }),
    {
      testing: false,
      ok: false,
      kind: "quota_error",
      msg: "Rate limited / quota exceeded (HTTP 429): Quota exceeded",
    },
  );

  assert.deepEqual(
    classifyCloudTestResult({
      status: "offline",
      message: "Connection reset by peer",
    }),
    {
      testing: false,
      ok: false,
      kind: "network_error",
      msg: "Connection reset by peer",
    },
  );
});

test("formatProviderTabBadge reflects testing, failed, ok, and configured states", () => {
  assert.equal(formatProviderTabBadge(true, { testing: true, msg: "Validating..." }), "...");
  assert.equal(formatProviderTabBadge(true, { ok: false, msg: "Invalid API key" }), "!");
  assert.equal(formatProviderTabBadge(false, { ok: false, msg: "Invalid API key" }), "!");
  assert.equal(formatProviderTabBadge(false, { ok: true, msg: "Connected" }), "✓");
  assert.equal(formatProviderTabBadge(true, undefined), "✓");
  assert.equal(formatProviderTabBadge(false, undefined), "");
});

test("shouldShowLocalOnlyCloudWarning returns true only for local_only with verified online cloud", () => {
  assert.equal(shouldShowLocalOnlyCloudWarning("local_only", { ok: true, msg: "Connected" }), true);
  assert.equal(shouldShowLocalOnlyCloudWarning(" LOCAL_ONLY ", { ok: true, msg: "Connected" }), true);
  assert.equal(shouldShowLocalOnlyCloudWarning("auto_fallback", { ok: true, msg: "Connected" }), false);
  assert.equal(shouldShowLocalOnlyCloudWarning("cloud_only", { ok: true, msg: "Connected" }), false);
  assert.equal(shouldShowLocalOnlyCloudWarning("local_only", { ok: false, msg: "Invalid API key" }), false);
  assert.equal(shouldShowLocalOnlyCloudWarning("local_only", undefined), false);
});
