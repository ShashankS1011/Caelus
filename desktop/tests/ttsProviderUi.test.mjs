import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const modPath = path.resolve(__dirname, "../src/utils/ttsProviderUi.ts");

function loadTtsProviderUi() {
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
  FALLBACK_VOICE_PACKS,
  normalizeTtsProvider,
  formatProviderOptionLabel,
  validateCosyVoiceConfig,
  formatSpeakTestStatus,
  formatVoicePackProgress,
  summarizeSelectedVoice,
} = loadTtsProviderUi();

test("normalizeTtsProvider handles valid, mixed-case, and unknown values", () => {
  assert.equal(normalizeTtsProvider("builtin"), "builtin");
  assert.equal(normalizeTtsProvider("  PIPER "), "piper");
  assert.equal(normalizeTtsProvider("CosyVoice"), "cosyvoice");
  assert.equal(normalizeTtsProvider("elevenlabs"), "builtin");
  assert.equal(normalizeTtsProvider(""), "builtin");
  assert.equal(normalizeTtsProvider(null), "builtin");
  assert.equal(normalizeTtsProvider(undefined), "builtin");
});

test("formatProviderOptionLabel renders base labels and exact availability suffixes", () => {
  assert.equal(formatProviderOptionLabel("builtin", []), "Built-in (Kokoro / SAPI5)");
  assert.equal(formatProviderOptionLabel("piper", []), "Piper (Local CLI)");
  assert.equal(formatProviderOptionLabel("cosyvoice", []), "CosyVoice (Local HTTP)");

  assert.equal(
    formatProviderOptionLabel("builtin", [{ name: "builtin", available: true }]),
    "Built-in (Kokoro / SAPI5) — Available",
  );
  assert.equal(
    formatProviderOptionLabel("builtin", [{ name: "builtin", available: false }]),
    "Built-in (Kokoro / SAPI5) — Unavailable",
  );
  assert.equal(
    formatProviderOptionLabel("piper", [{ name: "piper", available: true }]),
    "Piper (Local CLI) — Available",
  );
  assert.equal(
    formatProviderOptionLabel("piper", [{ name: "piper", available: false }]),
    "Piper (Local CLI) — Not configured",
  );
  assert.equal(
    formatProviderOptionLabel("cosyvoice", [{ name: "cosyvoice", available: true }]),
    "CosyVoice (Local HTTP) — Available",
  );
  assert.equal(
    formatProviderOptionLabel("cosyvoice", [{ name: "cosyvoice", available: false }]),
    "CosyVoice (Local HTTP) — Server offline",
  );
});

test("validateCosyVoiceConfig enforces loopback host and valid integer port range", () => {
  assert.deepEqual(validateCosyVoiceConfig("127.0.0.1", "50000"), {
    ok: true,
    host: "127.0.0.1",
    port: 50000,
  });
  assert.deepEqual(validateCosyVoiceConfig(" LOCALHOST ", 1), {
    ok: true,
    host: "localhost",
    port: 1,
  });
  assert.deepEqual(validateCosyVoiceConfig("::1", "65535"), {
    ok: true,
    host: "::1",
    port: 65535,
  });
  assert.deepEqual(validateCosyVoiceConfig("[::1]", 50001), {
    ok: true,
    host: "::1",
    port: 50001,
  });

  for (const badHost of ["8.8.8.8", "example.com", "0.0.0.0", ""]) {
    const res = validateCosyVoiceConfig(badHost, 50000);
    assert.equal(res.ok, false);
  }
  for (const badPort of [0, 70000, -1, 1.5, "abc", "", "50000abc"]) {
    const res = validateCosyVoiceConfig("127.0.0.1", badPort);
    assert.equal(res.ok, false);
  }
});

test("formatSpeakTestStatus formats direct playback and fallback messages cleanly", () => {
  assert.equal(
    formatSpeakTestStatus({ duration_ms: 412.6, provider_used: "piper", fallback_used: false }),
    "Test voice played via piper (413 ms).",
  );
  assert.equal(
    formatSpeakTestStatus({ duration_ms: 250 }),
    "Test voice played via builtin (250 ms).",
  );
  assert.equal(
    formatSpeakTestStatus({
      duration_ms: 300.2,
      provider_used: "builtin",
      fallback_used: true,
      detail: "TTS provider 'cosyvoice' is not available",
    }),
    "Test voice fell back to builtin: TTS provider 'cosyvoice' is not available (300 ms).",
  );
  assert.equal(
    formatSpeakTestStatus({ duration_ms: 120, provider_used: "builtin", fallback_used: true }),
    "Test voice fell back to builtin (120 ms).",
  );
  assert.equal(formatSpeakTestStatus(null), "Test voice played via builtin (0 ms).");
});

test("FALLBACK_VOICE_PACKS exposes expected catalog metadata", () => {
  const ids = FALLBACK_VOICE_PACKS.map((p) => p.id);
  assert.deepEqual(ids, [
    "builtin_sapi5",
    "kokoro_neural",
    "piper_en_us",
    "cosyvoice_external",
  ]);
  const kokoro = FALLBACK_VOICE_PACKS.find((p) => p.id === "kokoro_neural");
  assert.equal(kokoro.recommended, true);
  assert.equal(kokoro.downloadable, true);
  const builtin = FALLBACK_VOICE_PACKS.find((p) => p.id === "builtin_sapi5");
  assert.equal(builtin.size_mb, 0);
  assert.equal(builtin.downloadable, false);
});

test("formatVoicePackProgress formats downloading, extracting, installed, and error states", () => {
  assert.equal(formatVoicePackProgress(null), "");
  assert.equal(
    formatVoicePackProgress({
      status: "downloading",
      file: "kokoro-v1.0.int8.onnx",
      percent: 42.6,
    }),
    "Downloading kokoro-v1.0.int8.onnx (43%)...",
  );
  assert.equal(
    formatVoicePackProgress({
      status: "downloading",
      file: "voices-v1.0.bin",
      completed_bytes: 5 * 1024 * 1024,
      percent: null,
    }),
    "Downloading voices-v1.0.bin (5.0 MB)...",
  );
  assert.equal(
    formatVoicePackProgress({ status: "extracting", file: "piper_windows_amd64.zip" }),
    "Extracting piper_windows_amd64.zip...",
  );
  assert.equal(
    formatVoicePackProgress({ status: "installed" }),
    "Installed and ready.",
  );
  assert.equal(
    formatVoicePackProgress({ status: "error", file: "piper.zip" }),
    "Download failed (piper.zip).",
  );
});

test("summarizeSelectedVoice summarizes active and installed voice pack state", () => {
  assert.equal(
    summarizeSelectedVoice(FALLBACK_VOICE_PACKS, "builtin"),
    "Windows Built-in (SAPI5 — 0 MB)",
  );
  const withKokoro = FALLBACK_VOICE_PACKS.map((p) =>
    p.id === "kokoro_neural" ? { ...p, installed: true } : p,
  );
  assert.equal(
    summarizeSelectedVoice(withKokoro, "builtin"),
    "Kokoro Neural Voice Pack (Installed)",
  );
  const withPiper = FALLBACK_VOICE_PACKS.map((p) =>
    p.id === "piper_en_us" ? { ...p, installed: true } : p,
  );
  assert.equal(
    summarizeSelectedVoice(withPiper, "piper"),
    "Piper Fast Local Voice (Installed)",
  );
  assert.equal(
    summarizeSelectedVoice(FALLBACK_VOICE_PACKS, "piper"),
    "Windows Built-in (SAPI5 — 0 MB)",
  );
});
