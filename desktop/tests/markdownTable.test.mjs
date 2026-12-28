import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const modPath = path.resolve(__dirname, "../src/utils/markdownTable.ts");

function loadMarkdownTable() {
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
  isTableSeparatorLine,
  splitTableCells,
  parseMarkdownTableAt,
  parseCompanionPrompt,
} = loadMarkdownTable();

test("parseCompanionPrompt keeps normal prompts non-ephemeral and gates /btw strictly", () => {
  assert.deepEqual(parseCompanionPrompt("scroll down"), { text: "scroll down", ephemeral: false });
  assert.deepEqual(parseCompanionPrompt("  open notepad  "), { text: "open notepad", ephemeral: false });
  assert.deepEqual(parseCompanionPrompt("/btw what is 2+2"), { text: "what is 2+2", ephemeral: true });
  assert.deepEqual(parseCompanionPrompt("  /BTW   quick note  "), { text: "quick note", ephemeral: true });
  assert.deepEqual(parseCompanionPrompt("/btw"), { text: "", ephemeral: true });
  assert.deepEqual(parseCompanionPrompt("/btwsomething"), { text: "/btwsomething", ephemeral: false });
});

test("isTableSeparatorLine and splitTableCells handle standard and escaped pipes", () => {
  assert.equal(isTableSeparatorLine("| --- | :---: | ---: |"), true);
  assert.equal(isTableSeparatorLine("---|---|---"), true);
  assert.equal(isTableSeparatorLine("| a | b |"), false);
  assert.equal(isTableSeparatorLine("---"), false);
  assert.deepEqual(splitTableCells("| A | B \\| C | D |"), ["A", "B | C", "D"]);
});

test("parseMarkdownTableAt parses GFM tables, normalizes row widths, and rejects non-tables", () => {
  const lines = [
    "Comparison:",
    "| Metric | Piper TTS | Kokoro ONNX |",
    "| --- | :---: | ---: |",
    "| Size | 86 MB | 136 MB |",
    "| Runtime | CPU |",
    "| Latency | Low | Medium | Extra |",
    "After table.",
  ];
  const parsed = parseMarkdownTableAt(lines, 1);
  assert.deepEqual(parsed, {
    table: {
      headers: ["Metric", "Piper TTS", "Kokoro ONNX"],
      rows: [
        ["Size", "86 MB", "136 MB"],
        ["Runtime", "CPU", ""],
        ["Latency", "Low", "Medium"],
      ],
    },
    endIndex: 5,
  });

  assert.equal(parseMarkdownTableAt(lines, 0), null);
  assert.equal(parseMarkdownTableAt(["| only | one |", "not a separator"], 0), null);
  assert.equal(parseMarkdownTableAt(["| single |", "| --- |"], 0), null);
});
