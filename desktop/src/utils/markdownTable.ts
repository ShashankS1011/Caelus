export interface ParsedMarkdownTable {
  headers: string[];
  rows: string[][];
}

const TABLE_SEP_CELL_RE = /^:?-{1,}:?$/;
const BTW_PREFIX_RE = /^\/btw(?:\s+(.*))?$/is;

/** Splits a GFM pipe-table row on unescaped '|' delimiters and trims each cell. */
export function splitTableCells(line: string): string[] {
  let raw = (line || "").trim();
  if (raw.startsWith("|")) raw = raw.slice(1);
  if (raw.endsWith("|") && !raw.endsWith("\\|")) raw = raw.slice(0, -1);

  const cells: string[] = [];
  let buf = "";
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (ch === "\\" && i + 1 < raw.length && raw[i + 1] === "|") {
      buf += "|";
      i += 1;
      continue;
    }
    if (ch === "|") {
      cells.push(buf.trim());
      buf = "";
      continue;
    }
    buf += ch;
  }
  cells.push(buf.trim());
  return cells;
}

/** Returns true for GFM separator lines such as `| --- | :---: | ---: |` or `---|---|---`. */
export function isTableSeparatorLine(line: string): boolean {
  if (!line || !line.includes("|")) return false;
  const cells = splitTableCells(line);
  return cells.length >= 1 && cells.every((cell) => TABLE_SEP_CELL_RE.test(cell));
}

/** Parses a contiguous GFM pipe table starting at `startIndex`, or returns null if invalid. */
export function parseMarkdownTableAt(
  lines: string[],
  startIndex: number,
): { table: ParsedMarkdownTable; endIndex: number } | null {
  if (startIndex < 0 || startIndex + 1 >= lines.length) return null;
  const headerLine = lines[startIndex];
  const sepLine = lines[startIndex + 1];
  if (!headerLine || !headerLine.includes("|") || !isTableSeparatorLine(sepLine)) {
    return null;
  }

  const headers = splitTableCells(headerLine);
  const sepCells = splitTableCells(sepLine);
  if (headers.length < 2 || sepCells.length !== headers.length) return null;

  const rows: string[][] = [];
  let idx = startIndex + 2;
  while (idx < lines.length && lines[idx].trim() !== "" && lines[idx].includes("|")) {
    const cells = splitTableCells(lines[idx]);
    const normalized = cells.slice(0, headers.length);
    while (normalized.length < headers.length) normalized.push("");
    rows.push(normalized);
    idx += 1;
  }

  return {
    table: { headers, rows },
    endIndex: idx - 1,
  };
}

/** Parses a floating Orb prompt; only explicit `/btw` requests run ephemerally. */
export function parseCompanionPrompt(rawInput: string): { text: string; ephemeral: boolean } {
  const trimmed = (rawInput || "").trim();
  const match = BTW_PREFIX_RE.exec(trimmed);
  if (!match) {
    return { text: trimmed, ephemeral: false };
  }
  return { text: (match[1] || "").trim(), ephemeral: true };
}
