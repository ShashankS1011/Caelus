import React, { useMemo } from "react";
import { parseInlineTokens, parseMarkdownBlocks } from "./markdownParser";
import { parseMarkdownTableAt } from "../../utils/markdownTable";

interface MarkdownTextProps {
  content: string;
  compact?: boolean;
}

const renderInline = (text: string, keyPrefix: string): React.ReactNode[] =>
  parseInlineTokens(text).map((tok, idx) => {
    const key = `${keyPrefix}_${idx}`;
    switch (tok.type) {
      case "code":
        return (
          <code
            key={key}
            className="font-mono"
            style={{
              fontSize: "0.9em",
              padding: "1px 5px",
              borderRadius: "4px",
              background: "rgba(148, 163, 184, 0.16)",
              border: "1px solid rgba(148, 163, 184, 0.22)",
            }}
          >
            {tok.text}
          </code>
        );
      case "bold":
        return <strong key={key} style={{ fontWeight: 600 }}>{tok.text}</strong>;
      case "italic":
        return <em key={key}>{tok.text}</em>;
      case "strike":
        return <del key={key}>{tok.text}</del>;
      case "link":
        return (
          <a
            key={key}
            href={tok.href}
            target="_blank"
            rel="noopener noreferrer"
            style={{ color: "#60a5fa", textDecoration: "underline" }}
          >
            {tok.text}
          </a>
        );
      default:
        return <React.Fragment key={key}>{tok.text}</React.Fragment>;
    }
  });

const renderParagraphWithTables = (
  text: string,
  keyPrefix: string,
  compact: boolean,
): React.ReactNode => {
  if (!text.includes("|")) {
    return (
      <div key={keyPrefix} style={{ lineHeight: compact ? 1.4 : 1.6 }}>
        {renderInline(text, keyPrefix)}
      </div>
    );
  }
  const lines = text.split("\n");
  const segments: React.ReactNode[] = [];
  let paraBuf: string[] = [];
  let segIdx = 0;

  const flushPara = () => {
    if (paraBuf.length === 0) return;
    const pKey = `${keyPrefix}_p_${segIdx++}`;
    segments.push(
      <div key={pKey} style={{ lineHeight: compact ? 1.4 : 1.6 }}>
        {renderInline(paraBuf.join("\n"), pKey)}
      </div>,
    );
    paraBuf = [];
  };

  let i = 0;
  while (i < lines.length) {
    const parsed = parseMarkdownTableAt(lines, i);
    if (!parsed) {
      paraBuf.push(lines[i]);
      i += 1;
      continue;
    }
    flushPara();
    const tKey = `${keyPrefix}_tbl_${segIdx++}`;
    const cellBorder = "1px solid var(--border-subtle, rgba(148, 163, 184, 0.22))";
    const cellPad = compact ? "4px 8px" : "6px 10px";
    segments.push(
      <div
        key={tKey}
        style={{
          overflowX: "auto",
          maxWidth: "100%",
          whiteSpace: "normal",
        }}
      >
        <table
          style={{
            width: "100%",
            borderCollapse: "collapse",
            fontSize: compact ? "0.86em" : "0.92em",
            lineHeight: compact ? 1.35 : 1.45,
          }}
        >
          <thead>
            <tr style={{ background: "rgba(255, 255, 255, 0.05)" }}>
              {parsed.table.headers.map((header, hIdx) => (
                <th
                  key={`${tKey}_h_${hIdx}`}
                  style={{
                    border: cellBorder,
                    padding: cellPad,
                    textAlign: "left",
                    fontWeight: 600,
                    whiteSpace: "nowrap",
                  }}
                >
                  {renderInline(header, `${tKey}_h_${hIdx}`)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {parsed.table.rows.map((row, rIdx) => (
              <tr key={`${tKey}_r_${rIdx}`}>
                {row.map((cell, cIdx) => (
                  <td
                    key={`${tKey}_r_${rIdx}_c_${cIdx}`}
                    style={{
                      border: cellBorder,
                      padding: cellPad,
                      verticalAlign: "top",
                    }}
                  >
                    {renderInline(cell, `${tKey}_r_${rIdx}_c_${cIdx}`)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>,
    );
    i = parsed.endIndex + 1;
  }
  flushPara();

  if (segments.length === 1) return segments[0];
  return (
    <div key={keyPrefix} style={{ display: "flex", flexDirection: "column", gap: compact ? "4px" : "8px" }}>
      {segments}
    </div>
  );
};

/** Safe Markdown renderer using React elements only (zero dangerouslySetInnerHTML / raw HTML). */
export const MarkdownText: React.FC<MarkdownTextProps> = React.memo(({ content, compact = false }) => {
  const blocks = useMemo(() => parseMarkdownBlocks(content), [content]);
  if (blocks.length === 0) return null;
  const gap = compact ? "4px" : "8px";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap, whiteSpace: "pre-wrap" }}>
      {blocks.map((block, bIdx) => {
        const key = `md_${bIdx}`;
        switch (block.type) {
          case "heading": {
            const size =
              block.level === 1 ? "1.2em" : block.level === 2 ? "1.1em" : "1.02em";
            return (
              <div
                key={key}
                style={{
                  fontWeight: 650,
                  fontSize: compact ? "1.02em" : size,
                  lineHeight: 1.35,
                  marginTop: bIdx === 0 || compact ? 0 : "4px",
                }}
              >
                {renderInline(block.text, key)}
              </div>
            );
          }
          case "ul":
            return (
              <ul key={key} style={{ margin: 0, paddingLeft: compact ? "16px" : "20px", lineHeight: 1.55 }}>
                {block.items.map((item, iIdx) => (
                  <li key={`${key}_li_${iIdx}`}>{renderInline(item, `${key}_li_${iIdx}`)}</li>
                ))}
              </ul>
            );
          case "ol":
            return (
              <ol
                key={key}
                start={block.start}
                style={{ margin: 0, paddingLeft: compact ? "18px" : "22px", lineHeight: 1.55 }}
              >
                {block.items.map((item, iIdx) => (
                  <li key={`${key}_li_${iIdx}`}>{renderInline(item, `${key}_li_${iIdx}`)}</li>
                ))}
              </ol>
            );
          case "blockquote":
            return (
              <blockquote
                key={key}
                style={{
                  margin: 0,
                  paddingLeft: "10px",
                  borderLeft: "2px solid rgba(148, 163, 184, 0.45)",
                  opacity: 0.9,
                }}
              >
                {renderInline(block.text, key)}
              </blockquote>
            );
          case "code":
            return (
              <pre
                key={key}
                className="font-mono"
                style={{
                  margin: 0,
                  padding: compact ? "6px 8px" : "10px 12px",
                  borderRadius: "6px",
                  background: "rgba(15, 23, 42, 0.65)",
                  border: "1px solid rgba(148, 163, 184, 0.22)",
                  fontSize: compact ? "0.85em" : "0.88em",
                  lineHeight: 1.45,
                  overflowX: "auto",
                  whiteSpace: "pre",
                }}
              >
                <code>{block.text}</code>
              </pre>
            );
          default:
            return renderParagraphWithTables(block.text, key, compact);
        }
      })}
    </div>
  );
});
MarkdownText.displayName = "MarkdownText";
