interface SpanSpec {
  start?: number | null;
  end?: number | null;
  fallbackSpan?: string | null;
}

interface SpanTextProps {
  text: string;
  start?: number | null;
  end?: number | null;
  fallbackSpan?: string | null;
  spans?: SpanSpec[];
}

function resolveRange(text: string, spec: SpanSpec): [number, number] | null {
  let s = typeof spec.start === "number" && spec.start >= 0 ? spec.start : -1;
  let e = typeof spec.end === "number" && spec.end > s ? spec.end : -1;

  if (s < 0 && spec.fallbackSpan) {
    const idx = text.indexOf(spec.fallbackSpan);
    if (idx >= 0) {
      s = idx;
      e = idx + spec.fallbackSpan.length;
    }
  }
  if (s < 0 || e <= s || s >= text.length) return null;
  return [s, Math.min(e, text.length)];
}

export function SpanText({ text, start, end, fallbackSpan, spans }: SpanTextProps) {
  const specs: SpanSpec[] =
    spans && spans.length > 0 ? spans : [{ start, end, fallbackSpan }];

  const ranges = specs
    .map((sp) => resolveRange(text, sp))
    .filter((r): r is [number, number] => r !== null)
    .sort((a, b) => a[0] - b[0]);

  if (ranges.length === 0) {
    return <span>{text}</span>;
  }

  // Merge overlapping ranges so nested or adjacent spans render cleanly.
  const merged: [number, number][] = [];
  for (const [s, e] of ranges) {
    const last = merged[merged.length - 1];
    if (last && s <= last[1]) {
      last[1] = Math.max(last[1], e);
    } else {
      merged.push([s, e]);
    }
  }

  const parts: React.ReactNode[] = [];
  let cursor = 0;
  merged.forEach(([s, e], idx) => {
    if (s > cursor) {
      parts.push(text.slice(cursor, s));
    }
    parts.push(
      <mark key={idx} className="verbatim-span">
        {text.slice(s, e)}
      </mark>
    );
    cursor = e;
  });
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }

  return <span>{parts}</span>;
}
