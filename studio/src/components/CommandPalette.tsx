import { useEffect, useMemo, useRef, useState } from "react";
import { FileText, Network, Search } from "lucide-react";
import type { AnchorType, KgEntity, MemoryFrame, Scope, SourceEventItem } from "../types";
import { studioApi } from "../api";
import { formatEntityType, formatKindLabel } from "../humanize";

interface CommandPaletteProps {
  scope: Scope;
  onClose: () => void;
  onAnchor: (type: AnchorType, id: string) => void;
  onTraceQuery: (q: string) => void;
}

type PaletteEntry =
  | { kind: "recall"; key: string; query: string }
  | { kind: "frame"; key: string; frame: MemoryFrame }
  | { kind: "entity"; key: string; entity: KgEntity }
  | { kind: "event"; key: string; event: SourceEventItem };

export function CommandPalette({ scope, onClose, onAnchor, onTraceQuery }: CommandPaletteProps) {
  const [q, setQ] = useState("");
  const [frames, setFrames] = useState<MemoryFrame[]>([]);
  const [entities, setEntities] = useState<KgEntity[]>([]);
  const [events, setEvents] = useState<SourceEventItem[]>([]);
  const [activeIdx, setActiveIdx] = useState(0);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    return () => {
      previousFocusRef.current?.focus();
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      Promise.all([
        studioApi.getStream<MemoryFrame>(scope, "frames", {
          q: q.trim() || undefined,
          limit: 6,
          signal: controller.signal,
        }),
        studioApi.getStream<KgEntity>(scope, "entities", {
          q: q.trim() || undefined,
          limit: 5,
          signal: controller.signal,
        }),
        studioApi.getStream<SourceEventItem>(scope, "events", {
          q: q.trim() || undefined,
          limit: 4,
          signal: controller.signal,
        }),
      ])
        .then(([fRes, eRes, sRes]) => {
          setFrames(fRes.items);
          setEntities(eRes.items);
          setEvents(sRes.items);
          setActiveIdx(0);
        })
        .catch(() => {});
    }, 140);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [scope, q]);

  const entries = useMemo<PaletteEntry[]>(() => {
    const list: PaletteEntry[] = [];
    if (q.trim()) {
      list.push({ kind: "recall", key: "recall", query: q.trim() });
    }
    for (const f of frames) list.push({ kind: "frame", key: `f-${f.id}`, frame: f });
    for (const ent of entities) list.push({ kind: "entity", key: `e-${ent.id}`, entity: ent });
    for (const ev of events) list.push({ kind: "event", key: `s-${ev.id}`, event: ev });
    return list;
  }, [q, frames, entities, events]);

  function selectEntry(entry: PaletteEntry) {
    if (entry.kind === "recall") {
      onTraceQuery(entry.query);
    } else if (entry.kind === "frame") {
      onAnchor("frame", String(entry.frame.id));
    } else if (entry.kind === "entity") {
      onAnchor("entity", String(entry.entity.id));
    } else {
      onAnchor("event", String(entry.event.id));
    }
    onClose();
  }

  return (
    <div className="cmd-backdrop" onClick={onClose}>
      <div
        className="cmd-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="Quick jump"
        onClick={(e) => e.stopPropagation()}
      >
        <input
          autoFocus
          className="cmd-input"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          aria-label="Jump to memory, topic, or source"
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              onClose();
            } else if (e.key === "ArrowDown") {
              e.preventDefault();
              setActiveIdx((i) => Math.min(Math.max(0, entries.length - 1), i + 1));
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setActiveIdx((i) => Math.max(0, i - 1));
            } else if (e.key === "Enter") {
              e.preventDefault();
              const target = entries[activeIdx];
              if (target) selectEntry(target);
              else if (q.trim()) {
                onTraceQuery(q.trim());
                onClose();
              }
            }
          }}
          placeholder="Jump to a memory, topic, or source..."
        />
        <div style={{ overflowY: "auto", maxHeight: "54vh" }}>
          {entries.map((entry, idx) => {
            const selected = idx === activeIdx;
            if (entry.kind === "recall") {
              return (
                <button
                  key={entry.key}
                  className={`memory-row${selected ? " selected" : ""}`}
                  onMouseEnter={() => setActiveIdx(idx)}
                  onClick={() => selectEntry(entry)}
                >
                  <div
                    className="text-sm"
                    style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--accent-trace)", fontWeight: 500 }}
                  >
                    <Search size={13} />
                    <span>Run Recall Lab for &ldquo;{entry.query}&rdquo;</span>
                  </div>
                </button>
              );
            }
            if (entry.kind === "frame") {
              return (
                <button
                  key={entry.key}
                  className={`memory-row${selected ? " selected" : ""}`}
                  onMouseEnter={() => setActiveIdx(idx)}
                  onClick={() => selectEntry(entry)}
                >
                  <div className="memory-row-title">{entry.frame.display_text}</div>
                  <div className="memory-row-meta">
                    <span>{formatKindLabel(entry.frame.kind)}</span>
                    <span>·</span>
                    <span>{entry.frame.gop_id}</span>
                  </div>
                </button>
              );
            }
            if (entry.kind === "entity") {
              return (
                <button
                  key={entry.key}
                  className={`memory-row${selected ? " selected" : ""}`}
                  onMouseEnter={() => setActiveIdx(idx)}
                  onClick={() => selectEntry(entry)}
                >
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      width: "100%",
                    }}
                  >
                    <span className="memory-row-title" style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                      <Network size={13} color="var(--accent-trace)" />
                      {entry.entity.name}
                    </span>
                    <span className="tertiary text-xs">
                      Topic · {formatEntityType(entry.entity.entity_type)}
                    </span>
                  </div>
                </button>
              );
            }
            return (
              <button
                key={entry.key}
                className={`memory-row${selected ? " selected" : ""}`}
                onMouseEnter={() => setActiveIdx(idx)}
                onClick={() => selectEntry(entry)}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    width: "100%",
                  }}
                >
                  <span
                    className="memory-row-title mono text-xs"
                    style={{ display: "inline-flex", alignItems: "center", gap: 7 }}
                  >
                    <FileText size={13} color="var(--text-tertiary)" />
                    {entry.event.source_ref}
                  </span>
                  <span className="tertiary text-xs tabular">
                    Source · {entry.event.frame_count ?? 0} memories
                  </span>
                </div>
              </button>
            );
          })}
          {entries.length === 0 && (
            <div className="muted text-sm" style={{ padding: 18 }}>
              No matching memories, topics, or sources.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
