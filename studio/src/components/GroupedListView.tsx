import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import type { GroupByOption, MemoryFrame, StreamGroup } from "../types";
import {
  formatCompactDate,
  formatKindLabel,
  formatSourceOrigin,
  formatStatusLabel,
} from "../humanize";
import { CodecMark } from "./CodecMark";

interface GroupedListViewProps {
  frames: MemoryFrame[];
  totalCount: number;
  serverGroups: StreamGroup[] | null;
  hasMore: boolean;
  loading: boolean;
  devMode: boolean;
  groupBy: GroupByOption;
  selectedFrameId: number | null;
  onSelectFrame: (frameId: number) => void;
  onFilterGop: (gopId: string) => void;
  onLoadMore: () => void;
  onResetFilters?: () => void;
}

function groupKeyFor(frame: MemoryFrame, groupBy: GroupByOption): string {
  if (groupBy === "gop") return frame.gop_id;
  if (groupBy === "kind") return formatKindLabel(frame.kind);
  if (groupBy === "status") return formatStatusLabel(frame.status, frame.trust);
  if (groupBy === "month") return (frame.event_time || frame.created_at).slice(0, 7);
  if (groupBy === "source") return formatSourceOrigin(frame.source);
  return "All memories";
}

export function GroupedListView({
  frames,
  totalCount,
  serverGroups,
  hasMore,
  loading,
  devMode,
  groupBy,
  selectedFrameId,
  onSelectFrame,
  onFilterGop,
  onLoadMore,
  onResetFilters,
}: GroupedListViewProps) {
  const [collapsed, setCollapsed] = useState<Set<string>>(() => new Set());
  const rowRefs = useRef<Map<number, HTMLDivElement>>(new Map());

  const groups = useMemo(() => {
    if (groupBy === "none") {
      return [{ key: "all", label: "All memories", count: totalCount, items: frames }];
    }
    const map = new Map<string, MemoryFrame[]>();
    for (const f of frames) {
      const k = groupKeyFor(f, groupBy);
      const list = map.get(k) ?? [];
      list.push(f);
      map.set(k, list);
    }
    const serverCounts = new Map((serverGroups ?? []).map((g) => [g.key, g.count]));
    return Array.from(map.entries()).map(([k, items]) => ({
      key: k,
      label: k,
      count: serverCounts.get(k) ?? items.length,
      items,
    }));
  }, [frames, groupBy, serverGroups, totalCount]);

  const visibleIds = useMemo(() => {
    const out: number[] = [];
    for (const g of groups) {
      if (collapsed.has(`${groupBy}:${g.key}`)) continue;
      for (const f of g.items) out.push(f.id);
    }
    return out;
  }, [groups, collapsed, groupBy]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key !== "j" && e.key !== "k" && e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      if (visibleIds.length === 0) return;
      e.preventDefault();
      const idx = selectedFrameId !== null ? visibleIds.indexOf(selectedFrameId) : -1;
      const delta = e.key === "j" || e.key === "ArrowDown" ? 1 : -1;
      const nextIdx =
        idx < 0 ? 0 : Math.max(0, Math.min(visibleIds.length - 1, idx + delta));
      const nextId = visibleIds[nextIdx];
      onSelectFrame(nextId);
      rowRefs.current.get(nextId)?.scrollIntoView({ block: "nearest" });
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [visibleIds, selectedFrameId, onSelectFrame]);

  function toggleGroup(key: string) {
    const fullKey = `${groupBy}:${key}`;
    setCollapsed((prev) => {
      const next = new Set(prev);
      if (next.has(fullKey)) next.delete(fullKey);
      else next.add(fullKey);
      return next;
    });
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
      <div className="list-scroll" style={{ padding: 0 }}>
        {loading && frames.length === 0 && (
          <div className="muted text-sm" style={{ padding: 24 }}>
            Loading memories…
          </div>
        )}

        {groups.map((g) => {
          const isCollapsed = collapsed.has(`${groupBy}:${g.key}`);
          const correctionCount = g.items.filter((x) => x.frame_type === "B").length;
          return (
            <div key={g.key}>
              {groupBy !== "none" && (
                <button
                  className="sticky-group-header"
                  aria-expanded={!isCollapsed}
                  onClick={() => toggleGroup(g.key)}
                >
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                    {isCollapsed ? <ChevronRight size={13} /> : <ChevronDown size={13} />}
                    <span>{g.label}</span>
                    <span className="tertiary tabular" style={{ fontWeight: 500 }}>
                      {g.count}
                    </span>
                  </span>
                  {correctionCount > 0 && (
                    <span className="tertiary text-xs" style={{ fontWeight: 400 }}>
                      {correctionCount} {correctionCount === 1 ? "correction" : "corrections"}
                    </span>
                  )}
                </button>
              )}

              {!isCollapsed &&
                g.items.map((f) => {
                  const selected = selectedFrameId === f.id;
                  const isSuperseded = f.status === "superseded";
                  const isAlwaysOn = f.in_l0 || f.pinned;
                  const dotColor =
                    f.trust === "quarantined"
                      ? "var(--danger-ink)"
                      : f.status === "candidate"
                        ? "var(--amber-dot)"
                        : f.frame_type === "B"
                          ? "var(--b-ink)"
                          : isAlwaysOn
                            ? "var(--accent-trace)"
                            : "var(--verified-ink)";

                  return (
                    <div
                      key={f.id}
                      ref={(el) => {
                        if (el) rowRefs.current.set(f.id, el);
                        else rowRefs.current.delete(f.id);
                      }}
                      className={`linear-row${selected ? " selected" : ""}${isSuperseded ? " dimmed" : ""}`}
                    >
                      <button
                        className="linear-row-main"
                        aria-current={selected ? "true" : undefined}
                        onClick={() => onSelectFrame(f.id)}
                      >
                        <span style={{ display: "inline-flex", alignItems: "center", paddingTop: 6 }}>
                          {devMode ? (
                            <CodecMark type={f.frame_type} />
                          ) : (
                            <span
                              className="dot"
                              style={{
                                background: isSuperseded ? "transparent" : dotColor,
                                border: isSuperseded ? "1px solid var(--text-tertiary)" : undefined,
                              }}
                            />
                          )}
                        </span>

                        <span
                          className="linear-row-text"
                          style={{ textDecoration: isSuperseded ? "line-through" : undefined }}
                        >
                          {f.display_text}
                        </span>
                      </button>

                      <div className="linear-row-right">
                        {f.trust === "quarantined" && (
                          <span className="mini-tag" style={{ color: "var(--danger-ink)" }}>
                            Quarantined
                          </span>
                        )}
                        {f.status === "candidate" && (
                          <span className="mini-tag" style={{ color: "var(--amber-ink)" }}>
                            Pending review
                          </span>
                        )}
                        {isAlwaysOn && f.status === "active" && (
                          <span className="mini-tag" style={{ color: "var(--accent-trace)" }}>
                            Always-on
                          </span>
                        )}
                        {f.frame_type === "B" && f.status === "active" && (
                          <span className="mini-tag" style={{ color: "var(--b-ink)" }}>
                            Correction
                          </span>
                        )}
                        {groupBy !== "gop" && (
                          <button
                            className="mini-tag linear-row-hide-sm"
                            onClick={() => onFilterGop(f.gop_id)}
                            title={`Filter by thread ${f.gop_id}`}
                          >
                            {f.gop_id}
                          </button>
                        )}
                        {groupBy !== "kind" && (
                          <span className="tertiary linear-row-hide-md">
                            {formatKindLabel(f.kind)}
                          </span>
                        )}
                        <span className="tabular">{formatCompactDate(f.event_time || f.created_at)}</span>
                        {devMode && <span className="mono">#{f.id}</span>}
                      </div>
                    </div>
                  );
                })}
            </div>
          );
        })}

        {frames.length === 0 && !loading && (
          <div style={{ padding: 28, display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="muted text-sm">No memories match these filters.</div>
            {onResetFilters && (
              <div>
                <button className="btn-ghost" onClick={onResetFilters}>
                  Reset filters
                </button>
              </div>
            )}
          </div>
        )}

        {hasMore && (
          <div style={{ padding: 14, display: "flex", justifyContent: "center" }}>
            <button className="btn-ghost" disabled={loading} onClick={onLoadMore}>
              {loading ? "Loading…" : `Load more (${totalCount - frames.length} remaining)`}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
