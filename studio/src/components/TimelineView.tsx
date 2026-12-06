import { useMemo, useState } from "react";
import { Calendar, GitCommitHorizontal } from "lucide-react";
import type { MemoryFrame, TimelineBucketItem, TimelineResponse } from "../types";
import { formatKindLabel, formatShortDate } from "../humanize";
import { CodecMark } from "./CodecMark";

interface TimelineViewProps {
  timeline: TimelineResponse | null;
  bucketSize: "day" | "week" | "month";
  onBucketSizeChange: (b: "day" | "week" | "month") => void;
  frames: MemoryFrame[];
  totalCount: number;
  hasMore: boolean;
  loading: boolean;
  devMode: boolean;
  dateFrom: string | null;
  dateTo: string | null;
  selectedFrameId: number | null;
  onSelectDateRange: (from: string | null, to: string | null) => void;
  onSelectFrame: (frameId: number) => void;
  onFilterGop: (gopId: string) => void;
  onLoadMore: () => void;
}

export function TimelineView({
  timeline,
  bucketSize,
  onBucketSizeChange,
  frames,
  totalCount,
  hasMore,
  loading,
  devMode,
  dateFrom,
  dateTo,
  selectedFrameId,
  onSelectDateRange,
  onSelectFrame,
  onFilterGop,
  onLoadMore,
}: TimelineViewProps) {
  const [hoveredBucket, setHoveredBucket] = useState<TimelineBucketItem | null>(null);

  const buckets = timeline?.buckets ?? [];
  const maxTotal = useMemo(
    () => Math.max(1, ...buckets.map((b) => b.i_count + b.p_count + b.b_count)),
    [buckets]
  );

  const dayGroups = useMemo(() => {
    const map = new Map<string, MemoryFrame[]>();
    for (const f of frames) {
      const dayKey = (f.event_time || f.created_at).slice(0, 10);
      const list = map.get(dayKey) ?? [];
      list.push(f);
      map.set(dayKey, list);
    }
    return Array.from(map.entries()).map(([day, items]) => ({
      day,
      label: formatShortDate(day),
      items,
    }));
  }, [frames]);

  const svgWidth = 760;
  const svgHeight = 104;
  const padLeft = 10;
  const padRight = 10;
  const padTop = 8;
  const padBottom = 22;
  const plotW = svgWidth - padLeft - padRight;
  const plotH = svgHeight - padTop - padBottom;
  const barSlot = buckets.length > 0 ? plotW / buckets.length : plotW;
  const barW = Math.max(5, Math.min(34, barSlot - 4));

  function isBucketSelected(b: TimelineBucketItem): boolean {
    return dateFrom === b.date_from && dateTo === b.date_to;
  }

  function handleBucketClick(b: TimelineBucketItem) {
    if (isBucketSelected(b)) {
      onSelectDateRange(null, null);
    } else {
      onSelectDateRange(b.date_from, b.date_to);
    }
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
      {/* Activity Histogram */}
      <div className="timeline-histogram">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 14 }} className="text-xs">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
              <Calendar size={13} color="var(--text-tertiary)" />
              Activity
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 10 }} className="muted">
              <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <span className="dot" style={{ background: "var(--accent-trace)" }} />
                New
              </span>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <span className="dot" style={{ background: "var(--verified-ink)" }} />
                Updates
              </span>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <span className="dot" style={{ background: "var(--b-ink)" }} />
                Corrections
              </span>
            </span>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            {hoveredBucket && (
              <span className="tabular muted text-xs">
                <strong>{hoveredBucket.key}</strong> · {hoveredBucket.total} total (
                {hoveredBucket.i_count} new, {hoveredBucket.p_count} updates,{" "}
                {hoveredBucket.b_count} corrections)
              </span>
            )}
            <div className="seg-group" role="group" aria-label="Time bucket">
              {(["day", "week", "month"] as const).map((b) => (
                <button
                  key={b}
                  className={`seg-btn${bucketSize === b ? " active" : ""}`}
                  aria-pressed={bucketSize === b}
                  onClick={() => onBucketSizeChange(b)}
                >
                  {b === "day" ? "Day" : b === "week" ? "Week" : "Month"}
                </button>
              ))}
            </div>
          </div>
        </div>

        {buckets.length > 0 ? (
          <svg
            viewBox={`0 0 ${svgWidth} ${svgHeight}`}
            style={{ width: "100%", height: 108, display: "block", overflow: "visible" }}
            role="group"
            aria-label="Memory activity by time period"
          >
            <line
              x1={padLeft}
              y1={padTop + plotH}
              x2={svgWidth - padRight}
              y2={padTop + plotH}
              stroke="var(--border-hairline)"
              strokeWidth="1"
            />
            {buckets.map((b, idx) => {
              const cx = padLeft + idx * barSlot + barSlot / 2;
              const x = cx - barW / 2;
              const hI = (b.i_count / maxTotal) * plotH;
              const hP = (b.p_count / maxTotal) * plotH;
              const hB = (b.b_count / maxTotal) * plotH;
              const yI = padTop + plotH - hI;
              const yP = yI - hP;
              const yB = yP - hB;
              const selected = isBucketSelected(b);
              const anySelected = Boolean(dateFrom || dateTo);
              const opacity = anySelected && !selected ? 0.35 : 0.92;
              const showTick =
                buckets.length <= 10 ||
                idx === 0 ||
                idx === buckets.length - 1 ||
                idx % Math.ceil(buckets.length / 8) === 0;

              return (
                <g
                  key={b.key}
                  role="button"
                  tabIndex={0}
                  aria-pressed={selected}
                  aria-label={`${b.key}: ${b.total} memories (${b.i_count} new, ${b.p_count} updates, ${b.b_count} corrections)`}
                  style={{ cursor: "pointer" }}
                  onMouseEnter={() => setHoveredBucket(b)}
                  onMouseLeave={() => setHoveredBucket(null)}
                  onFocus={() => setHoveredBucket(b)}
                  onBlur={() => setHoveredBucket(null)}
                  onClick={() => handleBucketClick(b)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      handleBucketClick(b);
                    }
                  }}
                >
                  <rect
                    x={padLeft + idx * barSlot}
                    y={padTop}
                    width={barSlot}
                    height={plotH + padBottom}
                    fill="transparent"
                  />
                  {selected && (
                    <rect
                      x={x - 3}
                      y={padTop}
                      width={barW + 6}
                      height={plotH}
                      rx={4}
                      fill="var(--accent-wash)"
                    />
                  )}
                  {hI > 0 && (
                    <rect
                      x={x}
                      y={yI}
                      width={barW}
                      height={Math.max(2, hI)}
                      rx={1.5}
                      fill="var(--accent-trace)"
                      opacity={opacity}
                    />
                  )}
                  {hP > 0 && (
                    <rect
                      x={x}
                      y={yP}
                      width={barW}
                      height={Math.max(2, hP)}
                      rx={1.5}
                      fill="var(--verified-ink)"
                      opacity={opacity}
                    />
                  )}
                  {hB > 0 && (
                    <rect
                      x={x}
                      y={yB}
                      width={barW}
                      height={Math.max(2, hB)}
                      rx={1.5}
                      fill="var(--b-ink)"
                      opacity={opacity}
                    />
                  )}
                  {showTick && (
                    <text
                      x={cx}
                      y={svgHeight - 4}
                      textAnchor="middle"
                      fontSize="11"
                      fill={selected ? "var(--accent-trace)" : "var(--text-tertiary)"}
                      fontWeight={selected ? "600" : "400"}
                    >
                      {b.key.length > 7 ? b.key.slice(5) : b.key}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        ) : (
          <div className="muted text-xs" style={{ padding: "12px 0" }}>
            {loading ? "Loading timeline…" : "No activity for these filters."}
          </div>
        )}
      </div>

      {/* Chronological Feed */}
      <div className="timeline-scroll">
        {dayGroups.map((g) => (
          <div key={g.day} className="timeline-day-group">
            <div className="timeline-day-label">
              <span>{g.label}</span>
              <span className="tertiary tabular" style={{ marginLeft: 8, fontWeight: 400 }}>
                {g.items.length}
              </span>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {g.items.map((f) => {
                const selected = selectedFrameId === f.id;
                const isSuperseded = f.status === "superseded";
                const isCorrection = f.frame_type === "B";
                return (
                  <div
                    key={f.id}
                    className={`history-item${selected ? " current" : ""}${isSuperseded ? " old" : ""}`}
                    style={{ flexDirection: "column", alignItems: "stretch", gap: 6, cursor: "default" }}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: 7 }} className="text-xs">
                        {devMode ? (
                          <CodecMark type={f.frame_type} />
                        ) : isCorrection ? (
                          <GitCommitHorizontal size={13} color="var(--b-ink)" />
                        ) : (
                          <span
                            className="dot"
                            style={{
                              background: isSuperseded
                                ? "var(--text-tertiary)"
                                : f.in_l0 || f.pinned
                                  ? "var(--accent-trace)"
                                  : "var(--verified-ink)",
                            }}
                          />
                        )}
                        <span
                          style={{
                            fontWeight: 500,
                            color: isCorrection
                              ? "var(--b-ink)"
                              : isSuperseded
                                ? "var(--text-tertiary)"
                                : "var(--text-secondary)",
                          }}
                        >
                          {isCorrection
                            ? "Correction"
                            : isSuperseded
                              ? "Replaced"
                              : formatKindLabel(f.kind)}
                        </span>
                        <button
                          className="mini-tag"
                          onClick={() => onFilterGop(f.gop_id)}
                          title={`Filter by thread ${f.gop_id}`}
                        >
                          {f.gop_id}
                        </button>
                      </div>
                      <span className="tertiary tabular text-xs">
                        {(f.entity_count ?? 0) > 0 ? `${f.entity_count} topics` : ""}
                        {devMode ? ` · #${f.id}` : ""}
                      </span>
                    </div>

                    <button
                      style={{
                        border: "none",
                        background: "transparent",
                        padding: 0,
                        textAlign: "left",
                        cursor: "pointer",
                        fontFamily: "inherit",
                        fontWeight: 500,
                        color: "var(--text-primary)",
                        textDecoration: isSuperseded ? "line-through" : undefined,
                      }}
                      className="text-base"
                      onClick={() => onSelectFrame(f.id)}
                    >
                      {f.display_text}
                    </button>

                    {f.b_correction?.description && (
                      <div className="recessed-well text-xs" style={{ padding: "6px 10px", color: "var(--b-ink)" }}>
                        <strong>Change:</strong> {f.b_correction.description}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        ))}

        {frames.length === 0 && !loading && (
          <div className="muted text-sm" style={{ padding: 12 }}>
            No memories in this time range.
          </div>
        )}

        {hasMore && (
          <div style={{ display: "flex", justifyContent: "center", paddingTop: 6 }}>
            <button className="btn-ghost" disabled={loading} onClick={onLoadMore}>
              {loading ? "Loading…" : `Load more (${totalCount - frames.length} remaining)`}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
