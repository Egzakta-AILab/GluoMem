import { useEffect, useState } from "react";
import { AlertTriangle, FileText, Filter, MessageSquare, Terminal, Trash2 } from "lucide-react";
import type {
  BlastRadiusResponse,
  Scope,
  SourceDetailResponse,
  SourceEventItem,
} from "../types";
import { studioApi } from "../api";
import {
  formatCompactDate,
  formatKindLabel,
  formatShortDate,
  formatSourceType,
  formatStatusLabel,
} from "../humanize";
import { SpanText } from "./SpanText";

interface SourcesViewProps {
  scope: Scope;
  readOnly: boolean;
  initialEventId?: number | null;
  onSelectFrame: (frameId: number) => void;
  onFilterBySource: (sourceRef: string) => void;
  onMutated: () => void;
}

type SourceFilterTab = "all" | "chat_turn" | "document" | "tool_output" | "retracted";

function sourceIcon(type: string) {
  if (type === "chat_turn") return <MessageSquare size={13} color="var(--accent-trace)" />;
  if (type === "tool_output") return <Terminal size={13} color="var(--verified-ink)" />;
  return <FileText size={13} color="var(--text-secondary)" />;
}

export function SourcesView({
  scope,
  readOnly,
  initialEventId,
  onSelectFrame,
  onFilterBySource,
  onMutated,
}: SourcesViewProps) {
  const [tab, setTab] = useState<SourceFilterTab>("all");
  const [search, setSearch] = useState("");
  const [events, setEvents] = useState<SourceEventItem[]>([]);
  const [totalEvents, setTotalEvents] = useState(0);
  const [selectedId, setSelectedId] = useState<number | null>(initialEventId ?? null);
  const [detail, setDetail] = useState<SourceDetailResponse | null>(null);
  const [loadingList, setLoadingList] = useState(false);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [listError, setListError] = useState<string | null>(null);
  const [blast, setBlast] = useState<BlastRadiusResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ tone: "success" | "error"; text: string } | null>(null);

  useEffect(() => {
    if (initialEventId) setSelectedId(initialEventId);
  }, [initialEventId]);

  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setLoadingList(true);
      setListError(null);
      studioApi
        .getStream<SourceEventItem>(scope, "events", {
          q: search.trim() || undefined,
          sourceType: tab !== "all" && tab !== "retracted" ? tab : undefined,
          limit: 80,
          signal: controller.signal,
        })
        .then((res) => {
          const items = tab === "retracted" ? res.items.filter((e) => e.retracted) : res.items;
          setEvents(items);
          setTotalEvents(tab === "retracted" ? items.length : res.total_count);
          setSelectedId((prev) => {
            if (prev && items.some((x) => x.id === prev)) return prev;
            return items[0]?.id ?? null;
          });
        })
        .catch((e) => {
          if (!controller.signal.aborted) {
            setListError(e instanceof Error ? e.message : "Could not load sources.");
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) setLoadingList(false);
        });
    }, 150);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [scope, search, tab]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoadingDetail(true);
    setBlast(null);
    setNotice(null);
    studioApi
      .getSourceDetail(scope, selectedId)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((e) => {
        if (!cancelled) {
          setDetail(null);
          setNotice({
            tone: "error",
            text: e instanceof Error ? e.message : "Could not load source transcript.",
          });
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [scope, selectedId]);

  async function handlePreviewRetract() {
    if (!detail) return;
    setBusy(true);
    setNotice(null);
    try {
      const b = await studioApi.previewBlastRadius(scope, {
        action: "retract_source",
        source_ref: detail.event.source_ref,
      });
      setBlast(b);
    } catch (e) {
      setNotice({
        tone: "error",
        text: e instanceof Error ? e.message : "Could not preview source deletion.",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleConfirmRetract() {
    if (!detail) return;
    setBusy(true);
    setNotice(null);
    try {
      await studioApi.retractSource(scope, detail.event.source_ref);
      setBlast(null);
      setNotice({
        tone: "success",
        text: `Deleted "${detail.event.source_ref}" and erased derived memories.`,
      });
      onMutated();
      const updated = await studioApi.getSourceDetail(scope, detail.event.id);
      setDetail(updated);
    } catch (e) {
      setNotice({
        tone: "error",
        text: e instanceof Error ? e.message : "Could not delete source.",
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="split-workspace">
      {/* Left: Source list */}
      <div className="list-column" style={{ maxWidth: 400 }}>
        <div className="list-column-header">
          <input
            className="text-input"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            aria-label="Filter sources"
            placeholder="Filter chats, docs, or tool logs..."
          />
          <div className="filter-strip">
            {(
              [
                ["all", "All"],
                ["chat_turn", "Chats"],
                ["document", "Docs"],
                ["tool_output", "Tools"],
                ["retracted", "Deleted"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                className={`filter-chip${tab === key ? " active" : ""}`}
                aria-pressed={tab === key}
                onClick={() => setTab(key)}
              >
                {label}
              </button>
            ))}
            <span className="tertiary tabular text-xs" style={{ marginLeft: "auto" }}>
              {totalEvents}
            </span>
          </div>
        </div>

        <div className="list-scroll" style={{ padding: 0 }}>
          {listError && (
            <div role="alert" className="notice-bar error" style={{ margin: 12 }}>
              {listError}
            </div>
          )}
          {loadingList && events.length === 0 && (
            <div className="muted text-sm" style={{ padding: 20 }}>
              Loading sources…
            </div>
          )}
          {events.map((ev) => {
            const selected = ev.id === selectedId;
            return (
              <button
                key={ev.id}
                className={`memory-row${selected ? " selected" : ""}${ev.retracted ? " dimmed" : ""}`}
                onClick={() => setSelectedId(ev.id)}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                    width: "100%",
                  }}
                >
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                    {sourceIcon(ev.source_type)}
                    <span
                      className="mono text-xs"
                      style={{
                        fontWeight: 500,
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {ev.source_ref}
                    </span>
                  </span>
                  <span className="tertiary tabular text-xs" style={{ whiteSpace: "nowrap" }}>
                    {formatCompactDate(ev.created_at)}
                  </span>
                </div>
                <div className="memory-row-meta tabular">
                  <span>{formatSourceType(ev.source_type)}</span>
                  <span>·</span>
                  <span>
                    {ev.frame_count ?? 0} {(ev.frame_count ?? 0) === 1 ? "memory" : "memories"}
                  </span>
                  {ev.turn_count && ev.turn_count > 1 && (
                    <>
                      <span>·</span>
                      <span>{ev.turn_count} turns</span>
                    </>
                  )}
                  {(ev.conflict_count ?? 0) > 0 && (
                    <span style={{ color: "var(--amber-ink)", fontWeight: 500 }}>
                      · {ev.conflict_count} {ev.conflict_count === 1 ? "conflict" : "conflicts"}
                    </span>
                  )}
                  {ev.retracted && (
                    <span style={{ color: "var(--danger-ink)", fontWeight: 500 }}>· Deleted</span>
                  )}
                </div>
              </button>
            );
          })}
          {events.length === 0 && !loadingList && !listError && (
            <div className="muted text-sm" style={{ padding: 20 }}>
              No sources match this filter.
            </div>
          )}
        </div>
      </div>

      {/* Right: Annotated transcript & extracted memories */}
      <div className="story-column">
        {loadingDetail && !detail ? (
          <div className="muted text-sm">Loading source transcript…</div>
        ) : detail ? (
          <div className="story-inner">
            <div className="story-hero">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 10,
                  flexWrap: "wrap",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                  {sourceIcon(detail.event.source_type)}
                  <h1 className="step-title mono" style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                    {detail.event.source_ref}
                  </h1>
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <button
                    className="btn-ghost"
                    onClick={() => onFilterBySource(detail.event.source_ref)}
                  >
                    <Filter size={13} />
                    Show memories from source
                  </button>
                  {!readOnly && !detail.event.retracted && (
                    <button
                      className="btn-danger-ghost"
                      disabled={busy}
                      onClick={handlePreviewRetract}
                    >
                      <Trash2 size={13} />
                      Delete source
                    </button>
                  )}
                </div>
              </div>
              <div className="step-subtitle tabular">
                {formatSourceType(detail.event.source_type)} ·{" "}
                {formatShortDate(detail.event.created_at)} · {detail.turns.length}{" "}
                {detail.turns.length === 1 ? "turn" : "turns"} · {detail.frames.length}{" "}
                {detail.frames.length === 1 ? "memory" : "memories"}
                {detail.event.retracted ? " · Deleted" : ""}
              </div>
            </div>

            {notice && (
              <div role={notice.tone === "error" ? "alert" : "status"} className={`notice-bar ${notice.tone}`}>
                <span>{notice.text}</span>
              </div>
            )}

            {blast && (
              <div
                role="alert"
                className="surface-box"
                style={{ borderColor: "var(--danger-ink)", display: "flex", flexDirection: "column", gap: 10 }}
              >
                <div
                  className="text-sm"
                  style={{ display: "flex", alignItems: "center", gap: 7, color: "var(--danger-ink)", fontWeight: 600 }}
                >
                  <AlertTriangle size={14} />
                  Deleting this source erases {blast.affected_frames.length}{" "}
                  {blast.affected_frames.length === 1 ? "memory" : "memories"}
                </div>
                <div className="step-subtitle tabular">
                  {blast.retained_frame_ids.length > 0 &&
                    `${blast.retained_frame_ids.length} multi-source memories stay intact. `}
                  {blast.orphaned_kg_entities.length > 0 &&
                    `${blast.orphaned_kg_entities.length} topic link(s) will retire. `}
                  Re-importing this file will be blocked.
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <button className="btn-danger-ghost" disabled={busy} onClick={handleConfirmRetract}>
                    Delete source
                  </button>
                  <button className="btn-ghost" onClick={() => setBlast(null)}>
                    Cancel
                  </button>
                </div>
              </div>
            )}

            {/* Source Transcript */}
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <h2 className="step-title">Source transcript</h2>
              <div className="quote-box">
                {detail.turns.length === 0 ? (
                  <div className="muted text-sm">
                    Source text was redacted or no transcript turns were stored.
                  </div>
                ) : (
                  detail.turns.map((turn) => {
                    const matchedProvs = detail.provenance.filter(
                      (p) =>
                        (p.message_id && turn.message_id && p.message_id === turn.message_id) ||
                        (!p.message_id && detail.turns.length === 1)
                    );
                    const spanSpecs = matchedProvs.map((p) => ({
                      start: p.span_start,
                      end: p.span_end,
                      fallbackSpan: p.verbatim_span,
                    }));
                    return (
                      <div
                        key={turn.id}
                        style={{
                          paddingBottom: detail.turns.length > 1 ? 10 : 0,
                          borderBottom:
                            detail.turns.length > 1 ? "1px solid var(--border-hairline)" : undefined,
                          display: "flex",
                          flexDirection: "column",
                          gap: 6,
                        }}
                      >
                        <div className="turn-line">
                          <span className="turn-speaker">{turn.role}</span>
                          <SpanText text={turn.content} spans={spanSpecs} />
                        </div>
                        {matchedProvs.length > 0 && (
                          <div style={{ display: "flex", flexWrap: "wrap", gap: 6, paddingLeft: 74 }}>
                            {matchedProvs.map((p) => {
                              const frame = detail.frames.find((f) => f.id === p.frame_id);
                              if (!frame) return null;
                              return (
                                <button
                                  key={p.id}
                                  className="topic-pill"
                                  onClick={() => onSelectFrame(frame.id)}
                                >
                                  → {frame.display_text.slice(0, 56)}
                                  {frame.display_text.length > 56 ? "…" : ""}
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
            </div>

            {/* Derived memories */}
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <h2 className="step-title tabular">
                Extracted memories ({detail.frames.length})
              </h2>
              {detail.frames.length === 0 ? (
                <div className="surface-box muted text-sm">
                  No memories remain linked to this source.
                </div>
              ) : (
                detail.frames.map((f) => (
                  <button
                    key={f.id}
                    className={`history-item${f.status === "superseded" ? " old" : ""}`}
                    onClick={() => onSelectFrame(f.id)}
                  >
                    <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                      <span className="text-base" style={{ fontWeight: 500 }}>
                        {f.display_text}
                      </span>
                      <span className="step-subtitle">
                        {formatKindLabel(f.kind)} · {f.gop_id} ·{" "}
                        {formatStatusLabel(f.status, f.trust)}
                      </span>
                    </div>
                    <span className="tertiary text-xs" style={{ whiteSpace: "nowrap" }}>
                      Inspect →
                    </span>
                  </button>
                ))
              )}
            </div>
          </div>
        ) : (
          <div className="muted text-sm" style={{ paddingTop: 24 }}>
            Select a source to inspect its transcript and extracted memories.
          </div>
        )}
      </div>
    </div>
  );
}
