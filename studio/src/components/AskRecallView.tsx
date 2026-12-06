import { useMemo, useState } from "react";
import { ArrowRight, Check, ChevronDown, ChevronRight, RefreshCw, Search } from "lucide-react";
import type {
  AnchorType,
  MemoryFrame,
  NeighborhoodResponse,
  OverviewResponse,
  RecallCandidateTrace,
  RecallTraceResponse,
} from "../types";
import {
  formatKindLabel,
  formatRecallOutcome,
  formatRelationVerb,
  formatShortDate,
  formatSourceOrigin,
  matchStrengthLabel,
} from "../humanize";
import { CodecMark } from "./CodecMark";
import { SpanText } from "./SpanText";

interface AskRecallViewProps {
  devMode: boolean;
  overview: OverviewResponse | null;
  query: string;
  profile: string;
  profiles: string[];
  topK: number;
  trace: RecallTraceResponse | null;
  loading: boolean;
  error: string | null;
  selectedFrame: MemoryFrame | null;
  neighborhood: NeighborhoodResponse | null;
  onQueryChange: (q: string) => void;
  onProfileChange: (p: string) => void;
  onTopKChange: (k: number) => void;
  onRunTrace: (qOverride?: string, kOverride?: number) => void;
  onSelectFrame: (frameId: number) => void;
  onOpenInMemories: (frameId: number) => void;
  onAnchor: (type: AnchorType, id: string) => void;
}

function plainReasons(c: RecallCandidateTrace): string[] {
  const out: string[] = [];
  if (c.scoring.fts_rank !== null) out.push("keyword");
  if (c.scoring.vec_rank !== null) out.push("semantic similarity");
  if (c.scoring.bfs_distance <= 2) out.push("linked topic");
  else if (c.scoring.bfs_distance < 99) out.push("related topic");
  if (c.frame.in_l0 || c.frame.pinned) out.push("always-on rule");
  return out;
}

export function AskRecallView({
  devMode,
  overview,
  query,
  profile,
  profiles,
  topK,
  trace,
  loading,
  error,
  selectedFrame,
  neighborhood,
  onQueryChange,
  onProfileChange,
  onTopKChange,
  onRunTrace,
  onSelectFrame,
  onOpenInMemories,
  onAnchor,
}: AskRecallViewProps) {
  const [showMath, setShowMath] = useState(false);
  const [showPrompt, setShowPrompt] = useState(false);

  const starterQuestions = useMemo(() => {
    const tops = overview?.kg.top_entities ?? [];
    if (tops.length >= 3) {
      return [
        `Current setup for ${tops[0]}`,
        `Rules for ${tops[1]}`,
        `Recent changes to ${tops[2]}`,
      ];
    }
    return ["Recent decisions", "Always-on rules", "Verified playbooks"];
  }, [overview?.kg.top_entities]);

  const candidates = trace?.candidates ?? [];
  const admitted = candidates.filter((c) => c.outcome === "returned");
  const excluded = candidates.filter((c) => c.outcome !== "returned");

  const activeCandidate =
    candidates.find((c) => c.frame.id === selectedFrame?.id) ?? candidates[0] ?? null;
  const focus = selectedFrame ?? activeCandidate?.frame ?? null;

  const prov = focus?.provenance[0] ?? null;
  const sourceEvent =
    prov?.source_event_id !== null && prov?.source_event_id !== undefined
      ? neighborhood?.evidence.source_events.find((e) => e.id === prov.source_event_id) ?? null
      : null;
  const turn =
    sourceEvent?.turns?.find((t) => prov?.message_id && t.message_id === prov.message_id) ??
    (sourceEvent?.turns?.length === 1 ? sourceEvent.turns[0] : null);
  const entityMap = new Map((neighborhood?.kg.entities ?? []).map((e) => [e.id, e]));

  const ctx = trace?.context ?? overview?.context ?? null;
  const totalCtxTokens = ctx ? Math.max(1, ctx.l0_tokens + ctx.l1_tokens + ctx.working_tokens) : 1;

  return (
    <div className="split-workspace">
      {/* Left: Query & ranked recall results */}
      <div className="list-column">
        <div className="list-column-header">
          <form
            style={{ display: "flex", gap: 8 }}
            onSubmit={(e) => {
              e.preventDefault();
              onRunTrace();
            }}
          >
            <input
              className="text-input"
              value={query}
              onChange={(e) => onQueryChange(e.target.value)}
              aria-label="Recall test question"
              placeholder="Ask a question to trace recall..."
            />
            <select
              className="scope-select bordered tabular"
              value={topK}
              onChange={(e) => {
                const nextK = Number(e.target.value);
                onTopKChange(nextK);
                if (query.trim()) onRunTrace(query, nextK);
              }}
              aria-label="Maximum recalled memories"
              style={{ flexShrink: 0, minWidth: 82 }}
            >
              <option value={5}>Top 5</option>
              <option value={10}>Top 10</option>
              <option value={20}>Top 20</option>
            </select>
            <button className="btn-ink" type="submit" disabled={loading || !query.trim()}>
              <Search size={13} />
              {loading ? "…" : "Run"}
            </button>
          </form>

          <div className="filter-strip">
            <span className="tertiary text-xs">Try:</span>
            {starterQuestions.map((ex) => (
              <button
                key={ex}
                className="filter-chip"
                onClick={() => {
                  onQueryChange(ex);
                  onRunTrace(ex);
                }}
              >
                {ex}
              </button>
            ))}
          </div>

          {error && (
            <div role="alert" className="notice-bar error">
              <span>{error}</span>
              <button className="btn-ghost" onClick={() => onRunTrace()}>
                <RefreshCw size={12} />
                Retry
              </button>
            </div>
          )}

          {devMode && (
            <div
              className="mono tertiary text-xs"
              style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}
            >
              <span>
                {profile}
                {trace ? ` · ${trace.latency_ms}ms · ${trace.total_candidates} candidates` : ""}
              </span>
              <select
                className="scope-select mono"
                value={profile}
                aria-label="Scoring profile"
                onChange={(e) => onProfileChange(e.target.value)}
              >
                {profiles.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        <div className="list-scroll">
          {loading && candidates.length === 0 && (
            <div className="muted text-sm" style={{ padding: 20 }}>
              Tracing recall…
            </div>
          )}

          {admitted.length > 0 && (
            <div className="group-label tabular">
              Sent to AI ({admitted.length})
            </div>
          )}

          {admitted.map((c, idx) => {
            const selected = focus?.id === c.frame.id;
            const strength = matchStrengthLabel(c.scoring.final, c.outcome);
            const reasons = plainReasons(c);
            return (
              <button
                key={c.frame.id}
                className={`memory-row${selected ? " selected" : ""}`}
                onClick={() => onSelectFrame(c.frame.id)}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 8,
                    width: "100%",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 7 }} className="text-xs">
                    <span className="mono tertiary">#{idx + 1}</span>
                    {devMode && <CodecMark type={c.frame.frame_type} />}
                    <span
                      style={{
                        fontWeight: 500,
                        color:
                          strength.tone === "strong" ? "var(--verified-ink)" : "var(--text-secondary)",
                      }}
                    >
                      {strength.label}
                    </span>
                  </div>
                  {devMode && <span className="mono tertiary text-xs">{c.scoring.final.toFixed(4)}</span>}
                </div>

                <div className="memory-row-title">{c.frame.display_text}</div>

                <div className="memory-row-meta">
                  <span>{formatKindLabel(c.frame.kind)}</span>
                  <span>·</span>
                  <span>{c.frame.gop_id}</span>
                  {reasons.length > 0 && (
                    <>
                      <span>·</span>
                      <span>Matched by {reasons.join(", ")}</span>
                    </>
                  )}
                </div>
              </button>
            );
          })}

          {excluded.length > 0 && (
            <>
              <div className="abstain-divider tabular">
                Excluded below relevance cutoff ({excluded.length})
              </div>
              {excluded.map((c) => (
                <button
                  key={c.frame.id}
                  className={`memory-row dimmed${focus?.id === c.frame.id ? " selected" : ""}`}
                  onClick={() => onSelectFrame(c.frame.id)}
                >
                  <div className="memory-row-title">{c.frame.display_text}</div>
                  <div className="memory-row-meta">
                    <span>{formatRecallOutcome(c.outcome)}</span>
                    {devMode && <span className="mono">· {c.scoring.final.toFixed(4)}</span>}
                  </div>
                </button>
              ))}
            </>
          )}

          {candidates.length === 0 && !loading && !error && (
            <div className="muted text-sm" style={{ padding: 24 }}>
              {trace
                ? "No strong matches found. Nothing sent to the AI."
                : "Enter a question or pick a sample prompt to trace recall."}
            </div>
          )}
        </div>
      </div>

      {/* Right: Recall explanation & Prompt Context Budget */}
      <div className="story-column">
        {focus && activeCandidate ? (
          <div className="story-inner">
            <div className="story-hero">
              <div className="story-meta-line tabular">
                <span
                  style={{
                    fontWeight: 600,
                    color:
                      activeCandidate.outcome === "returned"
                        ? "var(--verified-ink)"
                        : "var(--amber-ink)",
                  }}
                >
                  {activeCandidate.outcome === "returned"
                    ? `Included (#${activeCandidate.rank})`
                    : formatRecallOutcome(activeCandidate.outcome)}
                </span>
                <span>·</span>
                <span>{formatKindLabel(focus.kind)}</span>
                <span>·</span>
                <span>{formatShortDate(focus.event_time || focus.created_at)}</span>
              </div>
              <h1 className="story-claim">{focus.display_text}</h1>
              <div>
                <button className="btn-ghost" onClick={() => onOpenInMemories(focus.id)}>
                  Open in Memories →
                </button>
              </div>
            </div>

            {/* Above-the-fold Prompt Context Budget */}
            {ctx && (
              <div className="surface-box" style={{ display: "flex", flexDirection: "column", gap: 9 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className="text-sm" style={{ fontWeight: 600 }}>
                    Prompt context budget
                  </span>
                  <button
                    className="hud-btn"
                    aria-expanded={showPrompt}
                    onClick={() => setShowPrompt((v) => !v)}
                  >
                    {showPrompt ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                    {showPrompt ? "Hide text" : "Preview prompt"}
                  </button>
                </div>
                <div className="budget-bar-track" aria-label="Prompt token breakdown">
                  <div
                    className="budget-seg-l0"
                    style={{ width: `${(ctx.l0_tokens / totalCtxTokens) * 100}%` }}
                    title={`Always-on rules: ${ctx.l0_tokens} tokens`}
                  />
                  <div
                    className="budget-seg-l1"
                    style={{ width: `${(ctx.l1_tokens / totalCtxTokens) * 100}%` }}
                    title={`Thread summaries: ${ctx.l1_tokens} tokens`}
                  />
                  <div
                    className="budget-seg-work"
                    style={{ width: `${(ctx.working_tokens / totalCtxTokens) * 100}%` }}
                    title={`Active goals: ${ctx.working_tokens} tokens`}
                  />
                </div>
                <div
                  className="tabular text-xs"
                  style={{ display: "flex", flexWrap: "wrap", gap: 14, color: "var(--text-secondary)" }}
                >
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                    <span className="dot" style={{ background: "var(--accent-trace)" }} />
                    <strong>{ctx.l0_frame_ids.length}</strong> rules ({ctx.l0_tokens} tokens)
                  </span>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                    <span className="dot" style={{ background: "var(--verified-ink)" }} />
                    <strong>{ctx.l1_session_ids.length}</strong> threads ({ctx.l1_tokens} tokens)
                  </span>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                    <span className="dot" style={{ background: "var(--amber-dot)" }} />
                    Goals ({ctx.working_tokens} tokens)
                  </span>
                </div>
                {showPrompt && (
                  <pre className="recessed-well json-pre" style={{ maxHeight: 220, overflow: "auto" }}>
                    {[ctx.l0_text, ctx.l1_text, ctx.working_text].filter(Boolean).join("\n\n")}
                  </pre>
                )}
              </div>
            )}

            <div className="story-thread">
              <div className="story-step">
                <h2 className="step-title">Why it matched</h2>
                <div className="surface-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <div className="text-base">
                    {plainReasons(activeCandidate).length > 0 ? (
                      <>
                        Matched by <strong>{plainReasons(activeCandidate).join(" + ")}</strong>.
                      </>
                    ) : (
                      "Matched by combined memory ranking."
                    )}
                  </div>
                  <div className="step-subtitle tabular">
                    {formatSourceOrigin(focus.source)} · recalled {focus.access_count}×
                  </div>
                </div>
              </div>

              <div className="story-step">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
                  <h2 className="step-title">Source quote</h2>
                  {prov?.span_verified && (
                    <span
                      className="text-xs"
                      style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "var(--verified-ink)" }}
                    >
                      <Check size={13} />
                      Verified
                    </span>
                  )}
                </div>
                <div className="quote-box">
                  <div className="mono step-subtitle">
                    {sourceEvent?.source_ref ?? prov?.source_ref ?? "Direct entry"}
                  </div>
                  <div className="turn-line">
                    <SpanText
                      text={turn?.content ?? prov?.verbatim_span ?? focus.display_text}
                      start={turn ? prov?.span_start : null}
                      end={turn ? prov?.span_end : null}
                      fallbackSpan={prov?.verbatim_span}
                    />
                  </div>
                </div>
              </div>

              {neighborhood && neighborhood.kg.relations.length > 0 && (
                <div className="story-step">
                  <h2 className="step-title">Connected topics</h2>
                  <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    {neighborhood.kg.relations.slice(0, 4).map((rel) => {
                      const src = entityMap.get(rel.source_id);
                      const tgt = entityMap.get(rel.target_id);
                      if (!src || !tgt) return null;
                      const retired = !rel.active_at_view;
                      return (
                        <div key={rel.id} className={`connection-row${retired ? " retired" : ""}`}>
                          <button className="topic-pill" onClick={() => onAnchor("entity", String(src.id))}>
                            {src.name}
                          </button>
                          <span className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                            {formatRelationVerb(rel.relation_type)}
                            <ArrowRight size={12} />
                          </span>
                          <button className="topic-pill" onClick={() => onAnchor("entity", String(tgt.id))}>
                            {tgt.name}
                          </button>
                          <span className="tertiary text-xs" style={{ marginLeft: "auto" }}>
                            {retired ? "Past" : "Current"}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>

            <div className="dev-disclosure">
              <button
                className="icon-btn"
                style={{ paddingLeft: 0, justifyContent: "flex-start" }}
                aria-expanded={devMode || showMath}
                onClick={() => setShowMath((v) => !v)}
              >
                {devMode || showMath ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span>Ranking signals (FTS5, Vector KNN, RRF, Abstention)</span>
              </button>

              {(devMode || showMath) && (
                <div className="recessed-well mono text-xs" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <div>
                    FTS5: {activeCandidate.scoring.fts_rank !== null ? `#${activeCandidate.scoring.fts_rank + 1}` : "—"} ·
                    Vector: {activeCandidate.scoring.vec_rank !== null ? `#${activeCandidate.scoring.vec_rank + 1}` : "—"} ·
                    KG hops: {activeCandidate.scoring.bfs_distance < 99 ? activeCandidate.scoring.bfs_distance : "—"}
                  </div>
                  <div>
                    RRF (k={activeCandidate.scoring.rrf_k}): <strong>{activeCandidate.scoring.rrf.toFixed(4)}</strong> ×
                    Rel: <strong>{activeCandidate.scoring.relevance.toFixed(3)}</strong> (T{" "}
                    {activeCandidate.scoring.signals.temporal.toFixed(2)} · P{" "}
                    {activeCandidate.scoring.signals.popularity.toFixed(2)} · KG{" "}
                    {activeCandidate.scoring.signals.contextual.toFixed(2)} · I{" "}
                    {activeCandidate.scoring.signals.importance.toFixed(2)}) ={" "}
                    <strong>{activeCandidate.scoring.final.toFixed(4)}</strong>
                  </div>
                  <div className="tertiary">
                    Threshold: {trace?.abstention.threshold.toFixed(4)} ({trace?.abstention.reason}) ·
                    Prefix: {trace?.context.prefix_sha256.slice(0, 14)}…
                  </div>
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="muted text-sm" style={{ paddingTop: 40 }}>
            Run a query on the left to inspect which memories GluoMem sends to the AI.
          </div>
        )}
      </div>
    </div>
  );
}
