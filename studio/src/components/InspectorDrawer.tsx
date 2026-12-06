import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Check,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  Filter,
  Network,
  Pencil,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type {
  BlastRadiusResponse,
  EntityBacklinksResponse,
  InspectorFocus,
  MemoryFrame,
  NeighborhoodResponse,
  Scope,
} from "../types";
import { studioApi } from "../api";
import {
  formatCompactDate,
  formatEntityType,
  formatFrameRole,
  formatKindLabel,
  formatRelationVerb,
  formatShortDate,
  formatSourceOrigin,
  formatStatusLabel,
} from "../humanize";
import { CodecMark } from "./CodecMark";
import { LocalMiniGraph } from "./LocalMiniGraph";
import { SpanText } from "./SpanText";

interface InspectorDrawerProps {
  scope: Scope;
  readOnly: boolean;
  devMode: boolean;
  focus: InspectorFocus;
  asOf: string | null;
  onClose: () => void;
  onSelectFrame: (frameId: number, viaEntity?: { id: number; name: string }) => void;
  onSelectEntity: (entityId: number) => void;
  onFilterByEntity: (entityId: number, entityName: string) => void;
  onFilterByGop: (gopId: string) => void;
  onOpenSource: (sourceEventId: number) => void;
  onExpandToGraph: (entityId?: number | null) => void;
  onAskAbout: (q: string) => void;
  onMutated: () => void;
}

const ENTITY_COLOR_VAR: Record<string, string> = {
  infrastructure: "--kg-infrastructure",
  endpoint: "--kg-infrastructure",
  database: "--kg-database",
  service: "--kg-service",
  person: "--kg-person",
  project: "--kg-project",
  policy: "--kg-policy",
  concept: "--kg-concept",
};

export function InspectorDrawer({
  scope,
  readOnly,
  devMode,
  focus,
  asOf,
  onClose,
  onSelectFrame,
  onSelectEntity,
  onFilterByEntity,
  onFilterByGop,
  onOpenSource,
  onExpandToGraph,
  onAskAbout,
  onMutated,
}: InspectorDrawerProps) {
  const [neighborhood, setNeighborhood] = useState<NeighborhoodResponse | null>(null);
  const [entityDossier, setEntityDossier] = useState<EntityBacklinksResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [fetchError, setFetchError] = useState<string | null>(null);

  const [expandedTranscripts, setExpandedTranscripts] = useState<Set<number>>(() => new Set());
  const [showLineage, setShowLineage] = useState(false);
  const [showInternals, setShowInternals] = useState(false);
  const [internalsTab, setInternalsTab] = useState<"fields" | "json">("fields");

  const [editing, setEditing] = useState(false);
  const [draftText, setDraftText] = useState("");
  const [blast, setBlast] = useState<{
    action: "forget" | "retract_source";
    sourceRef?: string;
    data: BlastRadiusResponse;
  } | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ tone: "success" | "error"; text: string } | null>(null);

  useEffect(() => {
    setEditing(false);
    setBlast(null);
    setNotice(null);
    setFetchError(null);
    setExpandedTranscripts(new Set());
  }, [focus]);

  useEffect(() => {
    if (!focus) {
      setNeighborhood(null);
      setEntityDossier(null);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    setFetchError(null);
    if (focus.kind === "frame") {
      setEntityDossier(null);
      studioApi
        .getNeighborhood(scope, "frame", String(focus.frameId), asOf, controller.signal)
        .then(setNeighborhood)
        .catch((e) => {
          if (!controller.signal.aborted) {
            setFetchError(e instanceof Error ? e.message : "Could not load memory details.");
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) setLoading(false);
        });
    } else {
      setNeighborhood(null);
      studioApi
        .getEntityBacklinks(scope, focus.entityId, asOf)
        .then((res) => {
          if (!controller.signal.aborted) setEntityDossier(res);
        })
        .catch((e) => {
          if (!controller.signal.aborted) {
            setFetchError(e instanceof Error ? e.message : "Could not load topic details.");
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) setLoading(false);
        });
    }
    return () => controller.abort();
  }, [scope, focus, asOf]);

  if (!focus) return null;

  const closeButton = (
    <button
      className="icon-btn"
      onClick={onClose}
      aria-label="Close inspector"
      title="Close inspector"
    >
      <X size={15} />
    </button>
  );

  // === MODE B: ENTITY BACKLINKS DOSSIER ===
  if (focus.kind === "entity") {
    if (!entityDossier) {
      return (
        <aside className="inspector-drawer" aria-label="Topic inspector">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span className="muted text-sm">
              {loading ? "Loading topic…" : fetchError ?? "Topic not found."}
            </span>
            {closeButton}
          </div>
        </aside>
      );
    }

    const { entity, neighbors, relations, frames } = entityDossier;
    const neighborMap = new Map(neighbors.map((n) => [n.id, n]));
    neighborMap.set(entity.id, entity);

    const activeRels = relations.filter((r) => r.active_at_view);
    const pastRels = relations.filter((r) => !r.active_at_view);

    const pinnedFrames = frames.filter((f) => f.status === "active" && (f.in_l0 || f.pinned));
    const activeFrames = frames.filter((f) => f.status === "active" && !(f.in_l0 || f.pinned));
    const pastFrames = frames.filter((f) => f.status !== "active");

    return (
      <aside className="inspector-drawer" aria-label="Topic inspector">
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <div className="story-hero">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <div className="story-meta-line">
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
                  <span
                    className="dot"
                    style={{
                      background: `var(${ENTITY_COLOR_VAR[entity.entity_type.toLowerCase()] ?? "--kg-concept"})`,
                    }}
                  />
                  {formatEntityType(entity.entity_type)}
                </span>
                <span>·</span>
                <span className="tabular">
                  {formatShortDate(entity.valid_from)} →{" "}
                  {entity.valid_to ? formatShortDate(entity.valid_to) : "Present"}
                </span>
              </div>
              {closeButton}
            </div>

            <h1 className="story-claim">{entity.name}</h1>

            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              <button
                className="btn-ghost"
                onClick={() => onFilterByEntity(entity.id, entity.name)}
              >
                <Filter size={13} />
                Show memories for topic
              </button>
              <button className="btn-ghost" onClick={() => onExpandToGraph(entity.id)}>
                <Network size={13} />
                Focus on graph
              </button>
              <button
                className="btn-ghost"
                onClick={() => onAskAbout(`What is the current setup for ${entity.name}?`)}
              >
                <Sparkles size={13} />
                Test recall
              </button>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <h2 className="step-title tabular">
              Linked topics ({activeRels.length} current
              {pastRels.length > 0 ? `, ${pastRels.length} past` : ""})
            </h2>
            {relations.length === 0 ? (
              <div className="muted text-sm">No linked topics recorded.</div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {[...activeRels, ...pastRels].map((rel) => {
                  const src = neighborMap.get(rel.source_id);
                  const tgt = neighborMap.get(rel.target_id);
                  if (!src || !tgt) return null;
                  const retired = !rel.active_at_view;
                  const other = src.id === entity.id ? tgt : src;
                  return (
                    <div key={rel.id} className={`connection-row${retired ? " retired" : ""}`}>
                      {src.id === entity.id ? (
                        <strong>{src.name}</strong>
                      ) : (
                        <button className="topic-pill" onClick={() => onSelectEntity(src.id)}>
                          {src.name}
                        </button>
                      )}
                      <span className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        {formatRelationVerb(rel.relation_type)}
                        <ArrowRight size={12} />
                      </span>
                      {tgt.id === entity.id ? (
                        <strong>{tgt.name}</strong>
                      ) : (
                        <button className="topic-pill" onClick={() => onSelectEntity(other.id)}>
                          {tgt.name}
                        </button>
                      )}
                      <span className="tertiary text-xs tabular" style={{ marginLeft: "auto" }}>
                        {retired ? `Ended ${formatCompactDate(rel.valid_to)}` : "Current"}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <h2 className="step-title tabular">
              Backlinked memories ({entityDossier.total_linked_frames})
            </h2>

            {(
              [
                ["Always-on rules", pinnedFrames],
                ["Active memories", activeFrames],
                ["Replaced history", pastFrames],
              ] as [string, MemoryFrame[]][]
            ).map(([label, list]) =>
              list.length === 0 ? null : (
                <div key={label} style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <div className="step-subtitle tabular" style={{ fontWeight: 600 }}>
                    {label} ({list.length})
                  </div>
                  {list.map((f) => (
                    <button
                      key={f.id}
                      className={`history-item${f.status === "superseded" ? " old" : ""}`}
                      onClick={() => onSelectFrame(f.id, { id: entity.id, name: entity.name })}
                    >
                      <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                        <span
                          className="text-sm"
                          style={{
                            fontWeight: 500,
                            textDecoration: f.status === "superseded" ? "line-through" : undefined,
                          }}
                        >
                          {f.display_text}
                        </span>
                        <span className="step-subtitle tabular">
                          {f.gop_id} · {formatShortDate(f.event_time || f.created_at)}
                        </span>
                      </div>
                    </button>
                  ))}
                </div>
              )
            )}
          </div>
        </div>
      </aside>
    );
  }

  // === MODE A: MEMORY STORY DOSSIER ===
  const frame =
    neighborhood?.frames.items.find((f) => f.id === focus.frameId) ??
    neighborhood?.frames.items[0] ??
    null;

  if (!frame || !neighborhood) {
    return (
      <aside className="inspector-drawer" aria-label="Memory inspector">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span className="muted text-sm">
            {loading ? "Loading memory…" : fetchError ?? "Memory not found."}
          </span>
          {closeButton}
        </div>
      </aside>
    );
  }

  const eventMap = new Map(neighborhood.evidence.source_events.map((e) => [e.id, e]));
  const entityMap = new Map(neighborhood.kg.entities.map((e) => [e.id, e]));
  const indexState = neighborhood.frames.index_states[String(frame.id)];

  const historyFrames = neighborhood.frames.items
    .filter((f) => f.gop_id === frame.gop_id)
    .sort((a, b) => a.t - b.t || a.id - b.id);

  const linkedEntityIds = new Set(
    neighborhood.kg.entity_frame_links
      .filter((l) => l.frame_id === frame.id)
      .map((l) => l.entity_id)
  );
  const directEntities =
    linkedEntityIds.size > 0
      ? neighborhood.kg.entities.filter((e) => linkedEntityIds.has(e.id))
      : neighborhood.kg.entities;

  const statusMeta =
    frame.trust === "quarantined"
      ? { label: "Quarantined", color: "var(--danger-ink)" }
      : frame.status === "candidate"
        ? { label: "Pending review", color: "var(--amber-ink)" }
        : frame.status === "superseded"
          ? { label: "Replaced", color: "var(--text-tertiary)" }
          : frame.in_l0 || frame.pinned
            ? { label: "Always-on rule", color: "var(--accent-trace)" }
            : { label: formatStatusLabel(frame.status, frame.trust), color: "var(--verified-ink)" };

  const draftTrimmed = draftText.trim();
  const canSaveEdit = draftTrimmed.length > 0 && draftTrimmed !== frame.display_text.trim();

  async function handleSaveEdit() {
    if (!frame || !canSaveEdit) return;
    setBusy(true);
    setNotice(null);
    try {
      await studioApi.correctFrame(scope, frame.id, draftTrimmed);
      setEditing(false);
      setNotice({ tone: "success", text: "Saved correction. Previous version kept in history." });
      onMutated();
    } catch (e) {
      setNotice({
        tone: "error",
        text: e instanceof Error ? e.message : "Could not save correction.",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handlePreviewForget() {
    if (!frame) return;
    setBusy(true);
    setNotice(null);
    try {
      const data = await studioApi.previewBlastRadius(scope, {
        action: "forget",
        frame_id: frame.id,
      });
      setBlast({ action: "forget", data });
    } catch (e) {
      setNotice({
        tone: "error",
        text: e instanceof Error ? e.message : "Could not preview impact.",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handlePreviewRetractSource(sourceRef: string) {
    setBusy(true);
    setNotice(null);
    try {
      const data = await studioApi.previewBlastRadius(scope, {
        action: "retract_source",
        source_ref: sourceRef,
      });
      setBlast({ action: "retract_source", sourceRef, data });
    } catch (e) {
      setNotice({
        tone: "error",
        text: e instanceof Error ? e.message : "Could not preview source deletion.",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleConfirmBlast() {
    if (!blast || !frame) return;
    setBusy(true);
    setNotice(null);
    try {
      if (blast.action === "forget") {
        await studioApi.forgetFrame(scope, frame.id);
        setNotice({ tone: "success", text: "Erased memory and blocked re-import." });
      } else if (blast.sourceRef) {
        await studioApi.retractSource(scope, blast.sourceRef);
        setNotice({
          tone: "success",
          text: `Deleted source "${blast.sourceRef}" and its derived memories.`,
        });
      }
      setBlast(null);
      onMutated();
    } catch (e) {
      setNotice({
        tone: "error",
        text: e instanceof Error ? e.message : "Could not complete deletion.",
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <aside className="inspector-drawer" aria-label="Memory inspector">
      <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
        {focus.viaEntityId && (
          <button
            className="icon-btn"
            style={{ alignSelf: "flex-start", paddingLeft: 4 }}
            onClick={() => onSelectEntity(focus.viaEntityId!)}
          >
            <ArrowLeft size={13} />
            Back to {focus.viaEntityName ?? "topic"}
          </button>
        )}

        <div className="story-hero">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <div className="story-meta-line">
              {devMode && <CodecMark type={frame.frame_type} />}
              <span style={{ fontWeight: 600, color: statusMeta.color }}>{statusMeta.label}</span>
              <span>·</span>
              <span>{formatKindLabel(frame.kind)}</span>
              <span>·</span>
              <span className="tabular">{formatShortDate(frame.event_time || frame.created_at)}</span>
            </div>
            {closeButton}
          </div>

          <h1 className="story-claim">{frame.display_text}</h1>

          <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <button className="mini-tag" onClick={() => onFilterByGop(frame.gop_id)}>
              Thread: {frame.gop_id}
            </button>
            <span className="step-subtitle tabular">
              {formatSourceOrigin(frame.source)} · recalled {frame.access_count}×
            </span>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 2 }}>
            <button
              className="btn-ghost"
              onClick={() => onAskAbout(frame.display_text.slice(0, 90))}
            >
              <Sparkles size={13} />
              Test recall
            </button>
            {!readOnly && frame.status === "active" && (
              <>
                <button
                  className="btn-ghost"
                  onClick={() => {
                    setDraftText(frame.display_text);
                    setEditing((v) => !v);
                  }}
                >
                  <Pencil size={13} />
                  Edit
                </button>
                <button className="btn-danger-ghost" disabled={busy} onClick={handlePreviewForget}>
                  <Trash2 size={13} />
                  Erase
                </button>
              </>
            )}
          </div>
        </div>

        {notice && (
          <div role={notice.tone === "error" ? "alert" : "status"} className={`notice-bar ${notice.tone}`}>
            <span>{notice.text}</span>
          </div>
        )}

        {editing && (
          <div className="surface-box" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <label htmlFor="edit-memory-input" className="text-sm" style={{ fontWeight: 600 }}>
              Edit memory
            </label>
            <textarea
              id="edit-memory-input"
              className="text-input"
              rows={3}
              value={draftText}
              onChange={(e) => setDraftText(e.target.value)}
            />
            <div style={{ display: "flex", gap: 8 }}>
              <button className="btn-ink" disabled={busy || !canSaveEdit} onClick={handleSaveEdit}>
                Save correction
              </button>
              <button className="btn-ghost" onClick={() => setEditing(false)}>
                Cancel
              </button>
            </div>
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
              {blast.action === "forget"
                ? "Confirm memory erasure"
                : `Confirm deleting ${blast.sourceRef}`}
            </div>
            <div className="step-subtitle tabular" style={{ lineHeight: 1.5 }}>
              Erases <strong>{blast.data.affected_frames.length}</strong>{" "}
              {blast.data.affected_frames.length === 1 ? "memory" : "memories"}
              {blast.data.orphaned_kg_entities.length > 0
                ? ` and retires ${blast.data.orphaned_kg_entities.length} topic link(s)`
                : ""}
              . Re-importing this content will be blocked.
            </div>
            <div style={{ display: "flex", gap: 8 }}>
              <button className="btn-danger-ghost" disabled={busy} onClick={handleConfirmBlast}>
                {blast.action === "forget" ? "Erase memory" : "Delete source"}
              </button>
              <button className="btn-ghost" onClick={() => setBlast(null)}>
                Cancel
              </button>
            </div>
          </div>
        )}

        {/* Story Thread */}
        <div className="story-thread">
          {/* 1. Sources */}
          <div className="story-step">
            <h2 className="step-title tabular">
              Source ({frame.provenance.length || 1})
            </h2>

            {frame.provenance.length === 0 ? (
              <div className="quote-box">
                <div className="step-subtitle">
                  {formatSourceOrigin(frame.source)} · No transcript attached
                </div>
                <div className="turn-line">{frame.display_text}</div>
              </div>
            ) : (
              frame.provenance.map((prov) => {
                const ev =
                  prov.source_event_id !== null ? eventMap.get(prov.source_event_id) ?? null : null;
                const allTurns = ev?.turns ?? [];
                const matchedIdx = allTurns.findIndex(
                  (t) => prov.message_id && t.message_id === prov.message_id
                );
                const isExpanded = expandedTranscripts.has(prov.id);
                const shouldCollapse = allTurns.length > 4 && !isExpanded;
                const visibleTurns = shouldCollapse
                  ? allTurns.slice(
                      Math.max(0, (matchedIdx >= 0 ? matchedIdx : allTurns.length - 1) - 1),
                      Math.min(allTurns.length, (matchedIdx >= 0 ? matchedIdx : allTurns.length - 1) + 2)
                    )
                  : allTurns;

                return (
                  <div key={prov.id} className="quote-box">
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 8,
                        flexWrap: "wrap",
                      }}
                    >
                      <span
                        className="mono step-subtitle"
                        style={{ overflow: "hidden", textOverflow: "ellipsis" }}
                      >
                        {prov.source_ref}
                      </span>
                      <div style={{ display: "inline-flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
                        {prov.span_verified && (
                          <span
                            className="text-xs"
                            style={{ display: "inline-flex", alignItems: "center", gap: 3, color: "var(--verified-ink)" }}
                          >
                            <Check size={12} />
                            Verified
                          </span>
                        )}
                        {ev && (
                          <button className="hud-btn" onClick={() => onOpenSource(ev.id)}>
                            <ExternalLink size={12} />
                            Open
                          </button>
                        )}
                        {!readOnly && frame.status === "active" && prov.source_ref && (
                          <button
                            className="hud-btn"
                            style={{ color: "var(--danger-ink)" }}
                            onClick={() => handlePreviewRetractSource(prov.source_ref)}
                            title={`Delete source ${prov.source_ref}`}
                          >
                            Delete
                          </button>
                        )}
                      </div>
                    </div>

                    {visibleTurns.length > 0 ? (
                      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                        {visibleTurns.map((t) => {
                          const isMatch =
                            (prov.message_id && t.message_id === prov.message_id) ||
                            allTurns.length === 1;
                          return (
                            <div key={t.id} className="turn-line" style={{ opacity: isMatch ? 1 : 0.72 }}>
                              <span className="turn-speaker">{t.role}</span>
                              {isMatch ? (
                                <SpanText
                                  text={t.content}
                                  start={prov.span_start}
                                  end={prov.span_end}
                                  fallbackSpan={prov.verbatim_span}
                                />
                              ) : (
                                t.content
                              )}
                            </div>
                          );
                        })}
                        {allTurns.length > 4 && (
                          <button
                            className="hud-btn"
                            style={{ alignSelf: "flex-start" }}
                            onClick={() =>
                              setExpandedTranscripts((prev) => {
                                const next = new Set(prev);
                                if (next.has(prov.id)) next.delete(prov.id);
                                else next.add(prov.id);
                                return next;
                              })
                            }
                          >
                            {isExpanded ? "Show less" : `Show all ${allTurns.length} turns`}
                          </button>
                        )}
                      </div>
                    ) : (
                      <div className="turn-line">
                        <SpanText
                          text={prov.verbatim_span ?? frame.display_text}
                          start={null}
                          end={null}
                          fallbackSpan={prov.verbatim_span}
                        />
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>

          {/* 2. Version History */}
          {(historyFrames.length > 1 || frame.b_correction) && (
            <div className="story-step">
              <h2 className="step-title">History</h2>
              {frame.b_correction?.description && (
                <div className="recessed-well text-sm" style={{ color: "var(--b-ink)" }}>
                  <strong>Change:</strong> {frame.b_correction.description}
                </div>
              )}
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {historyFrames.slice(0, 6).map((h) => (
                  <button
                    key={h.id}
                    className={`history-item${h.id === frame.id ? " current" : ""}${
                      h.status === "superseded" ? " old" : ""
                    }`}
                    onClick={() => onSelectFrame(h.id)}
                  >
                    <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                      <span
                        className="text-sm"
                        style={{
                          fontWeight: 500,
                          textDecoration: h.status === "superseded" ? "line-through" : undefined,
                        }}
                      >
                        {h.display_text}
                      </span>
                      <span className="step-subtitle tabular">
                        {formatFrameRole(h.frame_type)} · {formatShortDate(h.event_time || h.created_at)}
                      </span>
                    </div>
                  </button>
                ))}
              </div>
              {neighborhood.frames.lineage.length > 0 && (
                <div>
                  <button className="hud-btn" onClick={() => setShowLineage((v) => !v)}>
                    {showLineage ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                    Compacted lineage ({neighborhood.frames.lineage.length})
                  </button>
                  {showLineage && (
                    <div className="recessed-well mono text-xs" style={{ marginTop: 6 }}>
                      {neighborhood.frames.lineage.map((row) => (
                        <div key={row.id}>
                          #{row.source_frame_id} ({row.source_frame_type}) → #{row.derived_frame_id} [{row.operation}]
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* 3. Connected Topics */}
          <div className="story-step">
            <h2 className="step-title">Connected topics</h2>
            <LocalMiniGraph
              centerLabel={`Memory #${frame.id}`}
              entities={directEntities}
              relations={neighborhood.kg.relations}
              pending={neighborhood.kg.pending_cognify}
              onSelectEntity={onSelectEntity}
              onExpandToGraph={() => onExpandToGraph(directEntities[0]?.id ?? null)}
            />

            {neighborhood.kg.relations.length > 0 && (
              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                {neighborhood.kg.relations.slice(0, 5).map((rel) => {
                  const src = entityMap.get(rel.source_id);
                  const tgt = entityMap.get(rel.target_id);
                  if (!src || !tgt) return null;
                  const retired = !rel.active_at_view;
                  return (
                    <div key={rel.id} className={`connection-row${retired ? " retired" : ""}`}>
                      <button className="topic-pill" onClick={() => onSelectEntity(src.id)}>
                        {src.name}
                      </button>
                      <span className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        {formatRelationVerb(rel.relation_type)}
                        <ArrowRight size={12} />
                      </span>
                      <button className="topic-pill" onClick={() => onSelectEntity(tgt.id)}>
                        {tgt.name}
                      </button>
                      <span className="tertiary text-xs" style={{ marginLeft: "auto" }}>
                        {retired ? "Past" : "Current"}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* 4. Developer Internals */}
        <div className="dev-disclosure">
          <button
            className="icon-btn"
            style={{ paddingLeft: 0, justifyContent: "flex-start" }}
            aria-expanded={devMode || showInternals}
            onClick={() => setShowInternals((v) => !v)}
          >
            {devMode || showInternals ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            <span>Technical internals</span>
          </button>

          {(devMode || showInternals) && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div className="seg-group" style={{ alignSelf: "flex-start" }}>
                <button
                  className={`seg-btn${internalsTab === "fields" ? " active" : ""}`}
                  onClick={() => setInternalsTab("fields")}
                >
                  Fields
                </button>
                <button
                  className={`seg-btn${internalsTab === "json" ? " active" : ""}`}
                  onClick={() => setInternalsTab("json")}
                >
                  JSON
                </button>
              </div>

              {internalsTab === "fields" ? (
                <div className="recessed-well kv-grid mono">
                  <div className="kv-pair">
                    <span className="tertiary">frame_id</span>
                    <span>#{frame.id}</span>
                  </div>
                  <div className="kv-pair">
                    <span className="tertiary">codec</span>
                    <span>
                      {frame.frame_type} (t={frame.t})
                    </span>
                  </div>
                  <div className="kv-pair">
                    <span className="tertiary">gop_id</span>
                    <span>{frame.gop_id}</span>
                  </div>
                  <div className="kv-pair">
                    <span className="tertiary">trust</span>
                    <span>{frame.trust}</span>
                  </div>
                  <div className="kv-pair">
                    <span className="tertiary">confidence</span>
                    <span>{frame.confidence.toFixed(2)}</span>
                  </div>
                  <div className="kv-pair">
                    <span className="tertiary">index</span>
                    <span>
                      {indexState ? (indexState.ready ? "FTS5 + Vec ready" : "Reindexing") : "—"}
                    </span>
                  </div>
                </div>
              ) : (
                <pre className="recessed-well json-pre" style={{ maxHeight: 260, overflow: "auto" }}>
                  {JSON.stringify(frame, null, 2)}
                </pre>
              )}
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
