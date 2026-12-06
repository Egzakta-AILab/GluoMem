import { useEffect, useState } from "react";
import { AlertTriangle, Check, Pencil, RefreshCw, ShieldAlert, Terminal, Trash2 } from "lucide-react";
import type {
  BlastRadiusResponse,
  MemoryFrame,
  ProcedureItem,
  RetractionItem,
  Scope,
  TombstoneItem,
  WorkingMemoryItem,
} from "../types";
import { studioApi } from "../api";
import {
  formatErasureReason,
  formatProcedureStatus,
  formatRelationVerb,
  formatShortDate,
  formatSourceOrigin,
} from "../humanize";

interface AttentionViewProps {
  scope: Scope;
  readOnly: boolean;
  onInspectMemory: (frameId: number) => void;
  onMutated: () => void;
}

type AttentionTab = "conflicts" | "threats" | "playbooks" | "goals" | "erased";

export function AttentionView({
  scope,
  readOnly,
  onInspectMemory,
  onMutated,
}: AttentionViewProps) {
  const [tab, setTab] = useState<AttentionTab>("conflicts");
  const [conflicts, setConflicts] = useState<MemoryFrame[]>([]);
  const [procedures, setProcedures] = useState<ProcedureItem[]>([]);
  const [tombstones, setTombstones] = useState<TombstoneItem[]>([]);
  const [retractions, setRetractions] = useState<RetractionItem[]>([]);
  const [working, setWorking] = useState<WorkingMemoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<number | null>(null);
  const [notice, setNotice] = useState<{ tone: "success" | "error"; text: string } | null>(null);

  const [editingId, setEditingId] = useState<number | null>(null);
  const [editDraft, setEditDraft] = useState("");
  const [previewMap, setPreviewMap] = useState<Record<number, BlastRadiusResponse>>({});

  async function refresh() {
    setLoading(true);
    setLoadError(null);
    try {
      const [cRes, pRes, tRes, wRes] = await Promise.all([
        studioApi.getStream<MemoryFrame>(scope, "conflicts", { limit: 50 }),
        studioApi.getStream<ProcedureItem>(scope, "procedures", { limit: 50 }),
        studioApi.getStream<TombstoneItem>(scope, "tombstones", { limit: 50 }),
        studioApi.getStream<WorkingMemoryItem>(scope, "working_memory", { limit: 20 }),
      ]);
      setConflicts(cRes.items);
      setProcedures(pRes.items);
      setTombstones(tRes.items);
      setRetractions(tRes.retractions ?? []);
      setWorking(wRes.items);
    } catch (e) {
      setLoadError(e instanceof Error ? e.message : "Could not load attention queue.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refresh();
  }, [scope]);

  const candidates = conflicts.filter((f) => f.status === "candidate");
  const quarantined = conflicts.filter((f) => f.trust === "quarantined");

  async function previewAccept(frameId: number) {
    setBusyId(frameId);
    setNotice(null);
    try {
      const b = await studioApi.previewBlastRadius(scope, {
        action: "review_accept",
        frame_id: frameId,
      });
      setPreviewMap((prev) => ({ ...prev, [frameId]: b }));
    } catch (e) {
      setNotice({
        tone: "error",
        text: e instanceof Error ? e.message : "Could not preview conflict impact.",
      });
    } finally {
      setBusyId(null);
    }
  }

  async function resolveCandidate(
    frameId: number,
    action: "accept" | "edit" | "dismiss",
    editedContent?: string
  ) {
    setBusyId(frameId);
    setNotice(null);
    try {
      await studioApi.reviewFrame(scope, frameId, action, editedContent);
      setEditingId(null);
      setPreviewMap((prev) => {
        const next = { ...prev };
        delete next[frameId];
        return next;
      });
      setNotice({
        tone: "success",
        text:
          action === "accept"
            ? "Applied incoming update and promoted its topic links."
            : action === "edit"
              ? "Saved merged memory."
              : "Kept current memory and dismissed the incoming update.",
      });
      await refresh();
      onMutated();
    } catch (e) {
      setNotice({
        tone: "error",
        text: e instanceof Error ? e.message : "Could not save review decision.",
      });
    } finally {
      setBusyId(null);
    }
  }

  return (
    <div className="attention-workspace">
      <div className="attention-inner">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <h1 className="story-claim">Attention</h1>

          <div className="seg-group tabular" role="tablist" aria-label="Attention categories">
            {(
              [
                ["conflicts", `Conflicts (${candidates.length})`],
                ["threats", `Quarantined (${quarantined.length})`],
                ["erased", `Erased (${tombstones.length + retractions.length})`],
                ["playbooks", `Playbooks (${procedures.length})`],
                ["goals", `Goals (${working.length})`],
              ] as [AttentionTab, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                role="tab"
                aria-selected={tab === key}
                className={`seg-btn${tab === key ? " active" : ""}`}
                onClick={() => setTab(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {loadError && (
          <div role="alert" className="notice-bar error">
            <span>{loadError}</span>
            <button className="btn-ghost" onClick={refresh}>
              <RefreshCw size={12} />
              Retry
            </button>
          </div>
        )}

        {notice && (
          <div role={notice.tone === "error" ? "alert" : "status"} className={`notice-bar ${notice.tone}`}>
            <span>{notice.text}</span>
          </div>
        )}

        {loading && conflicts.length === 0 && procedures.length === 0 && (
          <div className="muted text-sm">Loading queue…</div>
        )}

        {/* Conflicts */}
        {tab === "conflicts" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <p className="summary-sentence prose-measure">
              Review conflicting updates before they replace what the AI currently uses.
            </p>
            {candidates.length === 0 ? (
              <div className="surface-box muted text-sm">No pending conflicts.</div>
            ) : (
              candidates.map((cand) => {
                const blast = previewMap[cand.id];
                const isEditing = editingId === cand.id;
                const sourceRef = cand.provenance[0]?.source_ref ?? formatSourceOrigin(cand.source);
                return (
                  <article
                    key={cand.id}
                    className="surface-box"
                    style={{ display: "flex", flexDirection: "column", gap: 14 }}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                        flexWrap: "wrap",
                      }}
                    >
                      <h2
                        className="step-title"
                        style={{ display: "inline-flex", alignItems: "center", gap: 8 }}
                      >
                        <span className="dot dot-amber" />
                        Conflict from <span className="mono">{sourceRef}</span>
                      </h2>
                      <span className="step-subtitle tabular">
                        {formatShortDate(cand.event_time || cand.created_at)}
                      </span>
                    </div>

                    <div className="conflict-grid">
                      <div className="conflict-pane">
                        <div className="text-xs" style={{ fontWeight: 600, color: "var(--verified-ink)" }}>
                          Current
                        </div>
                        {cand.conflict_target ? (
                          <>
                            <div className="text-base" style={{ fontWeight: 500 }}>
                              {cand.conflict_target.display_text}
                            </div>
                            <div className="step-subtitle tabular">
                              {formatSourceOrigin(cand.conflict_target.source)} ·{" "}
                              {formatShortDate(
                                cand.conflict_target.event_time || cand.conflict_target.created_at
                              )}
                            </div>
                          </>
                        ) : (
                          <div className="muted text-sm">New low-confidence memory awaiting confirmation.</div>
                        )}
                      </div>

                      <div className="conflict-pane incoming">
                        <div className="text-xs" style={{ fontWeight: 600, color: "var(--amber-ink)" }}>
                          Incoming
                        </div>
                        <div className="text-base" style={{ fontWeight: 500 }}>
                          {cand.display_text}
                        </div>
                        <div className="step-subtitle mono">{sourceRef}</div>
                      </div>
                    </div>

                    {cand.pending_cognify && cand.pending_cognify.relations.length > 0 && (
                      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                        <div className="step-subtitle">Also adds topic links:</div>
                        {cand.pending_cognify.relations.map((r, i) => (
                          <div key={i} className="connection-row staged">
                            <span className="topic-pill">{r.source}</span>
                            <span style={{ color: "var(--amber-ink)" }}>
                              {formatRelationVerb(r.relation_type)} →
                            </span>
                            <span className="topic-pill">{r.target}</span>
                          </div>
                        ))}
                      </div>
                    )}

                    {isEditing && (
                      <div className="recessed-well" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                        <label htmlFor={`merge-${cand.id}`} className="text-xs" style={{ fontWeight: 600 }}>
                          Edit merged memory
                        </label>
                        <textarea
                          id={`merge-${cand.id}`}
                          className="text-input"
                          rows={2}
                          value={editDraft}
                          onChange={(e) => setEditDraft(e.target.value)}
                        />
                        <div style={{ display: "flex", gap: 8 }}>
                          <button
                            className="btn-ink"
                            disabled={busyId === cand.id || !editDraft.trim()}
                            onClick={() => resolveCandidate(cand.id, "edit", editDraft.trim())}
                          >
                            Save & merge
                          </button>
                          <button className="btn-ghost" onClick={() => setEditingId(null)}>
                            Cancel
                          </button>
                        </div>
                      </div>
                    )}

                    {blast && (
                      <div
                        role="alert"
                        className="recessed-well"
                        style={{
                          borderColor: "var(--amber-dot)",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                          gap: 12,
                          flexWrap: "wrap",
                        }}
                      >
                        <div className="text-sm tabular" style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          <AlertTriangle size={14} color="var(--amber-ink)" />
                          <span>
                            Replaces <strong>{blast.affected_frames.length}</strong>{" "}
                            {blast.affected_frames.length === 1 ? "memory" : "memories"}
                            {blast.pending_kg_promoted > 0
                              ? ` and adds ${blast.pending_kg_promoted} topic link(s)`
                              : ""}
                            .
                          </span>
                        </div>
                        <div style={{ display: "flex", gap: 8 }}>
                          <button
                            className="btn-ink"
                            disabled={busyId === cand.id}
                            onClick={() => resolveCandidate(cand.id, "accept")}
                          >
                            Confirm replacement
                          </button>
                          <button
                            className="btn-ghost"
                            onClick={() =>
                              setPreviewMap((prev) => {
                                const next = { ...prev };
                                delete next[cand.id];
                                return next;
                              })
                            }
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    )}

                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 10,
                        flexWrap: "wrap",
                      }}
                    >
                      <button className="btn-ghost" onClick={() => onInspectMemory(cand.id)}>
                        Inspect quote
                      </button>
                      {!readOnly && (
                        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                          <button
                            className="btn-ink"
                            disabled={busyId === cand.id}
                            onClick={() => resolveCandidate(cand.id, "dismiss")}
                          >
                            Keep current
                          </button>
                          <button
                            className="btn-ghost"
                            disabled={busyId === cand.id}
                            onClick={() => {
                              setEditingId(cand.id);
                              setEditDraft(cand.display_text);
                            }}
                          >
                            <Pencil size={12} />
                            Edit & merge
                          </button>
                          <button
                            className="btn-ghost"
                            disabled={busyId === cand.id}
                            onClick={() => previewAccept(cand.id)}
                          >
                            Use incoming
                          </button>
                        </div>
                      )}
                    </div>
                  </article>
                );
              })
            )}
          </div>
        )}

        {/* Quarantined */}
        {tab === "threats" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <p className="summary-sentence prose-measure">
              Quarantined inputs flagged for prompt injection. Stored as plain text and excluded
              from AI context.
            </p>
            {quarantined.length === 0 ? (
              <div className="surface-box muted text-sm">No quarantined inputs.</div>
            ) : (
              quarantined.map((q) => (
                <article
                  key={q.id}
                  className="surface-box"
                  style={{ borderColor: "var(--danger-ink)", display: "flex", flexDirection: "column", gap: 10 }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                    <h2
                      className="step-title"
                      style={{ display: "inline-flex", alignItems: "center", gap: 7, color: "var(--danger-ink)" }}
                    >
                      <ShieldAlert size={15} />
                      Prompt injection blocked
                    </h2>
                    <span className="step-subtitle mono">
                      {q.provenance[0]?.source_ref ?? q.source}
                    </span>
                  </div>
                  <pre className="quarantine-pre">{q.display_text}</pre>
                </article>
              ))
            )}
          </div>
        )}

        {/* Erased */}
        {tab === "erased" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <p className="summary-sentence prose-measure">
              Erased content is purged; only a one-way hash remains to block re-import.
            </p>
            <div className="surface-box" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <h2 className="step-title tabular">Erased memories ({tombstones.length})</h2>
              {tombstones.length === 0 ? (
                <div className="muted text-sm">None recorded.</div>
              ) : (
                tombstones.map((t) => (
                  <div
                    key={t.id}
                    className="text-sm"
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      gap: 10,
                      padding: "6px 0",
                      borderBottom: "1px solid var(--border-hairline)",
                    }}
                  >
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                      <Trash2 size={13} color="var(--text-tertiary)" />
                      {formatErasureReason(t.reason)} · hash{" "}
                      <span className="mono tertiary">
                        {t.suppression_key_prefix ?? t.content_hash.slice(0, 12)}…
                      </span>
                    </span>
                    <span className="tertiary text-xs tabular">{formatShortDate(t.created_at)}</span>
                  </div>
                ))
              )}
            </div>

            <div className="surface-box" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <h2 className="step-title tabular">Deleted sources ({retractions.length})</h2>
              {retractions.length === 0 ? (
                <div className="muted text-sm">None recorded.</div>
              ) : (
                retractions.map((r) => (
                  <div
                    key={r.source_ref}
                    className="text-sm"
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      gap: 10,
                      padding: "6px 0",
                      borderBottom: "1px solid var(--border-hairline)",
                    }}
                  >
                    <span className="mono">{r.source_ref}</span>
                    <span className="tertiary text-xs tabular">
                      Blocked {formatShortDate(r.retracted_at)}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* Playbooks */}
        {tab === "playbooks" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            {procedures.length === 0 ? (
              <div className="surface-box muted text-sm">No playbooks saved yet.</div>
            ) : (
              procedures.map((proc) => (
                <article
                  key={proc.frame_id}
                  className="surface-box"
                  style={{ display: "flex", flexDirection: "column", gap: 10 }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 8 }}>
                    <h2 className="step-title" style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                      <Terminal size={14} color="var(--accent-trace)" />
                      {proc.name}
                    </h2>
                    <span
                      className="text-xs"
                      style={{
                        fontWeight: 600,
                        color:
                          proc.verification_status === "tested"
                            ? "var(--verified-ink)"
                            : "var(--text-secondary)",
                      }}
                    >
                      {formatProcedureStatus(proc.verification_status)}
                    </span>
                  </div>
                  <div className="muted text-sm prose-measure">
                    <strong>Trigger:</strong> {proc.trigger_condition}
                  </div>
                  <ol
                    className="text-base prose-measure"
                    style={{ margin: 0, paddingLeft: 20, display: "flex", flexDirection: "column", gap: 4 }}
                  >
                    {proc.steps.map((s, i) => (
                      <li key={i}>{s}</li>
                    ))}
                  </ol>
                  {proc.pitfalls.length > 0 && (
                    <div className="recessed-well text-sm prose-measure">
                      <strong style={{ color: "var(--amber-ink)" }}>Pitfalls:</strong>
                      {proc.pitfalls.map((p, i) => (
                        <div key={i} style={{ marginTop: 3 }}>
                          • {p}
                        </div>
                      ))}
                    </div>
                  )}
                  {proc.receipts.length > 0 && (
                    <div className="text-xs" style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                      <span className="step-subtitle">Verification receipts:</span>
                      {proc.receipts.map((r, i) => (
                        <div key={i} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                          <Check size={13} color={r.passed ? "var(--verified-ink)" : "var(--danger-ink)"} />
                          <span className="mono">{r.action}</span>
                          <span className="muted">→ {r.actual}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </article>
              ))
            )}
          </div>
        )}

        {/* Active Goals */}
        {tab === "goals" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            {working.length === 0 ? (
              <div className="surface-box muted text-sm">No active goals recorded.</div>
            ) : (
              working.map((wm) => (
                <article
                  key={wm.session_key}
                  className="surface-box"
                  style={{ display: "flex", flexDirection: "column", gap: 12 }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 8 }}>
                    <h2 className="step-title">{wm.session_key}</h2>
                    <span className="step-subtitle tabular">Updated {formatShortDate(wm.updated_at)}</span>
                  </div>
                  <div className="text-base prose-measure">{wm.goal}</div>
                  {wm.constraints.length > 0 && (
                    <div className="recessed-well text-sm prose-measure">
                      <strong>Constraints:</strong>
                      {wm.constraints.map((c, i) => (
                        <div key={i} style={{ marginTop: 3 }}>
                          • {c}
                        </div>
                      ))}
                    </div>
                  )}
                  {wm.todos.length > 0 && (
                    <div className="text-sm prose-measure" style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                      <strong>Checklist:</strong>
                      {wm.todos.map((t) => (
                        <div key={t.id}>
                          {t.status === "done" ? "✓" : "○"}{" "}
                          <span style={{ textDecoration: t.status === "done" ? "line-through" : undefined }}>
                            {t.content}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </article>
              ))
            )}
          </div>
        )}
      </div>
    </div>
  );
}
