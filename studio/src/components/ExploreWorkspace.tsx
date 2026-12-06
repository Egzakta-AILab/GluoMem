import { useCallback, useEffect, useState } from "react";
import { Calendar, FileText, List, Network, RefreshCw, Search, X } from "lucide-react";
import type {
  AnchorType,
  FilterPreset,
  GraphResponse,
  GroupByOption,
  InspectorFocus,
  MemoryFrame,
  OverviewResponse,
  ProjectionView,
  Scope,
  SortOption,
  StreamGroup,
  TimelineResponse,
  WorkspaceFilterState,
} from "../types";
import { studioApi } from "../api";
import { formatCompactDate, formatShortDate } from "../humanize";
import { GroupedListView } from "./GroupedListView";
import { TimelineView } from "./TimelineView";
import { GraphView } from "./GraphView";
import { SourcesView } from "./SourcesView";
import { InspectorDrawer } from "./InspectorDrawer";

interface ExploreWorkspaceProps {
  scope: Scope;
  readOnly: boolean;
  devMode: boolean;
  overview: OverviewResponse | null;
  externalAnchor: { type: AnchorType; id: string; nonce: number } | null;
  refreshTick: number;
  onAskAbout: (q: string) => void;
  onMutated: () => void;
}

const DEFAULT_FILTERS: WorkspaceFilterState = {
  q: "",
  preset: "active",
  gopId: null,
  entityId: null,
  entityName: null,
  sourceRef: null,
  dateFrom: null,
  dateTo: null,
  asOf: null,
  entityTypes: [],
  groupBy: "gop",
  sort: "recent",
};

const PAGE_SIZE = 60;

export function ExploreWorkspace({
  scope,
  readOnly,
  devMode,
  overview,
  externalAnchor,
  refreshTick,
  onAskAbout,
  onMutated,
}: ExploreWorkspaceProps) {
  const [projection, setProjection] = useState<ProjectionView>("list");
  const [filters, setFilters] = useState<WorkspaceFilterState>(DEFAULT_FILTERS);
  const [searchInput, setSearchInput] = useState("");
  const [focus, setFocus] = useState<InspectorFocus>(null);
  const [initialSourceEventId, setInitialSourceEventId] = useState<number | null>(null);
  const [retryTick, setRetryTick] = useState(0);

  // List & Timeline stream
  const [frames, setFrames] = useState<MemoryFrame[]>([]);
  const [totalCount, setTotalCount] = useState(0);
  const [serverGroups, setServerGroups] = useState<StreamGroup[] | null>(null);
  const [nextOffset, setNextOffset] = useState<number | null>(null);
  const [framesLoading, setFramesLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  // Timeline histogram
  const [bucketSize, setBucketSize] = useState<"day" | "week" | "month">("week");
  const [timeline, setTimeline] = useState<TimelineResponse | null>(null);

  // Knowledge Graph
  const [graph, setGraph] = useState<GraphResponse | null>(null);
  const [graphLoading, setGraphLoading] = useState(false);
  const [graphAnchorEntityId, setGraphAnchorEntityId] = useState<number | null>(null);

  useEffect(() => {
    setFilters(DEFAULT_FILTERS);
    setSearchInput("");
    setFocus(null);
    setGraphAnchorEntityId(null);
    setLoadError(null);
  }, [scope.tenant_id, scope.principal_id, scope.namespace]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setFilters((prev) => (prev.q === searchInput ? prev : { ...prev, q: searchInput }));
    }, 180);
    return () => window.clearTimeout(timer);
  }, [searchInput]);

  useEffect(() => {
    if (!externalAnchor) return;
    if (externalAnchor.type === "frame") {
      const fid = Number(externalAnchor.id);
      if (Number.isFinite(fid)) {
        setFocus({ kind: "frame", frameId: fid });
        if (projection === "sources") setProjection("list");
      }
    } else if (externalAnchor.type === "entity") {
      const eid = Number(externalAnchor.id);
      if (Number.isFinite(eid)) {
        setFocus({ kind: "entity", entityId: eid });
        if (projection === "sources") setProjection("graph");
      }
    } else if (externalAnchor.type === "gop") {
      setFilters((prev) => ({ ...prev, gopId: externalAnchor.id }));
      setProjection("list");
    } else if (externalAnchor.type === "source_ref") {
      setFilters((prev) => ({ ...prev, sourceRef: externalAnchor.id }));
      setProjection("list");
    } else if (externalAnchor.type === "event") {
      setInitialSourceEventId(Number(externalAnchor.id));
      setProjection("sources");
    }
  }, [externalAnchor]);

  // Fetch paginated memories for List and Timeline
  useEffect(() => {
    if (projection !== "list" && projection !== "timeline") return;
    const controller = new AbortController();
    setFramesLoading(true);
    setLoadError(null);
    studioApi
      .getStream<MemoryFrame>(scope, "frames", {
        preset: filters.preset,
        gopId: filters.gopId,
        entityId: filters.entityId,
        sourceRef: filters.sourceRef,
        dateFrom: filters.dateFrom,
        dateTo: filters.dateTo,
        sort: filters.sort,
        groupBy: projection === "list" ? filters.groupBy : "none",
        q: filters.q || undefined,
        limit: PAGE_SIZE,
        offset: 0,
        signal: controller.signal,
      })
      .then((res) => {
        setFrames(res.items);
        setTotalCount(res.total_count);
        setServerGroups(res.groups ?? null);
        setNextOffset(res.next_offset ?? null);
        setFocus((prev) => {
          if (prev !== null) return prev;
          const first =
            res.items.find((f) => f.frame_type === "B" && f.status === "active") ?? res.items[0];
          return first ? { kind: "frame", frameId: first.id } : null;
        });
      })
      .catch((e) => {
        if (!controller.signal.aborted) {
          setLoadError(e instanceof Error ? e.message : "Could not load memories.");
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setFramesLoading(false);
      });
    return () => controller.abort();
  }, [
    scope,
    projection,
    filters.preset,
    filters.gopId,
    filters.entityId,
    filters.sourceRef,
    filters.dateFrom,
    filters.dateTo,
    filters.sort,
    filters.groupBy,
    filters.q,
    refreshTick,
    retryTick,
  ]);

  const handleLoadMore = useCallback(() => {
    if (nextOffset === null || framesLoading) return;
    setFramesLoading(true);
    setLoadError(null);
    studioApi
      .getStream<MemoryFrame>(scope, "frames", {
        preset: filters.preset,
        gopId: filters.gopId,
        entityId: filters.entityId,
        sourceRef: filters.sourceRef,
        dateFrom: filters.dateFrom,
        dateTo: filters.dateTo,
        sort: filters.sort,
        groupBy: projection === "list" ? filters.groupBy : "none",
        q: filters.q || undefined,
        limit: PAGE_SIZE,
        offset: nextOffset,
      })
      .then((res) => {
        setFrames((prev) => {
          const seen = new Set(prev.map((x) => x.id));
          return [...prev, ...res.items.filter((x) => !seen.has(x.id))];
        });
        setTotalCount(res.total_count);
        setNextOffset(res.next_offset ?? null);
      })
      .catch((e) => {
        setLoadError(e instanceof Error ? e.message : "Could not load more memories.");
      })
      .finally(() => setFramesLoading(false));
  }, [scope, filters, projection, nextOffset, framesLoading]);

  // Fetch Timeline histogram
  useEffect(() => {
    if (projection !== "timeline") return;
    const controller = new AbortController();
    studioApi
      .getTimeline(scope, {
        bucket: bucketSize,
        preset: filters.preset,
        gopId: filters.gopId,
        entityId: filters.entityId,
        sourceRef: filters.sourceRef,
        q: filters.q || undefined,
        signal: controller.signal,
      })
      .then(setTimeline)
      .catch((e) => {
        if (!controller.signal.aborted) {
          setLoadError(e instanceof Error ? e.message : "Could not load timeline.");
        }
      });
    return () => controller.abort();
  }, [
    scope,
    projection,
    bucketSize,
    filters.preset,
    filters.gopId,
    filters.entityId,
    filters.sourceRef,
    filters.q,
    refreshTick,
    retryTick,
  ]);

  // Fetch Interactive Knowledge Graph
  useEffect(() => {
    if (projection !== "graph") return;
    const controller = new AbortController();
    setGraphLoading(true);
    setLoadError(null);
    studioApi
      .getGraph(scope, {
        asOf: filters.asOf,
        entityTypes: filters.entityTypes,
        gopId: filters.gopId,
        anchorEntityId: graphAnchorEntityId,
        includeRetired: true,
        includePending: true,
        limit: 80,
        signal: controller.signal,
      })
      .then(setGraph)
      .catch((e) => {
        if (!controller.signal.aborted) {
          setLoadError(e instanceof Error ? e.message : "Could not load topic graph.");
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setGraphLoading(false);
      });
    return () => controller.abort();
  }, [
    scope,
    projection,
    filters.asOf,
    filters.entityTypes,
    filters.gopId,
    graphAnchorEntityId,
    refreshTick,
    retryTick,
  ]);

  const hasActiveCrossFilters = Boolean(
    filters.gopId ||
      filters.entityId ||
      filters.sourceRef ||
      filters.dateFrom ||
      filters.dateTo ||
      filters.asOf ||
      filters.entityTypes.length > 0 ||
      graphAnchorEntityId !== null
  );

  const activeCleanCount = overview?.frames.active_clean ?? overview?.frames.by_status?.active ?? 0;
  const showSubbar = projection === "list" || projection === "timeline" || hasActiveCrossFilters;

  function resetAllFilters() {
    setFilters(DEFAULT_FILTERS);
    setSearchInput("");
    setGraphAnchorEntityId(null);
  }

  return (
    <div className="explore-shell">
      <div className="explore-header">
        {/* Single Primary Workspace Bar */}
        <div className="explore-bar">
          <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap" }}>
            <div className="seg-group" role="tablist" aria-label="Memory view">
              {(
                [
                  ["list", "List", List],
                  ["timeline", "Timeline", Calendar],
                  ["graph", "Graph", Network],
                  ["sources", "Sources", FileText],
                ] as const
              ).map(([key, label, Icon]) => (
                <button
                  key={key}
                  role="tab"
                  aria-selected={projection === key}
                  className={`seg-btn${projection === key ? " active" : ""}`}
                  onClick={() => setProjection(key)}
                >
                  <Icon size={13} />
                  {label}
                </button>
              ))}
            </div>

            {overview && (
              <p className="summary-sentence tabular">
                <strong>{activeCleanCount}</strong> active ·{" "}
                <strong>{overview.kg.active_entities}</strong> topics ·{" "}
                <strong>{overview.sources.events}</strong> sources
              </p>
            )}
          </div>

          {projection !== "sources" && (
            <div style={{ position: "relative", width: 240, maxWidth: "100%" }}>
              <Search
                size={13}
                color="var(--text-tertiary)"
                style={{
                  position: "absolute",
                  left: 10,
                  top: "50%",
                  transform: "translateY(-50%)",
                  pointerEvents: "none",
                }}
              />
              <input
                className="text-input"
                style={{ paddingLeft: 30, paddingRight: searchInput ? 26 : 10, height: 32 }}
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                aria-label={projection === "graph" ? "Highlight topic on graph" : "Filter memories"}
                placeholder={
                  projection === "graph" ? "Highlight topic on graph..." : "Filter memories..."
                }
              />
              {searchInput && (
                <button
                  onClick={() => setSearchInput("")}
                  aria-label="Clear search"
                  style={{
                    position: "absolute",
                    right: 6,
                    top: "50%",
                    transform: "translateY(-50%)",
                    border: "none",
                    background: "transparent",
                    color: "var(--text-tertiary)",
                    cursor: "pointer",
                    display: "inline-flex",
                  }}
                >
                  <X size={13} />
                </button>
              )}
            </div>
          )}
        </div>

        {/* Contextual Secondary Bar (hidden in Sources and clean Graph views) */}
        {showSubbar && projection !== "sources" && (
          <div className="explore-subbar">
            <div className="filter-strip">
              {(projection === "list" || projection === "timeline") && (
                <>
                  {(
                    [
                      ["active", "Active"],
                      ["rules", "Rules"],
                      ["playbooks", "Playbooks"],
                      ["all", "All"],
                    ] as [FilterPreset, string][]
                  ).map(([presetKey, label]) => (
                    <button
                      key={presetKey}
                      className={`filter-chip${filters.preset === presetKey ? " active" : ""}`}
                      aria-pressed={filters.preset === presetKey}
                      onClick={() => setFilters((prev) => ({ ...prev, preset: presetKey }))}
                    >
                      {label}
                    </button>
                  ))}
                  <button
                    className={`filter-chip${filters.preset === "history" ? " active" : ""}`}
                    aria-pressed={filters.preset === "history"}
                    onClick={() =>
                      setFilters((prev) => ({
                        ...prev,
                        preset: prev.preset === "history" ? "active" : "history",
                      }))
                    }
                  >
                    History
                  </button>
                </>
              )}

              {filters.gopId && (
                <span className="active-filter-chip">
                  Thread: {filters.gopId}
                  <button
                    onClick={() => setFilters((p) => ({ ...p, gopId: null }))}
                    aria-label="Remove thread filter"
                  >
                    <X size={11} />
                  </button>
                </span>
              )}
              {filters.entityId && (
                <span className="active-filter-chip">
                  Topic: {filters.entityName ?? `#${filters.entityId}`}
                  <button
                    onClick={() =>
                      setFilters((p) => ({ ...p, entityId: null, entityName: null }))
                    }
                    aria-label="Remove topic filter"
                  >
                    <X size={11} />
                  </button>
                </span>
              )}
              {filters.sourceRef && (
                <span className="active-filter-chip">
                  Source: {filters.sourceRef}
                  <button
                    onClick={() => setFilters((p) => ({ ...p, sourceRef: null }))}
                    aria-label="Remove source filter"
                  >
                    <X size={11} />
                  </button>
                </span>
              )}
              {(filters.dateFrom || filters.dateTo) && (
                <span className="active-filter-chip">
                  {formatCompactDate(filters.dateFrom)} – {formatCompactDate(filters.dateTo)}
                  <button
                    onClick={() => setFilters((p) => ({ ...p, dateFrom: null, dateTo: null }))}
                    aria-label="Remove date filter"
                  >
                    <X size={11} />
                  </button>
                </span>
              )}
              {filters.asOf && (
                <span className="active-filter-chip">
                  As of {formatShortDate(filters.asOf)}
                  <button
                    onClick={() => setFilters((p) => ({ ...p, asOf: null }))}
                    aria-label="Return to live view"
                  >
                    <X size={11} />
                  </button>
                </span>
              )}
              {graphAnchorEntityId !== null && (
                <span className="active-filter-chip">
                  Focused subgraph
                  <button
                    onClick={() => setGraphAnchorEntityId(null)}
                    aria-label="Show full graph"
                  >
                    <X size={11} />
                  </button>
                </span>
              )}
              {hasActiveCrossFilters && (
                <button className="hud-btn" onClick={resetAllFilters}>
                  Reset
                </button>
              )}
            </div>

            {projection === "list" && (
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <label className="text-xs tertiary" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  Group
                  <select
                    className="scope-select bordered"
                    value={filters.groupBy}
                    onChange={(e) =>
                      setFilters((p) => ({ ...p, groupBy: e.target.value as GroupByOption }))
                    }
                  >
                    <option value="gop">Thread</option>
                    <option value="kind">Type</option>
                    <option value="month">Month</option>
                    <option value="status">Status</option>
                    <option value="source">Origin</option>
                    <option value="none">Flat</option>
                  </select>
                </label>

                <label className="text-xs tertiary" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  Sort
                  <select
                    className="scope-select bordered"
                    value={filters.sort}
                    onChange={(e) =>
                      setFilters((p) => ({ ...p, sort: e.target.value as SortOption }))
                    }
                  >
                    <option value="recent">Newest</option>
                    <option value="accessed">Most used</option>
                    <option value="importance">Importance</option>
                    <option value="oldest">Oldest</option>
                  </select>
                </label>

                <span className="tabular tertiary text-xs linear-row-hide-md">
                  {frames.length}/{totalCount}
                </span>
              </div>
            )}
          </div>
        )}
      </div>

      {loadError && (
        <div role="alert" className="notice-bar error" style={{ margin: "10px 18px 0" }}>
          <span>{loadError}</span>
          <button className="btn-ghost" onClick={() => setRetryTick((t) => t + 1)}>
            <RefreshCw size={12} />
            Retry
          </button>
        </div>
      )}

      {/* Main Projection Pane + Dismissible Contextual Right Inspector */}
      <div className="explore-main">
        <div className="projection-pane">
          {projection === "list" && (
            <GroupedListView
              frames={frames}
              totalCount={totalCount}
              serverGroups={serverGroups}
              hasMore={nextOffset !== null}
              loading={framesLoading}
              devMode={devMode}
              groupBy={filters.groupBy}
              selectedFrameId={focus?.kind === "frame" ? focus.frameId : null}
              onSelectFrame={(frameId) => setFocus({ kind: "frame", frameId })}
              onFilterGop={(gopId) => setFilters((p) => ({ ...p, gopId }))}
              onLoadMore={handleLoadMore}
              onResetFilters={hasActiveCrossFilters || filters.q ? resetAllFilters : undefined}
            />
          )}

          {projection === "timeline" && (
            <TimelineView
              timeline={timeline}
              bucketSize={bucketSize}
              onBucketSizeChange={setBucketSize}
              frames={frames}
              totalCount={totalCount}
              hasMore={nextOffset !== null}
              loading={framesLoading}
              devMode={devMode}
              dateFrom={filters.dateFrom}
              dateTo={filters.dateTo}
              selectedFrameId={focus?.kind === "frame" ? focus.frameId : null}
              onSelectDateRange={(dateFrom, dateTo) =>
                setFilters((p) => ({ ...p, dateFrom, dateTo }))
              }
              onSelectFrame={(frameId) => setFocus({ kind: "frame", frameId })}
              onFilterGop={(gopId) => setFilters((p) => ({ ...p, gopId }))}
              onLoadMore={handleLoadMore}
            />
          )}

          {projection === "graph" && (
            <GraphView
              graph={graph}
              loading={graphLoading}
              highlightQuery={filters.q}
              selectedEntityId={focus?.kind === "entity" ? focus.entityId : null}
              asOf={filters.asOf}
              entityTypes={filters.entityTypes}
              onSelectEntity={(entityId) => setFocus({ kind: "entity", entityId })}
              onClearSelection={() => setFocus(null)}
              onExpandEntity={(entityId) => {
                setGraphAnchorEntityId(entityId);
                setFocus({ kind: "entity", entityId });
              }}
              onAsOfChange={(asOf) => setFilters((p) => ({ ...p, asOf }))}
              onToggleEntityType={(etype) =>
                setFilters((p) => {
                  const exists = p.entityTypes.includes(etype);
                  return {
                    ...p,
                    entityTypes: exists
                      ? p.entityTypes.filter((x) => x !== etype)
                      : [...p.entityTypes, etype],
                  };
                })
              }
            />
          )}

          {projection === "sources" && (
            <SourcesView
              scope={scope}
              readOnly={readOnly}
              initialEventId={initialSourceEventId}
              onSelectFrame={(frameId) => {
                setFocus({ kind: "frame", frameId });
                setProjection("list");
              }}
              onFilterBySource={(sourceRef) => {
                setFilters((p) => ({ ...p, sourceRef }));
                setProjection("list");
              }}
              onMutated={onMutated}
            />
          )}
        </div>

        {projection !== "sources" && focus !== null && (
          <InspectorDrawer
            scope={scope}
            readOnly={readOnly}
            devMode={devMode}
            focus={focus}
            asOf={filters.asOf}
            onClose={() => setFocus(null)}
            onSelectFrame={(frameId, viaEntity) =>
              setFocus({
                kind: "frame",
                frameId,
                viaEntityId: viaEntity?.id,
                viaEntityName: viaEntity?.name,
              })
            }
            onSelectEntity={(entityId) => setFocus({ kind: "entity", entityId })}
            onFilterByEntity={(entityId, entityName) => {
              setFilters((p) => ({ ...p, entityId, entityName }));
              setProjection("list");
            }}
            onFilterByGop={(gopId) => {
              setFilters((p) => ({ ...p, gopId }));
              setProjection("list");
            }}
            onOpenSource={(sourceEventId) => {
              setInitialSourceEventId(sourceEventId);
              setProjection("sources");
            }}
            onExpandToGraph={(entityId) => {
              if (entityId) setFocus({ kind: "entity", entityId });
              setProjection("graph");
            }}
            onAskAbout={onAskAbout}
            onMutated={onMutated}
          />
        )}
      </div>
    </div>
  );
}
