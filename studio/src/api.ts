import type {
  AnchorType,
  BlastRadiusResponse,
  EntityBacklinksResponse,
  FilterPreset,
  GraphResponse,
  GroupByOption,
  NeighborhoodResponse,
  OverviewResponse,
  RecallTraceResponse,
  Scope,
  ScopeSummary,
  SortOption,
  SourceDetailResponse,
  StreamGroup,
  StreamName,
  StudioMeta,
  TimelineResponse,
} from "./types";

function scopeHeaders(scope?: Scope): Record<string, string> {
  if (!scope) return {};
  return {
    "X-GluoMem-Tenant": scope.tenant_id,
    "X-GluoMem-Principal": scope.principal_id,
    "X-GluoMem-Namespace": scope.namespace,
  };
}

async function apiFetch<T>(
  path: string,
  options: { method?: string; scope?: Scope; body?: unknown; signal?: AbortSignal } = {}
): Promise<T> {
  const headers: Record<string, string> = {
    ...scopeHeaders(options.scope),
  };
  if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  const resp = await fetch(`/studio-api${path}`, {
    method: options.method ?? "GET",
    headers,
    signal: options.signal,
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
  });
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const err = await resp.json();
      if (err && typeof err.detail === "string") detail = err.detail;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export interface StreamQueryParams {
  preset?: FilterPreset;
  status?: string;
  kind?: string;
  trust?: string;
  gopId?: string | null;
  entityId?: number | null;
  sourceRef?: string | null;
  sourceType?: string | null;
  dateFrom?: string | null;
  dateTo?: string | null;
  sort?: SortOption;
  groupBy?: GroupByOption;
  q?: string;
  limit?: number;
  offset?: number;
  cursor?: number;
  signal?: AbortSignal;
}

export const studioApi = {
  getMeta: () => apiFetch<StudioMeta>("/meta"),
  getScopes: (scope?: Scope) => apiFetch<{ scopes: ScopeSummary[] }>("/inspect/scopes", { scope }),
  getOverview: (scope: Scope) => apiFetch<OverviewResponse>("/inspect/overview", { scope }),
  getStream: <T = Record<string, unknown>>(
    scope: Scope,
    stream: StreamName,
    params: StreamQueryParams = {}
  ) => {
    const qs = new URLSearchParams();
    if (params.preset) qs.set("preset", params.preset);
    if (params.status) qs.set("status", params.status);
    if (params.kind) qs.set("kind", params.kind);
    if (params.trust) qs.set("trust", params.trust);
    if (params.gopId) qs.set("gop_id", params.gopId);
    if (params.entityId !== undefined && params.entityId !== null) {
      qs.set("entity_id", String(params.entityId));
    }
    if (params.sourceRef) qs.set("source_ref", params.sourceRef);
    if (params.sourceType) qs.set("source_type", params.sourceType);
    if (params.dateFrom) qs.set("date_from", params.dateFrom);
    if (params.dateTo) qs.set("date_to", params.dateTo);
    if (params.sort) qs.set("sort", params.sort);
    if (params.groupBy && params.groupBy !== "none") qs.set("group_by", params.groupBy);
    if (params.q && params.q.trim()) qs.set("q", params.q.trim());
    if (params.limit) qs.set("limit", String(params.limit));
    if (params.offset) qs.set("offset", String(params.offset));
    if (params.cursor) qs.set("cursor", String(params.cursor));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<{
      stream: StreamName;
      total_count: number;
      groups?: StreamGroup[] | null;
      items: T[];
      retractions?: { source_ref: string; retracted_at: string }[];
      next_offset?: number | null;
      next_cursor: number | null;
    }>(`/inspect/streams/${stream}${suffix}`, { scope, signal: params.signal });
  },
  getGraph: (
    scope: Scope,
    params: {
      asOf?: string | null;
      entityTypes?: string[];
      gopId?: string | null;
      q?: string;
      anchorEntityId?: number | null;
      anchorFrameId?: number | null;
      includeRetired?: boolean;
      includePending?: boolean;
      limit?: number;
      signal?: AbortSignal;
    } = {}
  ) => {
    const qs = new URLSearchParams();
    if (params.asOf) qs.set("as_of", params.asOf);
    if (params.entityTypes && params.entityTypes.length > 0) {
      qs.set("entity_types", params.entityTypes.join(","));
    }
    if (params.gopId) qs.set("gop_id", params.gopId);
    if (params.q && params.q.trim()) qs.set("q", params.q.trim());
    if (params.anchorEntityId) qs.set("anchor_entity_id", String(params.anchorEntityId));
    if (params.anchorFrameId) qs.set("anchor_frame_id", String(params.anchorFrameId));
    if (params.includeRetired !== undefined) {
      qs.set("include_retired", String(params.includeRetired));
    }
    if (params.includePending !== undefined) {
      qs.set("include_pending", String(params.includePending));
    }
    if (params.limit) qs.set("limit", String(params.limit));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<GraphResponse>(`/inspect/graph${suffix}`, { scope, signal: params.signal });
  },
  getTimeline: (
    scope: Scope,
    params: {
      bucket?: "day" | "week" | "month";
      preset?: FilterPreset;
      gopId?: string | null;
      entityId?: number | null;
      sourceRef?: string | null;
      q?: string;
      signal?: AbortSignal;
    } = {}
  ) => {
    const qs = new URLSearchParams();
    if (params.bucket) qs.set("bucket", params.bucket);
    if (params.preset) qs.set("preset", params.preset);
    if (params.gopId) qs.set("gop_id", params.gopId);
    if (params.entityId) qs.set("entity_id", String(params.entityId));
    if (params.sourceRef) qs.set("source_ref", params.sourceRef);
    if (params.q && params.q.trim()) qs.set("q", params.q.trim());
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<TimelineResponse>(`/inspect/timeline${suffix}`, {
      scope,
      signal: params.signal,
    });
  },
  getEntityBacklinks: (scope: Scope, entityId: number, asOf?: string | null) => {
    const qs = new URLSearchParams();
    if (asOf) qs.set("as_of", asOf);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<EntityBacklinksResponse>(`/inspect/entities/${entityId}/backlinks${suffix}`, {
      scope,
    });
  },
  getSourceDetail: (scope: Scope, sourceEventId: number) =>
    apiFetch<SourceDetailResponse>(`/inspect/sources/${sourceEventId}`, { scope }),
  getNeighborhood: (
    scope: Scope,
    anchorType: AnchorType,
    anchorId: string,
    asOf?: string | null,
    signal?: AbortSignal
  ) => {
    const qs = new URLSearchParams({
      anchor_type: anchorType,
      anchor_id: anchorId,
      kg_depth: "1",
    });
    if (asOf) qs.set("as_of", asOf);
    return apiFetch<NeighborhoodResponse>(`/inspect/neighborhood?${qs.toString()}`, {
      scope,
      signal,
    });
  },
  traceRecall: (
    scope: Scope,
    payload: { query: string; k?: number; profile?: string; kinds?: string[] }
  ) =>
    apiFetch<RecallTraceResponse>("/inspect/recall:trace", {
      method: "POST",
      scope,
      body: payload,
    }),
  previewBlastRadius: (
    scope: Scope,
    payload: {
      action: "forget" | "forget_version" | "retract_source" | "review_accept" | "review_dismiss";
      frame_id?: number;
      source_ref?: string;
    }
  ) =>
    apiFetch<BlastRadiusResponse>("/inspect/blast-radius", {
      method: "POST",
      scope,
      body: payload,
    }),
  reviewFrame: (
    scope: Scope,
    frameId: number,
    action: "accept" | "edit" | "dismiss",
    editedContent?: string
  ) =>
    apiFetch(`/memories/${frameId}:review`, {
      method: "POST",
      scope,
      body: editedContent ? { action, edited_content: editedContent } : { action },
    }),
  correctFrame: (scope: Scope, frameId: number, newContent: string) =>
    apiFetch(`/memories/${frameId}:correct`, {
      method: "POST",
      scope,
      body: { new_content: newContent },
    }),
  forgetFrame: (scope: Scope, frameId: number) =>
    apiFetch(`/memories/${frameId}`, { method: "DELETE", scope }),
  retractSource: (scope: Scope, sourceRef: string) =>
    apiFetch(`/sources:retract`, {
      method: "POST",
      scope,
      body: { source_ref: sourceRef },
    }),
};
