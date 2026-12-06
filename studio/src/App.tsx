import { useCallback, useEffect, useState } from "react";
import { Code2, Moon, RefreshCw, Search, Sun } from "lucide-react";
import type {
  AnchorType,
  MemoryFrame,
  NeighborhoodResponse,
  OverviewResponse,
  RecallTraceResponse,
  Scope,
  ScopeSummary,
  StudioMeta,
  StudioMode,
} from "./types";
import { studioApi } from "./api";
import { shortcutKeyLabel } from "./humanize";
import { GluoMemLogo } from "./components/CodecMark";
import { ExploreWorkspace } from "./components/ExploreWorkspace";
import { AskRecallView } from "./components/AskRecallView";
import { AttentionView } from "./components/AttentionView";
import { CommandPalette } from "./components/CommandPalette";

function scopeKey(s: Scope): string {
  return `${s.tenant_id}/${s.principal_id}/${s.namespace}`;
}

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = window.localStorage.getItem("gluomem-studio-theme");
    return saved === "dark" ? "dark" : "light";
  });
  const [devMode, setDevMode] = useState<boolean>(() => {
    return window.localStorage.getItem("gluomem-studio-dev") === "true";
  });
  const [mode, setMode] = useState<StudioMode>("lineage");
  const [cmdOpen, setCmdOpen] = useState(false);

  const [meta, setMeta] = useState<StudioMeta | null>(null);
  const [scopes, setScopes] = useState<ScopeSummary[]>([]);
  const [scope, setScope] = useState<Scope | null>(null);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);
  const [bootNonce, setBootNonce] = useState(0);

  const [externalAnchor, setExternalAnchor] = useState<{
    type: AnchorType;
    id: string;
    nonce: number;
  } | null>(null);

  // Recall Lab state (loaded on demand when opening Recall Lab)
  const [recallQuery, setRecallQuery] = useState("");
  const [recallProfile, setRecallProfile] = useState("balanced");
  const [recallTopK, setRecallTopK] = useState(10);
  const [recallTrace, setRecallTrace] = useState<RecallTraceResponse | null>(null);
  const [recallLoading, setRecallLoading] = useState(false);
  const [recallError, setRecallError] = useState<string | null>(null);
  const [recallFocusedId, setRecallFocusedId] = useState<number | null>(null);
  const [recallNeighborhood, setRecallNeighborhood] = useState<NeighborhoodResponse | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    window.localStorage.setItem("gluomem-studio-theme", theme);
  }, [theme]);

  useEffect(() => {
    window.localStorage.setItem("gluomem-studio-dev", String(devMode));
  }, [devMode]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    let cancelled = false;
    setBootError(null);
    studioApi
      .getMeta()
      .then(async (m) => {
        if (cancelled) return;
        setMeta(m);
        const sRes = await studioApi.getScopes(m.default_scope);
        if (cancelled) return;
        setScopes(sRes.scopes);
        const initial =
          sRes.scopes.find((x) => scopeKey(x.scope) === scopeKey(m.default_scope))?.scope ??
          sRes.scopes[0]?.scope ??
          m.default_scope;
        setScope(initial);
      })
      .catch((e) => {
        if (!cancelled) {
          setBootError(e instanceof Error ? e.message : "Could not reach the Studio server.");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [bootNonce]);

  useEffect(() => {
    if (!scope) return;
    let cancelled = false;
    studioApi
      .getOverview(scope)
      .then((ov) => {
        if (cancelled) return;
        setOverview(ov);
        setRecallQuery((prev) => {
          if (prev) return prev;
          const top = ov.kg.top_entities?.[0];
          return top ? `What is the current setup for ${top}?` : "What decisions changed recently?";
        });
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [scope, refreshTick]);

  useEffect(() => {
    setRecallTrace(null);
    setRecallFocusedId(null);
    setRecallNeighborhood(null);
    setRecallError(null);
    setRecallQuery("");
  }, [scope?.tenant_id, scope?.principal_id, scope?.namespace]);

  const runRecallTrace = useCallback(
    async (qOverride?: string, kOverride?: number, profileOverride?: string) => {
      if (!scope) return;
      const effQuery = (qOverride ?? recallQuery).trim();
      if (!effQuery) return;
      setRecallLoading(true);
      setRecallError(null);
      try {
        const res = await studioApi.traceRecall(scope, {
          query: effQuery,
          k: kOverride ?? recallTopK,
          profile: profileOverride ?? recallProfile,
        });
        setRecallTrace(res);
        setRecallFocusedId(res.candidates[0]?.frame.id ?? null);
      } catch (e) {
        setRecallError(e instanceof Error ? e.message : "Recall query failed. Try again.");
      } finally {
        setRecallLoading(false);
      }
    },
    [scope, recallQuery, recallTopK, recallProfile]
  );

  useEffect(() => {
    if (mode !== "recall" || !scope || recallTrace || recallLoading || !recallQuery.trim()) return;
    runRecallTrace(recallQuery).catch(() => {});
  }, [mode, scope, recallTrace, recallLoading, recallQuery, runRecallTrace]);

  useEffect(() => {
    if (mode !== "recall" || !scope || !recallFocusedId) return;
    const controller = new AbortController();
    studioApi
      .getNeighborhood(scope, "frame", String(recallFocusedId), null, controller.signal)
      .then(setRecallNeighborhood)
      .catch(() => {});
    return () => controller.abort();
  }, [mode, scope, recallFocusedId]);

  const recallFocusedFrame: MemoryFrame | null =
    recallNeighborhood?.frames.items.find((f) => f.id === recallFocusedId) ??
    recallTrace?.candidates.find((c) => c.frame.id === recallFocusedId)?.frame ??
    null;

  const attentionCount =
    (overview?.frames.review_queue ?? 0) + (overview?.frames.quarantined ?? 0);

  function handleAnchor(type: AnchorType, id: string) {
    setMode("lineage");
    setExternalAnchor({ type, id, nonce: Date.now() });
  }

  function handleMutated() {
    setRefreshTick((t) => t + 1);
    if (mode === "recall" && recallQuery.trim()) {
      runRecallTrace().catch(() => {});
    }
  }

  const kbdHint = shortcutKeyLabel();

  if (bootError) {
    return (
      <div className="studio-shell" style={{ display: "grid", placeItems: "center", padding: 24 }}>
        <div className="surface-box prose-measure" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <h1 className="step-title">Can&apos;t connect to GluoMem Studio</h1>
          <p className="text-sm muted" style={{ margin: 0 }}>
            {bootError}. Check that <span className="mono">gluomem studio</span> is running on
            localhost, then retry.
          </p>
          <div>
            <button className="btn-ink" onClick={() => setBootNonce((n) => n + 1)}>
              <RefreshCw size={13} />
              Retry connection
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-mark">
            <GluoMemLogo />
            <span>GluoMem</span>
          </div>

          {scope && (
            <div className="scope-picker">
              <select
                className="scope-select"
                value={scopeKey(scope)}
                onChange={(e) => {
                  const match = scopes.find((s) => scopeKey(s.scope) === e.target.value);
                  if (match) setScope(match.scope);
                }}
                aria-label="Workspace scope"
              >
                {scopes.length > 0 ? (
                  scopes.map((s) => (
                    <option key={scopeKey(s.scope)} value={scopeKey(s.scope)}>
                      {s.scope.principal_id} · {s.scope.namespace}
                    </option>
                  ))
                ) : (
                  <option value={scopeKey(scope)}>
                    {scope.principal_id} · {scope.namespace}
                  </option>
                )}
              </select>
              {devMode && overview && (
                <span className="mono tertiary text-xs">gen {overview.scope_generation}</span>
              )}
            </div>
          )}

          {meta?.read_only && <span className="readonly-pill">Read-only</span>}
        </div>

        <nav className="mode-tabs" aria-label="Main sections">
          <button
            className={`mode-tab${mode === "lineage" ? " active" : ""}`}
            aria-current={mode === "lineage" ? "page" : undefined}
            onClick={() => setMode("lineage")}
          >
            Memories
          </button>
          <button
            className={`mode-tab${mode === "recall" ? " active" : ""}`}
            aria-current={mode === "recall" ? "page" : undefined}
            onClick={() => setMode("recall")}
          >
            Recall Lab
          </button>
          <button
            className={`mode-tab${mode === "gate" ? " active" : ""}`}
            aria-current={mode === "gate" ? "page" : undefined}
            onClick={() => setMode("gate")}
          >
            Attention
            {attentionCount > 0 && <span className="count-badge">{attentionCount}</span>}
          </button>
        </nav>

        <div className="topbar-right">
          <button
            className="icon-btn"
            onClick={() => setCmdOpen(true)}
            title={`Quick jump (${kbdHint})`}
            aria-label={`Quick jump (${kbdHint})`}
          >
            <Search size={14} />
            <span className="mono tertiary text-xs">{kbdHint}</span>
          </button>

          <button
            className={`icon-btn${devMode ? " active" : ""}`}
            aria-pressed={devMode}
            onClick={() => setDevMode((v) => !v)}
            title="Show codec frames, ranking math, and raw JSON"
          >
            <Code2 size={14} />
            <span>Developer</span>
          </button>

          <button
            className="icon-btn"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
            title={theme === "light" ? "Switch to dark theme" : "Switch to light theme"}
            aria-label={theme === "light" ? "Switch to dark theme" : "Switch to light theme"}
          >
            {theme === "light" ? <Moon size={14} /> : <Sun size={14} />}
          </button>
        </div>
      </header>

      <div className="studio-body">
        {mode === "lineage" && scope && (
          <ExploreWorkspace
            scope={scope}
            readOnly={Boolean(meta?.read_only)}
            devMode={devMode}
            overview={overview}
            externalAnchor={externalAnchor}
            refreshTick={refreshTick}
            onAskAbout={(q) => {
              setRecallQuery(q);
              setMode("recall");
              runRecallTrace(q);
            }}
            onMutated={handleMutated}
          />
        )}

        {mode === "recall" && (
          <AskRecallView
            devMode={devMode}
            overview={overview}
            query={recallQuery}
            profile={recallProfile}
            profiles={overview?.scoring_profiles ?? ["balanced"]}
            topK={recallTopK}
            trace={recallTrace}
            loading={recallLoading}
            error={recallError}
            selectedFrame={recallFocusedFrame}
            neighborhood={recallNeighborhood}
            onQueryChange={setRecallQuery}
            onProfileChange={(p) => {
              setRecallProfile(p);
              if (recallQuery.trim()) runRecallTrace(recallQuery, recallTopK, p);
            }}
            onTopKChange={setRecallTopK}
            onRunTrace={(q, k) => runRecallTrace(q, k)}
            onSelectFrame={setRecallFocusedId}
            onOpenInMemories={(fid) => handleAnchor("frame", String(fid))}
            onAnchor={handleAnchor}
          />
        )}

        {mode === "gate" && scope && (
          <AttentionView
            scope={scope}
            readOnly={Boolean(meta?.read_only)}
            onInspectMemory={(fid) => handleAnchor("frame", String(fid))}
            onMutated={handleMutated}
          />
        )}
      </div>

      {cmdOpen && scope && (
        <CommandPalette
          scope={scope}
          onClose={() => setCmdOpen(false)}
          onAnchor={handleAnchor}
          onTraceQuery={(q) => {
            setRecallQuery(q);
            setMode("recall");
            runRecallTrace(q);
          }}
        />
      )}
    </div>
  );
}
