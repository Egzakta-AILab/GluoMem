import { useEffect, useMemo, useRef, useState } from "react";
import { Clock, Maximize, Pause, Play, ZoomIn, ZoomOut } from "lucide-react";
import type { GraphEdge, GraphResponse } from "../types";
import {
  computeClusteredLayout,
  computeRadialEgoLayout,
  type SimNode,
} from "../graph/forceLayout";
import { formatEntityType, formatRelationVerb, formatShortDate } from "../humanize";

interface GraphViewProps {
  graph: GraphResponse | null;
  loading: boolean;
  highlightQuery: string;
  selectedEntityId: number | null;
  asOf: string | null;
  entityTypes: string[];
  onSelectEntity: (entityId: number) => void;
  onClearSelection: () => void;
  onExpandEntity: (entityId: number) => void;
  onAsOfChange: (iso: string | null) => void;
  onToggleEntityType: (etype: string) => void;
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

function readColors() {
  const cs = getComputedStyle(document.documentElement);
  const g = (v: string, fb: string) => cs.getPropertyValue(v).trim() || fb;
  return {
    bg: g("--bg-canvas", "#fafafa"),
    surface: g("--bg-surface", "#ffffff"),
    textPrimary: g("--text-primary", "#09090b"),
    textSecondary: g("--text-secondary", "#3f3f46"),
    textTertiary: g("--text-tertiary", "#5c5c68"),
    accent: g("--accent-trace", "#4338ca"),
    amber: g("--amber-dot", "#d97706"),
    border: g("--border-strong", "rgba(9,9,11,0.17)"),
    byType: (t: string) => g(ENTITY_COLOR_VAR[t.toLowerCase()] ?? "--kg-concept", "#7c3aed"),
  };
}

export function GraphView({
  graph,
  loading,
  highlightQuery,
  selectedEntityId,
  asOf,
  entityTypes,
  onSelectEntity,
  onClearSelection,
  onExpandEntity,
  onAsOfChange,
  onToggleEntityType,
}: GraphViewProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const nodesRef = useRef<SimNode[]>([]);
  const camRef = useRef({ x: 0, y: 0, zoom: 0.92 });
  const dragRef = useRef<{
    mode: "none" | "pan" | "node";
    nodeId: number | null;
    startX: number;
    startY: number;
    camStartX: number;
    camStartY: number;
    moved: boolean;
  }>({ mode: "none", nodeId: null, startX: 0, startY: 0, camStartX: 0, camStartY: 0, moved: false });

  const [layoutMode, setLayoutMode] = useState<"clustered" | "radial">("clustered");
  const [showRetired, setShowRetired] = useState(true);
  const [showEdgeLabels, setShowEdgeLabels] = useState(false);
  const [hoveredId, setHoveredId] = useState<number | null>(null);
  const [tooltip, setTooltip] = useState<{ x: number; y: number; text: string; sub: string } | null>(
    null
  );
  const [playing, setPlaying] = useState(false);
  const [redrawTick, setRedrawTick] = useState(0);

  const visibleEdges = useMemo(() => {
    if (!graph) return [] as GraphEdge[];
    return showRetired ? graph.edges : graph.edges.filter((e) => e.active_at_view);
  }, [graph, showRetired]);

  useEffect(() => {
    if (!graph) return;
    const base = computeClusteredLayout(graph.nodes, graph.edges, 160);
    if (layoutMode === "radial" && selectedEntityId !== null) {
      nodesRef.current = computeRadialEgoLayout(base, graph.edges, selectedEntityId);
    } else {
      nodesRef.current = base;
    }
    setRedrawTick((t) => t + 1);
  }, [graph, layoutMode, selectedEntityId]);

  const fitView = () => {
    const wrap = wrapRef.current;
    const nodes = nodesRef.current;
    if (!wrap || nodes.length === 0) return;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const n of nodes) {
      minX = Math.min(minX, n.x - 60);
      maxX = Math.max(maxX, n.x + 60);
      minY = Math.min(minY, n.y - 50);
      maxY = Math.max(maxY, n.y + 50);
    }
    const w = wrap.clientWidth;
    const h = wrap.clientHeight;
    const spanX = Math.max(200, maxX - minX);
    const spanY = Math.max(200, maxY - minY);
    // Reserve breathing room for top HUD and bottom scrubber
    const zoom = Math.max(0.45, Math.min(1.2, Math.min((w - 110) / spanX, (h - 190) / spanY)));
    camRef.current = { x: -(minX + maxX) / 2, y: -(minY + maxY) / 2 + 12, zoom };
    setRedrawTick((t) => t + 1);
  };

  useEffect(() => {
    if (graph && graph.nodes.length > 0) {
      fitView();
    }
  }, [graph?.scope_generation, graph?.nodes.length, layoutMode]);

  const checkpoints = useMemo(() => {
    const cps = graph?.checkpoints ?? [];
    return [...cps.map((c) => ({ label: formatShortDate(c.date), iso: c.iso })), { label: "Live", iso: null }];
  }, [graph?.checkpoints]);

  const activeCpIdx = useMemo(() => {
    if (!asOf) return Math.max(0, checkpoints.length - 1);
    const d = asOf.slice(0, 10);
    const i = checkpoints.findIndex((c) => c.iso?.startsWith(d));
    return i >= 0 ? i : Math.max(0, checkpoints.length - 1);
  }, [asOf, checkpoints]);

  useEffect(() => {
    if (!playing || checkpoints.length <= 1) return;
    const timer = window.setInterval(() => {
      const next = activeCpIdx + 1;
      if (next >= checkpoints.length) {
        setPlaying(false);
        onAsOfChange(null);
      } else {
        onAsOfChange(checkpoints[next].iso);
      }
    }, 950);
    return () => window.clearInterval(timer);
  }, [playing, activeCpIdx, checkpoints, onAsOfChange]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const w = wrap.clientWidth;
      const h = wrap.clientHeight;
      if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const colors = readColors();
      const cam = camRef.current;
      const nodes = nodesRef.current;
      const byId = new Map(nodes.map((n) => [n.id, n]));

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      // Subtle architectural dot grid
      const step = 28 * cam.zoom;
      if (step >= 12) {
        ctx.fillStyle = colors.border;
        ctx.globalAlpha = 0.25;
        const offX = ((w / 2 + cam.x * cam.zoom) % step + step) % step;
        const offY = ((h / 2 + cam.y * cam.zoom) % step + step) % step;
        for (let gx = offX; gx < w; gx += step) {
          for (let gy = offY; gy < h; gy += step) {
            ctx.fillRect(gx, gy, 1.2, 1.2);
          }
        }
        ctx.globalAlpha = 1;
      }

      ctx.translate(w / 2, h / 2);
      ctx.scale(cam.zoom, cam.zoom);
      ctx.translate(cam.x, cam.y);

      const focusId = hoveredId ?? selectedEntityId;
      const neighborSet = new Set<number>();
      if (focusId !== null) {
        neighborSet.add(focusId);
        for (const e of visibleEdges) {
          if (e.source_id === focusId) neighborSet.add(e.target_id);
          if (e.target_id === focusId) neighborSet.add(e.source_id);
        }
      }

      const searchMatch = highlightQuery.trim().toLowerCase();

      const pairGroups = new Map<string, GraphEdge[]>();
      for (const e of visibleEdges) {
        const key = `${Math.min(e.source_id, e.target_id)}:${Math.max(e.source_id, e.target_id)}`;
        const arr = pairGroups.get(key) ?? [];
        arr.push(e);
        pairGroups.set(key, arr);
      }

      // 1. Edges (with collision-culled verb labels)
      const edgeLabelBoxes: { x1: number; y1: number; x2: number; y2: number }[] = [];
      for (const group of pairGroups.values()) {
        group.forEach((e, idx) => {
          const a = byId.get(e.source_id);
          const b = byId.get(e.target_id);
          if (!a || !b) return;
          const isLinkedToFocus =
            focusId !== null && (e.source_id === focusId || e.target_id === focusId);
          const dimmed = focusId !== null && !isLinkedToFocus;
          const retired = !e.active_at_view;

          const mx = (a.x + b.x) / 2;
          const my = (a.y + b.y) / 2;
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const len = Math.sqrt(dx * dx + dy * dy) || 1;
          const offset = (idx - (group.length - 1) / 2) * 26;
          const cpx = mx - (dy / len) * offset;
          const cpy = my + (dx / len) * offset;

          ctx.save();
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.quadraticCurveTo(cpx, cpy, b.x, b.y);
          ctx.strokeStyle = isLinkedToFocus
            ? retired
              ? colors.amber
              : colors.accent
            : colors.border;
          ctx.lineWidth = isLinkedToFocus ? 2 : retired ? 1.1 : 1.35;
          ctx.globalAlpha = !e.existed_at_view ? 0.08 : dimmed ? 0.14 : retired ? 0.52 : 0.78;
          if (retired) ctx.setLineDash([4, 4]);
          ctx.stroke();

          const t = 0.86;
          const ax = (1 - t) * (1 - t) * a.x + 2 * (1 - t) * t * cpx + t * t * b.x;
          const ay = (1 - t) * (1 - t) * a.y + 2 * (1 - t) * t * cpy + t * t * b.y;
          const ang = Math.atan2(b.y - cpy, b.x - cpx);
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(ax - Math.cos(ang - 0.4) * 6, ay - Math.sin(ang - 0.4) * 6);
          ctx.lineTo(ax - Math.cos(ang + 0.4) * 6, ay - Math.sin(ang + 0.4) * 6);
          ctx.closePath();
          ctx.fillStyle = ctx.strokeStyle;
          ctx.fill();

          if ((isLinkedToFocus || showEdgeLabels) && e.existed_at_view && !dimmed) {
            const lx = 0.25 * a.x + 0.5 * cpx + 0.25 * b.x;
            const ly = 0.25 * a.y + 0.5 * cpy + 0.25 * b.y;
            const label = formatRelationVerb(e.relation_type);
            ctx.font = '500 10.5px "Inter Variable", "Inter", system-ui, sans-serif';
            const tw = ctx.measureText(label).width + 10;
            const ebox = { x1: lx - tw / 2, y1: ly - 9, x2: lx + tw / 2, y2: ly + 9 };
            const collides = edgeLabelBoxes.some(
              (bx) => !(ebox.x2 < bx.x1 || ebox.x1 > bx.x2 || ebox.y2 < bx.y1 || ebox.y1 > bx.y2)
            );
            if (!collides) {
              edgeLabelBoxes.push(ebox);
              ctx.globalAlpha = 0.94;
              ctx.fillStyle = colors.surface;
              ctx.fillRect(lx - tw / 2, ly - 8, tw, 16);
              ctx.fillStyle = retired ? colors.amber : colors.textSecondary;
              ctx.textAlign = "center";
              ctx.textBaseline = "middle";
              ctx.fillText(label, lx, ly);
            }
          }
          ctx.restore();
        });
      }

      // 2. Nodes
      const labelQueue: SimNode[] = [];
      for (const n of nodes) {
        const isSelected = n.id === selectedEntityId;
        const isHovered = n.id === hoveredId;
        const isNeighbor = neighborSet.has(n.id);
        const matchesSearch = searchMatch ? n.name.toLowerCase().includes(searchMatch) : false;
        const dimmed =
          (focusId !== null && !isNeighbor) || (searchMatch.length > 0 && !matchesSearch);

        ctx.save();
        ctx.globalAlpha = !n.existed_at_view ? 0.12 : dimmed ? 0.2 : n.active_at_view ? 1 : 0.55;

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = n.active_at_view ? colors.byType(n.entity_type) : colors.surface;
        ctx.fill();
        ctx.lineWidth = isSelected || isHovered || matchesSearch ? 2.5 : 1.5;
        ctx.strokeStyle =
          isSelected || matchesSearch
            ? colors.accent
            : n.active_at_view
              ? colors.surface
              : colors.textTertiary;
        if (!n.active_at_view) ctx.setLineDash([3, 2]);
        ctx.stroke();

        if (isSelected) {
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.arc(n.x, n.y, n.r + 4.5, 0, Math.PI * 2);
          ctx.strokeStyle = colors.accent;
          ctx.lineWidth = 1.5;
          ctx.globalAlpha = 0.72;
          ctx.stroke();
        }
        ctx.restore();

        if (!dimmed || isSelected || isHovered || matchesSearch) {
          labelQueue.push(n);
        }
      }

      // 3. Collision-culled crisp node labels
      labelQueue.sort((a, b) => {
        const aPrio = a.id === selectedEntityId || a.id === hoveredId ? 1000 : a.active_frame_count * 2 + a.degree;
        const bPrio = b.id === selectedEntityId || b.id === hoveredId ? 1000 : b.active_frame_count * 2 + b.degree;
        return bPrio - aPrio;
      });
      const placedBoxes: { x1: number; y1: number; x2: number; y2: number }[] = [];
      ctx.font = '500 11.5px "Inter Variable", "Inter", system-ui, sans-serif';
      ctx.textAlign = "center";
      ctx.textBaseline = "top";

      for (const n of labelQueue) {
        if (cam.zoom < 0.6 && n.id !== selectedEntityId && n.id !== hoveredId && placedBoxes.length > 14) {
          break;
        }
        const text = n.name;
        const tw = ctx.measureText(text).width + 8;
        const ly = n.y + n.r + 4;
        const box = { x1: n.x - tw / 2, y1: ly, x2: n.x + tw / 2, y2: ly + 16 };
        const collides = placedBoxes.some(
          (b) => !(box.x2 < b.x1 || box.x1 > b.x2 || box.y2 < b.y1 || box.y1 > b.y2)
        );
        if (collides && n.id !== selectedEntityId && n.id !== hoveredId) continue;
        placedBoxes.push(box);

        ctx.save();
        ctx.globalAlpha = !n.existed_at_view ? 0.18 : 0.95;
        ctx.fillStyle = colors.bg;
        ctx.fillRect(box.x1, box.y1 - 1, tw, 16);
        ctx.fillStyle = n.id === selectedEntityId ? colors.accent : colors.textPrimary;
        ctx.fillText(text, n.x, ly);
        ctx.restore();
      }

      ctx.restore();
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [graph, visibleEdges, selectedEntityId, hoveredId, highlightQuery, showEdgeLabels, redrawTick]);

  function screenToWorld(clientX: number, clientY: number) {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const cam = camRef.current;
    return {
      sx,
      sy,
      wx: (sx - rect.width / 2) / cam.zoom - cam.x,
      wy: (sy - rect.height / 2) / cam.zoom - cam.y,
    };
  }

  function findHitNode(wx: number, wy: number): SimNode | null {
    const nodes = nodesRef.current;
    for (let i = nodes.length - 1; i >= 0; i--) {
      const n = nodes[i];
      const dx = wx - n.x;
      const dy = wy - n.y;
      if (dx * dx + dy * dy <= (n.r + 6) * (n.r + 6)) return n;
    }
    return null;
  }

  function handlePointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    const { wx, wy } = screenToWorld(e.clientX, e.clientY);
    const hit = findHitNode(wx, wy);
    e.currentTarget.setPointerCapture(e.pointerId);
    if (hit) {
      dragRef.current = {
        mode: "node",
        nodeId: hit.id,
        startX: e.clientX,
        startY: e.clientY,
        camStartX: hit.x,
        camStartY: hit.y,
        moved: false,
      };
    } else {
      dragRef.current = {
        mode: "pan",
        nodeId: null,
        startX: e.clientX,
        startY: e.clientY,
        camStartX: camRef.current.x,
        camStartY: camRef.current.y,
        moved: false,
      };
    }
  }

  function handlePointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    const drag = dragRef.current;
    const { sx, sy, wx, wy } = screenToWorld(e.clientX, e.clientY);

    if (drag.mode === "pan") {
      const dx = (e.clientX - drag.startX) / camRef.current.zoom;
      const dy = (e.clientY - drag.startY) / camRef.current.zoom;
      if (Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY) > 3) drag.moved = true;
      camRef.current.x = drag.camStartX + dx;
      camRef.current.y = drag.camStartY + dy;
      setRedrawTick((t) => t + 1);
      return;
    }

    if (drag.mode === "node" && drag.nodeId !== null) {
      const node = nodesRef.current.find((n) => n.id === drag.nodeId);
      if (node) {
        if (Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY) > 3) drag.moved = true;
        node.x = wx;
        node.y = wy;
        node.fx = wx;
        node.fy = wy;
        setRedrawTick((t) => t + 1);
      }
      return;
    }

    const hit = findHitNode(wx, wy);
    setHoveredId(hit?.id ?? null);
    if (hit) {
      setTooltip({
        x: sx + 14,
        y: sy + 14,
        text: `${hit.name} · ${formatEntityType(hit.entity_type)}`,
        sub: `${hit.frame_count} memories · ${hit.degree} links`,
      });
    } else {
      setTooltip(null);
    }
  }

  function handlePointerUp(e: React.PointerEvent<HTMLCanvasElement>) {
    const drag = dragRef.current;
    if (drag.mode === "node" && drag.nodeId !== null && !drag.moved) {
      onSelectEntity(drag.nodeId);
    } else if (drag.mode === "pan" && !drag.moved) {
      onClearSelection();
    }
    dragRef.current.mode = "none";
    dragRef.current.nodeId = null;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // ignore if not captured
    }
  }

  function handleDoubleClick(e: React.MouseEvent<HTMLCanvasElement>) {
    const { wx, wy } = screenToWorld(e.clientX, e.clientY);
    const hit = findHitNode(wx, wy);
    if (hit) onExpandEntity(hit.id);
  }

  function handleWheel(e: React.WheelEvent<HTMLCanvasElement>) {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    camRef.current.zoom = Math.max(0.35, Math.min(2.6, camRef.current.zoom * factor));
    setRedrawTick((t) => t + 1);
  }

  const allTypes = Object.entries(graph?.type_counts ?? {}).sort((a, b) => b[1] - a[1]);

  return (
    <div className="graph-stage" ref={wrapRef}>
      <canvas
        ref={canvasRef}
        className="graph-canvas"
        aria-label="Interactive topic knowledge graph"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onDoubleClick={handleDoubleClick}
        onWheel={handleWheel}
      />

      {/* Unified Responsive Top HUD (never overlaps at 1024px / 768px) */}
      <div className="graph-hud-top">
        <div className="hud-pill" style={{ flexWrap: "wrap", gap: 3 }}>
          {allTypes.map(([etype, count]) => {
            const active = entityTypes.length === 0 || entityTypes.includes(etype);
            return (
              <button
                key={etype}
                className={`hud-btn${entityTypes.includes(etype) ? " active" : ""}`}
                aria-pressed={entityTypes.includes(etype)}
                style={{ opacity: active ? 1 : 0.45 }}
                onClick={() => onToggleEntityType(etype)}
              >
                <span
                  className="dot"
                  style={{ background: `var(${ENTITY_COLOR_VAR[etype] ?? "--kg-concept"})` }}
                />
                <span>{formatEntityType(etype)}</span>
                <span className="tertiary tabular">{count}</span>
              </button>
            );
          })}
          {graph && (
            <span className="mono tertiary" style={{ paddingLeft: 4 }}>
              {graph.nodes.length}/{graph.total_entities}
            </span>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <div className="hud-pill">
            <button
              className={`hud-btn${layoutMode === "clustered" ? " active" : ""}`}
              aria-pressed={layoutMode === "clustered"}
              onClick={() => setLayoutMode("clustered")}
            >
              Clustered
            </button>
            <button
              className={`hud-btn${layoutMode === "radial" ? " active" : ""}`}
              aria-pressed={layoutMode === "radial"}
              onClick={() => setLayoutMode("radial")}
              disabled={selectedEntityId === null}
              title={selectedEntityId === null ? "Select a topic node for radial layout" : "Radial layout"}
            >
              Radial
            </button>
          </div>

          <div className="hud-pill">
            <button
              className={`hud-btn${showRetired ? " active" : ""}`}
              aria-pressed={showRetired}
              onClick={() => setShowRetired((v) => !v)}
            >
              Past links
            </button>
            <button
              className={`hud-btn${showEdgeLabels ? " active" : ""}`}
              aria-pressed={showEdgeLabels}
              onClick={() => setShowEdgeLabels((v) => !v)}
            >
              Labels
            </button>
          </div>

          <div className="hud-pill">
            <button
              className="hud-btn"
              onClick={() => {
                camRef.current.zoom = Math.min(2.6, camRef.current.zoom * 1.2);
                setRedrawTick((t) => t + 1);
              }}
              aria-label="Zoom in"
              title="Zoom in"
            >
              <ZoomIn size={13} />
            </button>
            <button
              className="hud-btn"
              onClick={() => {
                camRef.current.zoom = Math.max(0.35, camRef.current.zoom * 0.82);
                setRedrawTick((t) => t + 1);
              }}
              aria-label="Zoom out"
              title="Zoom out"
            >
              <ZoomOut size={13} />
            </button>
            <button className="hud-btn" onClick={fitView} aria-label="Fit graph" title="Fit graph">
              <Maximize size={13} />
            </button>
          </div>
        </div>
      </div>

      {/* Bottom-Center Bitemporal Time-Travel Scrubber */}
      {checkpoints.length > 1 && (
        <div className="graph-hud-bottom">
          <button
            className="hud-btn"
            onClick={() => {
              if (!playing && activeCpIdx === checkpoints.length - 1) {
                onAsOfChange(checkpoints[0].iso);
              }
              setPlaying((p) => !p);
            }}
            aria-label={playing ? "Pause history playback" : "Play history over time"}
          >
            {playing ? <Pause size={13} /> : <Play size={13} />}
          </button>
          <Clock size={13} color="var(--text-tertiary)" />
          <span style={{ whiteSpace: "nowrap" }}>
            As of <strong>{asOf ? formatShortDate(asOf) : "Live"}</strong>
          </span>
          <input
            type="range"
            min={0}
            max={checkpoints.length - 1}
            value={activeCpIdx}
            onChange={(e) => {
              setPlaying(false);
              const cp = checkpoints[Number(e.target.value)];
              onAsOfChange(cp?.iso ?? null);
            }}
            aria-label="Knowledge graph date scrubber"
          />
          {asOf && (
            <button
              className="hud-btn active"
              onClick={() => {
                setPlaying(false);
                onAsOfChange(null);
              }}
            >
              Live
            </button>
          )}
        </div>
      )}

      {tooltip && (
        <div className="graph-tooltip" style={{ left: tooltip.x, top: tooltip.y }}>
          <div style={{ fontWeight: 600 }}>{tooltip.text}</div>
          <div className="tertiary" style={{ marginTop: 2 }}>
            {tooltip.sub}
          </div>
        </div>
      )}

      {loading && (
        <div className="hud-pill" style={{ position: "absolute", bottom: 14, right: 14 }}>
          Updating graph…
        </div>
      )}
    </div>
  );
}
