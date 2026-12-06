import { Maximize2 } from "lucide-react";
import type { KgEntity, KgRelation, PendingCognify } from "../types";

interface LocalMiniGraphProps {
  centerLabel: string;
  entities: KgEntity[];
  relations: KgRelation[];
  pending: PendingCognify[];
  onSelectEntity: (entityId: number) => void;
  onExpandToGraph: () => void;
}

function entityColorVar(type: string): string {
  const t = type.toLowerCase();
  if (t === "infrastructure" || t === "endpoint") return "var(--kg-infrastructure)";
  if (t === "database") return "var(--kg-database)";
  if (t === "service") return "var(--kg-service)";
  if (t === "person" || t === "team") return "var(--kg-person)";
  if (t === "project") return "var(--kg-project)";
  if (t === "policy") return "var(--kg-policy)";
  return "var(--kg-concept)";
}

export function LocalMiniGraph({
  centerLabel,
  entities,
  relations,
  pending,
  onSelectEntity,
  onExpandToGraph,
}: LocalMiniGraphProps) {
  const visibleEntities = entities.slice(0, 8);
  const cx = 190;
  const cy = 96;
  const radius = visibleEntities.length <= 3 ? 64 : 74;

  const posMap = new Map<number, { x: number; y: number }>();
  visibleEntities.forEach((ent, idx) => {
    const angle = (idx / Math.max(1, visibleEntities.length)) * Math.PI * 2 - Math.PI / 2;
    posMap.set(ent.id, {
      x: cx + Math.cos(angle) * radius * 1.45,
      y: cy + Math.sin(angle) * radius * 0.9,
    });
  });

  const pendingRels = pending.flatMap((p) => p.relations);

  return (
    <div className="mini-graph-box">
      <div className="mini-graph-header">
        <span className="tabular">
          Local graph · {entities.length} {entities.length === 1 ? "topic" : "topics"} ·{" "}
          {relations.length} {relations.length === 1 ? "link" : "links"}
        </span>
        <button className="hud-btn" onClick={onExpandToGraph}>
          <Maximize2 size={12} />
          Open in Graph
        </button>
      </div>

      {visibleEntities.length === 0 && pendingRels.length === 0 ? (
        <div className="muted text-xs" style={{ padding: "14px 12px" }}>
          No linked topics yet.
        </div>
      ) : (
        <svg viewBox="0 0 380 192" style={{ width: "100%", height: 192, display: "block" }}>
          {visibleEntities.map((ent) => {
            const p = posMap.get(ent.id);
            if (!p) return null;
            return (
              <line
                key={`spoke-${ent.id}`}
                x1={cx}
                y1={cy}
                x2={p.x}
                y2={p.y}
                stroke="var(--border-strong)"
                strokeWidth="1"
                strokeDasharray="2 3"
              />
            );
          })}

          {relations.map((rel) => {
            const a = posMap.get(rel.source_id);
            const b = posMap.get(rel.target_id);
            if (!a || !b) return null;
            const retired = !rel.active_at_view;
            return (
              <line
                key={`rel-${rel.id}`}
                x1={a.x}
                y1={a.y}
                x2={b.x}
                y2={b.y}
                stroke={retired ? "var(--text-tertiary)" : "var(--accent-trace)"}
                strokeWidth={retired ? "1" : "1.5"}
                strokeDasharray={retired ? "4 3" : undefined}
                opacity={retired ? 0.55 : 0.85}
              />
            );
          })}

          <g>
            <circle cx={cx} cy={cy} r={8} fill="var(--accent-trace)" />
            <text
              x={cx}
              y={cy + 21}
              textAnchor="middle"
              fill="var(--text-secondary)"
              fontSize="11"
              fontWeight="600"
            >
              {centerLabel}
            </text>
          </g>

          {visibleEntities.map((ent) => {
            const p = posMap.get(ent.id);
            if (!p) return null;
            const retired = ent.active_at_view === false;
            return (
              <g
                key={ent.id}
                role="button"
                tabIndex={0}
                aria-label={`Inspect topic ${ent.name}`}
                style={{ cursor: "pointer" }}
                onClick={() => onSelectEntity(ent.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelectEntity(ent.id);
                  }
                }}
              >
                <circle
                  cx={p.x}
                  cy={p.y}
                  r={6.5}
                  fill={retired ? "var(--bg-subtle)" : entityColorVar(ent.entity_type)}
                  stroke={retired ? "var(--text-tertiary)" : "var(--bg-surface)"}
                  strokeWidth="1.5"
                />
                <text
                  x={p.x}
                  y={p.y < cy ? p.y - 11 : p.y + 18}
                  textAnchor="middle"
                  fill={retired ? "var(--text-tertiary)" : "var(--text-primary)"}
                  fontSize="11.5"
                  fontWeight="500"
                >
                  {ent.name.length > 18 ? `${ent.name.slice(0, 17)}…` : ent.name}
                </text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}
