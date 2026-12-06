import type { GraphEdge, GraphNode } from "../types";

export interface SimNode extends GraphNode {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  fx: number | null;
  fy: number | null;
}

function mulberry32(seed: number): () => number {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

export function nodeRadius(node: GraphNode): number {
  const raw = 6.5 + Math.sqrt(Math.max(1, node.active_frame_count || node.frame_count)) * 3.1 + Math.min(node.degree, 12) * 0.55;
  return Math.max(7.5, Math.min(22, raw));
}

export function computeClusteredLayout(
  nodes: GraphNode[],
  edges: GraphEdge[],
  ticks = 160
): SimNode[] {
  const clusters = Array.from(new Set(nodes.map((n) => n.cluster_gop))).sort();
  const centroidMap = new Map<string, { cx: number; cy: number }>();
  const clusterRadius = clusters.length <= 1 ? 0 : Math.min(340, 175 + clusters.length * 24);

  clusters.forEach((c, idx) => {
    const angle = (idx / Math.max(1, clusters.length)) * Math.PI * 2 - Math.PI / 2;
    centroidMap.set(c, {
      cx: Math.cos(angle) * clusterRadius,
      cy: Math.sin(angle) * clusterRadius,
    });
  });

  const simNodes: SimNode[] = nodes.map((n) => {
    const rand = mulberry32(n.id * 2654435761);
    const cen = centroidMap.get(n.cluster_gop) ?? { cx: 0, cy: 0 };
    const jitterAngle = rand() * Math.PI * 2;
    const jitterDist = 24 + rand() * 88;
    return {
      ...n,
      x: cen.cx + Math.cos(jitterAngle) * jitterDist,
      y: cen.cy + Math.sin(jitterAngle) * jitterDist,
      vx: 0,
      vy: 0,
      r: nodeRadius(n),
      fx: null,
      fy: null,
    };
  });

  const byId = new Map(simNodes.map((n) => [n.id, n]));
  const linkPairs: { a: SimNode; b: SimNode; active: boolean }[] = [];
  for (const e of edges) {
    const a = byId.get(e.source_id);
    const b = byId.get(e.target_id);
    if (a && b && a !== b) {
      linkPairs.push({ a, b, active: e.active_at_view });
    }
  }

  let alpha = 1.0;
  for (let t = 0; t < ticks; t++) {
    stepSimulation(simNodes, linkPairs, centroidMap, alpha);
    alpha *= 0.985;
  }

  return simNodes;
}

export function stepSimulation(
  nodes: SimNode[],
  links: { a: SimNode; b: SimNode; active: boolean }[],
  centroidMap: Map<string, { cx: number; cy: number }>,
  alpha: number
): void {
  const n = nodes.length;
  // 1. Repulsion & collision padding
  for (let i = 0; i < n; i++) {
    const a = nodes[i];
    for (let j = i + 1; j < n; j++) {
      const b = nodes[j];
      const dx = b.x - a.x || 0.01;
      const dy = b.y - a.y || 0.01;
      const d2 = dx * dx + dy * dy;
      const dist = Math.sqrt(d2) || 0.01;

      const rep = (2400 / Math.max(400, d2)) * alpha;
      const rx = (dx / dist) * rep;
      const ry = (dy / dist) * rep;
      a.vx -= rx;
      a.vy -= ry;
      b.vx += rx;
      b.vy += ry;

      const minGap = a.r + b.r + 22;
      if (dist < minGap) {
        const push = ((minGap - dist) * 0.32) / dist;
        a.vx -= dx * push;
        a.vy -= dy * push;
        b.vx += dx * push;
        b.vy += dy * push;
      }
    }
  }

  // 2. Edge springs
  for (const link of links) {
    const dx = link.b.x - link.a.x;
    const dy = link.b.y - link.a.y;
    const dist = Math.sqrt(dx * dx + dy * dy) || 0.01;
    const targetLen = link.a.cluster_gop === link.b.cluster_gop ? 96 : 168;
    const strength = (link.active ? 0.048 : 0.02) * alpha;
    const force = (dist - targetLen) * strength;
    const fx = (dx / dist) * force;
    const fy = (dy / dist) * force;
    link.a.vx += fx;
    link.a.vy += fy;
    link.b.vx -= fx;
    link.b.vy -= fy;
  }

  // 3. Cluster cohesion + gentle global centering
  for (const node of nodes) {
    const cen = centroidMap.get(node.cluster_gop) ?? { cx: 0, cy: 0 };
    node.vx += (cen.cx - node.x) * 0.022 * alpha;
    node.vy += (cen.cy - node.y) * 0.022 * alpha;
    node.vx += -node.x * 0.002 * alpha;
    node.vy += -node.y * 0.002 * alpha;

    node.vx *= 0.82;
    node.vy *= 0.82;

    if (node.fx !== null && node.fy !== null) {
      node.x = node.fx;
      node.y = node.fy;
      node.vx = 0;
      node.vy = 0;
    } else {
      node.x += node.vx;
      node.y += node.vy;
    }
  }
}

export function computeRadialEgoLayout(
  nodes: SimNode[],
  edges: GraphEdge[],
  focusId: number
): SimNode[] {
  const byId = new Map(nodes.map((n) => [n.id, { ...n, vx: 0, vy: 0 }]));
  const adj = new Map<number, Set<number>>();
  for (const e of edges) {
    if (!adj.has(e.source_id)) adj.set(e.source_id, new Set());
    if (!adj.has(e.target_id)) adj.set(e.target_id, new Set());
    adj.get(e.source_id)!.add(e.target_id);
    adj.get(e.target_id)!.add(e.source_id);
  }

  const ring1 = Array.from(adj.get(focusId) ?? []).filter((id) => byId.has(id) && id !== focusId);
  const ring1Set = new Set([focusId, ...ring1]);
  const ring2: number[] = [];
  for (const r1 of ring1) {
    for (const nb of adj.get(r1) ?? []) {
      if (!ring1Set.has(nb) && byId.has(nb)) {
        ring1Set.add(nb);
        ring2.push(nb);
      }
    }
  }
  const rest = nodes.map((n) => n.id).filter((id) => !ring1Set.has(id));

  const center = byId.get(focusId);
  if (center) {
    center.x = 0;
    center.y = 0;
  }

  const placeRing = (ids: number[], radius: number, startOffset: number) => {
    ids.forEach((id, idx) => {
      const node = byId.get(id);
      if (!node) return;
      const angle = startOffset + (idx / Math.max(1, ids.length)) * Math.PI * 2;
      node.x = Math.cos(angle) * radius;
      node.y = Math.sin(angle) * radius;
    });
  };

  placeRing(ring1, 165, -Math.PI / 2);
  placeRing(ring2, 310, -Math.PI / 3);
  placeRing(rest, 445, 0);

  return Array.from(byId.values());
}
