/** Planar polygon helpers in float64: point containment and segment crossings. Used for tokamak
 * wall contours (limiter polygons) but nothing here is domain-specific. A polygon is a closed
 * ring of vertices xs/ys (the last vertex need not repeat the first). */

export interface Polygon2 {
  xs: Float64Array;
  ys: Float64Array;
}

export function polygon(xs: ArrayLike<number>, ys: ArrayLike<number>): Polygon2 {
  let n = xs.length;
  // Drop a repeated closing vertex.
  if (n > 1 && xs[0] === xs[n - 1] && ys[0] === ys[n - 1]) n--;
  return { xs: Float64Array.from(xs).subarray(0, n), ys: Float64Array.from(ys).subarray(0, n) };
}

/** Even-odd containment. */
export function contains(p: Polygon2, x: number, y: number): boolean {
  const { xs, ys } = p;
  const n = xs.length;
  let inside = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const yi = ys[i], yj = ys[j];
    if (yi > y !== yj > y) {
      const xc = xs[j] + ((y - yj) / (yi - yj)) * (xs[i] - xs[j]);
      if (x < xc) inside = !inside;
    }
  }
  return inside;
}

/** First crossing of segment a->b with the polygon's boundary: fraction along a->b, the edge
 * index (edge i runs vertex i -> i+1) and the fraction along that edge; undefined if none. */
export function firstCrossing(
  p: Polygon2,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): { s: number; edge: number; u: number } | undefined {
  const { xs, ys } = p;
  const n = xs.length;
  let best: { s: number; edge: number; u: number } | undefined;
  const dx = bx - ax, dy = by - ay;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const ex = xs[j] - xs[i], ey = ys[j] - ys[i];
    const den = dx * ey - dy * ex;
    if (den === 0) continue;
    const wx = xs[i] - ax, wy = ys[i] - ay;
    const s = (wx * ey - wy * ex) / den;
    const u = (wx * dy - wy * dx) / den;
    if (s >= 0 && s <= 1 && u >= 0 && u <= 1 && (!best || s < best.s)) best = { s, edge: i, u };
  }
  return best;
}

/** Unit normal of edge i (left of the edge direction) and the angle in radians between a
 * direction (dx, dy) and that edge's surface (0 = grazing, pi/2 = normal incidence). */
export function edgeIncidence(p: Polygon2, edge: number, dx: number, dy: number): number {
  const { xs, ys } = p;
  const j = (edge + 1) % xs.length;
  const ex = xs[j] - xs[edge], ey = ys[j] - ys[edge];
  const el = Math.hypot(ex, ey), dl = Math.hypot(dx, dy);
  const cosToEdge = Math.abs(ex * dx + ey * dy) / (el * dl);
  return Math.asin(Math.min(1, Math.sqrt(Math.max(0, 1 - cosToEdge * cosToEdge))));
}
