// Programs from shapes: slice an implicit solid (f < 0 inside, mm) in any pose into walls that follow the
// outline and straight-line infill, as G-code in the slicers' dialect. Like coupon.ts, a licence-free
// source of programs for tests and demos and a place to generate candidates from, not a production slicer:
// no supports, bridging logic, seams or cooling. Walls come from a distance field per layer, so any shape works.

import { stadiumArea } from "./beads.js";

export interface SliceOptions {
  /** Box to look in, mm; min z is the bed. */
  min: readonly [number, number, number]; max: readonly [number, number, number];
  layer: number; bead: number; walls: number;
  /** Infill directions, deg, one per layer in rotation; share of solid lines; solid layers at bottom and top. */
  angles: readonly number[]; density: number; skins: number;
  speed: number; nozzleT: number; bedT: number; fan: number;
  at?: readonly [number, number]; name?: string;
  /** Sampling of each layer, mm. */
  cell?: number;
  /** Bead direction by place, deg in the slicing frame (as f). When given, `angles` are offsets from it, per layer in
   *  rotation, and the fill is cut into regions of one direction each, `dirStep` deg apart (default 15): straight lines
   *  within a region, a seam where two regions meet, like a slicer's modifier meshes. Walls still follow the outline. */
  dir?: (x: number, y: number, z: number) => number; dirStep?: number;
  /** With `dir`: "regions" (above) or "stream", beads that follow the field as evenly spaced streamlines (Jobard and
   *  Lefer 1997), one bead apart, no seams: a bead turns where the direction turns. Stream fill is solid; skins and
   *  `density` are not applied to it. */
  paths?: "regions" | "stream";
  /** Stream: a line stops this many bead spacings short of another (default 0.75; widths then close the gaps). */
  streamStop?: number;
  /** Stream: lines shifted half a spacing on every other layer of the same direction, like bricks, so the welds between beads do not stack into
   *  one plane through the part (default true). */
  stagger?: boolean;
  /** Stream: where lines start first, highest first (e.g. how hard the place works), so the main load paths are laid as
   *  long unbroken lines and the rest fills around them. Without it, a scan from the corner. */
  dirRank?: (x: number, y: number, z: number) => number;
}
type P2 = [number, number];

function contours(v: Float32Array, nx: number, ny: number, cell: number, level: number): P2[][] {
  // Marching squares; corner values interpolated; segments chained through shared edge ids.
  const next = new Map<number, number>(), pt = new Map<number, P2>();
  const edge = (i: number, j: number, d: number): number => {
    const id = 2 * (i + nx * j) + d;
    if (!pt.has(id)) { const a = v[i + nx * j]! - level, b = v[d ? i + nx * (j + 1) : i + 1 + nx * j]! - level, t = a / (a - b); pt.set(id, [(i + (d ? 0 : t)) * cell, (j + (d ? t : 0)) * cell]); }
    return id;
  };
  for (let j = 0; j + 1 < ny; j++) for (let i = 0; i + 1 < nx; i++) {
    const s = (a: number, b: number) => (v[a + nx * b]! < level ? 1 : 0), k = s(i, j) | (s(i + 1, j) << 1) | (s(i + 1, j + 1) << 2) | (s(i, j + 1) << 3);
    if (k === 0 || k === 15) continue;
    const B = () => edge(i, j, 0), R = () => edge(i + 1, j, 1), T = () => edge(i, j + 1, 0), L = () => edge(i, j, 1);
    const add = (a: number, b: number) => next.set(a, b); // inside on the left
    switch (k) {
      case 1: add(B(), L()); break; case 2: add(R(), B()); break; case 3: add(R(), L()); break; case 4: add(T(), R()); break;
      case 5: add(B(), R()); add(T(), L()); break; case 6: add(T(), B()); break; case 7: add(T(), L()); break; case 8: add(L(), T()); break;
      case 9: add(B(), T()); break; case 10: add(L(), B()); add(R(), T()); break; case 11: add(R(), T()); break; case 12: add(L(), R()); break;
      case 13: add(B(), R()); break; case 14: add(L(), B()); break;
    }
  }
  const out: P2[][] = [];
  while (next.size) {
    const start = next.keys().next().value as number, loop: P2[] = []; let e = start;
    while (next.has(e)) { const q = next.get(e)!; next.delete(e); loop.push(pt.get(e)!); e = q; }
    if (e === start && loop.length > 5) out.push(loop);
  }
  return out;
}

/** Points kept within `tol` of the loop. */
function simplify(p: P2[], tol: number): P2[] {
  const n = p.length, keep = new Uint8Array(n + 1); const q = [...p, p[0]!]; keep[0] = keep[n] = 1;
  let far = 0, fd = 0; for (let i = 1; i < n; i++) { const d = Math.hypot(p[i]![0] - p[0]![0], p[i]![1] - p[0]![1]); if (d > fd) { fd = d; far = i; } } keep[far] = 1;
  const stack: [number, number][] = [[0, far], [far, n]];
  while (stack.length) {
    const [a, b] = stack.pop()!, A = q[a]!, B = q[b]!, dx = B[0] - A[0], dy = B[1] - A[1], L = Math.hypot(dx, dy) || 1; let m = -1, md = tol;
    for (let i = a + 1; i < b; i++) { const d = Math.abs((q[i]![0] - A[0]) * dy - (q[i]![1] - A[1]) * dx) / L; if (d > md) { md = d; m = i; } }
    if (m > 0) { keep[m] = 1; stack.push([a, m], [m, b]); }
  }
  return q.filter((_, i) => keep[i] && i < n);
}

/** Signed distance on the grid to closed outlines, exact up to `reach` and at least that beyond; sign from v. */
function distance(loops: P2[][], v: Float32Array, nx: number, ny: number, cell: number, reach: number): Float32Array {
  const d = new Float32Array(nx * ny).fill(reach * reach);
  for (const l of loops) for (let q = 0; q < l.length; q++) {
    const [ax, ay] = l[q]!, [bx, by] = l[(q + 1) % l.length]!, dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy || 1;
    const i0 = Math.max(0, Math.floor((Math.min(ax, bx) - reach) / cell)), i1 = Math.min(nx - 1, Math.ceil((Math.max(ax, bx) + reach) / cell)), j0 = Math.max(0, Math.floor((Math.min(ay, by) - reach) / cell)), j1 = Math.min(ny - 1, Math.ceil((Math.max(ay, by) + reach) / cell));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const x = i * cell, y = j * cell, t = Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / L2)), ex = x - ax - t * dx, ey = y - ay - t * dy, m = ex * ex + ey * ey;
      if (m < d[i + nx * j]!) d[i + nx * j] = m;
    }
  }
  for (let c = 0; c < d.length; c++) d[c] = Math.sqrt(d[c]!) * (v[c]! < 0 ? -1 : 1);
  return d;
}

/** Evenly spaced streamlines of a direction field (deg, mod 180) through `inside`, `sep` apart; each one is drawn as
 *  it is accepted, alternating ends so the head does not run back. A line stops `stopAt` spacings short of others and at the edge; then each point widens to meet its neighbours. */
function stream(dir: (x: number, y: number, z: number) => number, rank: ((x: number, y: number, z: number) => number) | undefined, off: number, stopAt: number, prior: P2[][] | null, inside: (x: number, y: number) => boolean, W: number, H: number, cell: number, sep: number, bead: number, z: number, ox: number, oy: number, emit: (l: P2[], w: number[]) => void): P2[][] {
  const g = sep * 0.5, gx = Math.ceil(W / g) + 1, gy = Math.ceil(H / g) + 1, grid: P2[][] = Array.from({ length: gx * gy }, () => []), stop = stopAt * sep, h = cell;
  const near = (p: P2, r: number): boolean => {
    const i0 = Math.max(0, Math.floor((p[0] - r) / g)), i1 = Math.min(gx - 1, Math.floor((p[0] + r) / g)), j0 = Math.max(0, Math.floor((p[1] - r) / g)), j1 = Math.min(gy - 1, Math.floor((p[1] + r) / g));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) for (const q of grid[i + gx * j]!) if ((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < r * r) return true;
    return false;
  };
  const add = (p: P2) => { const i = Math.min(gx - 1, Math.max(0, Math.floor(p[0] / g))), j = Math.min(gy - 1, Math.max(0, Math.floor(p[1] / g))); grid[i + gx * j]!.push(p); };
  const t = (p: P2, ref: P2): P2 => { const a = ((dir(ox + p[0], oy + p[1], z) + off) * Math.PI) / 180, v: P2 = [Math.cos(a), Math.sin(a)]; return v[0] * ref[0] + v[1] * ref[1] < 0 ? [-v[0], -v[1]] : v; };
  const ok = (p: P2) => p[0] >= 0 && p[1] >= 0 && p[0] <= W && p[1] <= H && inside(p[0], p[1]);
  const trace = (s: P2): P2[] | null => {
    if (!ok(s) || near(s, sep)) return null;
    const a0 = ((dir(ox + s[0], oy + s[1], z) + off) * Math.PI) / 180, d0: P2 = [Math.cos(a0), Math.sin(a0)], halves: P2[][] = [];
    // The line's own points, by place, with their index along it (+ ahead of the seed, - behind): a line must not
    // run back onto itself either, except within a few steps of where it is.
    const own = new Map<number, [P2, number][]>(), key = (p: P2) => Math.floor(p[0] / g) + gx * Math.floor(p[1] / g), lag = Math.ceil((2 * stop) / h);
    const self = (p: P2, at: number) => { const i = Math.floor(p[0] / g), j = Math.floor(p[1] / g); for (let y = j - 2; y <= j + 2; y++) for (let x = i - 2; x <= i + 2; x++) for (const [q, n] of own.get(x + gx * y) ?? []) if (Math.abs(n - at) > lag && (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < stop * stop) return true; return false; };
    const put = (p: P2, n: number) => { const c = key(p); if (!own.has(c)) own.set(c, []); own.get(c)!.push([p, n]); };
    put(s, 0);
    for (const sg of [1, -1]) {
      const pts: P2[] = []; let p = s, d: P2 = [sg * d0[0], sg * d0[1]];
      for (let n = 1; n < 20000; n++) {
        const k1 = t(p, d), m: P2 = [p[0] + 0.5 * h * k1[0], p[1] + 0.5 * h * k1[1]], k2 = t(m, k1), q: P2 = [p[0] + h * k2[0], p[1] + h * k2[1]];
        if (!ok(q) || near(q, stop) || self(q, sg * n)) break;
        pts.push(q); put(q, sg * n); p = q; d = k2;
      }
      halves.push(pts);
    }
    const line = [...halves[1]!.reverse(), s, ...halves[0]!]; let L = 0; for (let i = 1; i < line.length; i++) L += Math.hypot(line[i]![0] - line[i - 1]![0], line[i]![1] - line[i - 1]![1]);
    return L > 2 * bead ? line : null;
  };
  const lines: P2[][] = [], queue: P2[] = [];
  const accept = (l: P2[]) => {
    for (const p of l) add(p); lines.push(l);
    for (let i = 0; i < l.length; i += 2) { const a = l[Math.max(0, i - 1)]!, b = l[Math.min(l.length - 1, i + 1)]!, dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1; for (const sg of [1, -1]) queue.push([l[i]![0] - (sg * sep * dy) / L, l[i]![1] + (sg * sep * dx) / L]); }
  };
  // Seeds: from accepted lines outwards; when none is left, the next free point of a coarse scan (other islands).
  // Staggered: first from halfway between the layer below's lines, so these lines fall in its gaps.
  if (prior) for (const l of prior) for (let i = 0; i < l.length; i += 3) {
    const a = l[Math.max(0, i - 1)]!, b = l[Math.min(l.length - 1, i + 1)]!, dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1, s0 = trace([l[i]![0] - (0.5 * sep * dy) / L, l[i]![1] + (0.5 * sep * dx) / L]);
    if (s0) { accept(s0); while (queue.length) { const q = trace(queue.shift()!); if (q) accept(q); } }
  }
  const scan: P2[] = []; for (let j = 0; j * sep <= H; j++) for (let i = 0; i * sep <= W; i++) scan.push([(i + 0.5) * sep, (j + 0.5) * sep]);
  if (rank) { const r = scan.map((p) => (ok(p) ? rank(ox + p[0], oy + p[1], z) : -Infinity)), o = scan.map((_, i) => i).sort((a, b) => r[b]! - r[a]!); scan.splice(0, scan.length, ...o.map((i) => scan[i]!)); }
  for (const p of scan) {
    const l0 = trace(p); if (!l0) continue; accept(l0);
    while (queue.length) { const l = trace(queue.shift()!); if (l) accept(l); }
  }
  // Width: each point reaches halfway to the next line on either side, or to the edge of the fill (variable extrusion,
  // as Arachne does for walls), so lines that diverge leave no gap; 0.5-1.8 of the nominal bead.
  const owner = new Map<P2, number>(); lines.forEach((l, i) => { for (const p of l) owner.set(p, i); });
  const side = (p: P2, nrm: P2, me: number): number => {
    let best = 2 * sep; const i0 = Math.max(0, Math.floor((p[0] - 2 * sep) / g)), i1 = Math.min(gx - 1, Math.floor((p[0] + 2 * sep) / g)), j0 = Math.max(0, Math.floor((p[1] - 2 * sep) / g)), j1 = Math.min(gy - 1, Math.floor((p[1] + 2 * sep) / g));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) for (const q of grid[i + gx * j]!) { if (owner.get(q) === me) continue; const dx = q[0] - p[0], dy = q[1] - p[1], a = dx * nrm[0] + dy * nrm[1], b = Math.abs(dx * nrm[1] - dy * nrm[0]); if (a > 0 && b < 0.5 * sep && a < best) best = a; }
    const half = best / 2; for (let d = h; d < half; d += h) if (!ok([p[0] + d * nrm[0], p[1] + d * nrm[1]])) return d;
    return half;
  };
  let flip = false;
  lines.forEach((l, me) => {
    const f = l.map((p, i) => { const a = l[Math.max(0, i - 1)]!, b = l[Math.min(l.length - 1, i + 1)]!, dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1, nrm: P2 = [-dy / L, dx / L]; return Math.min(1.8, Math.max(0.5, (side(p, nrm, me) + side(p, [-nrm[0], -nrm[1]], me)) / sep)); });
    // Kept points: the simplified line, plus one at least every 5 steps so the width can change along it.
    const keep = new Set(simplify2(l, 0.01)); const idx = l.map((p, i) => (keep.has(p) || i % 5 === 0 || i === l.length - 1 ? i : -1)).filter((i) => i >= 0);
    let pts = idx.map((i) => l[i]!), w = idx.map((i, k) => (k ? f.slice(idx[k - 1]!, i + 1).reduce((s, v) => s + v, 0) / (i - idx[k - 1]! + 1) : 1));
    if (flip) { pts = pts.reverse(); w = [1, ...w.slice(1).reverse()]; }
    emit(pts, w); flip = !flip;
  });
  return lines;
}
/** Douglas-Peucker on an open polyline. */
function simplify2(p: P2[], tol: number): P2[] {
  if (p.length < 3) return p; const keep = new Uint8Array(p.length); keep[0] = keep[p.length - 1] = 1; const st: [number, number][] = [[0, p.length - 1]];
  while (st.length) { const [a, b] = st.pop()!, A = p[a]!, B = p[b]!, dx = B[0] - A[0], dy = B[1] - A[1], L = Math.hypot(dx, dy) || 1; let m = -1, md = tol; for (let i = a + 1; i < b; i++) { const d = Math.abs((p[i]![0] - A[0]) * dy - (p[i]![1] - A[1]) * dx) / L; if (d > md) { md = d; m = i; } } if (m > 0) { keep[m] = 1; st.push([a, m], [m, b]); } }
  return p.filter((_, i) => keep[i]);
}

export function sliceGcode(f: (x: number, y: number, z: number) => number, o: SliceOptions): string {
  const cell = o.cell ?? 0.2, FD = 1.75, e = stadiumArea(o.bead, o.layer) / ((Math.PI * FD * FD) / 4), sp = o.bead - o.layer * (1 - Math.PI / 4);
  // One ring of cells outside the box, so every outline closes.
  const ox = o.min[0] - cell, oy = o.min[1] - cell, nx = Math.ceil((o.max[0] - o.min[0]) / cell) + 3, ny = Math.ceil((o.max[1] - o.min[1]) / cell) + 3, n = Math.round((o.max[2] - o.min[2]) / o.layer);
  const [ax, ay] = o.at ?? [60, 60], F = (v: number) => v.toFixed(4).replace(/\.?0+$/, "");
  const out = ["; generated by StoneLab slice", `; ${o.name ?? "part"}`, "; filament_diameter = 1.75", "; nozzle_diameter = 0.4", `M140 S${o.bedT}`, `M104 S${o.nozzleT}`, `M106 S${Math.round(o.fan * 255)}`, "G21", "G90", "M83", "G28", "G92 E0", "M204 P1500 T2000"];
  const X = (p: P2): P2 => [p[0] + ox - o.min[0] + ax, p[1] + oy - o.min[1] + ay];
  const cache = new Map<string, { walls: P2[][][]; fill: Float32Array | null }>();
  // Skins: a point is skin if the part ends within `skins` layers above or below it; decided per layer from occupancy.
  const occ: Float32Array[] = [];
  for (let k = 0; k < n; k++) { const v = new Float32Array(nx * ny), z = o.min[2] + (k + 0.5) * o.layer; for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) v[i + nx * j] = f(ox + i * cell, oy + j * cell, z); occ.push(v); }
  let px = NaN, py = NaN;
  const go = (p: P2) => { const [x, y] = X(p); if (Math.hypot(x - px, y - py) > 1e-4 || Number.isNaN(px)) out.push(`G1 X${F(x)} Y${F(y)} F9000`); px = x; py = y; };
  const draw = (p: P2, wide = 1) => { const [x, y] = X(p), L = Math.hypot(x - px, y - py); if (L < 1e-4) return; out.push(`G1 X${F(x)} Y${F(y)} E${(L * e * wide).toFixed(5)} F${F(o.speed * 60)}`); px = x; py = y; };
  const below = new Map<number, { lines: P2[][]; n: number }>(); // per direction offset: the last such layer's lines
  for (let k = 0; k < n; k++) {
    const v = occ[k]!, raw = contours(v, nx, ny, cell, 0); if (!raw.length) continue;
    const key = raw.map((l) => l.map((p) => `${p[0].toFixed(3)},${p[1].toFixed(3)}`).join(" ")).join("|");
    let c = cache.get(key);
    if (!c) {
      const d = distance(raw.map((l) => simplify(l, 0.01)), v, nx, ny, cell, (o.walls + 1) * o.bead + 2 * cell), walls: P2[][][] = [];
      for (let w = 0; w < o.walls; w++) walls.push(contours(d, nx, ny, cell, -(o.bead / 2 + w * sp)).map((l) => simplify(l, 0.015)));
      cache.set(key, (c = { walls, fill: d }));
    }
    const z = F((k + 1) * o.layer);
    out.push(";LAYER_CHANGE", `;Z:${z}`, `;HEIGHT:${F(o.layer)}`, `G1 Z${z} F600`, `;WIDTH:${F(o.bead)}`);
    c.walls.forEach((loops, w) => { if (w < 2) out.push(w ? ";TYPE:Perimeter" : ";TYPE:External perimeter"); for (const l of loops) { go(l[0]!); for (let i = 1; i < l.length; i++) draw(l[i]!); draw(l[0]!); } });
    // Skin mask: every layer within reach above and below must be inside too, else solid here.
    const near: Float32Array[] = []; for (let q = 1; q <= o.skins; q++) near.push(occ[k - q] ?? new Float32Array(0), occ[k + q] ?? new Float32Array(0));
    const at = (a: Float32Array, x: number, y: number) => { if (!a.length) return 1; const i = Math.min(nx - 1, Math.max(0, Math.round(x / cell))), j = Math.min(ny - 1, Math.max(0, Math.round(y / cell))); return a[i + nx * j]!; };
    const skin = (x: number, y: number) => near.some((a) => at(a, x, y) >= 0);
    const inset = -(o.walls > 0 ? o.bead / 2 + (o.walls - 1) * sp + sp / 2 : 0), d = c.fill!;
    const dist = (x: number, y: number) => { const gx = x / cell, gy = y / cell, i = Math.floor(gx), j = Math.floor(gy); if (i < 0 || j < 0 || i + 1 >= nx || j + 1 >= ny) return 1; const s = gx - i, t = gy - j; return (1 - t) * ((1 - s) * d[i + nx * j]! + s * d[i + 1 + nx * j]!) + t * ((1 - s) * d[i + nx * (j + 1)]! + s * d[i + 1 + nx * (j + 1)]!); };
    const W = (nx - 1) * cell, H = (ny - 1) * cell, every = o.density > 0 ? Math.max(1, Math.round(1 / o.density)) : 0, off = o.angles[k % o.angles.length]!;
    // Lines at `deg` through the cells of one region (all, without `dir`); `box` limits the scan to the region.
    const lanes = (deg: number, mine: ((x: number, y: number) => boolean) | null, box: readonly [number, number, number, number] | null) => {
      const th = (deg * Math.PI) / 180, t: P2 = [Math.cos(th), Math.sin(th)], m: P2 = [-t[1], t[0]];
      const span = (u: P2) => { const a = [0, W * u[0], H * u[1], W * u[0] + H * u[1]]; return [Math.min(...a), Math.max(...a)] as const; };
      const [n0, n1] = span(m), [S0, S1] = span(t), lines = Math.floor((n1 - n0) / sp);
      const q0 = box ? Math.max(0, Math.floor((box[0] - n0) / sp - 1)) : 0, q1 = box ? Math.min(lines, Math.ceil((box[1] - n0) / sp)) : lines, s0 = box ? Math.max(S0, box[2] - cell) : S0, s1 = box ? Math.min(S1, box[3] + cell) : S1;
      for (const solid of [true, false]) {
        let head = false, flip = false;
        for (let q = q0; q <= q1; q++) {
          if (!solid && (every === 0 || q % every)) continue;
          // Line positions are fixed in the bed, not the layer, so infill lines stack.
          const r = n0 + (q + 0.5) * sp, inside = (s: number) => { const x = r * m[0] + s * t[0], y = r * m[1] + s * t[1]; return dist(x, y) < inset && (!mine || mine(x, y)) && (solid ? skin(x, y) : !skin(x, y)); };
          const runs: [number, number][] = []; let a = NaN; const st = cell / 2;
          for (let s = s0; s <= s1 + st; s += st) { const i = s <= s1 && inside(s); if (i && Number.isNaN(a)) a = s; else if (!i && !Number.isNaN(a)) { if (s - st - a > o.bead / 2) runs.push([a, s - st]); a = NaN; } }
          if (!runs.length) continue;
          if (!head) { out.push(solid ? ";TYPE:Solid infill" : ";TYPE:Internal infill"); head = true; }
          if (flip) runs.reverse();
          for (const [b, g] of runs) { const A: P2 = [r * m[0] + b * t[0], r * m[1] + b * t[1]], B: P2 = [r * m[0] + g * t[0], r * m[1] + g * t[1]]; go(flip ? B : A); draw(flip ? A : B); }
          flip = !flip;
        }
      }
    };
    if (!o.dir) lanes(off, null, null);
    else if (o.paths === "stream") { const b = below.get(off), n = b?.n ?? 0; below.set(off, { n: n + 1, lines: stream(o.dir, o.dirRank, off, o.streamStop ?? 0.75, o.stagger !== false && n % 2 ? b!.lines : null, (x, y) => dist(x, y) < inset, W, H, cell, sp, o.bead, (o.min[2] + (k + 0.5) * o.layer), ox, oy, (l, w) => { out.push(";TYPE:Internal infill"); go(l[0]!); for (let i = 1; i < l.length; i++) draw(l[i]!, w[i]); }) }); }
    else {
      // Each inside cell takes the region of its direction; each region is filled at its own angle.
      const step = o.dirStep ?? 15, nb = Math.round(180 / step), bin = new Int16Array(nx * ny).fill(-1), zc = o.min[2] + (k + 0.5) * o.layer, box = new Map<number, number[]>();
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        if (d[i + nx * j]! >= 0) continue;
        const a = (((o.dir(ox + i * cell, oy + j * cell, zc) + off) % 180) + 180) % 180, b = Math.round(a / step) % nb; bin[i + nx * j] = b;
        const th = (b * step * Math.PI) / 180, x = i * cell, y = j * cell, r = -x * Math.sin(th) + y * Math.cos(th), s = x * Math.cos(th) + y * Math.sin(th);
        const q = box.get(b) ?? (box.set(b, [r, r, s, s]), box.get(b)!); q[0] = Math.min(q[0]!, r); q[1] = Math.max(q[1]!, r); q[2] = Math.min(q[2]!, s); q[3] = Math.max(q[3]!, s);
      }
      const region = (x: number, y: number) => bin[Math.min(nx - 1, Math.max(0, Math.round(x / cell))) + nx * Math.min(ny - 1, Math.max(0, Math.round(y / cell)))];
      for (const [b, q] of [...box].sort((u, v) => u[0] - v[0])) lanes(b * step, (x, y) => region(x, y) === b, q as [number, number, number, number]);
    }
  }
  out.push("M107", "M104 S0", "M140 S0", "");
  return out.join("\n");
}
