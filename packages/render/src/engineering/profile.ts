// 2D (R, Z) profile geometry for axisymmetric engineering models: closed loops,
// regions with holes, exact polygon area / volume of revolution, mitred offsets.
//
// Nothing here knows about any particular machine. A "region" is a closed outer
// loop minus zero or more hole loops in the meridional half-plane R >= 0; revolving
// it about the Z axis gives a solid whose volume is exactly 2 pi * (first moment
// of area about the axis) for straight-edged loops (Pappus).

/** A closed polyline, counter-clockwise in (R, Z), as flat [R0, Z0, R1, Z1, ...]. */
export type Loop = Float64Array;

export interface Region2D {
  outer: Loop;
  holes: Loop[];
}

export function loopFromPoints(points: ReadonlyArray<readonly [number, number]>): Loop {
  const out = new Float64Array(points.length * 2);
  points.forEach(([r, z], i) => {
    out[2 * i] = r;
    out[2 * i + 1] = z;
  });
  return out;
}

/** Axis-aligned rectangle [rmin, rmax] x [zmin, zmax], counter-clockwise. */
export function boxLoop(rmin: number, rmax: number, zmin: number, zmax: number): Loop {
  return loopFromPoints([[rmin, zmin], [rmax, zmin], [rmax, zmax], [rmin, zmax]]);
}

export function loopLength(loop: Loop): number {
  return loop.length / 2;
}

/** Signed area (positive for counter-clockwise). */
export function signedArea(loop: Loop): number {
  const n = loop.length / 2;
  let a = 0;
  for (let i = 0, j = n - 1; i < n; j = i++) a += loop[2 * j]! * loop[2 * i + 1]! - loop[2 * i]! * loop[2 * j + 1]!;
  return a / 2;
}

/** Integral of R over the loop's interior (signed like the area). Exact for polygons. */
export function firstMomentR(loop: Loop): number {
  const n = loop.length / 2;
  let m = 0;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const x0 = loop[2 * j]!, y0 = loop[2 * j + 1]!, x1 = loop[2 * i]!, y1 = loop[2 * i + 1]!;
    m += (x0 * y1 - x1 * y0) * (x0 + x1);
  }
  return m / 6;
}

export function regionArea(region: Region2D): number {
  return Math.abs(signedArea(region.outer)) - region.holes.reduce((s, h) => s + Math.abs(signedArea(h)), 0);
}

/** Volume of the solid swept by revolving the region a full turn about Z (units^3). */
export function regionVolume(region: Region2D): number {
  const m = Math.abs(firstMomentR(region.outer)) - region.holes.reduce((s, h) => s + Math.abs(firstMomentR(h)), 0);
  return 2 * Math.PI * m;
}

export function pointInLoop(loop: Loop, r: number, z: number): boolean {
  const n = loop.length / 2;
  let inside = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const ax = loop[2 * j]!, az = loop[2 * j + 1]!, bx = loop[2 * i]!, bz = loop[2 * i + 1]!;
    if ((az > z) !== (bz > z) && r < ax + ((z - az) * (bx - ax)) / (bz - az)) inside = !inside;
  }
  return inside;
}

export function pointInRegion(region: Region2D, r: number, z: number): boolean {
  return pointInLoop(region.outer, r, z) && !region.holes.some((h) => pointInLoop(h, r, z));
}

export function bounds(loop: Loop): { rmin: number; rmax: number; zmin: number; zmax: number } {
  let rmin = Infinity, rmax = -Infinity, zmin = Infinity, zmax = -Infinity;
  for (let i = 0; i < loop.length; i += 2) {
    rmin = Math.min(rmin, loop[i]!); rmax = Math.max(rmax, loop[i]!);
    zmin = Math.min(zmin, loop[i + 1]!); zmax = Math.max(zmax, loop[i + 1]!);
  }
  return { rmin, rmax, zmin, zmax };
}

/** Mitred outward offset of a counter-clockwise polygon by `d`: every edge moves `d`
 * along its outward normal and neighbouring edges are re-intersected (the construction
 * OpenMC's Polygon.offset uses). Valid while no edge collapses (d small vs edge curvature). */
export function offsetLoop(loop: Loop, d: number): Loop {
  const n = loop.length / 2;
  const out = new Float64Array(loop.length);
  const normal = (i: number): [number, number] => {
    const j = (i + 1) % n;
    const dx = loop[2 * j]! - loop[2 * i]!, dz = loop[2 * j + 1]! - loop[2 * i + 1]!;
    const len = Math.hypot(dx, dz) || 1;
    return [dz / len, -dx / len];
  };
  for (let i = 0; i < n; i++) {
    const [ax, az] = normal((i - 1 + n) % n);
    const [bx, bz] = normal(i);
    const k = d / (1 + ax * bx + az * bz);
    out[2 * i] = loop[2 * i]! + (ax + bx) * k;
    out[2 * i + 1] = loop[2 * i + 1]! + (az + bz) * k;
  }
  return out;
}

export function scaleLoop(loop: Loop, s: number): Loop {
  return loop.map((v) => v * s) as Loop;
}

/** Distance from (r, z) to the nearest point on the loop's boundary. */
export function distanceToLoop(loop: Loop, r: number, z: number): number {
  const n = loop.length / 2;
  let best = Infinity;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const ax = loop[2 * j]!, az = loop[2 * j + 1]!, ex = loop[2 * i]! - ax, ez = loop[2 * i + 1]! - az;
    const t = Math.max(0, Math.min(1, ((r - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez || 1)));
    best = Math.min(best, Math.hypot(r - ax - t * ex, z - az - t * ez));
  }
  return best;
}

/** First crossing of the ray from (cr, cz) along angle theta with the loop, as the ray
 * parameter (distance). Assumes the loop is star-shaped about the centre. */
function rayHit(loop: Loop, cr: number, cz: number, theta: number): number {
  const dx = Math.cos(theta), dz = Math.sin(theta);
  const n = loop.length / 2;
  let best = Infinity;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const ax = loop[2 * j]! - cr, az = loop[2 * j + 1]! - cz;
    const ex = loop[2 * i]! - loop[2 * j]!, ez = loop[2 * i + 1]! - loop[2 * j + 1]!;
    const den = dx * ez - dz * ex;
    if (Math.abs(den) < 1e-14) continue;
    const t = (ax * ez - az * ex) / den;
    const s = (ax * dz - az * dx) / den;
    if (t > 0 && s >= -1e-9 && s <= 1 + 1e-9) best = Math.min(best, t);
  }
  return best;
}

function vertexAngles(loop: Loop, cr: number, cz: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < loop.length; i += 2) {
    let a = Math.atan2(loop[i + 1]! - cz, loop[i]! - cr);
    if (a < 0) a += 2 * Math.PI;
    out.push(a);
  }
  return out;
}

export interface Triangulation2D {
  /** Flat [r, z, ...]. */
  points: Float64Array;
  indices: Uint32Array;
}

/** Triangulates a region that is star-shaped about (cr, cz): the outer loop, minus at
 * most one hole that is itself star-shaped about the same centre. Both loops are
 * resampled at the union of their vertex angles (plus `minSegments` uniform angles), so
 * the triangulated boundary is exactly the original polylines (inserted points lie on
 * the original edges). Covers annular shells between nested convex curves and
 * box-minus-curve tanks, the common case for axisymmetric builds. */
export function triangulateStarRegion(region: Region2D, cr: number, cz: number, minSegments = 64): Triangulation2D {
  if (region.holes.length > 1) throw new Error("triangulateStarRegion: at most one hole");
  const hole = region.holes[0];
  const angleSet = new Set<number>();
  const q = (a: number) => Math.round(a * 1e9) / 1e9;
  for (const a of vertexAngles(region.outer, cr, cz)) angleSet.add(q(a));
  if (hole) for (const a of vertexAngles(hole, cr, cz)) angleSet.add(q(a));
  for (let k = 0; k < minSegments; k++) angleSet.add(q((2 * Math.PI * k) / minSegments));
  const angles = [...angleSet].sort((a, b) => a - b);
  // drop near-duplicates that survived quantisation
  const clean: number[] = [];
  for (const a of angles) if (!clean.length || a - clean[clean.length - 1]! > 1e-7) clean.push(a);
  if (clean.length > 1 && clean[0]! + 2 * Math.PI - clean[clean.length - 1]! < 1e-7) clean.pop();
  const m = clean.length;
  const pts: number[] = [];
  const idx: number[] = [];
  if (hole) {
    for (const a of clean) {
      const to = rayHit(region.outer, cr, cz, a), ti = rayHit(hole, cr, cz, a);
      pts.push(cr + to * Math.cos(a), cz + to * Math.sin(a), cr + ti * Math.cos(a), cz + ti * Math.sin(a));
    }
    for (let k = 0; k < m; k++) {
      const o0 = 2 * k, i0 = 2 * k + 1, o1 = 2 * ((k + 1) % m), i1 = 2 * ((k + 1) % m) + 1;
      idx.push(i0, o0, o1, i0, o1, i1);
    }
  } else {
    pts.push(cr, cz);
    for (const a of clean) {
      const t = rayHit(region.outer, cr, cz, a);
      pts.push(cr + t * Math.cos(a), cz + t * Math.sin(a));
    }
    for (let k = 0; k < m; k++) idx.push(0, 1 + k, 1 + ((k + 1) % m));
  }
  return { points: new Float64Array(pts), indices: new Uint32Array(idx) };
}
