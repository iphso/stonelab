// Breaking things into flying pieces: a flat plate (a pane of glass) cut into convex shards, and each piece's
// state when a blast lets it go. Their flight is debris.ts's (rigid bodies in the gas; chips as flakes).
//
// A pane loaded by a blast fails where it bends most and cracks out from there: radial cracks from the
// origin, joined by concentric ring cracks (the bending's hoop stress) spaced in a rough geometric series,
// some ring segments missing and more radial cracks branching in further out. Big pieces crack again
// (a fragmentation cascade, the bigger the likelier), so the sizes run as a power law -- a few big daggers,
// many small shards -- and what is under a couple of centimetres is glitter: chips crushed out near the
// origin and spalled off the crack edges, too small to matter to anything they hit, flown as flakes.
import { type Vec3, add, cross, normalize, scale, sub } from "./mesh.js";
import type { Vec2 } from "./primitives.js";
import { Rng } from "./rng.js";

/** Clip a convex polygon to the half-plane dot(p - o, n) <= 0. */
function clipHalf(poly: Vec2[], o: Vec2, n: Vec2): Vec2[] {
  const out: Vec2[] = [];
  const f = (p: Vec2) => (p[0] - o[0]) * n[0] + (p[1] - o[1]) * n[1];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i]!, b = poly[(i + 1) % poly.length]!;
    const fa = f(a), fb = f(b);
    if (fa <= 0) out.push(a);
    if (fa <= 0 !== fb <= 0) { const t = fa / (fa - fb); out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]); }
  }
  return out;
}

const polyArea = (p: Vec2[]) => { let a = 0; for (let i = 0; i < p.length; i++) { const q = p[i]!, r = p[(i + 1) % p.length]!; a += q[0] * r[1] - r[0] * q[1]; } return a / 2; };
const centroid = (p: Vec2[]): Vec2 => { let x = 0, y = 0; for (const q of p) { x += q[0]; y += q[1]; } return [x / p.length, y / p.length]; };
const ccw = (p: Vec2[]) => (polyArea(p) < 0 ? p.slice().reverse() : p);
/** A convex polygon cut by the line through o along direction d: both sides (convex). */
function cut(poly: Vec2[], o: Vec2, d: Vec2): Vec2[][] {
  const n: Vec2 = [-d[1], d[0]];
  return [clipHalf(poly, o, n), clipHalf(poly, o, [-n[0], -n[1]])].filter((c) => c.length >= 3);
}

/** A chip of glass: where it was in the rect, and its size (m). */
export interface Chip { at: Vec2; size: number }

/** A w x h rectangle (origin at a corner) broken from `impact` (rect coordinates) as a blast-loaded pane:
 * radial and ring cracks, then a cascade splitting the bigger pieces. Pieces smaller than `minShard` (m,
 * square-root of area) go to the chips, with the ones crushed out near the origin and spalled off the cracks.
 * The shards are convex and tile the rectangle less what became chips. */
export function fractureRect(w: number, h: number, impact: Vec2, rng: Rng, minShard = 0.045, maxShards = 14): { shards: Vec2[][]; chips: Chip[] } {
  const R = Math.hypot(Math.max(impact[0], w - impact[0]), Math.max(impact[1], h - impact[1]));
  const nr = 5 + rng.int(4), a0 = rng.next() * 2 * Math.PI;
  const angles = Array.from({ length: nr }, (_, i) => a0 + (i + rng.range(-0.3, 0.3)) * ((2 * Math.PI) / nr)).sort((a, b) => a - b);
  const radii: number[] = [];
  for (let r = R * rng.range(0.1, 0.18); r < R; r *= rng.range(1.6, 2.2)) radii.push(r);
  const at = (a: number, r: number): Vec2 => [impact[0] + Math.cos(a) * r, impact[1] + Math.sin(a) * r];
  const rect = (c: Vec2[]) => clipHalf(clipHalf(clipHalf(clipHalf(c, [w, 0], [1, 0]), [0, 0], [-1, 0]), [0, h], [0, 1]), [0, 0], [0, -1]);
  const cells: Vec2[][] = [];
  for (let i = 0; i < nr; i++) {
    const A = angles[i]!, B = i + 1 < nr ? angles[i + 1]! : angles[0]! + 2 * Math.PI;
    // (the last ring's chord must clear the rectangle's corners: R / cos(half the sector))
    const rings = [...radii, (R / Math.cos((B - A) / 2)) * 1.02];
    let rin = 0;
    for (let k = 0; k < rings.length; k++) {
      const rout = rings[k]!;
      // a ring segment that never cracked: this sector's piece runs on outward
      if (k > 0 && k < rings.length - 1 && rng.next() < 0.3) continue;
      let cell: Vec2[] = rin === 0 ? [impact, at(A, rout), at(B, rout)] : [at(A, rin), at(A, rout), at(B, rout), at(B, rin)];
      cell = rect(ccw(cell));
      rin = rout;
      if (cell.length < 3) continue;
      // radial cracks branch further out
      if (k >= 2 && rng.next() < 0.5) cells.push(...cut(cell, impact, [Math.cos((A + B) / 2 + rng.gauss(0.1)), Math.sin((A + B) / 2 + rng.gauss(0.1))]));
      else cells.push(cell);
    }
  }
  // the cascade: a piece cracks again with a chance growing with its size, across a random line near its middle
  const Aref = (w * h) / 8;
  const shards: Vec2[][] = [], chips: Chip[] = [];
  const queue = cells.slice();
  while (queue.length) {
    const c = queue.pop()!, A = Math.abs(polyArea(c));
    if (A < minShard * minShard) { chips.push({ at: centroid(c), size: Math.sqrt(A) }); continue; }
    if (shards.length + queue.length < maxShards && rng.next() < Math.min(0.85, Math.pow(A / Aref, 0.6))) {
      const m = centroid(c), th = rng.next() * Math.PI, j = Math.sqrt(A) * 0.15;
      const parts = cut(c, [m[0] + rng.gauss(j), m[1] + rng.gauss(j)], [Math.cos(th), Math.sin(th)]);
      if (parts.length === 2) { queue.push(...parts); continue; }
    }
    shards.push(ccw(c));
  }
  // chips, sized by a power law (2 mm up, most of them small): crushed out round the origin, and spalled off
  // the crack edges in proportion to the crack length
  const chipSize = () => Math.min(0.002 * Math.pow(1 - rng.next(), -1 / 1.5), minShard);
  const nOrigin = 8 + rng.int(12);
  for (let n = 0; n < nOrigin; n++) {
    const a = rng.next() * 2 * Math.PI, r = radii[0]! * Math.sqrt(rng.next()) * 1.3;
    const p: Vec2 = [impact[0] + Math.cos(a) * r, impact[1] + Math.sin(a) * r];
    if (p[0] > 0 && p[0] < w && p[1] > 0 && p[1] < h) chips.push({ at: p, size: chipSize() });
  }
  for (const c of shards) for (let e = 0; e < c.length; e++) {
    const a = c[e]!, b = c[(e + 1) % c.length]!, L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    for (let n = Math.floor(L * 8 + rng.next()); n > 0; n--) {
      if (rng.next() > 0.5) continue;
      const t = rng.next();
      chips.push({ at: [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], size: chipSize() * 0.7 });
    }
  }
  return { shards, chips };
}

/** A w x h rectangle (origin at a corner) cut into convex shards round `impact` (rect coordinates). */
export function shatterRect(w: number, h: number, impact: Vec2, n: number, rng: Rng): Vec2[][] {
  const seeds: Vec2[] = [];
  const R = Math.hypot(Math.max(impact[0], w - impact[0]), Math.max(impact[1], h - impact[1]));
  for (let i = 0; i < n * 3 && seeds.length < n; i++) {
    // radius biased toward the impact, angle in a few radial bands (radial cracks)
    const r = R * Math.pow(rng.next(), 1.6);
    const a = (Math.floor(rng.next() * 7) + rng.next() * 0.35) * ((2 * Math.PI) / 7);
    const p: Vec2 = [impact[0] + Math.cos(a) * r, impact[1] + Math.sin(a) * r];
    if (p[0] > 0 && p[0] < w && p[1] > 0 && p[1] < h) seeds.push(p);
  }
  if (seeds.length < 2) return [[[0, 0], [w, 0], [w, h], [0, h]]];
  const cells: Vec2[][] = [];
  for (let i = 0; i < seeds.length; i++) {
    let c: Vec2[] = [[0, 0], [w, 0], [w, h], [0, h]];
    const s = seeds[i]!;
    for (let j = 0; j < seeds.length && c.length >= 3; j++) {
      if (j === i) continue;
      const t = seeds[j]!;
      c = clipHalf(c, [(s[0] + t[0]) / 2, (s[1] + t[1]) / 2], [t[0] - s[0], t[1] - s[1]]);
    }
    if (c.length >= 3) cells.push(c);
  }
  return cells;
}

/** A rigid piece of debris: a convex outline extruded `thickness` (or a box, for sticks), its pose and
 * motion at the moment it is let go. */
export interface Piece {
  /** Outline about the piece's centre, in its own (u, v) plane; or a box's half extents. */
  outline?: Vec2[];
  half?: Vec3;
  thickness: number;
  material: number;
  /** Centre, and the local axes (u, v, normal) in the world at release. */
  pos: Vec3;
  axes: [Vec3, Vec3, Vec3];
  vel: Vec3;
  /** Angular velocity (rad/s, world). */
  spin: Vec3;
  /** When it is let go (s); before then it is not drawn by the debris. */
  release: number;
  /** Bounding radius (m). */
  radius: number;
  /** A chip: too small to matter to anything it hits, so not a rigid body -- flown as a flake (drag on its
   * face as it tumbles, gravity), landing flat. */
  flake?: boolean;
  /** Its density (kg/m^3); default by shape (debris.ts). */
  density?: number;
  /** The pieces it was pre-cut into (indices into the same list), let go in its place and motion when an
   * impact changes its velocity by more than `split` m/s (debris.ts). Until then they wait (release Infinity). */
  children?: number[];
  split?: number;
  /** Masonry (masonry.ts): its centre at rest in the building frame -- its faces are shaded as the wall they
   * were part of -- and the wall's thickness (which of its faces were the wall's outer and inner faces). */
  rest?: Vec3;
  wall?: number;
  /** It raises dust where it hits (debris.ts impacts). */
  dusty?: boolean;
}

/** A pane (four corners, counter-clockwise seen from outside) blown out at `release`: shards thrown along `out`
 * at `speed` m/s -- the pressure pulse's impulse over the glass's mass per area (p tau / (rho h)), the same for
 * every shard of the pane -- with the cracks' opening spreading them from the impact point; and its chips, as
 * flakes, a little faster and more scattered (spalled off the crack edges). */
export function shatterPane(corners: [Vec3, Vec3, Vec3, Vec3], out: Vec3, speed: number, release: number, material: number, rng: Rng, thickness = 0.004): Piece[] {
  const o = corners[0];
  const U = sub(corners[1], o), V = sub(corners[3], o);
  const w = Math.hypot(...U), h = Math.hypot(...V);
  const u = scale(U, 1 / w), v = scale(V, 1 / h);
  const n = normalize(cross(u, v));
  // (it fails where it bends most: near its middle)
  const impact: Vec2 = [w * rng.range(0.3, 0.7), h * rng.range(0.3, 0.7)];
  const { shards, chips } = fractureRect(w, h, impact, rng);
  const R = Math.hypot(w, h) / 2;
  const pieces: Piece[] = [];
  for (const c of shards) {
    const [cx, cy] = centroid(c);
    // (a hair inside the cut, so neighbours start apart)
    const outline = c.map((p) => { const dx = p[0] - cx, dy = p[1] - cy, l = Math.hypot(dx, dy); return [dx * (1 - 6e-4 / Math.max(l, 1e-3)), dy * (1 - 6e-4 / Math.max(l, 1e-3))] as Vec2; });
    const r = Math.max(...outline.map((p) => Math.hypot(p[0], p[1])));
    const pos = add(o, add(scale(u, cx), scale(v, cy)));
    // the pane bulges out round the impact before it lets go: shards near it go a little faster, and
    // every shard leaves along the bulge's slope, away from the impact point
    const du = (cx - impact[0]) / R, dv = (cy - impact[1]) / R, d = Math.hypot(du, dv);
    const s = speed * (1.12 - 0.25 * Math.min(d, 1)) * rng.range(0.92, 1.08);
    const spread = 0.22 * s;
    const vel = add(scale(out, s), add(scale(u, du * spread + rng.gauss(0.03) * s), scale(v, dv * spread + rng.gauss(0.03) * s)));
    // tipped by the bulge (about the in-plane axis across the slope), plus a tumble that small pieces have more of
    const tip = 3 * s * Math.min(d, 1) / Math.max(R, 0.1);
    const tumble = 3 * Math.min(3, 0.05 / Math.max(r, 0.01));
    const spin = add(add(scale(u, -dv * tip), scale(v, du * tip)), [rng.gauss(tumble), rng.gauss(tumble), rng.gauss(tumble)]);
    pieces.push({ outline, thickness, material, pos, axes: [u, v, n], vel, spin, release: release + rng.range(0, 0.004) * (1 + d), radius: r });
  }
  for (const c of chips) {
    // a splinter: a thin sliver of triangle, at most the glass's thickness through
    const s = c.size, a = rng.next() * 2 * Math.PI, e = rng.range(0.3, 0.7);
    const outline: Vec2[] = [[Math.cos(a) * s * 0.6, Math.sin(a) * s * 0.6], [Math.cos(a + 2.3) * s * 0.5, Math.sin(a + 2.3) * s * 0.5 * e], [Math.cos(a + 4.0) * s * 0.5 * e, Math.sin(a + 4.0) * s * 0.5]];
    const pos = add(o, add(scale(u, c.at[0]), scale(v, c.at[1])));
    const du = (c.at[0] - impact[0]) / R, dv = (c.at[1] - impact[1]) / R, d = Math.hypot(du, dv);
    const sp = speed * (1.15 - 0.25 * Math.min(d, 1)) * rng.range(0.85, 1.2);
    const vel = add(scale(out, sp), add(scale(u, du * 0.3 * sp + rng.gauss(0.12) * sp), scale(v, dv * 0.3 * sp + rng.gauss(0.12) * sp)));
    pieces.push({ outline, thickness: Math.min(thickness, s * 0.4), material, pos, axes: [u, v, n], vel, spin: [rng.gauss(40), rng.gauss(40), rng.gauss(40)], release: release + rng.range(0, 0.006), radius: s * 0.6, flake: true });
  }
  return pieces;
}
