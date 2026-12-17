// Procedural primitives written into a MeshBuilder: chamfered boxes, profile extrusions (open sheets
// and thickened outlines with capped ends), cylinders, tubes swept along polylines, and 2D profile
// generators (trapezoidal corrugation, channels). All in the builder's current frame, metres.
//
// Edge wear: chamfer faces and the rims of caps carry wear 1, flat faces 0, so a material can chip and
// polish exactly the arrises without a curvature bake.
import { MeshBuilder, type Vec3, add, cross, dot, normalize, scale, sub } from "./mesh.js";

export type Vec2 = [number, number];

/** Emit a quad and flip it so its face normal points along `out`. */
export function quadOut(b: MeshBuilder, a: Vec3, c1: Vec3, c2: Vec3, d: Vec3, out: Vec3, wear: number): void {
  const n = cross(sub(c1, a), sub(d, a));
  if (dot(n, out) < 0) b.quad(a, d, c2, c1, wear);
  else b.quad(a, c1, c2, d, wear);
}
function triOut(b: MeshBuilder, p: Vec3[], out: Vec3, wear: number): void {
  const n = cross(sub(p[1]!, p[0]!), sub(p[2]!, p[0]!));
  b.polygon(dot(n, out) < 0 ? [p[0]!, p[2]!, p[1]!] : p, wear);
}

/** A box from `lo` to `hi` with every edge chamfered by `c` (m; 0 for a plain box). */
export function box(b: MeshBuilder, lo: Vec3, hi: Vec3, c = 0): MeshBuilder {
  const ctr: Vec3 = scale(add(lo, hi), 0.5);
  const h: Vec3 = scale(sub(hi, lo), 0.5);
  const cc = Math.max(0, Math.min(c, h[0] * 0.49, h[1] * 0.49, h[2] * 0.49));
  const P = (x: number, y: number, z: number): Vec3 => [ctr[0] + x, ctr[1] + y, ctr[2] + z];
  const e: Vec3 = [h[0] - cc, h[1] - cc, h[2] - cc];
  // faces
  for (let a = 0; a < 3; a++) {
    const u = (a + 1) % 3, v = (a + 2) % 3;
    for (const s of [-1, 1]) {
      const pt = (su: number, sv: number): Vec3 => {
        const q: Vec3 = [0, 0, 0];
        q[a] = s * h[a]!;
        q[u] = su * e[u]!;
        q[v] = sv * e[v]!;
        return P(q[0], q[1], q[2]);
      };
      const out: Vec3 = [0, 0, 0];
      out[a] = s;
      quadOut(b, pt(-1, -1), pt(1, -1), pt(1, 1), pt(-1, 1), out, 0);
    }
  }
  if (cc <= 0) return b;
  // edges: along axis k, between the faces of axes a and bb
  for (let k = 0; k < 3; k++) {
    const a = (k + 1) % 3, bb = (k + 2) % 3;
    for (const sa of [-1, 1]) for (const sb of [-1, 1]) {
      const pt = (sk: number, onA: boolean): Vec3 => {
        const q: Vec3 = [0, 0, 0];
        q[k] = sk * e[k]!;
        q[a] = sa * (onA ? h[a]! : e[a]!);
        q[bb] = sb * (onA ? e[bb]! : h[bb]!);
        return P(q[0], q[1], q[2]);
      };
      const out: Vec3 = [0, 0, 0];
      out[a] = sa;
      out[bb] = sb;
      quadOut(b, pt(-1, true), pt(1, true), pt(1, false), pt(-1, false), out, 1);
    }
  }
  // corners
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
    const s: Vec3 = [sx, sy, sz];
    const pts: Vec3[] = [0, 1, 2].map((a) => {
      const q: Vec3 = [s[0] * e[0], s[1] * e[1], s[2] * e[2]];
      q[a] = s[a]! * h[a]!;
      return P(q[0], q[1], q[2]);
    });
    triOut(b, pts, s, 1);
  }
  return b;
}

/** Extrude an open 2D polyline (x, y) along +z from z0 to z1 as a single sheet: one quad per segment
 * (cut into `rows` along z), normals to the left of travel (so a profile drawn left to right faces +y).
 * Normals are shared across segments whose turn is under `smoothDeg`. */
export function sheet(b: MeshBuilder, pts: Vec2[], z0: number, z1: number, smoothDeg = 0, rows = 1): MeshBuilder {
  const n = pts.length;
  const segN: Vec3[] = [];
  for (let i = 0; i + 1 < n; i++) {
    const d = normalize([pts[i + 1]![0] - pts[i]![0], pts[i + 1]![1] - pts[i]![1], 0]);
    segN.push([-d[1], d[0], 0]);
  }
  const cosT = Math.cos((smoothDeg * Math.PI) / 180);
  for (let i = 0; i + 1 < n; i++) {
    const nn = segN[i]!;
    const at = (j: number): Vec3 => {
      // the vertex normal at profile point j for segment i
      if (smoothDeg <= 0) return nn;
      const other = j === i ? segN[i - 1] : segN[i + 1];
      if (!other || dot(other, nn) < cosT) return nn;
      return normalize(add(other, nn));
    };
    const a = pts[i]!, c = pts[i + 1]!;
    const na = at(i), nc = at(i + 1);
    // `rows` strips along the extrusion, so a warp (dents) has vertices to move
    let v0 = b.vertex([a[0], a[1], z0], na), v1 = b.vertex([c[0], c[1], z0], nc);
    for (let r = 1; r <= rows; r++) {
      const z = z0 + ((z1 - z0) * r) / rows;
      const v3 = b.vertex([a[0], a[1], z], na), v2 = b.vertex([c[0], c[1], z], nc);
      // counter-clockwise seen from the normal side
      b.tri(v0, v3, v2).tri(v0, v2, v1);
      v0 = v3;
      v1 = v2;
    }
  }
  return b;
}

/** Signed area of a closed 2D outline (positive counter-clockwise). */
export function area2(pts: Vec2[]): number {
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i]!, c = pts[(i + 1) % pts.length]!;
    s += a[0] * c[1] - c[0] * a[1];
  }
  return s / 2;
}

/** Ear-clipping triangulation of a simple polygon (any winding); returns index triples. */
export function triangulate(pts: Vec2[]): number[] {
  const ccw = area2(pts) > 0;
  const idx = pts.map((_, i) => i);
  if (!ccw) idx.reverse();
  const out: number[] = [];
  const isConvex = (a: Vec2, p: Vec2, c: Vec2) => (p[0] - a[0]) * (c[1] - a[1]) - (p[1] - a[1]) * (c[0] - a[0]) > 1e-12;
  const inside = (q: Vec2, a: Vec2, p: Vec2, c: Vec2) => {
    const s = (u: Vec2, v: Vec2, w: Vec2) => (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]);
    return s(a, p, q) >= 0 && s(p, c, q) >= 0 && s(c, a, q) >= 0;
  };
  let guard = 0;
  while (idx.length > 3 && guard++ < 10000) {
    let cut = false;
    for (let i = 0; i < idx.length; i++) {
      const ia = idx[(i + idx.length - 1) % idx.length]!, ip = idx[i]!, ic = idx[(i + 1) % idx.length]!;
      const a = pts[ia]!, p = pts[ip]!, c = pts[ic]!;
      if (!isConvex(a, p, c)) continue;
      let ear = true;
      for (const j of idx) {
        if (j === ia || j === ip || j === ic) continue;
        if (inside(pts[j]!, a, p, c)) { ear = false; break; }
      }
      if (!ear) continue;
      out.push(ia, ip, ic);
      idx.splice(i, 1);
      cut = true;
      break;
    }
    if (!cut) break; // degenerate: give up on the rest
  }
  if (idx.length === 3) out.push(idx[0]!, idx[1]!, idx[2]!);
  return out;
}

/** Extrude a closed 2D outline along +z from z0 to z1 with flat caps: a solid bar (channels, angles,
 * posts). Side quads are sharp; caps and sides shorter than `wearBelow` carry wear. */
export function prism(b: MeshBuilder, outline: Vec2[], z0: number, z1: number, caps = true, wearEdges = true, wearBelow = 0): MeshBuilder {
  const pts = area2(outline) > 0 ? outline : outline.slice().reverse();
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const a = pts[i]!, c = pts[(i + 1) % n]!;
    // counter-clockwise outline: outward normal is to the right of travel. Short sides (chamfers,
    // under `wearBelow`) are the arrises: they carry wear.
    const w = wearEdges && Math.hypot(c[0] - a[0], c[1] - a[1]) < wearBelow ? 1 : 0;
    b.quad([a[0], a[1], z0], [c[0], c[1], z0], [c[0], c[1], z1], [a[0], a[1], z1], w);
  }
  if (!caps) return b;
  const t = triangulate(pts);
  for (const [z, nz] of [[z0, -1], [z1, 1]] as const) {
    const ids = pts.map((p) => b.vertex([p[0], p[1], z], [0, 0, nz], wearEdges ? 1 : 0));
    for (let i = 0; i < t.length; i += 3) {
      if (nz > 0) b.tri(ids[t[i]!]!, ids[t[i + 1]!]!, ids[t[i + 2]!]!);
      else b.tri(ids[t[i]!]!, ids[t[i + 2]!]!, ids[t[i + 1]!]!);
    }
  }
  return b;
}

/** Thicken an open polyline into a closed outline of thickness `t` (offset to its right, mitred). */
export function thicken(pts: Vec2[], t: number): Vec2[] {
  const n = pts.length;
  const off: Vec2[] = [];
  for (let i = 0; i < n; i++) {
    const p = pts[i]!;
    const dIn = i > 0 ? norm2(sub2(p, pts[i - 1]!)) : null;
    const dOut = i + 1 < n ? norm2(sub2(pts[i + 1]!, p)) : null;
    const rn = (d: Vec2): Vec2 => [d[1], -d[0]];
    let m: Vec2;
    if (dIn && dOut) {
      const a = rn(dIn), c = rn(dOut);
      const s = norm2([a[0] + c[0], a[1] + c[1]]);
      const k = 1 / Math.max(0.2, s[0] * a[0] + s[1] * a[1]);
      m = [s[0] * k, s[1] * k];
    } else m = rn((dIn ?? dOut)!);
    off.push([p[0] + m[0] * t, p[1] + m[1] * t]);
  }
  return [...pts, ...off.reverse()];
}
const sub2 = (a: Vec2, c: Vec2): Vec2 => [a[0] - c[0], a[1] - c[1]];
const norm2 = (a: Vec2): Vec2 => { const l = Math.hypot(a[0], a[1]) || 1; return [a[0] / l, a[1] / l]; };

/** The key points of one trapezoidal corrugation period (x, y), outer flats at +depth/2. */
function corrugationKey(pitch: number, depth: number, outer: number, inner: number): [number, number][] {
  const slope = (pitch - outer - inner) / 2;
  return [
    [0, depth / 2],
    [outer, depth / 2],
    [outer + slope, -depth / 2],
    [outer + slope + inner, -depth / 2],
    [pitch, depth / 2],
  ];
}

/** Height of the corrugation profile (see corrugation()) at x, and its slope dy/dx. */
export function corrugationAt(x: number, pitch: number, depth: number, outer: number, inner: number, phase = 0): [number, number] {
  const key = corrugationKey(pitch, depth, outer, inner);
  const u = (((x + phase) % pitch) + pitch) % pitch;
  for (let i = 0; i + 1 < key.length; i++) {
    const a = key[i]!, c = key[i + 1]!;
    if (u <= c[0]) {
      const k = (c[1] - a[1]) / Math.max(c[0] - a[0], 1e-9);
      return [a[1] + k * (u - a[0]), k];
    }
  }
  return [depth / 2, 0];
}

/** Breakpoints of the corrugation profile between 0 and length (its creases). */
export function corrugationCreases(length: number, pitch: number, depth: number, outer: number, inner: number, phase = 0): number[] {
  const key = corrugationKey(pitch, depth, outer, inner);
  const xs = new Set<number>([0, length]);
  const start = -phase - pitch;
  for (let k = 0; start + k * pitch < length + pitch; k++) {
    for (const [kx] of key) {
      const x = start + k * pitch + kx;
      if (x > 0 && x < length) xs.add(Math.round(x * 1e6) / 1e6);
    }
  }
  return [...xs].sort((a, c) => a - c);
}

/** A trapezoidal corrugation profile along x from 0 to `length`, at y = 0 (outer flats at +depth/2,
 * inner at -depth/2). `outer` and `inner` are the flat widths; the slopes fill the rest of `pitch`. */
export function corrugation(length: number, pitch: number, depth: number, outer: number, inner: number, phase = 0): Vec2[] {
  return corrugationCreases(length, pitch, depth, outer, inner, phase).map((x) => [x, corrugationAt(x, pitch, depth, outer, inner, phase)[0]] as Vec2);
}

/** A cylinder of radius r along +z from z0 to z1, smooth sides, optional caps. */
export function cylinder(b: MeshBuilder, r: number, z0: number, z1: number, sides = 16, caps = true): MeshBuilder {
  const ring = (z: number) => Array.from({ length: sides }, (_, i) => {
    const a = (2 * Math.PI * i) / sides;
    return b.vertex([r * Math.cos(a), r * Math.sin(a), z], [Math.cos(a), Math.sin(a), 0]);
  });
  const r0 = ring(z0), r1 = ring(z1);
  for (let i = 0; i < sides; i++) {
    const j = (i + 1) % sides;
    b.tri(r0[i]!, r0[j]!, r1[j]!).tri(r0[i]!, r1[j]!, r1[i]!);
  }
  if (caps) {
    for (const [z, nz] of [[z0, -1], [z1, 1]] as const) {
      const pts: Vec3[] = Array.from({ length: sides }, (_, i) => {
        const a = (2 * Math.PI * i) / sides;
        return [r * Math.cos(a), r * Math.sin(a), z];
      });
      const ids = pts.map((p) => b.vertex(p, [0, 0, nz], 1));
      for (let i = 1; i + 1 < sides; i++) {
        if (nz > 0) b.tri(ids[0]!, ids[i]!, ids[i + 1]!);
        else b.tri(ids[0]!, ids[i + 1]!, ids[i]!);
      }
    }
  }
  return b;
}

/** A round tube of radius r swept along a 3D polyline (parallel-transported rings; mitred joints). */
export function tube(b: MeshBuilder, path: Vec3[], r: number, sides = 10, caps = true): MeshBuilder {
  const n = path.length;
  if (n < 2) return b;
  const tang: Vec3[] = path.map((_, i) => normalize(sub(path[Math.min(i + 1, n - 1)]!, path[Math.max(i - 1, 0)]!)));
  let u: Vec3 = Math.abs(tang[0]![1]) < 0.9 ? normalize(cross(tang[0]!, [0, 1, 0])) : normalize(cross(tang[0]!, [1, 0, 0]));
  const rings: number[][] = [];
  for (let i = 0; i < n; i++) {
    const t = tang[i]!;
    u = normalize(sub(u, scale(t, dot(u, t))));
    const v = cross(t, u);
    // mitre: stretch the ring at a bend so the wall keeps its thickness
    let k = 1;
    if (i > 0 && i + 1 < n) {
      const d0 = normalize(sub(path[i]!, path[i - 1]!));
      k = 1 / Math.max(0.3, dot(d0, t));
    }
    rings.push(Array.from({ length: sides }, (_, j) => {
      const a = (2 * Math.PI * j) / sides;
      const dir = add(scale(u, Math.cos(a)), scale(v, Math.sin(a)));
      return b.vertex(add(path[i]!, scale(dir, r * k)), dir);
    }));
  }
  for (let i = 0; i + 1 < n; i++) {
    for (let j = 0; j < sides; j++) {
      const jj = (j + 1) % sides;
      const a = rings[i]![j]!, c = rings[i]![jj]!, d = rings[i + 1]![jj]!, e = rings[i + 1]![j]!;
      b.tri(a, c, d).tri(a, d, e);
    }
  }
  if (caps) {
    for (const [i, s] of [[0, -1], [n - 1, 1]] as const) {
      const t = scale(tang[i]!, s);
      const cen = b.vertex(path[i]!, t, 1);
      // the cap's own vertices (the ring's carry radial normals): replay the transported frame to ring i
      const t0 = tang[0]!;
      let uu: Vec3 = Math.abs(t0[1]) < 0.9 ? normalize(cross(t0, [0, 1, 0])) : normalize(cross(t0, [1, 0, 0]));
      for (let q = 0; q <= i; q++) { const tq = tang[q]!; uu = normalize(sub(uu, scale(tq, dot(uu, tq)))); }
      const vv = cross(tang[i]!, uu);
      const ids = Array.from({ length: sides }, (_, j) => {
        const a = (2 * Math.PI * j) / sides;
        return b.vertex(add(path[i]!, add(scale(uu, r * Math.cos(a)), scale(vv, r * Math.sin(a)))), t, 1);
      });
      for (let j = 0; j < sides; j++) {
        const jj = (j + 1) % sides;
        if (s > 0) b.tri(cen, ids[j]!, ids[jj]!);
        else b.tri(cen, ids[jj]!, ids[j]!);
      }
    }
  }
  return b;
}
