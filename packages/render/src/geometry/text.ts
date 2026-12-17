// Painted lettering as geometry: a bold stroke font (capitals, digits, a little punctuation) turned
// into convex polygons, then laid onto any surface (decal()): the polygons are cut on a grid (and at
// the surface's own creases, e.g. a corrugation's breakpoints) and each piece is mapped through the
// surface, so letters follow ribs and dents. They sit a fraction of a millimetre proud of the surface.
//
// Glyphs are drawn on a 4 x 6 grid (cap height 6); strokes are quads with octagonal joints.
import type { MeshBuilder, Vec3 } from "./mesh.js";
import type { Vec2 } from "./primitives.js";

const O = [[1, 0], [3, 0], [4, 1], [4, 5], [3, 6], [1, 6], [0, 5], [0, 1], [1, 0]];
const P = [[0, 0], [0, 6], [3, 6], [4, 5], [4, 4], [3, 3], [0, 3]];
const GLYPHS: Record<string, number[][][]> = {
  "0": [O, [[1, 1.5], [3, 4.5]]],
  "1": [[[0.8, 4.8], [2, 6], [2, 0]], [[0.8, 0], [3.2, 0]]],
  "2": [[[0, 5], [1, 6], [3, 6], [4, 5], [4, 4], [0, 0], [4, 0]]],
  "3": [[[0, 5], [1, 6], [3, 6], [4, 5], [4, 4], [3, 3], [1.5, 3]], [[3, 3], [4, 2], [4, 1], [3, 0], [1, 0], [0, 1]]],
  "4": [[[3, 0], [3, 6], [0, 2], [4, 2]]],
  "5": [[[4, 6], [0.4, 6], [0.1, 3.4], [3, 3.6], [4, 2.6], [4, 1], [3, 0], [1, 0], [0, 1]]],
  "6": [[[3.5, 6], [2, 6], [0.5, 4.5], [0, 3], [0, 1], [1, 0], [3, 0], [4, 1], [4, 2.5], [3, 3.5], [1, 3.5], [0, 2.5]]],
  "7": [[[0, 6], [4, 6], [1.5, 0]]],
  "8": [[[1, 3], [0, 4], [0, 5], [1, 6], [3, 6], [4, 5], [4, 4], [3, 3], [1, 3], [0, 2], [0, 1], [1, 0], [3, 0], [4, 1], [4, 2], [3, 3]]],
  "9": [[[0.5, 0], [2, 0], [3.5, 1.5], [4, 3], [4, 5], [3, 6], [1, 6], [0, 5], [0, 3.5], [1, 2.5], [3, 2.5], [4, 3.5]]],
  A: [[[0, 0], [2, 6], [4, 0]], [[0.7, 2], [3.3, 2]]],
  B: [[[0, 0], [0, 6], [3, 6], [4, 5], [4, 4], [3, 3], [0, 3]], [[3, 3], [4, 2], [4, 1], [3, 0], [0, 0]]],
  C: [[[4, 5], [3, 6], [1, 6], [0, 5], [0, 1], [1, 0], [3, 0], [4, 1]]],
  D: [[[0, 0], [0, 6], [2.5, 6], [4, 4.5], [4, 1.5], [2.5, 0], [0, 0]]],
  E: [[[4, 6], [0, 6], [0, 0], [4, 0]], [[0, 3], [3, 3]]],
  F: [[[4, 6], [0, 6], [0, 0]], [[0, 3], [3, 3]]],
  G: [[[4, 5], [3, 6], [1, 6], [0, 5], [0, 1], [1, 0], [3, 0], [4, 1], [4, 2.5], [2.5, 2.5]]],
  H: [[[0, 0], [0, 6]], [[4, 0], [4, 6]], [[0, 3], [4, 3]]],
  I: [[[1, 6], [3, 6]], [[2, 6], [2, 0]], [[1, 0], [3, 0]]],
  J: [[[4, 6], [4, 1], [3, 0], [1, 0], [0, 1]]],
  K: [[[0, 0], [0, 6]], [[4, 6], [0, 2]], [[1.3, 3.3], [4, 0]]],
  L: [[[0, 6], [0, 0], [4, 0]]],
  M: [[[0, 0], [0, 6], [2, 3], [4, 6], [4, 0]]],
  N: [[[0, 0], [0, 6], [4, 0], [4, 6]]],
  O: [O],
  P: [P],
  Q: [O, [[2.5, 1.5], [4, 0]]],
  R: [P, [[2, 3], [4, 0]]],
  S: [[[4, 5], [3, 6], [1, 6], [0, 5], [0, 4], [1, 3], [3, 3], [4, 2], [4, 1], [3, 0], [1, 0], [0, 1]]],
  T: [[[0, 6], [4, 6]], [[2, 6], [2, 0]]],
  U: [[[0, 6], [0, 1], [1, 0], [3, 0], [4, 1], [4, 6]]],
  V: [[[0, 6], [2, 0], [4, 6]]],
  W: [[[0, 6], [1, 0], [2, 4], [3, 0], [4, 6]]],
  X: [[[0, 0], [4, 6]], [[0, 6], [4, 0]]],
  Y: [[[0, 6], [2, 3], [4, 6]], [[2, 3], [2, 0]]],
  Z: [[[0, 6], [4, 6], [0, 0], [4, 0]]],
  ".": [[[2, 0], [2, 0.3]]],
  ",": [[[2, 0.4], [1.4, -0.8]]],
  "-": [[[1, 3], [3, 3]]],
  "/": [[[0, 0], [4, 6]]],
  ":": [[[2, 0.5], [2, 0.8]], [[2, 4], [2, 4.3]]],
};

/** Text as convex polygons in 2D (metres): baseline at v = 0 from u = 0, cap height `height`. */
export function strokeText(text: string, height: number, weight = 0.17): { polys: Vec2[][]; width: number } {
  const k = height / 6;
  const w = weight * height; // stroke width
  const polys: Vec2[][] = [];
  let x = 0;
  for (const ch of text.toUpperCase()) {
    const g = GLYPHS[ch];
    if (g) {
      for (const line of g) {
        const pts = line.map(([a, b]) => [x + a! * k, b! * k] as Vec2);
        for (let i = 0; i + 1 < pts.length; i++) {
          const a = pts[i]!, c = pts[i + 1]!;
          const dx = c[0] - a[0], dy = c[1] - a[1];
          const l = Math.hypot(dx, dy) || 1;
          const nx = (-dy / l) * (w / 2), ny = (dx / l) * (w / 2);
          // extend each end a little so joints close
          const ex = (dx / l) * (w * 0.15), ey = (dy / l) * (w * 0.15);
          polys.push([[a[0] - nx - ex, a[1] - ny - ey], [c[0] - nx + ex, c[1] - ny + ey], [c[0] + nx + ex, c[1] + ny + ey], [a[0] + nx - ex, a[1] + ny - ey]]);
        }
        for (const p of pts) {
          const r = w / 2;
          polys.push(Array.from({ length: 8 }, (_, j) => [p[0] + r * Math.cos(((j + 0.5) * Math.PI) / 4), p[1] + r * Math.sin(((j + 0.5) * Math.PI) / 4)] as Vec2));
        }
      }
    }
    x += 5.6 * k;
  }
  return { polys, width: Math.max(0, x - 1.6 * k) };
}

/** Clip a convex polygon to u in [u0, u1] and v in [v0, v1]. */
function clipBox(poly: Vec2[], u0: number, u1: number, v0: number, v1: number): Vec2[] {
  let out = poly;
  const planes: [number, number, number][] = [[0, 1, u0], [0, -1, u1], [1, 1, v0], [1, -1, v1]];
  for (const [ax, s, c] of planes) {
    const inp = out;
    out = [];
    const f = (p: Vec2) => s * (p[ax]! - c);
    for (let i = 0; i < inp.length; i++) {
      const a = inp[i]!, b = inp[(i + 1) % inp.length]!;
      const fa = f(a), fb = f(b);
      if (fa >= 0) out.push(a);
      if (fa >= 0 !== fb >= 0) {
        const t = fa / (fa - fb);
        out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
      }
    }
    if (out.length < 3) return [];
  }
  return out;
}

/** A surface for decals: (u, v) -> point and outward normal (in the builder's local frame). */
export type DecalSurface = (u: number, v: number) => { p: Vec3; n: Vec3 };

/** Lay polygons onto a surface, cut on a `cell` grid plus the given creases along u and v, `lift`
 * metres off it along its normal. Writes with the builder's current material and transform. */
export function decal(b: MeshBuilder, polys: Vec2[][], surf: DecalSurface, cell = 0.03, creasesU: number[] = [], creasesV: number[] = [], lift = 6e-4): void {
  for (const poly of polys) {
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    for (const [u, v] of poly) { u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v); }
    const cuts = (lo: number, hi: number, creases: number[]) => {
      const s = new Set<number>([lo, hi]);
      for (let x = Math.ceil(lo / cell) * cell; x < hi; x += cell) s.add(x);
      for (const c of creases) if (c > lo && c < hi) s.add(c);
      return [...s].sort((a, c) => a - c);
    };
    const us = cuts(u0, u1, creasesU), vs = cuts(v0, v1, creasesV);
    for (let i = 0; i + 1 < us.length; i++) for (let j = 0; j + 1 < vs.length; j++) {
      const piece = clipBox(poly, us[i]!, us[i + 1]!, vs[j]!, vs[j + 1]!);
      if (piece.length < 3) continue;
      const ids = piece.map(([u, v]) => {
        const s = surf(u, v);
        return b.vertex([s.p[0] + s.n[0] * lift, s.p[1] + s.n[1] * lift, s.p[2] + s.n[2] * lift], s.n, 0);
      });
      // counter-clockwise in (u, v) is outward when the surface's (u, v, n) is right handed
      for (let k = 1; k + 1 < ids.length; k++) b.tri(ids[0]!, ids[k]!, ids[k + 1]!);
    }
  }
}

/** ISO 6346 check digit of an owner code + category (4 letters) and a 6-digit serial. */
export function iso6346CheckDigit(prefix: string, serial: string): number {
  const val = (ch: string) => {
    if (/[0-9]/.test(ch)) return Number(ch);
    // A = 10, skipping multiples of 11
    let v = 10;
    for (let c = 65; c < ch.charCodeAt(0); c++) { v++; if (v % 11 === 0) v++; }
    return v;
  };
  const s = (prefix + serial).toUpperCase();
  let sum = 0;
  for (let i = 0; i < 10; i++) sum += val(s[i]!) * 2 ** i;
  return (sum % 11) % 10;
}
