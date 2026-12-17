// Lifted from Loom (src/structures/curve.ts): arc-length splines on the ground plane, for roads, rails,
// kerbs, cables seen from above; Loom can import it from here.
// Curves structures follow: a centripetal Catmull-Rom spline (or a polyline with sharp corners) through control
// points on the ground plane, resampled densely by arc length. Frames are (T, Y, W) with W = T x Y.
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));

export type Ground = (x: number, z: number) => number;

export interface Frame { x: number; z: number; tx: number; tz: number; wx: number; wz: number }

export class Curve {
  /** Dense samples: x, z, cumulative length. */
  private readonly xs: Float64Array;
  private readonly zs: Float64Array;
  private readonly ss: Float64Array;
  readonly length: number;

  /** `fillet`: a polyline's corners rounded to this radius (m), so what follows it turns instead of folding. */
  /** `minRadius`: where the line turns tighter than this (m), it is relaxed until it doesn't (a path can't turn
   *  tighter than its half width without its inside edge folding back over itself). */
  constructor(readonly points: readonly [number, number][], readonly smooth = true, readonly step = 0.1, readonly fillet = 0, minRadius = 0) {
    let pts = smooth ? catmull(points, step) : fillet > 0 ? filleted(points, step, fillet) : polyline(points, step);
    // (relaxed on a coarse copy, every half metre: a pass moves a bend by about a sample, so a fold metres across
    // would take thousands of passes at the fine step; then drawn smooth through it again)
    if (minRadius > 0 && pts.length > 8) {
      const stride = Math.max(1, Math.round(0.5 / step)), coarse: number[] = [];
      for (let i = 0; i < pts.length / 2; i += stride) coarse.push(pts[2 * i]!, pts[2 * i + 1]!);
      if ((pts.length / 2 - 1) % stride) coarse.push(pts[pts.length - 2]!, pts[pts.length - 1]!);
      if (relax(coarse, minRadius)) {
        const cp: [number, number][] = [];
        for (let i = 0; i < coarse.length; i += 2) cp.push([coarse[i]!, coarse[i + 1]!]);
        pts = catmull(cp, step);
      }
    }
    const n = pts.length / 2;
    this.xs = new Float64Array(n); this.zs = new Float64Array(n); this.ss = new Float64Array(n);
    let s = 0;
    for (let i = 0; i < n; i++) {
      this.xs[i] = pts[2 * i]!; this.zs[i] = pts[2 * i + 1]!;
      if (i) s += Math.hypot(this.xs[i]! - this.xs[i - 1]!, this.zs[i]! - this.zs[i - 1]!);
      this.ss[i] = s;
    }
    this.length = s;
  }

  /** Index of the sample segment containing arc length s. */
  private seg(s: number): number {
    let lo = 0, hi = this.ss.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (this.ss[m]! <= s) lo = m; else hi = m; }
    return lo;
  }

  /** Position and frame at arc length s (clamped to the curve; beyond the ends the end tangents extend it). */
  at(s: number): Frame {
    const n = this.ss.length;
    if (n < 2) return { x: this.xs[0] ?? 0, z: this.zs[0] ?? 0, tx: 1, tz: 0, wx: 0, wz: 1 };
    const i = this.seg(clamp(s, 0, this.length));
    const s0 = this.ss[i]!, s1 = this.ss[i + 1]!;
    const dx = this.xs[i + 1]! - this.xs[i]!, dz = this.zs[i + 1]! - this.zs[i]!;
    const l = Math.hypot(dx, dz) || 1;
    // tangent: blend the neighbouring segments' directions so frames turn smoothly
    let tx = dx / l, tz = dz / l;
    if (this.smooth) {
      const t = (s - s0) / Math.max(1e-9, s1 - s0);
      const j = t < 0.5 ? i - 1 : i + 1;
      if (j >= 0 && j + 1 < n) {
        const ex = this.xs[j + 1]! - this.xs[j]!, ez = this.zs[j + 1]! - this.zs[j]!, el = Math.hypot(ex, ez) || 1;
        const k = t < 0.5 ? 0.5 - t : t - 0.5;
        tx = tx * (1 - k) + (ex / el) * k; tz = tz * (1 - k) + (ez / el) * k;
        const tl = Math.hypot(tx, tz) || 1; tx /= tl; tz /= tl;
      }
    }
    const t = (s - s0) / Math.max(1e-9, s1 - s0);
    // W = T x Y = (-tz, 0, tx)
    return { x: this.xs[i]! + dx * t, z: this.zs[i]! + dz * t, tx, tz, wx: -tz, wz: tx };
  }

  /** Nearest point: arc length s and signed offset w along W (x, z) - at(s). Coarse scan, then the two segments nearest. */
  project(x: number, z: number): { s: number; w: number; d: number } {
    const n = this.ss.length, stride = 8, B = Curve.BLOCK;
    // blocks of the curve as circles: only those that can hold a nearer point are scanned (the terrain stamp asks
    // for every texel near a path; a long lane's whole length per texel was the most of its cost)
    const bl = (this._blocks ??= this.blocks()), m = bl.length / 3, dc = (Curve._dc.length >= m ? Curve._dc : (Curve._dc = new Float64Array(m * 2)));
    let ub = Infinity;
    for (let k = 0; k < m; k++) { const ex = bl[3 * k]! - x, ez = bl[3 * k + 1]! - z, d = Math.sqrt(ex * ex + ez * ez); dc[k] = d; if (d + bl[3 * k + 2]! < ub) ub = d + bl[3 * k + 2]!; }
    let best = 0, bd = Infinity;
    for (let k = 0; k < m; k++) {
      if (dc[k]! - bl[3 * k + 2]! > ub) continue;
      const i0 = k * B;
      for (let i = i0; i < Math.min(n, i0 + B); i += stride) {
        const d = (this.xs[i]! - x) ** 2 + (this.zs[i]! - z) ** 2;
        if (d < bd) { bd = d; best = i; }
      }
    }
    let bs = 0, bw = 0;
    bd = Infinity;
    for (let i = Math.max(0, best - stride); i < Math.min(n - 1, best + stride); i++) {
      const ax = this.xs[i]!, az = this.zs[i]!, dx = this.xs[i + 1]! - ax, dz = this.zs[i + 1]! - az;
      const l2 = dx * dx + dz * dz || 1e-12;
      const t = clamp(((x - ax) * dx + (z - az) * dz) / l2, 0, 1);
      const px = ax + dx * t, pz = az + dz * t, d = (x - px) ** 2 + (z - pz) ** 2;
      if (d < bd) {
        bd = d;
        bs = this.ss[i]! + t * Math.sqrt(l2);
        const l = Math.sqrt(l2);
        // W = (-tz, tx)
        bw = ((x - px) * (-dz / l) + (z - pz) * (dx / l));
      }
    }
    return { s: bs, w: bw, d: Math.sqrt(bd) };
  }

  static readonly BLOCK = 64;
  private static _dc = new Float64Array(64);
  private _blocks?: Float64Array;
  /** Per block of BLOCK points: (centre x, centre z, radius). */
  private blocks(): Float64Array {
    const n = this.ss.length, B = Curve.BLOCK, m = Math.ceil(n / B), out = new Float64Array(m * 3);
    for (let k = 0; k < m; k++) {
      const a = k * B, b = Math.min(n, a + B);
      let cx = 0, cz = 0;
      for (let i = a; i < b; i++) { cx += this.xs[i]!; cz += this.zs[i]!; }
      cx /= b - a; cz /= b - a;
      let r = 0;
      for (let i = a; i < b; i++) r = Math.max(r, Math.hypot(this.xs[i]! - cx, this.zs[i]! - cz));
      out[3 * k] = cx; out[3 * k + 1] = cz; out[3 * k + 2] = r;
    }
    return out;
  }

  /** Bounding box of the curve (x0, z0, x1, z1). */
  bounds(): [number, number, number, number] {
    let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
    for (let i = 0; i < this.xs.length; i++) { x0 = Math.min(x0, this.xs[i]!); x1 = Math.max(x1, this.xs[i]!); z0 = Math.min(z0, this.zs[i]!); z1 = Math.max(z1, this.zs[i]!); }
    return [x0, z0, x1, z1];
  }

  /** Arc lengths of the control points (corners of a polyline). */
  knots(): number[] {
    const out: number[] = [];
    for (const [px, pz] of this.points) {
      let best = 0, bd = Infinity;
      for (let i = 0; i < this.ss.length; i++) {
        const d = (this.xs[i]! - px) ** 2 + (this.zs[i]! - pz) ** 2;
        if (d < bd) { bd = d; best = i; }
      }
      out.push(this.ss[best]!);
    }
    return out;
  }

  /** Signed curvature (1/m) at s, from the frames a little either side. */
  curvature(s: number, ds = 0.5): number {
    const a = this.at(s - ds), b = this.at(s + ds);
    const da = Math.atan2(b.tz, b.tx) - Math.atan2(a.tz, a.tx);
    return Math.atan2(Math.sin(da), Math.cos(da)) / (2 * ds);
  }
}

/** Pull the samples where the line turns tighter than r toward their neighbours' midpoint, a pass at a time (ends
 *  fixed); whether any moved. */
function relax(p: number[], r: number): boolean {
  const n = p.length / 2;
  let moved = false;
  for (let pass = 0; pass < 400; pass++) {
    let worst = 0;
    for (let i = 1; i + 1 < n; i++) {
      const ax = p[2 * i - 2]!, az = p[2 * i - 1]!, bx = p[2 * i]!, bz = p[2 * i + 1]!, cx = p[2 * i + 2]!, cz = p[2 * i + 3]!;
      const l1 = Math.hypot(bx - ax, bz - az), l2 = Math.hypot(cx - bx, cz - bz);
      // curvature from the turn over the two segments
      const turn = Math.abs(Math.atan2((bx - ax) * (cz - bz) - (bz - az) * (cx - bx), (bx - ax) * (cx - bx) + (bz - az) * (cz - bz)));
      const k = (2 * turn) / Math.max(1e-6, l1 + l2);
      if (k * r <= 1) continue;
      worst = Math.max(worst, k * r);
      p[2 * i] = bx + 0.5 * ((ax + cx) / 2 - bx); p[2 * i + 1] = bz + 0.5 * ((az + cz) / 2 - bz);
      moved = true;
    }
    if (worst <= 1) break;
  }
  return moved;
}

function polyline(p: readonly [number, number][], step: number): number[] {
  const out: number[] = [];
  for (let i = 0; i + 1 < p.length; i++) {
    const [ax, az] = p[i]!, [bx, bz] = p[i + 1]!;
    const n = Math.max(1, Math.ceil(Math.hypot(bx - ax, bz - az) / step));
    for (let k = 0; k < n; k++) out.push(ax + ((bx - ax) * k) / n, az + ((bz - az) * k) / n);
  }
  const last = p[p.length - 1];
  if (last) out.push(last[0], last[1]);
  return out;
}

/**
 * A polyline with each corner replaced by a circular arc of radius r (smaller where the legs are short: the cut-back
 * stays under 45% of either leg). Something offset across it by less than r turns round the corner without folding.
 */
function filleted(p: readonly [number, number][], step: number, r: number): number[] {
  if (p.length < 3) return polyline(p, step);
  const pts: [number, number][] = [p[0]!];
  for (let i = 1; i + 1 < p.length; i++) {
    const [ax, az] = p[i - 1]!, [bx, bz] = p[i]!, [cx, cz] = p[i + 1]!;
    const l0 = Math.hypot(bx - ax, bz - az), l1 = Math.hypot(cx - bx, cz - bz);
    if (l0 < 1e-6 || l1 < 1e-6) continue;
    const d0x = (bx - ax) / l0, d0z = (bz - az) / l0, d1x = (cx - bx) / l1, d1z = (cz - bz) / l1;
    const th = Math.acos(clamp(d0x * d1x + d0z * d1z, -1, 1));
    if (th < 0.03) { pts.push([bx, bz]); continue; }
    const t = Math.min(r * Math.tan(th / 2), 0.45 * l0, 0.45 * l1), rr = t / Math.tan(th / 2);
    // the arc from A (back along the first leg) to B (on along the second), about a centre inside the turn
    const Ax = bx - d0x * t, Az = bz - d0z * t;
    const side = Math.sign(d0x * d1z - d0z * d1x) || 1;
    const nx = -d0z * side, nz = d0x * side;
    const ox = Ax + nx * rr, oz = Az + nz * rr;
    const a0 = Math.atan2(Az - oz, Ax - ox), n = Math.max(2, Math.ceil((rr * th) / Math.max(step, 0.05)));
    for (let k = 0; k <= n; k++) { const a = a0 + side * th * (k / n); pts.push([ox + Math.cos(a) * rr, oz + Math.sin(a) * rr]); }
  }
  pts.push(p[p.length - 1]!);
  return polyline(pts, step);
}

/** Centripetal Catmull-Rom (alpha 0.5: no cusps or self-loops on uneven spacing), ends extended by reflection. */
function catmull(p: readonly [number, number][], step: number): number[] {
  if (p.length < 3) return polyline(p, step);
  const P = [[2 * p[0]![0] - p[1]![0], 2 * p[0]![1] - p[1]![1]], ...p, [2 * p[p.length - 1]![0] - p[p.length - 2]![0], 2 * p[p.length - 1]![1] - p[p.length - 2]![1]]] as [number, number][];
  const out: number[] = [];
  for (let i = 1; i + 2 < P.length; i++) {
    const p0 = P[i - 1]!, p1 = P[i]!, p2 = P[i + 1]!, p3 = P[i + 2]!;
    const tj = (a: number[], b: number[]) => Math.max(1e-4, Math.sqrt(Math.hypot(b[0]! - a[0]!, b[1]! - a[1]!)));
    const t0 = 0, t1 = t0 + tj(p0, p1), t2 = t1 + tj(p1, p2), t3 = t2 + tj(p2, p3);
    const n = Math.max(1, Math.ceil(Math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / step));
    for (let k = 0; k < n; k++) {
      const t = t1 + ((t2 - t1) * k) / n;
      const L = (a: number[], b: number[], ta: number, tb: number) => [((tb - t) / (tb - ta)) * a[0]! + ((t - ta) / (tb - ta)) * b[0]!, ((tb - t) / (tb - ta)) * a[1]! + ((t - ta) / (tb - ta)) * b[1]!];
      const A1 = L(p0, p1, t0, t1), A2 = L(p1, p2, t1, t2), A3 = L(p2, p3, t2, t3);
      const B1 = L(A1, A2, t0, t2), B2 = L(A2, A3, t1, t3);
      const C = L(B1, B2, t1, t2);
      out.push(C[0]!, C[1]!);
    }
  }
  const last = p[p.length - 1]!;
  out.push(last[0], last[1]);
  return out;
}

/** Ground heights along a curve, every `step` m, optionally across a width (max over the cross-section). */
export class Profile {
  readonly h: Float64Array;
  constructor(readonly curve: Curve, ground: Ground, readonly step = 0.25, across: number[] = [0], reduce: "min" | "max" | "mean" = "mean") {
    const n = Math.max(2, Math.ceil(curve.length / step) + 1);
    this.h = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const f = curve.at(i * step);
      const hs = across.map((w) => ground(f.x + f.wx * w, f.z + f.wz * w));
      this.h[i] = reduce === "min" ? Math.min(...hs) : reduce === "max" ? Math.max(...hs) : hs.reduce((a, b) => a + b, 0) / hs.length;
    }
  }
  /** A profile from heights sampled elsewhere (a worker gets the arrays, not the ground). */
  static from(curve: Curve, step: number, h: Float64Array): Profile {
    const out = Object.create(Profile.prototype) as Profile;
    Object.assign(out, { curve, step, h });
    return out;
  }
  at(s: number): number {
    const x = clamp(s / this.step, 0, this.h.length - 1.000001), i = Math.floor(x), t = x - i;
    return this.h[i]! * (1 - t) + this.h[i + 1]! * t;
  }
  /** Gaussian-ish smoothing (box blur, 3 passes) over a window (m); returns a new profile sharing the curve. */
  smoothed(window: number): Profile {
    const out = Object.create(Profile.prototype) as Profile;
    const r = Math.max(1, Math.round(window / this.step / 2));
    let a = Float64Array.from(this.h);
    for (let pass = 0; pass < 3; pass++) {
      const b = new Float64Array(a.length);
      for (let i = 0; i < a.length; i++) {
        let s = 0, c = 0;
        for (let k = -r; k <= r; k++) { const j = clamp(i + k, 0, a.length - 1); s += a[j]!; c++; }
        b[i] = s / c;
      }
      a = b;
    }
    Object.assign(out, { curve: this.curve, step: this.step, h: a });
    return out;
  }
  /** Limit the grade (rise over run) by raising lows: a path that climbs no steeper than `grade`. */
  graded(grade: number): Profile {
    const out = Object.create(Profile.prototype) as Profile;
    const a = Float64Array.from(this.h), d = grade * this.step;
    // two sweeps of a "no faster than grade" envelope, then the average of up and down envelopes (cut and fill)
    const up = Float64Array.from(a), dn = Float64Array.from(a);
    for (let i = 1; i < a.length; i++) up[i] = Math.min(up[i]!, up[i - 1]! + d), up[i] = Math.max(up[i]!, up[i - 1]! - d);
    for (let i = a.length - 2; i >= 0; i--) dn[i] = Math.min(dn[i]!, dn[i + 1]! + d), dn[i] = Math.max(dn[i]!, dn[i + 1]! - d);
    for (let i = 0; i < a.length; i++) a[i] = (up[i]! + dn[i]!) / 2;
    Object.assign(out, { curve: this.curve, step: this.step, h: a });
    return out;
  }
}
