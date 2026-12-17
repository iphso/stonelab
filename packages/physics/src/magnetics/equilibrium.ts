/** An axisymmetric (tokamak) magnetic equilibrium as fields you can query: poloidal flux psi(R, Z)
 * as a C2 bicubic spline, B = grad(psi) x grad(phi) / R + F(psi) grad(phi), X-points and the
 * magnetic axis by Newton on grad(psi), the separatrix at the outboard midplane, the wall polygon,
 * and field-line tracing to the wall (scrape-off-layer connection lengths, flux expansion,
 * strike-point incidence angles).
 *
 * Built from a gEQDSK file (./geqdsk) but the class only needs the grid, psi, F and a wall, so
 * other sources (a free-boundary solve, a Fourier VMEC slice) can feed it. Units: m, T, Wb/rad. */

import { BicubicSpline, CubicSpline, type Eval2 } from "../numeric/spline";
import { rk45 } from "../numeric/ode";
import { contourLines } from "../numeric/contour";
import { contains, firstCrossing, polygon, type Polygon2 } from "../numeric/geom2d";
import type { Geqdsk } from "./geqdsk";

export interface CriticalPoint {
  R: number;
  Z: number;
  psi: number;
  psiN: number;
  /** "x" = saddle (X-point), "o" = extremum (magnetic axis). */
  kind: "x" | "o";
}

export interface FieldAt {
  BR: number;
  BZ: number;
  Bt: number;
  Bp: number;
  B: number;
  psi: number;
  psiN: number;
}

export interface TraceOptions {
  /** +1 / -1 along / against B. */
  direction?: 1 | -1;
  /** Give up after this parallel length (m). */
  maxLength?: number;
  /** Largest parallel step (m). */
  hMax?: number;
  rtol?: number;
}

export interface FieldLineTrace {
  /** Parallel length from the start (m), and the path. */
  L: Float64Array;
  R: Float64Array;
  Z: Float64Array;
  phi: Float64Array;
  /** Hit the wall (with which edge, and the field-line angle to its surface) or ran out. */
  end: "wall" | "maxLength";
  wallEdge?: number;
  /** Angle between B and the wall surface at the strike point (rad), axisymmetric wall. */
  incidence?: number;
}

export class Equilibrium {
  readonly psi: BicubicSpline;
  readonly psiAxis: number;
  readonly psiBoundary: number;
  readonly axis: { R: number; Z: number };
  readonly wall: Polygon2;
  /** Vacuum R*Bt (T m), used outside the plasma. */
  readonly fVacuum: number;
  private readonly fpol: CubicSpline;
  private readonly e: Eval2 = { f: 0, fx: 0, fy: 0, fxx: 0, fyy: 0, fxy: 0 };

  constructor(o: {
    r: ArrayLike<number>;
    z: ArrayLike<number>;
    psi: ArrayLike<number>;
    psiAxis: number;
    psiBoundary: number;
    axis: { R: number; Z: number };
    fpol: ArrayLike<number>;
    wallR: ArrayLike<number>;
    wallZ: ArrayLike<number>;
  }) {
    this.psi = new BicubicSpline(o.r, o.z, o.psi);
    const n = o.fpol.length;
    const grid = Array.from({ length: n }, (_, i) => i / (n - 1));
    this.fpol = new CubicSpline(grid, o.fpol);
    this.fVacuum = o.fpol[n - 1];
    this.wall = polygon(o.wallR, o.wallZ);
    // Refine the axis and the flux there (the file's values are often a grid point off).
    const ax = this.criticalPoint(o.axis.R, o.axis.Z, o.psiAxis, o.psiBoundary);
    this.axis = ax ? { R: ax.R, Z: ax.Z } : o.axis;
    this.psiAxis = ax ? ax.psi : o.psiAxis;
    this.psiBoundary = o.psiBoundary;
  }

  /** Build from a gEQDSK file. Poloidal flux conventions differ between codes (COCOS): psi per
   * radian (EFIT, COCOS 1-8) or the full Wb (COCOS 11-18, e.g. LIUQE). The convention is detected
   * from the file itself: Ampere's law around its plasma boundary, the loop integral of B_p, must
   * equal mu0 |I_p| from the header. A ratio of 2 pi means psi is in Wb, and it is rescaled to
   * per radian (what B_p = |grad psi| / R assumes). `psiScale` is set on the result. */
  static fromGeqdsk(g: Geqdsk): Equilibrium {
    if (g.rlim.length < 3) throw new Error("gEQDSK has no limiter/wall contour");
    const build = (k: number) => new Equilibrium({
      r: g.r, z: g.z, psi: k === 1 ? g.psirz : Array.from(g.psirz, (x) => x / k), psiAxis: g.simag / k, psiBoundary: g.sibry / k,
      axis: { R: g.rmaxis, Z: g.zmaxis }, fpol: g.fpol, wallR: g.rlim, wallZ: g.zlim,
    });
    const eq = build(1);
    const ratio = eq.ampereRatio(g);
    if (ratio !== null && ratio > 4 && ratio < 9) {
      const scaled = build(2 * Math.PI);
      scaled.psiScale = 2 * Math.PI;
      return scaled;
    }
    return eq;
  }

  /** Factor the file's psi was divided by on load (1 = already per radian). */
  psiScale = 1;

  /** (loop integral of B_p around the closed psiN = 0.95 surface) / (mu0 |I_p|), or null if the
   * file has no current or the surface cannot be found. The file's own boundary (rbbbs) is not
   * used: some codes write it with the divertor legs included. With psi per radian the ratio is
   * just below 1 (the current outside psiN = 0.95 is small); with psi in Wb it is near 2 pi. */
  ampereRatio(g: Pick<Geqdsk, "r" | "z" | "psirz" | "current">): number | null {
    if (!g.current) return null;
    const level = this.psiAxis + 0.95 * (this.psiBoundary - this.psiAxis);
    const loops = contourLines(g.r, g.z, g.psirz, level).filter((l) => {
      const n = l.length;
      return n > 8 && Math.hypot(l[0][0] - l[n - 1][0], l[0][1] - l[n - 1][1]) < 1e-6 && contains(polygon(l.map((p) => p[0]), l.map((p) => p[1])), this.axis.R, this.axis.Z);
    });
    if (!loops.length) return null;
    const l = loops[0];
    let circ = 0;
    for (let k = 1; k < l.length; k++) {
      const dl = Math.hypot(l[k][0] - l[k - 1][0], l[k][1] - l[k - 1][1]);
      circ += this.field(0.5 * (l[k][0] + l[k - 1][0]), 0.5 * (l[k][1] + l[k - 1][1])).Bp * dl;
    }
    return circ / (4e-7 * Math.PI * Math.abs(g.current));
  }

  psiN(R: number, Z: number): number {
    return (this.psi.value(R, Z) - this.psiAxis) / (this.psiBoundary - this.psiAxis);
  }

  /** R * Bt as a function of normalised flux (vacuum value outside the plasma). */
  F(psiN: number): number {
    return psiN >= 1 || psiN < 0 ? this.fVacuum : this.fpol.eval(psiN);
  }

  field(R: number, Z: number, out?: FieldAt): FieldAt {
    const e = this.psi.eval(R, Z, this.e);
    const BR = -e.fy / R, BZ = e.fx / R;
    const psiN = (e.f - this.psiAxis) / (this.psiBoundary - this.psiAxis);
    const Bt = this.F(psiN) / R;
    const Bp = Math.hypot(BR, BZ);
    const o = out ?? ({} as FieldAt);
    o.BR = BR; o.BZ = BZ; o.Bt = Bt; o.Bp = Bp; o.B = Math.hypot(Bp, Bt); o.psi = e.f; o.psiN = psiN;
    return o;
  }

  /** Newton on grad(psi) = 0 from (R0, Z0); undefined if it does not converge in the grid. */
  criticalPoint(R0: number, Z0: number, psiAxis = this.psiAxis, psiBoundary = this.psiBoundary): CriticalPoint | undefined {
    let R = R0, Z = Z0;
    const e = this.e;
    for (let it = 0; it < 60; it++) {
      this.psi.eval(R, Z, e);
      const det = e.fxx * e.fyy - e.fxy * e.fxy;
      if (det === 0) return undefined;
      let dR = -(e.fyy * e.fx - e.fxy * e.fy) / det;
      let dZ = -(-e.fxy * e.fx + e.fxx * e.fy) / det;
      const step = Math.hypot(dR, dZ), maxStep = 0.05;
      if (step > maxStep) { dR *= maxStep / step; dZ *= maxStep / step; }
      R += dR; Z += dZ;
      if (R < this.psi.x[0] || R > this.psi.x[this.psi.nx - 1] || Z < this.psi.y[0] || Z > this.psi.y[this.psi.ny - 1]) return undefined;
      if (step < 1e-11) {
        this.psi.eval(R, Z, e);
        const d = e.fxx * e.fyy - e.fxy * e.fxy;
        return { R, Z, psi: e.f, psiN: (e.f - psiAxis) / (psiBoundary - psiAxis), kind: d < 0 ? "x" : "o" };
      }
    }
    return undefined;
  }

  /** X-points inside the wall, ordered by |psiN - 1| (the primary, separatrix-defining one first). */
  xPoints(): CriticalPoint[] {
    const { x, y, nx, ny } = this.psi;
    const found: CriticalPoint[] = [];
    const g = (i: number, j: number) => {
      const e = this.psi.eval(x[i], y[j], this.e);
      return Math.hypot(e.fx / x[i], e.fy / x[i]);
    };
    for (let j = 1; j < ny - 1; j++)
      for (let i = 1; i < nx - 1; i++) {
        if (!contains(this.wall, x[i], y[j])) continue;
        const c = g(i, j);
        if (c > g(i - 1, j) || c > g(i + 1, j) || c > g(i, j - 1) || c > g(i, j + 1)) continue;
        const cp = this.criticalPoint(x[i], y[j]);
        if (!cp || cp.kind !== "x" || !contains(this.wall, cp.R, cp.Z)) continue;
        if (found.some((f) => Math.hypot(f.R - cp.R, f.Z - cp.Z) < 1e-6)) continue;
        found.push(cp);
      }
    return found.sort((a, b) => Math.abs(a.psiN - 1) - Math.abs(b.psiN - 1));
  }

  /** Outboard-midplane radius where psiN = level (default the separatrix), by bisection along
   * Z = Z_axis from the axis to the wall. */
  midplaneR(level = 1): number {
    const Z = this.axis.Z;
    let lo = this.axis.R, hi = lo;
    while (contains(this.wall, hi + 0.01, Z)) hi += 0.01;
    // Refine to the wall itself: compact machines (SPARC PRD) keep the separatrix < 1 cm off the wall.
    for (let a = hi, b = hi + 0.01, k = 0; k < 40; k++) {
      const m = 0.5 * (a + b);
      if (contains(this.wall, m, Z)) a = hi = m;
      else b = m;
    }
    if (this.psiN(hi, Z) < level) throw new Error(`midplaneR: psiN=${level} is outside the wall`);
    for (let k = 0; k < 80; k++) {
      const mid = 0.5 * (lo + hi);
      if (this.psiN(mid, Z) < level) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  }

  /** Trace the field line through (R0, Z0) to the wall, parametrised by parallel length. */
  trace(R0: number, Z0: number, opts: TraceOptions = {}): FieldLineTrace {
    const dir = opts.direction ?? 1;
    const fa = {} as FieldAt;
    const wall = this.wall;
    let hit: { edge: number } | undefined;
    const res = rk45(
      (_l, y, d) => {
        const b = this.field(y[0], y[1], fa);
        d[0] = (dir * b.BR) / b.B;
        d[1] = (dir * b.BZ) / b.B;
        d[2] = (dir * b.Bt) / (y[0] * b.B);
      },
      0,
      [R0, Z0, 0],
      opts.maxLength ?? 2000,
      {
        rtol: opts.rtol ?? 1e-9,
        atol: 1e-12,
        hMax: opts.hMax ?? 0.5,
        stop: (_t0, a, _t1, b) => {
          const c = firstCrossing(wall, a[0], a[1], b[0], b[1]);
          if (!c) return undefined;
          hit = { edge: c.edge };
          return c.s;
        },
      },
    );
    const n = res.t.length;
    const R = new Float64Array(n), Z = new Float64Array(n), phi = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      R[k] = res.y[3 * k];
      Z[k] = res.y[3 * k + 1];
      phi[k] = res.y[3 * k + 2];
    }
    const out: FieldLineTrace = { L: res.t, R, Z, phi, end: hit ? "wall" : "maxLength" };
    if (hit) {
      out.wallEdge = hit.edge;
      const b = this.field(R[n - 1], Z[n - 1]);
      const i = hit.edge, j = (i + 1) % wall.xs.length;
      const ex = wall.xs[j] - wall.xs[i], ey = wall.ys[j] - wall.ys[i];
      const el = Math.hypot(ex, ey);
      // Wall normal in the poloidal plane; the wall is toroidally symmetric so B_t is tangent.
      const bn = Math.abs((b.BR * ey - b.BZ * ex) / el);
      out.incidence = Math.asin(Math.min(1, bn / b.B));
    }
    return out;
  }
}
