import type { Ocean } from "./ocean.js";

/**
 * The swell (ocean.ts) on the CPU: the same waves swellWgsl writes into every shader -- the solver's
 * relaxation zone, the renderer's open sea -- evaluated in TS, for what runs beside the solver on the
 * CPU (a hull floating on the open sea, floating.ts; tests). Mirrors swellWgsl term for term: linear
 * (Airy) waves at their rest positions, made choppy by displacing the water sideways and finding the
 * rest position under a point by Newton (swellRest).
 *
 * Positions are tank-relative, like the shaders': `origin` is the tank's place in the sea
 * (FlipSolver.seaOrigin; unwrapped is fine in double precision).
 */
export class Swell {
  private readonly kx: Float64Array;
  private readonly kz: Float64Array;
  private readonly omega: Float64Array;
  private readonly amp: Float64Array;
  private readonly phase: Float64Array;
  private readonly k: Float64Array;
  private readonly invSinh: Float64Array;
  readonly level: number;
  readonly floor: number;
  readonly depth: number;
  readonly chop: number;
  private readonly ramp: number;
  /** The tank's place in the sea (m, x and z). */
  origin: [number, number] = [0, 0];

  constructor(readonly ocean: Ocean) {
    const n = ocean.swell.length;
    this.kx = new Float64Array(n);
    this.kz = new Float64Array(n);
    this.omega = new Float64Array(n);
    this.amp = new Float64Array(n);
    this.phase = new Float64Array(n);
    this.k = new Float64Array(n);
    this.invSinh = new Float64Array(n);
    ocean.swell.forEach((w, i) => {
      this.kx[i] = w.kx;
      this.kz[i] = w.kz;
      this.omega[i] = w.omega;
      this.amp[i] = w.amplitude;
      this.phase[i] = w.phase;
      this.k[i] = Math.hypot(w.kx, w.kz);
      this.invSinh[i] = 1 / Math.sinh(this.k[i]! * ocean.depth);
    });
    this.level = ocean.level;
    this.floor = ocean.floor;
    this.depth = ocean.depth;
    this.chop = ocean.chop;
    this.ramp = ocean.ramp;
  }

  /** 0 to 1 as the waves grow in (swellRamp). */
  rampAt(t: number): number {
    const u = Math.min(Math.max(t / this.ramp, 0), 1);
    return u * u * (3 - 2 * u);
  }

  private theta(i: number, x: number, z: number, t: number): number {
    return this.kx[i]! * (x + this.origin[0]) + this.kz[i]! * (z + this.origin[1]) - this.omega[i]! * t + this.phase[i]!;
  }

  /** The rest position (x0, z0) of the water now at (x, z) (swellRest; the identity without chop). */
  rest(x: number, z: number, t: number, out: Float64Array): void {
    let x0 = x, z0 = z;
    if (this.chop > 0) {
      const s = this.chop * this.rampAt(t);
      for (let it = 0; it < 4; it++) {
        let dx = 0, dz = 0, jxx = 0, jxz = 0, jzz = 0;
        for (let i = 0; i < this.k.length; i++) {
          const th = this.theta(i, x0, z0, t), k = this.k[i]!, a = this.amp[i]!, kx = this.kx[i]!, kz = this.kz[i]!;
          const sn = (a * Math.sin(th)) / k, cs = (a * Math.cos(th)) / k;
          dx -= kx * sn; dz -= kz * sn;
          jxx -= kx * kx * cs; jxz -= kx * kz * cs; jzz -= kz * kz * cs;
        }
        dx *= s; dz *= s; jxx *= s; jxz *= s; jzz *= s;
        const rx = x0 + dx - x, rz = z0 + dz - z;
        const a = 1 + jxx, c = 1 + jzz;
        const det = Math.max(a * c - jxz * jxz, 0.25);
        x0 -= (c * rx - jxz * rz) / det;
        z0 -= (a * rz - jxz * rx) / det;
      }
    }
    out[0] = x0;
    out[1] = z0;
  }

  /** The surface's height (m, world: the still level plus the swell) at (x, z) and time t. */
  height(x: number, z: number, t: number): number {
    this.rest(x, z, t, _r);
    let h = 0;
    for (let i = 0; i < this.k.length; i++) h += this.amp[i]! * Math.cos(this.theta(i, _r[0]!, _r[1]!, t));
    return this.level + this.rampAt(t) * h;
  }

  /** The water's velocity (m/s, into out) at (x, y, z) and time t: Airy orbital velocity at the rest
   * position, at the height above the bed (no higher than the surface: above it, the surface's). */
  velocity(x: number, y: number, z: number, t: number, out: Float64Array): void {
    this.rest(x, z, t, _r);
    const ramp = this.rampAt(t);
    let h = 0;
    for (let i = 0; i < this.k.length; i++) h += this.amp[i]! * Math.cos(this.theta(i, _r[0]!, _r[1]!, t));
    const zb = Math.min(Math.max(y - this.floor, 0), this.depth + ramp * h);
    let vx = 0, vy = 0, vz = 0;
    for (let i = 0; i < this.k.length; i++) {
      const th = this.theta(i, _r[0]!, _r[1]!, t), k = this.k[i]!;
      const s = this.amp[i]! * this.omega[i]! * this.invSinh[i]!;
      const along = (s * Math.cosh(k * zb) * Math.cos(th)) / k;
      vx += this.kx[i]! * along;
      vy += s * Math.sinh(k * zb) * Math.sin(th);
      vz += this.kz[i]! * along;
    }
    out[0] = ramp * vx;
    out[1] = ramp * vy;
    out[2] = ramp * vz;
  }
}
const _r = new Float64Array(2);
