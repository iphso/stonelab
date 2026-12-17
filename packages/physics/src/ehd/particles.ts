/** Charged droplets through a corona period: a port of stonelab.ehd_particles
 * (charging, drift, turbulent dispersion, deposition, and the space charge /
 * ion sink they feed back into the corona). Python steps all parcels in
 * lockstep; a parcel depends only on its own state and the frozen fields, so
 * stepping each parcel to its fate in turn is the same computation (only the
 * random stream differs, so comparisons with Python are statistical). */

import type { CoronaSolution } from "./corona";
import { type AxiElectrostatics, E_CHARGE, EPS0, K_BOLTZMANN } from "./electrostatics";
import { G, ION_MASS, MU_AIR, NU_AIR, type PipeFlow, RHO_WATER } from "./flow";

export function cunningham(a: number): number {
  const kn = 0.066e-6 / a;
  return 1 + kn * (1.257 + 0.4 * Math.exp(-1.1 / kn));
}

export function pauthenierSaturation(a: number, E: number, epsR = 80): number {
  return 4 * Math.PI * EPS0 * (3 * epsR / (epsR + 2)) * E * a * a;
}

export function chargingRate(a: number, q: number, E: number, nIon: number, mobility: number, s: number, T = 293.15, epsR = 80): number {
  const qs = pauthenierSaturation(a, E, epsR);
  const tau = 4 * EPS0 / Math.max(nIon * E_CHARGE * mobility, 1e-300);
  const qr = s * q;
  const field = qr >= qs ? 0 : qr >= 0 ? (qs / tau) * (1 - qr / Math.max(qs, 1e-300)) ** 2 : qs / tau + 4 * Math.abs(qr) / tau;
  const cBar = Math.sqrt(8 * K_BOLTZMANN * T / (Math.PI * ION_MASS));
  const x = qr * E_CHARGE / (4 * Math.PI * EPS0 * a * K_BOLTZMANN * T);
  const y = Math.min(Math.max(-x, 1e-9), 1e6);
  const factor = x >= 0 ? Math.exp(-Math.min(Math.max(x, 0), 700)) : y / -Math.expm1(-y);
  const diff = Math.PI * a * a * nIon * E_CHARGE * cBar * factor;
  return s * (field + diff);
}

/** Exact Pauthenier update over dt (constant E, n) plus explicit diffusion
 * charging; returns q_new (dq/dt = (q_new - q) / dt). */
export function fieldChargeStep(a: number, q: number, E: number, nIon: number, mobility: number, s: number, dt: number, epsR = 80): number {
  const qs = pauthenierSaturation(a, E, epsR);
  const tau = 4 * EPS0 / Math.max(nIon * E_CHARGE * mobility, 1e-300);
  const qr = s * q;
  const rateRest = chargingRate(a, q, E, nIon, mobility, s, 293.15, epsR);
  const inPauth = qr >= 0 && qr < qs && nIon > 0;
  if (!inPauth) return q + rateRest * dt;
  const t0 = tau * qr / Math.max(qs - qr, 1e-300);
  const qPauth = s * qs * (t0 + dt) / (t0 + dt + tau);
  const fieldOnly = qr < qs ? (qs / tau) * (1 - qr / Math.max(qs, 1e-300)) ** 2 : 0;
  return qPauth + (rateRest - s * fieldOnly) * dt;
}

/** xoshiro128** with Box-Muller normals; one per parcel stream when seeded per parcel. */
export class Rng {
  private s0: number; private s1: number; private s2: number; private s3: number;
  private spare = NaN;
  constructor(seed: number) {
    let x = (seed >>> 0) ^ 0x9e3779b9;
    const sm = () => { x = (x + 0x6d2b79f5) >>> 0; let t = Math.imul(x ^ (x >>> 15), 1 | x); t ^= t + Math.imul(t ^ (t >>> 7), 61 | t); return (t ^ (t >>> 14)) >>> 0; };
    this.s0 = sm(); this.s1 = sm(); this.s2 = sm(); this.s3 = sm();
  }
  u32(): number {
    const r = Math.imul(rotl(Math.imul(this.s1, 5), 7), 9) >>> 0;
    const t = this.s1 << 9;
    this.s2 ^= this.s0; this.s3 ^= this.s1; this.s1 ^= this.s2; this.s0 ^= this.s3; this.s2 ^= t; this.s3 = rotl(this.s3, 11);
    return r;
  }
  /** uniform in [0, 1) */
  random(): number { return (this.u32() * 2 ** 21 + (this.u32() >>> 11)) / 2 ** 53; }
  normal(): number {
    if (!Number.isNaN(this.spare)) { const v = this.spare; this.spare = NaN; return v; }
    let u = 0; while (u === 0) u = this.random();
    const v = this.random(), m = Math.sqrt(-2 * Math.log(u));
    this.spare = m * Math.sin(2 * Math.PI * v);
    return m * Math.cos(2 * Math.PI * v);
  }
}
const rotl = (x: number, k: number) => ((x << k) | (x >>> (32 - k))) >>> 0;

/** numpy.searchsorted(a, v) (side='left'): first index with a[idx] >= v. */
export function searchsorted(a: Float64Array, v: number): number {
  let lo = 0, hi = a.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < v) lo = m + 1; else hi = m; }
  return lo;
}

/** Bilinear sampling of cell-centred fields, z periodic over the unit cell (ehd_particles.FieldSampler). */
export class FieldSampler {
  readonly nf: number;
  private rc: Float64Array; private zc: Float64Array; private F: Float64Array[];   // wrapped (nr, nz + 2) per field
  private z0: number; private period: number; private nzw: number; private periodic: boolean;
  constructor(es: AxiElectrostatics, fields: Float64Array[]) {
    const g = es.g;
    this.rc = g.rc; this.z0 = g.zFaces[0]; this.period = g.zFaces[g.nz] - g.zFaces[0]; this.periodic = g.periodicZ;
    this.nf = fields.length;
    if (g.periodicZ) {
      this.nzw = g.nz + 2;
      this.zc = new Float64Array(this.nzw);
      this.zc[0] = g.zc[g.nz - 1] - this.period; this.zc.set(g.zc, 1); this.zc[this.nzw - 1] = g.zc[0] + this.period;
      this.F = fields.map(f => {
        const w = new Float64Array(g.nr * this.nzw);
        for (let i = 0; i < g.nr; i++) {
          w[i * this.nzw] = f[i * g.nz + g.nz - 1];
          for (let j = 0; j < g.nz; j++) w[i * this.nzw + j + 1] = f[i * g.nz + j];
          w[i * this.nzw + this.nzw - 1] = f[i * g.nz];
        }
        return w;
      });
    } else { this.nzw = g.nz; this.zc = g.zc; this.F = fields; }
  }
  sample(r: number, z: number, out: Float64Array): void {
    if (this.periodic) z = this.z0 + mod(z - this.z0, this.period);
    const rc = this.rc, zc = this.zc, nr = rc.length, nzw = this.nzw;
    const i = Math.min(Math.max(searchsorted(rc, r) - 1, 0), nr - 2);
    const j = Math.min(Math.max(searchsorted(zc, z) - 1, 0), nzw - 2);
    const tr = Math.min(Math.max((r - rc[i]) / (rc[i + 1] - rc[i]), 0), 1);
    const tz = Math.min(Math.max((z - zc[j]) / (zc[j + 1] - zc[j]), 0), 1);
    const a = i * nzw + j, b = (i + 1) * nzw + j;
    for (let k = 0; k < this.nf; k++) {
      const W = this.F[k];
      out[k] = (1 - tr) * (1 - tz) * W[a] + tr * (1 - tz) * W[b] + (1 - tr) * tz * W[a + 1] + tr * tz * W[b + 1];
    }
  }
}
export const mod = (x: number, p: number) => ((x % p) + p) % p;

export interface Parcels {
  r: Float64Array; q: Float64Array; a: Float64Array; w: Float64Array; cls: Int32Array;
}

/** Well-mixed inlet: uniform concentration, so number flux ~ u(r) r dr (Parcels.uniform_inlet). */
export function uniformInlet(radii: number[], numberFlows: number[], nPerClass: number, flow: PipeFlow, rng: Rng, q0?: number[]): Parcels {
  const R = flow.R, ng = 2001;
  const rg = Float64Array.from({ length: ng }, (_, k) => R * k / (ng - 1));
  const cdf = new Float64Array(ng);
  for (let k = 1; k < ng; k++) cdf[k] = cdf[k - 1] + flow.u(rg[k]) * rg[k] + flow.u(rg[k - 1]) * rg[k - 1];
  for (let k = 0; k < ng; k++) cdf[k] /= cdf[ng - 1];
  const n = radii.length * nPerClass;
  const P: Parcels = { r: new Float64Array(n), q: new Float64Array(n), a: new Float64Array(n), w: new Float64Array(n), cls: new Int32Array(n) };
  let t = 0;
  radii.forEach((a, k) => {
    for (let m = 0; m < nPerClass; m++, t++) {
      const u = rng.random();
      const idx = Math.min(Math.max(searchsorted(cdf, u), 1), ng - 1);
      const f = (u - cdf[idx - 1]) / Math.max(cdf[idx] - cdf[idx - 1], 1e-300);
      P.r[t] = (rg[idx - 1] + f * (rg[idx] - rg[idx - 1])) * 0.999;
      P.q[t] = q0 ? q0[k] : 0; P.a[t] = a; P.w[t] = numberFlows[k] / nPerClass; P.cls[t] = k;
    }
  });
  return P;
}

export interface PeriodResult {
  exiting: Parcels;
  wallNumber: Float64Array;       // per class, drops/s to the wall
  emitterNumber: Float64Array;    // per class, drops/s onto the emitters
  rhoParticles: Float64Array;     // per cell, C/m^3
  ionCapture: Float64Array;       // per cell, A/m^3 (signed like the ions)
  nSteps: number;
  stalled: number;
}

export interface TrackOptions {
  dtMax?: number; maxSteps?: number; cfl?: number; settle?: boolean;
  gasVelocity?: { ur: Float64Array; uz: Float64Array };
  seed?: number;                  // parcel k uses stream seed * 1000003 + k
}

/** Advance parcels through one periodic unit cell against a frozen corona (ehd_particles.track_period). */
export function trackPeriod(es: AxiElectrostatics, sol: Pick<CoronaSolution, "Er" | "Ez" | "rhoIon">, parcels: Parcels, flow: PipeFlow,
                            mobility: number, polarity: number, nClasses: number, o: TrackOptions = {}): PeriodResult {
  const g = es.g, nz = g.nz, nr = g.nr, s = polarity >= 0 ? 1 : -1;
  const z0 = g.zFaces[0], z1 = g.zFaces[nz], period = z1 - z0;
  const Emag = sol.Er.map((x, c) => Math.hypot(x, sol.Ez[c]));
  const nIon = sol.rhoIon.map(x => Math.abs(x) / E_CHARGE);
  const fields = [sol.Er, sol.Ez, Emag, nIon];
  if (o.gasVelocity) fields.push(o.gasVelocity.ur, o.gasVelocity.uz);
  const sampler = new FieldSampler(es, fields);
  const sdfs = es.conductors.map(c => c.sdf);
  const dtMax = o.dtMax ?? 0.25 * period / flow.Umax;
  const maxSteps = o.maxSteps ?? 20000, cfl = o.cfl ?? 0.4, settle = o.settle ?? true;
  const Rw = g.rFaces[nr];
  const n = parcels.r.length;
  const wall = new Float64Array(nClasses), emit = new Float64Array(nClasses);
  const rhoAcc = new Float64Array(g.n), ionAcc = new Float64Array(g.n);
  const ex = { r: [] as number[], q: [] as number[], a: [] as number[], w: [] as number[], cls: [] as number[] };
  const f = new Float64Array(fields.length);
  const Deff = (rr: number, zq: number) => {
    let d = flow.Dt(rr);
    if (sdfs.length) {
      let ye = Infinity;
      for (const sdf of sdfs) ye = Math.min(ye, Math.max(sdf(rr, zq), 0));
      d *= (1 - Math.exp(-ye * flow.uStar / NU_AIR / 26)) ** 2;
    }
    return d + 1e-12;
  };
  let maxStepsUsed = 0, stalled = 0;
  const seed = o.seed ?? 0;
  for (let k = 0; k < n; k++) {
    const rng = new Rng(seed * 1000003 + k);
    const a = parcels.a[k], w = parcels.w[k], cls = parcels.cls[k];
    let r = parcels.r[k], z = z0, q = parcels.q[k];
    const Zm = cunningham(a) / (6 * Math.PI * MU_AIR * a);
    const vSettle = settle ? (2 * RHO_WATER * G * a * a / (9 * MU_AIR)) * cunningham(a) : 0;
    let step = 0, fate = 0;   // 0 alive, 1 wall, 2 emitter, 3 exited
    for (; step < maxSteps; step++) {
      sampler.sample(r, z, f);
      const ur = o.gasVelocity ? f[4] : 0, uz = o.gasVelocity ? f[5] : flow.u(r);
      const vr = ur + Zm * q * f[0];
      const vz = uz + Zm * q * f[1] - vSettle;
      const zz = z0 + mod(z - z0, period);
      const hd = 1e-5;
      const D = Deff(r, zz);
      const rlo = Math.max(r - hd, 0);
      const dDdr = (Deff(r + hd, zz) - Deff(rlo, zz)) / (r + hd - rlo);
      const dDdz = sdfs.length ? (Deff(r, zz + hd) - Deff(r, zz - hd)) / (2 * hd) : 0;
      const ci = Math.min(Math.max(searchsorted(g.rFaces, r) - 1, 0), nr - 1);
      const cj = Math.min(Math.max(searchsorted(g.zFaces, zz) - 1, 0), nz - 1);
      const h = Math.min(g.dr[ci], g.dz[cj]);
      const speed = Math.hypot(vr, vz) + Math.sqrt(2 * D / dtMax);
      const dt = Math.min(dtMax, cfl * h / Math.max(speed, 1e-12));
      const qNew = fieldChargeStep(a, q, f[2], f[3], mobility, s, dt);
      const cell = ci * nz + cj;
      rhoAcc[cell] += w * 0.5 * (q + qNew) * dt;
      ionAcc[cell] += w * (qNew - q);
      const driftR = dDdr + D / Math.max(r, 1e-9);
      const sd = Math.sqrt(2 * D * dt);
      let rNew = r + (vr + driftR) * dt + sd * rng.normal();
      const zNew = z + (vz + dDdz) * dt + sd * rng.normal();
      rNew = Math.abs(rNew);
      q = qNew; r = rNew; z = zNew;
      if (rNew >= Rw) { fate = 1; break; }
      const zw = z0 + mod(zNew - z0, period);
      let hitE = false;
      for (const sdf of sdfs) if (sdf(rNew, zw) < 0) hitE = true;
      if (hitE) { fate = 2; break; }
      if (zNew >= z1) { fate = 3; break; }
      if (zNew < z0) z = z0;      // re-entering upstream folds back to the entrance plane
    }
    maxStepsUsed = Math.max(maxStepsUsed, step + 1);
    if (fate === 1) wall[cls] += w;
    else if (fate === 2) emit[cls] += w;
    else if (fate === 3) { ex.r.push(r); ex.q.push(q); ex.a.push(a); ex.w.push(w); ex.cls.push(cls); }
    else stalled++;
  }
  for (let c = 0; c < g.n; c++) { rhoAcc[c] /= g.volume[c]; ionAcc[c] /= g.volume[c]; }
  return {
    exiting: { r: Float64Array.from(ex.r), q: Float64Array.from(ex.q), a: Float64Array.from(ex.a), w: Float64Array.from(ex.w), cls: Int32Array.from(ex.cls) },
    wallNumber: wall, emitterNumber: emit, rhoParticles: rhoAcc, ionCapture: ionAcc, nSteps: maxStepsUsed, stalled,
  };
}

/** k_loss (1/s) for the corona from captured ion current density and the ion density it came from. */
export function ionLossRate(ionCapture: Float64Array, rhoIon: Float64Array, floor = 1e-12): Float64Array {
  return ionCapture.map((x, c) => (Math.abs(rhoIon[c]) > floor ? Math.abs(x) / Math.max(Math.abs(rhoIon[c]), floor) : 0));
}
