/** Turbulent pipe flow and the gas velocity around the emitters: ports of
 * stonelab.ehd_particles.PipeFlow and flow_around_emitters. */

import type { AxiElectrostatics } from "./electrostatics";
import { GridSolver } from "./linsolve";
import { SparseBuilder } from "./sparse";

export const MU_AIR = 1.81e-5;
export const RHO_AIR = 1.15;
export const NU_AIR = MU_AIR / RHO_AIR;
export const RHO_WATER = 998.0;
export const G = 9.81;
export const KAPPA = 0.41;
export const ION_MASS = 4.8e-26;

/** Developed turbulent pipe flow: 1/7-power mean profile, van Driest-damped eddy diffusivity. */
export class PipeFlow {
  readonly U: number; readonly R: number; readonly uStar: number; readonly Umax: number;
  constructor(U: number, R: number) {
    this.U = U; this.R = R;
    const re = U * 2 * R / NU_AIR;
    const f = re > 4000 ? 0.316 * re ** -0.25 : 64 / Math.max(re, 1);
    this.uStar = U * Math.sqrt(f / 8);
    this.Umax = U * 60 / 49;
  }
  u(r: number): number { return this.Umax * Math.min(Math.max(1 - r / this.R, 0), 1) ** (1 / 7); }
  Dt(r: number): number {
    const y = Math.min(Math.max(this.R - r, 0), this.R);
    const yplus = y * this.uStar / NU_AIR;
    return KAPPA * this.uStar * y * (1 - y / this.R) * (1 - Math.exp(-yplus / 26)) ** 2 + 1e-12;
  }
}

/** Pipe profile + a potential correction grad(chi) with no normal component
 * on the conductors (see ehd_particles.flow_around_emitters), capped at twice
 * the pipe centreline speed where potential flow is singular at an edge. */
export function flowAroundEmitters(es: AxiElectrostatics, flow: PipeFlow): { ur: Float64Array; uz: Float64Array } {
  const g = es.g, L = es.links, n = g.n, nz = g.nz;
  const m = L.p.length;
  const a = new Float64Array(m);
  for (let t = 0; t < m; t++) a[t] = L.axis[t] === 0
    ? 2 * Math.PI * es.dzInt[t] / Math.log(es.rq[t] / Math.max(es.rp[t], 1e-300))
    : L.area[t] / L.dist[t];
  const uzCell = new Float64Array(n);
  for (let i = 0; i < g.nr; i++) { const u = flow.u(g.rc[i]); for (let j = 0; j < nz; j++) uzCell[i * nz + j] = u; }
  const dchi = new Float64Array(L.cp.length);
  for (let t = 0; t < L.cp.length; t++) dchi[t] = L.caxis[t] === 1 ? -L.cdir[t] * uzCell[L.cp[t]] : 0;
  const b = new Float64Array(n);
  for (let t = 0; t < L.cp.length; t++) b[L.cp[t]] += -dchi[t] * L.carea[t];
  const diag = new Float64Array(n);
  for (let t = 0; t < m; t++) { diag[L.p[t]] += a[t]; diag[L.q[t]] += a[t]; }
  let pin = -1;
  for (let c = 0; c < n; c++) if (!es.solid[c]) { pin = c; break; }
  const B = new SparseBuilder(n, n + 2 * m);
  for (let c = 0; c < n; c++) B.add(c, c, es.solid[c] || c === pin ? 1 : -diag[c]);
  for (let t = 0; t < m; t++) {
    if (L.p[t] !== pin) B.add(L.p[t], L.q[t], a[t]);
    if (L.q[t] !== pin) B.add(L.q[t], L.p[t], a[t]);
  }
  b[pin] = 0;
  for (let c = 0; c < n; c++) if (es.solid[c]) b[c] = 0;
  const lay = g.cellLayout();
  const chi = new GridSolver({ ...lay, ni: g.nr, nj: nz, periodicJ: g.periodicZ }).solve(B.toCSC(), b);
  const dface = new Float64Array(m);
  for (let t = 0; t < m; t++) {
    const c = L.axis[t] === 0 ? 1 / (Math.max(es.rf[t], 1e-300) * Math.log(es.rq[t] / Math.max(es.rp[t], 1e-300))) : 1 / L.dist[t];
    dface[t] = c * (chi[L.q[t]] - chi[L.p[t]]);
  }
  const out: Float64Array[] = [];
  for (const ax of [0, 1]) {
    const s = new Float64Array(n), cnt = new Float64Array(n);
    for (let t = 0; t < m; t++) if (L.axis[t] === ax) { s[L.p[t]] += dface[t]; cnt[L.p[t]] += 1; }
    for (let t = 0; t < m; t++) if (L.axis[t] === ax) { s[L.q[t]] += dface[t]; cnt[L.q[t]] += 1; }
    for (let t = 0; t < L.cp.length; t++) if (L.caxis[t] === ax) { s[L.cp[t]] += dchi[t] * L.cdir[t]; cnt[L.cp[t]] += 1; }
    out.push(s.map((v, c) => v / Math.max(cnt[c], 1)));
  }
  const ur = out[0], uz = out[1].map((v, c) => uzCell[c] + v);
  const cap = 2 * flow.Umax;
  for (let c = 0; c < n; c++) {
    const sp = Math.hypot(ur[c], uz[c]);
    if (sp > cap) { const f = cap / Math.max(sp, 1e-300); ur[c] *= f; uz[c] *= f; }
    if (es.solid[c]) { ur[c] = 0; uz[c] = 0; }
  }
  return { ur, uz };
}
