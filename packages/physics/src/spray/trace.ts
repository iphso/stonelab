/** The Lagrangian spray trace of SprayCFD (spray_cfd.SprayCFD.trace and
 * _spawn), stepped parcel by parcel: each parcel only reads the frozen gas
 * fields, so this is the same computation as Python's lockstep arrays, with a
 * per-parcel random stream (the same seed every outer iteration: common random
 * numbers, so the coupled fixed point is deterministic). */

import { Rng, searchsorted } from "../ehd/particles";
import type { SprayCFD, Transfer } from "./cfd";
import { gradient } from "./cfd";
import {
  conductionLag, CP_L, CP_V, CSANADY_BETA, dpSatDT, dropRates, EPS0, filmAs, K_G, kLiquid, L0, latent, MU_G, P_ATM, pSat, R_V,
  rayleighCharge, RHO_L, rhoDry, SC_T, transferNumbers, vaporDiffusivity, wetBulb,
} from "./thermo";

/** Spray fates in the order of the parcel state codes 1..5 (spray_cfd.FATES, wck.spray's TOP..EVAPORATED). */
export const FATES = ["top", "bottom", "wall", "hover", "evaporated"] as const;
export const N_FATES = FATES.length;

export interface TraceResult {
  acc: {
    Sw: Float64Array; Aw: Float64Array; Sh: Float64Array; Bh: Float64Array; Fz: Float64Array; Fr: Float64Array; Cz: Float64Array; Cr: Float64Array;
    rhoq: Float64Array; liq: Float64Array; Au: Float64Array; Bu: Float64Array; Cap: Float64Array; CapT: Float64Array; inj: Float64Array; injT: Float64Array; out: Float64Array;
  };
  phi: Transfer;
  /** per class (nCls, nr, nz), per volume; vF (N_FATES, nCls, nr, nz): v by the fate of the collecting parcel */
  coll: { n: Float64Array; v: Float64Array; q2: Float64Array; vF: Float64Array };
  depM: Float64Array; depE: Float64Array;
  fates: Record<string, number>;
  topByCls: Float64Array;
  hand: { r: Float64Array; a: Float64Array; q: Float64Array; T: Float64Array; vr: Float64Array; vz: Float64Array; wt: Float64Array; cls: Int32Array } | null;
  /** per parcel: its fate, 1..5 in FATES order (still in flight after maxSteps: hover) */
  state: Int32Array;
  paths?: Float32Array[];
}

export interface SprayParcels {
  x: Float64Array; y: Float64Array; z: Float64Array; vx: Float64Array; vy: Float64Array; vz: Float64Array;
  a: Float64Array; T: Float64Array; q: Float64Array; wt: Float64Array; cls: Int32Array; m0: Float64Array;
}

/** Spray parcels at their nozzles (SprayCFD._spawn). */
export function spawn(cfd: SprayCFD, rng: Rng): SprayParcels | null {
  const P = { x: [] as number[], y: [] as number[], z: [] as number[], vx: [] as number[], vy: [] as number[], vz: [] as number[], a: [] as number[], T: [] as number[], q: [] as number[], wt: [] as number[], cls: [] as number[], m0: [] as number[] };
  cfd.inj.forEach((j, ji) => {
    if (j.flowKgS <= 0) return;
    cfd.sprayD0[ji].forEach((d, b) => {
      const n = cfd.cfg.nPerBin, a = d / 2, m0 = RHO_L * 4 / 3 * Math.PI * a ** 3;
      const al = (j.axisAngleDeg ?? 0) * Math.PI / 180, cone = (j.coneHalfAngleDeg ?? 30) * Math.PI / 180, v0 = j.v0 ?? 10;
      const q = (j.polarity ?? 1) * (j.qFracRayleigh ?? 0) * rayleighCharge(a, j.T_C);
      for (let k = 0; k < n; k++) {
        const ct = 1 - rng.random() * (1 - Math.cos(cone)), st = Math.sqrt(1 - ct * ct), ph = 2 * Math.PI * rng.random();
        const lx = st * Math.cos(ph), ly = st * Math.sin(ph), lz = -ct;
        // rot = [[cos, 0, -sin], [0, 1, 0], [sin, 0, cos]] about y
        P.x.push(j.rRing ?? 0); P.y.push(0); P.z.push(j.z);
        P.vx.push(v0 * (Math.cos(al) * lx - Math.sin(al) * lz)); P.vy.push(v0 * ly); P.vz.push(v0 * (Math.sin(al) * lx + Math.cos(al) * lz));
        P.a.push(a); P.T.push(j.T_C); P.q.push(q); P.wt.push((j.flowKgS / cfd.ns) / m0 / n); P.cls.push(ji * cfd.ns + b); P.m0.push(m0);
      }
    });
  });
  if (!P.x.length) return null;
  const f = (v: number[]) => Float64Array.from(v);
  return { x: f(P.x), y: f(P.y), z: f(P.z), vx: f(P.vx), vy: f(P.vy), vz: f(P.vz), a: f(P.a), T: f(P.T), q: f(P.q), wt: f(P.wt), cls: Int32Array.from(P.cls), m0: f(P.m0) };
}

/** Frozen gas fields the trace samples (cell-centred, (nr, nz)). */
export function traceFields(cfd: SprayCFD) {
  const { nr, nz } = cfd;
  const { uc, vc } = cfd.cellVelocity();
  const rd = cfd.T.map((t, k) => rhoDry(t, cfd.w[k]));
  const Dt = cfd.nut.map(n => n / SC_T);
  const dDdr = gradient(Dt, nr, nz, cfd.rc, 0), dDdz = gradient(Dt, nr, nz, cfd.zc, 1);
  const dudr = gradient(uc, nr, nz, cfd.rc, 0);
  const urms = cfd.nut.map((n, k) => Math.max(Math.sqrt(n * Math.abs(dudr[k])), 0.7 * cfd.uStar0));
  return { uc, vc, T: cfd.T.slice(), w: cfd.w.slice(), rd, Dt, dDdr, dDdz, urms };
}

/** Fate tag per parcel (0..4, FATES) from the previous trace of the same parcels, or null (SprayCFD._fate_tag). */
export function fateTag(cfd: SprayCFD, n: number): Int32Array | null {
  const st = cfd.lastState;
  if (!cfd.cfg.mistScavengeFate || !st || st.length !== n) return null;
  return st.map(s => Math.min(Math.max((s > 0 ? s : 4) - 1, 0), N_FATES - 1));
}

/** The trace's cell-to-cell capacity transfers, or with cfg.adjacentTransfers each jump of more than one cell
 * split into a chain of one-cell moves along the straight line (SprayCFD._transfers). */
export function transfers(cfd: SprayCFD, f: number[], t: number[], v: number[]): { f: number[]; t: number[]; v: number[] } {
  if (!cfd.cfg.adjacentTransfers || !f.length) return { f, t, v };
  const nz = cfd.nz;
  const F: number[] = [], T: number[] = [], V: number[] = [], Ff: number[] = [], Tf: number[] = [], Vf: number[] = [];
  // numpy rint: round half to even
  const rint = (x: number) => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r; };
  for (let k = 0; k < f.length; k++) {
    const i0 = Math.floor(f[k] / nz), j0 = f[k] % nz, i1 = Math.floor(t[k] / nz), j1 = t[k] % nz;
    const K = Math.max(Math.abs(i1 - i0), Math.abs(j1 - j0));
    if (K <= 1) { F.push(f[k]); T.push(t[k]); V.push(v[k]); continue; }
    const di = i1 - i0, dj = j1 - j0;
    const pt = (q: number) => (i0 + rint(di * q / K)) * nz + (j0 + rint(dj * q / K));
    for (let s = 0; s < K; s++) { Ff.push(pt(s)); Tf.push(pt(s + 1)); Vf.push(v[k]); }
  }
  return { f: F.concat(Ff), t: T.concat(Tf), v: V.concat(Vf) };
}

export function trace(cfd: SprayCFD, seed: number, ErFace: Float64Array, record = 0): TraceResult {
  const { nr, nz, R, cfg: c, rf, zf, drc: hr, dzc } = cfd;
  const ncell = nr * nz;
  const P = spawn(cfd, new Rng(seed * 2654435761 + 17));
  const nCls = cfd.inj.length * cfd.ns;
  const z = () => new Float64Array(ncell);
  const acc = { Sw: z(), Aw: z(), Sh: z(), Bh: z(), Fz: z(), Fr: z(), Cz: z(), Cr: z(), rhoq: z(), liq: z(), Au: z(), Bu: z(), Cap: z(), CapT: z(), inj: z(), injT: z(), out: z() };
  const depM = new Float64Array(nz), depE = new Float64Array(nz);
  const fates: Record<string, number> = { top: 0, bottom: 0, wall: 0, hover: 0, evaporated: 0, top_E: 0, bottom_E: 0, hover_E: 0, evaporated_E: 0 };
  const topByCls = new Float64Array(nCls);
  fates.spray_in = cfd.inj.reduce((s, j) => s + j.flowKgS, 0);
  fates.spray_in_E = cfd.inj.reduce((s, j) => s + j.flowKgS * CP_L * j.T_C, 0);
  const trR: number[] = [], trC: number[] = [], trV: number[] = [];
  if (!P) {
    fates.steps = 0;
    const zc = () => new Float64Array(nCls * ncell);
    return { acc, phi: { n: ncell, rowPtr: new Int32Array(ncell + 1), col: new Int32Array(0), val: new Float64Array(0) },
      coll: { n: zc(), v: zc(), q2: zc(), vF: new Float64Array(N_FATES * nCls * ncell) }, depM, depE, fates, topByCls, hand: null, state: new Int32Array(0) };
  }
  const F = traceFields(cfd);
  const n = P.x.length;
  // fate tagging (cfg.mistScavengeFate): each parcel's collection class is offset by the fate it met in the previous
  // trace (same seed, same parcels), so the collection fields come out per fate; folded back below
  const tag = fateTag(cfd, n), nt = tag ? N_FATES : 1;
  const coll = { n: new Float64Array(nt * nCls * ncell), v: new Float64Array(nt * nCls * ncell), q2: new Float64Array(nt * nCls * ncell) };
  const state = new Int32Array(n);
  const cross = { r: [] as number[], a: [] as number[], q: [] as number[], T: [] as number[], vr: [] as number[], vz: [] as number[], wt: [] as number[], cls: [] as number[] };
  const cellOf = (r: number, zz: number) => Math.min(Math.max(searchsorted(rf, r) - 1, 0), nr - 1) * nz + Math.min(Math.max(searchsorted(zf, zz) - 1, 0), nz - 1);
  const radV = (x: number, y: number, vx: number, vy: number) => { const r = Math.hypot(x, y); return r > 0 ? (x * vx + y * vy) / r : 0; };
  const [gx, gy, gz] = cfd.gravity;
  const asDrop = c.dropModel === "as_conduction";
  const paths: Float32Array[] = [];
  const recEvery = record ? Math.max(1, Math.floor(n / record)) : 0;
  let maxSteps = 0;
  for (let k = 0; k < n; k++) {
    const rng = new Rng(seed * 1000003 + k);
    let x = P.x[k], y = P.y[k], zz = P.z[k], vx = P.vx[k], vy = P.vy[k], vz = P.vz[k];
    let a = P.a[k], Td = P.T[k], q = P.q[k];
    const wt = P.wt[k], cls = P.cls[k], m0 = P.m0[k], clsC = tag ? tag[k] * nCls + cls : cls;
    const c0 = cellOf(Math.hypot(x, y), zz);
    acc.inj[c0] += wt * m0 * CP_L; acc.injT[c0] += wt * m0 * CP_L * Td;
    let m = RHO_L * 4 / 3 * Math.PI * a ** 3, t = 0, TeqPrev = Td - 1, cellPrev = -1, tIn = 0;
    let cr = [Math.hypot(x, y), a, q, Td, radV(x, y, vx, vy), vz];
    const path: number[] | null = recEvery && k % recEvery === 0 ? [x, y, zz] : null;
    let steps = 0, fate = 0;
    for (; steps < c.maxSteps; steps++) {
      const r = Math.hypot(x, y);
      const ir = Math.min(Math.max(searchsorted(rf, r) - 1, 0), nr - 1), iz = Math.min(Math.max(searchsorted(zf, zz) - 1, 0), nz - 1);
      const cell = ir * nz + iz;
      const Tg = F.T[cell], wg = F.w[cell], rg = F.rd[cell], rhoG = rg * (1 + wg);
      const ugz = F.uc[cell], ugr = F.vc[cell];
      const cx = r > 1e-12 ? x / Math.max(r, 1e-12) : 1, cy = r > 1e-12 ? y / Math.max(r, 1e-12) : 0;
      const rx = vx - ugr * cx, ry = vy - ugr * cy, rz = vz - ugz;
      const vrel = Math.sqrt(rx * rx + ry * ry + rz * rz);
      const re = rhoG * vrel * 2 * a / MU_G;
      const tau = RHO_L * (2 * a) ** 2 / (18 * MU_G * (1 + 0.15 * re ** 0.687));
      // _Er_at
      const jr = Math.min(Math.max(searchsorted(rf, r) - 1, 0), nr - 1);
      const fr = Math.min(Math.max((r - rf[jr]) / Math.max(rf[jr + 1] - rf[jr], 1e-12), 0), 1);
      const Er = ErFace[jr * nz + iz] * (1 - fr) + ErFace[(jr + 1) * nz + iz] * fr;
      const gap = Math.max(R - r, a);
      const ar = (q * Er + q * q / (16 * Math.PI * EPS0 * gap * gap)) / m;
      const Dg = F.Dt[cell] / Math.sqrt(1 + (CSANADY_BETA * vrel / F.urms[cell]) ** 2);
      const vmag = Math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-6;
      const hLoc = Math.min(dzc[iz], Math.max(hr[ir], 1e-3));
      let dt = Math.min(c.dtMax, c.cfl * hLoc / vmag);
      dt = Math.min(dt, 0.25 * Math.max(hr[ir], 2e-4) ** 2 / Math.max(2 * Dg, 1e-12));
      let [nu, sh] = transferNumbers(a, vrel, rhoG);
      let chi = 1;
      if (asDrop) [nu, sh, chi] = filmAs(a, q, vrel, rhoG, Td, wg, nu, sh);
      const Teq = wetBulb(a, q, Tg, wg, nu, sh, 2, TeqPrev);
      TeqPrev = Teq;
      const dpdT = dpSatDT(Td) / (R_V * (Td + 273.15));
      const Dv = vaporDiffusivity(Tg);
      const Gd = 2 * Math.PI * a * (nu * K_G + latent(Td) * sh * Dv * dpdT);
      let tauT = Math.max(m * CP_L / Gd, 1e-9);
      // finite conductivity: the mean temperature lags by (1 + lag), the surface sits between it and the wet bulb
      const lag = asDrop ? conductionLag(Gd / (4 * Math.PI * a * chi * kLiquid(Td))) : 0;
      tauT *= 1 + lag;
      const surf = (Tav: number) => (asDrop ? (Tav + lag * Teq) / (1 + lag) : Tav);
      let eT = Math.exp(-dt / tauT);
      let Tavg = Teq + (Td - Teq) * tauT / dt * (1 - eT);
      let Ts = surf(Tavg);
      let [md, qc] = dropRates(a, q, Ts, Tg, wg, nu, sh);
      if (md < 0 && -md * dt > 0.2 * m) {
        dt = 0.2 * m / Math.max(-md, 1e-300);
        eT = Math.exp(-dt / tauT);
        Tavg = Teq + (Td - Teq) * tauT / dt * (1 - eT);
        Ts = surf(Tavg);
        [md, qc] = dropRates(a, q, Ts, Tg, wg, nu, sh);
      }
      // vapor enthalpy at the gas temperature (Ranz) or at the surface where it condenses (A-S)
      const Tx = asDrop ? Ts : md > 0 ? Tg : Tavg;
      const mNew = Math.max(m + md * dt, 1e-30);
      let dH = (qc + md * (L0 + CP_V * Tx)) * dt;
      let Tnew = (m * CP_L * Td + dH) / (mNew * CP_L);
      // a step many tau_T long amplifies the wet bulb's error by dt / tau_T in the flux-based update: outside
      // [start, wet bulb or gas] take the exponential endpoint and the enthalpy that puts the drop there
      const loT = Math.min(Td, Teq, Tg), hiT = Math.max(Td, Teq, Tg);
      if (Tnew < loT || Tnew > hiT) {
        Tnew = Teq + (Td - Teq) * eT;
        dH = mNew * CP_L * Tnew - m * CP_L * Td;
      }
      const wdt = wt * dt;
      const gv = 2 * Math.PI * a * sh * Dv * rg / (1 + lag), gh = 2 * Math.PI * a * nu * K_G / (1 + lag);
      const beta = latent(Tavg) * dpSatDT(Tavg) / (R_V * (Tavg + 273.15)) / rg * gv / gh;
      acc.Sw[cell] += -wt * md * dt;
      acc.Sh[cell] += -wt * dH;
      const newc = cell !== cellPrev;
      const tin = newc ? 0 : tIn;
      const pas = Math.exp(-tin / tauT) - Math.exp(-(tin + dt) / tauT);
      const cap = wt * m * CP_L * pas;
      const wsT = dpSatDT(Tavg) * 0.622 * P_ATM / (P_ATM - pSat(Tavg)) ** 2;
      acc.Aw[cell] += Math.min(wdt * gv / (1 + beta), cap / (latent(Tavg) * wsT));
      acc.Bh[cell] += Math.min(wdt * gh * beta / (1 + beta), cap);
      acc.rhoq[cell] += wdt * q; acc.liq[cell] += wdt * m; acc.Au[cell] += wdt * gv; acc.Bu[cell] += wdt * gh;
      acc.Cap[cell] += wdt * m * CP_L; acc.CapT[cell] += wdt * m * CP_L * Tavg;
      const fi = clsC * ncell + cell;
      coll.n[fi] += wdt; coll.v[fi] += wdt * vrel; coll.q2[fi] += wdt * q * q;
      // motion: exponential relaxation to the gas velocity + tau * body acceleration (gravity (gx, gy, gz))
      const e = Math.exp(-dt / tau), g1 = tau * (1 - e);
      const vex = ugr * cx + (ar * cx + gx) * tau, vey = ugr * cy + (ar * cy + gy) * tau, vez = ugz + gz * tau;
      const dxx = vex * dt + (vx - vex) * g1, dyy = vey * dt + (vy - vey) * g1, dzz = vez * dt + (vz - vez) * g1;
      const vnx = vex + (vx - vex) * e, vny = vey + (vy - vey) * e, vnz = vez + (vz - vez) * e;
      const Iz = -wt * m * ((vnz - vz) - gz * dt);
      const Ix = -wt * m * ((vnx - vx) - (ar * cx + gx) * dt);
      const Iy = -wt * m * ((vny - vy) - (ar * cy + gy) * dt);
      acc.Fz[cell] += Iz; acc.Fr[cell] += Ix * cx + Iy * cy;
      const Cd = wt * m * (Math.exp(-tin / tau) - Math.exp(-(tin + dt) / tau));
      cellPrev = cell; tIn = tin + dt;
      acc.Cz[cell] += Cd; acc.Cr[cell] += Cd;
      // turbulent dispersion with the Ito drift grad D
      const sdev = Math.sqrt(2 * Dg * dt), ddr = F.dDdr[cell] * dt;
      const xn = x + dxx + ddr * cx + sdev * rng.normal();
      const yn = y + dyy + ddr * cy + sdev * rng.normal();
      const zn = zz + dzz + F.dDdz[cell] * dt + sdev * rng.normal();
      const zi = zz;
      x = xn; y = yn; zz = zn; vx = vnx; vy = vny; vz = vnz;
      if (path) path.push(x, y, zz);
      a = Math.cbrt(mNew / (RHO_L * 4 / 3 * Math.PI)); m = mNew; Td = Tnew;
      q = Math.sign(q) * Math.min(Math.abs(q), rayleighCharge(a, Tnew));
      t += dt;
      if (zi < cfd.Ls && zn >= cfd.Ls) cr = [Math.hypot(xn, yn), a, q, Td, radV(xn, yn, vx, vy), vz];
      const rn = Math.hypot(xn, yn);
      const hit = rn >= R, top = zn >= cfd.L && !hit, bot = zn < 0 && !hit;
      const evap = mNew < 1e-6 * m0 && !hit && !top && !bot;
      const hov = t > c.tMax && !hit && !top && !bot && !evap;
      const capf = wt * mNew * CP_L;
      if (hit) {
        const izh = Math.min(Math.max(searchsorted(zf, Math.min(Math.max(zn, 0), cfd.L)) - 1, 0), nz - 1);
        depM[izh] += wt * m; depE[izh] += wt * m * CP_L * Td; fates.wall += wt * m;
        fate = 3;
      } else {
        const key = top ? "top" : bot ? "bottom" : hov ? "hover" : evap ? "evaporated" : null;
        if (key) {
          fate = FATES.indexOf(key) + 1;
          fates[key] += wt * m; fates[key + "_E"] += wt * m * CP_L * Td;
          if (key === "top") {
            topByCls[cls] += wt * m;
            cross.r.push(cr[0]); cross.a.push(cr[1]); cross.q.push(cr[2]); cross.T.push(cr[3]); cross.vr.push(cr[4]); cross.vz.push(cr[5]);
            cross.wt.push(wt); cross.cls.push(cls);
          }
        }
      }
      if (fate) { acc.out[cell] += capf; steps++; break; }
      const cn = cellOf(rn, zn);
      if (cn !== cell) { trR.push(cell); trC.push(cn); trV.push(capf); }
    }
    if (!fate) {
      fates.hover += wt * m; fates.hover_E += wt * m * CP_L * Td;
      acc.out[cellOf(Math.hypot(x, y), zz)] += wt * m * CP_L;
      fate = 4;
    }
    state[k] = fate;
    maxSteps = Math.max(maxSteps, steps);
    if (path) paths.push(Float32Array.from(path));
  }
  fates.steps = maxSteps;
  // phi: capacity flux cell -> cell, duplicates summed (coo -> csr)
  const tr = transfers(cfd, trR, trC, trV);
  const counts = new Int32Array(ncell + 1);
  for (const r of tr.f) counts[r + 1]++;
  for (let i = 0; i < ncell; i++) counts[i + 1] += counts[i];
  const at = counts.slice(0, ncell), cols = new Int32Array(tr.f.length), vals = new Float64Array(tr.f.length);
  for (let t = 0; t < tr.f.length; t++) { const p = at[tr.f[t]]++; cols[p] = tr.t[t]; vals[p] = tr.v[t]; }
  const rowPtr = new Int32Array(ncell + 1), oc: number[] = [], ov: number[] = [];
  const mp = new Map<number, number>();
  for (let i = 0; i < ncell; i++) {
    mp.clear();
    for (let p = counts[i]; p < counts[i + 1]; p++) mp.set(cols[p], (mp.get(cols[p]) ?? 0) + vals[p]);
    for (const [cc, vv] of [...mp.entries()].sort((u, v) => u[0] - v[0])) { oc.push(cc); ov.push(vv); }
    rowPtr[i + 1] = oc.length;
  }
  for (let k = 0; k < ncell; k++) acc.rhoq[k] /= cfd.vol[k];
  for (let cl = 0; cl < nt * nCls; cl++) for (let k = 0; k < ncell; k++) { const t = cl * ncell + k; coll.n[t] /= cfd.vol[k]; coll.v[t] /= cfd.vol[k]; coll.q2[t] /= cfd.vol[k]; }
  return {
    acc, phi: { n: ncell, rowPtr, col: Int32Array.from(oc), val: Float64Array.from(ov) }, coll: foldFates(coll, nt, nCls, ncell, fates), depM, depE, fates, topByCls,
    hand: {
      r: Float64Array.from(cross.r), a: Float64Array.from(cross.a), q: Float64Array.from(cross.q), T: Float64Array.from(cross.T),
      vr: Float64Array.from(cross.vr), vz: Float64Array.from(cross.vz), wt: Float64Array.from(cross.wt), cls: Int32Array.from(cross.cls),
    },
    state,
    paths: record ? paths : undefined,
  };
}

/** Tagged collection fields (nt, nCls, ncell) -> per class, plus vF (N_FATES, nCls, ncell): the speed-weighted collector
 * residence by the collector's fate. Untagged (first trace): every cell split by the trace's fate fractions
 * (SprayCFD._fold_fates). */
export function foldFates(coll: { n: Float64Array; v: Float64Array; q2: Float64Array }, nt: number, nCls: number, ncell: number,
                          fates: Record<string, number>): TraceResult["coll"] {
  const m = nCls * ncell;
  const sum = (a: Float64Array) => { const o = new Float64Array(m); for (let t = 0; t < nt; t++) for (let i = 0; i < m; i++) o[i] += a[t * m + i]; return o; };
  const out = { n: sum(coll.n), v: sum(coll.v), q2: sum(coll.q2), vF: new Float64Array(N_FATES * m) };
  if (nt === N_FATES) out.vF.set(coll.v);
  else {
    const fm = FATES.map(f => Math.max(fates[f] ?? 0, 0));
    const tot = fm.reduce((s, x) => s + x, 0);
    for (let f = 0; f < N_FATES; f++) {
      const w = tot > 0 ? fm[f] / tot : f === 3 ? 1 : 0;
      for (let i = 0; i < m; i++) out.vF[f * m + i] = w * out.v[i];
    }
  }
  return out;
}
