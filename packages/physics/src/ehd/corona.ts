/** Unipolar ion transport + Kaptsov-closed corona: a line-for-line port of
 * stonelab.ehd's _ion_matrix, _solve_corona_level, _CoronaSystem,
 * _newton_corona and solve_corona (src/stonelab/ehd.py, where every piece is
 * justified by a measurement). The one numerical difference: Newton systems
 * are solved by GridSolver, which reuses the last factorization as a GMRES
 * preconditioner (to a 1e-12 relative residual) instead of refactoring every
 * step, so the Newton iterates are the same to that tolerance. */

import { AxiElectrostatics, E_CHARGE, K_BOLTZMANN } from "./electrostatics";
import { GridSolver, type SolveStats } from "./linsolve";
import { type CSC, matVec, SparseBuilder } from "./sparse";

export interface CoronaSolution {
  phi: Float64Array;
  rhoIon: Float64Array;          // signed, C/m^3
  Er: Float64Array; Ez: Float64Array;
  currentEmitted: number; currentWall: number; currentEnds: number; currentToParticles: number;
  surfaceFieldRatio: Float64Array;
  iterations: number;
  converged: boolean;
  inj: Float64Array | null;      // last injection on every cut link (warm starts)
  newtonMerit: number[];
}

export interface CoronaOptions {
  rhoParticles?: Float64Array;   // signed C/m^3 per cell
  kLoss?: Float64Array | number; // 1/s per cell
  gasVelocity?: { ur: Float64Array; uz: Float64Array };
  Dion?: number;
  maxIter?: number; tol?: number; relax?: number;
  initial?: CoronaSolution | null;
  method?: "newton" | "picard";
  picardWarmup?: number;
  maxLevels?: number;
  verbose?: boolean;
}

/** Solvers kept per electrostatics object: the Picard ion system (one unknown
 * per cell) and the Newton system (phi, rho per cell + injections). */
const solvers = new WeakMap<AxiElectrostatics, { ion: GridSolver; newton: Map<number, GridSolver> }>();   // newton: by active-set size
function solversFor(es: AxiElectrostatics) {
  let s = solvers.get(es);
  if (!s) {
    const lay = es.g.cellLayout();
    s = { ion: new GridSolver({ ...lay, ni: es.g.nr, nj: es.g.nz, periodicJ: es.g.periodicZ }), newton: new Map() };
    solvers.set(es, s);
  }
  return s;
}
export function solveStats(es: AxiElectrostatics) {
  const s = solversFor(es);
  let newton: SolveStats | null = null;
  for (const g of s.newton.values()) {
    newton ??= { factorizations: 0, reuses: 0, gmresIters: 0, fallbacks: 0, analyses: 0 };
    for (const k of Object.keys(newton) as (keyof SolveStats)[]) newton[k] += g.stats[k];
  }
  return { ion: { ...s.ion.stats }, newton };
}

const kAt = (k: Float64Array | number, c: number) => (typeof k === "number" ? k : k[c]);

/** Steady upwind FV for div(rho w) + k rho = 0 plus diffusion (ehd._ion_matrix). */
function ionMatrix(es: AxiElectrostatics, wInt: Float64Array, wCut: Float64Array, wWall: Float64Array, injCut: Float64Array,
                   kLoss: Float64Array | number, Dion: number): { M: CSC; b: Float64Array } {
  const g = es.g, L = es.links, n = g.n;
  const B = new SparseBuilder(n, n + 6 * L.p.length, true);
  const b = new Float64Array(n);
  for (let t = 0; t < L.p.length; t++) {
    const F = wInt[t] * L.area[t], pos = Math.max(F, 0), neg = Math.min(F, 0), p = L.p[t], q = L.q[t];
    B.add(p, p, pos); B.add(p, q, neg); B.add(q, p, -pos); B.add(q, q, -neg);
  }
  if (Dion > 0) for (let t = 0; t < L.p.length; t++) {
    const dif = Dion * L.area[t] / L.dist[t], p = L.p[t], q = L.q[t];
    B.add(p, p, dif); B.add(p, q, -dif); B.add(q, q, dif); B.add(q, p, -dif);
  }
  for (let t = 0; t < L.cp.length; t++) {
    const Fc = wCut[t] * L.carea[t];
    if (Fc > 0) b[L.cp[t]] += Fc * injCut[t];
    else B.add(L.cp[t], L.cp[t], -Fc);
  }
  for (let t = 0; t < L.wp.length; t++) B.add(L.wp[t], L.wp[t], Math.max(wWall[t] * L.warea[t], 0));
  for (let c = 0; c < n; c++) B.add(c, c, es.solid[c] ? 1 : kAt(kLoss, c) * g.volume[c] + 1e-30 * g.volume[c]);
  for (let c = 0; c < n; c++) if (es.solid[c]) b[c] = 0;
  return { M: B.toCSC(), b };
}

function faceGasVelocity(es: AxiElectrostatics, gv?: { ur: Float64Array; uz: Float64Array }) {
  const L = es.links;
  const uInt = new Float64Array(L.p.length), uWall = new Float64Array(L.wp.length);
  if (gv) {
    for (let t = 0; t < L.p.length; t++) uInt[t] = L.axis[t] === 0 ? 0.5 * (gv.ur[L.p[t]] + gv.ur[L.q[t]]) : 0.5 * (gv.uz[L.p[t]] + gv.uz[L.q[t]]);
    for (let t = 0; t < L.wp.length; t++) uWall[t] = gv.ur[L.wp[t]];
  }
  return { uInt, uWall };
}

function sumCurrents(es: AxiElectrostatics, wCut: Float64Array, wWall: Float64Array, inj: Float64Array, rho: Float64Array, kLoss: Float64Array | number) {
  const L = es.links, g = es.g;
  let Ie = 0, Iw = 0, Ik = 0;
  for (let t = 0; t < L.cp.length; t++) if (wCut[t] > 0) Ie += wCut[t] * L.carea[t] * inj[t];
  for (let t = 0; t < L.wp.length; t++) Iw += Math.max(wWall[t], 0) * L.warea[t] * rho[L.wp[t]];
  for (let c = 0; c < g.n; c++) Ik += kAt(kLoss, c) * g.volume[c] * rho[c];
  return { Ie, Iw, Ik };
}

async function solveCoronaLevel(es: AxiElectrostatics, mobility: number, polarity: number, o: CoronaOptions): Promise<CoronaSolution> {
  const g = es.g, L = es.links, n = g.n, nc = L.cp.length;
  const s = polarity >= 0 ? 1 : -1;
  const rhoP = o.rhoParticles ?? new Float64Array(n);
  const kLoss = o.kLoss ?? 0, Dion = o.Dion ?? 0;
  const maxIter = o.maxIter ?? 400, tol = o.tol ?? 1e-3, relax = o.relax ?? 1;
  const method = o.method ?? "newton", picardWarmup = o.picardWarmup ?? 15;
  const Eon = new Float64Array(nc), emitting = new Uint8Array(nc);
  for (let t = 0; t < nc; t++) { const c = es.conductors[L.ccond[t]]; Eon[t] = c.onsetField; emitting[t] = c.emits ? 1 : 0; }
  const phi0 = es.solve(rhoP);
  const E0 = es.linkFields(phi0).Ecut;
  const emit = new Uint8Array(nc);
  for (let t = 0; t < nc; t++) emit[t] = emitting[t] && s * E0[t] > Eon[t] ? 1 : 0;
  let inj: Float64Array, rho: Float64Array;
  if (o.initial && o.initial.inj) {
    inj = o.initial.inj.slice();
    rho = o.initial.rhoIon.map(Math.abs);
  } else {
    inj = new Float64Array(nc); for (let t = 0; t < nc; t++) inj[t] = emit[t] ? 1e-6 : 0;
    rho = new Float64Array(n);
  }
  const { uInt, uWall } = faceGasVelocity(es, o.gasVelocity);
  const vel = (phi: Float64Array) => {
    const { Eint, Ecut, Ewall } = es.linkFields(phi);
    const wInt = Eint.map((E, t) => s * mobility * E + uInt[t]);
    const wCut = Ecut.map(E => s * mobility * E);
    const wWall = Ewall.map((E, t) => s * mobility * E + uWall[t]);
    return { Ecut, wInt, wCut, wWall };
  };
  const srho = (r: Float64Array) => { const out = new Float64Array(n); for (let c = 0; c < n; c++) out[c] = s * r[c] + rhoP[c]; return out; };
  let phi = es.solve(srho(rho));
  let rhoNew = rho, it = 0, Ie = 0, Iw = 0, Ik = 0, converged = false;
  const emitIdx: number[] = []; for (let t = 0; t < nc; t++) if (emit[t]) emitIdx.push(t);
  const nEmit = emitIdx.length;
  let ratio = new Float64Array(nEmit);
  let gain = new Float64Array(nEmit).fill(1), prevSign = new Float64Array(nEmit);
  const nPicard = method === "newton" ? Math.min(maxIter, picardWarmup) : maxIter;
  const ion = solversFor(es).ion;
  let lastInjUsed: Float64Array | null = null;     // ehd.py keeps the injection a transport solve USED for warm starts
  for (it = 1; it <= nPicard; it++) {
    phi = es.solve(srho(rho));
    const v = vel(phi);
    const injUsed = inj.slice();
    lastInjUsed = injUsed;
    const { M, b } = ionMatrix(es, v.wInt, v.wCut, v.wWall, injUsed, kLoss, Dion);
    rhoNew = (await ion.solveAsync(M, b, false)).map(x => Math.max(x, 0));
    for (let c = 0; c < n; c++) if (es.solid[c]) rhoNew[c] = 0;
    let dRho = 1;
    if (it > 1) { let num = 0, den = 0; for (let c = 0; c < n; c++) { num = Math.max(num, Math.abs(rhoNew[c] - rho[c])); den = Math.max(den, rhoNew[c]); } dRho = num / Math.max(den, 1e-300); }
    rho = it > 1 ? rho.map((x, c) => (1 - relax) * x + relax * rhoNew[c]) : rhoNew;
    ({ Ie, Iw, Ik } = sumCurrents(es, v.wCut, v.wWall, injUsed, rhoNew, kLoss));
    let err = 0;
    if (nEmit) {
      let injMax = 0; for (const t of emitIdx) injMax = Math.max(injMax, inj[t]);
      ratio = Float64Array.from(emitIdx, t => (s * v.Ecut[t]) / Eon[t]);
      for (let e = 0; e < nEmit; e++) {
        const active = inj[emitIdx[e]] > 1e-3 * injMax;
        err = Math.max(err, active ? Math.abs(ratio[e] - 1) : Math.max(ratio[e] - 1, 0));
      }
      for (let e = 0; e < nEmit; e++) {
        const sign = Math.sign(ratio[e] - 1), sp = sign * prevSign[e];
        gain[e] = sp < 0 ? Math.max(gain[e] * 0.5, 0.05) : sp > 0 ? Math.min(gain[e] * 1.3, 6) : gain[e];
        prevSign[e] = sign;
      }
      const floor = 1e-12 * Math.max(injMax, 1e-12);
      for (let e = 0; e < nEmit; e++) {
        const step = Math.min(Math.max(gain[e] * Math.log(Math.max(ratio[e], 1e-6)), -0.7), 0.7);
        inj[emitIdx[e]] = Math.max(inj[emitIdx[e]] * Math.exp(step), floor);
      }
      const bal = Math.abs(Ie - Iw - Ik) / Math.max(Ie, 1e-30);
      err = Math.max(err, bal, dRho);
    }
    if (o.verbose && it % 10 === 0) console.log(`  corona it=${it} err=${err.toExponential(2)} I=${Iw.toExponential(3)} A`);
    if (it > 3 && err < tol) { converged = true; if (method !== "newton") break; }
  }
  if (method === "picard") it = Math.min(it, nPicard);
  else it = nPicard;
  let merit: number[] = [];
  let injFinal: Float64Array | null = lastInjUsed;
  if (method === "newton" && nEmit) {
    const cand = new Uint8Array(nc); for (const t of emitIdx) cand[t] = 1;
    const r = await newtonCorona(es, mobility, s, rhoP, kLoss, Dion, uInt, uWall, phi, rho, inj, cand, Eon, o.verbose ?? false);
    phi = r.phi; rho = r.rho; injFinal = r.inj; converged = r.converged; merit = r.hist;
    const v = vel(phi);
    ({ Ie, Iw, Ik } = sumCurrents(es, v.wCut, v.wWall, r.inj, rho, kLoss));
    ratio = Float64Array.from(emitIdx, t => (s * v.Ecut[t]) / Eon[t]);
    rhoNew = rho;
  }
  rho = rhoNew.map(x => Math.max(x, 0));
  phi = es.solve(srho(rho));
  const Iends = Math.max(Ie - Iw - Ik, 0);
  const { Er, Ez } = es.cellField(phi);
  return {
    phi, rhoIon: rho.map(x => s * x), Er, Ez,
    currentEmitted: s * Ie, currentWall: s * Iw, currentEnds: s * Iends, currentToParticles: s * Ik,
    surfaceFieldRatio: ratio, iterations: it, converged, inj: injFinal, newtonMerit: merit,
  };
}

/** Kaptsov-closed unipolar corona with voltage continuation (ehd.solve_corona). */
export async function solveCorona(es: AxiElectrostatics, mobility: number, polarity: number, o: CoronaOptions = {}): Promise<CoronaSolution> {
  const opts: CoronaOptions = { ...o, Dion: o.Dion ?? mobility * K_BOLTZMANN * 293.15 / E_CHARGE };
  if ((opts.method ?? "newton") !== "newton") return await solveCoronaLevel(es, mobility, polarity, opts);
  const L = es.links, nc = L.cp.length, s = polarity >= 0 ? 1 : -1;
  es.setPotentialScale(1);
  const rhoP = opts.rhoParticles ?? new Float64Array(es.g.n);
  const Ecut = es.linkFields(es.solve(rhoP)).Ecut;
  let rMax = 0;
  for (let t = 0; t < nc; t++) { const c = es.conductors[L.ccond[t]]; if (c.emits) rMax = Math.max(rMax, s * Ecut[t] / c.onsetField); }
  if (opts.initial && opts.initial.converged) {
    const warm = await solveCoronaLevel(es, mobility, polarity, { ...opts, picardWarmup: 0 });
    if (warm.converged && Number.isFinite(warm.currentWall)) return warm;
  }
  const base = { ...opts, initial: null };
  if (rMax <= 1.08) return await solveCoronaLevel(es, mobility, polarity, base);
  let f = 1.08 / rMax, fGood: number | null = null, prev: CoronaSolution | null = null, sol: CoronaSolution | null = null;
  let trial: CoronaSolution | null = null;
  let step = 1.25;
  const maxLevels = opts.maxLevels ?? 40;
  for (let level = 0; level < maxLevels; level++) {
    es.setPotentialScale(f);
    trial = await solveCoronaLevel(es, mobility, polarity, { ...base, initial: prev, picardWarmup: prev === null ? 15 : 0 });
    const ok = trial.converged && Number.isFinite(trial.currentWall);
    if (opts.verbose) console.log(`  continuation level=${level} scale=${f.toFixed(4)} ok=${ok}`);
    if (ok) {
      fGood = f; prev = trial; sol = trial;
      if (f >= 1) break;
      f = Math.min(1, f * step);
    } else {
      if (fGood === null) break;
      step = 1 + (step - 1) / 2;
      f = Math.min(1, fGood * step);
      if (step < 1.0005) break;
    }
  }
  es.setPotentialScale(1);
  if (sol === null || fGood === null || fGood < 1) { trial!.converged = false; return trial!; }
  return sol;
}

/** Pseudo-transient Newton with an active set (ehd._newton_corona). */
async function newtonCorona(es: AxiElectrostatics, mobility: number, s: number, rhoP: Float64Array, kLoss: Float64Array | number,
                      Dion: number, uInt: Float64Array, uWall: Float64Array, phiIn: Float64Array, rhoIn: Float64Array,
                      injIn: Float64Array, candidates: Uint8Array, Eon: Float64Array, verbose: boolean,
                      maxNewton = 80, tol = 1e-9) {
  const g = es.g, L = es.links, n = g.n, nc = L.cp.length, vol = g.volume;
  const sm = s * mobility;
  const gas = es.solid.map(x => (x ? 0 : 1));
  let active = new Uint8Array(nc);
  for (let t = 0; t < nc; t++) active[t] = candidates[t] && injIn[t] > 0 ? 1 : 0;
  let phi = phiIn.slice(), rho = rhoIn.map(x => Math.max(x, 0)), inj = injIn.slice();
  const volGas = vol.map((v, c) => (gas[c] ? v : 0));
  let Escale = 1;
  { const Ec = es.linkFields(phi).Ecut; for (const E of Ec) Escale = Math.max(Escale, Math.abs(E)); }
  const dtau0 = 0.05 * g.rFaces[g.nr] / (mobility * 1e-2 * Escale);
  const hist: number[] = [];
  let leak = Infinity;
  const ss = solversFor(es);

  const velocities = (ph: Float64Array) => {
    const { Eint, Ecut, Ewall } = es.linkFields(ph);
    return {
      wInt: Eint.map((E, t) => sm * E + uInt[t]),
      wCut: Ecut.map(E => sm * E),
      wWall: Ewall.map((E, t) => sm * E + uWall[t]),
      Ecut,
    };
  };
  const residual = (ph: Float64Array, rh: Float64Array, ij: Float64Array, idxA: number[]) => {
    const v = velocities(ph);
    const R = new Float64Array(2 * n + idxA.length);
    const Aphi = matVec(es.A, ph);
    for (let c = 0; c < n; c++) {
      let bp = es.solid[c] ? es.solidV[c] : es.bc[c];
      if (gas[c]) bp += vol[c] * (s * rh[c] + rhoP[c]);
      R[c] = Aphi[c] - bp;
    }
    const { M, b } = ionMatrix(es, v.wInt, v.wCut, v.wWall, ij, kLoss, Dion);
    const Mr = matVec(M, rh);
    for (let c = 0; c < n; c++) R[n + c] = Mr[c] - b[c];
    idxA.forEach((t, a) => { R[2 * n + a] = s * v.Ecut[t] / Eon[t] - 1; });
    return { R, M, v };
  };
  // the Jacobian (ehd._CoronaSystem.jacobian), optionally with the pseudo-time shift on the density rows
  const jacobian = (M: CSC, v: ReturnType<typeof velocities>, rh: Float64Array, ij: Float64Array, idxA: number[], shift: number) => {
    const na = idxA.length, N = 2 * n + na;
    const B = new SparseBuilder(N, es.A.colPtr[n] + M.colPtr[n] + 12 * L.p.length + 6 * nc, true);
    for (let j = 0; j < n; j++) for (let p = es.A.colPtr[j]; p < es.A.colPtr[j + 1]; p++) B.add(es.A.rowIdx[p], j, es.A.val[p]);
    for (let c = 0; c < n; c++) if (gas[c]) B.add(c, n + c, -s * vol[c]);
    // J21 = pin_gas (S_int diag(area rho_up) sm G_int + S_cut diag(-carea x) sm G_cut + S_wall diag(...) sm G_wall)
    for (let t = 0; t < L.p.length; t++) {
      const p = L.p[t], q = L.q[t];
      const rhoUp = v.wInt[t] > 0 ? rh[p] : rh[q];
      const al = L.area[t] * rhoUp * sm * es.cInt[t];
      if (gas[p]) { B.add(n + p, p, al); B.add(n + p, q, -al); }
      if (gas[q]) { B.add(n + q, p, -al); B.add(n + q, q, al); }
    }
    for (let t = 0; t < nc; t++) {
      const cp = L.cp[t];
      if (!gas[cp]) continue;
      const into = v.wCut[t] > 0;
      const be = -L.carea[t] * (into ? ij[t] : rh[cp]) * sm;
      B.add(n + cp, cp, be * es.g1[t]);
      B.add(n + cp, es.cp2c[t], be * es.g2[t]);
    }
    for (let t = 0; t < L.wp.length; t++) {
      const wp = L.wp[t];
      if (!gas[wp]) continue;
      B.add(n + wp, wp, L.warea[t] * (v.wWall[t] > 0 ? rh[wp] : 0) * sm * es.cw[t]);
    }
    for (let j = 0; j < n; j++) for (let p = M.colPtr[j]; p < M.colPtr[j + 1]; p++) B.add(n + M.rowIdx[p], n + j, M.val[p]);
    if (shift > 0) for (let c = 0; c < n; c++) if (volGas[c] > 0) B.add(n + c, n + c, volGas[c] / shift);
    idxA.forEach((t, a) => {
      const into = v.wCut[t] > 0 ? 1 : 0;
      B.add(L.cp[t] + n, 2 * n + a, -(v.wCut[t] * L.carea[t] * into));
      const f = s / Eon[t];
      B.add(2 * n + a, L.cp[t], f * es.g1[t]);
      B.add(2 * n + a, es.cp2c[t], f * es.g2[t]);
    });
    return B.toCSC();
  };
  const rowAbsMax = (J: CSC) => {
    const r = new Float64Array(J.n);
    for (let j = 0; j < J.n; j++) for (let p = J.colPtr[j]; p < J.colPtr[j + 1]; p++) r[J.rowIdx[p]] = Math.max(r[J.rowIdx[p]], Math.abs(J.val[p]));
    return r;
  };

  for (let outer = 0; outer < 30; outer++) {
    let dtau = dtau0;
    const idxA: number[] = []; for (let t = 0; t < nc; t++) if (active[t]) idxA.push(t);
    const na = idxA.length, N = 2 * n + na;
    let newton = ss.newton.get(na);
    if (!newton) {
      // layout: phi_c -> c, rho_c -> n + c, injections last (border)
      const cellI = new Int32Array(N).fill(-1), cellJ = new Int32Array(N).fill(-1);
      for (let c = 0; c < n; c++) { const i = Math.floor(c / g.nz), j = c % g.nz; cellI[c] = i; cellJ[c] = j; cellI[n + c] = i; cellJ[n + c] = j; }
      newton = new GridSolver({ cellI, cellJ, ni: g.nr, nj: g.nz, periodicJ: g.periodicZ });
      ss.newton.set(na, newton);
    }
    let { R, M, v } = residual(phi, rho, inj, idxA);
    let rPrev: number | null = null;
    // the last factorization is a good GMRES preconditioner only once the
    // pseudo-time step has settled: early on dtau grows ~10x per step and the
    // V/dtau shift dominates the density rows (measured: most reuses failed)
    let dtauFactored = -1;
    for (let k = 0; k < maxNewton; k++) {
      const J = jacobian(M, v, rho, inj, idxA, 0);
      const rowm = rowAbsMax(J);
      let merit = 0;
      for (let i = 0; i < N; i++) merit = Math.max(merit, Math.abs(R[i] / Math.max(rowm[i], 1e-300)));
      hist.push(merit);
      let Iinj = 0;
      for (let t = 0; t < nc; t++) if (v.wCut[t] > 0) Iinj += v.wCut[t] * L.carea[t] * inj[t];
      let net = 0; for (let c = 0; c < n; c++) net += Math.abs(R[n + c]);
      leak = Iinj > 0 ? net / Iinj : net < 1e-20 ? 0 : Infinity;
      if (verbose) console.log(`    newton outer=${outer} k=${k} merit=${merit.toExponential(3)} leak=${leak.toExponential(1)} dtau=${dtau.toExponential(2)} active=${na}`);
      if (merit < tol && leak < 1e-7) break;
      let r2 = 0; for (let i = 0; i < N; i++) r2 += (R[i] / Math.max(rowm[i], 1e-300)) ** 2;
      r2 = Math.sqrt(r2);
      if (rPrev !== null) dtau = Math.min(dtau * Math.max(rPrev / r2, 0.1), 1e12);
      rPrev = r2;
      // shifted, row- then column-equilibrated system
      const Jp = jacobian(M, v, rho, inj, idxA, dtau);
      const rowp = rowAbsMax(Jp).map(x => 1 / Math.max(x, 1e-300));
      const col = new Float64Array(N);
      for (let j = 0; j < N; j++) { let m = 0; for (let p = Jp.colPtr[j]; p < Jp.colPtr[j + 1]; p++) m = Math.max(m, Math.abs(Jp.val[p] * rowp[Jp.rowIdx[p]])); col[j] = 1 / Math.max(m, 1e-300); }
      for (let j = 0; j < N; j++) for (let p = Jp.colPtr[j]; p < Jp.colPtr[j + 1]; p++) Jp.val[p] *= rowp[Jp.rowIdx[p]] * col[j];
      const rhs = R.map((x, i) => rowp[i] * x);
      const reuse = dtauFactored > 0 && Math.max(dtau / dtauFactored, dtauFactored / dtau) < 3;
      const before = newton.stats.factorizations;
      const y = await newton.solveAsync(Jp, rhs, reuse, 1e-12, 8);
      if (newton.stats.factorizations > before) dtauFactored = dtau;
      const injT = inj.slice();
      let anyNeg = false;
      idxA.forEach((t, a) => { injT[t] = inj[t] - col[2 * n + a] * y[2 * n + a]; if (injT[t] < 0) anyNeg = true; });
      for (let c = 0; c < n; c++) { phi[c] -= col[c] * y[c]; rho[c] = Math.max(rho[c] - col[n + c] * y[n + c], 0); }
      inj = injT;
      if (anyNeg) break;
      ({ R, M, v } = residual(phi, rho, inj, idxA));
      if (!R.every(Number.isFinite)) break;
      if (k > 4 && hist[hist.length - 1] > 0.98 * hist[hist.length - 4]) break;
    }
    const Es = es.linkFields(phi).Ecut.map(E => s * E);
    // drop ONE constraint (most negative injection), or re-admit ONE link (largest excess over onset)
    let leave = -1, leaveVal = Infinity;
    for (let t = 0; t < nc; t++) if (active[t] && inj[t] < 0 && inj[t] < leaveVal) { leaveVal = inj[t]; leave = t; }
    if (leave >= 0) for (let t = 0; t < nc; t++) if (active[t] && t !== leave) inj[t] = Math.abs(inj[t]);
    let enter = -1, best = -Infinity;
    for (let t = 0; t < nc; t++) if (candidates[t] && !active[t]) { const e = Es[t] / Eon[t] - 1; if (e > best) { best = e; enter = t; } }
    if (leave >= 0 || !(best > 1e-3)) enter = -1;
    if (leave < 0 && enter < 0) break;
    const nextActive = active.slice();
    if (leave >= 0) { nextActive[leave] = 0; inj[leave] = 0; }
    if (enter >= 0) {
      let injMax = -Infinity; for (const x of inj) injMax = Math.max(injMax, x);
      nextActive[enter] = 1; inj[enter] = Math.max(inj[enter], 1e-3 * Math.max(injMax, 1e-12));
    }
    active = nextActive;
  }
  let anyNegActive = false; for (let t = 0; t < nc; t++) if (active[t] && inj[t] < 0) anyNegActive = true;
  const converged = hist.length > 0 && hist[hist.length - 1] < tol * 10 && leak < 1e-6 && !anyNegActive;
  return { phi, rho, inj, active, converged, hist };
}
