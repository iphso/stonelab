/** Approximate cross-field coupling between neighbouring SOL flux tubes, each solved by its own
 * Leg1D: an effective perpendicular diffusion of particles (D_perp) and heat (chi_perp) across the
 * flux surface between tubes, applied in the divertor leg only (primary X-point to target).
 *
 * Particle exchange (D_perp > 0) is ill-posed with this tube model. Each Leg1D pins its own
 * upstream density, and with R = 0.99 recycling the target is almost no net particle sink. So
 * particles a tube gains in the leg can only leave through the upstream pin, which drives a 200 m
 * backflow that empties the upstream cells (seen at chi = 1, D = 0.3: n 1e15, T 3 keV, v -3e8 m/s).
 * Use heat exchange only (dPerp = 0) until the upstream boundary is reformulated (e.g. a shared
 * upstream particle reservoir).
 *
 * This is NOT a turbulence model. D_perp and chi_perp are explicit, adjustable effective
 * coefficients, the same kind of knob 2-D transport codes tune by hand; the point is to see how
 * much cross-field spreading in the leg changes target loading and detachment (CFS's b_div). The
 * upstream SOL width is already set by the imposed lambda_q profile, so the main SOL is left
 * uncoupled (coupling it too would count that transport twice).
 *
 * Geometry (flux-consistent, so the 1-D tubes and the exchange agree on volumes): tubes are
 * matched segment by segment in poloidal-arc fraction over the leg. With psi the poloidal flux per
 * radian and dpsi_i the flux between tube i's band edges, segment k of tube i has the physical
 * volume V = 2 pi dpsi_i int ds / B (exactly the tube's own A(s) = B0/B profile times its upstream
 * area 2 pi dpsi_i / B0). The interface with the next tube lies on the shared band edge: area
 * 2 pi R dl_pol there, separation dr = dpsi_c / (R B_p) with dpsi_c the flux between the two tube
 * centre lines (the true perpendicular distance, which grows near the X-point where B_p -> 0).
 * Fluxes into tube i from neighbour j:
 *   Gamma = D (n_j - n_i) / dr,  Q = 3 e chi nbar (T_j - T_i) / dr + 5 e T_up Gamma,
 * deposited as volumetric sources area / V. The tube's own state enters implicitly (inside its
 * Leg1D solve), the neighbour's is lagged and under-relaxed: a Jacobi iteration on a diagonally
 * dominant coupling. At convergence the exchange is antisymmetric, so particles and energy moved
 * between tubes are conserved; `exchangeImbalance` reports how well. */

import type { Leg1D } from "./leg1d";
import type { SolTube } from "./sol";
import type { Equilibrium } from "../magnetics/equilibrium";
import { atLength } from "../magnetics/fluxtube";
import { E_CHARGE } from "../plasma/formulary";

interface Seg {
  s0: number; // parallel interval on this tube
  s1: number;
  V: number; // physical volume (m^3)
  // neighbours: area / dr per neighbour (m), keyed by tube index
  nb: { j: number; k: number; areaOverDr: number }[];
}

export interface CouplingSpec {
  /** m^2/s */
  chiPerp: number;
  /** m^2/s */
  dPerp: number;
  segments?: number;
  /** Under-relaxation of the lagged neighbour state (0..1]. */
  relax?: number;
}

function frac(t: SolTube) {
  const R = t.trace.R, Z = t.trace.Z, L = t.trace.L;
  const lp = new Float64Array(R.length);
  for (let k = 1; k < R.length; k++) lp[k] = lp[k - 1] + Math.hypot(R[k] - R[k - 1], Z[k] - Z[k - 1]);
  const at = (f: number) => {
    const target = f * lp[lp.length - 1];
    let k = 0;
    while (k < lp.length - 2 && lp[k + 1] < target) k++;
    const w = Math.min(1, Math.max(0, (target - lp[k]) / (lp[k + 1] - lp[k] || 1)));
    return { R: R[k] + w * (R[k + 1] - R[k]), Z: Z[k] + w * (Z[k + 1] - Z[k]), L: L[k] + w * (L[k + 1] - L[k]), lp: target };
  };
  const fAtL = (s: number) => {
    let k = 0;
    while (k < L.length - 2 && L[k + 1] < s) k++;
    const w = Math.min(1, Math.max(0, (s - L[k]) / (L[k + 1] - L[k] || 1)));
    return (lp[k] + w * (lp[k + 1] - lp[k])) / lp[lp.length - 1];
  };
  return { at, fAtL };
}

export class CoupledTubes {
  readonly segs: Seg[][];
  private lag: { n: Float64Array; T: Float64Array; v: Float64Array }[];
  readonly spec: Required<CouplingSpec>;

  /** Upstream physical cross-section of each tube (m^2): 2 pi dpsi / B0. */
  readonly upstreamArea: number[];
  /** Debug: the first state a march could not step from. */
  lastStuck: Record<string, unknown> | null = null;

  constructor(eq: Equilibrium, readonly tubes: SolTube[], readonly edges: SolTube[], readonly legs: Leg1D[], spec: CouplingSpec) {
    this.spec = { segments: 120, relax: 0.5, ...spec };
    const M = tubes.length, K = this.spec.segments;
    const psiScale = Math.abs(eq.psiBoundary - eq.psiAxis);
    const dpsi = tubes.map((_, i) => Math.abs(edges[i + 1].psiN - edges[i].psiN) * psiScale);
    this.upstreamArea = tubes.map((t, i) => (2 * Math.PI * dpsi[i]) / t.tube.B[0]);
    const ft = tubes.map(frac), fe = edges.map(frac);
    // Leg region: from the furthest-down primary X-point fraction among all tubes to the target.
    const fx = Math.max(...tubes.map((t, i) => ft[i].fAtL(t.xPointL[0] ?? 0)));
    const fk = Array.from({ length: K + 1 }, (_, k) => fx + ((1 - fx) * k) / K);
    const invB = (t: SolTube, a: number, b: number) => {
      const m = 16;
      let acc = 0;
      for (let q = 0; q < m; q++) acc += 1 / atLength(t.tube, t.tube.B, a + ((q + 0.5) * (b - a)) / m);
      return (acc * (b - a)) / m;
    };
    this.segs = tubes.map((t, i) => fk.slice(0, K).map((f0, k) => {
      const s0 = ft[i].at(f0).L, s1 = ft[i].at(fk[k + 1]).L;
      return { s0, s1, V: 2 * Math.PI * dpsi[i] * invB(t, s0, s1), nb: [] as Seg["nb"] };
    }));
    for (let i = 0; i < M - 1; i++) {
      const e = edges[i + 1];
      const dpsiC = Math.abs(tubes[i + 1].psiN - tubes[i].psiN) * psiScale;
      for (let k = 0; k < K; k++) {
        // Integrate R^2 B_p dl_pol along the shared edge over the segment: area / dr per piece.
        const m = 8, a = fe[i + 1].at(fk[k]), b = fe[i + 1].at(fk[k + 1]);
        let acc = 0;
        for (let q = 0; q < m; q++) {
          const L = a.L + ((q + 0.5) * (b.L - a.L)) / m;
          const R = atLength(e.tube, e.tube.R, L), Bp = atLength(e.tube, e.tube.Bp, L);
          acc += R * R * Bp;
        }
        const areaOverDr = (2 * Math.PI * acc * ((b.lp - a.lp) / m)) / dpsiC;
        this.segs[i][k].nb.push({ j: i + 1, k, areaOverDr });
        this.segs[i + 1][k].nb.push({ j: i, k, areaOverDr });
      }
    }
    this.lag = tubes.map(() => ({ n: new Float64Array(K), T: new Float64Array(K), v: new Float64Array(K) }));
    this.snapshot(1);
    this.install();
  }

  /** Volume-weighted segment averages of n and T for tube i from its current Leg1D state. */
  private averages(i: number) {
    const leg = this.legs[i], P = leg.profile(), segs = this.segs[i];
    const n = new Float64Array(segs.length), T = new Float64Array(segs.length), v = new Float64Array(segs.length);
    segs.forEach((sg, k) => {
      let wsum = 0, ns = 0, Ts = 0, Gs = 0;
      for (let c = 0; c < leg.n; c++) {
        const lo = Math.max(sg.s0, leg.sf[c]), hi = Math.min(sg.s1, leg.sf[c + 1]);
        if (hi <= lo) continue;
        const wgt = (hi - lo) * leg.Ac[c];
        wsum += wgt; ns += wgt * P.n[c]; Ts += wgt * P.n[c] * P.T[c]; Gs += wgt * P.n[c] * P.v[c];
      }
      n[k] = ns / wsum;
      T[k] = Ts / ns;
      v[k] = Gs / ns;
    });
    return { n, T, v };
  }

  private snapshot(relax: number) {
    this.legs.forEach((_, i) => {
      const a = this.averages(i), L = this.lag[i];
      for (let k = 0; k < L.n.length; k++) {
        L.n[k] = relax === 1 ? a.n[k] : (1 - relax) * L.n[k] + relax * a.n[k];
        L.T[k] = relax === 1 ? a.T[k] : (1 - relax) * L.T[k] + relax * a.T[k];
        L.v[k] = relax === 1 ? a.v[k] : (1 - relax) * L.v[k] + relax * a.v[k];
      }
    });
  }

  private segAt(i: number, s: number): Seg | undefined {
    const segs = this.segs[i];
    let lo = 0, hi = segs.length - 1;
    if (s < segs[0].s0 || s > segs[hi].s1) return undefined;
    while (lo < hi) { const m = (lo + hi) >> 1; if (segs[m].s1 < s) lo = m + 1; else hi = m; }
    return segs[lo];
  }

  /** Exchange sources into tube i at (s, n, T, v) given the lagged neighbours. Particles carry
   * the enthalpy (5/2 T per species) and the parallel momentum of the side they come from, so a
   * cross-field particle loss removes its own momentum and energy and cannot spin up or heat the
   * remaining plasma. */
  private sources(i: number, s: number, n: number, T: number, v = 0): { particles: number; energy: number; momentum: number } {
    const sg = this.segAt(i, s);
    if (!sg) return { particles: 0, energy: 0, momentum: 0 };
    let Sn = 0, SE = 0, Sm = 0;
    for (const nb of sg.nb) {
      const L = this.lag[nb.j], nj = L.n[nb.k], Tj = L.T[nb.k], vj = L.v[nb.k];
      const a = nb.areaOverDr / sg.V;
      const gamma = this.spec.dPerp * (nj - n) * a;
      const nbar = 0.5 * (nj + n);
      Sn += gamma;
      SE += 3 * E_CHARGE * this.spec.chiPerp * nbar * (Tj - T) * a + 5 * E_CHARGE * (gamma > 0 ? Tj : T) * gamma;
      Sm += gamma * (gamma > 0 ? vj : v);
    }
    return { particles: Sn, energy: SE, momentum: Sm };
  }

  private install() {
    this.legs.forEach((leg, i) => {
      leg.p.external = {
        particles: (s, n, T) => this.sources(i, s, n, T).particles,
        energy: (s, n, T) => this.sources(i, s, n, T).energy,
        momentum: (s, n, T, v) => this.sources(i, s, n, T, v).momentum,
      };
    });
  }

  /** Jacobi iteration: solve every tube with lagged neighbours, update the lag, repeat. Change is
   * the largest relative change of any tube's target temperature or target heat flux; a tube
   * whose solve does not converge restores its previous state and is reported. */
  iterate(o: { iterations?: number; tol?: number; maxSteps?: number; onIteration?: (it: number, change: number, failed: number[]) => void } = {}) {
    let change = Infinity, it = 0, failed: number[] = [];
    for (; it < (o.iterations ?? 12); it++) {
      const before = this.legs.map((l) => l.diagnostics());
      failed = [];
      this.legs.forEach((leg, i) => {
        const u = Float64Array.from(leg.u), sf = Float64Array.from(leg.sf);
        const r = leg.solveAdaptive({ dt0: 1e-6, maxSteps: o.maxSteps ?? 20000, cycles: 3 });
        if (!r.converged) { leg.setFaces(sf); leg.u.set(u); failed.push(i); }
      });
      this.snapshot(this.spec.relax);
      change = this.legs.reduce((m, l, k) => {
        const d = l.diagnostics(), b = before[k];
        const dq = Math.abs(d.targetHeatFlux - b.targetHeatFlux) / Math.max(Math.abs(b.targetHeatFlux), 1e3);
        const dT = Math.abs(d.targetTemp - b.targetTemp) / Math.max(b.targetTemp, 1);
        return Math.max(m, dq, dT);
      }, 0);
      o.onIteration?.(it, change, failed);
      if (change < (o.tol ?? 1e-2) && !failed.length) { it++; break; }
    }
    return { iterations: it, change, failed };
  }

  /** Lockstep pseudo-transient march: every tube takes one backward-Euler step with its
   * neighbours lagged by one step, then the lag is refreshed. For linear exchange this is
   * unconditionally stable (own state implicit), and each sweep costs one Newton solve per tube
   * rather than a full steady solve, which is what makes strong coupling (exchange rates far above
   * the parallel loss rates, where Jacobi on steady solves stalls) affordable. Each tube keeps its
   * own time step and regrids on its own; converged when every tube is steady against the
   * current lag and the lag stops moving. */
  march(o: { maxSteps?: number; tol?: number; dt0?: number; dtMax?: number; regridEvery?: number; onSweep?: (k: number, worst: number, dts: number[]) => void; onRollback?: (k: number, tube: number, why: string) => void } = {}) {
    const M = this.legs.length, tol = o.tol ?? 1e-5, every = o.regridEvery ?? 100;
    const dt = new Array(M).fill(o.dt0 ?? 1e-6);
    const saved = this.legs.map((l) => ({ u: Float64Array.from(l.u), sf: Float64Array.from(l.sf) }));
    let rollbacks = 0;
    let worst = Infinity, k = 0;
    for (; k < (o.maxSteps ?? 20000); k++) {
      let stuck = -1;
      this.legs.forEach((leg, i) => {
        if (stuck >= 0) return;
        while (dt[i] > 1e-11) {
          const st = leg.solver.step(leg.u, dt[i]);
          if (st.converged) { if (st.newtonIterations <= 4) dt[i] = Math.min(dt[i] * 2, o.dtMax ?? 1e3); return; }
          dt[i] *= 0.25;
        }
        stuck = i;
      });
      if (stuck >= 0) {
        // A tube that cannot step even at tiny dt sits on a bad state (typically reached by a
        // huge pseudo-time step): report it, roll every tube back one sweep, and restart small.
        const l = this.legs[stuck], P = l.profile();
        let bad = 0;
        for (const x of l.u) if (!Number.isFinite(x)) bad++;
        if (rollbacks === 0) this.lastStuck = { tube: stuck, sweep: k, s: Array.from(l.sc), n: Array.from(P.n), T: P.T.map((x) => x), v: Array.from(P.v), nn: Array.from(P.nn), Sn: Array.from(l.sc, (x, c) => this.sources(stuck, x, P.n[c], P.T[c]).particles), SE: Array.from(l.sc, (x, c) => this.sources(stuck, x, P.n[c], P.T[c]).energy) } as unknown as Record<string, unknown>;
        o.onRollback?.(k, stuck, `min n ${Math.min(...P.n).toExponential(2)}, min T ${Math.min(...P.T).toExponential(2)}, max T ${Math.max(...P.T).toExponential(2)}, non-finite ${bad}`);
        if (++rollbacks > 20) throw new Error(`coupled march: tube ${stuck} stuck after ${rollbacks} rollbacks`);
        this.legs.forEach((leg, i) => { leg.setFaces(saved[i].sf); leg.u.set(saved[i].u); dt[i] = Math.min(dt[i], 1e-6); });
        this.snapshot(1);
        continue;
      }
      this.legs.forEach((leg, i) => { saved[i].u = Float64Array.from(leg.u); saved[i].sf = Float64Array.from(leg.sf); });
      if (every > 0 && (k + 1) % every === 0) for (const leg of this.legs) leg.regrid({ minMove: 1.5 });
      this.snapshot(1);
      worst = Math.max(...this.legs.map((l) => l.solver.steadiness(l.u, 1e-3)));
      o.onSweep?.(k, worst, dt);
      if (worst < tol) { k++; break; }
    }
    // Settle each tube's grid on the coupled solution (the lag is fixed during these solves).
    for (const leg of this.legs) leg.solveAdaptive({ dt0: 1e-6, maxSteps: 20000, cycles: 2 });
    this.snapshot(1);
    return { sweeps: k, steadiness: worst, converged: worst < tol, rollbacks };
  }

  /** Sum over tubes of the exchange each Leg1D actually integrated (W and particles/s, using the
   * tube's own state and the lagged neighbours): zero for a conservative coupled solution. */
  netExternal(): { energy: number; energyMoved: number; particles: number; particlesMoved: number } {
    let e = 0, eAbs = 0, p = 0, pAbs = 0;
    this.legs.forEach((l, i) => {
      const d = l.diagnostics();
      const E = d.balance.external * this.upstreamArea[i], P = d.externalParticles * this.upstreamArea[i];
      e += E; eAbs += Math.abs(E); p += P; pAbs += Math.abs(P);
    });
    return { energy: e, energyMoved: eAbs / 2, particles: p, particlesMoved: pAbs / 2 };
  }

  /** Net exchange (W, particles/s) summed over all tubes using the current states on both sides of
   * every interface: zero for an exactly conservative exchange. Also returns the total moved. */
  exchangeImbalance(): { energy: number; energyMoved: number; particles: number; particlesMoved: number } {
    const avg = this.legs.map((_, i) => this.averages(i));
    let e = 0, eAbs = 0, p = 0, pAbs = 0;
    this.segs.forEach((segs, i) => segs.forEach((sg, k) => {
      for (const nb of sg.nb) {
        const n = avg[i].n[k], T = avg[i].T[k], nj = avg[nb.j].n[nb.k], Tj = avg[nb.j].T[nb.k];
        const gamma = this.spec.dPerp * (nj - n) * nb.areaOverDr;
        const Q = 3 * E_CHARGE * this.spec.chiPerp * 0.5 * (n + nj) * (Tj - T) * nb.areaOverDr + 5 * E_CHARGE * (gamma > 0 ? Tj : T) * gamma;
        e += Q; eAbs += Math.abs(Q); p += gamma; pAbs += Math.abs(gamma);
      }
    }));
    return { energy: e, energyMoved: eAbs / 2, particles: p, particlesMoved: pAbs / 2 };
  }

  /** Consistency of each tube's segment volumes with its 1-D area profile: V_k / int A ds should
   * be one constant per tube (flux conservation); returns the relative spread per tube. */
  volumeConsistency(): number[] {
    return this.segs.map((segs, i) => {
      const t = this.tubes[i];
      const ratios = segs.map((sg) => {
        let ia = 0;
        const m = 8;
        for (let q = 0; q < m; q++) ia += t.area(sg.s0 + ((q + 0.5) * (sg.s1 - sg.s0)) / m) * ((sg.s1 - sg.s0) / m);
        return sg.V / ia;
      });
      const mean = ratios.reduce((x, y) => x + y, 0) / ratios.length;
      return Math.max(...ratios.map((r) => Math.abs(r / mean - 1)));
    });
  }
}
