/**
 * Cross-field (anomalous) transport between neighbouring 1-D SOL tubes: the radial transport a 2-D code
 * like SOLPS-ITER or Hermes-3 solves, which separate Leg1D tubes do not have.
 *
 * Tube i stands for a band of width w_i at the outboard midplane, centred at depth d_i outside the
 * separatrix. Across the interface to a neighbour j (centre distance d = |d_j - d_i|), with f the poloidal
 * flux expansion relative to the midplane (radial distances stretch by f, so the gradient and the
 * interface area per unit volume each scale by 1/f), the per-volume sources in tube i are
 *     particles   S   = D (n_j - n_i) / (d w_i f^2)
 *     energy, s   Q_s = 3/2 T_s,up S  +  chi_s nbar e (T_s,j - T_s,i) / (d w_i f^2)      (s = e, i)
 *     momentum    M   = v_up S        (Leg1D's momentum variable is n v: the flux carries its parallel velocity)
 * the same fluxes Hermes-3's anomalous_diffusion uses (particle diffusion carries 3/2 T per species
 * upwind; conduction q_s = -chi_s n grad T_s; momentum carried upwind). f^2 is taken as f_i f_j at the
 * matched points so both sides of an interface see the same coefficient.
 *
 * Neighbours exchange at the same `position` (default s/L; on traced tubes the normalised poloidal
 * distance, so tubes meet where they are physically adjacent -- near an X-point the separatrix tube's
 * parallel length runs away from its neighbour's). The separatrix side of the innermost tube is closed:
 * core fuelling and heating enter as sources (see coreSources). The outermost tube's far side is
 * `far`: "closed" (no flux), or a decay length lambda (m at the midplane): flux D n / lambda, heat
 * chi_s n T_s / lambda + 3/2 T_s D n / lambda (zero density and temperature lambda further out; the old
 * default was lambda = the band width).
 *
 * Neighbour states are lagged (snapshot at `update`); the dependence on the tube's own state is
 * implicit in Leg1D's solve. Exchanges between tubes are conservative only up to interpolation between
 * the tubes' different grids; `budget()` measures that.
 */
import type { Leg1D } from "./leg1d";
import { Anderson } from "../numeric/anderson";

const E = 1.602176634e-19;

export interface RadialTube {
  leg: Leg1D;
  /** Midplane depth outside the separatrix and band width (m). */
  depth: number;
  width: number;
  /** Poloidal flux expansion relative to the midplane at parallel position s (m from the midplane). */
  expansion: (s: number) => number;
  /** Matching coordinate in [0, 1], monotonic in s (default s / L). */
  position?: (s: number) => number;
}

export interface RadialExchangeOptions {
  /** Heat diffusivities (m^2/s) for electrons and ions; default 0 (particle-carried energy only). */
  chiE?: number;
  chiI?: number;
  /** Outer boundary of the outermost tube: "closed" or a decay length (m at the midplane). Default:
   * decay length = that tube's band width. */
  far?: "closed" | { decay: number };
  /** Old option: density of the far reservoir (m^-3) one decay length out (default 0). */
  farDensity?: number;
}

interface Snap { L: number; x: Float64Array; n: Float64Array; Te: Float64Array; Ti: Float64Array; v: Float64Array; f: Float64Array }

function sampler(sn: Snap, x: number): (a: Float64Array) => number {
  const xs = sn.x, N = xs.length;
  if (x <= xs[0]) return (a) => a[0];
  if (x >= xs[N - 1]) return (a) => a[N - 1];
  let lo = 0, hi = N - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
  const w = (x - xs[lo]) / (xs[hi] - xs[lo]);
  return (a) => a[lo] + w * (a[hi] - a[lo]);
}

export interface ExchangeTerms { S: number; Qe: number; Qi: number; M: number }

export class RadialExchange {
  private snaps: Snap[] = [];
  readonly chiE: number;
  readonly chiI: number;
  constructor(readonly tubes: RadialTube[], readonly D: number, readonly o: RadialExchangeOptions = {}) {
    this.chiE = o.chiE ?? 0;
    this.chiI = o.chiI ?? 0;
    this.update();
    tubes.forEach((t, i) => {
      const prev = t.leg.p.external ?? {};
      const terms = (s: number, n: number, Te: number, Ti: number, v: number) => this.terms(i, s, n, Te, Ti, v);
      const prevHeat = (s: number, n: number, Te: number, Ti: number): [number, number] => {
        let e = 0, h = 0;
        if (prev.energy) { const q = prev.energy(s, n, 0.5 * (Te + Ti)); const fi = t.leg.nv === 5 ? t.leg.p.ionHeatFraction : 0; e += (1 - fi) * q; h += fi * q; }
        if (prev.energySpecies) { const [a, b] = prev.energySpecies(s, n, Te, Ti); e += a; h += b; }
        return [e, h];
      };
      t.leg.p.external = {
        particles: (s, n, T) => (prev.particles?.(s, n, T) ?? 0) + terms(s, n, T, T, 0).S,
        energySpecies: (s, n, Te, Ti) => { const [pe, pi] = prevHeat(s, n, Te, Ti), x = terms(s, n, Te, Ti, 0); return [pe + x.Qe, pi + x.Qi]; },
        momentum: (s, n, T, v) => (prev.momentum?.(s, n, T, v) ?? 0) + terms(s, n, T, T, v).M,
      };
    });
  }

  private pos(k: number, s: number): number {
    const t = this.tubes[k];
    return t.position ? t.position(s) : s / t.leg.p.length;
  }

  private farDecay(k: number): number {
    const far = this.o.far;
    if (far === "closed") return Infinity;
    return far?.decay ?? this.tubes[k].width;
  }

  /** Exchange sources for tube i at parallel position s given its own local state (per unit volume). */
  terms(i: number, s: number, n: number, Te: number, Ti: number, v: number): ExchangeTerms {
    const t = this.tubes[i], x = this.pos(i, s), fi = Math.max(t.expansion(s), 1e-6);
    let S = 0, Qe = 0, Qi = 0, M = 0;
    for (const j of [i - 1, i + 1]) {
      if (j < 0 || j >= this.tubes.length) continue;
      const sn = this.snaps[j], at = sampler(sn, x), fj = Math.max(at(sn.f), 1e-6);
      const g = 1 / (Math.abs(this.tubes[j].depth - t.depth) * t.width * fi * fj);
      const nj = at(sn.n), Tej = at(sn.Te), Tij = at(sn.Ti), flow = this.D * g * (nj - n), into = flow > 0, nbar = 0.5 * (n + nj);
      S += flow;
      Qe += 1.5 * E * flow * (into ? Tej : Te) + this.chiE * nbar * E * g * (Tej - Te);
      Qi += 1.5 * E * flow * (into ? Tij : Ti) + this.chiI * nbar * E * g * (Tij - Ti);
      M += flow * (into ? at(sn.v) : v); // before 2026-11-14 this carried a stray m_i: momentum exchange was ~0
    }
    if (i === this.tubes.length - 1) {
      const lam = this.farDecay(i);
      if (Number.isFinite(lam)) {
        const g = 1 / (lam * t.width * fi * fi), flow = this.D * g * ((this.o.farDensity ?? 0) - n);
        S += flow;
        Qe += 1.5 * E * flow * Te - this.chiE * n * E * g * Te;
        Qi += 1.5 * E * flow * Ti - this.chiI * n * E * g * Ti;
        M += flow * v;
      }
    }
    return { S, Qe, Qi, M };
  }

  /** Snapshot every tube's profile as the (lagged) neighbour state. */
  update(): void {
    this.snaps = this.tubes.map((t, k) => {
      const P = t.leg.profile();
      return {
        L: t.leg.p.length, x: Float64Array.from(P.s, (s) => this.pos(k, s)), n: Float64Array.from(P.n), Te: Float64Array.from(P.T),
        Ti: Float64Array.from(P.Ti), v: Float64Array.from(P.v), f: Float64Array.from(P.s, (s) => t.expansion(s)),
      };
    });
  }

  /** Integrated exchange per tube (particles s^-1 and W per unit toroidal-binormal length, i.e. per
   * upstream area x band width) from the CURRENT states (not the snapshot): in[k] what tube k gains,
   * far = what leaves the outermost tube through the far boundary. With converged, mutually consistent
   * snapshots, sum(in) + far ~ 0; the remainder is the interpolation (non-)conservation. */
  budget(): { particles: number[]; energy: number[]; farParticles: number; farEnergy: number; imbalance: { particles: number; energy: number } } {
    const parts: number[] = [], energy: number[] = [];
    let farN = 0, farE = 0;
    this.tubes.forEach((t, k) => {
      const leg = t.leg, P = leg.profile(), last = k === this.tubes.length - 1, lam = last ? this.farDecay(k) : Infinity;
      let N = 0, Q = 0;
      for (let c = 0; c < leg.n; c++) {
        const vol = (leg.Ac[c] * leg.ds[c]) / leg.Af[0] * t.width, s = leg.sc[c];
        const x = this.terms(k, s, P.n[c], P.T[c], P.Ti[c], P.v[c]);
        N += x.S * vol; Q += (x.Qe + x.Qi) * vol;
        if (last && Number.isFinite(lam)) {
          const f = Math.max(t.expansion(s), 1e-6), g = 1 / (lam * t.width * f * f), flow = this.D * g * (P.n[c] - (this.o.farDensity ?? 0));
          farN += flow * vol; farE += (1.5 * E * flow * (P.T[c] + P.Ti[c]) + E * P.n[c] * g * (this.chiE * P.T[c] + this.chiI * P.Ti[c])) * vol;
        }
      }
      parts.push(N); energy.push(Q);
    });
    // Remove the far loss from the outer tube's total, so in[] is only the inter-tube exchange.
    parts[parts.length - 1] += farN; energy[energy.length - 1] += farE;
    const sum = (a: number[]) => a.reduce((x, y) => x + y, 0), scale = (a: number[]) => a.reduce((x, y) => x + Math.abs(y), 0) || 1;
    return { particles: parts, energy, farParticles: farN, farEnergy: farE, imbalance: { particles: sum(parts) / scale(parts), energy: sum(energy) / scale(energy) } };
  }

  /** Net particle and energy loss to the far boundary (per unit upstream area of the outer tube, s^-1 m^-2
   * and W m^-2, positive = lost), from the current state. */
  farLoss(): { particles: number; energy: number } {
    const b = this.budget(), w = this.tubes[this.tubes.length - 1].width;
    return { particles: b.farParticles / w, energy: b.farEnergy / w };
  }
}

/** Core fuelling and heating of the separatrix tube: particles S (s^-1 per unit upstream area) and power P
 * (W per unit upstream area, split electrons/ions by `ionFraction`) deposited over s < sCore (the part of the tube
 * that faces the confined plasma, i.e. above the X-point). The deposit along s follows `weight`, a cumulative
 * W(s) (monotone, any units) whose increments are the shares: cell i gets [W(min(sf[i+1], sCore)) - W(min(sf[i],
 * sCore))] / W(sCore). Default W = the tube volume (uniform in volume, the pre-2026-11-28 form). Exact on the leg's
 * current grid: the shares telescope to 1, so the deposited totals are S and P to round-off (recomputed after
 * regrids). Chains onto any external sources already on the leg. */
export function addCoreSources(leg: Leg1D, o: { sCore: number; particles: number; power: number; ionFraction?: number; weight?: (s: number) => number }): void {
  const prev = leg.p.external ?? {}, fi = o.ionFraction ?? 0.5;
  let key = NaN, dens = new Float64Array(0);
  const cellDensity = (): Float64Array => {
    const sf = leg.sf, N = leg.n;
    const k = sf[1] + 3 * sf[N >> 1] + 7 * sf[N - 1];
    if (k !== key || dens.length !== N) {
      key = k; dens = new Float64Array(N);
      const share = new Float64Array(N);
      if (o.weight) {
        const W = (s: number) => o.weight!(Math.min(s, o.sCore));
        for (let i = 0; i < N; i++) share[i] = sf[i] >= o.sCore ? 0 : W(sf[i + 1]) - W(sf[i]);
      } else for (let i = 0; i < N; i++) share[i] = Math.max(0, Math.min(sf[i + 1], o.sCore) - sf[i]) * leg.Ac[i];
      let tot = 0;
      for (let i = 0; i < N; i++) { if (!(share[i] >= 0)) throw new Error(`addCoreSources: negative share in cell ${i} (weight not monotone?)`); tot += share[i]; }
      // Per unit volume (per unit upstream area): sum_i dens_i A_i ds_i / A_f(0) = 1.
      for (let i = 0; i < N; i++) dens[i] = share[i] / tot / ((leg.Ac[i] * leg.ds[i]) / leg.Af[0]);
    }
    return dens;
  };
  const weight = (s: number): number => {
    const sf = leg.sf, N = leg.n, d = cellDensity();
    if (s < sf[0] || s > sf[N]) return 0;
    let lo = 0, hi = N;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (sf[m] <= s) lo = m; else hi = m; }
    return d[Math.min(lo, N - 1)];
  };
  leg.p.external = {
    ...prev,
    particles: (s, n, T) => (prev.particles?.(s, n, T) ?? 0) + o.particles * weight(s),
    energySpecies: (s, n, Te, Ti) => {
      let e = 0, h = 0;
      if (prev.energy) { const q = prev.energy(s, n, 0.5 * (Te + Ti)); const f = leg.nv === 5 ? leg.p.ionHeatFraction : 0; e += (1 - f) * q; h += f * q; }
      if (prev.energySpecies) { const [a, b] = prev.energySpecies(s, n, Te, Ti); e += a; h += b; }
      const w = o.power * weight(s);
      return [e + (1 - fi) * w, h + fi * w];
    },
    energy: undefined,
  };
}

/**
 * Coupled steady state of tubes linked by a RadialExchange. One iteration is a Gauss-Seidel sweep: each tube
 * advances `dt` with its neighbours frozen at their latest states (sweeps alternate direction). When cross-field
 * exchange is much faster than parallel losses (nu_x >> c_s / L, the usual case for sub-mm SOL bands) a plain
 * sweep converges ~ (loss / nu_x) per iteration and stalls while each tube's balance is still off by tens of %;
 * Anderson mixing over the whole stacked state (in ln n, v, ln T, ln n0) extrapolates along that slow mode.
 * Grids are frozen between `regrid()` calls (which reset the Anderson history).
 */
export class RadialIteration {
  private readonly aa: Anderson;
  private it = 0;
  constructor(readonly rx: RadialExchange, readonly o: { dt: number; anderson?: number; maxStep?: number } = { dt: 1e-4 }) {
    this.aa = new Anderson(o.anderson ?? 5, { maxStep: o.maxStep ?? 0.7 });
  }

  private legs(): Leg1D[] { return this.rx.tubes.map((t) => t.leg); }

  /** Stacked transformed state of the slow variables: per cell ln n and ln T_s. Flow and neutrals are taken
   * from the plain sweep (they relax fast, and ln n0 of a near-empty neutral field is noise that would
   * dominate the Anderson least squares). */
  private pack(): Float64Array {
    const legs = this.legs(), n = legs.reduce((a, l) => a + l.n * (l.nv === 5 ? 3 : 2), 0), x = new Float64Array(n);
    let k = 0;
    for (const l of legs) for (let i = 0; i < l.n; i++) {
      const u = l.u, b = i * l.nv, d = u[b];
      x[k++] = Math.log(d); x[k++] = Math.log(u[b + 2] / d); if (l.nv === 5) x[k++] = Math.log(u[b + 4] / d);
    }
    return x;
  }

  /** Apply transformed slow variables on top of the current (plain-sweep) state: flow velocity and neutrals kept. */
  private unpack(x: Float64Array): boolean {
    const legs = this.legs(), next = legs.map((l) => Float64Array.from(l.u));
    let k = 0;
    legs.forEach((l, j) => {
      const u = next[j];
      for (let i = 0; i < l.n; i++) {
        const b = i * l.nv, v = u[b + 1] / u[b], d = Math.exp(x[k++]);
        u[b] = d; u[b + 1] = d * v; u[b + 2] = d * Math.exp(x[k++]); if (l.nv === 5) u[b + 4] = d * Math.exp(x[k++]);
      }
    });
    if (!legs.every((l, j) => next[j].every(Number.isFinite) && l.admissible(next[j]))) return false;
    legs.forEach((l, j) => l.u.set(next[j]));
    return true;
  }

  /** One accelerated sweep. Returns the largest relative change of n or energy, the number of tubes whose march
   * failed, and whether the Anderson update was used (false = fell back to the plain sweep). */
  step(): { change: number; bad: number; accelerated: boolean } {
    const legs = this.legs(), x = this.pack(), before = legs.map((l) => Float64Array.from(l.u));
    const order = this.it++ % 2 === 0 ? legs.map((_, i) => i) : legs.map((_, i) => legs.length - 1 - i);
    let bad = 0;
    for (const i of order) {
      this.rx.update();
      const r = legs[i].solve({ tEnd: this.o.dt, dtMax: this.o.dt, dt0: this.o.dt / 50, regridEvery: 0, tol: 0 }); // fixed-length march: G must be a smooth map for Anderson
      if (!r.converged && r.t < this.o.dt * (1 - 1e-9)) bad++;
    }
    const g = this.pack();
    let accelerated = false;
    if (bad === 0 && (this.o.anderson ?? 5) > 0) {
      const plain = legs.map((l) => Float64Array.from(l.u));
      accelerated = this.unpack(this.aa.step(x, g));
      if (!accelerated) { legs.forEach((l, j) => l.u.set(plain[j])); this.aa.reset(); }
    } else this.aa.reset();
    this.rx.update();
    let change = 0;
    legs.forEach((l, j) => { const u = l.u, p = before[j]; for (let i = 0; i < u.length; i += l.nv) change = Math.max(change, Math.abs(u[i] - p[i]) / u[i], Math.abs(u[i + 2] - p[i + 2]) / u[i + 2]); });
    return { change, bad, accelerated };
  }

  /** Rezone every tube (moving fronts) and drop the Anderson history (its vectors live on the old grids). */
  regrid(minMove = 1.5): void {
    for (const l of this.legs()) l.regrid({ minMove });
    this.aa.reset();
    this.rx.update();
  }

  /** Largest relative per-tube particle and energy imbalance (sources incl. exchange vs target + losses), from
   * the Leg1D balance: the convergence measure that matters for a coupled steady state. */
  imbalance(): { particles: number; energy: number } {
    let p = 0, e = 0;
    for (const l of this.legs()) {
      const d = l.diagnostics(), b = d.balance, input = Math.abs(b.in) + Math.abs(b.external) || 1;
      e = Math.max(e, Math.abs(b.residual) / input);
      const src = d.externalParticles, out = d.targetFlux;
      if (Math.abs(src) > 0) p = Math.max(p, Math.abs(src - out) / Math.max(Math.abs(src), Math.abs(out)));
    }
    return { particles: p, energy: e };
  }
}
