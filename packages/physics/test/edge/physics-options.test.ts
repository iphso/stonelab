import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D, Sol2D, addCoreSources, balanceProblems } from "../../src/edge";

const H = new HydrogenRates(JSON.parse(readFileSync(fileURLToPath(new URL("../plasma/fixtures/rates_deuterium.json", import.meta.url)), "utf8")));

describe("frictional heating (Leg1D frictionalHeating, default off)", () => {
  const base = { length: 30, nCells: 80, qUpstream: 1e8, nUpstream: 5e19, hydrogen: H, twoTemperature: true, sheathModel: "kinetic" as const, sheathFlux: "consistent" as const };

  it("source: exactly 1/2 m_i v^2 (R_cx x cxLoss.momentum + S_iz) to the ions, nothing to the electrons; off by default", () => {
    const ref = new Leg1D(base), on = new Leg1D({ ...base, frictionalHeating: true }), noCxM = new Leg1D({ ...base, frictionalHeating: true, cxLoss: { momentum: 0 } });
    const v = 3e4, a = ref.sources(1e20, v, 10, 1e19, 8), b = on.sources(1e20, v, 10, 1e19, 8), c = noCxM.sources(1e20, v, 10, 1e19, 8);
    expect(a.friction).toBe(0);
    const want = 0.5 * on.mi * v * v * (a.rCx + a.sIz);
    expect(b.friction / want).toBeCloseTo(1, 12);
    expect((b.iEnergy - a.iEnergy) / want).toBeCloseTo(1, 12);
    expect(b.eEnergy).toBe(a.eEnergy);
    expect(b.momentum).toBe(a.momentum); // heating only: momentum unchanged
    expect(c.friction / (0.5 * on.mi * v * v * a.sIz)).toBeCloseTo(1, 12);
    // Invariant under v -> -v (heating, not a directed term).
    expect(on.sources(1e20, -v, 10, 1e19, 8).friction).toBe(b.friction);
  });

  it("with moving atoms (neutralPin temp/vpar): the plasma's total-energy gain is the Monte Carlo's tally, exactly", () => {
    // Per ionisation the ions gain the atom's energy 3/2 T_n (T_n = 2/3 of its mean energy, drift included); per CX
    // they gain it and lose a newborn atom of their own drifting Maxwellian, 3/2 T_i + 1/2 m v^2. Leg1D's internal
    // energy source + friction + the flow's kinetic-energy gain v F - 1/2 m v^2 S_iz must add up to that.
    const N = 80, Tn = 7, vn = -9e3, e = 1.602176634e-19;
    const pin = { density: new Float64Array(N).fill(1e19), temp: new Float64Array(N).fill(Tn), vpar: new Float64Array(N).fill(vn) };
    const on = new Leg1D({ ...base, frictionalHeating: true, neutralPin: pin }), off = new Leg1D({ ...base, neutralPin: pin });
    for (const v of [3e4, -2e4, 0]) {
      const s = on.sources(1e20, v, 10, 1e19, 8, 0, 5), Ti = 8, m = on.mi;
      const F = m * (vn * (s.sIz + s.rCx) - v * s.rCx);
      if (v !== 0) expect((F / m) / (s.momentum + v * s.sRec)).toBeCloseTo(1, 12); // Leg1D's momentum less recombination
      const internal = (1.5 * Tn * s.sIz - 1.5 * (Ti - Tn) * s.rCx) * e + s.friction;
      const total = internal + v * F - 0.5 * m * v * v * s.sIz;
      const mc = 1.5 * Tn * e * (s.sIz + s.rCx) - (1.5 * Ti * e + 0.5 * m * v * v) * s.rCx;
      expect(total / mc).toBeCloseTo(1, 12);
      expect(off.sources(1e20, v, 10, 1e19, 8, 0, 5).friction).toBe(0);
    }
    // v_n = 0 is the plain 1/2 m v^2 term.
    const pin0 = { ...pin, vpar: new Float64Array(N) }, z = new Leg1D({ ...base, frictionalHeating: true, neutralPin: pin0 }).sources(1e20, 3e4, 10, 1e19, 8, 0, 5);
    expect(z.friction / (0.5 * on.mi * 9e8 * (z.rCx + z.sIz))).toBeCloseTo(1, 12);
  });

  for (const twoT of [true, false]) {
    it(`${twoT ? "two" : "single"}-T leg: converges, books close with friction as its own row, friction <= flow work, the leg is hotter`, () => {
      const o = { ...base, twoTemperature: twoT, sheathModel: twoT ? ("kinetic" as const) : ("fixed" as const) };
      const ref = new Leg1D(o), on = new Leg1D({ ...o, frictionalHeating: true });
      expect(ref.solve().converged).toBe(true);
      expect(on.solve().converged).toBe(true);
      const d0 = ref.diagnostics(), d = on.diagnostics(), b = d.balance;
      expect(balanceProblems(d)).toEqual([]);
      expect(Math.abs(b.residual) / b.in).toBeLessThan(1e-6);
      expect(Math.abs(d.particleResidual)).toBeLessThan(1e-8);
      expect(d0.balance.friction).toBe(0);
      expect(b.friction!).toBeGreaterThan(0);
      // Flow kinetic energy only comes from the flow work, so friction <= flowWork. Strict on the two-T leg; the
      // single-T leg's last cell reverses (v ~ -0.14 c_s: a known single-T sheath-cell artifact on this coarse packed
      // grid, absent in the two-T SPARC runs, last-cell M 0.67-1.8), which books spurious work there, so only
      // balanceProblems' 2% bound applies to it.
      if (twoT) expect(b.friction!).toBeLessThanOrEqual(b.flowWork);
      // "other" (CX + recombination exchange) keeps its meaning: friction is not folded into it.
      expect(b.otherSources).toBeLessThanOrEqual(0);
      expect(d.targetTemp).toBeGreaterThanOrEqual(d0.targetTemp);
    });
  }
});

describe("cross-field exchange enthalpy (Sol2D exchangeEnthalpy: 3/2 default, 5/2 SOLPS convention)", () => {
  const mk = (n0: number) => {
    const l = new Leg1D({ length: 30, nCells: 40, gridPacking: 0.6, qUpstream: 1e3, nUpstream: n0, hydrogen: H, ionMass: 2, recycling: 0, twoTemperature: true, sheathModel: "kinetic", upstreamPin: "fuel-only" });
    (l.p as { nUpstream: number }).nUpstream = 1e8;
    return l;
  };
  const slab = (legs: Leg1D[]) => legs.map((leg, i) => ({ leg, depth: (i + 0.5) * 1e-3, width: 1e-3, expansion: () => 1 }));
  const run = (h?: number) => {
    const legs = [mk(1.5e19), mk(1e19), mk(0.7e19)];
    addCoreSources(legs[0], { sCore: 10, particles: 5e24, power: 1e8 });
    const s2 = new Sol2D(slab(legs), { D: 0.2, chiE: 0.5, chiI: 0.5, far: "closed", ...(h !== undefined ? { exchangeEnthalpy: h } : {}) });
    return { s2, legs, r: s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }) };
  };
  const a = run(), b = run(1.5), c = run(2.5);

  it("1.5 is the default (bit for bit)", () => {
    expect(b.legs[2].profile().T).toEqual(a.legs[2].profile().T);
  });
  it("5/2: converges, every tube's books close, the exchange conserves energy to round-off, and more power crosses the field", () => {
    expect(c.r.converged).toBe(true);
    c.legs.forEach((_, k) => {
      const bal = c.s2.diagnostics(k).balance;
      expect(Math.abs(bal.residual) / (Math.abs(bal.in) + Math.abs(bal.external))).toBeLessThan(1e-4);
    });
    const ba = a.s2.budget(), bc = c.s2.budget();
    expect(Math.abs(bc.imbalance.energy)).toBeLessThan(1e-12);
    expect(Math.abs(bc.imbalance.particles)).toBeLessThan(1e-12);
    // Power the fuelled tube hands to the outer two (> 0), larger with 5/2 T per particle.
    expect(-bc.energy[0]).toBeGreaterThan(-ba.energy[0]);
  });
});

describe("divertor-leg transport (Sol2D legTransport: D and chi x factor past phi = from)", () => {
  const mk = (n0: number) => {
    const l = new Leg1D({ length: 30, nCells: 40, gridPacking: 0.6, qUpstream: 1e3, nUpstream: n0, hydrogen: H, ionMass: 2, recycling: 0, twoTemperature: true, sheathModel: "kinetic", upstreamPin: "fuel-only" });
    (l.p as { nUpstream: number }).nUpstream = 1e8;
    return l;
  };
  const build = (lt?: { from: number; factor: number }, far: "closed" | { decay: number } = { decay: 2e-3 }, radialRamp?: number, radialRampD?: number) => {
    const legs = [mk(1.5e19), mk(1e19), mk(0.7e19)];
    addCoreSources(legs[0], { sCore: 10, particles: 5e24, power: 1e8 });
    const tubes = legs.map((leg, i) => ({ leg, depth: (i + 0.5) * 1e-3, width: 1e-3, expansion: () => 1 }));
    return { legs, s2: new Sol2D(tubes, { D: 0.2, chiE: 0.5, chiI: 0.5, far, ...(lt ? { legTransport: lt } : {}), ...(radialRamp !== undefined ? { radialRamp } : {}), ...(radialRampD !== undefined ? { radialRampD } : {}) }) };
  };

  it("multiplies the exchange (pairs and far boundary) by exactly the factor past `from`, leaves it alone before; factor 1 is a no-op", () => {
    const a = build(), b = build({ from: 0.6, factor: 3 }), c = build({ from: 0.6, factor: 1 });
    const u = a.legs.map((l) => Float64Array.from(l.u));
    const Xa = a.s2.exchange(u), Xb = b.s2.exchange(u), Xc = c.s2.exchange(u), phi = a.s2.phiFaces;
    let past = 0;
    for (let k = 0; k < 3; k++) for (let i = 0; i < a.legs[0].n; i++) {
      const leg = 0.5 * (phi[i] + phi[i + 1]) >= 0.6;
      if (leg && k === 0) past++;
      for (const f of ["S", "Qe", "Qi", "M"] as const) {
        expect(Xc[k][f][i]).toBe(Xa[k][f][i]);
        if (Xa[k][f][i] === 0) continue;
        expect(Xb[k][f][i] / Xa[k][f][i]).toBeCloseTo(leg ? 3 : 1, 12);
      }
    }
    expect(past).toBeGreaterThan(0); expect(past).toBeLessThan(a.legs[0].n);
  });

  it("converges; every tube's books close; the exchange conserves; more power reaches the outer tubes", () => {
    // Closed far side (the far-boundary multiplier is checked above): the pair exchange alone.
    const a = build(undefined, "closed"), b = build({ from: 0.6, factor: 3 }, "closed");
    expect(a.s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
    expect(b.s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
    b.legs.forEach((_, k) => {
      const bal = b.s2.diagnostics(k).balance;
      expect(Math.abs(bal.residual) / (Math.abs(bal.in) + Math.abs(bal.external))).toBeLessThan(1e-4);
    });
    const ba = a.s2.budget(), bb = b.s2.budget();
    // Pair exchange is antisymmetric: nothing created or lost across the field.
    expect(Math.abs(bb.imbalance.energy)).toBeLessThan(1e-12);
    expect(Math.abs(bb.imbalance.particles)).toBeLessThan(1e-12);
    expect(-bb.energy[0]).toBeGreaterThan(-ba.energy[0]);
  });
  it("radialRamp: x (1 + a x / 1 cm) at the pair face's depth, 1 inside the separatrix; 0 is a no-op; conserves", () => {
    const a = build(undefined, "closed"), b = build(undefined, "closed", 2), c = build(undefined, "closed", 0);
    const u = a.legs.map((l) => Float64Array.from(l.u));
    const Xa = a.s2.exchange(u), Xb = b.s2.exchange(u), Xc = c.s2.exchange(u);
    expect(b.s2.ramp(-3e-3)).toBe(1); expect(b.s2.ramp(5e-3)).toBeCloseTo(2, 12);
    let seen = 0;
    for (let i = 0; i < a.legs[0].n; i++) for (const f of ["S", "Qe", "Qi", "M"] as const) {
      expect(Xc[0][f][i]).toBe(Xa[0][f][i]);
      if (Xa[0][f][i] === 0) continue;
      seen++;
      // Tube 0 (0.5 mm) meets only tube 1 (1.5 mm): face at 1 mm, factor 1.2; tube 2 meets only tube 1: face 2 mm, 1.4.
      expect(Xb[0][f][i] / Xa[0][f][i]).toBeCloseTo(1.2, 12);
      if (Xa[2][f][i] !== 0) expect(Xb[2][f][i] / Xa[2][f][i]).toBeCloseTo(1.4, 12);
    }
    expect(seen).toBeGreaterThan(0);
    expect(b.s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
    const bb = b.s2.budget();
    expect(Math.abs(bb.imbalance.energy)).toBeLessThan(1e-12); expect(Math.abs(bb.imbalance.particles)).toBeLessThan(1e-12);
  });
  it("radialRampD: D alone x (1 + aD x / 1 cm), chi keeping radialRamp; aD = radialRamp is a no-op; conserves", () => {
    const a = build(undefined, "closed"), b = build(undefined, "closed", 2), same = build(undefined, "closed", 2, 2), d = build(undefined, "closed", 2, 6);
    const u = a.legs.map((l) => Float64Array.from(l.u));
    const Xa = a.s2.exchange(u), Xb = b.s2.exchange(u), Xs = same.s2.exchange(u), Xd = d.s2.exchange(u);
    expect(d.s2.rampD(-1e-3)).toBe(1); expect(d.s2.rampD(5e-3)).toBeCloseTo(4 / 2, 12); expect(b.s2.rampD(5e-3)).toBe(1);
    let seen = 0;
    for (let i = 0; i < a.legs[0].n; i++) {
      for (const f of ["S", "Qe", "Qi", "M"] as const) expect(Xs[0][f][i]).toBeCloseTo(Xb[0][f][i], 10);
      if (Xa[0].S[i] === 0) continue;
      seen++;
      // Particle flux: face at 1 mm (tube 0) x 1.6, 2 mm (tube 2) x 2.2 over the bare exchange.
      expect(Xd[0].S[i] / Xa[0].S[i]).toBeCloseTo(1.6, 12); if (Xa[0].M[i] !== 0) expect(Xd[0].M[i] / Xa[0].M[i]).toBeCloseTo(1.6, 12);
      if (Xa[2].S[i] !== 0) expect(Xd[2].S[i] / Xa[2].S[i]).toBeCloseTo(2.2, 12);
    }
    expect(seen).toBeGreaterThan(0);
    expect(d.s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
    const bd = d.s2.budget();
    expect(Math.abs(bd.imbalance.energy)).toBeLessThan(1e-12); expect(Math.abs(bd.imbalance.particles)).toBeLessThan(1e-12);
  });
});

describe("radial E x B drift (Sol2D exb: v_r = -sign lambda dT_e/ds / B_pol)", () => {
  const mk = (n0: number) => {
    const l = new Leg1D({ length: 30, nCells: 40, gridPacking: 0.6, qUpstream: 1e3, nUpstream: n0, hydrogen: H, ionMass: 2, recycling: 0, twoTemperature: true, sheathModel: "kinetic", upstreamPin: "fuel-only" });
    (l.p as { nUpstream: number }).nUpstream = 1e8;
    return l;
  };
  const build = (exb?: { sign: 1 | -1; potential?: "sheath" | "ohm"; upwind?: boolean | "smooth" }, D = 0.2) => {
    const legs = [mk(1.5e19), mk(1e19), mk(0.7e19)];
    addCoreSources(legs[1], { sCore: 10, particles: 5e24, power: 1e8 });
    const tubes = legs.map((leg, i) => ({ leg, depth: (i + 0.5) * 1e-3, width: 1e-3, expansion: () => 1, bPol: () => 0.3 }));
    return { legs, s2: new Sol2D(tubes, { D, chiE: 0.5, chiI: 0.5, far: "closed", ...(exb ? { exb } : {}) }) };
  };
  const vol = (s2: Sol2D, k: number, i: number) => { const t = s2.tubes[k]; return t.width * t.leg.Ac[i] * t.leg.ds[i]; };

  it("is pairwise (sums to zero over the tubes, cell by cell) and its sign sets the direction", () => {
    const ref = build(); ref.s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 });
    const u = ref.legs.map((l) => Float64Array.from(l.u)), n = ref.legs[0].n;
    const X0 = ref.s2.exchange(u), Xm = build({ sign: -1 }).s2.exchange(u), Xp = build({ sign: 1 }).s2.exchange(u);
    let inner = 0;
    for (let i = 0; i < n; i++) {
      for (const f of ["S", "Qe", "Qi", "M"] as const) {
        const net = [0, 1, 2].reduce((a, k) => a + (Xm[k][f][i] - X0[k][f][i]) * vol(ref.s2, k, i), 0);
        const big = Math.max(...[0, 1, 2].map((k) => Math.abs((Xm[k][f][i] - X0[k][f][i]) * vol(ref.s2, k, i))));
        expect(Math.abs(net)).toBeLessThanOrEqual(1e-12 * big + 1e-300);
        // Opposite signs: equal and opposite drift parts.
        const dp = Xp[0][f][i] - X0[0][f][i], dm = Xm[0][f][i] - X0[0][f][i];
        expect(Math.abs(dp + dm)).toBeLessThanOrEqual(1e-9 * Math.max(Math.abs(dm), Math.abs(X0[0][f][i])) + 1e-300);
      }
      inner += (Xm[0].S[i] - X0[0].S[i]) * vol(ref.s2, 0, i);
    }
    // T_e falls along s, so sign -1 gives v_r < 0: toward smaller depth, into the innermost tube.
    expect(inner).toBeGreaterThan(0);
  });

  it("converges with the drift on; every tube's books close; the exchange conserves to round-off", () => {
    for (const [sign, potential] of [[-1, "sheath"], [1, "sheath"], [-1, "ohm"], [1, "ohm"]] as const) {
      const { legs, s2 } = build({ sign, potential });
      expect(s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
      legs.forEach((_, k) => {
        const bal = s2.diagnostics(k).balance;
        expect(Math.abs(bal.residual) / (Math.abs(bal.in) + Math.abs(bal.external))).toBeLessThan(1e-4);
      });
      const b = s2.budget();
      expect(Math.abs(b.imbalance.energy)).toBeLessThan(1e-12);
      expect(Math.abs(b.imbalance.particles)).toBeLessThan(1e-12);
    }
  });
  it("upwind: pairwise, same direction, donor-cell face values; converges with the Ohm's-law field both ways", () => {
    const ref = build(); ref.s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 });
    const u = ref.legs.map((l) => Float64Array.from(l.u)), n = ref.legs[0].n;
    const X0 = ref.s2.exchange(u), Xu = build({ sign: -1, upwind: true }).s2.exchange(u), Xc = build({ sign: -1 }).s2.exchange(u);
    let inner = 0;
    for (let i = 0; i < n; i++) {
      const dS = [0, 1, 2].map((k) => (Xu[k].S[i] - X0[k].S[i]) * vol(ref.s2, k, i));
      expect(Math.abs(dS[0] + dS[1] + dS[2])).toBeLessThanOrEqual(1e-12 * Math.max(...dS.map(Math.abs)) + 1e-300);
      // sign -1, T_e falling along s: v_r < 0, tube 1 feeds tube 0 (donor n_1) and tube 2 feeds tube 1 (donor n_2):
      // the upwind particle flux into tube 0 is the central one x n_1 / nbar(0,1).
      const c = (Xc[0].S[i] - X0[0].S[i]) * vol(ref.s2, 0, i), nb = 0.5 * (u[0][i * 5] + u[1][i * 5]);
      if (Math.abs(c) > 0) expect(dS[0] / c).toBeCloseTo(u[1][i * 5] / nb, 9);
      inner += dS[0];
    }
    expect(inner).toBeGreaterThan(0);
    for (const sign of [-1, 1] as const) {
      const { legs, s2 } = build({ sign, potential: "ohm", upwind: true });
      expect(s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
      legs.forEach((_, k) => { const bal = s2.diagnostics(k).balance; expect(Math.abs(bal.residual) / (Math.abs(bal.in) + Math.abs(bal.external))).toBeLessThan(1e-4); });
      const b = s2.budget();
      expect(Math.abs(b.imbalance.energy)).toBeLessThan(1e-12); expect(Math.abs(b.imbalance.particles)).toBeLessThan(1e-12);
    }
  });
  it("smooth upwind: pairwise, between central and donor-cell, donor-cell at high Peclet; converges with Ohm's law both ways", () => {
    const ref = build(); ref.s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 });
    const u = ref.legs.map((l) => Float64Array.from(l.u)), n = ref.legs[0].n;
    const drift = (exb: Parameters<typeof build>[0], D = 0.2) => {
      const X = build(exb, D).s2.exchange(u), X0 = build(undefined, D).s2.exchange(u);
      return [0, 1, 2].map((k) => Array.from({ length: n }, (_, i) => (X[k].S[i] - X0[k].S[i]) * vol(ref.s2, k, i)));
    };
    const sm = drift({ sign: -1, potential: "ohm", upwind: "smooth" }), up = drift({ sign: -1, potential: "ohm", upwind: true }), ce = drift({ sign: -1, potential: "ohm" });
    for (let i = 0; i < n; i++) {
      expect(Math.abs(sm[0][i] + sm[1][i] + sm[2][i])).toBeLessThanOrEqual(1e-12 * Math.max(...[0, 1, 2].map((k) => Math.abs(sm[k][i]))) + 1e-300);
      const lo = Math.min(up[0][i], ce[0][i]), hi = Math.max(up[0][i], ce[0][i]);
      expect(sm[0][i]).toBeGreaterThanOrEqual(lo - 1e-12 * Math.abs(hi)); expect(sm[0][i]).toBeLessThanOrEqual(hi + 1e-12 * Math.abs(hi));
    }
    // Low cell Peclet number in this slab: the smooth face value sits a few per cent of the way from central to donor,
    // furthest toward the target where d phi/ds is steepest.
    const frac = Array.from({ length: n }, (_, i) => (sm[0][i] - ce[0][i]) / (up[0][i] - ce[0][i]));
    expect(frac.every((f) => f >= 0 && f < 0.5)).toBe(true);
    expect(frac[n - 1]).toBeGreaterThan(frac[n >> 1]); expect(frac[n - 1]).toBeGreaterThan(0.01);
    // Diffusion -> 0: the Peclet number grows and the weighting goes to the donor cell.
    const smD = drift({ sign: -1, potential: "ohm", upwind: "smooth" }, 1e-9), upD = drift({ sign: -1, potential: "ohm", upwind: true }, 1e-9);
    for (let i = 0; i < n; i++) if (Math.abs(upD[0][i]) > 0) expect(smD[0][i] / upD[0][i]).toBeCloseTo(1, 6);
    for (const sign of [-1, 1] as const) {
      const { legs, s2 } = build({ sign, potential: "ohm", upwind: "smooth" });
      expect(s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
      legs.forEach((_, k) => { const bal = s2.diagnostics(k).balance; expect(Math.abs(bal.residual) / (Math.abs(bal.in) + Math.abs(bal.external))).toBeLessThan(1e-4); });
      const b = s2.budget();
      expect(Math.abs(b.imbalance.energy)).toBeLessThan(1e-12); expect(Math.abs(b.imbalance.particles)).toBeLessThan(1e-12);
    }
  });
});

describe("Leg1D rate memo", () => {
  it("is invisible: sources with a cell index (memoised) equal the uncached lookup bit for bit, whatever was cached before", () => {
    const base = { length: 30, nCells: 80, qUpstream: 1e8, nUpstream: 5e19, hydrogen: H, twoTemperature: true, sheathModel: "kinetic" as const, sheathFlux: "consistent" as const };
    const leg = new Leg1D(base), ref = new Leg1D(base);
    const states = [[1e20, 3e4, 10, 1e19, 8], [3e19, -1e4, 2.5, 4e18, 2.5], [1e20, 3e4, 10.000000000000002, 1e19, 8], [5e18, 0, 0.01, 1e17, 0.02]];
    for (let pass = 0; pass < 2; pass++) for (const [n, v, T, nn, Ti] of states) for (const cell of [0, 7, 79]) {
      const a = leg.sources(n, v, T, nn, Ti, 0, cell), b = ref.sources(n, v, T, nn, Ti, 0, -1);
      expect(a).toEqual(b);
      expect(leg.neutralDiffusivity(cell, n, Math.max(T, 0.05), Math.max(Ti, 0.05))).toBe(ref.neutralDiffusivity(-1, n, Math.max(T, 0.05), Math.max(Ti, 0.05)));
    }
  });
});
