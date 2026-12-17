import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D, RadialExchange, addCoreSources, balanceProblems } from "../../src/edge";

const H = new HydrogenRates(JSON.parse(readFileSync(fileURLToPath(new URL("../plasma/fixtures/rates_deuterium.json", import.meta.url)), "utf8")));
const mk = (n: number, o: Partial<ConstructorParameters<typeof Leg1D>[0]> = {}) => new Leg1D({ length: 120, nCells: 80, qUpstream: 1e9, nUpstream: n, hydrogen: H, upstreamPin: "fuel-only", ...o });
const E = 1.602176634e-19;

/** Overwrite a leg with a uniform state (n, T_e = T_i = T, v = 0). */
function setUniform(leg: Leg1D, n: number, T: number) {
  for (let i = 0; i < leg.n; i++) {
    const k = i * leg.nv;
    leg.u[k] = n; leg.u[k + 1] = 0; leg.u[k + 3] = 1e10;
    if (leg.nv === 5) { leg.u[k + 2] = 1.5 * n * T * E; leg.u[k + 4] = 1.5 * n * T * E; } else leg.u[k + 2] = 3 * n * T * E;
  }
}
const slab = (legs: Leg1D[], dr: number) => legs.map((leg, i) => ({ leg, depth: (i + 0.5) * dr, width: dr, expansion: () => 1 }));

describe("RadialExchange operator (uniform tubes, analytic profiles)", () => {
  const dr = 1e-3, D = 0.3, chi = 0.8;
  it("a linear density profile gives no net source in an interior tube; a quadratic one gives D n''", () => {
    const legs = [0, 1, 2].map(() => mk(1e19, { nCells: 10 }));
    [1e19, 2e19, 3e19].forEach((n, i) => setUniform(legs[i], n, 50));
    let rx = new RadialExchange(slab(legs, dr), D, { far: "closed" });
    expect(Math.abs(rx.terms(1, 10, 2e19, 50, 50, 0).S)).toBeLessThan(1e-6 * D * 1e19 / dr ** 2);
    const legs2 = [0, 1, 2].map(() => mk(1e19, { nCells: 10 }));
    const nq = (r: number) => 1e19 * (1 + (r / dr) ** 2);
    legs2.forEach((l, i) => setUniform(l, nq((i + 0.5) * dr), 50));
    rx = new RadialExchange(slab(legs2, dr), D, { far: "closed" });
    const nMid = nq(1.5 * dr), n2 = (2 * 1e19) / dr ** 2;
    expect(rx.terms(1, 10, nMid, 50, 50, 0).S / (D * n2)).toBeCloseTo(1, 10);
  });
  it("conduction: equal density, unequal temperature moves heat chi n dT/(d w) per species and no particles", () => {
    const legs = [mk(2e19, { nCells: 10, twoTemperature: true }), mk(2e19, { nCells: 10, twoTemperature: true })];
    setUniform(legs[0], 2e19, 100); setUniform(legs[1], 2e19, 40);
    const rx = new RadialExchange(slab(legs, dr), D, { chiE: chi, chiI: 2 * chi, far: "closed" });
    const x = rx.terms(1, 5, 2e19, 40, 40, 0);
    expect(x.S).toBe(0);
    expect(x.Qe / ((chi * 2e19 * E * 60) / dr ** 2)).toBeCloseTo(1, 12);
    expect(x.Qi / x.Qe).toBeCloseTo(2, 12);
  });
  it("conserves particles and energy between tubes on matching grids; closed far side loses nothing", () => {
    const legs = [3e19, 2e19, 1e19].map((n) => mk(n, { nCells: 40 }));
    legs.forEach((l, i) => setUniform(l, [3e19, 2e19, 1e19][i], [120, 60, 30][i]));
    const rx = new RadialExchange(slab(legs, dr), D, { chiE: chi, chiI: chi, far: "closed" });
    const b = rx.budget();
    expect(Math.abs(b.imbalance.particles)).toBeLessThan(1e-12);
    expect(Math.abs(b.imbalance.energy)).toBeLessThan(1e-12);
    expect(b.farParticles).toBe(0);
    const rx2 = new RadialExchange(slab(legs, dr), D, { chiE: chi, chiI: chi, far: { decay: 2e-3 } });
    const b2 = rx2.budget();
    expect(b2.farParticles / (D * 1e19 / 2e-3 * 120)).toBeCloseTo(1, 6); // D n / lambda over the 120 m tube
    expect(Math.abs(b2.imbalance.particles)).toBeLessThan(1e-12);
  });
  it("matches neighbours by position, not s/L, when one is given", () => {
    const a = mk(1e19, { nCells: 20, length: 100 }), b = mk(1e19, { nCells: 20, length: 50 });
    setUniform(a, 1e19, 50);
    for (let i = 0; i < b.n; i++) { setUniform(b, 1e19, 50); }
    // b's density rises along s; with position = s (absolute), a at s=20 sees b at s=20, not at s=10.
    for (let i = 0; i < b.n; i++) b.u[i * b.nv] = 1e19 * (1 + b.sc[i] / 50);
    const rx = new RadialExchange([{ leg: a, depth: 0.5e-3, width: dr, expansion: () => 1, position: (s) => s / 100 }, { leg: b, depth: 1.5e-3, width: dr, expansion: () => 1, position: (s) => s / 100 }], D, { far: "closed" });
    expect(rx.terms(0, 20.5, 1e19, 50, 50, 0).S / ((D * 1e19 * (20.5 / 50)) / dr ** 2)).toBeCloseTo(1, 2);
  });
});

describe("RadialExchange on solved legs", () => {
  const a = mk(3e19), b = mk(1e19);
  a.solve(); b.solve();
  const tubes = [{ leg: a, depth: 0.3e-3, width: 0.3e-3, expansion: () => 1 }, { leg: b, depth: 0.6e-3, width: 0.3e-3, expansion: () => 1 }];
  const rx = new RadialExchange(tubes, 1e-4, { chiE: 1e-3, chiI: 1e-3 });
  it("re-solves with the exchange on and still passes the power-balance checks", () => {
    for (let k = 0; k < 3; k++) { rx.update(); a.solve(); b.solve(); }
    expect(balanceProblems(a.diagnostics())).toEqual([]);
    expect(balanceProblems(b.diagnostics())).toEqual([]);
    expect(a.profile().n[0]).toBeLessThan(3.0e19 * 1.0001);
    expect(rx.budget().particles[0]).toBeLessThan(0); // the denser tube loses particles to its neighbour
  });
  it("addCoreSources deposits exactly the requested particles and power", () => {
    const leg = mk(1e10, { nCells: 30, qUpstream: 0, area: (s) => 1 + s / 60 });
    addCoreSources(leg, { sCore: 40, particles: 1e23, power: 2e8 });
    const P = leg.profile(); let N = 0, Q = 0;
    for (let i = 0; i < leg.n; i++) { const v = (leg.Ac[i] * leg.ds[i]) / leg.Af[0], [e, h] = leg.extHeat(leg.sc[i], P.n[i], P.T[i], P.Ti[i]); N += leg.p.external!.particles!(leg.sc[i], P.n[i], P.T[i]) * v; Q += (e + h) * v; }
    expect(N / 1e23).toBeCloseTo(1, 10);
    expect(Q / 2e8).toBeCloseTo(1, 10);
  });
});
