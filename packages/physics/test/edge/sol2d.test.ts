import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D, Sol2D, addCoreSources } from "../../src/edge";

const H = new HydrogenRates(JSON.parse(readFileSync(fileURLToPath(new URL("../plasma/fixtures/rates_deuterium.json", import.meta.url)), "utf8")));
// Transport-only tubes: no recycling, no fuelling floor; sources from addCoreSources.
const mk = (n0: number, o: Partial<ConstructorParameters<typeof Leg1D>[0]> = {}) => {
  const l = new Leg1D({ length: 30, nCells: 40, gridPacking: 0.6, qUpstream: 1e3, nUpstream: n0, hydrogen: H, ionMass: 2, recycling: 0, twoTemperature: true, sheathModel: "kinetic", upstreamPin: "fuel-only", ...o });
  (l.p as { nUpstream: number }).nUpstream = 1e8;
  return l;
};
const slab = (legs: Leg1D[]) => legs.map((leg, i) => ({ leg, depth: (i + 0.5) * 1e-3, width: 1e-3, expansion: () => 1 }));

describe("Sol2D (coupled implicit multi-tube SOL)", () => {
  it("without cross-field transport each tube reaches its own Leg1D steady state", () => {
    const a = mk(3e19), b = mk(1e19), ref = mk(3e19);
    for (const l of [a, ref]) addCoreSources(l, { sCore: 10, particles: 2e24, power: 4e7 });
    addCoreSources(b, { sCore: 10, particles: 5e23, power: 1e7 });
    ref.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 });
    const s2 = new Sol2D(slab([a, b]), { D: 0, chiE: 0, chiI: 0, far: "closed" });
    const r = s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 });
    expect(r.converged).toBe(true);
    expect(a.profile().n[0] / ref.profile().n[0]).toBeCloseTo(1, 4);
    expect(a.profile().T[0] / ref.profile().T[0]).toBeCloseTo(1, 4);
  });
  it("with transport: converges, every tube's balance closes, exchange conserves to round-off", () => {
    const legs = [mk(1.5e19), mk(1e19), mk(0.7e19)];
    addCoreSources(legs[0], { sCore: 10, particles: 5e24, power: 1e8 });
    const s2 = new Sol2D(slab(legs), { D: 0.2, chiE: 0.5, chiI: 0.5, far: "closed" });
    const r = s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 });
    expect(r.converged).toBe(true);
    let Nt = 0;
    legs.forEach((_, k) => {
      const d = s2.diagnostics(k), b = d.balance;
      expect(Math.abs(b.residual) / (Math.abs(b.in) + Math.abs(b.external))).toBeLessThan(1e-4);
      expect(Math.abs(d.externalParticles - d.targetFlux) / d.targetFlux).toBeLessThan(1e-4);
      Nt += d.targetFlux;
    });
    expect(Nt / 5e24).toBeCloseTo(1, 4); // closed radial boundaries: everything reaches the targets
    const bud = s2.budget();
    expect(Math.abs(bud.imbalance.particles)).toBeLessThan(1e-12);
    expect(Math.abs(bud.imbalance.energy)).toBeLessThan(1e-12);
    expect(bud.particles[0]).toBeLessThan(0); // the fuelled tube feeds its neighbours
  });
  it("a decay-length far boundary removes D n_edge / lambda (n_edge half a band width out)", () => {
    const legs = [mk(1.5e19), mk(1e19)];
    addCoreSources(legs[0], { sCore: 10, particles: 5e24, power: 1e8 });
    const s2 = new Sol2D(slab(legs), { D: 0.2, chiE: 0.5, chiI: 0.5, far: { decay: 0.05 } });
    expect(s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
    const bud = s2.budget(), outer = legs[1];
    let expected = 0;
    for (let i = 0; i < outer.n; i++) expected += (0.2 * outer.profile().n[i] * Math.exp(-0.5e-3 / 0.05) / 0.05) * outer.ds[i];
    expect(bud.far.particles / expected).toBeCloseTo(1, 8);
    const Nt = legs.reduce((a, _, k) => a + s2.diagnostics(k).targetFlux, 0) * 1e-3;
    expect((Nt + bud.far.particles) / (5e24 * 1e-3)).toBeCloseTo(1, 4);
  });
  it("a density constraint finds the core fuelling that holds the upstream density", () => {
    const legs = [mk(1.5e19), mk(1e19)];
    const core = { sCore: 10, particles: 5e24, power: 1e8 };
    addCoreSources(legs[0], core);
    const s2 = new Sol2D(slab(legs), { D: 0.2, chiE: 0.5, chiI: 0.5, far: { decay: 0.05 } });
    const amp = { get: () => core.particles, set: (x: number) => { core.particles = x; } };
    const fuel = [2.5e19, 4e19].map((nt) => {
      expect(s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000, constraint: s2.densityConstraint(0, nt, amp) }).converged).toBe(true);
      expect(legs[0].profile().n[0] / nt).toBeCloseTo(1, 4);
      return core.particles;
    });
    expect(fuel[1]).toBeGreaterThan(fuel[0]); // a denser SOL needs more fuel (a sign error drives fuelling to 0)
  });
  it("tubes with different real volumes (volumeFactor): exchange conserves particles, energy and neutrals in real volume", () => {
    // Factors 1 : 1.02 : 1.05, as when R_mid and B_pol / B change across a fan (exaggerated ~10x over SPARC's).
    const legs = [mk(1.5e19, { recycling: 0.99 }), mk(1e19), mk(0.7e19)], c = [1, 1.02, 1.05];
    addCoreSources(legs[0], { sCore: 10, particles: 5e24, power: 1e8 });
    const tubes = slab(legs).map((t, k) => ({ ...t, volumeFactor: c[k] }));
    const s2 = new Sol2D(tubes, { D: 0.2, chiE: 0.5, chiI: 0.5, far: "closed", neutrals: true });
    expect(s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
    // A tube's real totals are its per-upstream-area diagnostics x width x volumeFactor (Leg1D's A(0) = 1).
    const d = legs.map((_, k) => s2.diagnostics(k)), real = (k: number, x: number) => x * tubes[k].width * c[k];
    const sumAbs = (f: (k: number) => number) => [0, 1, 2].reduce((a, k) => a + Math.abs(f(k)), 0), sum = (f: (k: number) => number) => [0, 1, 2].reduce((a, k) => a + f(k), 0);
    const core = 5e24; // per unit upstream area of tube 0
    const exch = (k: number) => real(k, d[k].externalParticles) - (k === 0 ? real(0, core) : 0);
    expect(Math.abs(sum(exch)) / sumAbs(exch)).toBeLessThan(1e-10);
    const nn = (k: number) => real(k, d[k].externalNeutrals ?? 0);
    expect(Math.abs(sum(nn)) / sumAbs(nn)).toBeLessThan(1e-10);
    const bud = s2.budget();
    expect(Math.abs(bud.imbalance.particles)).toBeLessThan(1e-12);
    expect(Math.abs(bud.imbalance.energy)).toBeLessThan(1e-12);
  });
  it("cross-field neutrals: conservative between tubes, every tube's particle balance closes", () => {
    // Recycling only on tube 0: tubes 1-2 receive neutrals only across the field.
    const legs = [mk(1.5e19, { recycling: 0.99 }), mk(1e19), mk(0.7e19)];
    addCoreSources(legs[0], { sCore: 10, particles: 5e24, power: 1e8 });
    const s2 = new Sol2D(slab(legs), { D: 0.2, chiE: 0.5, chiI: 0.5, far: "closed", neutrals: true });
    const r = s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 });
    expect(r.converged).toBe(true);
    const d = legs.map((_, k) => s2.diagnostics(k));
    d.forEach((x) => expect(Math.abs(x.particleResidual)).toBeLessThan(1e-4));
    const net = d.reduce((a, x) => a + (x.externalNeutrals ?? 0), 0), gross = d.reduce((a, x) => a + Math.abs(x.externalNeutrals ?? 0), 0);
    expect(gross).toBeGreaterThan(0);
    expect(Math.abs(net) / gross).toBeLessThan(1e-10);
    expect(d[0].externalNeutrals!).toBeLessThan(0); // the recycling tube feeds its neighbours
    expect(d[1].externalNeutrals!).toBeGreaterThan(0);
  });
});
