import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D, Sol2D, addCoreSources } from "../../src/edge";

const H = new HydrogenRates(JSON.parse(readFileSync(fileURLToPath(new URL("../plasma/fixtures/rates_deuterium.json", import.meta.url)), "utf8")));
const mk = (n0: number, length = 30) => {
  const l = new Leg1D({ length, nCells: 40, gridPacking: 0.6, qUpstream: 1e3, nUpstream: n0, hydrogen: H, ionMass: 2, recycling: 0, twoTemperature: true, sheathModel: "kinetic", upstreamPin: "fuel-only" });
  (l.p as { nUpstream: number }).nUpstream = 1e8;
  return l;
};

// Two target tubes (30 m) and an outer "baffle" tube (12 m) that sits beside them for phi <= 0.5 (its first 10 m) and
// maps its last 2 m onto phi in (0.5, 1].
function fan(far: "closed" | { decay: number }) {
  const legs = [mk(1.5e19), mk(1e19), mk(0.7e19, 12)];
  addCoreSources(legs[0], { sCore: 10, particles: 5e24, power: 1e8 });
  const sl = (leg: Leg1D, i: number) => ({ leg, depth: (i + 0.5) * 1e-3, width: 1e-3, expansion: () => 1 });
  const baffle = {
    ...sl(legs[2], 2), sharedPhi: 0.5,
    position: (s: number) => (s <= 10 ? s / 20 : 0.5 + (0.5 * (s - 10)) / 2),
    positionInverse: (p: number) => (p <= 0.5 ? 20 * p : 10 + ((p - 0.5) * 2) / 0.5),
  };
  const tubes = [sl(legs[0], 0), { ...sl(legs[1], 1), position: (s: number) => s / 30, positionInverse: (p: number) => 30 * p }, baffle];
  return { legs, s2: new Sol2D(tubes, { D: 0.2, chiE: 0.5, chiI: 0.5, far }) };
}

describe("Sol2D with a tube ending short of the target (sharedPhi)", () => {
  it("exchanges only on the shared cells; the inner neighbour sees the far boundary beyond them", () => {
    const { legs, s2 } = fan({ decay: 0.05 });
    const m = s2.shared[2];
    expect(m).toBeGreaterThan(0); expect(m).toBeLessThan(legs[2].n);
    expect(s2.shared[0]).toBe(legs[0].n); expect(s2.shared[1]).toBe(legs[1].n);
    const u = legs.map((l) => Float64Array.from(l.u)), X = s2.exchange(u);
    for (let i = m; i < legs[2].n; i++) { expect(X[2].S[i]).toBe(0); expect(X[2].Qe[i]).toBe(0); expect(X[2].Qi[i]).toBe(0); }
    const fl = s2.farLosses();
    for (let i = 0; i < m; i++) expect(fl[1][i]).toBe(0);
    for (let i = m; i < legs[1].n; i++) expect(fl[1][i]).toBeGreaterThan(0);
    expect(fl[2].slice(m).every((x) => x === 0)).toBe(true);
  });
  it("converges; every balance closes; interfaces conserve to round-off", () => {
    const { legs, s2 } = fan({ decay: 0.05 });
    expect(s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
    legs.forEach((_, k) => {
      const d = s2.diagnostics(k), b = d.balance;
      expect(Math.abs(b.residual) / (Math.abs(b.in) + Math.abs(b.external))).toBeLessThan(1e-4);
    });
    const bud = s2.budget();
    expect(Math.abs(bud.imbalance.particles)).toBeLessThan(1e-12);
    expect(Math.abs(bud.imbalance.energy)).toBeLessThan(1e-12);
    // Far sink = what the tubes lose in total (target tube 1 in the leg + baffle tube upstream).
    let far = 0;
    s2.farLosses().forEach((f, k) => { for (let i = 0; i < legs[k].n; i++) far += f[i] * 1e-3 * legs[k].Ac[i] * legs[k].ds[i]; });
    expect(far / bud.far.particles).toBeCloseTo(1, 8);
    const Nt = legs.reduce((a, _, k) => a + s2.diagnostics(k).targetFlux, 0) * 1e-3;
    expect((Nt + bud.far.particles) / (5e24 * 1e-3)).toBeCloseTo(1, 4);
    expect(s2.diagnostics(2).targetFlux).toBeGreaterThan(0); // the baffle tube carries plasma to its own end
  });
});
