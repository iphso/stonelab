/** Implicit1D's grid path: with wasm-compute-kit's resident multifrontal installed, Sol2D's Newton systems go
 * through the sparse nested-dissection LU instead of block Thomas, and the converged state is the same. */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import { kernelsSupported, loadKernelsSync, Multifrontal } from "wasm-compute-kit";
import { HydrogenRates } from "../../src/atomic";
import { setFrontalEngine } from "../../src/ehd/frontal";
import { Leg1D, Sol2D, addCoreSources } from "../../src/edge";

const H = new HydrogenRates(JSON.parse(readFileSync(fileURLToPath(new URL("../plasma/fixtures/rates_deuterium.json", import.meta.url)), "utf8")));
afterEach(() => setFrontalEngine(null));

function run(wasm: boolean) {
  if (wasm) { const K = loadKernelsSync(); setFrontalEngine((t) => new Multifrontal(K, t)); } else setFrontalEngine(null);
  const legs = [1.5e19, 1.2e19, 1e19, 0.8e19].map((n0) => {
    const l = new Leg1D({ length: 30, nCells: 40, gridPacking: 0.6, qUpstream: 1e3, nUpstream: n0, hydrogen: H, ionMass: 2, recycling: 0.5, twoTemperature: true, sheathModel: "kinetic", upstreamPin: "fuel-only" });
    (l.p as { nUpstream: number }).nUpstream = 1e8;
    return l;
  });
  addCoreSources(legs[0], { sCore: 10, particles: 5e24, power: 1e8 });
  const s2 = new Sol2D(legs.map((leg, i) => ({ leg, depth: (i + 0.5) * 1e-3, width: 1e-3, expansion: () => 1 })), { D: 0.2, chiE: 0.5, chiI: 0.5, far: { decay: 0.05 } });
  const r = s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 });
  return { r, s2, legs, d: legs.map((_, k) => s2.diagnostics(k)) };
}

describe.skipIf(!kernelsSupported())("Sol2D on the wasm frontal path", () => {
  it("solves every Newton system sparse and converges to the block-Thomas state", () => {
    const a = run(false), b = run(true);
    expect(a.r.converged).toBe(true); expect(b.r.converged).toBe(true);
    expect(a.s2.linStats.frontal).toBe(0);
    expect(b.s2.linStats.frontal).toBeGreaterThan(0);
    expect(b.s2.linStats.thomas).toBe(b.s2.linStats.fallback);
    for (let k = 0; k < a.legs.length; k++) {
      expect(b.d[k].targetFlux / a.d[k].targetFlux).toBeCloseTo(1, 5);
      for (let i = 0; i < a.legs[k].n; i++) for (let v = 0; v < a.legs[k].nv; v++) {
        const x = a.legs[k].u[i * a.legs[k].nv + v], y = b.legs[k].u[i * b.legs[k].nv + v];
        expect(Math.abs(y - x)).toBeLessThanOrEqual(1e-5 * Math.abs(x) + 1e-30);
      }
    }
    const bud = b.s2.budget();
    expect(Math.abs(bud.imbalance.particles)).toBeLessThan(1e-12);
    expect(Math.abs(bud.imbalance.energy)).toBeLessThan(1e-12);
  });
});
