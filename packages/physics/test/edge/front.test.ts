import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates, impurityCooling } from "../../src/atomic";
import { Leg1D, balanceProblems, traceFront } from "../../src/edge";

const fx = (p: string) => JSON.parse(readFileSync(fileURLToPath(new URL(p, import.meta.url)), "utf8"));
const H = new HydrogenRates(fx("../plasma/fixtures/rates_deuterium.json"));
const argon = impurityCooling(fx("../plasma/fixtures/radas_ar_ne.json").argon);

// The Hermes-3 benchmark tube (30 m, 50 MW/m^2 over the first 10 m, n_u 1.5e19), coarser grid.
const benchLeg = () => {
  const q = 5e7;
  return new Leg1D({ length: 30, nCells: 120, gridPacking: 0.6, qUpstream: q * 1e-4, nUpstream: 1.5e19, hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3.5,
    impurity: { cooling: argon, fraction: 0 }, external: { energy: (s) => (s < 10 ? (q * (1 - 1e-4)) / 10 : 0) } });
};

describe("detachment-front continuation", () => {
  const leg = benchLeg();
  for (let k = 0; k <= 5; k++) { leg.p.impurity!.fraction = (0.015 * k) / 5; leg.solveAdaptive({ dt0: k ? 1e-6 : 1e-8, maxSteps: 15000, cycles: 4 }); }
  const tr = traceFront(leg, { fmax: 1.5 });

  it("walks the front from the target through the onset cliff with physical balance", () => {
    expect(tr.complete).toBe(true);
    expect(tr.points.length).toBeGreaterThan(8);
    for (const p of tr.points) expect(p.targetTemp).toBeLessThan(5);
    expect(balanceProblems(leg.diagnostics())).toEqual([]);
  });
  it("is the same steady state as a fixed-c_z solve (constraint consistency)", () => {
    // Release the constraint: a fixed-c_z solve from the traced state must stay where it is.
    const last = tr.points[tr.points.length - 1];
    leg.p.impurity!.fraction = last.cz;
    const r = leg.solve({ dt0: 1e-3, maxSteps: 2000 });
    expect(r.converged).toBe(true);
    expect(Math.abs(leg.diagnostics().frontDistance - last.front)).toBeLessThan(0.05 * last.front + 0.02);
  });
});
