import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { AmjuelH4, HydrogenRates, MolecularRates, type AmjuelFile } from "../../src/atomic";
import { Leg1D, balanceProblems } from "../../src/edge";
import { dataPath } from "../data";

const fx = (p: string) => fileURLToPath(new URL(p, import.meta.url));
const file: AmjuelFile = JSON.parse(readFileSync(fx("../plasma/fixtures/amjuel_h2.json"), "utf8"));
const mol = new MolecularRates(file);

describe("AMJUEL H.4 fits and the reduced molecule model", () => {
  const h = dataPath("hermes-3/json_database/AMJUEL_H.4_2.1.5.json"); // scripts/fetch-data.sh
  it.skipIf(!existsSync(h))("extraction matches Hermes-3's independent copy of H.4 2.1.5 (layout a[T][E])", () => {
    expect(file.reactions["2.1.5"].coeffs_T_by_E).toEqual(JSON.parse(readFileSync(h, "utf8")).coeffs);
  });
  it("gives textbook magnitudes", () => {
    const iz = new AmjuelH4(file.reactions["2.1.5"].coeffs_T_by_E).at(10, 1e19);
    expect(iz).toBeGreaterThan(5e-15); expect(iz).toBeLessThan(3e-14);       // H ionisation ~1e-14 m^3/s at 10 eV
    const m = mol.at(10, 1e19);
    expect(m.ch.diss).toBeGreaterThan(3e-15); expect(m.ch.diss).toBeLessThan(3e-14);
    // MAR is a low-temperature process: larger at 1.5 eV than at 20 eV.
    expect(mol.at(1.5, 1e20).mar).toBeGreaterThan(5 * mol.at(20, 1e20).mar);
  });
  it("stays physical over the whole input range (fits are clamped where they diverge)", () => {
    for (const T of [0.01, 0.1, 0.2, 0.3, 1, 10, 100, 1e3, 1e4, 1e5]) for (const n of [1e10, 1e14, 1e18, 1e20, 1e22, 1e24]) {
      const m = mol.at(T, n);
      expect(m.destroy, `T=${T} n=${n}`).toBeLessThan(1e-12);
      for (const v of Object.values(m.ch)) expect(Number.isFinite(v)).toBe(true);
    }
  });
  it("conserves hydrogen nuclei in every channel mix: atoms + net ions = 2 per molecule", () => {
    for (const T of [0.1, 0.3, 1, 2, 5, 20, 100, 1e3]) for (const n of [1e17, 1e19, 1e21]) {
      const m = mol.at(T, n);
      expect((m.atoms + m.ions) / (2 * m.destroy), `T=${T} n=${n}`).toBeCloseTo(1, 12);
      expect(m.eLoss).toBeGreaterThanOrEqual(0);
    }
  });
  it("Leg1D with molecules: steady, balanced, molecular ion source and MAR accounted", () => {
    const H = new HydrogenRates(JSON.parse(readFileSync(fx("../plasma/fixtures/rates_deuterium.json"), "utf8")));
    const leg = new Leg1D({ length: 30, nCells: 80, qUpstream: 1.5e8, nUpstream: 4e19, hydrogen: H, molecules: { density: new Float64Array(80), rates: mol } });
    leg.solve({ maxSteps: 6000 });
    // A molecule cloud over the last 2 m (as if from the target), then re-solve.
    leg.p.molecules!.density.set(Float64Array.from(leg.sc, (s) => (s > 28 ? 1e16 : 0)));
    const r = leg.solve({ dt0: 1e-7, maxSteps: 8000 });
    expect(r.converged).toBe(true);
    const d = leg.diagnostics(), P = leg.profile();
    expect(balanceProblems(d)).toEqual([]);
    expect(Math.abs(d.particleResidual)).toBeLessThan(1e-6);
    expect(Math.abs(d.balance.residual) / d.balance.in).toBeLessThan(1e-6);
    expect(d.balance.molecular).toBeGreaterThan(0);
    expect(P.sMar.reduce((a, x) => a + x, 0)).toBeGreaterThan(0);
  });
});
